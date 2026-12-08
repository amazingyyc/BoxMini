# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["mujoco", "numpy"]
# ///
"""Mathematically verify BoxMini MotionLoader .npz clips and replay in MuJoCo Viewer.

Verification checks per clip:
  1. Schema, dtypes, shapes, finite values, unit quaternions, and joint limits.
  2. Exact MuJoCo forward-kinematics (xpos, xquat geodesic) and mj_objectVelocity
     (mjOBJ_XBODY, world orientation) parity against stored body poses/velocities.
  3. Central finite-difference consistency of body_pos_w vs body_lin_vel_w and
     SO(3) body_quat_w vs body_ang_vel_w on interior frames (independent of cvel).
  4. Optional exact float32 parity against source CSVs (root_pos, root_quat, joint_pos).

Interactive playback (--play):
  Overlays 11 3D body-origin spheres and world-frame linear-velocity arrows into
  viewer.user_scn on every frame (works under both mjpython and standard uv run on macOS/Linux).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Sequence

import mujoco
import mujoco.viewer as mj_viewer
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROBOT_VERSION = "v2"
DEFAULT_SCENE_PATH = REPO_ROOT / "sim" / DEFAULT_ROBOT_VERSION / "scene.xml"

BOXMINI_JOINT_NAMES: tuple[str, ...] = (
    "l_hip_yaw",
    "l_hip_roll",
    "l_hip_pitch",
    "l_knee",
    "l_ankle",
    "r_hip_yaw",
    "r_hip_roll",
    "r_hip_pitch",
    "r_knee",
    "r_ankle",
)

BOXMINI_BODY_NAMES: tuple[str, ...] = (
    "base_link",
    "l_hip_yaw_link",
    "l_hip_roll_link",
    "l_thigh_link",
    "l_shank_link",
    "l_foot_link",
    "r_hip_yaw_link",
    "r_hip_roll_link",
    "r_thigh_link",
    "r_shank_link",
    "r_foot_link",
)

REQUIRED_NPZ_KEYS: tuple[str, ...] = (
    "fps",
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "joint_names",
    "body_names",
)

NUM_JOINTS = len(BOXMINI_JOINT_NAMES)
NUM_BODIES = len(BOXMINI_BODY_NAMES)
CSV_COLS = 7 + NUM_JOINTS
FOOT_BODY_INDICES: tuple[int, int] = (5, 10)  # l_foot_link, r_foot_link

# Verification tolerances
TOL_QUAT_NORM = 1.0e-5
TOL_JNT_LIMIT = 1.0e-5
TOL_FK_POS = 1.0e-6
TOL_FK_QUAT_RAD = 1.0e-5
TOL_OBJ_VEL = 1.0e-5
TOL_FD_LIN_RMS = 1.0e-2
TOL_FD_LIN_MAX = 5.0e-2
TOL_FD_ANG_RMS = 3.0e-2
TOL_FD_ANG_MAX = 1.5e-1
TOL_CSV_PARITY = 1.0e-6

# Viewer debug overlay geometry constants
SPHERE_RADIUS = 0.004
VEL_ARROW_WIDTH = 0.0025
VEL_ARROW_SCALE = 0.15
VEL_MIN_SPEED = 0.02

_ZERO3 = np.zeros(3, dtype=np.float64)
_SPHERE_SIZE = np.array([SPHERE_RADIUS, SPHERE_RADIUS, SPHERE_RADIUS], dtype=np.float64)
_EYE9 = np.eye(3, dtype=np.float64).reshape(9)
_RGBA_ROOT_SPHERE = np.array([1.0, 0.90, 0.10, 0.95], dtype=np.float32)
_RGBA_BODY_SPHERE = np.array([0.0, 0.95, 1.00, 0.95], dtype=np.float32)
_RGBA_LINK_ARROW = np.array([0.15, 1.00, 0.35, 0.90], dtype=np.float32)
_RGBA_FOOT_ARROW = np.array([1.00, 0.50, 0.05, 0.95], dtype=np.float32)


@dataclass
class ClipMetrics:
    name: str
    path: Path
    frames: int
    fps: float
    schema_ok: bool
    quat_norm_err: float
    jnt_min_margin: float
    fk_pos_err: float
    fk_quat_err: float
    obj_vel_err: float
    fd_lin_rms: float
    fd_lin_max: float
    fd_ang_rms: float
    fd_ang_max: float
    csv_err: float | None
    passed: bool
    reason: str = ""


def load_scene_model(scene_path: Path) -> mujoco.MjModel:
    """Load BoxMini scene/model MJCF and validate expected kinematic layout."""
    if not scene_path.is_file():
        raise FileNotFoundError(f"Scene/MJCF file not found: {scene_path}")

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    if model.nq != 17 or model.nv != 16 or model.njnt != 11 or model.nbody != 12:
        raise ValueError(
            f"Unexpected MJCF dimensions in {scene_path}: "
            f"nq={model.nq}, nv={model.nv}, njnt={model.njnt}, nbody={model.nbody} "
            "(expected nq=17, nv=16, njnt=11, nbody=12)."
        )
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Joint 0 in BoxMini MJCF must be mjJNT_FREE.")

    jnt_names = tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, model.njnt)
    )
    if jnt_names != BOXMINI_JOINT_NAMES:
        raise ValueError(f"Joint order mismatch: got {jnt_names}, expected {BOXMINI_JOINT_NAMES}")

    body_names = tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)
    )
    if body_names != BOXMINI_BODY_NAMES:
        raise ValueError(f"Body order mismatch: got {body_names}, expected {BOXMINI_BODY_NAMES}")

    return model


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate of wxyz quaternion array (..., 4)."""
    return q * np.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of wxyz quaternion arrays (..., 4)."""
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_geodesic_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Exact geodesic angle in radians between wxyz quaternions using atan2."""
    u1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    u2 = q2 / np.linalg.norm(q2, axis=-1, keepdims=True)
    dq = quat_mul(u1, quat_conjugate(u2))
    return 2.0 * np.arctan2(np.linalg.norm(dq[..., 1:4], axis=-1), np.abs(dq[..., 0]))


def axis_angle_from_quat(q: np.ndarray, eps: float = 1.0e-6) -> np.ndarray:
    """Convert unit wxyz quaternions (..., 4) to shortest-arc rotation vectors (..., 3)."""
    u = q / np.linalg.norm(q, axis=-1, keepdims=True)
    u = np.where(u[..., 0:1] < 0.0, -u, u)
    mag = np.linalg.norm(u[..., 1:4], axis=-1)
    half_angle = np.arctan2(mag, u[..., 0])
    angle = 2.0 * half_angle
    large = np.abs(angle) > eps
    safe_angle = np.where(large, angle, 1.0)
    sin_half_over_angle = np.where(
        large,
        np.sin(half_angle) / safe_angle,
        0.5 - (angle * angle) / 48.0,
    )
    return u[..., 1:4] / sin_half_over_angle[..., None]


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world-frame 3-vectors into body frame: R(q)^T v for unit wxyz quaternions."""
    u = q_wxyz / np.linalg.norm(q_wxyz, axis=-1, keepdims=True)
    w = u[..., 0:1]
    xyz = u[..., 1:4]
    t = 2.0 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


def verify_clip(
    npz_path: Path,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    csv_dir: Path | None = None,
) -> ClipMetrics:
    """Run full mathematical verification on a single BoxMini .npz clip."""
    fail_placeholder = lambda msg: ClipMetrics(
        name=npz_path.stem,
        path=npz_path,
        frames=0,
        fps=0.0,
        schema_ok=False,
        quat_norm_err=float("inf"),
        jnt_min_margin=float("-inf"),
        fk_pos_err=float("inf"),
        fk_quat_err=float("inf"),
        obj_vel_err=float("inf"),
        fd_lin_rms=float("inf"),
        fd_lin_max=float("inf"),
        fd_ang_rms=float("inf"),
        fd_ang_max=float("inf"),
        csv_err=float("inf") if csv_dir is not None else None,
        passed=False,
        reason=msg,
    )

    with np.load(npz_path, allow_pickle=False) as z:
        missing = [k for k in REQUIRED_NPZ_KEYS if k not in z.files]
        if missing:
            return fail_placeholder(f"missing keys: {missing}")

        fps_arr = np.asarray(z["fps"], dtype=np.float64).reshape(-1)
        if fps_arr.size != 1 or not np.isfinite(fps_arr[0]) or fps_arr[0] <= 0.0:
            return fail_placeholder(f"invalid fps: {z['fps']!r}")
        fps = float(fps_arr[0])

        jnt_names = tuple(str(s) for s in np.asarray(z["joint_names"]).tolist())
        body_names = tuple(str(s) for s in np.asarray(z["body_names"]).tolist())
        if jnt_names != BOXMINI_JOINT_NAMES:
            return fail_placeholder(f"joint_names mismatch: {jnt_names}")
        if body_names != BOXMINI_BODY_NAMES:
            return fail_placeholder(f"body_names mismatch: {body_names}")

        joint_pos = np.asarray(z["joint_pos"], dtype=np.float64)
        joint_vel = np.asarray(z["joint_vel"], dtype=np.float64)
        body_pos_w = np.asarray(z["body_pos_w"], dtype=np.float64)
        body_quat_w = np.asarray(z["body_quat_w"], dtype=np.float64)
        body_lin_vel_w = np.asarray(z["body_lin_vel_w"], dtype=np.float64)
        body_ang_vel_w = np.asarray(z["body_ang_vel_w"], dtype=np.float64)

    if joint_pos.ndim != 2 or joint_pos.shape[1] != NUM_JOINTS or joint_pos.shape[0] < 3:
        return fail_placeholder(f"invalid joint_pos shape: {joint_pos.shape}")

    num_frames = int(joint_pos.shape[0])
    expected_shapes = {
        "joint_vel": (num_frames, NUM_JOINTS),
        "body_pos_w": (num_frames, NUM_BODIES, 3),
        "body_quat_w": (num_frames, NUM_BODIES, 4),
        "body_lin_vel_w": (num_frames, NUM_BODIES, 3),
        "body_ang_vel_w": (num_frames, NUM_BODIES, 3),
    }
    arrays = {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "body_lin_vel_w": body_lin_vel_w,
        "body_ang_vel_w": body_ang_vel_w,
    }
    for key, exp_shape in expected_shapes.items():
        if arrays[key].shape != exp_shape:
            return fail_placeholder(f"{key} shape {arrays[key].shape} != {exp_shape}")
    for key, arr in arrays.items():
        if not np.all(np.isfinite(arr)):
            return fail_placeholder(f"{key} contains NaN/Inf")

    quat_norms = np.linalg.norm(body_quat_w, axis=-1)
    quat_norm_err = float(np.max(np.abs(quat_norms - 1.0)))

    jnt_lo = model.jnt_range[1 : 1 + NUM_JOINTS, 0]
    jnt_hi = model.jnt_range[1 : 1 + NUM_JOINTS, 1]
    margin_lo = float(np.min(joint_pos - jnt_lo[None, :]))
    margin_hi = float(np.min(jnt_hi[None, :] - joint_pos))
    jnt_min_margin = min(margin_lo, margin_hi)

    # Exact MuJoCo FK and mj_objectVelocity check across every frame
    root_ang_vel_b = quat_rotate_inverse(body_quat_w[:, 0], body_ang_vel_w[:, 0])
    vel6 = np.zeros(6, dtype=np.float64)
    fk_pos_err = 0.0
    fk_quat_err = 0.0
    obj_vel_err = 0.0

    for t in range(num_frames):
        data.qpos[0:3] = body_pos_w[t, 0]
        data.qpos[3:7] = body_quat_w[t, 0]
        data.qpos[7:17] = joint_pos[t]

        data.qvel[0:3] = body_lin_vel_w[t, 0]
        data.qvel[3:6] = root_ang_vel_b[t]
        data.qvel[6:16] = joint_vel[t]

        mujoco.mj_forward(model, data)

        pos_diff = float(np.max(np.abs(data.xpos[1:] - body_pos_w[t])))
        quat_diff = float(np.max(quat_geodesic_angle(data.xquat[1:], body_quat_w[t])))
        if pos_diff > fk_pos_err:
            fk_pos_err = pos_diff
        if quat_diff > fk_quat_err:
            fk_quat_err = quat_diff

        for b in range(1, model.nbody):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, b, vel6, 0)
            w_diff = float(np.max(np.abs(vel6[0:3] - body_ang_vel_w[t, b - 1])))
            v_diff = float(np.max(np.abs(vel6[3:6] - body_lin_vel_w[t, b - 1])))
            if w_diff > obj_vel_err:
                obj_vel_err = w_diff
            if v_diff > obj_vel_err:
                obj_vel_err = v_diff

    # Independent central finite-difference consistency on interior frames 1..T-2
    dt = 1.0 / fps
    fd_lin = (body_pos_w[2:] - body_pos_w[:-2]) / (2.0 * dt)
    lin_err_norm = np.linalg.norm(fd_lin - body_lin_vel_w[1:-1], axis=-1)
    fd_lin_max = float(np.max(lin_err_norm))
    fd_lin_rms = float(np.sqrt(np.mean(lin_err_norm * lin_err_norm)))

    q_rel = quat_mul(body_quat_w[2:], quat_conjugate(body_quat_w[:-2]))
    fd_ang = axis_angle_from_quat(q_rel) / (2.0 * dt)
    ang_err_norm = np.linalg.norm(fd_ang - body_ang_vel_w[1:-1], axis=-1)
    fd_ang_max = float(np.max(ang_err_norm))
    fd_ang_rms = float(np.sqrt(np.mean(ang_err_norm * ang_err_norm)))

    # Optional CSV parity check
    csv_err: float | None = None
    reasons: list[str] = []
    if csv_dir is not None:
        csv_path = csv_dir / f"{npz_path.stem}.csv"
        if not csv_path.is_file():
            csv_err = float("inf")
            reasons.append(f"missing CSV: {csv_path.name}")
        else:
            raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float64, ndmin=2)
            if raw.shape != (num_frames, CSV_COLS) or not np.all(np.isfinite(raw)):
                csv_err = float("inf")
                reasons.append(f"bad CSV shape/finite: {raw.shape}")
            else:
                err_pos = float(np.max(np.abs(body_pos_w[:, 0] - raw[:, 0:3])))
                err_jnt = float(np.max(np.abs(joint_pos - raw[:, 7:17])))
                rq_wxyz = raw[:, [6, 3, 4, 5]]
                rq_wxyz = rq_wxyz / np.linalg.norm(rq_wxyz, axis=-1, keepdims=True)
                rq_aligned = np.where(
                    np.sum(rq_wxyz * body_quat_w[:, 0], axis=-1, keepdims=True) < 0.0,
                    -rq_wxyz,
                    rq_wxyz,
                )
                err_quat = float(np.max(np.abs(body_quat_w[:, 0] - rq_aligned)))
                csv_err = max(err_pos, err_quat, err_jnt)

    if quat_norm_err >= TOL_QUAT_NORM:
        reasons.append(f"quat_norm={quat_norm_err:.2e}")
    if jnt_min_margin < -TOL_JNT_LIMIT:
        reasons.append(f"jnt_margin={jnt_min_margin:.2e}")
    if fk_pos_err >= TOL_FK_POS:
        reasons.append(f"fk_pos={fk_pos_err:.2e}")
    if fk_quat_err >= TOL_FK_QUAT_RAD:
        reasons.append(f"fk_quat={fk_quat_err:.2e}")
    if obj_vel_err >= TOL_OBJ_VEL:
        reasons.append(f"obj_vel={obj_vel_err:.2e}")
    if fd_lin_rms >= TOL_FD_LIN_RMS or fd_lin_max >= TOL_FD_LIN_MAX:
        reasons.append(f"fd_lin={fd_lin_rms:.4f}/{fd_lin_max:.4f}")
    if fd_ang_rms >= TOL_FD_ANG_RMS or fd_ang_max >= TOL_FD_ANG_MAX:
        reasons.append(f"fd_ang={fd_ang_rms:.4f}/{fd_ang_max:.4f}")
    if csv_err is not None and csv_err >= TOL_CSV_PARITY:
        reasons.append(f"csv_err={csv_err:.2e}")

    return ClipMetrics(
        name=npz_path.stem,
        path=npz_path,
        frames=num_frames,
        fps=fps,
        schema_ok=True,
        quat_norm_err=quat_norm_err,
        jnt_min_margin=jnt_min_margin,
        fk_pos_err=fk_pos_err,
        fk_quat_err=fk_quat_err,
        obj_vel_err=obj_vel_err,
        fd_lin_rms=fd_lin_rms,
        fd_lin_max=fd_lin_max,
        fd_ang_rms=fd_ang_rms,
        fd_ang_max=fd_ang_max,
        csv_err=csv_err,
        passed=(len(reasons) == 0),
        reason="; ".join(reasons),
    )


def _fmt_pair(rms: float, mx: float) -> str:
    """Format (rms, max) into at most 10 chars (e.g. '.0019/.011')."""
    if not (np.isfinite(rms) and np.isfinite(mx)):
        return "   inf/inf"
    if rms < 1.0 and mx < 1.0:
        r_str = f"{rms:.4f}"[1:]
        m_str = f"{mx:.3f}"[1:]
        return f"{r_str}/{m_str}"
    return f"{rms:4.2f}/{mx:5.2f}"[:10]


def print_verification_report(results: Sequence[ClipMetrics], check_csv: bool) -> None:
    """Print compact verification tables strictly <= 70 columns wide."""
    if check_csv:
        hdr = "Clip                     T      FK   FDv(r/m)   FDw(r/m)     CSV   St"
    else:
        hdr = "Clip                     T      FK   FDv(r/m)   FDw(r/m)   St"
    sep = "-" * len(hdr)
    print(hdr)
    print(sep)

    for r in results:
        short = r.name if len(r.name) <= 21 else (r.name[:20] + "~")
        fk_worst = max(r.fk_pos_err, r.fk_quat_err, r.obj_vel_err)
        fk_str = f"{fk_worst:7.1e}" if np.isfinite(fk_worst) else "    inf"
        fdv_str = _fmt_pair(r.fd_lin_rms, r.fd_lin_max)
        fdw_str = _fmt_pair(r.fd_ang_rms, r.fd_ang_max)
        st = "PASS" if r.passed else "FAIL"
        if check_csv:
            c_val = r.csv_err if r.csv_err is not None else float("nan")
            csv_str = f"{c_val:7.1e}" if np.isfinite(c_val) else "    inf"
            print(f"{short:<21s} {r.frames:4d} {fk_str} {fdv_str:>10s} {fdw_str:>10s} {csv_str} {st:>4s}")
        else:
            print(f"{short:<21s} {r.frames:4d} {fk_str} {fdv_str:>10s} {fdw_str:>10s} {st:>4s}")
        if not r.passed and r.reason:
            print(f"  ! {r.reason}"[:70])
    print(sep)

    # Aggregate mathematical checks breakdown (<= 53 columns)
    n_bad_schema = sum(0 if r.schema_ok else 1 for r in results)
    w_qnorm = max(r.quat_norm_err for r in results)
    w_jmargin = min(r.jnt_min_margin for r in results)
    w_fk_pos = max(r.fk_pos_err for r in results)
    w_fk_quat = max(r.fk_quat_err for r in results)
    w_obj_vel = max(r.obj_vel_err for r in results)
    w_fdv_r = max(r.fd_lin_rms for r in results)
    w_fdv_m = max(r.fd_lin_max for r in results)
    w_fdw_r = max(r.fd_ang_rms for r in results)
    w_fdw_m = max(r.fd_ang_max for r in results)

    rows: list[tuple[str, str, str, bool]] = [
        ("Schema, shapes & finite", f"{n_bad_schema:d}", "0", n_bad_schema == 0),
        ("Quat unit |norm - 1|", f"{w_qnorm:.2e}", f"{TOL_QUAT_NORM:.0e}", w_qnorm < TOL_QUAT_NORM),
        ("Joint range min margin", f"{w_jmargin:+.2e}", f">={-TOL_JNT_LIMIT:.0e}", w_jmargin >= -TOL_JNT_LIMIT),
        ("MJ FK xpos |err| (m)", f"{w_fk_pos:.2e}", f"{TOL_FK_POS:.0e}", w_fk_pos < TOL_FK_POS),
        ("MJ FK xquat angle (rad)", f"{w_fk_quat:.2e}", f"{TOL_FK_QUAT_RAD:.0e}", w_fk_quat < TOL_FK_QUAT_RAD),
        ("MJ mj_objectVelocity |err|", f"{w_obj_vel:.2e}", f"{TOL_OBJ_VEL:.0e}", w_obj_vel < TOL_OBJ_VEL),
        (
            "FD lin_vel RMS/max (m/s)",
            _fmt_pair(w_fdv_r, w_fdv_m),
            ".01/.05",
            w_fdv_r < TOL_FD_LIN_RMS and w_fdv_m < TOL_FD_LIN_MAX,
        ),
        (
            "FD ang_vel RMS/max (rad/s)",
            _fmt_pair(w_fdw_r, w_fdw_m),
            ".03/.15",
            w_fdw_r < TOL_FD_ANG_RMS and w_fdw_m < TOL_FD_ANG_MAX,
        ),
    ]
    if check_csv:
        w_csv = max((r.csv_err if r.csv_err is not None else float("inf")) for r in results)
        rows.append(("CSV pos/quat/jnt parity", f"{w_csv:.2e}", f"{TOL_CSV_PARITY:.0e}", w_csv < TOL_CSV_PARITY))

    print("")
    chk_hdr = "Check                        Worst Val    Limit   St"
    chk_sep = "-" * len(chk_hdr)
    print(chk_hdr)
    print(chk_sep)
    for label, val_s, lim_s, ok in rows:
        print(f"{label:<26s} {val_s:>11s} {lim_s:>8s} {'PASS' if ok else 'FAIL':>4s}")
    print(chk_sep)

    n_pass = sum(1 for r in results if r.passed)
    total_frames = sum(r.frames for r in results)
    fps_disp = results[0].fps if results else 0.0
    print(f"Summary: {n_pass}/{len(results)} clips PASS ({total_frames} frames @ {fps_disp:.1f} Hz)")


def _populate_user_scn(
    user_scn: mujoco.MjvScene,
    body_pos_t: np.ndarray,
    body_lin_vel_t: np.ndarray,
    *,
    reset: bool = True,
) -> int:
    """Populate MjvScene with 11 body-origin spheres and linear-velocity arrows.

    Args:
        user_scn: Target MjvScene (e.g. viewer.user_scn or offscreen Renderer.scene).
        body_pos_t: Array of shape (11, 3) with world-frame body positions at frame t.
        body_lin_vel_t: Array of shape (11, 3) with world-frame body linear velocities.
        reset: If True, resets user_scn.ngeom = 0 before adding debug geoms; if False,
            appends onto existing geoms in user_scn (useful with mujoco.Renderer).

    Returns:
        Updated user_scn.ngeom count.
    """
    idx = 0 if reset else int(user_scn.ngeom)
    pos64 = np.ascontiguousarray(body_pos_t, dtype=np.float64)
    vel64 = np.ascontiguousarray(body_lin_vel_t, dtype=np.float64)
    n_bodies = pos64.shape[0]

    for b in range(n_bodies):
        if idx >= user_scn.maxgeom:
            break
        rgba = _RGBA_ROOT_SPHERE if b == 0 else _RGBA_BODY_SPHERE
        mujoco.mjv_initGeom(
            user_scn.geoms[idx],
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            _SPHERE_SIZE,
            pos64[b],
            _EYE9,
            rgba,
        )
        idx += 1

    for b in range(n_bodies):
        speed = float(np.linalg.norm(vel64[b]))
        if speed > VEL_MIN_SPEED and idx < user_scn.maxgeom:
            rgba = _RGBA_FOOT_ARROW if b in FOOT_BODY_INDICES else _RGBA_LINK_ARROW
            p_from = pos64[b]
            p_to = p_from + VEL_ARROW_SCALE * vel64[b]
            mujoco.mjv_initGeom(
                user_scn.geoms[idx],
                int(mujoco.mjtGeom.mjGEOM_ARROW),
                _ZERO3,
                _ZERO3,
                _EYE9,
                rgba,
            )
            mujoco.mjv_connector(
                user_scn.geoms[idx],
                int(mujoco.mjtGeom.mjGEOM_ARROW),
                VEL_ARROW_WIDTH,
                p_from,
                p_to,
            )
            idx += 1

    user_scn.ngeom = idx
    return idx


def _load_clip_payloads(paths: Sequence[Path]) -> list[dict[str, np.ndarray | float | str]]:
    """Load verified .npz arrays into memory for smooth real-time playback."""
    clips: list[dict[str, np.ndarray | float | str]] = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            fps = float(np.asarray(z["fps"], dtype=np.float64).reshape(-1)[0])
            bp = np.asarray(z["body_pos_w"], dtype=np.float64)
            bq = np.asarray(z["body_quat_w"], dtype=np.float64)
            bv = np.asarray(z["body_lin_vel_w"], dtype=np.float64)
            bw = np.asarray(z["body_ang_vel_w"], dtype=np.float64)
            jp = np.asarray(z["joint_pos"], dtype=np.float64)
            jv = np.asarray(z["joint_vel"], dtype=np.float64)
            clips.append(
                {
                    "name": p.stem,
                    "fps": fps,
                    "frames": int(jp.shape[0]),
                    "body_pos_w": bp,
                    "body_quat_w": bq,
                    "body_lin_vel_w": bv,
                    "root_ang_vel_b": quat_rotate_inverse(bq[:, 0], bw[:, 0]),
                    "joint_pos": jp,
                    "joint_vel": jv,
                }
            )
    return clips


def _apply_clip_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    clip: dict[str, np.ndarray | float | str],
    t: int,
) -> None:
    """Write clip frame t into MjData and run mj_forward."""
    bp = clip["body_pos_w"]  # type: ignore[assignment]
    bq = clip["body_quat_w"]  # type: ignore[assignment]
    bv = clip["body_lin_vel_w"]  # type: ignore[assignment]
    wb = clip["root_ang_vel_b"]  # type: ignore[assignment]
    jp = clip["joint_pos"]  # type: ignore[assignment]
    jv = clip["joint_vel"]  # type: ignore[assignment]

    data.qpos[0:3] = bp[t, 0]  # type: ignore[index]
    data.qpos[3:7] = bq[t, 0]  # type: ignore[index]
    data.qpos[7:17] = jp[t]  # type: ignore[index]
    data.qvel[0:3] = bv[t, 0]  # type: ignore[index]
    data.qvel[3:6] = wb[t]  # type: ignore[index]
    data.qvel[6:16] = jv[t]  # type: ignore[index]
    mujoco.mj_forward(model, data)


def _configure_tracking_cam(cam: mujoco.MjvCamera, model: mujoco.MjModel) -> None:
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = model.body("base_link").id
    cam.distance = 0.45
    cam.elevation = -18.0
    cam.azimuth = 135.0


def _drive_passive_handle(
    viewer: mj_viewer.Handle,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    clips: Sequence[dict[str, np.ndarray | float | str]],
    nav_state: dict[str, int],
) -> None:
    """Drive kinematic playback and user_scn overlays through a viewer Handle."""
    with viewer.lock():
        _configure_tracking_cam(viewer.cam, model)

    clip_idx = 0
    frame_idx = 0

    while viewer.is_running():
        t_start = time.perf_counter()

        delta = nav_state["delta"]
        if delta != 0:
            nav_state["delta"] = 0
            clip_idx = (clip_idx + delta) % len(clips)
            frame_idx = 0
        if nav_state["reset"]:
            nav_state["reset"] = 0
            frame_idx = 0

        clip = clips[clip_idx]
        fps = float(clip["fps"])  # type: ignore[arg-type]
        n_frames = int(clip["frames"])  # type: ignore[arg-type]
        dt = 1.0 / fps

        bp = clip["body_pos_w"]  # type: ignore[assignment]
        bv = clip["body_lin_vel_w"]  # type: ignore[assignment]

        with viewer.lock():
            _apply_clip_frame(model, data, clip, frame_idx)
            if viewer.user_scn is not None:
                _populate_user_scn(viewer.user_scn, bp[frame_idx], bv[frame_idx])  # type: ignore[index]

        root_speed = float(np.linalg.norm(bv[frame_idx, 0]))  # type: ignore[index]
        viewer.set_texts(
            (
                mujoco.mjtFontScale.mjFONTSCALE_150,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "Clip\nFrame\nRoot |v|",
                f"{clip['name']} ({clip_idx + 1}/{len(clips)})\n"
                f"{frame_idx + 1}/{n_frames} ({frame_idx / fps:.2f}s)\n"
                f"{root_speed:.3f} m/s",
            )
        )
        viewer.sync()

        sim = viewer._get_sim()
        is_running_sim = True if sim is None else bool(getattr(sim, "run", 1))
        if is_running_sim:
            frame_idx += 1
            if frame_idx >= n_frames:
                frame_idx = 0
                clip_idx = (clip_idx + 1) % len(clips)

        rem = dt - (time.perf_counter() - t_start)
        if rem > 0.0:
            time.sleep(rem)


def play_clips(model: mujoco.MjModel, paths: Sequence[Path]) -> None:
    """Open interactive MuJoCo viewer with 3D spheres and velocity arrows on macOS & Linux."""
    clips = _load_clip_payloads(paths)
    data = mujoco.MjData(model)
    _apply_clip_frame(model, data, clips[0], 0)

    nav_state = {"delta": 0, "reset": 0}

    def _key_cb(keycode: int) -> None:
        if keycode in (262, ord("]")):  # Right arrow or ']'
            nav_state["delta"] += 1
        elif keycode in (263, ord("[")):  # Left arrow or '['
            nav_state["delta"] -= 1
        elif keycode in (ord("r"), ord("R")):
            nav_state["reset"] = 1

    print(
        f"\nPlaying {len(clips)} clip(s) in MuJoCo Viewer "
        "(Space: pause, [/] or Left/Right: prev/next clip)..."
    )

    # 1. Try standard launch_passive (works on Linux/Windows, and macOS under mjpython).
    try:
        with mj_viewer.launch_passive(model, data, key_callback=_key_cb) as viewer:
            _drive_passive_handle(viewer, model, data, clips, nav_state)
        return
    except RuntimeError:
        pass

    # 2. macOS standard `uv run` fallback (without mjpython):
    # Cocoa/GLFW requires render_loop() on the main thread, while _Simulate only copies
    # user_scn geoms when run_physics_thread=False (is_passive_=True). Running
    # _launch_internal(..., run_physics_thread=False, handle_return=...) on the main thread
    # with our playback worker on a daemon thread satisfies both constraints cleanly.
    if hasattr(mj_viewer, "_launch_internal"):
        handle_q: queue.Queue[mj_viewer.Handle] = queue.Queue(maxsize=1)

        def _worker() -> None:
            try:
                viewer_handle = handle_q.get(timeout=15.0)
            except queue.Empty:
                return
            _drive_passive_handle(viewer_handle, model, data, clips, nav_state)

        worker_thread = threading.Thread(target=_worker, daemon=True)
        worker_thread.start()
        mj_viewer._launch_internal(
            model,
            data,
            run_physics_thread=False,
            handle_return=handle_q,
            key_callback=_key_cb,
        )
        worker_thread.join(timeout=2.0)
        return

    # 3. Last-resort fallback to public mj_viewer.launch if internals ever change.
    total_frames = sum(int(c["frames"]) for c in clips)

    def _sample_global_frame(step: int) -> tuple[dict[str, np.ndarray | float | str], int]:
        rem = step % total_frames
        for c in clips:
            nf = int(c["frames"])  # type: ignore[arg-type]
            if rem < nf:
                return c, rem
            rem -= nf
        return clips[-1], 0

    user_scns: list[mujoco.MjvScene] = []
    cams: list[mujoco.MjvCamera] = []
    orig_init = mj_viewer._Simulate.__init__
    orig_reload = mj_viewer._reload

    def _kinematic_cb(m: mujoco.MjModel, d: mujoco.MjData) -> None:
        fps0 = float(clips[0]["fps"])  # type: ignore[arg-type]
        clip_cur, f_idx = _sample_global_frame(int(d.time * fps0))
        _apply_clip_frame(m, d, clip_cur, f_idx)
        if user_scns:
            bp = clip_cur["body_pos_w"]  # type: ignore[assignment]
            bv = clip_cur["body_lin_vel_w"]  # type: ignore[assignment]
            _populate_user_scn(user_scns[-1], bp[f_idx], bv[f_idx])  # type: ignore[index]

    def _tracking_init(self, cam, opt, pert, user_scn, *a, **kw):
        cams.append(cam)
        if user_scn is None:
            user_scn = mujoco.MjvScene(model, mj_viewer._Simulate.MAX_GEOM)
        user_scns.append(user_scn)
        orig_init(self, cam, opt, pert, user_scn, *a, **kw)

    def _tracking_reload(simulate, loader, notify_loaded=None):
        res = orig_reload(simulate, loader, notify_loaded)
        if res is not None and cams:
            m_loaded, _ = res
            _configure_tracking_cam(cams[-1], m_loaded)
        return res

    mujoco.set_mjcb_control(_kinematic_cb)
    mj_viewer._Simulate.__init__ = _tracking_init
    mj_viewer._reload = _tracking_reload
    try:
        mj_viewer.launch(model, data)
    finally:
        mj_viewer._Simulate.__init__ = orig_init
        mj_viewer._reload = orig_reload
        mujoco.set_mjcb_control(None)


def resolve_npz_files(npz_path: Path) -> list[Path]:
    """Resolve a single .npz file or a directory of *.npz files."""
    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ path does not exist: {npz_path}")
    if npz_path.is_file():
        if npz_path.suffix != ".npz":
            raise ValueError(f"Expected a .npz file, got: {npz_path}")
        return [npz_path]
    files = sorted(npz_path.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No *.npz files found in directory: {npz_path}")
    return files


def select_play_clips(npz_files: Sequence[Path], play_arg: str) -> list[Path]:
    """Filter verified .npz files according to --play [clip_name]."""
    if play_arg == "all":
        return list(npz_files)
    target = play_arg[:-4] if play_arg.endswith(".npz") else play_arg
    matched = [p for p in npz_files if p.stem == target]
    if not matched:
        avail = ", ".join(p.stem for p in npz_files)
        raise FileNotFoundError(f"Clip {play_arg!r} not found. Available clips: {avail}")
    return matched


def parse_args(argv: Sequence[str] | None = None) -> tuple[Path, Path | None, str | None, Path]:
    parser = argparse.ArgumentParser(
        description="Verify BoxMini MotionLoader .npz files and optionally replay in MuJoCo Viewer."
    )
    parser.add_argument(
        "--version",
        choices=("v2",),
        default=None,
        help="BoxMini model revision shorthand (defaults npz_path and --scene when omitted).",
    )
    parser.add_argument(
        "npz_path",
        nargs="?",
        type=Path,
        help="Path to a directory of *.npz files or a single .npz file.",
    )
    parser.add_argument(
        "-d",
        "--npz-path",
        dest="npz_path_opt",
        type=Path,
        help="Path to a directory of *.npz files or a single .npz file.",
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=None,
        help="Optional directory of source *.csv files for float32 parity verification.",
    )
    parser.add_argument(
        "--play",
        nargs="?",
        const="all",
        default=None,
        metavar="CLIP_NAME",
        help="Open MuJoCo viewer after verification (omit name to loop all clips, or pass clip stem).",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=None,
        help=f"Path to MuJoCo XML scene/model (default: sim/<version>/scene.xml, or {DEFAULT_SCENE_PATH}).",
    )

    args = parser.parse_args(argv)

    if args.npz_path is not None and args.npz_path_opt is not None:
        parser.error("Specify NPZ path either positionally or via -d/--npz-path, not both.")

    ver = args.version or DEFAULT_ROBOT_VERSION
    scene_path = args.scene if args.scene is not None else (REPO_ROOT / "sim" / ver / "scene.xml")
    target_path = args.npz_path_opt if args.npz_path_opt is not None else args.npz_path
    if target_path is None and args.version is not None:
        target_path = REPO_ROOT / "sim2real" / "data" / "motions" / ver
    if target_path is None:
        parser.error(
            "NPZ path is required (pass --version v2, <dir_or_file.npz>, or -d/--npz-path <dir_or_file.npz>)."
        )

    return target_path, args.csv_dir, args.play, scene_path


def main(argv: Sequence[str] | None = None) -> None:
    npz_path, csv_dir, play_arg, scene_path = parse_args(argv)
    if csv_dir is not None and not csv_dir.is_dir():
        raise NotADirectoryError(f"--csv-dir does not exist or is not a directory: {csv_dir}")

    npz_files = resolve_npz_files(npz_path)
    model = load_scene_model(scene_path)
    data = mujoco.MjData(model)

    results = [verify_clip(p, model, data, csv_dir=csv_dir) for p in npz_files]
    print_verification_report(results, check_csv=(csv_dir is not None))

    if not all(r.passed for r in results):
        sys.exit(1)

    if play_arg is not None:
        play_paths = select_play_clips(npz_files, play_arg)
        play_clips(model, play_paths)


if __name__ == "__main__":
    main()
