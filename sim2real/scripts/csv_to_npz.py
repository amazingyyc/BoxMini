# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["mujoco", "numpy"]
# ///
"""Batch-convert BoxMini 50 Hz reference motion CSVs into mjlab / SuperMimic MotionLoader .npz files.

Each input CSV (no header, shape (T, 17) at 50 Hz) has columns:
  - cols 0:3   : root_pos in world frame (m)
  - cols 3:7   : root_quat in xyzw order (converted to unit wxyz with hemisphere continuity)
  - cols 7:17  : 10 hinge joint angles (rad) in sim/<version>/boxmini.xml joint order

Kinematics and link-origin velocities are evaluated purely via MuJoCo forward kinematics
(mujoco.mj_forward, never mj_step) in float64 and saved as float32 arrays.

Usage:
    uv run sim2real/scripts/csv_to_npz.py --version v2
    uv run sim2real/scripts/csv_to_npz.py sim/motion/boxmini_v2 sim2real/data/motions/v2 --xml sim/v2/boxmini.xml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROBOT_VERSION = "v2"
DEFAULT_XML_PATH = REPO_ROOT / "sim" / DEFAULT_ROBOT_VERSION / "boxmini.xml"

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

NUM_JOINTS = len(BOXMINI_JOINT_NAMES)
NUM_BODIES = len(BOXMINI_BODY_NAMES)
CSV_COLS = 7 + NUM_JOINTS


def load_boxmini_model(xml_path: Path) -> mujoco.MjModel:
    """Load BoxMini MJCF and verify DOF/joint/body layout matches CSV and MotionLoader order."""
    if not xml_path.is_file():
        raise FileNotFoundError(f"MJCF file not found: {xml_path}")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    if model.nq != 17 or model.nv != 16 or model.njnt != 11 or model.nbody != 12:
        raise ValueError(
            f"Unexpected model dimensions in {xml_path}: "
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

    world_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, 0)
    body_names = tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)
    )
    if world_name != "world" or body_names != BOXMINI_BODY_NAMES:
        raise ValueError(
            f"Body order mismatch: got world={world_name!r}, bodies={body_names}, "
            f"expected {BOXMINI_BODY_NAMES}"
        )
    return model


def quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert quaternion array (..., 4) from xyzw to wxyz order."""
    return q_xyzw[..., [3, 0, 1, 2]]


def normalize_and_enforce_hemisphere(q_wxyz: np.ndarray) -> np.ndarray:
    """Normalize wxyz quaternions to unit length and enforce temporal hemisphere continuity."""
    norms = np.linalg.norm(q_wxyz, axis=-1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError("Encountered near-zero quaternion norm in CSV.")
    q = q_wxyz / norms
    if q[0, 0] < 0.0:
        q[0] = -q[0]
    for t in range(1, q.shape[0]):
        if float(np.dot(q[t - 1], q[t])) < 0.0:
            q[t] = -q[t]
    return q


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate of wxyz quaternion(s)."""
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


def axis_angle_from_quat(q: np.ndarray, eps: float = 1.0e-6) -> np.ndarray:
    """Convert unit wxyz quaternions (..., 4) to axis-angle rotation vectors (..., 3).

    Matches mjlab.utils.lab_api.math.axis_angle_from_quat exactly.
    """
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., 0:1] < 0.0, -q, q)
    mag = np.linalg.norm(q[..., 1:], axis=-1)
    half_angle = np.arctan2(mag, q[..., 0])
    angle = 2.0 * half_angle
    large = np.abs(angle) > eps
    safe_angle = np.where(large, angle, 1.0)
    sin_half_over_angle = np.where(
        large,
        np.sin(half_angle) / safe_angle,
        0.5 - (angle * angle) / 48.0,
    )
    return q[..., 1:] / sin_half_over_angle[..., None]


def so3_derivative(q_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """Central SO(3) angular velocity in world frame; first and last samples repeated."""
    n = q_wxyz.shape[0]
    if n < 3:
        raise ValueError(f"Motion clip must have at least 3 frames for central SO(3) derivative, got {n}.")
    q_prev, q_next = q_wxyz[:-2], q_wxyz[2:]
    q_rel = quat_mul(q_next, quat_conjugate(q_prev))
    omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
    return np.concatenate([omega[:1], omega, omega[-1:]], axis=0)


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world-frame 3-vectors into the body frame: R(q)^T v for unit wxyz quaternions."""
    w = q_wxyz[..., 0:1]
    u = q_wxyz[..., 1:4]
    t = 2.0 * np.cross(u, v)
    return v - w * t + np.cross(u, t)


def detect_model_version(xml_path: Path) -> str:
    """Infer robot model version from sibling model_report.json or parent directory name."""
    report_path = xml_path.parent / "model_report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            layout = report.get("cad_layout")
            if isinstance(layout, str) and layout:
                return layout
        except (OSError, ValueError):
            pass
    return xml_path.parent.name


def convert_csv_clip(
    csv_path: Path,
    out_path: Path,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    fps: float = 50.0,
    model_version: str = DEFAULT_ROBOT_VERSION,
) -> int:
    """Convert a single BoxMini CSV clip to an mjlab-compatible .npz file. Returns frame count."""
    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float64, ndmin=2)
    if raw.ndim != 2 or raw.shape[1] != CSV_COLS:
        raise ValueError(f"{csv_path}: expected shape (T, {CSV_COLS}), got {raw.shape}")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{csv_path}: contains NaN or Inf values.")

    num_frames = raw.shape[0]
    if num_frames < 3:
        raise ValueError(f"{csv_path}: expected at least 3 frames, got {num_frames}")

    dt = 1.0 / fps
    root_pos = raw[:, 0:3]
    root_quat_wxyz = normalize_and_enforce_hemisphere(quat_xyzw_to_wxyz(raw[:, 3:7]))
    joint_pos = raw[:, 7:17]

    root_lin_vel_w = np.gradient(root_pos, dt, axis=0)
    joint_vel = np.gradient(joint_pos, dt, axis=0)
    root_ang_vel_w = so3_derivative(root_quat_wxyz, dt)

    # MuJoCo freejoint qvel uses world-frame linear velocity [0:3] and body-frame angular velocity [3:6].
    root_ang_vel_b = quat_rotate_inverse(root_quat_wxyz, root_ang_vel_w)

    body_pos_w = np.empty((num_frames, NUM_BODIES, 3), dtype=np.float64)
    body_quat_w = np.empty((num_frames, NUM_BODIES, 4), dtype=np.float64)
    body_lin_vel_w = np.empty((num_frames, NUM_BODIES, 3), dtype=np.float64)
    body_ang_vel_w = np.empty((num_frames, NUM_BODIES, 3), dtype=np.float64)

    root_body_id = int(model.jnt_bodyid[0])  # body 1 ("base_link")

    for t in range(num_frames):
        data.qpos[0:3] = root_pos[t]
        data.qpos[3:7] = root_quat_wxyz[t]
        data.qpos[7:17] = joint_pos[t]

        data.qvel[0:3] = root_lin_vel_w[t]
        data.qvel[3:6] = root_ang_vel_b[t]
        data.qvel[6:16] = joint_vel[t]

        mujoco.mj_forward(model, data)

        body_pos_w[t] = data.xpos[1:]
        body_quat_w[t] = data.xquat[1:]

        # Transform MuJoCo spatial velocity cvel (referenced at subtree_com[root]) to each link origin xpos.
        cvel = data.cvel[1:]
        offset = data.subtree_com[root_body_id][None, :] - data.xpos[1:]
        body_lin_vel_w[t] = cvel[:, 3:6] - np.cross(cvel[:, 0:3], offset)
        body_ang_vel_w[t] = cvel[:, 0:3]

    if not np.allclose(body_lin_vel_w[:, 0], root_lin_vel_w, atol=1e-10, rtol=1e-10):
        raise AssertionError(f"{csv_path}: root link linear velocity parity check failed.")
    if not np.allclose(body_ang_vel_w[:, 0], root_ang_vel_w, atol=1e-10, rtol=1e-10):
        raise AssertionError(f"{csv_path}: root link angular velocity parity check failed.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        fps=np.array([fps], dtype=np.float32),
        joint_pos=joint_pos.astype(np.float32),
        joint_vel=joint_vel.astype(np.float32),
        body_pos_w=body_pos_w.astype(np.float32),
        body_quat_w=body_quat_w.astype(np.float32),
        body_lin_vel_w=body_lin_vel_w.astype(np.float32),
        body_ang_vel_w=body_ang_vel_w.astype(np.float32),
        joint_names=np.array(BOXMINI_JOINT_NAMES),
        body_names=np.array(BOXMINI_BODY_NAMES),
        model_version=np.array(model_version),
        model_body_pos=np.asarray(model.body_pos[1:], dtype=np.float32),
    )
    return num_frames


def parse_args(argv: list[str] | None = None) -> tuple[Path, Path, float, Path]:
    parser = argparse.ArgumentParser(
        description=(
            "Batch-convert BoxMini 50 Hz motion CSVs into mjlab / SuperMimic "
            "MotionLoader-compatible .npz files via MuJoCo forward kinematics."
        )
    )
    parser.add_argument(
        "--version",
        choices=("v2",),
        default=None,
        help=(
            "BoxMini model revision shorthand (populates default input-dir, output-dir, "
            "and --xml when not explicitly specified)."
        ),
    )
    parser.add_argument(
        "csv_dir",
        nargs="?",
        type=Path,
        help="Input directory containing *.csv motion files.",
    )
    parser.add_argument(
        "npz_dir",
        nargs="?",
        type=Path,
        help="Output directory for converted *.npz files.",
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        dest="input_dir_opt",
        type=Path,
        help="Input directory containing *.csv motion files (alternative to positional csv_dir).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        dest="output_dir_opt",
        type=Path,
        help="Output directory for converted *.npz files (alternative to positional npz_dir).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=50.0,
        help="Motion frame rate in Hz (default: 50.0).",
    )
    parser.add_argument(
        "--xml",
        type=Path,
        default=None,
        help=f"Path to BoxMini MJCF XML (default: sim/<version>/boxmini.xml, or {DEFAULT_XML_PATH}).",
    )

    args = parser.parse_args(argv)

    if args.csv_dir is not None and args.input_dir_opt is not None:
        parser.error("Specify input directory either positionally or via --input-dir, not both.")
    if args.npz_dir is not None and args.output_dir_opt is not None:
        parser.error("Specify output directory either positionally or via --output-dir, not both.")

    ver = args.version or DEFAULT_ROBOT_VERSION
    input_dir = args.input_dir_opt if args.input_dir_opt is not None else args.csv_dir
    output_dir = args.output_dir_opt if args.output_dir_opt is not None else args.npz_dir
    xml_path = args.xml if args.xml is not None else (REPO_ROOT / "sim" / ver / "boxmini.xml")

    if args.version is not None:
        if input_dir is None:
            input_dir = REPO_ROOT / "sim" / "motion" / f"boxmini_{ver}"
        if output_dir is None:
            output_dir = REPO_ROOT / "sim2real" / "data" / "motions" / ver

    if input_dir is None or output_dir is None:
        parser.error(
            "Specify --version v2 or pass both CSV input directory and NPZ output directory "
            "(usage: csv_to_npz.py --version v2 | csv_to_npz.py <csv_dir> <npz_dir> --xml <boxmini.xml>)."
        )
    if args.fps <= 0.0:
        parser.error(f"--fps must be positive, got {args.fps}.")

    return input_dir, output_dir, float(args.fps), xml_path


def main(argv: list[str] | None = None) -> None:
    input_dir, output_dir, fps, xml_path = parse_args(argv)

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input CSV directory does not exist: {input_dir}")

    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No *.csv files found in {input_dir}")

    model = load_boxmini_model(xml_path)
    model_version = detect_model_version(xml_path)
    data = mujoco.MjData(model)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_frames = 0
    for idx, csv_path in enumerate(csv_files, start=1):
        out_path = output_dir / f"{csv_path.stem}.npz"
        n_frames = convert_csv_clip(
            csv_path, out_path, model, data, fps=fps, model_version=model_version
        )
        total_frames += n_frames
        duration_s = (n_frames - 1) / fps
        print(
            f"[{idx:3d}/{len(csv_files)}] {csv_path.name:28s} -> {out_path.name:28s} "
            f"| {n_frames:4d} frames ({duration_s:5.2f} s @ {fps:.1f} Hz)"
        )

    print(
        f"Converted {len(csv_files)} clips ({total_frames} total frames, model={model_version}) "
        f"from {input_dir} to {output_dir}"
    )


if __name__ == "__main__":
    main()
