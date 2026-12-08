"""Export a trained BoxMini SuperMimic checkpoint to ONNX + NumPy deploy bundle.

Exports:
  - ``policy_motion.onnx``: single-encoder motion policy with baked-in
    ``obs_normalizer`` and ``goal_normalizers["motion"]``.
    Inputs : ``obs_history (1, H, 36)``, ``actor_goal (1, 260)``
    Output : ``action (1, 10)`` (raw policy output, pre-EMA / pre-scale)
  - ``deploy_bundle.npz``: all reference clips + servo/control metadata needed by
    ``real/scripts/deploy_policy.py`` on Radxa ZERO 3W (zero PyTorch/MuJoCo dependency).

Usage:
    uv run --project sim2real --with onnx --with onnxruntime python sim2real/scripts/export_onnx.py \\
        --ckpt sim2real/logs/v2_stand_walk/checkpoint.pt \\
        --out sim2real/logs/v2_stand_walk/deploy
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn

from src import (
    DEFAULT_ROBOT_VERSION,
    NUM_JOINTS,
    BoxMiniFK,
    GenCoordRepresentation,
    MotionLibrary,
    MultiEncoderAE,
    SimContext,
    robot_model_xml,
    robot_motion_dir,
)
from src.config import BOXMINI_JOINT_NAMES, EnvConfig
from src.models import TasksCfg, resolve_task_specs


class MotionPolicyOnnxWrapper(nn.Module):
    """Stateless ONNX-exportable wrapper around ``MultiEncoderAE`` motion encoder + decoder."""

    def __init__(self, actor: MultiEncoderAE) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(actor.obs_normalizer).cpu().eval()
        self.goal_normalizer = copy.deepcopy(actor.goal_normalizers["motion"]).cpu().eval()
        self.encoder = copy.deepcopy(actor.encoders["motion"]).cpu().eval()
        self.decoder = copy.deepcopy(actor.decoder).cpu().eval()

    def forward(self, obs_history: torch.Tensor, actor_goal: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.encoder(self.goal_normalizer(actor_goal)))
        hist_n = self.obs_normalizer(obs_history).flatten(start_dim=1)
        return self.decoder(torch.cat([z, hist_n], dim=-1))


def _resolve_motion_paths(
    saved_env_cfg: dict, override_motions: list[Path] | None
) -> list[Path] | Path:
    if override_motions:
        return override_motions[0] if len(override_motions) == 1 else override_motions
    mp = saved_env_cfg.get("motion_path")
    if isinstance(mp, list):
        return [Path(p) for p in mp]
    if isinstance(mp, str) and mp:
        return Path(mp)
    return robot_motion_dir(DEFAULT_ROBOT_VERSION)


def _read_xml_servo_custom(xml_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    q0 = (
        np.asarray(model.key_qpos[0, 7 : 7 + NUM_JOINTS], dtype=np.float32)
        if model.nkey > 0
        else np.zeros(NUM_JOINTS, dtype=np.float32)
    )
    jlim = np.asarray(model.jnt_range[1 : 1 + NUM_JOINTS], dtype=np.float32)

    def _get_custom(name: str, dtype: type) -> np.ndarray:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, name)
        if cid < 0:
            raise ValueError(f"Custom numeric {name!r} not found in {xml_path}")
        adr = int(model.numeric_adr[cid])
        sz = int(model.numeric_size[cid])
        return np.asarray(model.numeric_data[adr : adr + sz], dtype=dtype)

    servo_ids = _get_custom("servo_ids", np.int32)
    ticks_sign = _get_custom("servo_ticks_sign", np.int32)
    home_ticks = _get_custom("servo_home_ticks", np.int32)
    return q0, jlim, servo_ids, ticks_sign, home_ticks


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export BoxMini SuperMimic checkpoint to ONNX + NumPy deploy bundle."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to checkpoint.pt.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (defaults to <ckpt_dir>/deploy).",
    )
    parser.add_argument(
        "--motion",
        type=Path,
        nargs="+",
        default=None,
        help="Optional override .npz motion clip(s) or directory to pack into deploy_bundle.npz.",
    )
    parser.add_argument(
        "--xml",
        type=Path,
        default=None,
        help="Optional override boxmini.xml (defaults to sim/v2/boxmini.xml).",
    )
    args = parser.parse_args()

    if not args.ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    out_dir = args.out if args.out is not None else args.ckpt.parent / "deploy"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    env_cfg_d = bundle.get("env_cfg", {})
    run_cfg_d = bundle.get("runner_cfg", {})

    history_length = int(env_cfg_d.get("history_length", 10))
    num_goal_frames = int(env_cfg_d.get("num_goal_frames", 10))
    goal_frame_stride = int(env_cfg_d.get("goal_frame_stride", 5))
    action_scale = float(env_cfg_d.get("action_scale", 0.5))
    action_clamp = float(env_cfg_d.get("action_clamp", 4.0))
    action_ema_alpha = float(env_cfg_d.get("action_ema_alpha", 0.6))
    latent_dim = int(run_cfg_d.get("latent_dim", 32))
    actor_hidden_dims = tuple(int(x) for x in run_cfg_d.get("actor_hidden_dims", (512, 512, 256, 128)))
    slot_mix = dict(run_cfg_d.get("slot_mix", {"motion": 1.0, "velocity": 0.0}))

    xml_path = args.xml if args.xml is not None else robot_model_xml(DEFAULT_ROBOT_VERSION)
    q0_np, jlim_np, servo_ids, ticks_sign, home_ticks = _read_xml_servo_custom(xml_path)

    motion_paths = _resolve_motion_paths(env_cfg_d, args.motion)
    motion = MotionLibrary(
        motion_paths,
        device="cpu",
        num_goal_frames=num_goal_frames,
        goal_frame_stride=goal_frame_stride,
    )

    cfg = EnvConfig(
        history_length=history_length,
        num_goal_frames=num_goal_frames,
        goal_frame_stride=goal_frame_stride,
        action_scale=action_scale,
        action_clamp=action_clamp,
        action_ema_alpha=action_ema_alpha,
    )
    fk = BoxMiniFK(xml_path)
    rep = GenCoordRepresentation(
        cfg=cfg,
        fk=fk,
        default_joint_pos=torch.from_numpy(q0_np),
        joint_limits=torch.from_numpy(jlim_np),
        sim_context=SimContext(cfg.dr_ranges(), device="cpu"),
    )
    obs_dim = rep.proprio_obs_dim(NUM_JOINTS)
    task_specs = resolve_task_specs(TasksCfg(), rep, motion.actor_goal_dim, device="cpu")

    actor = MultiEncoderAE(
        obs_dim=obs_dim,
        action_dim=NUM_JOINTS,
        task_specs=task_specs,
        slot_mix=slot_mix,
        latent_dim=latent_dim,
        hidden_dims=actor_hidden_dims,
        history_length=history_length,
    )
    actor.load_state_dict(bundle["actor"])
    actor.eval()
    actor.set_slot_mix({"motion": 1.0, "velocity": 0.0})

    wrapper = MotionPolicyOnnxWrapper(actor).eval()
    dummy_hist = torch.randn(1, history_length, obs_dim, dtype=torch.float32)
    dummy_goal = torch.randn(1, motion.actor_goal_dim, dtype=torch.float32)

    onnx_path = out_dir / "policy_motion.onnx"
    with torch.no_grad():
        ref_out = wrapper(dummy_hist, dummy_goal).numpy()
        torch.onnx.export(
            wrapper,
            (dummy_hist, dummy_goal),
            str(onnx_path),
            input_names=["obs_history", "actor_goal"],
            output_names=["action"],
            opset_version=17,
            export_params=True,
            do_constant_folding=True,
            dynamo=False,
        )

    # Verify ONNXRuntime numerical parity if installed
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(
            None,
            {"obs_history": dummy_hist.numpy(), "actor_goal": dummy_goal.numpy()},
        )[0]
        max_err = float(np.max(np.abs(ref_out - ort_out)))
        if max_err > 1e-4:
            raise RuntimeError(f"ONNXRuntime parity check failed: max_err={max_err:.3e}")
        parity_str = f"ORT max_err={max_err:.2e} (PASS)"
    except ImportError:
        parity_str = "onnxruntime not installed locally (skipped parity check)"

    bundle_path = out_dir / "deploy_bundle.npz"
    np.savez(
        bundle_path,
        fps=np.array([motion.fps], dtype=np.float32),
        history_length=np.array([history_length], dtype=np.int32),
        num_goal_frames=np.array([num_goal_frames], dtype=np.int32),
        goal_frame_stride=np.array([goal_frame_stride], dtype=np.int32),
        action_scale=np.array([action_scale], dtype=np.float32),
        action_clamp=np.array([action_clamp], dtype=np.float32),
        action_ema_alpha=np.array([action_ema_alpha], dtype=np.float32),
        default_joint_pos=q0_np,
        joint_limits=jlim_np,
        joint_names=np.array(BOXMINI_JOINT_NAMES),
        servo_ids=servo_ids,
        servo_ticks_sign=ticks_sign,
        servo_home_ticks=home_ticks,
        clip_names=np.array(motion.clip_names),
        motion_starts=motion.motion_starts.numpy().astype(np.int32),
        motion_ends=motion.motion_ends.numpy().astype(np.int32),
        joint_pos=motion.joint_pos.numpy().astype(np.float32),
        joint_vel=motion.joint_vel.numpy().astype(np.float32),
        root_quat_w=motion.root_quat_w.numpy().astype(np.float32),
    )

    print(f"[Export] ONNX   -> {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB) | {parity_str}")
    print(
        f"[Export] Bundle -> {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB) | "
        f"clips={motion.clip_names} | ema={action_ema_alpha} scale={action_scale}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
