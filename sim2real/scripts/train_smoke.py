"""Step 3: Single-motion SuperMimic smoke training & verification for BoxMini.

Trains World Model + MultiEncoderAE + Critic end-to-end on a single walking clip
(``walk_fwd_medium.npz`` by default) and verifies closed-loop motion tracking.

Usage:
    uv run --project sim2real python sim2real/scripts/train_smoke.py
    uv run --project sim2real python sim2real/scripts/train_smoke.py --play
"""

from __future__ import annotations

import argparse
import copy
import queue
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer as mj_viewer
import numpy as np
import torch

from src import (
    DEFAULT_ROBOT_VERSION,
    REPO_ROOT,
    ROBOT_VERSIONS,
    ActorCriticPolicyLearnerCfg,
    BoxMiniSimEnv,
    EnvConfig,
    RunnerConfig,
    SuperMimicRunner,
    WorldModelLearnerCfg,
    build_actor_obs_dict,
    resolve_device,
    robot_motion_dir,
    robot_scene_xml,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BoxMini SuperMimic Step-3 single-clip smoke training."
    )
    parser.add_argument(
        "--version",
        choices=ROBOT_VERSIONS,
        default=DEFAULT_ROBOT_VERSION,
        help=f"BoxMini hardware revision (default: {DEFAULT_ROBOT_VERSION}).",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=None,
        help="Path to MuJoCo scene.xml (defaults to sim/<version>/scene.xml).",
    )
    parser.add_argument(
        "--motion",
        type=Path,
        nargs="+",
        default=None,
        help="Path(s) to .npz motion clip(s) or directory (defaults to sim2real/data/motions/<version>/walk_fwd_medium.npz).",
    )
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume weights from existing checkpoint in --log-dir before training.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Checkpoint/log directory (defaults to sim2real/logs/smoke_<version>_<motion>).",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Replay trained checkpoint in MuJoCo viewer instead of training.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Render trained policy vs side-by-side reference motion to an MP4 file.",
    )
    parser.add_argument(
        "--ghost-offset-y",
        type=float,
        default=0.0,
        help="Initial lateral Y offset (m) for semi-transparent reference robot (toggle with 'O').",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _create_ghost_model(
    base_model: mujoco.MjModel,
    rgba: tuple[float, float, float, float] = (0.30, 0.85, 1.00, 0.36),
) -> tuple[mujoco.MjModel, mujoco.MjData, mujoco.MjvOption, mujoco.MjvPerturb]:
    """Create a visual-only semi-transparent reference model for ``viewer.user_scn``."""
    ghost_model = copy.deepcopy(base_model)
    for g in range(ghost_model.ngeom):
        if ghost_model.geom_group[g] == 2 and ghost_model.geom_bodyid[g] > 0:
            ghost_model.geom_rgba[g] = rgba
        else:
            ghost_model.geom_rgba[g, 3] = 0.0

    ghost_data = mujoco.MjData(ghost_model)
    ghost_opt = mujoco.MjvOption()
    ghost_opt.geomgroup[:] = 0
    ghost_opt.geomgroup[2] = 1
    ghost_pert = mujoco.MjvPerturb()
    return ghost_model, ghost_data, ghost_opt, ghost_pert


def _drive_policy_viewer(
    viewer: mj_viewer.Handle,
    runner: SuperMimicRunner,
    play_env: BoxMiniSimEnv,
    mj_data: mujoco.MjData,
    nav_state: dict[str, int | float | bool],
) -> None:
    ghost_model, ghost_data, ghost_opt, ghost_pert = _create_ghost_model(
        play_env.base_model
    )
    motion = play_env.motion
    num_clips = int(motion.num_clips)
    clip_starts = motion.motion_starts.detach().cpu().numpy().astype(np.int64)
    clip_lens = motion.motion_lengths.detach().cpu().numpy().astype(np.int64)
    ref_root_pos = motion.root_pos_w.detach().cpu().numpy().astype(np.float64)
    ref_root_quat = motion.root_quat_w.detach().cpu().numpy().astype(np.float64)
    ref_joint_pos = motion.joint_pos.detach().cpu().numpy().astype(np.float64)
    n_total = int(motion.time_step_total)

    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = play_env.base_model.body("base_link").id
        viewer.cam.distance = 0.50
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 135.0

    clip_idx = 0

    def _reset_to_clip(idx: int) -> dict[str, torch.Tensor]:
        cid = torch.tensor([idx], dtype=torch.long, device=runner.device)
        print(
            f"  -> Playing [{idx + 1}/{num_clips}]: {motion.clip_names[idx]} "
            f"({int(clip_lens[idx])} frames)"
        )
        return play_env.reset(clip_ids=cid)

    obs = _reset_to_clip(clip_idx)
    last_rew = 0.0

    while viewer.is_running():
        t0 = time.perf_counter()

        delta = int(nav_state["delta"])
        if delta != 0:
            nav_state["delta"] = 0
            clip_idx = (clip_idx + delta) % num_clips
            obs = _reset_to_clip(clip_idx)
            last_rew = 0.0
        elif bool(nav_state["reset"]):
            nav_state["reset"] = False
            obs = _reset_to_clip(clip_idx)
            last_rew = 0.0

        sim = viewer._get_sim()
        is_running_sim = True if sim is None else bool(getattr(sim, "run", 1))

        if is_running_sim:
            with torch.no_grad():
                act = runner.actor(
                    build_actor_obs_dict({"motion": obs["actor_goal"]}, obs["obs_history"])
                )
                obs, rew, dones, info = play_env.step(act)
                last_rew = float(rew[0].item())
                if bool(dones[0].item()):
                    if bool(info["clip_end"][0].item()) and not bool(
                        info["hard_term"][0].item()
                    ):
                        clip_idx = (clip_idx + 1) % num_clips
                    obs = _reset_to_clip(clip_idx)

        ref_t = min(int(obs["motion_times"][0].item()), n_total - 1)
        local_f = max(0, ref_t - int(clip_starts[clip_idx]))
        clip_len = int(clip_lens[clip_idx])
        clip_name = motion.clip_names[clip_idx]
        y_off = (
            0.20
            if bool(nav_state["side_by_side"]) and float(nav_state["base_y"]) == 0.0
            else float(nav_state["base_y"])
            if not bool(nav_state["side_by_side"])
            else 0.0
        )

        ghost_data.qpos[0:3] = ref_root_pos[ref_t]
        ghost_data.qpos[1] += y_off
        ghost_data.qpos[3:7] = ref_root_quat[ref_t]
        ghost_data.qpos[7:17] = ref_joint_pos[ref_t]
        mujoco.mj_forward(ghost_model, ghost_data)

        with viewer.lock():
            mujoco.mj_setState(
                play_env.base_model,
                mj_data,
                play_env.mj_state[0],
                mujoco.mjtState.mjSTATE_FULLPHYSICS.value,
            )
            mujoco.mj_forward(play_env.base_model, mj_data)

            viewer.user_scn.ngeom = 0
            mujoco.mjv_addGeoms(
                ghost_model,
                ghost_data,
                ghost_opt,
                ghost_pert,
                int(mujoco.mjtCatBit.mjCAT_DYNAMIC),
                viewer.user_scn,
            )

        mode_label = "Side-by-side" if abs(y_off) > 1e-4 else "Overlap"
        viewer.set_texts(
            (
                mujoco.mjtFontScale.mjFONTSCALE_150,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "Clip [Left/Right]\nFrame / Step Rew\nGhost [O / R]",
                f"{clip_name} ({clip_idx + 1}/{num_clips})\n"
                f"{local_f + 1}/{clip_len} | {last_rew:.4f}/{play_env.cfg.max_step_reward:.2f}\n"
                f"{mode_label} (y={y_off:+.2f}m)",
            )
        )
        viewer.sync()
        rem = play_env.cfg.step_dt - (time.perf_counter() - t0)
        if rem > 0.0:
            time.sleep(rem)


def play_policy(
    runner: SuperMimicRunner, ckpt_path: Path, ghost_offset_y: float = 0.0
) -> None:
    """Interactive MuJoCo viewer playback with servo-controlled robot + translucent reference ghost."""
    bundle = torch.load(ckpt_path, map_location=runner.device, weights_only=False)
    saved_env_cfg = bundle.get("env_cfg", {})
    saved_ema = float(saved_env_cfg.get("action_ema_alpha", 1.0))
    saved_delay = int(saved_env_cfg.get("nominal_action_delay_substeps", 0))
    runner.load_checkpoint(ckpt_path, load_critic=False)
    runner.actor.eval()
    runner.actor.set_slot_mix({"motion": 1.0, "velocity": 0.0})

    max_ep_s = max(
        10.0,
        float(runner.env.motion.motion_lengths.amax().item()) * runner.env.cfg.step_dt
        + 1.0,
    )
    play_cfg = EnvConfig(
        scene_xml=runner.env.cfg.scene_xml,
        motion_path=runner.env.cfg.motion_path,
        device=str(runner.device),
        num_envs=1,
        num_threads=1,
        action_ema_alpha=saved_ema,
        nominal_action_delay_substeps=saved_delay,
        add_action_noise=False,
        add_obs_noise=False,
        enable_dr=False,
        max_episode_length_s=max_ep_s,
        sampling_mode="start",
        reset_xy_range=(0.0, 0.0),
    )
    play_env = BoxMiniSimEnv(play_cfg, motion_lib=runner.env.motion)
    mj_data = mujoco.MjData(play_env.base_model)
    mujoco.mj_setState(
        play_env.base_model,
        mj_data,
        play_env.mj_state[0],
        mujoco.mjtState.mjSTATE_FULLPHYSICS.value,
    )
    mujoco.mj_forward(play_env.base_model, mj_data)

    nav_state: dict[str, int | float | bool] = {
        "delta": 0,
        "base_y": float(ghost_offset_y),
        "side_by_side": False,
        "reset": False,
    }

    def _key_cb(keycode: int) -> None:
        if keycode in (262, ord("]")):  # Right arrow or ']'
            nav_state["delta"] = int(nav_state["delta"]) + 1
        elif keycode in (263, ord("[")):  # Left arrow or '['
            nav_state["delta"] = int(nav_state["delta"]) - 1
        elif keycode in (ord("o"), ord("O")):
            nav_state["side_by_side"] = not bool(nav_state["side_by_side"])
        elif keycode in (ord("r"), ord("R")):
            nav_state["reset"] = True

    print(
        f"[Play] {play_env.motion.num_clips} clip(s) | Solid = Policy Robot | Cyan = Reference\n"
        "       Keys: [Left/Right] or [[ / ]] prev/next clip | [O] side-by-side | [R] reset | [Space] pause"
    )
    try:
        try:
            with mj_viewer.launch_passive(
                play_env.base_model, mj_data, key_callback=_key_cb
            ) as viewer:
                _drive_policy_viewer(viewer, runner, play_env, mj_data, nav_state)
            return
        except RuntimeError:
            pass

        if hasattr(mj_viewer, "_launch_internal"):
            handle_q: queue.Queue[mj_viewer.Handle] = queue.Queue(maxsize=1)

            def _worker() -> None:
                try:
                    vh = handle_q.get(timeout=15.0)
                except queue.Empty:
                    return
                _drive_policy_viewer(vh, runner, play_env, mj_data, nav_state)

            worker_thread = threading.Thread(target=_worker, daemon=True)
            worker_thread.start()
            mj_viewer._launch_internal(
                play_env.base_model,
                mj_data,
                run_physics_thread=False,
                handle_return=handle_q,
                key_callback=_key_cb,
            )
            worker_thread.join(timeout=2.0)
    finally:
        play_env.close()


def record_policy_video(
    runner: SuperMimicRunner,
    ckpt_path: Path,
    out_path: Path,
    ghost_offset_y: float = 0.26,
    width: int = 1920,
    height: int = 1080,
) -> None:
    """Render side-by-side policy servo rollout vs reference motion to an H.264 MP4 video."""
    import imageio_ffmpeg

    bundle = torch.load(ckpt_path, map_location=runner.device, weights_only=False)
    saved_env_cfg = bundle.get("env_cfg", {})
    saved_ema = float(saved_env_cfg.get("action_ema_alpha", 1.0))
    saved_delay = int(saved_env_cfg.get("nominal_action_delay_substeps", 0))
    runner.load_checkpoint(ckpt_path, load_critic=False)
    runner.actor.eval()
    runner.actor.set_slot_mix({"motion": 1.0, "velocity": 0.0})

    max_ep_s = max(
        10.0,
        float(runner.env.motion.motion_lengths.amax().item()) * runner.env.cfg.step_dt
        + 1.0,
    )
    play_cfg = EnvConfig(
        scene_xml=runner.env.cfg.scene_xml,
        motion_path=runner.env.cfg.motion_path,
        device=str(runner.device),
        num_envs=1,
        num_threads=1,
        action_ema_alpha=saved_ema,
        nominal_action_delay_substeps=saved_delay,
        add_action_noise=False,
        add_obs_noise=False,
        enable_dr=False,
        max_episode_length_s=max_ep_s,
        sampling_mode="start",
        reset_xy_range=(0.0, 0.0),
    )
    play_env = BoxMiniSimEnv(play_cfg, motion_lib=runner.env.motion)
    try:
        model = play_env.base_model
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
        mj_data = mujoco.MjData(model)

        ghost_alpha = 0.68 if abs(ghost_offset_y) > 0.05 else 0.36
        ghost_model, ghost_data, ghost_opt, ghost_pert = _create_ghost_model(
            model, rgba=(0.30, 0.85, 1.00, ghost_alpha)
        )

        motion = play_env.motion
        ref_root_pos = motion.root_pos_w.detach().cpu().numpy().astype(np.float64)
        ref_root_quat = motion.root_quat_w.detach().cpu().numpy().astype(np.float64)
        ref_joint_pos = motion.joint_pos.detach().cpu().numpy().astype(np.float64)
        n_frames = int(motion.motion_lengths[0].item())
        fps = float(motion.fps)

        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = 0.60 if abs(ghost_offset_y) > 0.05 else 0.48
        cam.azimuth = 135.0
        cam.elevation = -18.0

        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]

        obs = play_env.reset(
            clip_ids=torch.zeros(1, dtype=torch.long, device=runner.device)
        )
        lookat_smooth = np.array(
            [
                0.5 * (play_env.mj_state[0, 1] + ref_root_pos[0, 0]),
                0.5 * (play_env.mj_state[0, 2] + ref_root_pos[0, 1] + ghost_offset_y),
                0.10,
            ],
            dtype=np.float64,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio_ffmpeg.write_frames(
            str(out_path),
            (width, height),
            fps=fps,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=8,
            macro_block_size=1,
        )
        writer.send(None)

        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for f_idx in range(n_frames):
                ref_t = min(int(obs["motion_times"][0].item()), len(ref_root_pos) - 1)
                ghost_data.qpos[0:3] = ref_root_pos[ref_t]
                ghost_data.qpos[1] += ghost_offset_y
                ghost_data.qpos[3:7] = ref_root_quat[ref_t]
                ghost_data.qpos[7:17] = ref_joint_pos[ref_t]
                mujoco.mj_forward(ghost_model, ghost_data)

                mujoco.mj_setState(
                    model,
                    mj_data,
                    play_env.mj_state[0],
                    mujoco.mjtState.mjSTATE_FULLPHYSICS.value,
                )
                mujoco.mj_forward(model, mj_data)

                target_look = np.array(
                    [
                        0.5 * (mj_data.qpos[0] + ghost_data.qpos[0]),
                        0.5 * (mj_data.qpos[1] + ghost_data.qpos[1]),
                        0.10,
                    ],
                    dtype=np.float64,
                )
                lookat_smooth = 0.88 * lookat_smooth + 0.12 * target_look
                cam.lookat[:] = lookat_smooth

                renderer.update_scene(mj_data, camera=cam, scene_option=opt)
                mujoco.mjv_addGeoms(
                    ghost_model,
                    ghost_data,
                    ghost_opt,
                    ghost_pert,
                    int(mujoco.mjtCatBit.mjCAT_DYNAMIC),
                    renderer.scene,
                )
                writer.send(np.ascontiguousarray(renderer.render()))

                with torch.no_grad():
                    act = runner.actor(
                        build_actor_obs_dict(
                            {"motion": obs["actor_goal"]}, obs["obs_history"]
                        )
                    )
                    obs, _, dones, _ = play_env.step(act)
                if bool(dones[0].item()) and f_idx + 1 < n_frames:
                    break

        writer.close()
        size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[Video] Saved {out_path} ({width}x{height} @ {fps:.0f}fps, "
            f"{n_frames} frames, y_offset={ghost_offset_y:+.2f}m, {size_mb:.2f} MB)"
        )
    finally:
        play_env.close()


def print_summary_table(before, after, elapsed_s: float) -> None:
    sep = "+" + "-" * 22 + "+" + "-" * 18 + "+" + "-" * 18 + "+"
    hdr = f"| {'Metric':<20} | {'Untrained':<16} | {'Trained':<16} |"
    rows = [
        (
            "Clip Completion",
            f"{before.completion_rate * 100:5.1f}%",
            f"{after.completion_rate * 100:5.1f}%",
        ),
        (
            "Survived Steps",
            f"{before.mean_steps:.0f}/{before.target_steps:.0f}",
            f"{after.mean_steps:.0f}/{after.target_steps:.0f}",
        ),
        (
            "Step Reward",
            f"{before.step_reward:.4f}/{before.max_step_reward:.2f}",
            f"{after.step_reward:.4f}/{after.max_step_reward:.2f}",
        ),
        (
            "Body Pos Err (mm)",
            f"{before.body_pos_err_mm:.1f}",
            f"{after.body_pos_err_mm:.1f}",
        ),
        (
            "Foot Pos Err (mm)",
            f"{before.foot_pos_err_mm:.1f}",
            f"{after.foot_pos_err_mm:.1f}",
        ),
        (
            "Root Pos Err (mm)",
            f"{before.root_pos_err_mm:.1f}",
            f"{after.root_pos_err_mm:.1f}",
        ),
        (
            "Joint Pos Err (deg)",
            f"{before.joint_pos_err_deg:.2f}",
            f"{after.joint_pos_err_deg:.2f}",
        ),
        (
            "Action Jitter (deg)",
            f"{before.action_jitter_deg:.2f}",
            f"{after.action_jitter_deg:.2f}",
        ),
        (
            "Root Ori Err (deg)",
            f"{before.root_ori_err_deg:.2f}",
            f"{after.root_ori_err_deg:.2f}",
        ),
        ("Wall Time", "-", f"{elapsed_s:.1f}s"),
    ]
    print("\n" + sep)
    print(hdr)
    print(sep)
    for k, v0, v1 in rows:
        line = f"| {k:<20} | {v0:<16} | {v1:<16} |"
        assert len(line) <= 70
        print(line)
    print(sep)


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = resolve_device(args.device)
    scene_xml = args.scene if args.scene is not None else robot_scene_xml(args.version)
    if args.motion is None:
        motion_path: Path | list[Path] = robot_motion_dir(args.version) / "walk_fwd_medium.npz"
        motion_tag = motion_path.stem
        motion_label = motion_path.name
    elif len(args.motion) == 1:
        motion_path = args.motion[0]
        motion_tag = motion_path.stem
        motion_label = motion_path.name
    else:
        motion_path = list(args.motion)
        motion_tag = f"{len(motion_path)}clips_{motion_path[0].stem}"
        motion_label = ",".join(p.stem for p in motion_path)

    log_dir = (
        args.log_dir
        if args.log_dir is not None
        else REPO_ROOT / "sim2real" / "logs" / f"smoke_{args.version}_{motion_tag}"
    )

    is_eval_only = bool(args.play or args.video is not None)
    env_cfg = EnvConfig(
        scene_xml=scene_xml,
        motion_path=motion_path,
        device=str(dev),
        num_envs=1 if is_eval_only else args.num_envs,
        num_threads=1 if is_eval_only else args.num_threads,
        enable_dr=True,
        enable_reset_perturbation=not is_eval_only,
        add_action_noise=True,
        add_obs_noise=True,
        sampling_mode="return",
    )
    run_cfg = RunnerConfig(
        run_name=f"smoke_{args.version}_{motion_tag}",
        log_dir=log_dir,
        max_iterations=args.iterations,
        replay_ratio=32,
        wm=WorldModelLearnerCfg(
            lr=2e-4,
            num_batches=4,
            batch_size=1024,
            horizon=8,
        ),
        policy=ActorCriticPolicyLearnerCfg(
            lr=2e-4,
            num_batches=1,
            batch_size=1024,
            horizon=32,
            gamma=0.99,
            lam=0.95,
        ),
        log_interval=100,
        save_interval=200,
        eval_interval=100,
        stop_on_eval_reward=0.092,
    )

    env = BoxMiniSimEnv(env_cfg)
    try:
        runner = SuperMimicRunner(env, run_cfg)
        ckpt = log_dir / "checkpoint.pt"
        if args.video is not None:
            if not ckpt.is_file():
                raise FileNotFoundError(f"Checkpoint not found at {ckpt}; run training first.")
            y_sep = args.ghost_offset_y if abs(args.ghost_offset_y) > 1e-6 else 0.26
            record_policy_video(runner, ckpt, args.video, ghost_offset_y=y_sep)
            return
        if args.play:
            if not ckpt.is_file():
                raise FileNotFoundError(f"Checkpoint not found at {ckpt}; run training first.")
            play_policy(runner, ckpt, ghost_offset_y=args.ghost_offset_y)
            return

        if args.resume and ckpt.is_file():
            runner.load_checkpoint(ckpt)

        print(
            f"[Step 3 Smoke] ver={args.version} clip={motion_label} "
            f"frames={env.motion.time_step_total} "
            f"envs={env.num_envs} dev={dev.type}"
        )
        before = runner.evaluate_clips()
        print(
            f"  [Eval@   0] comp={before.completion_rate*100:5.1f}% "
            f"({before.mean_steps:.0f}/{before.target_steps:.0f}) | "
            f"r={before.step_reward:.4f}/{before.max_step_reward:.2f} | "
            f"f_err={before.foot_pos_err_mm:4.1f}mm | j_err={before.joint_pos_err_deg:4.1f}deg"
        )

        t0 = time.perf_counter()
        runner.train()
        elapsed = time.perf_counter() - t0

        after = runner.evaluate_clips()
        print_summary_table(before, after, elapsed)
        print(f"[Saved] {ckpt}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
