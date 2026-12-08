"""End-to-end smoke verification suite for the BoxMini SuperMimic simulation environment.

Usage:
    uv run --project sim2real python sim2real/scripts/verify_sim_env.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time

import mujoco
import numpy as np
import torch

import src
from src import (
    DEFAULT_ROBOT_VERSION,
    NUM_BODIES,
    NUM_JOINTS,
    ROBOT_VERSIONS,
    BoxMiniFK,
    BoxMiniSimEnv,
    EnvConfig,
    ReturnSampler,
    ReturnSamplerCfg,
    resolve_device,
    robot_motion_dir,
    robot_scene_xml,
)
from src.config import SIM_CTX_DIM
from src.math_utils import matrix_from_quat, rotation_error_magnitude


def _quat_rotate_inv_np(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q_wxyz[..., 0:1]
    u = q_wxyz[..., 1:4]
    t = 2.0 * np.cross(u, v)
    return v - w * t + np.cross(u, t)


def test_import_and_device() -> tuple[bool, str, torch.device]:
    dev = resolve_device()
    ok = hasattr(src, "BoxMiniSimEnv") and dev.type in ("cuda", "mps", "cpu")
    detail = f"dev={dev.type} torch={torch.__version__} mj={mujoco.__version__}"
    return ok, detail, dev


def test_fk_vs_mujoco_parity(dev: torch.device, scene_xml: Path) -> tuple[bool, str]:
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    fk_dev = BoxMiniFK(model).to(dev)

    rng = np.random.default_rng(42)
    n_samples = 256
    root_pos_np = rng.uniform(-0.5, 0.5, size=(n_samples, 3)).astype(np.float32).astype(np.float64)
    root_pos_np[:, 2] = rng.uniform(0.08, 0.25, size=(n_samples,)).astype(np.float32).astype(np.float64)
    raw_q = rng.normal(size=(n_samples, 4)).astype(np.float32)
    raw_q /= np.linalg.norm(raw_q, axis=-1, keepdims=True)
    root_quat_np = raw_q.astype(np.float64)
    root_quat_np /= np.linalg.norm(root_quat_np, axis=-1, keepdims=True)
    jnt_lo = model.jnt_range[1:, 0]
    jnt_hi = model.jnt_range[1:, 1]
    joint_pos_np = rng.uniform(jnt_lo, jnt_hi, size=(n_samples, NUM_JOINTS)).astype(np.float32).astype(np.float64)
    root_lin_np = rng.uniform(-1.0, 1.0, size=(n_samples, 3)).astype(np.float32).astype(np.float64)
    root_ang_np = rng.uniform(-1.5, 1.5, size=(n_samples, 3)).astype(np.float32).astype(np.float64)
    joint_vel_np = rng.uniform(-1.5, 1.5, size=(n_samples, NUM_JOINTS)).astype(np.float32).astype(np.float64)

    mj_pos = np.empty((n_samples, NUM_BODIES, 3), dtype=np.float64)
    mj_quat = np.empty((n_samples, NUM_BODIES, 4), dtype=np.float64)
    mj_lin = np.empty((n_samples, NUM_BODIES, 3), dtype=np.float64)
    mj_ang = np.empty((n_samples, NUM_BODIES, 3), dtype=np.float64)
    vel6 = np.zeros(6, dtype=np.float64)

    for i in range(n_samples):
        data.qpos[0:3] = root_pos_np[i]
        data.qpos[3:7] = root_quat_np[i]
        data.qpos[7:17] = joint_pos_np[i]
        data.qvel[0:3] = root_lin_np[i]
        data.qvel[3:6] = _quat_rotate_inv_np(root_quat_np[i], root_ang_np[i])
        data.qvel[6:16] = joint_vel_np[i]
        mujoco.mj_forward(model, data)

        mj_pos[i] = data.xpos[1:12]
        mj_quat[i] = data.xquat[1:12]
        for b in range(1, 12):
            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_XBODY, b, vel6, 0
            )
            mj_ang[i, b - 1] = vel6[0:3]
            mj_lin[i, b - 1] = vel6[3:6]

    mj_pos_t64 = torch.from_numpy(mj_pos)
    mj_quat_t64 = torch.from_numpy(mj_quat)
    mj_lin_t64 = torch.from_numpy(mj_lin)
    mj_ang_t64 = torch.from_numpy(mj_ang)

    # float32 parity + autograd check on target device
    rp32 = torch.tensor(root_pos_np, dtype=torch.float32, device=dev, requires_grad=True)
    rq32 = torch.tensor(root_quat_np, dtype=torch.float32, device=dev, requires_grad=True)
    jp32 = torch.tensor(joint_pos_np, dtype=torch.float32, device=dev, requires_grad=True)
    rl32 = torch.tensor(root_lin_np, dtype=torch.float32, device=dev, requires_grad=True)
    ra32 = torch.tensor(root_ang_np, dtype=torch.float32, device=dev, requires_grad=True)
    jv32 = torch.tensor(joint_vel_np, dtype=torch.float32, device=dev, requires_grad=True)

    pos32, quat32, lin32, ang32 = fk_dev(rp32, rq32, jp32, rl32, ra32, jv32)
    rot_self = rotation_error_magnitude(
        matrix_from_quat(quat32), matrix_from_quat(quat32.detach())
    )
    loss = (
        pos32.square().sum()
        + quat32.square().sum()
        + lin32.square().sum()
        + ang32.square().sum()
        + rot_self.sum()
    )
    loss.backward()

    grads_ok = True
    for tensor in (rp32, rq32, jp32, rl32, ra32, jv32):
        g = tensor.grad
        if g is None or not bool(torch.isfinite(g).all()) or float(g.abs().amax()) == 0.0:
            grads_ok = False

    pos32_c = pos32.detach().cpu().double()
    quat32_c = quat32.detach().cpu().double()
    lin32_c = lin32.detach().cpu().double()
    ang32_c = ang32.detach().cpu().double()
    q_diff32 = torch.minimum(
        (quat32_c - mj_quat_t64).abs().amax(dim=-1),
        (quat32_c + mj_quat_t64).abs().amax(dim=-1),
    ).amax()
    err32 = max(
        float((pos32_c - mj_pos_t64).abs().amax()),
        float(q_diff32),
        float((lin32_c - mj_lin_t64).abs().amax()),
        float((ang32_c - mj_ang_t64).abs().amax()),
    )

    ok = (err32 < 2e-6) and grads_ok
    detail = f"f32={err32:.2e} grad={'OK' if grads_ok else 'FAIL'}"
    return ok, detail


def test_dr_isolation(scene_xml: Path, motion_path: Path) -> tuple[bool, str]:
    cfg = EnvConfig(
        scene_xml=scene_xml,
        motion_path=motion_path,
        num_envs=4,
        num_threads=2,
        enable_dr=False,
        add_action_noise=False,
        add_obs_noise=False,
        reset_xy_range=(0.0, 0.0),
        sampling_mode="start",
    )
    env = BoxMiniSimEnv(cfg)
    try:
        env.reset(clip_ids=torch.zeros(4, dtype=torch.long, device=env.device))

        # Place all 4 envs in identical standing state with forward sliding velocity
        d = mujoco.MjData(env.base_model)
        mujoco.mj_resetDataKeyframe(env.base_model, d, 0)
        d.qvel[0] = 0.45
        s0 = np.zeros(env.state_size, dtype=np.float64)
        mujoco.mj_getState(
            env.base_model, d, s0, mujoco.mjtState.mjSTATE_FULLPHYSICS.value
        )
        env.mj_state[:] = s0[None, :]

        # Env 0: low floor friction (0.4), sole friction untouched (0.8)
        # Env 1: nominal untouched (0.8, [0, 0, 0])
        # Env 2: perturbed base_com (+0.006, -0.008, +0.008)
        # Env 3: nominal control twin of Env 1
        f_idx = env.floor_geom_id
        s_idx = env.sole_geom_ids[0]
        b_id = env.base_body_id
        env.models[0].geom_friction[f_idx, 0] = 0.4
        env.models[2].body_ipos[b_id] = env.nominal_base_ipos + np.array(
            [0.006, -0.008, 0.008], dtype=np.float64
        )
        no_alias = (
            abs(env.models[0].geom_friction[f_idx, 0] - 0.4) < 1e-12
            and abs(env.models[0].geom_friction[s_idx, 0] - 0.8) < 1e-12
            and abs(env.models[1].geom_friction[f_idx, 0] - 0.8) < 1e-12
            and np.allclose(env.models[1].body_ipos[b_id], env.nominal_base_ipos)
            and not np.allclose(env.models[2].body_ipos[b_id], env.nominal_base_ipos)
            and not np.shares_memory(
                env.models[0].geom_friction, env.models[1].geom_friction
            )
            and not np.shares_memory(env.models[2].body_ipos, env.models[1].body_ipos)
        )

        zero_act = torch.zeros((4, NUM_JOINTS), dtype=torch.float32, device=env.device)
        for _ in range(5):
            env.step(zero_act)

        diff_mu = float(np.max(np.abs(env.mj_state[0] - env.mj_state[1])))
        diff_com = float(np.max(np.abs(env.mj_state[2] - env.mj_state[1])))
        diff_twin = float(np.max(np.abs(env.mj_state[3] - env.mj_state[1])))

        # Verify encoder_bias closed-loop sign consistency:
        # With q_meas = q_phys + b and command q_cmd = q0, servo must drive q_phys -> q0 - b,
        # so measured joint angle q_meas = q_phys + b stays near q0 (error < |b|).
        env.reset(clip_ids=torch.zeros(4, dtype=torch.long, device=env.device))
        env.mj_state[:] = s0[None, :]
        bias_val = 0.015
        bias_vec = np.full((1, NUM_JOINTS), bias_val, dtype=np.float64)
        env.raw_encoder_bias_np[1] = bias_vec[0]
        raw_dr = np.zeros((1, SIM_CTX_DIM), dtype=np.float32)
        raw_dr[0, 0] = env.nominal_floor_friction
        raw_dr[0, 4:14] = bias_val
        raw_dr[0, 14] = float(cfg.nominal_action_delay_substeps)
        raw_dr[0, 15:] = 1.0
        env.sim_ctx[1] = env.sim_context.normalize(
            torch.from_numpy(raw_dr).to(env.device)
        )[0]
        env.last_action.zero_()
        env.prev_last_action.zero_()
        env.prev_exec_action.zero_()
        env.prev_q_sp_np[:] = env.default_joint_pos_np[None, :]
        for _ in range(15):
            obs, _, _, _ = env.step(zero_act)
        # Compare unbiased Env 3 vs +bias Env 1 on hip_yaw (free of gravity sag)
        dq_phys_yaw = float(env.mj_state[1, 8] - env.mj_state[3, 8])
        obs_qj_yaw_biased = float(obs["actor_obs"][1, 6].item())
        obs_qj_yaw_nom = float(obs["actor_obs"][3, 6].item())
        enc_sign_ok = (dq_phys_yaw < -0.5 * bias_val) and (
            abs(obs_qj_yaw_biased - obs_qj_yaw_nom) < 0.5 * bias_val
        )

        # Verify substep action delay & servo kp/damping/frictionloss isolation
        env.reset(clip_ids=torch.zeros(4, dtype=torch.long, device=env.device))
        env.mj_state[:] = s0[None, :]
        env.last_action.zero_()
        env.prev_last_action.zero_()
        env.prev_exec_action.zero_()
        env.prev_q_sp_np[:] = env.default_joint_pos_np[None, :]
        # Env 0: 0ms delay (nominal servo)
        # Env 1: 20ms delay (1 full step; holds prev_q_sp on step 1)
        # Env 2: 0ms delay + 0.8x kp/forcerange + 1.3x damping + 2.5x frictionloss
        # Env 3: 0ms delay twin of Env 0
        env.action_delay_substeps_np[:] = [0, 10, 0, 0]
        kp_low = env.nominal_actuator_kp_np * 0.8
        env.models[2].actuator_gainprm[:, 0] = kp_low
        env.models[2].actuator_biasprm[:, 1] = -kp_low
        env.models[2].actuator_forcerange[:] = env.nominal_actuator_forcerange_np * 0.8
        env.models[2].dof_damping[6 : 6 + NUM_JOINTS] = env.nominal_dof_damping_np * 1.3
        env.models[2].dof_frictionloss[6 : 6 + NUM_JOINTS] = (
            env.nominal_dof_frictionloss_np * 2.5
        )
        step_act = torch.zeros((4, NUM_JOINTS), dtype=torch.float32, device=env.device)
        step_act[:, 0] = 1.0  # step command on l_hip_yaw (+0.5 rad)
        env.step(step_act)
        # On step 1: Env 1 (delay=10) must hold prev_q_sp=0 on all 10 substeps, while Env 0 moves
        delay_ok = (
            np.allclose(env.ctrl_buf[1, :, 0], env.default_joint_pos_np[0])
            and abs(env.mj_state[0, 8] - env.mj_state[1, 8]) > 1e-2
            and abs(env.mj_state[0, 8] - env.mj_state[3, 8]) == 0.0
        )
        # Env 2 (weaker kp + higher damping/frictionloss) must lag behind Env 0
        servo_ok = (
            not np.shares_memory(
                env.models[2].actuator_gainprm, env.models[0].actuator_gainprm
            )
            and not np.shares_memory(
                env.models[2].dof_damping, env.models[0].dof_damping
            )
            and (env.mj_state[0, 8] - env.mj_state[2, 8]) > 5e-3
        )

        ok = (
            no_alias
            and enc_sign_ok
            and delay_ok
            and servo_ok
            and (diff_mu > 1e-3)
            and (diff_com > 1e-4)
            and (diff_twin == 0.0)
        )
        detail = (
            f"alias=0 enc={'OK' if enc_sign_ok else 'BAD'} "
            f"dly={'OK' if delay_ok else 'BAD'} srv={'OK' if servo_ok else 'BAD'}"
        )
        return ok, detail
    finally:
        env.close()


def test_obs_reward_term_parity(scene_xml: Path, motion_path: Path) -> tuple[bool, str]:
    cfg = EnvConfig(
        scene_xml=scene_xml,
        motion_path=motion_path,
        num_envs=16,
        num_threads=2,
        enable_dr=True,
        add_action_noise=False,
        add_obs_noise=False,
        reset_xy_range=(0.0, 0.0),
    )
    env = BoxMiniSimEnv(cfg)
    try:
        obs = env.reset()
        rep = env.representation

        # 1) Exact parity between sim clean actor_obs and representation.compute_wm_obs
        joint_state = rep.joint_state(obs["rep_state"])
        wm_obs = rep.compute_wm_obs(
            obs["rep_state"], joint_state, obs["sim_ctx"]
        )
        synth_actor_obs = torch.cat([wm_obs, env.last_action], dim=-1)
        obs_err = float((obs["actor_obs"] - synth_actor_obs).abs().amax())

        # 2) Reference state at t earns near-maximal step reward (~0.10) & term_prob < 0.01
        ref_pos, ref_quat, ref_lin, ref_ang = env.motion.body_state(obs["motion_times"])
        zero_act = torch.zeros_like(env.last_action)
        ref_rew = rep.compute_reward(
            obs["rep_state"],
            obs["aux_state"],
            joint_state,
            zero_act,
            zero_act,
            ref_pos,
            ref_quat,
            ref_lin,
            ref_ang,
        )
        ref_term_prob = rep.compute_soft_termination(obs["aux_state"], ref_pos, ref_quat)

        # 3) Fallen state (60 mm below reference height) triggers hard_term=True and term_prob > 0.99
        fallen_aux = obs["aux_state"].clone()
        fallen_aux[:, 2] = ref_pos[:, 0, 2] - 0.06
        fallen_hard = rep.compute_hard_termination(fallen_aux, ref_pos, ref_quat)
        fallen_soft = rep.compute_soft_termination(fallen_aux, ref_pos, ref_quat)

        rew_min = float(ref_rew.amin())
        tp_ref_max = float(ref_term_prob.amax())
        tp_fall_min = float(fallen_soft.amin())

        ok = (
            obs_err < 1e-6
            and abs(rew_min - 0.10) < 1e-4
            and tp_ref_max < 0.01
            and bool(fallen_hard.all())
            and tp_fall_min > 0.99
        )
        detail = (
            f"obs={obs_err:.1e} r={rew_min:.3f} "
            f"p0={tp_ref_max:.1e} pf={tp_fall_min:.3f}"
        )
        return ok, detail
    finally:
        env.close()


def test_parallel_benchmark(scene_xml: Path, motion_path: Path) -> tuple[bool, str]:
    cfg = EnvConfig(
        scene_xml=scene_xml,
        motion_path=motion_path,
        num_envs=512,
        num_threads=8,
        enable_dr=True,
        add_action_noise=True,
        add_obs_noise=True,
        sampling_mode="return",
    )
    env = BoxMiniSimEnv(cfg)
    try:
        sampler = ReturnSampler(
            cfg=ReturnSamplerCfg(),
            bin_count=env.motion.bin_count,
            frame_count=env.motion.time_step_total,
            num_envs=env.num_envs,
            max_step_reward=cfg.max_step_reward,
            device=env.device,
        )
        obs = env.reset()
        expected_clips = (
            1 if motion_path.is_file() else len(list(motion_path.glob("*.npz")))
        )
        shapes_ok = (
            env.motion.num_clips == expected_clips
            and obs["obs_history"].shape == (512, 10, 36)
            and obs["actor_goal"].shape == (512, 260)
            and obs["sim_ctx"].shape == (512, SIM_CTX_DIM)
        )

        # Warm up 5 steps before timing
        for _ in range(5):
            ref_q = env.motion.joint_pos[obs["motion_times"]]
            act = (ref_q - env.default_joint_pos) / cfg.action_scale
            obs, _, _, _ = env.step(act)

        n_steps = 200
        finite_all = True
        total_resets = 0

        if env.device.type == "mps":
            torch.mps.synchronize()
        elif env.device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_steps):
            pre_times = obs["motion_times"].clone()
            ref_q = env.motion.joint_pos[pre_times]
            pd_act = (ref_q - env.default_joint_pos) / cfg.action_scale
            act = pd_act + 0.15 * torch.randn_like(pd_act)
            obs, rew, dones, info = env.step(act)

            total_resets += int(dones.sum().item())
            weights = sampler.record(
                pre_times,
                rew,
                info["terminated"],
                info["clip_end"],
                info["truncated"] & ~info["clip_end"],
            )
            if weights is not None:
                env.motion.set_sampling_distribution(weights)

            if not (
                bool(torch.isfinite(obs["obs_history"]).all())
                and bool(torch.isfinite(obs["actor_goal"]).all())
                and bool(torch.isfinite(rew).all())
            ):
                finite_all = False
                break

        if env.device.type == "mps":
            torch.mps.synchronize()
        elif env.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        total_env_steps = env.num_envs * n_steps
        sps = total_env_steps / max(elapsed, 1e-9)
        ok = shapes_ok and finite_all and (total_resets > 0) and (sps > 1000.0)
        detail = f"{env.motion.num_clips}clips {sps:,.0f} stp/s rst={total_resets} NaN=0"
        return ok, detail
    finally:
        env.close()


def test_kinematics_mismatch_guard(
    scene_xml: Path, motion_path: Path
) -> tuple[bool, str]:
    sample_npz = (
        motion_path
        if motion_path.is_file()
        else next(iter(sorted(motion_path.glob("*.npz"))), None)
    )
    if sample_npz is None:
        return False, "no .npz clip available"
    with tempfile.TemporaryDirectory() as tmp:
        bad_npz = Path(tmp) / "mismatched.npz"
        with np.load(sample_npz, allow_pickle=False) as z:
            payload = {k: np.array(z[k], copy=True) for k in z.files}
        if "model_body_pos" in payload:
            payload["model_body_pos"][4, 2] += 0.01  # +10 mm shank offset mismatch
        payload["body_pos_w"][:, 4:, 2] += 0.01
        np.savez(bad_npz, **payload)
        try:
            env = BoxMiniSimEnv(
                EnvConfig(
                    scene_xml=scene_xml,
                    motion_path=bad_npz,
                    num_envs=2,
                    num_threads=1,
                )
            )
            env.close()
            return False, "FAILED to reject mismatched kinematics"
        except ValueError:
            return True, "rejected mismatched link geometry"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify BoxMini SuperMimic simulation environment.")
    parser.add_argument(
        "--version",
        choices=ROBOT_VERSIONS,
        default=DEFAULT_ROBOT_VERSION,
        help=f"BoxMini hardware revision (default: {DEFAULT_ROBOT_VERSION}).",
    )
    parser.add_argument("--scene", type=Path, default=None, help="Override scene.xml path.")
    parser.add_argument("--motion", type=Path, default=None, help="Override motion .npz path.")
    args = parser.parse_args()

    scene_xml = args.scene if args.scene is not None else robot_scene_xml(args.version)
    motion_path = args.motion if args.motion is not None else robot_motion_dir(args.version)

    rows: list[tuple[str, str, str]] = []

    ok1, det1, dev = test_import_and_device()
    rows.append(("1. Import & Device", "PASS" if ok1 else "FAIL", det1))

    ok2, det2 = test_fk_vs_mujoco_parity(dev, scene_xml)
    rows.append(("2. FK vs MuJoCo", "PASS" if ok2 else "FAIL", det2))

    ok3, det3 = test_dr_isolation(scene_xml, motion_path)
    rows.append(("3. DR & Enc Bias", "PASS" if ok3 else "FAIL", det3))

    ok4, det4 = test_obs_reward_term_parity(scene_xml, motion_path)
    rows.append(("4. WM Obs/Rew/Term", "PASS" if ok4 else "FAIL", det4))

    ok5, det5 = test_parallel_benchmark(scene_xml, motion_path)
    rows.append(("5. 512x200 Bench", "PASS" if ok5 else "FAIL", det5))

    ok6, det6 = test_kinematics_mismatch_guard(scene_xml, motion_path)
    rows.append(("6. Kin Guard", "PASS" if ok6 else "FAIL", det6))

    print(f"[Verify] version={args.version} scene={scene_xml} motion={motion_path}")
    sep = "+" + "-" * 20 + "+" + "-" * 6 + "+" + "-" * 40 + "+"
    hdr = f"| {'Check':<18} | {'Stat':<4} | {'Metrics':<38} |"
    print(sep)
    print(hdr)
    print(sep)
    for name, status, metrics in rows:
        m_str = metrics[:38]
        line = f"| {name:<18} | {status:<4} | {m_str:<38} |"
        assert len(line) <= 70
        print(line)
    print(sep)

    all_passed = all(status == "PASS" for _, status, _ in rows)
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
