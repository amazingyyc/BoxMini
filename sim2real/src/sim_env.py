"""Vectorized BoxMini MuJoCo environment powered by ``mujoco.rollout``."""

from __future__ import annotations

from collections.abc import Sequence
import copy
from typing import Any

import mujoco
import mujoco.rollout
import numpy as np
import torch

from src.config import (
    BOXMINI_BODY_NAMES,
    BOXMINI_JOINT_NAMES,
    FLOOR_GEOM_NAME,
    NUM_BODIES,
    NUM_JOINTS,
    SOLE_GEOM_NAMES,
    EnvConfig,
    resolve_device,
)
from src.kinematics import BoxMiniFK
from src.math_utils import quat_apply, quat_normalize
from src.motion_lib import MotionLibrary
from src.representation import GenCoordRepresentation, SimContext


def _quat_rotate_inverse_np(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vectors ``v (..., 3)`` into body frame ``R(q)^T v`` in float64."""
    w = q_wxyz[..., 0:1]
    u = q_wxyz[..., 1:4]
    t = 2.0 * np.cross(u, v)
    return v - w * t + np.cross(u, t)


def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of wxyz quaternions ``(..., 4)`` in float64."""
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


class BoxMiniSimEnv:
    """High-throughput vectorized MuJoCo environment for BoxMini motion tracking."""

    def __init__(
        self,
        cfg: EnvConfig | None = None,
        motion_lib: MotionLibrary | None = None,
    ) -> None:
        self.cfg: EnvConfig = EnvConfig() if cfg is None else cfg
        if self.cfg.history_length < 2:
            raise ValueError(
                f"history_length must be >= 2, got {self.cfg.history_length}"
            )
        if not (0.0 < float(self.cfg.action_ema_alpha) <= 1.0):
            raise ValueError(
                f"action_ema_alpha must be in (0, 1], got {self.cfg.action_ema_alpha}"
            )
        delay_lo, delay_hi = self.cfg.action_delay_substeps_range
        max_delay = 2 * int(self.cfg.decimation)
        if not (0 <= delay_lo <= delay_hi <= max_delay):
            raise ValueError(
                f"action_delay_substeps_range {self.cfg.action_delay_substeps_range} "
                f"must satisfy 0 <= lo <= hi <= 2*decimation ({max_delay})"
            )
        if not (0 <= int(self.cfg.nominal_action_delay_substeps) <= max_delay):
            raise ValueError(
                f"nominal_action_delay_substeps ({self.cfg.nominal_action_delay_substeps}) "
                f"must be in [0, 2*decimation ({max_delay})]"
            )
        self.device: torch.device = resolve_device(self.cfg.device)
        self.num_envs: int = int(self.cfg.num_envs)
        self.num_actions: int = NUM_JOINTS
        self.decimation: int = int(self.cfg.decimation)
        self.step_dt: float = self.cfg.step_dt
        self.max_episode_length: int = self.cfg.max_episode_length

        if not self.cfg.scene_xml.is_file():
            raise FileNotFoundError(f"Scene XML not found: {self.cfg.scene_xml}")

        self.base_model: mujoco.MjModel = mujoco.MjModel.from_xml_path(
            str(self.cfg.scene_xml)
        )
        self._validate_and_prepare_base_model(self.base_model)

        # Build per-env MjModels via copy.copy, which gives each env its own independent
        # geom_friction and body_ipos storage while sharing heavy static mesh buffers.
        self.models: list[mujoco.MjModel] = [
            copy.copy(self.base_model) for _ in range(self.num_envs)
        ]

        nthread = max(1, int(self.cfg.num_threads))
        self.thread_data: list[mujoco.MjData] = [
            mujoco.MjData(self.base_model) for _ in range(nthread)
        ]
        self._rollout_engine = mujoco.rollout.Rollout(
            nthread=nthread if nthread > 1 else 0
        )

        # Pre-allocate float64 C-contiguous buffers for mujoco.rollout
        self.state_size: int = int(
            mujoco.mj_stateSize(
                self.base_model, mujoco.mjtState.mjSTATE_FULLPHYSICS.value
            )
        )  # 34 = time(1) + qpos(17) + qvel(16)
        self.mj_state: np.ndarray = np.zeros(
            (self.num_envs, self.state_size), dtype=np.float64
        )
        self.ctrl_buf: np.ndarray = np.zeros(
            (self.num_envs, self.decimation, NUM_JOINTS), dtype=np.float64
        )
        self.state_out: np.ndarray = np.zeros(
            (self.num_envs, self.decimation, self.state_size), dtype=np.float64
        )

        # Nominal robot & floor parameters
        self.nominal_floor_friction: float = float(
            self.base_model.geom_friction[self.floor_geom_id, 0]
        )
        self.nominal_base_ipos: np.ndarray = np.asarray(
            self.base_model.body_ipos[self.base_body_id], dtype=np.float64
        ).copy()
        self.nominal_actuator_kp_np: np.ndarray = np.asarray(
            self.base_model.actuator_gainprm[:, 0], dtype=np.float64
        ).copy()
        self.nominal_actuator_forcerange_np: np.ndarray = np.asarray(
            self.base_model.actuator_forcerange, dtype=np.float64
        ).copy()
        self.nominal_dof_damping_np: np.ndarray = np.asarray(
            self.base_model.dof_damping[6 : 6 + NUM_JOINTS], dtype=np.float64
        ).copy()
        self.nominal_dof_frictionloss_np: np.ndarray = np.asarray(
            self.base_model.dof_frictionloss[6 : 6 + NUM_JOINTS], dtype=np.float64
        ).copy()
        self._const_data: mujoco.MjData = mujoco.MjData(self.base_model)
        if self.base_model.nkey > 0:
            q0_np = np.asarray(self.base_model.key_qpos[0, 7:17], dtype=np.float64).copy()
        else:
            q0_np = np.zeros(NUM_JOINTS, dtype=np.float64)
        self.default_joint_pos_np: np.ndarray = q0_np
        self.jnt_lo_np: np.ndarray = np.asarray(
            self.base_model.jnt_range[1:, 0], dtype=np.float64
        ).copy()
        self.jnt_hi_np: np.ndarray = np.asarray(
            self.base_model.jnt_range[1:, 1], dtype=np.float64
        ).copy()

        self.default_joint_pos: torch.Tensor = torch.from_numpy(
            q0_np.astype(np.float32)
        ).to(self.device)
        self.joint_limits: torch.Tensor = torch.from_numpy(
            np.asarray(self.base_model.jnt_range[1:], dtype=np.float32)
        ).to(self.device)

        # Kinematics, SimContext, Representation, and MotionLibrary
        self.fk = BoxMiniFK(self.base_model).to(self.device)
        self.sim_context = SimContext.from_config(self.cfg, device=self.device)
        self.representation = GenCoordRepresentation(
            cfg=self.cfg,
            fk=self.fk,
            default_joint_pos=self.default_joint_pos,
            joint_limits=self.joint_limits,
            sim_context=self.sim_context,
        ).to(self.device)

        self.motion: MotionLibrary = (
            MotionLibrary(
                self.cfg.motion_path,
                device=self.device,
                num_goal_frames=self.cfg.num_goal_frames,
                goal_frame_stride=self.cfg.goal_frame_stride,
            )
            if motion_lib is None
            else motion_lib.to(self.device)
        )
        expected_fps = 1.0 / self.step_dt
        if not np.isclose(self.motion.fps, expected_fps, rtol=1e-3, atol=1e-3):
            raise ValueError(
                f"MotionLibrary fps ({self.motion.fps:.4f} Hz) does not match "
                f"control frequency 1/step_dt ({expected_fps:.4f} Hz; "
                f"sim_dt={self.cfg.sim_dt}, decimation={self.decimation})."
            )
        self._validate_motion_kinematics()

        # Per-env runtime state on compute device
        self.motion_times = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.episode_length_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.last_action = torch.zeros(
            (self.num_envs, NUM_JOINTS), dtype=torch.float32, device=self.device
        )
        self.prev_last_action = torch.zeros(
            (self.num_envs, NUM_JOINTS), dtype=torch.float32, device=self.device
        )
        self.prev_exec_action = torch.zeros(
            (self.num_envs, NUM_JOINTS), dtype=torch.float32, device=self.device
        )
        self.prev2_exec_action = torch.zeros(
            (self.num_envs, NUM_JOINTS), dtype=torch.float32, device=self.device
        )
        self.action_delay_substeps_np = np.full(
            (self.num_envs,),
            int(self.cfg.nominal_action_delay_substeps),
            dtype=np.int64,
        )
        self._substep_grid = np.arange(self.decimation, dtype=np.int64)[None, :, None]
        self.prev_q_sp_np = np.tile(
            self.default_joint_pos_np[None, :], (self.num_envs, 1)
        )
        self.prev2_q_sp_np = np.tile(
            self.default_joint_pos_np[None, :], (self.num_envs, 1)
        )
        self.raw_encoder_bias_np = np.zeros(
            (self.num_envs, NUM_JOINTS), dtype=np.float64
        )
        self.raw_encoder_bias = torch.zeros(
            (self.num_envs, NUM_JOINTS), dtype=torch.float32, device=self.device
        )
        self.sim_ctx = torch.zeros(
            (self.num_envs, self.sim_context.output_dim),
            dtype=torch.float32,
            device=self.device,
        )

        self.proprio_dim: int = self.representation.proprio_obs_dim(NUM_JOINTS)  # 36
        self.obs_history = torch.zeros(
            (self.num_envs, self.cfg.history_length, self.proprio_dim),
            dtype=torch.float32,
            device=self.device,
        )

        # Cached post-reset / post-step observation tensors
        self.full_state = torch.zeros(
            (self.num_envs, self.representation.full_state_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self.aux_state = torch.zeros(
            (self.num_envs, 7), dtype=torch.float32, device=self.device
        )
        self.rep_state = torch.zeros(
            (self.num_envs, self.representation.rep_state_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self.actor_obs_clean = torch.zeros(
            (self.num_envs, self.proprio_dim), dtype=torch.float32, device=self.device
        )
        self.actor_goal = torch.zeros(
            (self.num_envs, self.motion.actor_goal_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self.transition: dict[str, torch.Tensor] = {}

    def _validate_and_prepare_base_model(self, model: mujoco.MjModel) -> None:
        if model.nq != 17 or model.nv != 16 or model.nu != NUM_JOINTS or model.nbody != 12:
            raise ValueError(
                f"Unexpected BoxMini model dimensions: nq={model.nq}, nv={model.nv}, "
                f"nu={model.nu}, nbody={model.nbody}"
            )
        if abs(float(model.opt.timestep) - self.cfg.sim_dt) > 1e-7:
            model.opt.timestep = self.cfg.sim_dt

        jnames = tuple(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(1, model.njnt)
        )
        if jnames != BOXMINI_JOINT_NAMES:
            raise ValueError(f"Joint order mismatch: {jnames} != {BOXMINI_JOINT_NAMES}")

        bnames = tuple(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
            for i in range(1, model.nbody)
        )
        if bnames != BOXMINI_BODY_NAMES or len(bnames) != NUM_BODIES:
            raise ValueError(f"Body order mismatch: {bnames} != {BOXMINI_BODY_NAMES}")

        self.base_body_id: int = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        )
        sole_ids: list[int] = []
        for gname in SOLE_GEOM_NAMES:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid < 0:
                raise ValueError(f"Sole geom {gname!r} not found in scene XML")
            sole_ids.append(int(gid))
        self.sole_geom_ids: tuple[int, int] = (sole_ids[0], sole_ids[1])

        floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM_NAME)
        if floor_gid < 0:
            raise ValueError(f"Floor geom {FLOOR_GEOM_NAME!r} not found in scene XML")
        self.floor_geom_id: int = int(floor_gid)

    def _validate_motion_kinematics(self) -> None:
        """Fail fast if motion clips were baked with a different robot kinematics revision."""
        ver_tag = f" (version={self.motion.model_version!r})" if self.motion.model_version else ""
        if self.motion.model_body_pos is not None:
            model_bp = np.asarray(self.base_model.body_pos[1:], dtype=np.float32)
            # Root body_pos[0] stores world home height in scene.xml; check relative leg link offsets [1:]
            max_offset_err = float(np.max(np.abs(self.motion.model_body_pos[1:] - model_bp[1:])))
            if max_offset_err > 1e-4:
                raise ValueError(
                    f"MotionLibrary{ver_tag} link geometry does not match scene_xml "
                    f"({self.cfg.scene_xml}): max body_pos delta = {max_offset_err * 1000.0:.2f} mm."
                )

        with torch.no_grad():
            starts = self.motion.motion_starts
            fk_pos, _, _, _ = self.fk(
                self.motion.root_pos_w[starts],
                self.motion.root_quat_w[starts],
                self.motion.joint_pos[starts],
                self.motion.root_lin_vel_w[starts],
                self.motion.root_ang_vel_w[starts],
                self.motion.joint_vel[starts],
            )
            max_fk_err = float((fk_pos - self.motion.body_pos_w[starts]).abs().amax().item())
        if max_fk_err > 1e-3:
            raise ValueError(
                f"MotionLibrary{ver_tag} FK does not match scene_xml ({self.cfg.scene_xml}): "
                f"max link position mismatch = {max_fk_err * 1000.0:.2f} mm "
                "(likely mixing robot models and motion clips from different revisions)."
            )

    def close(self) -> None:
        if getattr(self, "_rollout_engine", None) is not None:
            self._rollout_engine.close()

    def _randomize_dr(self, env_ids_np: np.ndarray, env_ids_t: torch.Tensor) -> None:
        k = int(env_ids_np.size)
        cfg = self.cfg
        if cfg.enable_dr:
            mu = np.random.uniform(*cfg.floor_friction_range, size=(k, 1))
            dx = np.random.uniform(*cfg.base_com_dx_range, size=(k, 1))
            dy = np.random.uniform(*cfg.base_com_dy_range, size=(k, 1))
            dz = np.random.uniform(*cfg.base_com_dz_range, size=(k, 1))
            com_delta = np.concatenate([dx, dy, dz], axis=-1)
            enc_bias = np.random.uniform(
                *cfg.encoder_bias_range, size=(k, NUM_JOINTS)
            )
            delay_lo, delay_hi = cfg.action_delay_substeps_range
            delay_substeps = np.random.randint(
                int(delay_lo), int(delay_hi) + 1, size=(k, 1)
            ).astype(np.int64)
            kp_lo, kp_hi = cfg.servo_kp_scale_range
            kp_mid = 0.5 * (kp_lo + kp_hi)
            kp_half = 0.5 * (kp_hi - kp_lo)
            # Correlated battery voltage/thermal shift (~70%) + per-servo spread (~40%)
            bus_delta = np.random.uniform(-0.7 * kp_half, 0.7 * kp_half, size=(k, 1))
            servo_delta = np.random.uniform(
                -0.4 * kp_half, 0.4 * kp_half, size=(k, NUM_JOINTS)
            )
            kp_scale = np.clip(kp_mid + bus_delta + servo_delta, kp_lo, kp_hi)
            damp_scale = np.random.uniform(
                *cfg.joint_damping_scale_range, size=(k, NUM_JOINTS)
            )
            fl_scale = np.random.uniform(
                *cfg.joint_frictionloss_scale_range, size=(k, NUM_JOINTS)
            )
        else:
            mu = np.full((k, 1), self.nominal_floor_friction, dtype=np.float64)
            com_delta = np.zeros((k, 3), dtype=np.float64)
            enc_bias = np.zeros((k, NUM_JOINTS), dtype=np.float64)
            delay_substeps = np.full(
                (k, 1), int(cfg.nominal_action_delay_substeps), dtype=np.int64
            )
            kp_scale = np.ones((k, NUM_JOINTS), dtype=np.float64)
            damp_scale = np.ones((k, NUM_JOINTS), dtype=np.float64)
            fl_scale = np.ones((k, NUM_JOINTS), dtype=np.float64)

        floor_gid = self.floor_geom_id
        base_bid = self.base_body_id
        nom_ipos = self.nominal_base_ipos
        nom_kp = self.nominal_actuator_kp_np
        nom_fr = self.nominal_actuator_forcerange_np
        nom_damp = self.nominal_dof_damping_np
        nom_fl = self.nominal_dof_frictionloss_np
        const_data = self._const_data
        for idx, eid in enumerate(env_ids_np):
            m = self.models[int(eid)]
            m.geom_friction[floor_gid, 0] = mu[idx, 0]
            m.body_ipos[base_bid] = nom_ipos + com_delta[idx]
            kp_vec = nom_kp * kp_scale[idx]
            m.actuator_gainprm[:, 0] = kp_vec
            m.actuator_biasprm[:, 1] = -kp_vec
            m.actuator_forcerange[:] = nom_fr * kp_scale[idx, :, None]
            m.dof_damping[6 : 6 + NUM_JOINTS] = nom_damp * damp_scale[idx]
            m.dof_frictionloss[6 : 6 + NUM_JOINTS] = nom_fl * fl_scale[idx]
            mujoco.mj_setConst(m, const_data)

        self.action_delay_substeps_np[env_ids_np] = delay_substeps[:, 0]
        self.raw_encoder_bias_np[env_ids_np] = enc_bias
        enc_bias_f32 = torch.from_numpy(enc_bias.astype(np.float32)).to(self.device)
        self.raw_encoder_bias[env_ids_t] = enc_bias_f32

        raw_dr = np.concatenate(
            [
                mu,
                com_delta,
                enc_bias,
                delay_substeps.astype(np.float64),
                kp_scale,
                damp_scale,
                fl_scale,
            ],
            axis=-1,
        ).astype(np.float32)
        raw_dr_t = torch.from_numpy(raw_dr).to(self.device)
        self.sim_ctx[env_ids_t] = self.sim_context.normalize(raw_dr_t)

    def _extract_full_state(self, mj_state: np.ndarray) -> torch.Tensor:
        """Convert ``mj_state (B, 34)`` -> ``full_state (B, 33)`` on ``self.device``."""
        s_t = torch.from_numpy(mj_state[:, 1:34].astype(np.float32)).to(self.device)
        root_pos = s_t[:, 0:3]
        root_quat = quat_normalize(s_t[:, 3:7])
        qj = s_t[:, 7:17]
        root_lin_vel_w = s_t[:, 17:20]
        root_ang_vel_b = s_t[:, 20:23]
        root_ang_vel_w = quat_apply(root_quat, root_ang_vel_b)
        vj = s_t[:, 23:33]
        return torch.cat(
            [root_pos, root_quat, qj, root_lin_vel_w, root_ang_vel_w, vj], dim=-1
        )

    def _refresh_derived_obs(self) -> None:
        self.full_state = self._extract_full_state(self.mj_state)
        self.aux_state = self.representation.extract_aux_state(self.full_state)
        self.rep_state = self.representation.represent(self.full_state)
        joint_state = self.representation.joint_state(self.rep_state)
        wm_obs = self.representation.compute_wm_obs(
            self.rep_state, joint_state, self.sim_ctx
        )
        self.actor_obs_clean = torch.cat([wm_obs, self.last_action], dim=-1)
        self.actor_goal = self.motion.compute_actor_goal(
            self.motion_times, self.aux_state[:, 3:7]
        )

    def _reset_indices(
        self, env_ids_t: torch.Tensor, clip_ids: torch.Tensor | None = None
    ) -> None:
        k = int(env_ids_t.numel())
        if k == 0:
            return
        env_ids_np = env_ids_t.detach().cpu().numpy().astype(np.int64)

        # 1. Sample reference frames and initialize action history from reference joint pose
        sampled_times = self.motion.sample_times(
            k, mode=self.cfg.sampling_mode, clip_ids=clip_ids
        )
        self.motion_times[env_ids_t] = sampled_times
        self.episode_length_buf[env_ids_t] = 0
        clip_starts = self.motion.motion_starts[self.motion.clip_index(sampled_times)]
        prev_times = torch.maximum(sampled_times - 1, clip_starts)
        self.last_action[env_ids_t] = (
            (self.motion.joint_pos[sampled_times] - self.default_joint_pos)
            / self.cfg.action_scale
        ).clamp(-self.cfg.action_clamp, self.cfg.action_clamp)
        self.prev_last_action[env_ids_t] = (
            (self.motion.joint_pos[prev_times] - self.default_joint_pos)
            / self.cfg.action_scale
        ).clamp(-self.cfg.action_clamp, self.cfg.action_clamp)

        # 2. Domain randomization per reset env
        self._randomize_dr(env_ids_np, env_ids_t)

        # Initialize delayed servo setpoint buffers (1-step & 2-step) to the reset reference pose
        self.prev_exec_action[env_ids_t] = self.last_action[env_ids_t]
        self.prev2_exec_action[env_ids_t] = self.prev_last_action[env_ids_t]
        init_exec_np = (
            self.last_action[env_ids_t].detach().cpu().numpy().astype(np.float64)
        )
        init_prev_exec_np = (
            self.prev_last_action[env_ids_t].detach().cpu().numpy().astype(np.float64)
        )
        self.prev_q_sp_np[env_ids_np] = np.clip(
            self.default_joint_pos_np[None, :]
            + self.cfg.action_scale * init_exec_np
            - self.raw_encoder_bias_np[env_ids_np],
            self.jnt_lo_np[None, :],
            self.jnt_hi_np[None, :],
        )
        self.prev2_q_sp_np[env_ids_np] = np.clip(
            self.default_joint_pos_np[None, :]
            + self.cfg.action_scale * init_prev_exec_np
            - self.raw_encoder_bias_np[env_ids_np],
            self.jnt_lo_np[None, :],
            self.jnt_hi_np[None, :],
        )

        # 3. Write initial MuJoCo generalized coordinates & velocities
        ref_full = self.motion.full_state(sampled_times).detach().cpu().numpy().astype(
            np.float64
        )
        ref_root_pos = ref_full[:, 0:3].copy()
        lo_xy, hi_xy = self.cfg.reset_xy_range
        if hi_xy > lo_xy:
            ref_root_pos[:, 0:2] += np.random.uniform(lo_xy, hi_xy, size=(k, 2))
        ref_root_quat = ref_full[:, 3:7].copy()
        ref_qj = ref_full[:, 7:17].copy()
        ref_lin_vel_w = ref_full[:, 17:20].copy()
        ref_ang_vel_w = ref_full[:, 20:23].copy()
        ref_ang_vel_b = _quat_rotate_inverse_np(ref_root_quat, ref_ang_vel_w)
        ref_vj = ref_full[:, 23:33].copy()

        # Optional reset-only state perturbation (for push/balance recovery without polluting WM steps)
        if self.cfg.enable_reset_perturbation and self.cfg.reset_perturb_prob > 0.0:
            pmask = np.random.random(k) < float(self.cfg.reset_perturb_prob)
            n_p = int(np.sum(pmask))
            if n_p > 0:
                tilt_lim = float(self.cfg.reset_tilt_rad)
                if tilt_lim > 0.0:
                    d_roll = np.random.uniform(-tilt_lim, tilt_lim, size=(n_p,))
                    d_pitch = np.random.uniform(-tilt_lim, tilt_lim, size=(n_p,))
                    cr, sr = np.cos(0.5 * d_roll), np.sin(0.5 * d_roll)
                    cp, sp = np.cos(0.5 * d_pitch), np.sin(0.5 * d_pitch)
                    # Local roll-pitch perturbation quaternion (wxyz)
                    dq = np.stack([cp * cr, cp * sr, sp * cr, -sp * sr], axis=-1)
                    q_new = _quat_mul_np(ref_root_quat[pmask], dq)
                    q_new /= np.linalg.norm(q_new, axis=-1, keepdims=True)
                    ref_root_quat[pmask] = q_new
                    # Small vertical lift to avoid initial foot-edge floor penetration
                    ref_root_pos[pmask, 2] += 0.002

                v_lim = float(self.cfg.reset_lin_vel_xy)
                if v_lim > 0.0:
                    ref_lin_vel_w[pmask, 0:2] += np.random.uniform(
                        -v_lim, v_lim, size=(n_p, 2)
                    )

                w_lim = float(self.cfg.reset_ang_vel_xy)
                if w_lim > 0.0:
                    ref_ang_vel_b[pmask, 0:2] += np.random.uniform(
                        -w_lim, w_lim, size=(n_p, 2)
                    )

                qj_lim = float(self.cfg.reset_joint_pos_rad)
                if qj_lim > 0.0:
                    ref_qj[pmask] = np.clip(
                        ref_qj[pmask]
                        + np.random.uniform(-qj_lim, qj_lim, size=(n_p, NUM_JOINTS)),
                        self.jnt_lo_np[None, :] + 1e-3,
                        self.jnt_hi_np[None, :] - 1e-3,
                    )

        self.mj_state[env_ids_np, 0] = 0.0
        self.mj_state[env_ids_np, 1:4] = ref_root_pos
        self.mj_state[env_ids_np, 4:8] = ref_root_quat
        self.mj_state[env_ids_np, 8:18] = ref_qj
        self.mj_state[env_ids_np, 18:21] = ref_lin_vel_w
        self.mj_state[env_ids_np, 21:24] = ref_ang_vel_b
        self.mj_state[env_ids_np, 24:34] = ref_vj

    def _ensure_mutable_buffers(self) -> None:
        """Clone persistent state tensors out of InferenceMode if needed."""
        for attr in (
            "motion_times",
            "episode_length_buf",
            "last_action",
            "prev_last_action",
            "prev_exec_action",
            "prev2_exec_action",
            "raw_encoder_bias",
            "sim_ctx",
            "obs_history",
            "full_state",
            "aux_state",
            "rep_state",
            "actor_obs_clean",
            "actor_goal",
        ):
            t: torch.Tensor = getattr(self, attr)
            if t.is_inference():
                setattr(self, attr, t.clone())

    def reset(
        self,
        env_ids: torch.Tensor | Sequence[int] | None = None,
        clip_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Reset specified environments (all if ``env_ids=None``) and return observations."""
        if not torch.is_inference_mode_enabled():
            self._ensure_mutable_buffers()
        if env_ids is None:
            env_ids_t = torch.arange(
                self.num_envs, dtype=torch.long, device=self.device
            )
            reset_all = True
        else:
            env_ids_t = torch.as_tensor(
                env_ids, dtype=torch.long, device=self.device
            ).reshape(-1)
            reset_all = env_ids_t.numel() == self.num_envs

        self._reset_indices(env_ids_t, clip_ids=clip_ids)
        self._refresh_derived_obs()

        if env_ids_t.numel() > 0:
            clean_sub = self.actor_obs_clean[env_ids_t]
            seed_sub = (
                self.representation.add_proprio_noise(clean_sub)
                if self.cfg.add_obs_noise
                else clean_sub
            )
            repeated = seed_sub.unsqueeze(1).repeat(1, self.cfg.history_length, 1)
            if reset_all:
                self.obs_history.copy_(repeated)
            else:
                self.obs_history[env_ids_t] = repeated

        return self.get_observations()

    def get_observations(self) -> dict[str, torch.Tensor]:
        """Return current observation dictionary on ``self.device``."""
        return {
            "rep_state": self.rep_state,
            "aux_state": self.aux_state,
            "actor_obs": self.actor_obs_clean,
            "obs_history": self.obs_history,
            "actor_goal": self.actor_goal,
            "sim_ctx": self.sim_ctx,
            "motion_times": self.motion_times,
        }

    def step(
        self, raw_actions: torch.Tensor
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        """Step all parallel environments by ``decimation`` MuJoCo substeps (50 Hz)."""
        if raw_actions.shape != (self.num_envs, NUM_JOINTS):
            raise ValueError(
                f"Expected raw_actions of shape ({self.num_envs}, {NUM_JOINTS}), "
                f"got {tuple(raw_actions.shape)}"
            )

        # Snapshot pre-step state for ReplayBuffer ingestion
        pre_full_state = self.full_state.clone()
        pre_actor_obs_clean = self.actor_obs_clean.clone()
        pre_sim_ctx = self.sim_ctx.clone()
        pre_motion_time = self.motion_times.clone()
        prev_action = self.last_action.clone()
        prev_prev_action = self.prev_last_action.clone()
        prev_exec_action = self.prev_exec_action.clone()
        prev2_exec_action = self.prev2_exec_action.clone()

        raw_act = raw_actions.detach().to(device=self.device, dtype=torch.float32)
        clamped_raw = raw_act.clamp(-self.cfg.action_clamp, self.cfg.action_clamp)
        alpha = float(self.cfg.action_ema_alpha)
        smooth_action = (
            clamped_raw
            if alpha >= 1.0
            else alpha * clamped_raw + (1.0 - alpha) * prev_action
        )

        if self.cfg.add_action_noise and self.cfg.action_noise_std > 0.0:
            eps = torch.randn_like(smooth_action) * self.cfg.action_noise_std
            exec_actions = (smooth_action + eps).clamp(
                -self.cfg.action_clamp, self.cfg.action_clamp
            )
        else:
            exec_actions = smooth_action

        # Servo position setpoints with per-env substep transport delay (2 ms/substep).
        # Encoder calibration bias convention: q_meas = q_phys + b.
        # Driving q_meas -> q_cmd therefore targets physical position q_phys = q_cmd - b.
        exec_np = exec_actions.cpu().numpy().astype(np.float64)
        q_sp = np.clip(
            self.default_joint_pos_np[None, :]
            + self.cfg.action_scale * exec_np
            - self.raw_encoder_bias_np,
            self.jnt_lo_np[None, :],
            self.jnt_hi_np[None, :],
        )
        d_sub = self.action_delay_substeps_np[:, None, None]
        self.ctrl_buf[:] = np.where(
            self._substep_grid < (d_sub - self.decimation),
            self.prev2_q_sp_np[:, None, :],
            np.where(
                self._substep_grid < d_sub,
                self.prev_q_sp_np[:, None, :],
                q_sp[:, None, :],
            ),
        )
        self.prev2_q_sp_np[:] = self.prev_q_sp_np
        self.prev_q_sp_np[:] = q_sp

        # Parallel C++ thread-pool rollout across all environments
        self._rollout_engine.rollout(
            self.models,
            self.thread_data,
            self.mj_state,
            self.ctrl_buf,
            skip_checks=True,
            nstep=self.decimation,
            state=self.state_out,
        )
        next_mj = self.state_out[:, -1, :]

        # Guard against NaN / diverged physics states before FK
        finite_row = np.isfinite(next_mj).all(axis=-1) & (
            np.abs(next_mj[:, 1:34]).max(axis=-1) < 1e4
        )
        bad_mask_np = ~finite_row
        if np.any(bad_mask_np):
            # Restore pre-step finite mj_state on diverged rows so FK stays finite,
            # while flagging those environments as terminated below.
            next_mj = next_mj.copy()
            next_mj[bad_mask_np] = self.mj_state[bad_mask_np]
        self.mj_state[:] = next_mj

        bad_mask = torch.from_numpy(bad_mask_np).to(
            device=self.device, dtype=torch.bool
        )

        # Post-step state before auto-reset (scored against current reference frame,
        # matching mjlab & WorldModelEnv._wm_step!)
        post_full_state = self._extract_full_state(self.mj_state)
        post_aux_state = self.representation.extract_aux_state(post_full_state)
        post_rep_state = self.representation.represent(post_full_state)
        post_joint_state = self.representation.joint_state(post_rep_state)

        ref_pos_w, ref_quat_w, ref_lin_w, ref_ang_w = self.motion.body_state(
            pre_motion_time
        )
        ref_joint_pos = self.motion.joint_pos[pre_motion_time]
        ref_joint_vel = self.motion.joint_vel[pre_motion_time]
        rewards = self.representation.compute_reward(
            post_rep_state,
            post_aux_state,
            post_joint_state,
            smooth_action,
            prev_action,
            ref_pos_w,
            ref_quat_w,
            ref_lin_w,
            ref_ang_w,
            target_joint_pos=ref_joint_pos,
            target_joint_vel=ref_joint_vel,
            prev_last_action=prev_prev_action,
        )
        rewards = torch.where(bad_mask, torch.zeros_like(rewards), rewards)

        hard_term = (
            self.representation.compute_hard_termination(
                post_aux_state, ref_pos_w, ref_quat_w
            )
            | bad_mask
        )

        self.episode_length_buf += 1
        next_motion_times = pre_motion_time + 1
        clip_end = self.motion.is_clip_end(next_motion_times, curr_times=pre_motion_time)
        max_len_reached = self.episode_length_buf >= self.max_episode_length
        time_outs = max_len_reached | clip_end

        # Physical failure (hard_term) takes precedence over time-limit / clip-end truncation
        terminated = hard_term
        truncated = time_outs & ~hard_term
        dones = hard_term | time_outs

        # Store pre-reset transition dict for ReplayBuffer & Eval
        self.transition = {
            "state": pre_full_state,
            "post_full_state": post_full_state,
            "action": exec_actions,
            "prev_exec_action": prev_exec_action,
            "prev2_exec_action": prev2_exec_action,
            "raw_action": smooth_action,
            "prev_action": prev_action,
            "prev_prev_action": prev_prev_action,
            "motion_time": pre_motion_time,
            "actor_obs": pre_actor_obs_clean,
            "sim_ctx": pre_sim_ctx,
            "terminated": terminated,
            "truncated": truncated,
        }

        # Advance surviving environments and auto-reset done environments
        self.motion_times = torch.where(dones, pre_motion_time, next_motion_times)
        self.prev_last_action = prev_action
        self.last_action = smooth_action.clone()
        self.prev2_exec_action = prev_exec_action
        self.prev_exec_action = exec_actions.clone()

        done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            self._reset_indices(done_ids)

        self._refresh_derived_obs()

        # Advance noisy proprio history ring (reset rows repeat single new realization)
        next_sensor = (
            self.representation.add_proprio_noise(self.actor_obs_clean)
            if self.cfg.add_obs_noise
            else self.actor_obs_clean
        )
        shifted = torch.cat(
            [self.obs_history[:, 1:], next_sensor.unsqueeze(1)], dim=1
        )
        self.obs_history = torch.where(
            dones.view(-1, 1, 1), next_sensor.unsqueeze(1), shifted
        )

        info: dict[str, Any] = {
            "time_outs": time_outs,
            "hard_term": hard_term,
            "terminated": terminated,
            "truncated": truncated,
            "clip_end": clip_end,
            "transition": self.transition,
        }
        return self.get_observations(), rewards, dones, info
