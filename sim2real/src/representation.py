"""Generalized-coordinate representation, SimContext, reward, and termination for BoxMini."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.config import (
    FOOT_BODY_INDICES,
    NUM_BODIES,
    NUM_JOINTS,
    PROPRIO_NOISE_HALF_WIDTHS,
    SIM_CTX_DIM,
    EnvConfig,
    resolve_device,
)
from src.kinematics import BoxMiniFK
from src.math_utils import (
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_integrate,
    quat_inv,
    quat_mul,
    rotation_error_magnitude,
    small_matmul,
    yaw_quat,
)
from src.motion_lib import MotionLibrary

_DEGENERATE_HALF_WIDTH = 1e-3


def _mean_scale(lo: float, hi: float) -> tuple[float, float]:
    if hi < lo:
        raise ValueError(f"Empty DR range: lo={lo}, hi={hi}")
    half = 0.5 * (hi - lo)
    return 0.5 * (lo + hi), half if half > _DEGENERATE_HALF_WIDTH else 1.0


class SimContext:
    """Normalized 45-dim domain-randomization context.

    Column layout (45 dims in ``[-1, 1]``):
      - ``[0:1]``   : ``floor_friction`` (1)
      - ``[1:4]``   : ``base_com`` delta ``(dx, dy, dz)`` (3)
      - ``[4:14]``  : ``encoder_bias`` (10)
      - ``[14:15]`` : ``action_delay_substeps`` (1)
      - ``[15:25]`` : ``servo_kp_torque_scale`` (10)
      - ``[25:35]`` : ``joint_damping_scale`` (10)
      - ``[35:45]`` : ``joint_frictionloss_scale`` (10)
    """

    def __init__(
        self,
        ranges: list[tuple[float, float]],
        device: torch.device | str = "cpu",
    ) -> None:
        if len(ranges) != SIM_CTX_DIM:
            raise ValueError(f"Expected {SIM_CTX_DIM} DR ranges, got {len(ranges)}")
        dev = torch.device(device)
        stats = [_mean_scale(lo, hi) for lo, hi in ranges]
        self.mean: torch.Tensor = torch.tensor(
            [m for m, _ in stats], dtype=torch.float32, device=dev
        )
        self.scale: torch.Tensor = torch.tensor(
            [s for _, s in stats], dtype=torch.float32, device=dev
        )

    @classmethod
    def from_config(
        cls, cfg: EnvConfig, device: torch.device | str | None = None
    ) -> SimContext:
        dev = resolve_device(cfg.device if device is None else device)
        return cls(cfg.dr_ranges(), device=dev)

    @property
    def output_dim(self) -> int:
        return SIM_CTX_DIM

    def normalize(self, raw_values: torch.Tensor) -> torch.Tensor:
        return (raw_values - self.mean) / self.scale

    def denormalize(
        self, sim_ctx: torch.Tensor, columns: slice | None = None
    ) -> torch.Tensor:
        if columns is None:
            return sim_ctx * self.scale + self.mean
        return sim_ctx[..., columns] * self.scale[columns] + self.mean[columns]


# ---------------------------------------------------------------------------
# Gencoord state & goal helpers (aligned with official supermimic)
# ---------------------------------------------------------------------------


def infer_num_joints_from_state_dim(state_dim: int) -> int:
    if state_dim < 13 or (state_dim - 13) % 2 != 0:
        raise ValueError(
            f"Invalid full-state dim {state_dim}: expected 13 + 2 * num_joints"
        )
    return (state_dim - 13) // 2


def rep_state_dim_from_num_joints(num_joints: int) -> int:
    return 10 + 2 * num_joints


def decompose_state(
    full_state: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Decompose ``full_state (..., 33)`` -> ``(root_pos, root_quat, qj, v_w, w_w, vj)``."""
    n = infer_num_joints_from_state_dim(full_state.shape[-1])
    i_qj = 7
    i_lin = i_qj + n
    i_ang = i_lin + 3
    i_vj = i_ang + 3
    return (
        full_state[..., 0:3],
        full_state[..., 3:7],
        full_state[..., i_qj:i_lin],
        full_state[..., i_lin:i_ang],
        full_state[..., i_ang:i_vj],
        full_state[..., i_vj : i_vj + n],
    )


def decompose_rep_state(
    rep_state: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Decompose ``rep_state (..., 30)`` -> ``(z, g_b, v_b, w_b, qj, vj)``."""
    if rep_state.shape[-1] < 10 or (rep_state.shape[-1] - 10) % 2 != 0:
        raise ValueError(
            f"Invalid rep-state dim {rep_state.shape[-1]}: expected 10 + 2 * num_joints"
        )
    n = (rep_state.shape[-1] - 10) // 2
    return (
        rep_state[..., 0:1],
        rep_state[..., 1:4],
        rep_state[..., 4:7],
        rep_state[..., 7:10],
        rep_state[..., 10 : 10 + n],
        rep_state[..., 10 + n : 10 + 2 * n],
    )


def compute_gencoord_state(full_state: torch.Tensor) -> torch.Tensor:
    """Convert ``full_state (..., 33)`` into ``rep_state (..., 30)``."""
    root_pos, root_quat, qj, root_lin_vel, root_ang_vel, vj = decompose_state(
        full_state
    )
    z = root_pos[..., 2:3]
    world_down = torch.zeros_like(root_lin_vel)
    world_down[..., 2] = -1.0
    g_b = quat_apply_inverse(root_quat, world_down)
    v_b = quat_apply_inverse(root_quat, root_lin_vel)
    w_b = quat_apply_inverse(root_quat, root_ang_vel)
    return torch.cat([z, g_b, v_b, w_b, qj, vj], dim=-1)


def reanchor_targets(
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
    target_lin_vel: torch.Tensor,
    target_ang_vel: torch.Tensor,
    pred_root_pos: torch.Tensor,
    pred_root_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Re-anchor target body poses & velocities to predicted root xy + yaw (matching ``tracking_reward.py``)."""
    anchor_pos = target_pos[..., 0:1, :]
    delta_pos = torch.cat([pred_root_pos[..., :2], target_pos[..., 0, 2:3]], dim=-1)
    delta_mat = matrix_from_quat(
        yaw_quat(quat_mul(pred_root_quat, quat_inv(target_quat[..., 0, :])))
    ).unsqueeze(-3)

    def _rotate(vec: torch.Tensor) -> torch.Tensor:
        return small_matmul(delta_mat, vec.unsqueeze(-1))[..., 0]

    rel_pos = target_pos - anchor_pos
    tgt_pos = delta_pos.unsqueeze(-2) + _rotate(rel_pos)
    tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
    tgt_lin_vel = _rotate(target_lin_vel)
    tgt_ang_vel = _rotate(target_ang_vel)
    return tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel


def _compute_soft_joint_limits(
    joint_limits: torch.Tensor, soft_factor: float
) -> torch.Tensor:
    mid = 0.5 * (joint_limits[:, 0] + joint_limits[:, 1])
    half = 0.5 * (joint_limits[:, 1] - joint_limits[:, 0]) * soft_factor
    return torch.stack([mid - half, mid + half], dim=-1)


class GenCoordRepresentation(nn.Module):
    """Generalized-coordinate state representation for BoxMini (aligned with SuperMimic).

    Dimensions:
      - ``full_state`` : 33 ``[root_pos(3), root_quat(4), qj(10), v_w(3), w_w(3), vj(10)]``
      - ``aux_state``  : 7  ``[root_pos(3), root_quat(4)]``
      - ``rep_state``  : 30 ``[z(1), g_b(3), v_b(3), w_b(3), qj(10), vj(10)]``
      - ``prediction`` : 16 ``[dv_b(3), dw_b(3), dvj(10)]``
      - ``wm_obs``     : 26 ``[g_b(3), w_b(3), qj - q0 + enc_bias(10), vj(10)]``
      - ``proprio_obs``: 36 ``[wm_obs(26), last_action(10)]``
    """

    default_joint_pos: torch.Tensor
    joint_limits: torch.Tensor
    soft_joint_pos_limits: torch.Tensor
    _proprio_noise_bounds: torch.Tensor

    LOSS_WEIGHT_CONFIG: dict[str, str] = {
        "root_pos": "nominal_error_root_pose_pos",
        "root_ori": "nominal_error_root_pose_ori",
        "root_lin_vel": "nominal_error_root_lin_vel",
        "root_ang_vel": "nominal_error_root_ang_vel",
        "joint_pos": "nominal_error_joint_pos",
        "joint_vel": "nominal_error_joint_vel",
    }

    def __init__(
        self,
        cfg: EnvConfig,
        fk: BoxMiniFK,
        default_joint_pos: torch.Tensor,
        joint_limits: torch.Tensor,
        sim_context: SimContext | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.fk = fk
        self.num_joints: int = NUM_JOINTS
        self.num_bodies: int = NUM_BODIES
        self.full_state_dim: int = 13 + 2 * NUM_JOINTS  # 33
        self.aux_state_dim: int = 7
        self.rep_state_dim: int = rep_state_dim_from_num_joints(NUM_JOINTS)  # 30
        self.prediction_dim: int = 6 + NUM_JOINTS  # 16

        self.dt: float = cfg.step_dt
        self.substep_coeff: float = (cfg.decimation + 1) / (2.0 * cfg.decimation)

        self.anchor_pos_threshold: float = cfg.anchor_pos_threshold
        self.anchor_ori_threshold: float = cfg.anchor_ori_threshold
        self.termination_softness: float = cfg.termination_softness

        self.sim_context: SimContext = (
            SimContext(cfg.dr_ranges(), device=default_joint_pos.device)
            if sim_context is None
            else sim_context
        )
        self._enc_bias_slice = slice(4, 4 + NUM_JOINTS)

        q0 = default_joint_pos.detach().float().reshape(NUM_JOINTS)
        jlim = joint_limits.detach().float().reshape(NUM_JOINTS, 2)
        soft_jlim = _compute_soft_joint_limits(jlim, cfg.soft_joint_pos_limit_factor)

        self.register_buffer("default_joint_pos", q0, persistent=False)
        self.register_buffer("joint_limits", jlim, persistent=False)
        self.register_buffer("soft_joint_pos_limits", soft_jlim, persistent=False)
        self.register_buffer(
            "_proprio_noise_bounds",
            self.proprio_noise_bounds(NUM_JOINTS, q0.device),
            persistent=False,
        )

    # ------------------------------------------------------------------
    # State representation & semi-implicit integration
    # ------------------------------------------------------------------

    def represent(self, full_state: torch.Tensor) -> torch.Tensor:
        flat = full_state.reshape(-1, self.full_state_dim)
        rep = compute_gencoord_state(flat)
        return rep.reshape(*full_state.shape[:-1], self.rep_state_dim)

    def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
        return full_state[..., :7]

    def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
        _, _, _, _, qj, vj = decompose_rep_state(rep_state)
        return torch.cat([qj, vj], dim=-1)

    def apply_prediction(
        self,
        aux_state: torch.Tensor,
        curr_rep_state: torch.Tensor,
        prediction: torch.Tensor,
        dt: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Semi-implicit joint-space integration with ``substep_coeff = 0.55``."""
        step_dt = self.dt if dt is None else dt
        n = self.num_joints
        c = self.substep_coeff
        _, _, v_b, w_b, qj, vj = decompose_rep_state(curr_rep_state)
        dv_b = prediction[..., 0:3]
        dw_b = prediction[..., 3:6]
        dvj = prediction[..., 6 : 6 + n]

        next_v_cur = v_b + dv_b
        next_w_cur = w_b + dw_b
        next_vj = vj + dvj
        next_qj = qj + (vj + c * dvj) * step_dt

        root_pos = aux_state[..., :3]
        root_quat = aux_state[..., 3:7]
        v_global = quat_apply(root_quat, next_v_cur)
        w_global = quat_apply(root_quat, next_w_cur)
        v_pose = quat_apply(root_quat, v_b + c * dv_b)
        w_pose = quat_apply(root_quat, w_b + c * dw_b)
        next_root_pos = root_pos + v_pose * step_dt
        next_root_quat = quat_integrate(root_quat, w_pose, step_dt)

        next_v_b = quat_apply_inverse(next_root_quat, v_global)
        next_w_b = quat_apply_inverse(next_root_quat, w_global)
        world_down = torch.zeros_like(v_global)
        world_down[..., 2] = -1.0
        next_g_b = quat_apply_inverse(next_root_quat, world_down)

        next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
        next_rep = torch.cat(
            [next_root_pos[..., 2:3], next_g_b, next_v_b, next_w_b, next_qj, next_vj],
            dim=-1,
        )
        return next_aux, next_rep

    def loss_blocks(
        self, rep_state: torch.Tensor, aux_state: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        _, _, root_lin_vel, root_ang_vel, joint_pos, joint_vel = decompose_rep_state(
            rep_state
        )
        rot = matrix_from_quat(aux_state[..., 3:7]).flatten(-2, -1)
        return {
            "root_pos": aux_state[..., :3],
            "root_ori": rot * math.sqrt(0.5),
            "root_lin_vel": root_lin_vel,
            "root_ang_vel": root_ang_vel,
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
        }

    def world_frame_bodies(
        self, aux_state: torch.Tensor, rep_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
        root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
        pos, quat, lin_vel, ang_vel = self.fk(
            root_pos,
            root_quat,
            qj,
            quat_apply(root_quat, v_b),
            quat_apply(root_quat, w_b),
            vj,
        )
        return pos, matrix_from_quat(quat), lin_vel, ang_vel

    # ------------------------------------------------------------------
    # Proprio & goal observations
    # ------------------------------------------------------------------

    def proprio_term_widths(self, num_actions: int = NUM_JOINTS) -> list[int]:
        return [3, 3, self.num_joints, self.num_joints, num_actions]

    def proprio_obs_dim(self, num_actions: int = NUM_JOINTS) -> int:
        return sum(self.proprio_term_widths(num_actions))

    def proprio_noise_bounds(
        self, num_actions: int, device: torch.device | str
    ) -> torch.Tensor:
        widths = self.proprio_term_widths(num_actions)
        halves = PROPRIO_NOISE_HALF_WIDTHS.values()
        return torch.cat(
            [
                torch.full((w,), h, dtype=torch.float32, device=device)
                for w, h in zip(widths, halves, strict=True)
            ]
        )

    def add_proprio_noise(self, obs: torch.Tensor) -> torch.Tensor:
        noise = (torch.rand_like(obs) * 2.0 - 1.0) * self._proprio_noise_bounds
        return obs + noise.detach()

    def decode_encoder_bias(self, sim_ctx: torch.Tensor) -> torch.Tensor:
        return self.sim_context.denormalize(sim_ctx, self._enc_bias_slice)

    def compute_wm_obs(
        self,
        rep_state: torch.Tensor,
        joint_state: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Synthesize 26-dim state proprio ``[g_b(3), w_b(3), qj - q0 + enc_bias(10), vj(10)]``."""
        _, g_b, _, w_b, _, _ = decompose_rep_state(rep_state)
        qj, vj = joint_state.chunk(2, dim=-1)
        enc_bias = self.decode_encoder_bias(sim_ctx)
        qj_rel = qj - self.default_joint_pos + enc_bias
        return torch.cat([g_b, w_b, qj_rel, vj], dim=-1)

    def compute_actor_sensor(
        self,
        rep_state: torch.Tensor,
        joint_state: torch.Tensor,
        last_action: torch.Tensor,
        sim_ctx: torch.Tensor,
        noisy: bool = False,
    ) -> torch.Tensor:
        """Return 36-dim proprio sensor, optionally adding uniform noise."""
        wm_obs = self.compute_wm_obs(rep_state, joint_state, sim_ctx)
        obs = torch.cat([wm_obs, last_action], dim=-1)
        return self.add_proprio_noise(obs) if noisy else obs

    def compute_wm_goal(
        self,
        motion: MotionLibrary,
        motion_times: torch.Tensor,
        aux_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return motion.compute_goal(
            motion_times, aux_state[..., :3], aux_state[..., 3:7]
        )

    # ------------------------------------------------------------------
    # Reward & Termination (BoxMini-scaled, matching official formulas)
    # ------------------------------------------------------------------

    def compute_reward(
        self,
        next_rep_state: torch.Tensor,
        next_aux_state: torch.Tensor,
        next_joint_state: torch.Tensor,
        action: torch.Tensor,
        last_action: torch.Tensor,
        target_body_pos_w: torch.Tensor,
        target_body_quat_w: torch.Tensor,
        target_body_lin_vel_w: torch.Tensor,
        target_body_ang_vel_w: torch.Tensor,
        target_joint_pos: torch.Tensor | None = None,
        target_joint_vel: torch.Tensor | None = None,
        prev_last_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gaussian-kernel whole-body + foot + joint tracking reward with 1st/2nd-order smoothing."""
        pred_pos, pred_rot_mat, pred_lin_vel, pred_ang_vel = self.world_frame_bodies(
            next_aux_state, next_rep_state
        )
        tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = reanchor_targets(
            target_body_pos_w,
            target_body_quat_w,
            target_body_lin_vel_w,
            target_body_ang_vel_w,
            next_aux_state[..., :3],
            next_aux_state[..., 3:7],
        )

        cfg = self.cfg
        joint_pos, joint_vel = next_joint_state.chunk(2, dim=-1)

        root_pos_err = torch.sum(
            (pred_pos[..., 0, :] - target_body_pos_w[..., 0, :]) ** 2, dim=-1
        )
        root_ori_err = (
            rotation_error_magnitude(
                pred_rot_mat[..., 0, :, :],
                matrix_from_quat(target_body_quat_w[..., 0, :]),
            )
            ** 2
        )
        body_pos_err = torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(dim=-1)
        foot_pos_err = torch.sum(
            (pred_pos[..., FOOT_BODY_INDICES, :] - tgt_pos[..., FOOT_BODY_INDICES, :])
            ** 2,
            dim=-1,
        ).mean(dim=-1)
        joint_pos_err = (
            ((joint_pos - target_joint_pos) ** 2).mean(dim=-1)
            if target_joint_pos is not None
            else torch.zeros_like(root_pos_err)
        )
        joint_vel_err = (
            ((joint_vel - target_joint_vel) ** 2).mean(dim=-1)
            if target_joint_vel is not None
            else torch.zeros_like(root_pos_err)
        )
        body_ori_err = (
            rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2
        ).mean(dim=-1)
        body_lin_err = torch.sum(
            (pred_lin_vel - tgt_lin_vel) ** 2, dim=-1
        ).mean(dim=-1)
        body_ang_err = torch.sum(
            (pred_ang_vel - tgt_ang_vel) ** 2, dim=-1
        ).mean(dim=-1)

        terms = (
            (root_pos_err, cfg.rew_root_pos, cfg.root_pos_std),
            (root_ori_err, cfg.rew_root_ori, cfg.root_ori_std),
            (body_pos_err, cfg.rew_body_pos, cfg.body_pos_std),
            (foot_pos_err, cfg.rew_foot_pos, cfg.foot_pos_std),
            (joint_pos_err, cfg.rew_joint_pos, cfg.joint_pos_std),
            (joint_vel_err, cfg.rew_joint_vel, cfg.joint_vel_std),
            (body_ori_err, cfg.rew_body_ori, cfg.body_ori_std),
            (body_lin_err, cfg.rew_body_lin_vel, cfg.body_lin_vel_std),
            (body_ang_err, cfg.rew_body_ang_vel, cfg.body_ang_vel_std),
        )
        tracking = sum(w * torch.exp(-err / (std * std)) for err, w, std in terms)

        action_rate = torch.sum((action - last_action) ** 2, dim=-1)
        action_acc = (
            torch.sum((action - 2.0 * last_action + prev_last_action) ** 2, dim=-1)
            if prev_last_action is not None
            else torch.zeros_like(action_rate)
        )
        lo, hi = self.soft_joint_pos_limits.unbind(dim=-1)
        joint_limit = (
            (lo - joint_pos).clamp(min=0.0) + (joint_pos - hi).clamp(min=0.0)
        ).sum(dim=-1)

        total = (
            tracking
            + cfg.rew_action_rate * action_rate
            + cfg.rew_action_acc * action_acc
            + cfg.rew_joint_limit * joint_limit
        )
        return self.dt * total

    # Alias matching official StateRepresentation method name
    compute_wm_reward_from_reference = compute_reward

    def _normalized_termination_errors(
        self,
        aux_state: torch.Tensor,
        ref_body_pos_w: torch.Tensor,
        ref_body_quat_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        anchor_pos_w = ref_body_pos_w[..., 0, :]
        anchor_quat_w = ref_body_quat_w[..., 0, :]
        root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
        height_error = (anchor_pos_w[..., 2] - root_pos[..., 2]).abs()
        ref_gravity_z = 2.0 * (anchor_quat_w[..., 1:3] ** 2).sum(dim=-1) - 1.0
        root_gravity_z = 2.0 * (root_quat[..., 1:3] ** 2).sum(dim=-1) - 1.0
        tilt_error = (ref_gravity_z - root_gravity_z).abs()
        return (
            height_error / self.anchor_pos_threshold,
            tilt_error / self.anchor_ori_threshold,
        )

    def compute_soft_termination(
        self,
        aux_state: torch.Tensor,
        ref_body_pos_w: torch.Tensor,
        ref_body_quat_w: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable termination probability matching ``WorldModelEnv._compute_term_prob``."""
        h_norm, t_norm = self._normalized_termination_errors(
            aux_state, ref_body_pos_w, ref_body_quat_w
        )
        normalized_error = torch.maximum(h_norm, t_norm)
        return torch.sigmoid((normalized_error - 1.0) / self.termination_softness)

    def compute_hard_termination(
        self,
        aux_state: torch.Tensor,
        ref_body_pos_w: torch.Tensor,
        ref_body_quat_w: torch.Tensor,
    ) -> torch.Tensor:
        """Boolean hard termination matching real-sim height and tilt thresholds."""
        h_norm, t_norm = self._normalized_termination_errors(
            aux_state, ref_body_pos_w, ref_body_quat_w
        )
        return (h_norm > 1.0) | (t_norm > 1.0)
