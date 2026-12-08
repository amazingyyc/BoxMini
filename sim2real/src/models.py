"""Neural network architectures for BoxMini SuperMimic: Dynamics, MultiEncoderAE, Critic, and Normalizer.

Aligned with ``supermimic.models`` and ``supermimic.tasks.task_spec``, implemented in pure PyTorch
without requiring ``rsl_rl`` or ``tensordict``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from src.math_utils import quat_apply_inverse
from src.motion_lib import MotionLibrary
from src.representation import GenCoordRepresentation


class EmpiricalNormalization(nn.Module):
    """Running Welford mean/std normalizer matching ``rsl_rl.modules.EmpiricalNormalization``.

    ``forward()`` is a pure normalization read ``(x - mean) / (std + eps)`` safe inside BPTT
    rollouts; statistics only advance when ``update(x)`` is explicitly called in ``train()`` mode.
    """

    _mean: torch.Tensor
    _var: torch.Tensor
    _std: torch.Tensor
    count: torch.Tensor

    def __init__(
        self,
        shape: int,
        eps: float = 1e-2,
    ) -> None:
        super().__init__()
        self.dim = int(shape)
        self.eps = float(eps)

        self.register_buffer("_mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("_var", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("_std", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + self.eps)

    @torch.jit.unused
    def update(self, x: torch.Tensor) -> None:
        if not self.training:
            return
        x_2d = x.detach().reshape(-1, self.dim).float()
        batch_size = x_2d.shape[0]
        if batch_size == 0:
            return

        with torch.no_grad():
            count_old = self.count.to(dtype=torch.float32)
            count_new = count_old + float(batch_size)
            mean_batch = x_2d.mean(dim=0)
            delta = mean_batch - self._mean
            self._mean.add_(delta * (float(batch_size) / count_new))

            var_batch = x_2d.var(dim=0, unbiased=False)
            m2 = (
                self._var * count_old
                + var_batch * float(batch_size)
                + delta.square() * (count_old * float(batch_size) / count_new)
            )
            self._var.copy_(m2 / count_new)
            self._std.copy_(torch.sqrt(self._var.clamp(min=0.0)))
            self.count.add_(batch_size)


def build_mlp(
    input_dim: int,
    hidden_dims: tuple[int, ...],
    output_dim: int,
) -> nn.Sequential:
    """Build ``input_dim -> (Linear -> LayerNorm -> GELU)* -> Linear(output_dim)``."""
    layers: list[nn.Module] = []
    curr = int(input_dim)
    for h in hidden_dims:
        h_int = int(h)
        layers.extend([nn.Linear(curr, h_int), nn.LayerNorm(h_int), nn.GELU()])
        curr = h_int
    layers.append(nn.Linear(curr, int(output_dim)))
    return nn.Sequential(*layers)


class Dynamics(nn.Module):
    """Differentiable world-model dynamics ``(rep_state, action, aux_state, sim_ctx) -> (next_aux, next_rep)``."""

    action_scale: torch.Tensor
    action_offset: torch.Tensor

    def __init__(
        self,
        representation: GenCoordRepresentation,
        num_actions: int,
        sim_ctx_dim: int,
        action_scale: torch.Tensor | float,
        action_offset: torch.Tensor,
        hidden_dims: tuple[int, ...] = (512, 512, 512),
    ) -> None:
        super().__init__()
        self.num_rep_state: int = representation.rep_state_dim
        self.num_actions: int = int(num_actions)
        self.sim_ctx_dim: int = int(sim_ctx_dim)
        self.dt: float = representation.dt
        self._apply_prediction = representation.apply_prediction

        if isinstance(action_scale, (int, float)):
            scale_t = torch.full(
                (self.num_actions,),
                float(action_scale),
                dtype=torch.float32,
                device=action_offset.device,
            )
        else:
            scale_t = action_scale.detach().float().reshape(self.num_actions).clone()
        offset_t = action_offset.detach().float().reshape(self.num_actions).clone()

        self.register_buffer("action_scale", scale_t)
        self.register_buffer("action_offset", offset_t)

        self.state_normalizer = EmpiricalNormalization(self.num_rep_state)
        self.action_normalizer = EmpiricalNormalization(self.num_actions)
        self.mlp = build_mlp(
            self.num_rep_state + 3 * self.num_actions + self.sim_ctx_dim,
            hidden_dims,
            output_dim=representation.prediction_dim,
        )

    def proc(self, action: torch.Tensor) -> torch.Tensor:
        """Map raw policy output to joint position targets ``action * scale + offset``."""
        return action * self.action_scale + self.action_offset

    def forward(
        self,
        rep_state: torch.Tensor,
        action: torch.Tensor,
        aux_state: torch.Tensor,
        sim_ctx: torch.Tensor,
        prev_action: torch.Tensor | None = None,
        prev2_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state_norm = self.state_normalizer(rep_state)
        action_norm = self.action_normalizer(self.proc(action))
        prev_act = action if prev_action is None else prev_action
        prev2_act = prev_act if prev2_action is None else prev2_action
        prev_action_norm = self.action_normalizer(self.proc(prev_act))
        prev2_action_norm = self.action_normalizer(self.proc(prev2_act))
        prediction = self.mlp(
            torch.cat(
                [state_norm, action_norm, prev_action_norm, prev2_action_norm, sim_ctx],
                dim=-1,
            )
        )
        return self._apply_prediction(aux_state, rep_state, prediction, self.dt)

    def normalizers(self) -> list[EmpiricalNormalization]:
        return [self.state_normalizer, self.action_normalizer]


class Critic(nn.Module):
    """Value network with running empirical input normalization."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (512, 512, 256),
    ) -> None:
        super().__init__()
        self.input_dim: int = int(input_dim)
        self.obs_normalizer = EmpiricalNormalization(self.input_dim)
        self.mlp = build_mlp(self.input_dim, hidden_dims, output_dim=1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(obs))

    @torch.jit.unused
    def update_normalization(self, obs: torch.Tensor) -> None:
        self.obs_normalizer.update(obs)


# ---------------------------------------------------------------------------
# Task specifications & MultiEncoderAE policy
# ---------------------------------------------------------------------------

ExtractGoalFn = Callable[[MotionLibrary, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class TaskSpec:
    """Contract for one task encoder slot of ``MultiEncoderAE``."""

    name: str
    goal_dim: int
    extract_training_goal: ExtractGoalFn


@dataclass(frozen=True)
class VelocityTaskCfg:
    """BoxMini-scaled body-frame velocity command configuration."""

    lin_vel_x_range: tuple[float, float] = (-0.12, 0.20)
    lin_vel_y_range: tuple[float, float] = (-0.20, 0.20)
    ang_vel_z_range: tuple[float, float] = (-0.80, 0.80)
    window_frames: int = 25
    command_noise: tuple[float, float, float] = (0.02, 0.02, 0.08)


@dataclass(frozen=True)
class TasksCfg:
    """Per-task configuration bundle."""

    velocity: VelocityTaskCfg = field(default_factory=VelocityTaskCfg)


def build_actor_obs_dict(
    goals_by_name: dict[str, torch.Tensor],
    history: torch.Tensor,
    critic: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Assemble ``{"history": (B, H, obs_dim), "goal_<name>": ...}`` (+ optional ``"critic"``)."""
    obs: dict[str, torch.Tensor] = {"history": history}
    if critic is not None:
        obs["critic"] = critic
    for name, goal in goals_by_name.items():
        obs[f"goal_{name}"] = goal
    return obs


def make_motion_task(
    representation: GenCoordRepresentation, actor_goal_dim: int
) -> TaskSpec:
    """Motion-tracking anchor task consuming the 260-dim actor goal window."""

    def extract(
        motion: MotionLibrary, motion_times: torch.Tensor, aux_state: torch.Tensor
    ) -> torch.Tensor:
        _, actor_goal = representation.compute_wm_goal(motion, motion_times, aux_state)
        return actor_goal

    return TaskSpec(
        name="motion",
        goal_dim=int(actor_goal_dim),
        extract_training_goal=extract,
    )


def make_velocity_task(
    cfg: VelocityTaskCfg, device: torch.device | str = "cpu"
) -> TaskSpec:
    """Body-frame ``[vx_b, vy_b, wz_b]`` velocity command task."""
    dev = torch.device(device)
    lo = torch.tensor(
        [cfg.lin_vel_x_range[0], cfg.lin_vel_y_range[0], cfg.ang_vel_z_range[0]],
        dtype=torch.float32,
        device=dev,
    )
    hi = torch.tensor(
        [cfg.lin_vel_x_range[1], cfg.lin_vel_y_range[1], cfg.ang_vel_z_range[1]],
        dtype=torch.float32,
        device=dev,
    )
    noise_half = torch.tensor(cfg.command_noise, dtype=torch.float32, device=dev)

    def _centered_mean(
        motion: MotionLibrary, track: torch.Tensor, motion_times: torch.Tensor
    ) -> torch.Tensor:
        if cfg.window_frames <= 1:
            return track[motion_times]
        half = cfg.window_frames // 2
        offsets = (
            torch.arange(
                cfg.window_frames, device=motion_times.device, dtype=motion_times.dtype
            )
            - half
        )
        clip = motion.clip_index(motion_times)
        lo_idx = motion.motion_starts[clip].unsqueeze(-1)
        hi_idx = (motion.motion_ends[clip] - 1).unsqueeze(-1)
        idx = torch.clamp(motion_times.unsqueeze(-1) + offsets, min=lo_idx, max=hi_idx)
        return track[idx].mean(dim=1)

    def extract(
        motion: MotionLibrary, motion_times: torch.Tensor, aux_state: torch.Tensor
    ) -> torch.Tensor:
        quat = aux_state[:, 3:7]
        v_b = quat_apply_inverse(
            quat, _centered_mean(motion, motion.root_lin_vel_w, motion_times)
        )
        w_b = quat_apply_inverse(
            quat, _centered_mean(motion, motion.root_ang_vel_w, motion_times)
        )
        cmd = torch.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], dim=-1)
        noise = (torch.rand_like(cmd) * 2.0 - 1.0) * noise_half.to(cmd.device)
        return torch.clamp(cmd + noise, lo.to(cmd.device), hi.to(cmd.device))

    return TaskSpec(
        name="velocity",
        goal_dim=3,
        extract_training_goal=extract,
    )


def resolve_task_specs(
    tasks_cfg: TasksCfg,
    representation: GenCoordRepresentation,
    actor_goal_dim: int,
    device: torch.device | str = "cpu",
) -> list[TaskSpec]:
    return [
        make_motion_task(representation, actor_goal_dim),
        make_velocity_task(tasks_cfg.velocity, device=device),
    ]


class MultiEncoderAE(nn.Module):
    """Per-task goal encoders + tanh bottleneck + shared history-conditioned decoder.

    Aligned with ``supermimic.models.MultiEncoderAE``.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        task_specs: list[TaskSpec],
        slot_mix: dict[str, float],
        latent_dim: int = 32,
        hidden_dims: tuple[int, ...] = (512, 512, 256, 128),
        latent_bc_weight: float = 0.1,
        history_length: int = 10,
    ) -> None:
        super().__init__()
        if not task_specs:
            raise ValueError("task_specs must be non-empty")

        self.obs_dim: int = int(obs_dim)
        self.action_dim: int = int(action_dim)
        self.history_length: int = int(history_length)
        self.latent_dim: int = int(latent_dim)
        self.latent_bc_weight: float = float(latent_bc_weight)
        self.task_specs: list[TaskSpec] = list(task_specs)
        self._task_names: list[str] = [ts.name for ts in task_specs]
        self._anchor: str = self._task_names[0]
        self._aux_loss: torch.Tensor = torch.zeros(0)

        self.obs_normalizer = EmpiricalNormalization(self.obs_dim)
        self.goal_normalizers = nn.ModuleDict(
            {ts.name: EmpiricalNormalization(ts.goal_dim) for ts in task_specs}
        )
        self.encoders = nn.ModuleDict(
            {
                ts.name: build_mlp(ts.goal_dim, hidden_dims, output_dim=self.latent_dim)
                for ts in task_specs
            }
        )
        self.decoder = build_mlp(
            self.latent_dim + self.history_length * self.obs_dim,
            hidden_dims,
            output_dim=self.action_dim,
        )
        self.set_slot_mix(slot_mix)

    def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
        unknown = set(slot_mix) - set(self._task_names)
        if unknown:
            raise ValueError(f"slot_mix has unknown tasks {sorted(unknown)}")
        fractions = [float(slot_mix.get(name, 0.0)) for name in self._task_names]
        if any(frac < 0.0 for frac in fractions):
            raise ValueError(f"slot_mix fractions must be non-negative: {slot_mix}")
        total = sum(fractions)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"slot_mix must sum to 1.0, got {total}")
        self._slot_fractions = fractions

    def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        off = 0
        last = len(self._slot_fractions) - 1
        for i, frac in enumerate(self._slot_fractions):
            hi = batch_size if i == last else off + int(round(batch_size * frac))
            ranges.append((off, hi))
            off = hi
        return ranges

    def forward(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        history = obs_dict["history"]
        batch_size = history.shape[0]
        slots = self.slot_ranges(batch_size)
        enc_outs: list[torch.Tensor] = []
        for name, (lo, hi) in zip(self._task_names, slots, strict=True):
            if lo == hi:
                continue
            goal_n = self.goal_normalizers[name](obs_dict[f"goal_{name}"][lo:hi])
            enc_outs.append(self.encoders[name](goal_n))

        self._aux_loss = self._compute_aux_loss(obs_dict, slots, batch_size, history.device)
        z = torch.cat([torch.tanh(eo) for eo in enc_outs], dim=0)
        history_n = self.obs_normalizer(history)
        return self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))

    def _compute_aux_loss(
        self,
        obs_dict: dict[str, torch.Tensor],
        slots: list[tuple[int, int]],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        out = torch.zeros(batch_size, dtype=torch.float32, device=device)
        if not self.training or self.latent_bc_weight == 0.0:
            return out
        has_non_anchor = any(
            name != self._anchor and lo < hi
            for name, (lo, hi) in zip(self._task_names, slots, strict=True)
        )
        if not has_non_anchor:
            return out

        anchor = self._anchor
        anchor_goal_d = self.goal_normalizers[anchor](obs_dict[f"goal_{anchor}"]).detach()
        for name, (lo, hi) in zip(self._task_names, slots, strict=True):
            if name == anchor or lo == hi:
                continue
            goal_n_d = self.goal_normalizers[name](obs_dict[f"goal_{name}"][lo:hi]).detach()
            z = torch.tanh(self.encoders[name](goal_n_d))
            with torch.no_grad():
                z_anchor = torch.tanh(self.encoders[anchor](anchor_goal_d[lo:hi]))
            out[lo:hi] = self.latent_bc_weight * ((z - z_anchor) ** 2).mean(dim=-1)
        return out

    def auxiliary_loss(self) -> torch.Tensor:
        return self._aux_loss

    def auxiliary_stats(self) -> dict[str, torch.Tensor]:
        if self._aux_loss.numel() == 0:
            return {}
        return {"bc_loss": self._aux_loss.mean().detach()}

    @torch.jit.unused
    def update_normalization(self, obs_dict: dict[str, torch.Tensor]) -> None:
        obs = obs_dict["history"][:, -1]
        self.obs_normalizer.update(obs)
        for name, (lo, hi) in zip(
            self._task_names, self.slot_ranges(obs.shape[0]), strict=True
        ):
            if lo == hi:
                continue
            self.goal_normalizers[name].update(obs_dict[f"goal_{name}"][lo:hi])
