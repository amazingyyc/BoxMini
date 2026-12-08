"""Differentiable world-model environment for BoxMini policy training via BPTT / Actor-Critic.

Aligned with ``supermimic.envs.world_model_env.WorldModelEnv`` and
``supermimic.envs.multi_task_world_model_env.MultiTaskWorldModelEnv``.
"""

from __future__ import annotations

from typing import Any

import torch

from src.models import Dynamics, TaskSpec, build_actor_obs_dict
from src.motion_lib import MotionLibrary
from src.replay_buffer import ReplayBuffer
from src.representation import GenCoordRepresentation


class WorldModelEnv:
    """Differentiable imagination rollout environment backed by learned ``Dynamics``."""

    def __init__(
        self,
        dynamics: Dynamics,
        representation: GenCoordRepresentation,
        motion: MotionLibrary,
        replay_buffer: ReplayBuffer,
        task_specs: list[TaskSpec],
        batch_size: int,
        history_length: int,
        max_step_reward: float,
        action_clamp: float = 4.0,
        action_ema_alpha: float = 1.0,
        add_obs_noise: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        if not task_specs or task_specs[0].name != "motion":
            raise ValueError("task_specs[0] must be the 'motion' anchor task")
        if history_length < 2:
            raise ValueError(f"history_length must be >= 2, got {history_length}")
        if not (0.0 < float(action_ema_alpha) <= 1.0):
            raise ValueError(
                f"action_ema_alpha must be in (0, 1], got {action_ema_alpha}"
            )

        self.device: torch.device = torch.device(device)
        self.dynamics: Dynamics = dynamics
        self.representation: GenCoordRepresentation = representation
        self.motion: MotionLibrary = motion
        self.replay_buffer: ReplayBuffer = replay_buffer
        self.task_specs: list[TaskSpec] = list(task_specs)
        self.num_envs: int = int(batch_size)
        self.num_actions: int = dynamics.num_actions
        self.history_length: int = int(history_length)
        self.max_step_reward: float = float(max_step_reward)
        self.action_clamp: float = float(action_clamp)
        self.action_ema_alpha: float = float(action_ema_alpha)
        self.add_obs_noise: bool = bool(add_obs_noise)

        # Runtime rollout state (populated on reset)
        self.aux_state: torch.Tensor
        self.rep_state: torch.Tensor
        self.joint_state: torch.Tensor
        self.last_actions: torch.Tensor
        self.prev_last_actions: torch.Tensor
        self.prev_exec_actions: torch.Tensor
        self.prev2_exec_actions: torch.Tensor
        self.sim_ctx: torch.Tensor
        self.motion_times: torch.Tensor
        self._clip_ended: torch.Tensor
        self._past_sensors: torch.Tensor
        self._latest_sensor: torch.Tensor
        self._ref_body_state: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ]
        self._ref_joint_pos: torch.Tensor
        self._ref_joint_vel: torch.Tensor
        self._wm_goal_obs: torch.Tensor
        self._actor_goal_obs: torch.Tensor
        self._task_goal_obs: dict[str, torch.Tensor]

    def sample_initial_states(self) -> dict[str, torch.Tensor]:
        """Sample initial state snapshots and causal history window from replay buffer."""
        window, padded = self.replay_buffer.sample_causal(
            self.history_length, self.num_envs
        )
        batch = {k: v[:, -1] for k, v in window.items()}
        batch["sensor_window"] = window["actor_obs"]
        batch["pad_mask"] = padded
        return batch

    def reset(
        self, batch: dict[str, torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor]:
        """Reset imagined trajectories from ``batch`` (or fresh replay samples) and return observations."""
        if batch is None:
            batch = self.sample_initial_states()

        self.aux_state, self.rep_state = self._unpack_initial_states(batch)
        self.joint_state = self.representation.joint_state(self.rep_state)
        self.last_actions = batch["prev_action"].detach()
        self.prev_last_actions = batch.get(
            "prev_prev_action", self.last_actions
        ).detach()
        self.prev_exec_actions = batch.get(
            "prev_exec_action", self.last_actions
        ).detach()
        self.prev2_exec_actions = batch.get(
            "prev2_exec_action", self.prev_last_actions
        ).detach()
        self.sim_ctx = batch["sim_ctx"].detach()
        self.motion_times = batch["motion_time"].detach()
        self._clip_ended = self.motion.is_clip_end(
            self.motion_times, curr_times=self.motion_times
        )

        self._update_goal()
        self._past_sensors = self._warmstart_past_sensors(
            batch["sensor_window"], batch["pad_mask"]
        )
        self._latest_sensor = self._synth_sensor()
        return self.get_observations()

    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Step imagined rollout by one control step (differentiable w.r.t. ``actions`` and state)."""
        active = ~self._clip_ended
        clamped_actions = actions.clamp(-self.action_clamp, self.action_clamp)
        smooth_actions = (
            clamped_actions
            if self.action_ema_alpha >= 1.0
            else self.action_ema_alpha * clamped_actions
            + (1.0 - self.action_ema_alpha) * self.last_actions
        )
        next_aux, next_rep, next_joint, raw_term_prob, raw_rewards = self._wm_step(
            self.rep_state,
            self.aux_state,
            smooth_actions,
            self.last_actions,
            self.prev_last_actions,
            self.prev_exec_actions,
            self.prev2_exec_actions,
            self.sim_ctx,
        )
        self.rep_state = next_rep
        self.aux_state = next_aux
        self.joint_state = next_joint
        self.prev_last_actions = self.last_actions
        self.last_actions = smooth_actions
        self.prev2_exec_actions = self.prev_exec_actions
        self.prev_exec_actions = smooth_actions

        at_end = self._compute_commands()
        clip_end = active & at_end
        self._clip_ended = self._clip_ended | at_end

        rewards = torch.where(active, raw_rewards, torch.zeros_like(raw_rewards))
        term_prob = torch.where(active, raw_term_prob, torch.ones_like(raw_term_prob))

        self._past_sensors = torch.cat(
            [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
        )
        self._latest_sensor = self._synth_sensor()

        info: dict[str, Any] = {
            "clip_end": clip_end,
            "active": active,
            "done": self._clip_ended,
        }
        return self.get_observations(), rewards, term_prob, info

    def get_observations(self) -> dict[str, torch.Tensor]:
        return build_actor_obs_dict(
            self._task_goal_obs,
            self._sensor_history(),
            critic=self._critic_obs(),
        )

    def _synth_sensor(self) -> torch.Tensor:
        return self.representation.compute_actor_sensor(
            self.rep_state,
            self.joint_state,
            self.last_actions,
            self.sim_ctx,
            noisy=self.add_obs_noise,
        )

    def _sensor_history(self) -> torch.Tensor:
        return torch.cat([self._past_sensors, self._latest_sensor.unsqueeze(1)], dim=1)

    def _critic_obs(self) -> torch.Tensor:
        return torch.cat([self.rep_state, self._wm_goal_obs, self.sim_ctx], dim=-1)

    def _wm_step(
        self,
        rep_state: torch.Tensor,
        aux_state: torch.Tensor,
        action: torch.Tensor,
        last_action: torch.Tensor,
        prev_last_action: torch.Tensor,
        prev_exec_action: torch.Tensor,
        prev2_exec_action: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        next_aux_state, next_rep_state = self.dynamics(
            rep_state,
            action,
            aux_state,
            sim_ctx,
            prev_action=prev_exec_action,
            prev2_action=prev2_exec_action,
        )
        next_joint_state = self.representation.joint_state(next_rep_state)
        ref_pos_w, ref_quat_w, ref_lin_w, ref_ang_w = self._ref_body_state
        term_prob = self.representation.compute_soft_termination(
            next_aux_state, ref_pos_w, ref_quat_w
        )
        reward = self.representation.compute_wm_reward_from_reference(
            next_rep_state,
            next_aux_state,
            next_joint_state,
            action,
            last_action,
            ref_pos_w,
            ref_quat_w,
            ref_lin_w,
            ref_ang_w,
            target_joint_pos=self._ref_joint_pos,
            target_joint_vel=self._ref_joint_vel,
            prev_last_action=prev_last_action,
        )
        return next_aux_state, next_rep_state, next_joint_state, term_prob, reward

    def _compute_commands(self) -> torch.Tensor:
        next_motion_times = self.motion_times + 1
        at_end = self.motion.is_clip_end(next_motion_times, curr_times=self.motion_times)
        self.motion_times = torch.where(at_end, self.motion_times, next_motion_times)
        self._update_goal()
        return at_end

    def _update_goal(self) -> None:
        self._ref_body_state = self.motion.body_state(self.motion_times)
        self._ref_joint_pos = self.motion.joint_pos[self.motion_times]
        self._ref_joint_vel = self.motion.joint_vel[self.motion_times]
        self._wm_goal_obs, self._actor_goal_obs = self.representation.compute_wm_goal(
            self.motion, self.motion_times, self.aux_state
        )
        anchor, *rest = self.task_specs
        self._task_goal_obs = {anchor.name: self._actor_goal_obs}
        for ts in rest:
            self._task_goal_obs[ts.name] = ts.extract_training_goal(
                self.motion, self.motion_times, self.aux_state
            )

    def _warmstart_past_sensors(
        self, sensor_window: torch.Tensor, pad_mask: torch.Tensor
    ) -> torch.Tensor:
        clean = sensor_window[:, :-1].detach()
        noisy = (
            self.representation.add_proprio_noise(clean)
            if self.add_obs_noise
            else clean
        )
        pad = pad_mask[:, :-1]
        first_real = (~pad).to(torch.int32).argmax(dim=1)
        shared = noisy[torch.arange(self.num_envs, device=self.device), first_real]
        return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)

    def _unpack_initial_states(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full_states = batch["state"]
        aux_state = self.representation.extract_aux_state(full_states)
        rep_state = self.representation.represent(full_states)
        return aux_state.detach(), rep_state.detach()
