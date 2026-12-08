"""End-to-end SuperMimic training & evaluation runner for BoxMini.

Aligned with ``supermimic.runners.supermimic_runner.SuperMimicRunner``, wired directly to
``BoxMiniSimEnv`` with local checkpoint saving and deterministic trajectory evaluation.
"""

from __future__ import annotations

import math
import statistics
import time
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.config import FOOT_BODY_INDICES, NUM_JOINTS
from src.learners import (
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
    BpttPolicyLearner,
    BpttPolicyLearnerCfg,
    WorldModelLearner,
    WorldModelLearnerCfg,
)
from src.math_utils import matrix_from_quat, rotation_error_magnitude
from src.models import (
    Critic,
    Dynamics,
    MultiEncoderAE,
    TasksCfg,
    build_actor_obs_dict,
    resolve_task_specs,
)
from src.motion_lib import ReturnSampler, ReturnSamplerCfg
from src.replay_buffer import FieldSpec, ReplayBuffer
from src.representation import reanchor_targets
from src.sim_env import BoxMiniSimEnv
from src.world_model_env import WorldModelEnv


class Ratio:
    """Fractional update cadence scheduler matching ``supermimic_runner.Ratio``."""

    def __init__(self, ratio: float) -> None:
        self._ratio = float(ratio)
        self._prev: float | None = None

    def __call__(self, step: int) -> int:
        s = int(step)
        if self._ratio == 0.0:
            return 0
        if self._ratio < 0.0:
            return 1
        if self._prev is None:
            self._prev = float(s)
            return 1
        repeats = int((s - self._prev) * self._ratio)
        self._prev += repeats / self._ratio
        return repeats


@dataclass
class RunnerConfig:
    """Configuration for ``SuperMimicRunner``."""

    run_name: str = "boxmini_smoke"
    log_dir: Path | None = None
    max_iterations: int = 1000
    buffer_size: int = 1000
    replay_ratio: int = 16
    warmup_steps: int = 16

    latent_dim: int = 32
    dynamics_hidden_dims: tuple[int, ...] = (512, 512, 512)
    actor_hidden_dims: tuple[int, ...] = (512, 512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (512, 512, 256)
    latent_bc_weight: float = 0.1
    slot_mix: dict[str, float] = field(
        default_factory=lambda: {"motion": 1.0, "velocity": 0.0}
    )
    tasks: TasksCfg = field(default_factory=TasksCfg)

    wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
    policy: ActorCriticPolicyLearnerCfg | BpttPolicyLearnerCfg = field(
        default_factory=ActorCriticPolicyLearnerCfg
    )
    lr_min_scale: float = 0.05  # cosine LR floor scale (2e-4 -> 1e-5)
    return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)

    log_interval: int = 20
    save_interval: int = 200
    eval_interval: int = 200
    stop_on_eval_reward: float | None = None


@dataclass
class EvalMetrics:
    """Deterministic rollout tracking metrics across all clips in ``MotionLibrary``."""

    completion_rate: float
    mean_steps: float
    target_steps: float
    step_reward: float
    max_step_reward: float
    reward_ratio: float
    body_pos_err_mm: float
    foot_pos_err_mm: float
    root_pos_err_mm: float
    joint_pos_err_deg: float
    root_ori_err_deg: float
    action_jitter_deg: float


class SuperMimicRunner:
    """End-to-end World Model + Policy training runner on ``BoxMiniSimEnv``."""

    def __init__(
        self,
        env: BoxMiniSimEnv,
        cfg: RunnerConfig | None = None,
    ) -> None:
        self.env: BoxMiniSimEnv = env
        self.cfg: RunnerConfig = RunnerConfig() if cfg is None else cfg
        self.device: torch.device = env.device
        self.history_length: int = env.cfg.history_length
        self.representation = env.representation

        wm_horizon = int(self.cfg.wm.horizon)
        if wm_horizon < 2 or wm_horizon > self.cfg.buffer_size:
            raise ValueError(
                f"wm.horizon ({wm_horizon}) must be in [2, buffer_size ({self.cfg.buffer_size})]."
            )
        if env.max_episode_length < wm_horizon:
            raise ValueError(
                f"env.max_episode_length ({env.max_episode_length}) < wm.horizon ({wm_horizon}): "
                "episodes always truncate before a done-free world-model window can form."
            )
        max_clip_frames = int(env.motion.motion_lengths.amax().item())
        if max_clip_frames < wm_horizon:
            raise ValueError(
                f"Longest motion clip ({max_clip_frames} frames) < wm.horizon ({wm_horizon}): "
                "clips always end before a done-free world-model window can form."
            )

        self.dynamics = Dynamics(
            representation=self.representation,
            num_actions=env.num_actions,
            sim_ctx_dim=env.sim_context.output_dim,
            action_scale=env.cfg.action_scale,
            action_offset=env.default_joint_pos,
            hidden_dims=self.cfg.dynamics_hidden_dims,
        ).to(self.device)

        obs_dim = self.representation.proprio_obs_dim(env.num_actions)
        task_specs = resolve_task_specs(
            self.cfg.tasks,
            self.representation,
            env.motion.actor_goal_dim,
            device=self.device,
        )
        self.actor = MultiEncoderAE(
            obs_dim=obs_dim,
            action_dim=env.num_actions,
            task_specs=task_specs,
            slot_mix=self.cfg.slot_mix,
            latent_dim=self.cfg.latent_dim,
            hidden_dims=self.cfg.actor_hidden_dims,
            latent_bc_weight=self.cfg.latent_bc_weight,
            history_length=self.history_length,
        ).to(self.device)

        self._active_task_specs = [
            ts for ts in self.actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0
        ]

        critic_dim = (
            self.representation.rep_state_dim
            + env.motion.wm_goal_dim
            + env.sim_context.output_dim
        )
        self.critic = Critic(
            critic_dim,
            self.cfg.critic_hidden_dims,
        ).to(self.device)

        self.replay_buffer = ReplayBuffer(
            schema=self._buffer_schema(),
            buffer_size=self.cfg.buffer_size,
            num_envs=env.num_envs,
            device=self.device,
        )
        self.wm_learner = WorldModelLearner(
            self.dynamics, self.representation, self.cfg.wm, device=self.device
        )
        self.wm_env = WorldModelEnv(
            dynamics=self.dynamics,
            representation=self.representation,
            motion=env.motion,
            replay_buffer=self.replay_buffer,
            task_specs=self._active_task_specs,
            batch_size=self.cfg.policy.batch_size,
            history_length=self.history_length,
            max_step_reward=env.cfg.max_step_reward,
            action_clamp=env.cfg.action_clamp,
            action_ema_alpha=env.cfg.action_ema_alpha,
            add_obs_noise=env.cfg.add_obs_noise,
            device=self.device,
        )

        if isinstance(self.cfg.policy, ActorCriticPolicyLearnerCfg):
            self.policy_learner: BpttPolicyLearner = ActorCriticPolicyLearner(
                self.actor,
                self.critic,
                self.wm_env,
                self.cfg.policy,
                device=self.device,
            )
        else:
            self.policy_learner = BpttPolicyLearner(
                self.actor,
                self.wm_env,
                self.cfg.policy,
                device=self.device,
            )

        self.sampler: ReturnSampler | None = None
        if env.cfg.sampling_mode == "return":
            self.sampler = ReturnSampler(
                cfg=self.cfg.return_sampler,
                bin_count=env.motion.bin_count,
                frame_count=env.motion.time_step_total,
                num_envs=env.num_envs,
                max_step_reward=env.cfg.max_step_reward,
                device=self.device,
            )

        self._pending_norm_updates: list[
            tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]
        ] = []
        self._obs_cache: dict[str, torch.Tensor] = {}

        # Episode tracking statistics
        self.rew_buffer: deque[float] = deque(maxlen=200)
        self.len_buffer: deque[float] = deque(maxlen=200)
        self._cur_rew_sum = torch.zeros(
            env.num_envs, dtype=torch.float32, device=self.device
        )
        self._cur_ep_len = torch.zeros(
            env.num_envs, dtype=torch.long, device=self.device
        )

    def _buffer_schema(self) -> dict[str, FieldSpec]:
        return {
            "state": FieldSpec(self.representation.full_state_dim),
            "action": FieldSpec(self.env.num_actions),
            "prev_exec_action": FieldSpec(self.env.num_actions),
            "prev2_exec_action": FieldSpec(self.env.num_actions),
            "prev_action": FieldSpec(self.env.num_actions),
            "prev_prev_action": FieldSpec(self.env.num_actions),
            "motion_time": FieldSpec(dtype=torch.long),
            "terminated": FieldSpec(dtype=torch.bool),
            "truncated": FieldSpec(dtype=torch.bool),
            "sim_ctx": FieldSpec(self.env.sim_context.output_dim),
            "actor_obs": FieldSpec(
                self.representation.proprio_obs_dim(self.env.num_actions)
            ),
        }

    def _build_sim_actor_obs(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        goals: dict[str, torch.Tensor] = {}
        for ts in self._active_task_specs:
            if ts.name == "motion":
                goals["motion"] = obs["actor_goal"]
            else:
                goals[ts.name] = ts.extract_training_goal(
                    self.env.motion, obs["motion_times"], obs["aux_state"]
                )
        return build_actor_obs_dict(goals, obs["obs_history"])

    def collect_step(self) -> int:
        """Collect one parallel simulation step across ``num_envs`` and store in ``ReplayBuffer``."""
        with torch.no_grad():
            if not self._obs_cache:
                self._obs_cache = self.env.reset()
            obs = self._obs_cache
            actor_obs_dict = self._build_sim_actor_obs(obs)
            self.actor.eval()
            actions = self.actor(actor_obs_dict)

            next_obs, rewards, dones, info = self.env.step(actions)
            tr = info["transition"]

            self.replay_buffer.insert(
                {
                    "state": tr["state"],
                    "action": tr["action"],
                    "prev_exec_action": tr["prev_exec_action"],
                    "prev2_exec_action": tr["prev2_exec_action"],
                    "prev_action": tr["prev_action"],
                    "prev_prev_action": tr["prev_prev_action"],
                    "motion_time": tr["motion_time"],
                    "terminated": tr["terminated"],
                    "truncated": tr["truncated"],
                    "sim_ctx": tr["sim_ctx"],
                    "actor_obs": tr["actor_obs"],
                }
            )

            self._pending_norm_updates.append(
                (
                    tr["state"].clone(),
                    tr["action"].clone(),
                    {k: v.detach().clone() for k, v in actor_obs_dict.items()},
                )
            )

            self._cur_rew_sum += rewards
            self._cur_ep_len += 1
            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            if done_ids.numel() > 0:
                self.rew_buffer.extend(self._cur_rew_sum[done_ids].cpu().tolist())
                self.len_buffer.extend(self._cur_ep_len[done_ids].cpu().tolist())
                self._cur_rew_sum[done_ids] = 0.0
                self._cur_ep_len[done_ids] = 0

            if self.sampler is not None:
                weights = self.sampler.record(
                    tr["motion_time"],
                    rewards,
                    info["terminated"],
                    info["clip_end"],
                    info["truncated"] & ~info["clip_end"],
                )
                if weights is not None:
                    self.env.motion.set_sampling_distribution(weights)

            self._obs_cache = next_obs

        self._flush_normalization()
        return self.env.num_envs

    def _flush_normalization(self) -> None:
        if not self._pending_norm_updates:
            return
        states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
        self.wm_learner.update_normalization(
            torch.cat(states, dim=0), torch.cat(actions, dim=0)
        )
        self.actor.train()
        for actor_in in actor_inputs:
            self.actor.update_normalization(actor_in)
        self._pending_norm_updates.clear()

    def save_checkpoint(self, save_dir: Path, filename: str = "checkpoint.pt") -> Path:
        """Save unified checkpoint bundle (dynamics, actor, critic, and configs)."""
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = save_dir / filename
        payload = {
            "dynamics": self.dynamics.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "env_cfg": self._serialize_cfg(asdict(self.env.cfg)),
            "runner_cfg": self._serialize_cfg(asdict(self.cfg)),
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    def load_checkpoint(
        self, ckpt_path: Path | str, load_critic: bool = True
    ) -> None:
        """Restore weights from a saved ``checkpoint*.pt`` bundle."""
        bundle = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.dynamics.load_state_dict(bundle["dynamics"])
        self.actor.load_state_dict(bundle["actor"])
        if load_critic and "critic" in bundle:
            self.critic.load_state_dict(bundle["critic"])

    @staticmethod
    def _serialize_cfg(obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, dict):
            return {k: SuperMimicRunner._serialize_cfg(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [SuperMimicRunner._serialize_cfg(v) for v in obj]
        return obj

    @torch.no_grad()
    def evaluate_clips(self, eval_envs_per_clip: int = 1) -> EvalMetrics:
        """Roll out every clip from frame 0 with zero noise & nominal DR to measure tracking."""
        num_clips = self.env.motion.num_clips
        total_eval_envs = num_clips * max(1, int(eval_envs_per_clip))
        eval_cfg = replace(
            self.env.cfg,
            device=str(self.device),
            num_envs=total_eval_envs,
            num_threads=min(self.env.cfg.num_threads, total_eval_envs),
            add_action_noise=False,
            add_obs_noise=False,
            enable_dr=False,
            enable_reset_perturbation=False,
            max_episode_length_s=max(
                self.env.cfg.max_episode_length_s,
                float(self.env.motion.motion_lengths.amax().item()) * self.env.cfg.step_dt
                + 1.0,
            ),
            sampling_mode="start",
            reset_xy_range=(0.0, 0.0),
        )
        eval_env = BoxMiniSimEnv(eval_cfg, motion_lib=self.env.motion)
        try:
            clip_ids = torch.arange(num_clips, device=self.device).repeat_interleave(
                max(1, int(eval_envs_per_clip))
            )
            target_steps_per_env = self.env.motion.motion_lengths[clip_ids].clamp(
                min=1
            )
            max_clip_steps = int(target_steps_per_env.amax().item())

            obs = eval_env.reset(clip_ids=clip_ids)
            self.actor.eval()
            prev_slot_mix = dict(
                zip(
                    self.actor._task_names,
                    self.actor._slot_fractions,
                    strict=True,
                )
            )
            self.actor.set_slot_mix({"motion": 1.0, "velocity": 0.0})

            alive = torch.ones(total_eval_envs, dtype=torch.bool, device=self.device)
            completed = torch.zeros(total_eval_envs, dtype=torch.bool, device=self.device)
            survived_steps = torch.zeros(
                total_eval_envs, dtype=torch.long, device=self.device
            )

            rew_sum = 0.0
            body_pos_err_sum = 0.0
            foot_pos_err_sum = 0.0
            root_pos_err_sum = 0.0
            joint_err_sum = 0.0
            root_ori_err_sum = 0.0
            jitter_sum = 0.0
            jitter_count = 0
            active_frame_count = 0
            step_idx = 0

            try:
                for _ in range(max_clip_steps):
                    if not bool(alive.any()):
                        break
                    act_in = build_actor_obs_dict(
                        {"motion": obs["actor_goal"]}, obs["obs_history"]
                    )
                    actions = self.actor(act_in)
                    next_obs, rewards, _, info = eval_env.step(actions)
                    tr = info["transition"]

                    post_full = tr["post_full_state"]
                    pre_times = tr["motion_time"]
                    post_aux = eval_env.representation.extract_aux_state(post_full)
                    post_rep = eval_env.representation.represent(post_full)

                    pred_pos, pred_rot_mat, _, _ = (
                        eval_env.representation.world_frame_bodies(post_aux, post_rep)
                    )
                    ref_pos, ref_quat, ref_lin, ref_ang = eval_env.motion.body_state(
                        pre_times
                    )
                    tgt_pos, _, _, _ = reanchor_targets(
                        ref_pos,
                        ref_quat,
                        ref_lin,
                        ref_ang,
                        post_aux[:, :3],
                        post_aux[:, 3:7],
                    )

                    b_err = torch.linalg.norm(pred_pos - tgt_pos, dim=-1).mean(dim=-1)
                    f_err = torch.linalg.norm(
                        pred_pos[:, FOOT_BODY_INDICES, :]
                        - tgt_pos[:, FOOT_BODY_INDICES, :],
                        dim=-1,
                    ).mean(dim=-1)
                    r_err = torch.linalg.norm(
                        pred_pos[:, 0, :] - ref_pos[:, 0, :], dim=-1
                    )
                    j_err = (
                        post_full[:, 7 : 7 + NUM_JOINTS]
                        - eval_env.motion.joint_pos[pre_times]
                    ).abs().mean(dim=-1)
                    ro_err = rotation_error_magnitude(
                        pred_rot_mat[:, 0, :, :],
                        matrix_from_quat(ref_quat[:, 0, :]),
                    )
                    act_d2 = (
                        (
                            tr["raw_action"]
                            - 2.0 * tr["prev_action"]
                            + tr["prev_prev_action"]
                        )
                        .abs()
                        .mean(dim=-1)
                        * eval_env.cfg.action_scale
                    )

                    mask_f = alive.float()
                    n_alive = int(alive.sum().item())
                    active_frame_count += n_alive
                    rew_sum += float((rewards * mask_f).sum().item())
                    body_pos_err_sum += float((b_err * mask_f).sum().item())
                    foot_pos_err_sum += float((f_err * mask_f).sum().item())
                    root_pos_err_sum += float((r_err * mask_f).sum().item())
                    joint_err_sum += float((j_err * mask_f).sum().item())
                    root_ori_err_sum += float((ro_err * mask_f).sum().item())
                    if step_idx >= 2:
                        jitter_sum += float((act_d2 * mask_f).sum().item())
                        jitter_count += n_alive

                    step_idx += 1
                    survived_steps = torch.where(alive, survived_steps + 1, survived_steps)
                    failed = info.get("hard_term", info["terminated"])
                    just_completed = alive & info["clip_end"] & ~failed
                    completed = completed | just_completed
                    alive = alive & ~failed & ~info["clip_end"]
                    obs = next_obs
            finally:
                self.actor.set_slot_mix(prev_slot_mix)

            denom = max(1, active_frame_count)
            step_rew = rew_sum / denom
            max_rew = eval_env.cfg.max_step_reward
            return EvalMetrics(
                completion_rate=float(completed.float().mean().item()),
                mean_steps=float(survived_steps.float().mean().item()),
                target_steps=float(target_steps_per_env.float().mean().item()),
                step_reward=step_rew,
                max_step_reward=max_rew,
                reward_ratio=step_rew / max(max_rew, 1e-9),
                body_pos_err_mm=1000.0 * body_pos_err_sum / denom,
                foot_pos_err_mm=1000.0 * foot_pos_err_sum / denom,
                root_pos_err_mm=1000.0 * root_pos_err_sum / denom,
                joint_pos_err_deg=float(np.degrees(joint_err_sum / denom)),
                root_ori_err_deg=float(np.degrees(root_ori_err_sum / denom)),
                action_jitter_deg=float(
                    np.degrees(jitter_sum / max(1, jitter_count))
                ),
            )
        finally:
            eval_env.close()

    def train(self) -> list[dict[str, float]]:
        """Run the full World Model + Policy training loop and return logged history."""
        self._obs_cache = self.env.reset()
        self._cur_rew_sum.zero_()
        self._cur_ep_len.zero_()

        should_train = Ratio(
            self.env.num_envs
            / self.cfg.wm.num_batches
            / self.cfg.wm.batch_size
            / self.cfg.wm.horizon
            * self.cfg.replay_ratio
        )

        min_transitions = max(self.cfg.wm.horizon, self.cfg.warmup_steps)
        history_logs: list[dict[str, float]] = []
        loss_dict: dict[str, torch.Tensor] = {}

        num_collected = 0
        t_window = time.perf_counter()
        wm_time = 0.0
        pol_time = 0.0
        best_score: tuple[float, float] = (-1.0, -1.0)
        best_state: dict[str, Any] | None = None

        for it in range(1, self.cfg.max_iterations + 1):
            progress = min(
                1.0, max(0.0, (it - 1) / max(1, self.cfg.max_iterations - 1))
            )
            min_s = float(self.cfg.lr_min_scale)
            lr_scale = min_s + 0.5 * (1.0 - min_s) * (
                1.0 + math.cos(math.pi * progress)
            )
            self.wm_learner.set_lr_scale(lr_scale)
            self.policy_learner.set_lr_scale(lr_scale)

            num_collected += self.collect_step()

            n_updates = should_train(it - 1)
            for _ in range(n_updates):
                if (
                    self.replay_buffer.num_transitions < min_transitions
                    or not self.replay_buffer.has_valid_sequences(self.cfg.wm.horizon)
                ):
                    continue

                wm_batches = [
                    self.replay_buffer.sample(
                        self.cfg.wm.horizon, self.cfg.wm.batch_size
                    )
                    for _ in range(self.cfg.wm.num_batches)
                ]
                t0 = time.perf_counter()
                wm_logs = self.wm_learner.update(wm_batches)
                wm_time += time.perf_counter() - t0

                t1 = time.perf_counter()
                pol_logs = self.policy_learner.update()
                pol_time += time.perf_counter() - t1

                loss_dict.update(wm_logs)
                loss_dict.update(pol_logs)

            if it % self.cfg.log_interval == 0 or it == 1:
                elapsed = time.perf_counter() - t_window
                sps = num_collected / max(elapsed, 1e-6)
                mean_ep_rew = (
                    statistics.mean(self.rew_buffer) if self.rew_buffer else 0.0
                )
                mean_ep_len = (
                    statistics.mean(self.len_buffer) if self.len_buffer else 0.0
                )
                wm_loss = (
                    float(loss_dict["Loss/state"].item())
                    if "Loss/state" in loss_dict
                    else float("nan")
                )
                pol_rew = (
                    float(loss_dict["Policy/reward"].item())
                    if "Policy/reward" in loss_dict
                    else float("nan")
                )
                v_loss = (
                    float(loss_dict["Policy/value_function"].item())
                    if "Policy/value_function" in loss_dict
                    else 0.0
                )

                row = {
                    "it": float(it),
                    "sps": sps,
                    "ep_len": mean_ep_len,
                    "ep_rew": mean_ep_rew,
                    "wm_loss": wm_loss,
                    "wm_rew": pol_rew,
                    "v_loss": v_loss,
                    "collect_s": max(0.0, elapsed - wm_time - pol_time),
                    "wm_s": wm_time,
                    "pol_s": pol_time,
                }
                history_logs.append(row)
                print(
                    f"[{it:4d}/{self.cfg.max_iterations}] "
                    f"sps={sps:5.0f} | len={mean_ep_len:5.1f} | rew={mean_ep_rew:5.2f} | "
                    f"wm_loss={wm_loss:6.3f} | wm_r={pol_rew:4.2f}"
                )

                num_collected = 0
                wm_time = 0.0
                pol_time = 0.0
                t_window = time.perf_counter()

            if (
                self.cfg.eval_interval > 0
                and it % self.cfg.eval_interval == 0
            ):
                ev = self.evaluate_clips()
                print(
                    f"  [Eval@{it:4d}] comp={ev.completion_rate*100:5.1f}% "
                    f"({ev.mean_steps:.0f}/{ev.target_steps:.0f}) | "
                    f"r={ev.step_reward:.4f}/{ev.max_step_reward:.2f} | "
                    f"f_err={ev.foot_pos_err_mm:4.1f}mm | j_err={ev.joint_pos_err_deg:4.1f}deg | "
                    f"jit={ev.action_jitter_deg:.2f}deg"
                )
                score = (ev.completion_rate, ev.step_reward)
                if score > best_score:
                    best_score = score
                    best_state = {
                        "dynamics": {
                            k: v.detach().cpu().clone()
                            for k, v in self.dynamics.state_dict().items()
                        },
                        "actor": {
                            k: v.detach().cpu().clone()
                            for k, v in self.actor.state_dict().items()
                        },
                        "critic": {
                            k: v.detach().cpu().clone()
                            for k, v in self.critic.state_dict().items()
                        },
                    }
                    if self.cfg.log_dir is not None:
                        self.save_checkpoint(self.cfg.log_dir)
                if (
                    self.cfg.stop_on_eval_reward is not None
                    and ev.completion_rate >= 1.0
                    and ev.step_reward >= self.cfg.stop_on_eval_reward
                ):
                    print(
                        f"  [Converged@{it:4d}] 100% clip completion & "
                        f"step_reward={ev.step_reward:.4f} >= {self.cfg.stop_on_eval_reward:.4f}"
                    )
                    break

            if (
                self.cfg.log_dir is not None
                and self.cfg.save_interval > 0
                and it % self.cfg.save_interval == 0
                and best_state is None
            ):
                self.save_checkpoint(self.cfg.log_dir)

        if best_state is not None:
            ev_final = self.evaluate_clips()
            if (ev_final.completion_rate, ev_final.step_reward) < best_score:
                self.dynamics.load_state_dict(best_state["dynamics"])
                self.actor.load_state_dict(best_state["actor"])
                self.critic.load_state_dict(best_state["critic"])
        if self.cfg.log_dir is not None:
            self.save_checkpoint(self.cfg.log_dir)
        return history_logs
