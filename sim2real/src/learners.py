"""Supervised WorldModelLearner and differentiable BPTT / Actor-Critic PolicyLearners.

Aligned with ``supermimic.learners.learner_utils``, ``wm_learner``, and ``policy_learner``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn

from src.models import Dynamics
from src.representation import GenCoordRepresentation
from src.world_model_env import WorldModelEnv


def build_optimizers(
    modules: Sequence[nn.Module],
    lr: float,
    betas: tuple[float, float] = (0.9, 0.999),
    device: torch.device | str = "cpu",
) -> list[torch.optim.Optimizer]:
    """Muon on interior ``nn.Linear`` weights of ``nn.Sequential`` blocks, Adam on the rest."""
    dev = torch.device(device)
    use_muon = hasattr(torch.optim, "Muon")
    hidden: list[torch.Tensor] = (
        [
            linear.weight
            for module in modules
            for seq in module.modules()
            if isinstance(seq, nn.Sequential)
            for linear in [m for m in seq if isinstance(m, nn.Linear)][1:-1]
        ]
        if use_muon
        else []
    )
    hidden_ids = {id(p) for p in hidden}
    rest = [p for m in modules for p in m.parameters() if id(p) not in hidden_ids]

    adam_kwargs: dict[str, object] = {"lr": float(lr), "betas": betas}
    if dev.type == "cuda":
        adam_kwargs["fused"] = True
    adam = torch.optim.Adam(rest, **adam_kwargs)  # type: ignore[arg-type]
    if not hidden:
        return [adam]
    muon = torch.optim.Muon(hidden, lr=float(lr), adjust_lr_fn="match_rms_adamw")
    return [adam, muon]


def set_optimizer_lr(optimizers: Sequence[torch.optim.Optimizer], lr: float) -> None:
    """Update ``lr`` across all parameter groups of ``optimizers``."""
    lr_f = float(lr)
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = lr_f


def optimize_step(
    optimizers: Sequence[torch.optim.Optimizer],
    loss: torch.Tensor,
    params: Sequence[torch.Tensor] | None = None,
    max_norm: float | None = None,
    clip_value: float = 0.0,
) -> torch.Tensor:
    """Run ``zero_grad -> backward -> clip_grad_norm_ -> clip_grad_value_ -> step``."""
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.zeros((), dtype=torch.float32, device=loss.device)
    if params is not None and max_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
        if clip_value > 0.0:
            torch.nn.utils.clip_grad_value_(params, clip_value)
    for opt in optimizers:
        opt.step()
    return grad_norm.detach()


# ---------------------------------------------------------------------------
# Supervised World Model Learner
# ---------------------------------------------------------------------------


@dataclass
class WorldModelLearnerCfg:
    """Configuration for ``WorldModelLearner`` (Bryson's-rule multi-step MSE)."""

    lr: float = 2e-4
    num_batches: int = 4
    batch_size: int = 512
    horizon: int = 8

    nominal_error_root_pose_pos: float = 0.003
    nominal_error_root_pose_ori: float = 0.02
    nominal_error_root_lin_vel: float = 0.05
    nominal_error_root_ang_vel: float = 0.25
    nominal_error_joint_pos: float = 0.03
    nominal_error_joint_vel: float = 1.00


class WorldModelLearner:
    """Multi-step autoregressive supervised trainer for ``Dynamics``."""

    def __init__(
        self,
        dynamics: Dynamics,
        representation: GenCoordRepresentation,
        cfg: WorldModelLearnerCfg,
        device: torch.device | str = "cpu",
    ) -> None:
        self.dynamics: Dynamics = dynamics
        self.representation: GenCoordRepresentation = representation
        self.cfg: WorldModelLearnerCfg = cfg
        self.device: torch.device = torch.device(device)

        self._all_params: list[torch.Tensor] = list(dynamics.parameters())
        self.optimizers = build_optimizers(
            [dynamics], self.cfg.lr, device=self.device
        )
        self.loss_group_weights: dict[str, float] = {
            name: 1.0 / (getattr(cfg, attr) ** 2)
            for name, attr in representation.LOSS_WEIGHT_CONFIG.items()
        }

    def set_lr_scale(self, scale: float) -> None:
        set_optimizer_lr(self.optimizers, self.cfg.lr * float(scale))

    def update_normalization(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> None:
        """Advance running state & proc-action normalizers from collected sim transitions."""
        rep_states = self.representation.represent(states)
        rep_flat = rep_states.reshape(-1, rep_states.shape[-1])
        act_flat = actions.reshape(-1, actions.shape[-1])

        normalizers = self.dynamics.normalizers()
        for n in normalizers:
            n.train()
        self.dynamics.state_normalizer.update(rep_flat)
        self.dynamics.action_normalizer.update(self.dynamics.proc(act_flat))
        for n in normalizers:
            n.eval()

    def update(
        self, batches: Iterable[dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        """Run supervised multi-step rollout updates over ``batches``."""
        self.dynamics.train()
        for p in self._all_params:
            p.requires_grad_(True)

        stats: list[torch.Tensor] = []
        for td in batches:
            full_states = td["state"]
            actions = td["action"]

            all_rep_states = self.representation.represent(full_states)
            all_aux_states = self.representation.extract_aux_state(full_states)
            init_rep = all_rep_states[:, 0, :]
            init_aux = all_aux_states[:, 0, :]
            sim_ctx = td["sim_ctx"][:, 0]
            init_prev_action = td["prev_exec_action"][:, 0]
            init_prev2_action = td["prev2_exec_action"][:, 0]

            pred_rep, pred_aux = self._rollout(
                init_rep, actions, init_aux, sim_ctx, init_prev_action, init_prev2_action
            )
            loss_state, group_mse = self._compute_losses(
                pred_rep,
                pred_aux,
                all_rep_states[:, 1:],
                all_aux_states[:, 1:],
            )
            optimize_step(
                self.optimizers, loss_state, self._all_params, max_norm=1.0
            )
            stats.append(torch.cat([loss_state.detach().unsqueeze(0), group_mse.detach()]))

        names = ["state", *self.loss_group_weights.keys()]
        means = torch.stack(stats).mean(dim=0)
        return {f"Loss/{name}": m for name, m in zip(names, means, strict=True)}

    def _rollout(
        self,
        init_rep_state: torch.Tensor,
        actions: torch.Tensor,
        init_aux: torch.Tensor,
        sim_ctx: torch.Tensor,
        init_prev_action: torch.Tensor,
        init_prev2_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rep_state, aux = init_rep_state, init_aux
        prev_act = init_prev_action
        prev2_act = init_prev2_action
        pred_rep_states: list[torch.Tensor] = []
        pred_aux_states: list[torch.Tensor] = []
        for k in range(actions.shape[1] - 1):
            curr_act = actions[:, k]
            aux, rep_state = self.dynamics(
                rep_state,
                curr_act,
                aux,
                sim_ctx,
                prev_action=prev_act,
                prev2_action=prev2_act,
            )
            prev2_act = prev_act
            prev_act = curr_act
            pred_rep_states.append(rep_state)
            pred_aux_states.append(aux)
        return torch.stack(pred_rep_states, dim=1), torch.stack(pred_aux_states, dim=1)

    def _compute_losses(
        self,
        pred_rep_states: torch.Tensor,
        pred_aux_states: torch.Tensor,
        gt_rep_states: torch.Tensor,
        gt_aux_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_blocks = self.representation.loss_blocks(pred_rep_states, pred_aux_states)
        gt_blocks = self.representation.loss_blocks(gt_rep_states, gt_aux_states)

        sq_errs = {
            name: (pred_blocks[name] - gt_blocks[name]) ** 2 for name in pred_blocks
        }
        group_mse = torch.stack([sq.mean() for sq in sq_errs.values()])
        widths = torch.stack(
            [group_mse.new_full((), float(sq.shape[-1])) for sq in sq_errs.values()]
        )
        weights = torch.stack(
            [
                group_mse.new_full((), self.loss_group_weights[name])
                for name in sq_errs
            ]
        )
        loss_state = (group_mse * weights * widths).sum() / widths.sum()
        return loss_state, group_mse


# ---------------------------------------------------------------------------
# Differentiable BPTT & Actor-Critic Policy Learners
# ---------------------------------------------------------------------------


@dataclass
class BpttPolicyLearnerCfg:
    """Configuration for ``BpttPolicyLearner``."""

    lr: float = 2e-4
    num_batches: int = 1
    batch_size: int = 1024
    horizon: int = 32
    gamma: float = 1.0
    survival_masking: bool = True
    beta2: float = 0.95
    grad_clip_value: float = 0.1


@dataclass
class ActorCriticPolicyLearnerCfg(BpttPolicyLearnerCfg):
    """Configuration for ``ActorCriticPolicyLearner`` (BPTT + GAE Critic bootstrap)."""

    gamma: float = 0.99
    lam: float = 0.95


def gae_returns(
    values: torch.Tensor,
    last_value: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """Compute time-major GAE returns ``A_t + V(s_t)`` discounted by soft termination ``dones``."""
    returns = torch.empty_like(values)
    advantage: torch.Tensor | float = 0.0
    next_value = last_value
    for t in reversed(range(values.shape[0])):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + not_done * gamma * next_value - values[t]
        advantage = delta + not_done * gamma * lam * advantage
        returns[t] = advantage + values[t]
        next_value = values[t]
    return returns


class BpttPolicyLearner:
    """First-order BPTT policy learner rolling out through frozen ``WorldModelEnv``."""

    def __init__(
        self,
        policy: nn.Module,
        wm_env: WorldModelEnv,
        cfg: BpttPolicyLearnerCfg,
        device: torch.device | str = "cpu",
    ) -> None:
        self.actor: nn.Module = policy
        self.wm_env: WorldModelEnv = wm_env
        self.cfg: BpttPolicyLearnerCfg = cfg
        self.device: torch.device = torch.device(device)
        self.actor_params: list[torch.Tensor] = list(self.actor.parameters())
        self.actor_optimizers = build_optimizers(
            [self.actor],
            self.cfg.lr,
            betas=(0.9, self.cfg.beta2),
            device=self.device,
        )

    def set_lr_scale(self, scale: float) -> None:
        set_optimizer_lr(self.actor_optimizers, self.cfg.lr * float(scale))

    def update(self) -> dict[str, torch.Tensor]:
        self.actor.train()
        for module in (self.wm_env.dynamics, self.wm_env.representation):
            module.eval()
            module.requires_grad_(False)

        totals: dict[str, torch.Tensor] = {}
        for _ in range(self.cfg.num_batches):
            start = self.wm_env.sample_initial_states()
            for k, v in self._train_batch(start).items():
                totals[k] = totals[k] + v if k in totals else v

        n = float(self.cfg.num_batches)
        reward_rate = (
            totals.pop("return")
            / float(self.cfg.horizon)
            / n
            / self.wm_env.representation.dt
        )
        return {"Policy/reward": reward_rate} | {
            f"Policy/{k}": v / n for k, v in totals.items()
        }

    def _train_batch(
        self, start: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        obs = self.wm_env.reset(start)
        ret: torch.Tensor | float = 0.0
        aux_loss: torch.Tensor | float = 0.0
        survival: torch.Tensor | float = 1.0
        term_prob = torch.zeros(self.wm_env.num_envs, device=self.device)

        critic_steps: list[torch.Tensor] = []
        reward_steps: list[torch.Tensor] = []
        done_steps: list[torch.Tensor] = []
        active_steps: list[torch.Tensor] = []

        for t in range(cfg.horizon):
            actions = self.actor(obs)
            next_obs, reward, term_prob, info = self.wm_env.step(actions)
            step_active = info.get(
                "active", torch.ones_like(term_prob, dtype=torch.bool)
            )
            clip_end = info.get(
                "clip_end", torch.zeros_like(term_prob, dtype=torch.bool)
            )
            episode_done = torch.where(
                clip_end | ~step_active, torch.ones_like(term_prob), term_prob
            )
            active_f = step_active.to(reward.dtype)
            masked_reward = reward * active_f

            critic_steps.append(obs["critic"].detach())
            reward_steps.append(masked_reward.detach())
            done_steps.append(episode_done.detach())
            active_steps.append(step_active.detach())

            ret = ret + (cfg.gamma**t) * survival * masked_reward
            step_aux = getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
            if isinstance(step_aux, torch.Tensor) and step_aux.ndim > 0:
                step_aux = step_aux * active_f
            aux_loss = aux_loss + step_aux
            if cfg.survival_masking:
                survival = survival * (1.0 - episode_done)
            term_prob = episode_done
            obs = next_obs

        ret = ret + self._bootstrap(obs, survival, term_prob)
        assert isinstance(ret, torch.Tensor)
        loss = (-ret + aux_loss).mean()
        grad_norm = optimize_step(
            self.actor_optimizers,
            loss,
            self.actor_params,
            max_norm=1.0,
            clip_value=cfg.grad_clip_value,
        )

        rollout = {
            "critic": torch.stack(critic_steps, dim=0),
            "reward": torch.stack(reward_steps, dim=0),
            "done": torch.stack(done_steps, dim=0),
            "active": torch.stack(active_steps, dim=0),
        }
        return {
            "return": ret.mean().detach(),
            "grad_norm": grad_norm,
            **self._fit_critic(rollout, obs),
            **getattr(self.actor, "auxiliary_stats", lambda: {})(),
        }

    def _bootstrap(
        self,
        obs: dict[str, torch.Tensor],
        survival: torch.Tensor | float,
        term_prob: torch.Tensor,
    ) -> torch.Tensor | float:
        del obs, survival, term_prob
        return 0.0

    def _fit_critic(
        self,
        rollout: dict[str, torch.Tensor],
        last_obs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        del rollout, last_obs
        return {}


class ActorCriticPolicyLearner(BpttPolicyLearner):
    """BPTT policy learner with terminal Critic bootstrap and GAE value fitting."""

    cfg: ActorCriticPolicyLearnerCfg

    def __init__(
        self,
        policy: nn.Module,
        critic: nn.Module,
        wm_env: WorldModelEnv,
        cfg: ActorCriticPolicyLearnerCfg,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__(policy, wm_env, cfg, device)
        self.critic: nn.Module = critic
        self.critic_params: list[torch.Tensor] = list(critic.parameters())
        self.critic_optimizers = build_optimizers(
            [critic], self.cfg.lr, device=self.device
        )
        self._v_max: float = self.wm_env.max_step_reward / (1.0 - self.cfg.gamma)

    def set_lr_scale(self, scale: float) -> None:
        super().set_lr_scale(scale)
        set_optimizer_lr(self.critic_optimizers, self.cfg.lr * float(scale))

    def _bootstrap(
        self,
        obs: dict[str, torch.Tensor],
        survival: torch.Tensor | float,
        term_prob: torch.Tensor,
    ) -> torch.Tensor:
        self.critic.requires_grad_(False)
        value = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
        alive = survival if self.cfg.survival_masking else (1.0 - term_prob)
        return (self.cfg.gamma**self.cfg.horizon) * value * alive

    def _fit_critic(
        self,
        rollout: dict[str, torch.Tensor],
        last_obs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        active_mask = rollout["active"].flatten(0, 1)
        obs_flat = rollout["critic"].flatten(0, 1)[active_mask]
        if obs_flat.shape[0] == 0:
            return {"value_function": torch.zeros((), device=self.device)}

        update_norm = getattr(self.critic, "update_normalization", None)
        obs_norm = getattr(self.critic, "obs_normalizer", None)
        first_norm_init = (
            callable(update_norm)
            and obs_norm is not None
            and int(obs_norm.count.item()) == 0
        )
        if first_norm_init:
            self.critic.train()
            update_norm(obs_flat)

        with torch.no_grad():
            values = self.critic(rollout["critic"])
            last_value = self.critic(last_obs["critic"].detach())
        returns = gae_returns(
            values,
            last_value,
            rollout["reward"].unsqueeze(-1),
            rollout["done"].unsqueeze(-1),
            self.cfg.gamma,
            self.cfg.lam,
        ).clamp(max=self._v_max)

        ret_flat = returns.flatten(0, 1)[active_mask]
        num_samples = int(ret_flat.shape[0])
        num_splits = min(4, num_samples)
        n_usable = (num_samples // num_splits) * num_splits

        self.critic.train()
        if callable(update_norm) and not first_norm_init:
            update_norm(obs_flat)
        self.critic.requires_grad_(True)
        losses: list[torch.Tensor] = []
        for _ in range(5):
            perm = torch.randperm(num_samples, device=ret_flat.device)[:n_usable]
            for idx in perm.view(num_splits, -1):
                v_loss = (ret_flat[idx] - self.critic(obs_flat[idx])).pow(2).mean()
                optimize_step(
                    self.critic_optimizers,
                    v_loss,
                    self.critic_params,
                    max_norm=1.0,
                )
                losses.append(v_loss.detach())
        return {"value_function": torch.stack(losses).mean()}
