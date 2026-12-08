"""Reference motion library and return-based RSI reset sampler for BoxMini."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from src.config import (
    BOXMINI_BODY_NAMES,
    BOXMINI_JOINT_NAMES,
    NUM_BODIES,
    NUM_JOINTS,
)
from src.math_utils import (
    quat_inv,
    quat_mul,
    quat_normalize,
    quat_to_rot6d,
    subtract_frame_transforms,
)


@dataclass
class ReturnSamplerCfg:
    """Configuration for ``ReturnSampler`` (ported from official SuperMimic)."""

    gamma: float = 0.99
    horizon: int = 20
    memory: int = 256
    steepness: float = 25.0
    explore: float = 0.5
    keep: float = 0.1


class ReturnSampler:
    """Return-based RSI reset distribution over motion timeline bins.

    Matches ``supermimic.runners.reset_sampling.ReturnSampler`` while keeping the
    cumulative ``effort`` accumulator in CPU ``float64`` so MPS devices (which do
    not support ``float64`` tensors) preserve exact double-precision accumulation.
    """

    def __init__(
        self,
        cfg: ReturnSamplerCfg,
        bin_count: int,
        frame_count: int,
        num_envs: int,
        max_step_reward: float,
        device: torch.device | str = "cpu",
    ) -> None:
        if not (0.0 < cfg.gamma < 1.0):
            raise ValueError(f"gamma must be in (0, 1), got {cfg.gamma}")
        if cfg.explore + cfg.keep >= 1.0:
            raise ValueError("explore + keep must be < 1.0 to leave room for focus")
        self.cfg = cfg
        self.bin_count = int(bin_count)
        self.frame_count = int(frame_count)
        self.device = torch.device(device)
        self.v_max = float(max_step_reward) / (1.0 - cfg.gamma)

        self.value = torch.full(
            (self.bin_count,), self.v_max, dtype=torch.float32, device=self.device
        )
        self.count = torch.zeros(self.bin_count, dtype=torch.float32, device=self.device)
        self.effort = torch.zeros(self.bin_count, dtype=torch.float64, device="cpu")

        shape = (num_envs, cfg.horizon)
        self._frames = torch.zeros(shape, dtype=torch.long, device=self.device)
        self._rewards = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self._terminated = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self._clip_end = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self._timed_out = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self._step = 0

    def _bins(self, frames: torch.Tensor) -> torch.Tensor:
        return (frames * self.bin_count) // self.frame_count

    def record(
        self,
        frames: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        clip_end: torch.Tensor,
        timed_out: torch.Tensor,
    ) -> torch.Tensor | None:
        col = self._step
        self._frames[:, col] = frames
        self._rewards[:, col] = rewards
        self._terminated[:, col] = terminated
        self._clip_end[:, col] = clip_end
        self._timed_out[:, col] = timed_out
        self._step += 1
        if self._step < self.cfg.horizon:
            return None
        self._step = 0
        self._update()
        return self._distribution()

    def _dones(self) -> torch.Tensor:
        return self._terminated | self._clip_end | self._timed_out

    def _returns(self) -> torch.Tensor:
        gamma = self.cfg.gamma
        rewards = self._rewards
        next_frames = (self._frames + 1).clamp(max=self.frame_count - 1)
        next_value = torch.where(
            self._terminated,
            0.0,
            torch.where(
                self._clip_end,
                self.value.mean(),
                self.value[self._bins(next_frames)],
            ),
        )
        dones = self._dones()
        returns = torch.empty_like(rewards)
        next_return = next_value[:, -1]
        for t in reversed(range(self.cfg.horizon)):
            next_return = torch.where(dones[:, t], next_value[:, t], next_return)
            returns[:, t] = rewards[:, t] + gamma * next_return
            next_return = returns[:, t]
        return returns

    def _update(self) -> None:
        returns = self._returns()
        dones = self._dones()
        num_envs, horizon = dones.shape
        episode = torch.cumsum(dones.long(), dim=1) - dones.long()
        envs = torch.arange(num_envs, device=self.device).unsqueeze(1)
        key = (envs * horizon + episode) * self.bin_count + self._bins(self._frames)

        # Run unique/scatter reduction on CPU if MPS lacks unique(return_counts=True) fastpath,
        # or directly on device when supported.
        key_cpu = key.reshape(-1).cpu()
        ret_cpu = returns.reshape(-1).cpu()
        keys, inverse, visits = torch.unique(
            key_cpu, return_inverse=True, return_counts=True
        )
        samples = torch.zeros(keys.numel(), dtype=torch.float32)
        samples.scatter_add_(0, inverse, ret_cpu)
        samples /= visits.float()

        bins = keys % self.bin_count
        new = torch.zeros(self.bin_count, dtype=torch.float32).scatter_add_(
            0, bins, torch.ones_like(samples)
        )
        total = torch.zeros(self.bin_count, dtype=torch.float32).scatter_add_(
            0, bins, samples
        )
        new_d = new.to(self.device)
        total_d = total.to(self.device)
        self.count = self.count.clamp(max=self.cfg.memory) + new_d
        self.value = torch.where(
            new_d > 0,
            self.value + (total_d - new_d * self.value) / self.count.clamp(min=1.0),
            self.value,
        )

    def _distribution(self) -> torch.Tensor:
        cfg = self.cfg
        focus = torch.softmax(-cfg.steepness * self.value / self.v_max, dim=0)
        focus_cpu64 = focus.detach().cpu().double()
        self.effort += focus_cpu64.square()
        keep = (self.effort / self.effort.sum().clamp(min=1e-12)).float().to(
            device=self.device
        )
        explore = cfg.explore / self.bin_count
        return explore + (1.0 - cfg.explore - cfg.keep) * focus + cfg.keep * keep


def assemble_anchor_window(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Express target root poses ``(B, N, 3/4)`` relative to current root ``(B, 3/4)``.

    Matches ``supermimic.representations.assemble_anchor_window``.
    Returns ``(rel_pos (B, 3*N), rel_ori_rot6d (B, 6*N))``.
    """
    num_envs, num_frames = target_pos.shape[:2]
    r_pos = root_pos[:, None, :].expand(num_envs, num_frames, 3).reshape(-1, 3)
    r_quat = root_quat[:, None, :].expand(num_envs, num_frames, 4).reshape(-1, 4)
    rel_pos, rel_ori_w = subtract_frame_transforms(
        r_pos, r_quat, target_pos.reshape(-1, 3), target_quat.reshape(-1, 4)
    )
    rel_pos = rel_pos.reshape(num_envs, num_frames * 3)
    rel_ori = quat_to_rot6d(rel_ori_w).reshape(num_envs, num_frames * 6)
    return rel_pos, rel_ori


class MotionLibrary:
    """Concatenated reference motion library matching SuperMimic ``MotionLoader``."""

    def __init__(
        self,
        motion_path: Path | str | Sequence[Path | str],
        device: torch.device | str = "cpu",
        num_goal_frames: int = 10,
        goal_frame_stride: int = 5,
        bin_seconds: float = 1.0,
    ) -> None:
        clip_paths = self._resolve_paths(motion_path)
        if not clip_paths:
            raise FileNotFoundError(f"No .npz motion files found for {motion_path!r}")

        self.clip_paths: list[Path] = clip_paths
        self.clip_names: list[str] = [p.stem for p in clip_paths]
        self.num_clips: int = len(clip_paths)
        self.num_goal_frames: int = int(num_goal_frames)
        self.goal_frame_stride: int = int(goal_frame_stride)

        jpos_list: list[np.ndarray] = []
        jvel_list: list[np.ndarray] = []
        bpos_list: list[np.ndarray] = []
        bquat_list: list[np.ndarray] = []
        blin_list: list[np.ndarray] = []
        bang_list: list[np.ndarray] = []
        lengths: list[int] = []
        fps_ref: float | None = None
        model_version_ref: str | None = None
        model_body_pos_ref: np.ndarray | None = None

        for path in clip_paths:
            with np.load(path, allow_pickle=False) as data:
                fps_val = float(np.asarray(data["fps"]).reshape(-1)[0])
                if fps_ref is None:
                    fps_ref = fps_val
                elif abs(fps_val - fps_ref) > 1e-4:
                    raise ValueError(
                        f"Inconsistent fps across clips: {path} has {fps_val}, expected {fps_ref}"
                    )

                if "model_version" in data:
                    mv = str(np.asarray(data["model_version"]).reshape(-1)[0])
                    if model_version_ref is None:
                        model_version_ref = mv
                    elif mv != model_version_ref:
                        raise ValueError(
                            f"Inconsistent model_version across clips: {path} has {mv!r}, "
                            f"expected {model_version_ref!r}"
                        )
                if "model_body_pos" in data:
                    mbp = np.asarray(data["model_body_pos"], dtype=np.float32)
                    if mbp.shape != (NUM_BODIES, 3):
                        raise ValueError(
                            f"{path}: unexpected model_body_pos shape {mbp.shape}"
                        )
                    if model_body_pos_ref is None:
                        model_body_pos_ref = mbp
                    elif not np.allclose(mbp, model_body_pos_ref, atol=1e-4):
                        raise ValueError(
                            f"Inconsistent model_body_pos across clips in {path} "
                            "(cannot mix different robot kinematics in one MotionLibrary)"
                        )

                if "joint_names" in data:
                    jnames = tuple(str(x) for x in data["joint_names"].tolist())
                    if jnames != BOXMINI_JOINT_NAMES:
                        raise ValueError(f"{path}: joint_names mismatch {jnames}")
                if "body_names" in data:
                    bnames = tuple(str(x) for x in data["body_names"].tolist())
                    if bnames != BOXMINI_BODY_NAMES:
                        raise ValueError(f"{path}: body_names mismatch {bnames}")

                jp = np.asarray(data["joint_pos"], dtype=np.float32)
                jv = np.asarray(data["joint_vel"], dtype=np.float32)
                bp = np.asarray(data["body_pos_w"], dtype=np.float32)
                bq = np.asarray(data["body_quat_w"], dtype=np.float32)
                bl = np.asarray(data["body_lin_vel_w"], dtype=np.float32)
                ba = np.asarray(data["body_ang_vel_w"], dtype=np.float32)

                T = jp.shape[0]
                if T < 2:
                    raise ValueError(f"{path}: clip must contain at least 2 frames, got {T}")
                if jp.shape != (T, NUM_JOINTS) or jv.shape != (T, NUM_JOINTS):
                    raise ValueError(f"{path}: unexpected joint array shapes {jp.shape}, {jv.shape}")
                if (
                    bp.shape != (T, NUM_BODIES, 3)
                    or bq.shape != (T, NUM_BODIES, 4)
                    or bl.shape != (T, NUM_BODIES, 3)
                    or ba.shape != (T, NUM_BODIES, 3)
                ):
                    raise ValueError(f"{path}: unexpected body array shapes in {path}")

                jpos_list.append(jp)
                jvel_list.append(jv)
                bpos_list.append(bp)
                bquat_list.append(bq)
                blin_list.append(bl)
                bang_list.append(ba)
                lengths.append(T)

        assert fps_ref is not None
        self.fps: float = fps_ref
        self.dt: float = 1.0 / fps_ref
        self.model_version: str | None = model_version_ref
        self.model_body_pos: np.ndarray | None = model_body_pos_ref

        ends_np = np.cumsum(lengths, dtype=np.int64)
        starts_np = np.concatenate([[0], ends_np[:-1]]).astype(np.int64)
        total_frames = int(ends_np[-1])
        self.time_step_total: int = total_frames

        # Valid reset frames exclude each clip's terminal frame (end - 1) so every reset
        # state can step forward at least once before hitting clip_end.
        valid_chunks = [
            np.arange(s, max(s + 1, e - 1), dtype=np.int64)
            for s, e in zip(starts_np, ends_np, strict=True)
        ]
        valid_frames_np = np.concatenate(valid_chunks, axis=0)

        frames_per_bin = max(1, int(round(self.fps * bin_seconds)))
        self.bin_count: int = max(1, int(math.ceil(total_frames / frames_per_bin)))

        # Pre-group valid reset frames into ReturnSampler's exact bins:
        # bin(f) = (f * bin_count) // total_frames
        frame_bins_np = (valid_frames_np * self.bin_count) // total_frames
        bin_lists: list[np.ndarray] = []
        for b in range(self.bin_count):
            members = valid_frames_np[frame_bins_np == b]
            if members.size == 0:
                # Fallback to nearest frame in timeline if a tiny clip's end-1 left a bin empty
                lo = (b * total_frames) // self.bin_count
                closest_idx = int(np.argmin(np.abs(valid_frames_np - lo)))
                members = valid_frames_np[closest_idx : closest_idx + 1]
            bin_lists.append(members)

        max_bin_len = max(m.size for m in bin_lists)
        bin_table_np = np.zeros((self.bin_count, max_bin_len), dtype=np.int64)
        bin_counts_np = np.zeros((self.bin_count,), dtype=np.int64)
        for b, members in enumerate(bin_lists):
            bin_counts_np[b] = members.size
            bin_table_np[b, : members.size] = members

        dev = torch.device(device)
        self.joint_pos: torch.Tensor = (
            torch.from_numpy(np.concatenate(jpos_list, axis=0)).contiguous().to(dev)
        )
        self.joint_vel: torch.Tensor = (
            torch.from_numpy(np.concatenate(jvel_list, axis=0)).contiguous().to(dev)
        )
        self.body_pos_w: torch.Tensor = (
            torch.from_numpy(np.concatenate(bpos_list, axis=0)).contiguous().to(dev)
        )
        self.body_quat_w: torch.Tensor = (
            torch.from_numpy(np.concatenate(bquat_list, axis=0)).contiguous().to(dev)
        )
        self.body_lin_vel_w: torch.Tensor = (
            torch.from_numpy(np.concatenate(blin_list, axis=0)).contiguous().to(dev)
        )
        self.body_ang_vel_w: torch.Tensor = (
            torch.from_numpy(np.concatenate(bang_list, axis=0)).contiguous().to(dev)
        )
        self.motion_starts: torch.Tensor = torch.from_numpy(starts_np).to(dev)
        self.motion_ends: torch.Tensor = torch.from_numpy(ends_np).to(dev)
        self.motion_lengths: torch.Tensor = torch.tensor(
            lengths, dtype=torch.long, device=dev
        )
        self._valid_reset_frames: torch.Tensor = torch.from_numpy(valid_frames_np).to(
            dev
        )
        self._bin_weights: torch.Tensor = torch.full(
            (self.bin_count,), 1.0 / self.bin_count, dtype=torch.float32, device=dev
        )
        self._bin_frame_table: torch.Tensor = torch.from_numpy(bin_table_np).to(dev)
        self._bin_frame_counts: torch.Tensor = torch.from_numpy(bin_counts_np).to(dev)

    @staticmethod
    def _resolve_paths(motion_path: Path | str | Sequence[Path | str]) -> list[Path]:
        if isinstance(motion_path, (str, Path)):
            p = Path(motion_path)
            if p.is_dir():
                return sorted(p.glob("*.npz"))
            if p.is_file():
                return [p]
            raise FileNotFoundError(f"Motion path does not exist: {p}")
        paths: list[Path] = []
        for item in motion_path:
            p = Path(item)
            if p.is_dir():
                paths.extend(sorted(p.glob("*.npz")))
            elif p.is_file():
                paths.append(p)
            else:
                raise FileNotFoundError(f"Motion path does not exist: {p}")
        return paths

    @property
    def device(self) -> torch.device:
        return self.joint_pos.device

    def to(self, device: torch.device | str) -> MotionLibrary:
        """Move all motion library tensors to ``device`` (no-op if already on target device)."""
        dev = torch.device(device)
        if self.device == dev:
            return self
        for attr in (
            "joint_pos",
            "joint_vel",
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
            "motion_starts",
            "motion_ends",
            "motion_lengths",
            "_valid_reset_frames",
            "_bin_weights",
            "_bin_frame_table",
            "_bin_frame_counts",
        ):
            setattr(self, attr, getattr(self, attr).to(dev))
        return self

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self.body_pos_w[:, 0]

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self.body_quat_w[:, 0]

    @property
    def root_lin_vel_w(self) -> torch.Tensor:
        return self.body_lin_vel_w[:, 0]

    @property
    def root_ang_vel_w(self) -> torch.Tensor:
        return self.body_ang_vel_w[:, 0]

    @property
    def wm_goal_dim(self) -> int:
        return self.num_goal_frames * (2 * NUM_JOINTS + 3 + 6)

    @property
    def actor_goal_dim(self) -> int:
        return self.num_goal_frames * (2 * NUM_JOINTS + 6)

    def clip_index(self, times: torch.Tensor) -> torch.Tensor:
        """Return clip index ``[0, num_clips - 1]`` containing each global frame index."""
        return torch.searchsorted(
            self.motion_ends, times.contiguous(), right=True
        ).clamp(max=self.num_clips - 1)

    def is_clip_end(
        self, next_times: torch.Tensor, curr_times: torch.Tensor
    ) -> torch.Tensor:
        """Check whether ``next_times`` reaches the end of the clip containing ``curr_times``."""
        clip = self.clip_index(curr_times)
        return next_times >= self.motion_ends[clip]

    def body_state(
        self, times: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w)`` at ``times``."""
        return (
            self.body_pos_w[times],
            self.body_quat_w[times],
            self.body_lin_vel_w[times],
            self.body_ang_vel_w[times],
        )

    def full_state(self, times: torch.Tensor) -> torch.Tensor:
        """Return ``(B, 33)`` generalized reference state at ``times``."""
        return torch.cat(
            [
                self.root_pos_w[times],
                self.root_quat_w[times],
                self.joint_pos[times],
                self.root_lin_vel_w[times],
                self.root_ang_vel_w[times],
                self.joint_vel[times],
            ],
            dim=-1,
        )

    def goal_window_indices(
        self,
        times: torch.Tensor,
        num_frames: int | None = None,
        stride: int | None = None,
    ) -> torch.Tensor:
        """Clamped future frame indices ``(B, N)`` that never bleed across clip boundaries."""
        n = self.num_goal_frames if num_frames is None else int(num_frames)
        s = self.goal_frame_stride if stride is None else int(stride)
        clip = self.clip_index(times)
        last_valid = self.motion_ends[clip] - 1
        offsets = torch.arange(n, device=times.device, dtype=times.dtype) * s
        return torch.minimum(times[:, None] + offsets, last_valid[:, None])

    def compute_actor_goal(
        self,
        times: torch.Tensor,
        root_quat: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ``actor_goal (B, 260)`` at ``times`` without computing ``wm_goal``."""
        idx = self.goal_window_indices(times)
        num_envs, num_frames = idx.shape
        content = torch.cat(
            [self.joint_pos[idx], self.joint_vel[idx]], dim=-1
        ).reshape(num_envs, -1)
        r_quat = root_quat[:, None, :].expand(num_envs, num_frames, 4).reshape(-1, 4)
        target_quat = self.root_quat_w[idx].reshape(-1, 4)
        rel_ori_w = quat_normalize(quat_mul(quat_inv(r_quat), target_quat))
        rel_ori = quat_to_rot6d(rel_ori_w).reshape(num_envs, num_frames * 6)
        return torch.cat([content, rel_ori], dim=-1)

    def compute_goal(
        self,
        times: torch.Tensor,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(wm_goal (B, 290), actor_goal (B, 260))`` at ``times``."""
        idx = self.goal_window_indices(times)
        content = torch.cat(
            [self.joint_pos[idx], self.joint_vel[idx]], dim=-1
        ).reshape(times.shape[0], -1)
        target_pos = self.root_pos_w[idx]
        target_quat = self.root_quat_w[idx]
        rel_pos, rel_ori = assemble_anchor_window(
            root_pos, root_quat, target_pos, target_quat
        )
        wm_goal = torch.cat([content, rel_pos, rel_ori], dim=-1)
        actor_goal = torch.cat([content, rel_ori], dim=-1)
        return wm_goal, actor_goal

    def set_sampling_distribution(self, weights: torch.Tensor) -> None:
        """Update bin sampling probabilities for ``return`` reset mode."""
        w = weights.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
        if w.numel() != self.bin_count:
            raise ValueError(
                f"Expected {self.bin_count} bin weights, got {w.numel()}"
            )
        w = w.clamp(min=0.0)
        total = w.sum()
        if total <= 0.0 or not torch.isfinite(total):
            raise ValueError("Sampling distribution weights must have finite positive sum.")
        self._bin_weights.copy_(w / total)

    def sample_times(
        self,
        batch_size: int,
        mode: Literal["uniform", "start", "return"] = "uniform",
        clip_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample initial global frame indices ``(batch_size,)``."""
        if batch_size <= 0:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        if mode == "start":
            if clip_ids is None:
                clip_ids = torch.randint(
                    self.num_clips, (batch_size,), device=self.device
                )
            return self.motion_starts[clip_ids.to(device=self.device, dtype=torch.long)]
        if mode == "uniform":
            ridx = torch.randint(
                self._valid_reset_frames.numel(), (batch_size,), device=self.device
            )
            return self._valid_reset_frames[ridx]
        if mode == "return":
            bins = torch.multinomial(
                self._bin_weights, batch_size, replacement=True
            )
            counts = self._bin_frame_counts[bins]
            u = torch.rand(batch_size, device=self.device)
            offsets = (u * counts.float()).long().clamp(min=0)
            offsets = torch.minimum(offsets, counts - 1)
            return self._bin_frame_table[bins, offsets]
        raise ValueError(f"Unknown reset sampling mode: {mode!r}")
