"""Per-env circular replay buffer with episode-safe and causal window sampling.

Aligned with ``supermimic.replay_buffer.ReplayBuffer``, using plain ``dict[str, torch.Tensor]``
storage instead of ``tensordict`` so zero extra dependencies are required.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FieldSpec:
    """Column specification for a single replay buffer field."""

    dim: int = 0  # 0 = scalar per (env, step); >0 = vector with trailing dim
    dtype: torch.dtype = torch.float32

    def shape(self, num_envs: int, buffer_size: int) -> tuple[int, ...]:
        return (
            (num_envs, buffer_size, self.dim)
            if self.dim > 0
            else (num_envs, buffer_size)
        )


class ReplayBuffer:
    """Per-env circular buffer with done-free sequence and causal predecessor sampling."""

    def __init__(
        self,
        schema: dict[str, FieldSpec],
        buffer_size: int,
        num_envs: int,
        device: torch.device | str = "cpu",
    ) -> None:
        if not {"terminated", "truncated"} <= schema.keys():
            raise ValueError("schema must contain 'terminated' and 'truncated'")
        if buffer_size < 1 or num_envs < 1:
            raise ValueError(
                f"buffer_size ({buffer_size}) and num_envs ({num_envs}) must be >= 1"
            )
        self.schema: dict[str, FieldSpec] = dict(schema)
        self.buffer_size: int = int(buffer_size)
        self.num_envs: int = int(num_envs)
        self.device: torch.device = torch.device(device)
        self.num_transitions: int = 0
        self._step: int = 0

        self._storage: dict[str, torch.Tensor] = {
            name: torch.zeros(
                spec.shape(self.num_envs, self.buffer_size),
                dtype=spec.dtype,
                device=self.device,
            )
            for name, spec in self.schema.items()
        }

    def insert(self, fields: dict[str, torch.Tensor]) -> None:
        """Write one transition slice across all ``num_envs`` at the current ring head."""
        if set(fields.keys()) != set(self._storage.keys()):
            missing = set(self._storage.keys()) - set(fields.keys())
            extra = set(fields.keys()) - set(self._storage.keys())
            raise ValueError(f"schema mismatch: missing={missing}, extra={extra}")

        col = self._step
        for name, dst in self._storage.items():
            val = fields[name]
            if val.shape[0] != self.num_envs:
                raise ValueError(
                    f"Field '{name}' expected leading dim {self.num_envs}, got {tuple(val.shape)}"
                )
            dst[:, col] = val.to(device=self.device, dtype=dst.dtype)

        self._step = (self._step + 1) % self.buffer_size
        self.num_transitions = min(self.buffer_size, self.num_transitions + 1)

    def sample_causal(
        self, sequence_length: int, batch_size: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Sample ``L``-frame causal windows ending at uniformly drawn filled frames.

        Preceding slots before the episode start (any stored ``terminated | truncated``)
        or before the oldest filled frame are clamped to the first in-episode frame,
        matching real-sim reset history padding.

        Returns:
            ``(window_dict, padded_mask)`` where each tensor in ``window_dict`` has shape
            ``(batch_size, sequence_length, ...)`` and ``padded_mask`` is ``(B, L)`` bool.
        """
        L = int(sequence_length)
        B = int(batch_size)
        E = self.num_envs
        T = self.buffer_size
        dev = self.device
        n = self.num_transitions

        if L < 1 or L > T:
            raise ValueError(f"sequence_length {L} out of [1, {T}]")
        if n < 1:
            raise RuntimeError("sample_causal called on empty ReplayBuffer")

        base = self._step if n == T else 0
        env_idx = torch.randint(E, (B,), device=dev)
        current_age = torch.randint(n, (B,), device=dev)
        ages = current_age[:, None] + (
            torch.arange(L, device=dev) - (L - 1)
        )  # (B, L), newest last

        ended = (self._storage["terminated"] | self._storage["truncated"])[
            env_idx[:, None], (base + ages.clamp(min=0)) % T
        ]
        valid = (ages >= 0) & ~ended.bool()
        valid[:, -1] = True
        # Equivalent to cummin from right to left without ops unsupported on MPS
        rev_valid = valid.flip(-1).to(torch.int32)
        reachable = (torch.cumsum(1 - rev_valid, dim=-1) == 0).flip(-1)

        first_age = torch.where(reachable, ages, current_age[:, None]).amin(
            dim=-1, keepdim=True
        )
        slot = (base + torch.where(reachable, ages, first_age)) % T
        window = {
            name: buf[env_idx[:, None], slot] for name, buf in self._storage.items()
        }
        return window, ~reachable

    def _valid_sequence_counts(self, sequence_length: int) -> torch.Tensor:
        """Compute cumulative done-free ``L``-step window counts ``(E, T)``."""
        L = int(sequence_length)
        E = self.num_envs
        T = self.buffer_size
        dev = self.device
        n = self.num_transitions

        base = self._step if n == T else 0
        ages = torch.arange(T, device=dev)
        ended = (self._storage["terminated"] | self._storage["truncated"])[
            :, (base + ages) % T
        ].long()

        c = torch.cat(
            [
                ended.new_zeros(E, 1),
                ended.cumsum(dim=1),
                ended.new_zeros(E, L - 1),
            ],
            dim=1,
        )
        valid = (c[:, L - 1 : L - 1 + T] == c[:, :T]) & (ages + L - 1 < n)
        return valid.cumsum(dim=1, dtype=torch.long)

    def has_valid_sequences(self, sequence_length: int) -> bool:
        """Check whether at least one contiguous ``L``-step done-free window is stored."""
        L = int(sequence_length)
        if L < 1 or L > self.buffer_size or self.num_transitions < L:
            return False
        csum = self._valid_sequence_counts(L)
        return bool((csum[:, -1] > 0).any())

    def sample(
        self, sequence_length: int, batch_size: int
    ) -> dict[str, torch.Tensor]:
        """Sample contiguous ``L``-step trajectories whose interior ``[0 .. L-2]`` is done-free."""
        L = int(sequence_length)
        B = int(batch_size)
        T = self.buffer_size
        dev = self.device
        n = self.num_transitions

        if L < 1 or L > T:
            raise ValueError(f"sequence_length {L} out of [1, {T}]")
        if n < L:
            raise RuntimeError(
                f"Not enough transitions for sequence_length={L}: num_transitions={n}"
            )

        base = self._step if n == T else 0
        csum = self._valid_sequence_counts(L)
        total = csum[:, -1]
        if not bool((total > 0).any()):
            raise RuntimeError(f"No valid done-free sequences for L={L}, n={n}")

        env_idx = torch.multinomial((total > 0).float(), B, replacement=True)
        u = (torch.rand(B, device=dev) * total[env_idx].float()).long()
        age_start = torch.searchsorted(
            csum[env_idx].contiguous(), u[:, None].contiguous(), right=True
        ).squeeze(-1)
        storage_idx = (base + age_start[:, None] + torch.arange(L, device=dev)) % T
        return {
            name: buf[env_idx[:, None], storage_idx]
            for name, buf in self._storage.items()
        }
