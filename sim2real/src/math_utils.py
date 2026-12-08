"""Pure-PyTorch quaternion and SO(3) math utilities (wxyz convention).

All helpers preserve arbitrary leading batch dimensions, avoid dynamic boolean
indexing so ``torch.compile`` succeeds cleanly, and clamp singularities so BPTT
gradients remain finite everywhere.
"""

from __future__ import annotations

import torch


def small_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Small matrix multiply ``a @ b`` without TF32 rounding, fusable by compile."""
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


def quat_normalize(q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Normalize wxyz quaternion ``(..., 4)`` to unit length."""
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=eps)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    """Conjugate of wxyz quaternion ``(..., 4)``."""
    sign = torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q.dtype, device=q.device)
    return q * sign


def quat_inv(q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Inverse of wxyz quaternion ``(..., 4)``."""
    norm_sq = (q * q).sum(dim=-1, keepdim=True).clamp(min=eps)
    return quat_conjugate(q) / norm_sq


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of wxyz quaternions ``(..., 4)``."""
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate 3-vectors ``vec (..., 3)`` by unit wxyz quaternions ``quat (..., 4)``."""
    q = quat_normalize(quat)
    w = q[..., 0:1]
    xyz, v = torch.broadcast_tensors(q[..., 1:4], vec)
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(xyz, t, dim=-1)


def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate 3-vectors ``vec (..., 3)`` by inverse unit wxyz quaternion ``R(q)^T v``."""
    q = quat_normalize(quat)
    w = q[..., 0:1]
    xyz, v = torch.broadcast_tensors(q[..., 1:4], vec)
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v - w * t + torch.linalg.cross(xyz, t, dim=-1)


def matrix_from_quat(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert wxyz quaternions ``(..., 4)`` to rotation matrices ``(..., 3, 3)``."""
    r, i, j, k = torch.unbind(quaternions, dim=-1)
    two_s = 2.0 / (quaternions * quaternions).sum(dim=-1).clamp(min=1e-12)
    o = torch.stack(
        [
            1.0 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1.0 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1.0 - two_s * (i * i + j * j),
        ],
        dim=-1,
    )
    return o.reshape(*quaternions.shape[:-1], 3, 3)


def yaw_quat(quat: torch.Tensor) -> torch.Tensor:
    """Extract pure Z-yaw wxyz quaternion ``(..., 4)`` from ``quat (..., 4)``."""
    q = quat_normalize(quat)
    w, x, y, z = q.unbind(dim=-1)
    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    degenerate = (sin_yaw * sin_yaw + cos_yaw * cos_yaw) < 1e-12
    safe_cos = torch.where(degenerate, torch.ones_like(cos_yaw), cos_yaw)
    half_yaw = 0.5 * torch.atan2(sin_yaw, safe_cos)
    zeros = torch.zeros_like(half_yaw)
    return torch.stack([torch.cos(half_yaw), zeros, zeros, torch.sin(half_yaw)], dim=-1)


def quat_to_rot6d(quat: torch.Tensor) -> torch.Tensor:
    """Convert wxyz quaternions ``(..., 4)`` to flattened first two matrix columns ``(..., 6)``."""
    mat = matrix_from_quat(quat)
    return mat[..., :2].flatten(-2, -1)


def quat_integrate(quat: torch.Tensor, ang_vel: torch.Tensor, dt: float) -> torch.Tensor:
    """Integrate wxyz quaternion ``(..., 4)`` by world-frame ``ang_vel (..., 3)`` over ``dt``."""
    omega = ang_vel * dt
    norm_sq = (omega * omega).sum(dim=-1, keepdim=True)
    norm_safe = torch.sqrt(norm_sq + 1e-8)
    half_angle = 0.5 * norm_safe
    axis = omega / norm_safe
    delta_q = torch.cat([torch.cos(half_angle), torch.sin(half_angle) * axis], dim=-1)
    return quat_normalize(quat_mul(delta_q, quat))


def subtract_frame_transforms(
    t01: torch.Tensor,
    q01: torch.Tensor,
    t02: torch.Tensor,
    q02: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Express pose ``(t02, q02)`` in frame ``(t01, q01)`` -> ``(t12, q12)``."""
    q10 = quat_inv(q01)
    t12 = quat_apply(q10, t02 - t01)
    q12 = quat_normalize(quat_mul(q10, q02))
    return t12, q12


def rotation_error_magnitude(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Geodesic angle ``(...,)`` in radians between rotation matrices ``mat1`` and ``mat2``.

    Clamps ``cos(theta)`` to ``[-1 + eps, 1 - eps]`` away from the ``acos(±1)``
    derivative singularity so BPTT gradients are always finite.
    """
    tr = torch.sum(mat1 * mat2, dim=(-2, -1))
    cos_angle = torch.clamp((tr - 1.0) * 0.5, -1.0 + eps, 1.0 - eps)
    return torch.acos(cos_angle)
