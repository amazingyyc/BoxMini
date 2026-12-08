"""Differentiable PyTorch forward kinematics for BoxMini initialized from MjModel."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn

from src.config import BOXMINI_BODY_NAMES, BOXMINI_JOINT_NAMES, NUM_BODIES, NUM_JOINTS
from src.math_utils import quat_apply, quat_mul, quat_normalize

_BIPED_SYMMETRIC_PARENTS = (-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 9)


class BoxMiniFK(nn.Module):
    """Differentiable forward position and velocity kinematics for BoxMini (11 bodies, 10 joints).

    Matches ``mujoco.mj_forward`` (``xpos``, ``xquat``, and ``mj_objectVelocity(..., mjOBJ_XBODY, 0)``)
    to ``< 1e-6`` in ``float32``.
    """

    local_pos_pair: torch.Tensor
    local_quat_pair: torch.Tensor
    jnt_pos_pair: torch.Tensor
    jnt_axis_pair: torch.Tensor

    def __init__(self, model_or_xml: mujoco.MjModel | Path | str) -> None:
        super().__init__()
        if isinstance(model_or_xml, (str, Path)):
            model = mujoco.MjModel.from_xml_path(str(model_or_xml))
        else:
            model = model_or_xml

        body_ids: list[int] = []
        for bname in BOXMINI_BODY_NAMES:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid < 0:
                raise ValueError(f"Body {bname!r} not found in MjModel.")
            body_ids.append(int(bid))

        joint_ids: list[int] = []
        for jname in BOXMINI_JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"Joint {jname!r} not found in MjModel.")
            joint_ids.append(int(jid))

        root_jnt_adr = int(model.body_jntadr[body_ids[0]])
        if root_jnt_adr < 0 or model.jnt_type[root_jnt_adr] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Root body 'base_link' must carry a freejoint.")

        parents: list[int] = [-1]
        for k in range(1, NUM_BODIES):
            bid = body_ids[k]
            jid = joint_ids[k - 1]
            if int(model.jnt_bodyid[jid]) != bid:
                raise ValueError(
                    f"Joint {BOXMINI_JOINT_NAMES[k - 1]!r} does not belong to {BOXMINI_BODY_NAMES[k]!r}."
                )
            if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"Joint {BOXMINI_JOINT_NAMES[k - 1]!r} must be mjJNT_HINGE.")
            p_bid = int(model.body_parentid[bid])
            p_idx = body_ids.index(p_bid)
            if p_idx >= k:
                raise ValueError("Kinematic tree bodies must be topologically ordered.")
            parents.append(p_idx)

        self.parent_indices: tuple[int, ...] = tuple(parents)
        if self.parent_indices != _BIPED_SYMMETRIC_PARENTS:
            raise ValueError(
                f"Expected symmetric biped parent topology {_BIPED_SYMMETRIC_PARENTS}, "
                f"got {self.parent_indices}"
            )

        local_pos_np = np.asarray(model.body_pos[body_ids], dtype=np.float64).copy()
        local_quat_np = np.asarray(model.body_quat[body_ids], dtype=np.float64).copy()
        local_quat_np /= np.linalg.norm(local_quat_np, axis=-1, keepdims=True)
        jnt_pos_np = np.asarray(model.jnt_pos[joint_ids], dtype=np.float64).copy()
        jnt_axis_np = np.asarray(model.jnt_axis[joint_ids], dtype=np.float64).copy()
        jnt_axis_np /= np.linalg.norm(jnt_axis_np, axis=-1, keepdims=True)

        self._has_jnt_offset: bool = bool(np.max(np.abs(jnt_pos_np)) > 0.0)
        self._has_local_rot: bool = not bool(
            np.allclose(local_quat_np, [1.0, 0.0, 0.0, 0.0], atol=0.0)
        )

        # Pair layout (depth=5, leg=2, dim) for simultaneous left/right evaluation
        pair_body_idx = [[d, d + 5] for d in range(1, 6)]
        pair_jnt_idx = [[d - 1, d + 4] for d in range(1, 6)]

        self.register_buffer(
            "local_pos_pair",
            torch.from_numpy(local_pos_np[pair_body_idx]).float(),
            persistent=False,
        )
        self.register_buffer(
            "local_quat_pair",
            torch.from_numpy(local_quat_np[pair_body_idx]).float(),
            persistent=False,
        )
        self.register_buffer(
            "jnt_pos_pair",
            torch.from_numpy(jnt_pos_np[pair_jnt_idx]).float(),
            persistent=False,
        )
        self.register_buffer(
            "jnt_axis_pair",
            torch.from_numpy(jnt_axis_np[pair_jnt_idx]).float(),
            persistent=False,
        )

    def forward(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        joint_pos: torch.Tensor,
        root_lin_vel_w: torch.Tensor,
        root_ang_vel_w: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute world-frame poses and link-origin velocities for all 11 bodies.

        Args:
            root_pos: ``(..., 3)`` root world position.
            root_quat: ``(..., 4)`` root world quaternion (wxyz).
            joint_pos: ``(..., 10)`` hinge joint angles (rad).
            root_lin_vel_w: ``(..., 3)`` root world linear velocity.
            root_ang_vel_w: ``(..., 3)`` root world angular velocity.
            joint_vel: ``(..., 10)`` hinge joint velocities.

        Returns:
            Tuple ``(body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w)``
            with shapes ``(..., 11, 3)``, ``(..., 11, 4)``, ``(..., 11, 3)``, ``(..., 11, 3)``.
        """
        q0 = quat_normalize(root_quat)
        batch_shape = root_pos.shape[:-1]
        dtype, device = root_pos.dtype, root_pos.device

        l_pos = self.local_pos_pair.to(device=device, dtype=dtype)
        l_quat = self.local_quat_pair.to(device=device, dtype=dtype)
        j_pos = self.jnt_pos_pair.to(device=device, dtype=dtype)
        j_axis = self.jnt_axis_pair.to(device=device, dtype=dtype)

        q_pair = joint_pos.unflatten(-1, (2, 5)).transpose(-2, -1)  # (..., 5, 2)
        qd_pair = joint_vel.unflatten(-1, (2, 5)).transpose(-2, -1)  # (..., 5, 2)

        p_pos = root_pos.unsqueeze(-2).expand(*batch_shape, 2, 3)
        p_quat = q0.unsqueeze(-2).expand(*batch_shape, 2, 4)
        p_lin = root_lin_vel_w.unsqueeze(-2).expand(*batch_shape, 2, 3)
        p_ang = root_ang_vel_w.unsqueeze(-2).expand(*batch_shape, 2, 3)

        pos_depths: list[torch.Tensor] = []
        quat_depths: list[torch.Tensor] = []
        lin_depths: list[torch.Tensor] = []
        ang_depths: list[torch.Tensor] = []

        for d in range(5):
            pos_pre = p_pos + quat_apply(p_quat, l_pos[d])
            quat_pre = quat_mul(p_quat, l_quat[d]) if self._has_local_rot else p_quat

            half = 0.5 * q_pair[..., d, :].unsqueeze(-1)
            q_jnt = torch.cat([torch.cos(half), torch.sin(half) * j_axis[d]], dim=-1)
            c_quat = quat_normalize(quat_mul(quat_pre, q_jnt))

            axis_w = quat_apply(quat_pre, j_axis[d])
            c_ang = p_ang + axis_w * qd_pair[..., d, :].unsqueeze(-1)

            if self._has_jnt_offset:
                anchor = pos_pre + quat_apply(quat_pre, j_pos[d])
                c_pos = anchor - quat_apply(c_quat, j_pos[d])
                v_anchor = p_lin + torch.linalg.cross(p_ang, anchor - p_pos, dim=-1)
                c_lin = v_anchor + torch.linalg.cross(c_ang, c_pos - anchor, dim=-1)
            else:
                c_pos = pos_pre
                c_lin = p_lin + torch.linalg.cross(p_ang, c_pos - p_pos, dim=-1)

            pos_depths.append(c_pos)
            quat_depths.append(c_quat)
            lin_depths.append(c_lin)
            ang_depths.append(c_ang)

            p_pos, p_quat, p_lin, p_ang = c_pos, c_quat, c_lin, c_ang

        def _pack(root_t: torch.Tensor, depth_list: list[torch.Tensor], dim: int) -> torch.Tensor:
            legs = torch.stack(depth_list, dim=-3).transpose(-3, -2)  # (..., 2, 5, dim)
            legs_flat = legs.reshape(*batch_shape, NUM_JOINTS, dim)
            return torch.cat([root_t.unsqueeze(-2), legs_flat], dim=-2)

        return (
            _pack(root_pos, pos_depths, 3),
            _pack(q0, quat_depths, 4),
            _pack(root_lin_vel_w, lin_depths, 3),
            _pack(root_ang_vel_w, ang_depths, 3),
        )
