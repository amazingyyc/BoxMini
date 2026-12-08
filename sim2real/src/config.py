"""Configuration and constants for the BoxMini SuperMimic simulation environment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOT_VERSIONS: tuple[str, ...] = ("v2",)
DEFAULT_ROBOT_VERSION: str = "v2"


def robot_scene_xml(version: str = DEFAULT_ROBOT_VERSION) -> Path:
    """Return ``sim/<version>/scene.xml`` for a BoxMini hardware revision."""
    return REPO_ROOT / "sim" / version / "scene.xml"


def robot_model_xml(version: str = DEFAULT_ROBOT_VERSION) -> Path:
    """Return ``sim/<version>/boxmini.xml`` for a BoxMini hardware revision."""
    return REPO_ROOT / "sim" / version / "boxmini.xml"


def robot_motion_dir(version: str = DEFAULT_ROBOT_VERSION) -> Path:
    """Return ``sim2real/data/motions/<version>`` for a BoxMini hardware revision."""
    return REPO_ROOT / "sim2real" / "data" / "motions" / version


DEFAULT_SCENE_XML = robot_scene_xml(DEFAULT_ROBOT_VERSION)
DEFAULT_MOTION_PATH = robot_motion_dir(DEFAULT_ROBOT_VERSION)

BOXMINI_JOINT_NAMES: tuple[str, ...] = (
    "l_hip_yaw",
    "l_hip_roll",
    "l_hip_pitch",
    "l_knee",
    "l_ankle",
    "r_hip_yaw",
    "r_hip_roll",
    "r_hip_pitch",
    "r_knee",
    "r_ankle",
)

BOXMINI_BODY_NAMES: tuple[str, ...] = (
    "base_link",
    "l_hip_yaw_link",
    "l_hip_roll_link",
    "l_thigh_link",
    "l_shank_link",
    "l_foot_link",
    "r_hip_yaw_link",
    "r_hip_roll_link",
    "r_thigh_link",
    "r_shank_link",
    "r_foot_link",
)

FLOOR_GEOM_NAME: str = "floor"
SOLE_GEOM_NAMES: tuple[str, str] = (
    "col_Left_Foot_sole_col",
    "col_Right_Foot_sole_col",
)
FOOT_BODY_INDICES: tuple[int, int] = (5, 10)  # l_foot_link, r_foot_link

NUM_JOINTS: int = len(BOXMINI_JOINT_NAMES)
NUM_BODIES: int = len(BOXMINI_BODY_NAMES)
# floor_friction(1) + base_com(3) + encoder_bias(10)
# + action_delay(1) + servo_kp_torque_scale(10)
# + joint_damping_scale(10) + joint_frictionloss_scale(10) = 45
SIM_CTX_DIM: int = 1 + 3 + NUM_JOINTS + 1 + 3 * NUM_JOINTS

PROPRIO_NOISE_HALF_WIDTHS: dict[str, float] = {
    "projected_gravity": 0.05,
    "base_ang_vel": 0.20,
    "joint_pos": 0.01,
    "joint_vel": 0.50,
    "actions": 0.0,
}


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve target compute device (CUDA -> MPS -> CPU when None)."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class EnvConfig:
    """Configuration for ``BoxMiniSimEnv`` and ``GenCoordRepresentation``."""

    scene_xml: Path = DEFAULT_SCENE_XML
    motion_path: Path | Sequence[Path] = DEFAULT_MOTION_PATH
    device: str | None = None

    # Parallel simulation & timing
    num_envs: int = 512
    num_threads: int = 8
    sim_dt: float = 0.002
    decimation: int = 10  # step_dt = 0.02 s -> 50 Hz

    # Actuation & exploration
    action_scale: float = 0.5
    action_clamp: float = 4.0
    action_ema_alpha: float = 0.6  # 1st-order low-pass filter (1.0 = disabled)
    action_noise_std: float = 0.1
    add_action_noise: bool = True
    add_obs_noise: bool = True

    # Observation history & future reference window
    history_length: int = 10
    num_goal_frames: int = 10
    goal_frame_stride: int = 5  # 0.9 s lookahead at 50 Hz

    # Episode horizon & reset sampling
    max_episode_length_s: float = 10.0  # 500 steps at 50 Hz
    sampling_mode: Literal["uniform", "start", "return"] = "uniform"
    reset_xy_range: tuple[float, float] = (0.0, 0.0)

    # Reset-only state perturbation for push/balance recovery (keeps WM transitions physics-pure)
    enable_reset_perturbation: bool = False
    reset_perturb_prob: float = 0.5
    reset_tilt_rad: float = 0.08        # +-4.6 deg roll/pitch (gentle to avoid chatter on real gear backlash)
    reset_lin_vel_xy: float = 0.14      # +-0.14 m/s horizontal push
    reset_ang_vel_xy: float = 0.45      # +-0.45 rad/s angular push
    reset_joint_pos_rad: float = 0.04   # +-2.3 deg joint offset

    # BoxMini-scaled termination thresholds (matching WorldModelEnv._compute_term_prob)
    anchor_pos_threshold: float = 0.045
    anchor_ori_threshold: float = 0.75
    termination_softness: float = 0.05

    # BoxMini-scaled Gaussian tracking reward stds
    root_pos_std: float = 0.025
    root_ori_std: float = 0.35
    body_pos_std: float = 0.020
    foot_pos_std: float = 0.012
    joint_pos_std: float = 0.15
    joint_vel_std: float = 1.50
    body_ori_std: float = 0.35
    body_lin_vel_std: float = 0.25
    body_ang_vel_std: float = 2.50

    # Tracking reward & regularization weights (positive sum = 5.0 -> max 0.10 at dt = 0.02)
    rew_root_pos: float = 0.4
    rew_root_ori: float = 0.4
    rew_body_pos: float = 0.6
    rew_foot_pos: float = 1.1
    rew_joint_pos: float = 1.0
    rew_joint_vel: float = 0.4
    rew_body_ori: float = 0.5
    rew_body_lin_vel: float = 0.3
    rew_body_ang_vel: float = 0.3
    rew_action_rate: float = -0.30
    rew_action_acc: float = -0.20
    rew_joint_limit: float = -2.0
    soft_joint_pos_limit_factor: float = 0.98

    # Domain randomization (SimContext: 45 dims normalized to [-1, 1], aligned with real HD-1910 hardware)
    enable_dr: bool = True
    floor_friction_range: tuple[float, float] = (0.25, 1.25)
    base_com_dx_range: tuple[float, float] = (-0.008, 0.008)
    base_com_dy_range: tuple[float, float] = (-0.008, 0.008)
    base_com_dz_range: tuple[float, float] = (-0.008, 0.008)
    encoder_bias_range: tuple[float, float] = (-0.035, 0.035)  # +-2.0 deg

    # Action / communication transport delay (2 ms per substep; real HD-1910 closed-loop lag ~36-40 ms)
    action_delay_substeps_range: tuple[int, int] = (12, 20)  # 24..40 ms (1.2..2.0 steps)
    nominal_action_delay_substeps: int = 18  # 36 ms nominal when enable_dr=False

    # Servo & joint dynamics DR (covers P=24..32, D=0..6, battery voltage sag 6.5..8.4V, gear friction)
    # Feetech HD-1910: both kp and force_limit scale linearly with stall_torque = kt*Vin/R.
    servo_kp_scale_range: tuple[float, float] = (0.65, 1.15)
    joint_damping_scale_range: tuple[float, float] = (0.85, 2.00)
    joint_frictionloss_scale_range: tuple[float, float] = (0.50, 2.50)

    @property
    def step_dt(self) -> float:
        return self.sim_dt * self.decimation

    @property
    def max_episode_length(self) -> int:
        return int(round(self.max_episode_length_s / self.step_dt))

    @property
    def max_step_reward(self) -> float:
        pos_weights = (
            self.rew_root_pos
            + self.rew_root_ori
            + self.rew_body_pos
            + self.rew_foot_pos
            + self.rew_joint_pos
            + self.rew_joint_vel
            + self.rew_body_ori
            + self.rew_body_lin_vel
            + self.rew_body_ang_vel
        )
        return self.step_dt * pos_weights

    def dr_ranges(self) -> list[tuple[float, float]]:
        """Ordered per-column DR ranges matching SimContext (45 dims)."""
        delay_lo, delay_hi = self.action_delay_substeps_range
        return [
            self.floor_friction_range,
            self.base_com_dx_range,
            self.base_com_dy_range,
            self.base_com_dz_range,
            *([self.encoder_bias_range] * NUM_JOINTS),
            (float(delay_lo), float(delay_hi)),
            *([self.servo_kp_scale_range] * NUM_JOINTS),
            *([self.joint_damping_scale_range] * NUM_JOINTS),
            *([self.joint_frictionloss_scale_range] * NUM_JOINTS),
        ]
