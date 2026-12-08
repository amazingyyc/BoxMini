#!/usr/bin/env python3
"""50 Hz real-robot SuperMimic ONNX policy deployment for BoxMini V2 on Radxa ZERO 3W.

Zero PyTorch / MuJoCo dependency — requires only:
  - numpy, pyserial, smbus (or smbus2), onnxruntime

Safety features:
  - `--dry-run`: runs full 50 Hz IMU + servo read + ONNX inference with torque OFF,
    reporting exact loop latency before you ever power the legs.
  - 2.0 s slow ramp to CAD neutral stance (`2048`) before entering closed-loop control.
  - Automatic tilt E-stop (default > 45 deg roll/pitch -> immediate torque off).
  - Live non-blocking keyboard clip switching (`0`..`9` to select clip, `q` / Ctrl+C to stop).
  - Guaranteed torque-off cleanup on exit or error.

Usage (on Radxa ZERO 3W):
  # 1. Bench dry-run (torque OFF, verify 50 Hz timing & outputs):
  python3 ~/boxmini_real/scripts/deploy_policy.py --model-dir ~/boxmini_real/deploy --dry-run

  # 2. Live closed-loop (ALWAYS test suspended first, then standing on flat ground):
  python3 ~/boxmini_real/scripts/deploy_policy.py --model-dir ~/boxmini_real/deploy --clip stand_still
"""

from __future__ import annotations

import argparse
import math
import os
import select
import struct
import sys
import termios
import time
import tty
from pathlib import Path

import numpy as np
import serial

try:
    import onnxruntime as ort  # type: ignore[import-not-found]
except ImportError:
    print("缺少 onnxruntime，请先执行: pip3 install --break-system-packages onnxruntime", file=sys.stderr)
    raise SystemExit(1)

try:
    import smbus2 as smbus  # type: ignore[import-not-found]
except ImportError:
    try:
        import smbus  # type: ignore[import-not-found]
    except ImportError:
        print("缺少 smbus，请先执行: sudo apt install -y python3-smbus", file=sys.stderr)
        raise SystemExit(1)


# ==============================================================================
# 1. Pure-NumPy Quaternion / SO(3) Math (wxyz, exact parity with sim2real)
# ==============================================================================

TICKS_PER_RAD = 4096.0 / (2.0 * math.pi)
RAD_PER_TICK = (2.0 * math.pi) / 4096.0


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(n, 1e-12)


def quat_inv(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:4] = -out[..., 1:4]
    return out


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_to_rot6d(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternions (..., 4) to flattened first two rotation matrix columns (..., 6)."""
    q = quat_normalize(q)
    r, i, j, k = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    # Matches sim2real/src/math_utils.py:matrix_from_quat(...)[..., :2].flatten(-2, -1)
    return np.stack(
        [
            1.0 - 2.0 * (j * j + k * k),
            2.0 * (i * j - k * r),
            2.0 * (i * j + k * r),
            1.0 - 2.0 * (i * i + k * k),
            2.0 * (i * k - j * r),
            2.0 * (j * k + i * r),
        ],
        axis=-1,
    )


def quat_projected_gravity(q: np.ndarray) -> np.ndarray:
    """Compute R(q)^T @ [0, 0, -1] for unit wxyz quaternion (4,)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            2.0 * (w * y - x * z),
            -2.0 * (w * x + y * z),
            2.0 * (x * x + y * y) - 1.0,
        ],
        dtype=np.float32,
    )


def quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def yaw_to_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert unit wxyz quaternion (4,) to 3x3 rotation matrix."""
    q = quat_normalize(q)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def init_quat_from_accel(acc_body: np.ndarray) -> np.ndarray:
    """Initialize zero-yaw wxyz quaternion from body-frame specific force (+1g upward)."""
    ax, ay, az = float(acc_body[0]), float(acc_body[1]), float(acc_body[2])
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # Upward unit vector in body frame is u = a / |a|; gravity down is g = -u.
    # For R = Ry(pitch) Rx(roll): R^T [0, 0, 1] = [-sin(p), cos(p)*sin(r), cos(p)*cos(r)]
    ux, uy, uz = ax / norm, ay / norm, az / norm
    pitch = math.asin(max(-1.0, min(1.0, -ux)))
    roll = math.atan2(uy, uz)
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    q = np.array([cp * cr, cp * sr, sp * cr, -sp * sr], dtype=np.float64)
    return quat_normalize(q)


class MahonyFilter:
    """Lightweight 6-axis Mahony complementary filter outputting body->world wxyz quaternion."""

    def __init__(self, kp: float = 2.0, ki: float = 0.02) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.int_err = np.zeros(3, dtype=np.float64)
        self._initialized = False

    def reset_from_accel(self, acc_body: np.ndarray) -> None:
        self.q = init_quat_from_accel(acc_body)
        self.int_err.fill(0.0)
        self._initialized = True

    def update(self, gyro_body: np.ndarray, acc_body: np.ndarray, dt: float) -> np.ndarray:
        if not self._initialized:
            self.reset_from_accel(acc_body)
            return self.q

        gx, gy, gz = float(gyro_body[0]), float(gyro_body[1]), float(gyro_body[2])
        anorm = float(np.linalg.norm(acc_body))
        if 0.35 < anorm < 2.2:
            # Measured upward direction in body frame
            ax, ay, az = acc_body[0] / anorm, acc_body[1] / anorm, acc_body[2] / anorm
            # Estimated upward direction in body frame = R(q)^T [0, 0, 1] = -projected_gravity
            pg = quat_projected_gravity(self.q)
            vx, vy, vz = -float(pg[0]), -float(pg[1]), -float(pg[2])
            # Cross product error (measured x estimated)
            ex = ay * vz - az * vy
            ey = az * vx - ax * vz
            ez = ax * vy - ay * vx
            if self.ki > 0.0:
                self.int_err += np.array([ex, ey, ez]) * (self.ki * dt)
                gx += float(self.int_err[0])
                gy += float(self.int_err[1])
                gz += float(self.int_err[2])
            gx += self.kp * ex
            gy += self.kp * ey
            gz += self.kp * ez

        # Integrate body-frame angular velocity: dq/dt = 0.5 * q * [0, gx, gy, gz]
        w, x, y, z = self.q
        dq = 0.5 * np.array(
            [
                -x * gx - y * gy - z * gz,
                w * gx + y * gz - z * gy,
                w * gy - x * gz + z * gx,
                w * gz + x * gy - y * gx,
            ],
            dtype=np.float64,
        )
        self.q = quat_normalize(self.q + dq * dt)
        if self.q[0] < 0.0:
            self.q = -self.q
        return self.q


# ==============================================================================
# 2. Hardware Drivers: LSM6DS3TR-C IMU & Feetech HD-1910 Bus Servos
# ==============================================================================

REG_WHO_AM_I = 0x0F
REG_CTRL1_XL = 0x10
REG_CTRL2_G = 0x11
REG_CTRL3_C = 0x12
REG_OUTX_L_G = 0x22
ACC_G_PER_LSB = 0.244e-3  # +-8g full scale (prevents footstep impact clipping)
GYRO_RAD_PER_LSB = 35.0e-3 * (math.pi / 180.0)


class LSM6DS3Driver:
    def __init__(self, bus_num: int = 3, addr: int | None = None) -> None:
        self.bus = smbus.SMBus(bus_num)
        self.addr = self._detect_addr(addr)
        self.bus.write_byte_data(self.addr, REG_CTRL3_C, 0x44)
        self.bus.write_byte_data(self.addr, REG_CTRL1_XL, 0x5C)  # 208 Hz, +-8g
        self.bus.write_byte_data(self.addr, REG_CTRL2_G, 0x58)   # 208 Hz, +-1000 dps
        self.gyro_bias = np.zeros(3, dtype=np.float64)
        time.sleep(0.05)

    def _detect_addr(self, addr: int | None) -> int:
        for a in ([addr] if addr is not None else [0x6B, 0x6A]):
            try:
                if self.bus.read_byte_data(a, REG_WHO_AM_I) == 0x6A:
                    return a
            except OSError:
                continue
        raise RuntimeError("未在 I2C 总线上找到 LSM6DS3TR-C (0x6b / 0x6a)")

    def read_body(self) -> tuple[np.ndarray, np.ndarray]:
        raw = self.bus.read_i2c_block_data(self.addr, REG_OUTX_L_G, 12)
        gxc, gyc, gzc, axc, ayc, azc = struct.unpack("<6h", bytes(raw))
        # CAD mounting transform (real/README.md): chip rotated +90 deg around +Z
        gyro = np.array(
            [
                -gyc * GYRO_RAD_PER_LSB - self.gyro_bias[0],
                gxc * GYRO_RAD_PER_LSB - self.gyro_bias[1],
                gzc * GYRO_RAD_PER_LSB - self.gyro_bias[2],
            ],
            dtype=np.float64,
        )
        acc = np.array(
            [
                -ayc * ACC_G_PER_LSB,
                axc * ACC_G_PER_LSB,
                azc * ACC_G_PER_LSB,
            ],
            dtype=np.float64,
        )
        return gyro, acc

    def calibrate_gyro_bias(
        self, samples: int = 100, max_std: float = 0.04, max_attempts: int = 6
    ) -> np.ndarray:
        """Calibrate gyro zero-rate bias with stillness check so motion never corrupts bias."""
        self.gyro_bias.fill(0.0)
        best_std = float("inf")
        best_bias = np.zeros(3, dtype=np.float64)
        best_acc = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        for attempt in range(1, max_attempts + 1):
            gyros = np.empty((samples, 3), dtype=np.float64)
            accs = np.empty((samples, 3), dtype=np.float64)
            for i in range(samples):
                gyros[i], accs[i] = self.read_body()
                time.sleep(0.005)
            std_max = float(np.max(np.std(gyros, axis=0)))
            mean_g = np.mean(gyros, axis=0)
            mean_a = np.mean(accs, axis=0)
            if std_max < best_std:
                best_std, best_bias, best_acc = std_max, mean_g, mean_a
            if std_max <= max_std:
                self.gyro_bias = mean_g
                return mean_a
            print(
                f"[IMU] 标定时检测到晃动 (std={std_max:.3f} > {max_std:.2f} rad/s)，"
                f"请放稳勿碰 ({attempt}/{max_attempts})..."
            )
            time.sleep(0.3)

        self.gyro_bias = best_bias
        print(f"[IMU] 警告：使用最平稳一组样本 (std={best_std:.3f} rad/s)")
        return best_acc

    def close(self) -> None:
        self.bus.close()


class FeetechBus:
    """Fast 1 Mbps half-duplex Feetech HD-1910 driver with Sync Write."""

    REG_TORQUE_ENABLE = 40
    REG_GOAL_POS = 42
    REG_GOAL_TIME = 44
    REG_GOAL_SPEED = 46
    REG_PRESENT_POS = 56

    def __init__(self, port: str, baud: int = 1_000_000) -> None:
        self.ser = serial.Serial(port, baudrate=baud, timeout=0.0015)
        self.use_sync_read: bool = False

    @staticmethod
    def _checksum(data: list[int]) -> int:
        return (~sum(data)) & 0xFF

    @classmethod
    def _packet(cls, sid: int, inst: int, params: list[int] | None = None) -> bytes:
        params = params or []
        body = [sid, len(params) + 2, inst, *params]
        return bytes([0xFF, 0xFF, *body, cls._checksum(body)])

    def _read_resp(self, expected_id: int, expected_len: int, timeout: float = 0.006) -> list[int] | None:
        deadline = time.monotonic() + timeout
        want_total = 6 + expected_len
        buf = bytearray()
        while time.monotonic() < deadline:
            n = self.ser.in_waiting
            chunk = self.ser.read(n if n > 0 else 1)
            if chunk:
                buf.extend(chunk)
            while len(buf) >= 2 and not (buf[0] == 0xFF and buf[1] == 0xFF):
                buf.pop(0)
            if len(buf) >= want_total:
                pkt = list(buf[:want_total])
                if pkt[2] == expected_id and pkt[3] == expected_len + 2 and self._checksum(pkt[2:-1]) == pkt[-1]:
                    return pkt[5:-1]
                buf.pop(0)
        return None

    def ping(self, sid: int) -> bool:
        self.ser.reset_input_buffer()
        self.ser.write(self._packet(sid, 0x01))
        return self._read_resp(sid, 0, timeout=0.02) is not None

    def read_pos(self, sid: int) -> int | None:
        self.ser.reset_input_buffer()
        self.ser.write(self._packet(sid, 0x02, [self.REG_PRESENT_POS, 2]))
        params = self._read_resp(sid, 2, timeout=0.006)
        if params is None:
            return None
        raw = params[0] | (params[1] << 8)
        # HD-1910 uses bit-15 sign-magnitude (0x8000 | abs(val)) when position < 0
        return -(raw & 0x7FFF) if (raw & 0x8000) else raw

    def sync_read_positions(
        self, ids: list[int], fallback: np.ndarray, timeout: float = 0.008
    ) -> tuple[np.ndarray, int]:
        """Read Present_Position (2 bytes) from all ``ids`` in a single Feetech SYNC_READ (0x82)."""
        out = fallback.copy()
        id_to_idx = {sid: i for i, sid in enumerate(ids)}
        seen: set[int] = set()
        want_pkt_len = 8  # FF FF id len(4) err lo hi chk
        total_expected_bytes = want_pkt_len * len(ids)

        self.ser.reset_input_buffer()
        self.ser.write(self._packet(0xFE, 0x82, [self.REG_PRESENT_POS, 2, *ids]))

        deadline = time.monotonic() + timeout
        buf = bytearray()
        while len(seen) < len(ids) and time.monotonic() < deadline:
            n = self.ser.in_waiting
            rem_bytes = max(1, total_expected_bytes - len(seen) * want_pkt_len - len(buf))
            chunk = self.ser.read(n if n > 0 else min(rem_bytes, want_pkt_len))
            if chunk:
                buf.extend(chunk)
            while len(buf) >= want_pkt_len:
                if buf[0] != 0xFF or buf[1] != 0xFF:
                    del buf[0]
                    continue
                sid = buf[2]
                plen = buf[3]
                if plen == 4 and sid in id_to_idx:
                    pkt = list(buf[:want_pkt_len])
                    if self._checksum(pkt[2:-1]) == pkt[-1]:
                        raw = pkt[5] | (pkt[6] << 8)
                        out[id_to_idx[sid]] = -(raw & 0x7FFF) if (raw & 0x8000) else raw
                        seen.add(sid)
                        del buf[:want_pkt_len]
                        continue
                del buf[0]

        misses = len(ids) - len(seen)
        return out, misses

    def read_positions(self, ids: list[int], fallback: np.ndarray) -> tuple[np.ndarray, int]:
        if self.use_sync_read:
            return self.sync_read_positions(ids, fallback)
        out = fallback.copy()
        misses = 0
        for i, sid in enumerate(ids):
            val = self.read_pos(sid)
            if val is None:
                misses += 1
            else:
                out[i] = val
        return out, misses

    def sync_write_u8(self, ids: list[int], addr: int, values: list[int]) -> None:
        params = [addr, 1]
        for sid, val in zip(ids, values):
            params.extend([sid, val & 0xFF])
        self.ser.write(self._packet(0xFE, 0x83, params))

    def sync_write_u16(self, ids: list[int], addr: int, values: list[int] | np.ndarray) -> None:
        params = [addr, 2]
        for sid, val in zip(ids, values):
            v = int(val) & 0xFFFF
            params.extend([sid, v & 0xFF, (v >> 8) & 0xFF])
        self.ser.write(self._packet(0xFE, 0x83, params))

    def set_torque_all(self, ids: list[int], enable: bool) -> None:
        v = 1 if enable else 0
        self.sync_write_u8(ids, self.REG_TORQUE_ENABLE, [v] * len(ids))

    def set_speed_all(self, ids: list[int], speed: int) -> None:
        self.sync_write_u16(ids, self.REG_GOAL_SPEED, [speed] * len(ids))

    def set_time_all(self, ids: list[int], goal_time_ms: int) -> None:
        self.sync_write_u16(ids, self.REG_GOAL_TIME, [goal_time_ms] * len(ids))

    def write_goal_positions(self, ids: list[int], ticks: np.ndarray) -> None:
        self.sync_write_u16(ids, self.REG_GOAL_POS, np.clip(np.rint(ticks), 0, 4095).astype(np.int32))

    def close(self) -> None:
        self.ser.close()


# ==============================================================================
# 3. Non-blocking Terminal Key Reader
# ==============================================================================


class KeyReader:
    def __init__(self) -> None:
        self._fd = sys.stdin.fileno() if sys.stdin.isatty() else -1
        self._orig = None

    def __enter__(self) -> KeyReader:
        if self._fd >= 0:
            self._orig = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *_: object) -> None:
        if self._fd >= 0 and self._orig is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._orig)

    def poll(self) -> str | None:
        if self._fd < 0:
            return None
        r, _, _ = select.select([sys.stdin], [], [], 0.0)
        if r:
            return sys.stdin.read(1)
        return None


# ==============================================================================
# 4. Main 50 Hz Closed-Loop Policy Runner
# ==============================================================================


def compute_actor_goal(
    motion_time: int,
    clip_end: int,
    root_quat_aligned: np.ndarray,
    joint_pos_lib: np.ndarray,
    joint_vel_lib: np.ndarray,
    root_quat_lib: np.ndarray,
    num_goal_frames: int,
    goal_frame_stride: int,
) -> np.ndarray:
    offsets = np.arange(num_goal_frames, dtype=np.int32) * goal_frame_stride
    idx = np.minimum(motion_time + offsets, clip_end - 1)
    content = np.concatenate([joint_pos_lib[idx], joint_vel_lib[idx]], axis=-1).reshape(-1)
    r_inv = quat_inv(root_quat_aligned.astype(np.float64))[None, :]
    rel_q = quat_normalize(quat_mul(r_inv, root_quat_lib[idx].astype(np.float64)))
    rel_ori = quat_to_rot6d(rel_q).reshape(-1)
    return np.concatenate([content, rel_ori], axis=-1).astype(np.float32)[None, :]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="50 Hz ONNX policy deployment for BoxMini V2 on Radxa ZERO 3W."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing policy_motion.onnx and deploy_bundle.npz.",
    )
    parser.add_argument("--port", type=str, default="/dev/ttyS4", help="Servo serial port (default: /dev/ttyS4).")
    parser.add_argument("--baud", type=int, default=1_000_000, help="Servo baud rate (default: 1000000).")
    parser.add_argument("--i2c-bus", type=int, default=3, help="IMU I2C bus (default: 3).")
    parser.add_argument("--clip", type=str, default=None, help="Initial clip name (default: stand_still if present else clip 0).")
    parser.add_argument("--max-tilt-deg", type=float, default=45.0, help="Tilt E-stop threshold in degrees (default: 45).")
    parser.add_argument("--ramp-s", type=float, default=2.0, help="Smooth startup ramp duration to neutral stance (default: 2.0s).")
    parser.add_argument("--speed", type=int, default=1200, help="Servo goal speed in ticks/s during closed-loop (default: 1200; 0=max).")
    parser.add_argument("--ema", type=float, default=None, help="Override action EMA alpha (default: use value from deploy_bundle.npz).")
    parser.add_argument("--gyro-ema", type=float, default=1.0, help="Low-pass EMA alpha for policy base_ang_vel obs (default: 1.0=off; try 0.4 to damp 4Hz chatter).")
    parser.add_argument("--ort-threads", type=int, default=2, help="ONNXRuntime intra-op CPU threads (default: 2 for RK3566).")
    parser.add_argument("--no-sync-read", action="store_true", help="Disable Feetech SYNC_READ (0x82) and use sequential per-servo reads.")
    parser.add_argument("--no-live-yaw", action="store_true", help="Lock initial yaw instead of continuously aligning reference yaw to current heading.")
    parser.add_argument("--imu-pitch-offset", type=float, default=0.0, help="Fixed IMU mounting pitch offset in deg to subtract (default: 0.0).")
    parser.add_argument("--imu-roll-offset", type=float, default=-1.1, help="Fixed IMU mounting roll offset in deg to subtract (default: -1.1).")
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="CSV telemetry log path (default: <model_dir>/../logs/flight_<timestamp>.csv).",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable CSV flight telemetry logging.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full 50 Hz IMU + servo read + ONNX inference loop with torque OFF (zero motor motion).",
    )
    args = parser.parse_args()

    onnx_path = args.model_dir / "policy_motion.onnx"
    bundle_path = args.model_dir / "deploy_bundle.npz"
    if not onnx_path.is_file() or not bundle_path.is_file():
        print(f"未找到部署文件: {onnx_path} 或 {bundle_path}", file=sys.stderr)
        return 1

    # Load deploy bundle
    b = np.load(bundle_path, allow_pickle=False)
    fps = float(b["fps"].reshape(-1)[0])
    dt_target = 1.0 / fps
    history_length = int(b["history_length"].reshape(-1)[0])
    num_goal_frames = int(b["num_goal_frames"].reshape(-1)[0])
    goal_frame_stride = int(b["goal_frame_stride"].reshape(-1)[0])
    action_scale = float(b["action_scale"].reshape(-1)[0])
    action_clamp = float(b["action_clamp"].reshape(-1)[0])
    action_ema_alpha = (
        float(args.ema)
        if args.ema is not None
        else float(b["action_ema_alpha"].reshape(-1)[0])
    )

    q0 = b["default_joint_pos"].astype(np.float32)
    jlim = b["joint_limits"].astype(np.float32)
    jnt_lo, jnt_hi = jlim[:, 0], jlim[:, 1]
    servo_ids = [int(x) for x in b["servo_ids"].tolist()]
    ticks_sign = b["servo_ticks_sign"].astype(np.float32)
    home_ticks = b["servo_home_ticks"].astype(np.float32)

    clip_names = [str(x) for x in b["clip_names"].tolist()]
    motion_starts = b["motion_starts"].astype(np.int32)
    motion_ends = b["motion_ends"].astype(np.int32)
    joint_pos_lib = b["joint_pos"].astype(np.float32)
    joint_vel_lib = b["joint_vel"].astype(np.float32)
    root_quat_lib = b["root_quat_w"].astype(np.float32)

    # Select initial clip
    if args.clip is not None:
        if args.clip not in clip_names:
            print(f"动作 {args.clip!r} 不在模型中，可选: {clip_names}", file=sys.stderr)
            return 1
        clip_idx = clip_names.index(args.clip)
    elif "stand_still" in clip_names:
        clip_idx = clip_names.index("stand_still")
    else:
        clip_idx = 0

    # Load ONNXRuntime session with multi-threaded CPU execution & full graph optimizations
    ort_threads = max(1, min(int(args.ort_threads), os.cpu_count() or 4))
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = ort_threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    # Warm up ORT thread pool & caches (eliminates step-1 cold-start latency spike)
    _warm_in = {
        "obs_history": np.zeros((1, history_length, 36), dtype=np.float32),
        "actor_goal": np.zeros((1, num_goal_frames * 26), dtype=np.float32),
    }
    for _ in range(5):
        sess.run(None, _warm_in)
    print(
        f"[Model] ONNX 加载成功 (threads={ort_threads}) | "
        f"clips={clip_names} | ema={action_ema_alpha} scale={action_scale}"
    )

    # Init hardware
    imu = LSM6DS3Driver(bus_num=args.i2c_bus)
    bus = FeetechBus(args.port, baud=args.baud)

    try:
        missing = [sid for sid in servo_ids if not bus.ping(sid)]
        if missing:
            print(f"以下舵机未响应: {missing}，中止启动。", file=sys.stderr)
            return 1
        if not args.no_sync_read:
            _, sr_miss = bus.sync_read_positions(servo_ids, home_ticks, timeout=0.015)
            bus.use_sync_read = sr_miss == 0
        rd_mode = "Sync Read (0x82)" if bus.use_sync_read else "Sequential Read"
        print(f"[Hardware] 10 颗舵机全部在线 ({rd_mode})，IMU 在线 (±8g / 50Hz)。")

        bus.set_torque_all(servo_ids, enable=False)
        imu.gyro_bias = np.array([0.0256, -0.0142, -0.0111], dtype=np.float64)
        _, init_acc = imu.read_body()
        mahony = MahonyFilter(kp=2.0, ki=0.02)
        mahony.reset_from_accel(init_acc)

        # Read current joint positions
        ticks_now, misses = bus.read_positions(servo_ids, home_ticks)
        if misses > 0:
            print(f"警告：初始读取有 {misses} 颗舵机超时。", file=sys.stderr)
        q_cur = (ticks_now - home_ticks) * ticks_sign * RAD_PER_TICK

        def _q_to_ticks(q_rad: np.ndarray) -> np.ndarray:
            q_clipped = np.clip(q_rad, jnt_lo, jnt_hi)
            return home_ticks + ticks_sign * (q_clipped * TICKS_PER_RAD)

        # Smooth 2s ramp to neutral pose (skipped in --dry-run)
        if not args.dry_run:
            input("\n⚠️  确认机器人已架空或平放安全区域，按 Enter 开始 2 秒缓起回中并进入策略控制...")
            bus.set_speed_all(servo_ids, speed=300)
            bus.set_torque_all(servo_ids, enable=True)
            ramp_steps = max(1, int(round(args.ramp_s * fps)))
            q_start_target = joint_pos_lib[motion_starts[clip_idx]]
            for s in range(1, ramp_steps + 1):
                alpha_r = s / ramp_steps
                q_interp = (1.0 - alpha_r) * q_cur + alpha_r * q_start_target
                bus.write_goal_positions(servo_ids, _q_to_ticks(q_interp))
                time.sleep(dt_target)
            # Clear Goal_Time (reg 44..45, factory default 500 ms!) and set closed-loop speed
            bus.set_time_all(servo_ids, 0)
            bus.set_speed_all(servo_ids, speed=max(0, int(args.speed)))
            _, acc_post = imu.read_body()
            ticks_now, _ = bus.read_positions(servo_ids, ticks_now)
            q_cur = (ticks_now - home_ticks) * ticks_sign * RAD_PER_TICK
        else:
            acc_post = init_acc
            print("\n[DRY-RUN] 舵机保持卸力（Torque=0），仅实测 50 Hz 闭环读数与推理耗时。")

        # Apply fixed IMU mounting tilt compensation (no runtime re-leveling)
        p_off = math.radians(float(args.imu_pitch_offset))
        r_off = math.radians(float(args.imu_roll_offset))
        cr, sr = math.cos(0.5 * r_off), math.sin(0.5 * r_off)
        cp, sp = math.cos(0.5 * p_off), math.sin(0.5 * p_off)
        q_off = quat_normalize(np.array([cp * cr, cp * sr, sp * cr, -sp * sr], dtype=np.float64))
        r_mount = quat_to_matrix(q_off)
        if abs(args.imu_pitch_offset) > 1e-3 or abs(args.imu_roll_offset) > 1e-3:
            print(
                f"[IMU] 固定安装偏角补偿: pitch={args.imu_pitch_offset:+.1f}°, "
                f"roll={args.imu_roll_offset:+.1f}°"
            )

        # Seed Mahony filter with fixed mounting tilt compensation
        mahony.reset_from_accel(r_mount @ acc_post)

        # Print key bindings
        key_help = " | ".join(f"[{i}] {name}" for i, name in enumerate(clip_names[:10]))
        print(f"\n[Run] 起始动作: {clip_names[clip_idx]} | 切换: {key_help} | [q / Ctrl+C] 急停卸力\n")

        def _best_entry_frame(c_idx: int, q_now: np.ndarray) -> int:
            """Pick the frame in the first ~30 frames (1 cycle) closest to current joint angles."""
            s_i = int(motion_starts[c_idx])
            e_i = int(motion_ends[c_idx])
            search_end = min(e_i, s_i + 30)
            diffs = np.linalg.norm(joint_pos_lib[s_i:search_end] - q_now[None, :], axis=-1)
            return s_i + int(np.argmin(diffs))

        def _compute_yaw_offset(frame_idx: int, q_imu: np.ndarray) -> np.ndarray:
            ref_yaw = quat_yaw(root_quat_lib[frame_idx])
            cur_yaw = quat_yaw(q_imu)
            return yaw_to_quat(ref_yaw - cur_yaw)

        motion_time = _best_entry_frame(clip_idx, q_cur)
        clip_end = int(motion_ends[clip_idx])
        yaw_offset_q = _compute_yaw_offset(motion_time, mahony.q)

        # Initialize last_action & 10-frame obs_history (exact match to BoxMiniSimEnv.reset)
        last_action = np.clip(
            (joint_pos_lib[motion_time] - q0) / action_scale, -action_clamp, action_clamp
        ).astype(np.float32)
        q_prev = q_cur.copy()
        vj_est = np.zeros(len(servo_ids), dtype=np.float32)

        gyro_ema = max(0.05, min(1.0, float(args.gyro_ema)))
        gyro0_raw, _ = imu.read_body()
        gyro0 = r_mount @ gyro0_raw
        pg0 = quat_projected_gravity(mahony.q)
        yaw_offset_q = _compute_yaw_offset(motion_time, mahony.q)
        gyro_obs = gyro0.astype(np.float32)
        sensor0 = np.concatenate([pg0, gyro_obs, q_cur - q0, vj_est, last_action])
        obs_history = np.tile(sensor0[None, None, :], (1, history_length, 1)).astype(np.float32)

        step_count = 0
        t_start_run = time.perf_counter()
        t_prev = t_start_run
        lat_imu = lat_read = lat_ort = lat_write = lat_tot = 0.0
        miss_total = 0

        # Open CSV flight recorder (flushed periodically so crash/brownout keeps full pre-fall trace)
        log_fh = None
        log_path: Path | None = None
        if not args.no_log:
            if args.log is not None:
                log_path = args.log
            else:
                ts = time.strftime("%Y%m%d_%H%M%S")
                log_path = args.model_dir.resolve().parent / "logs" / f"flight_{ts}.csv"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = log_path.open("w", encoding="utf-8", buffering=1)
            jnames = [str(x) for x in b["joint_names"].tolist()]
            cols = [
                "step", "t_s", "dt_ms", "clip", "frame", "miss",
                "pitch_deg", "roll_deg",
                "gx", "gy", "gz", "ax", "ay", "az", "pgx", "pgy", "pgz",
                *[f"q_{n}_deg" for n in jnames],
                *[f"cmd_{n}_deg" for n in jnames],
                *[f"ref_{n}_deg" for n in jnames],
                *[f"vj_{n}" for n in jnames],
                "lat_imu_ms", "lat_rd_ms", "lat_ort_ms", "lat_wr_ms", "lat_tot_ms",
            ]
            log_fh.write(",".join(cols) + "\n")
            print(f"[Log] 50 Hz 飞行黑匣子日志 -> {log_path}")

        with KeyReader() as keys:
            while True:
                t0 = time.perf_counter()
                dt_real = max(0.005, min(0.05, t0 - t_prev))
                t_prev = t0

                # Check live keyboard commands
                ch = keys.poll()
                if ch is not None:
                    if ch in ("q", "Q"):
                        print("\n[Stop] 用户按 q 停止。")
                        break
                    if ch.isdigit():
                        new_idx = int(ch)
                        if 0 <= new_idx < len(clip_names):
                            clip_idx = new_idx
                            motion_time = _best_entry_frame(clip_idx, q_cur)
                            clip_end = int(motion_ends[clip_idx])
                            yaw_offset_q = _compute_yaw_offset(motion_time, mahony.q)
                            print(
                                f"\n[Switch] -> [{clip_idx}] {clip_names[clip_idx]} "
                                f"(phase f={motion_time - int(motion_starts[clip_idx])})"
                            )

                # 1. Read IMU synchronously (no GIL contention with ONNXRuntime)
                t_a = time.perf_counter()
                gyro_raw, acc_raw = imu.read_body()
                gyro_b = r_mount @ gyro_raw
                acc_b = r_mount @ acc_raw
                q_imu = mahony.update(gyro_b, acc_b, dt_real)
                pg = quat_projected_gravity(q_imu)
                t_b = time.perf_counter()

                # Tilt safety E-stop
                pitch_deg = math.degrees(math.atan2(float(pg[0]), -float(pg[2])))
                roll_deg = math.degrees(math.atan2(-float(pg[1]), -float(pg[2])))
                if not args.dry_run and (abs(pitch_deg) > args.max_tilt_deg or abs(roll_deg) > args.max_tilt_deg):
                    print(
                        f"\n[E-STOP] 倾角超限 (pitch={pitch_deg:+.1f}°, roll={roll_deg:+.1f}° > {args.max_tilt_deg}°) -> 立即卸力！"
                    )
                    break

                # 2. Read 10 servo positions & estimate joint velocities
                ticks_now, misses = bus.read_positions(servo_ids, ticks_now)
                miss_total += misses
                q_cur = ((ticks_now - home_ticks) * ticks_sign * RAD_PER_TICK).astype(np.float32)
                raw_vj = np.clip((q_cur - q_prev) / dt_real, -12.0, 12.0)
                vj_est = 0.7 * raw_vj + 0.3 * vj_est
                q_prev = q_cur.copy()
                t_c = time.perf_counter()

                # 3. Assemble sensor history + actor_goal and run ONNX inference
                gyro_obs = (
                    gyro_b.astype(np.float32)
                    if gyro_ema >= 1.0
                    else (gyro_ema * gyro_b.astype(np.float32) + (1.0 - gyro_ema) * gyro_obs)
                )
                sensor = np.concatenate(
                    [pg, gyro_obs, q_cur - q0, vj_est, last_action]
                ).astype(np.float32)
                if step_count > 0:
                    obs_history[:, :-1, :] = obs_history[:, 1:, :]
                    obs_history[:, -1, :] = sensor

                if not args.no_live_yaw:
                    yaw_offset_q = _compute_yaw_offset(motion_time, q_imu)
                q_aligned = quat_normalize(quat_mul(yaw_offset_q, q_imu))
                actor_goal = compute_actor_goal(
                    motion_time,
                    clip_end,
                    q_aligned,
                    joint_pos_lib,
                    joint_vel_lib,
                    root_quat_lib,
                    num_goal_frames,
                    goal_frame_stride,
                )
                raw_action = sess.run(None, {"obs_history": obs_history, "actor_goal": actor_goal})[0][0]
                t_d = time.perf_counter()

                # 4. Action clamp + EMA + soft limit clip + Sync Write
                clamped = np.clip(raw_action, -action_clamp, action_clamp)
                smooth_action = (
                    clamped
                    if action_ema_alpha >= 1.0
                    else action_ema_alpha * clamped + (1.0 - action_ema_alpha) * last_action
                ).astype(np.float32)
                q_cmd = np.clip(q0 + action_scale * smooth_action, jnt_lo, jnt_hi)
                if not args.dry_run:
                    bus.write_goal_positions(servo_ids, _q_to_ticks(q_cmd))
                last_action = smooth_action
                t_e = time.perf_counter()

                # Write 50 Hz telemetry row before advancing motion_time
                if log_fh is not None:
                    ref_q_deg = np.degrees(joint_pos_lib[motion_time])
                    q_cur_deg = np.degrees(q_cur)
                    q_cmd_deg = np.degrees(q_cmd)
                    row_vals = [
                        f"{step_count}",
                        f"{t0 - t_start_run:.4f}",
                        f"{dt_real * 1000.0:.2f}",
                        clip_names[clip_idx],
                        f"{motion_time - int(motion_starts[clip_idx])}",
                        f"{misses}",
                        f"{pitch_deg:.2f}",
                        f"{roll_deg:.2f}",
                        f"{gyro_b[0]:.4f}", f"{gyro_b[1]:.4f}", f"{gyro_b[2]:.4f}",
                        f"{acc_b[0]:.4f}", f"{acc_b[1]:.4f}", f"{acc_b[2]:.4f}",
                        f"{pg[0]:.4f}", f"{pg[1]:.4f}", f"{pg[2]:.4f}",
                        *[f"{v:.2f}" for v in q_cur_deg],
                        *[f"{v:.2f}" for v in q_cmd_deg],
                        *[f"{v:.2f}" for v in ref_q_deg],
                        *[f"{v:.3f}" for v in vj_est],
                        f"{(t_b - t_a) * 1000.0:.2f}",
                        f"{(t_c - t_b) * 1000.0:.2f}",
                        f"{(t_d - t_c) * 1000.0:.2f}",
                        f"{(t_e - t_d) * 1000.0:.2f}",
                        f"{(t_e - t0) * 1000.0:.2f}",
                    ]
                    log_fh.write(",".join(row_vals) + "\n")

                # Advance reference clock (loop seamlessly at clip end)
                motion_time += 1
                if motion_time >= clip_end:
                    motion_time = _best_entry_frame(clip_idx, q_cur)
                    yaw_offset_q = _compute_yaw_offset(motion_time, q_imu)

                # Accumulate timing stats
                lat_imu += (t_b - t_a) * 1000.0
                lat_read += (t_c - t_b) * 1000.0
                lat_ort += (t_d - t_c) * 1000.0
                lat_write += (t_e - t_d) * 1000.0
                lat_tot += (t_e - t0) * 1000.0
                step_count += 1

                if step_count % 25 == 0:
                    n = 25.0
                    sys.stdout.write(
                        f"\r[{clip_names[clip_idx]:<15s}] "
                        f"t={motion_time - int(motion_starts[clip_idx]):3d} | "
                        f"p={pitch_deg:+5.1f}° r={roll_deg:+5.1f}° | "
                        f"ms(imu={lat_imu/n:.1f} rd={lat_read/n:.1f} ort={lat_ort/n:.1f} wr={lat_write/n:.1f} tot={lat_tot/n:.1f}) "
                        f"miss={miss_total}   "
                    )
                    sys.stdout.flush()
                    lat_imu = lat_read = lat_ort = lat_write = lat_tot = 0.0

                # Sleep remainder of 20 ms control period
                rem = dt_target - (time.perf_counter() - t0)
                if rem > 0.0:
                    time.sleep(rem)
    except KeyboardInterrupt:
        print("\n[Stop] 收到 Ctrl+C，正在卸力...")
    finally:
        # Send torque-off twice to guarantee all servos release even on busy bus
        for _ in range(2):
            try:
                bus.set_torque_all(servo_ids, enable=False)
                time.sleep(0.02)
            except Exception:
                pass
        if "log_fh" in locals() and log_fh is not None:
            try:
                log_fh.flush()
                log_fh.close()
                print(f"[Log] 黑匣子已保存: {log_path}")
            except Exception:
                pass
        bus.close()
        imu.close()
        print("[Safe] 所有舵机已卸力（Torque=0）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
