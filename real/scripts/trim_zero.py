#!/usr/bin/env python3
"""Live powered zero-point trim & calibration tool for BoxMini V2.

Keeps all 10 servos holding the current 2048 standing pose on the table while
streaming live IMU pitch/roll so you can nudge individual joints (or symmetric
left/right pairs) until the robot stands perfectly level, then save the pose
permanently as the new 2048 (Homing_Offset in EEPROM).

Controls:
  0..9      Select joint (0-4: left leg, 5-9: right leg)
  a / d     Nudge selected joint -step / +step (or Left/Right arrows, - / +)
  w / x     Step size cycle: 0.5 deg -> 1.0 deg -> 2.0 deg
  m         Toggle symmetric L+R pair mode (great for level roll/pitch trim)
  r         Reset all temporary trims back to 0 deg
  s         Save current trimmed pose as permanent 2048 in EEPROM
  q / ^C    Disable torque and exit

Usage (on Radxa ZERO 3W):
  python3 ~/boxmini_real/scripts/trim_zero.py
"""

from __future__ import annotations

import argparse
import math
import select
import struct
import sys
import termios
import time
import tty

import serial

try:
    import smbus2 as smbus  # type: ignore[import-not-found]
except ImportError:
    try:
        import smbus  # type: ignore[import-not-found]
    except ImportError:
        print("缺少 smbus 模块，请先执行: sudo apt install -y python3-smbus", file=sys.stderr)
        raise SystemExit(1)

# (index, servo_id, name, ticks_sign, lo_deg, hi_deg, pair_idx)
JOINTS: tuple[tuple[int, int, str, int, float, float, int], ...] = (
    (0, 1, "l_hip_yaw",   +1, -60.0,  60.0, 5),
    (1, 3, "l_hip_roll",  -1, -39.0,  25.0, 6),
    (2, 5, "l_hip_pitch", -1, -90.0,  90.0, 7),
    (3, 7, "l_knee",      +1, -72.0, 100.0, 8),
    (4, 9, "l_ankle",     -1, -95.0,  80.0, 9),
    (5, 2, "r_hip_yaw",   +1, -60.0,  60.0, 0),
    (6, 4, "r_hip_roll",  -1, -25.0,  39.0, 1),
    (7, 6, "r_hip_pitch", +1, -90.0,  90.0, 2),
    (8, 8, "r_knee",      -1, -72.0, 100.0, 3),
    (9, 10, "r_ankle",    +1, -95.0,  80.0, 4),
)

REG_HOMING_OFFSET = 31
REG_TORQUE_ENABLE = 40
REG_GOAL_POS = 42
REG_GOAL_TIME = 44
REG_GOAL_SPEED = 46
REG_EEPROM_LOCK = 55
REG_PRESENT_POS = 56

HOME_TICKS = 2048
TICKS_PER_DEG = 4096.0 / 360.0

# IMU registers (LSM6DS3TR-C)
REG_WHO_AM_I = 0x0F
REG_CTRL1_XL = 0x10
REG_CTRL2_G = 0x11
REG_CTRL3_C = 0x12
REG_OUTX_L_XL = 0x28
ACC_G_PER_LSB = 0.122e-3


# ---------------------------------------------------------------------------
# Servo Bus Helpers
# ---------------------------------------------------------------------------


def checksum(data: list[int]) -> int:
    return (~sum(data)) & 0xFF


def packet(sid: int, inst: int, params: list[int] | None = None) -> bytes:
    params = params or []
    body = [sid, len(params) + 2, inst, *params]
    return bytes([0xFF, 0xFF, *body, checksum(body)])


def read_resp(ser: serial.Serial, expected_id: int, timeout: float = 0.025) -> tuple[int, list[int]] | None:
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            buf.extend(chunk)
        while len(buf) >= 2 and not (buf[0] == 0xFF and buf[1] == 0xFF):
            buf.pop(0)
        if len(buf) >= 6:
            total = 4 + buf[3]
            if len(buf) >= total:
                pkt = list(buf[:total])
                if pkt[2] == expected_id and checksum(pkt[2:-1]) == pkt[-1]:
                    return pkt[4], pkt[5:-1]
                buf.pop(0)
    return None


def ping(ser: serial.Serial, sid: int) -> bool:
    ser.reset_input_buffer()
    ser.write(packet(sid, 0x01))
    return read_resp(ser, sid) is not None


def read_regs(ser: serial.Serial, sid: int, addr: int, count: int) -> list[int] | None:
    ser.reset_input_buffer()
    ser.write(packet(sid, 0x02, [addr, count]))
    res = read_resp(ser, sid)
    if res is None or len(res[1]) != count:
        return None
    return res[1]


def write_regs(ser: serial.Serial, sid: int, addr: int, values: list[int]) -> bool:
    ser.reset_input_buffer()
    ser.write(packet(sid, 0x03, [addr, *values]))
    res = read_resp(ser, sid)
    return res is not None and res[0] == 0


def sync_write_u8(ser: serial.Serial, ids: list[int], addr: int, vals: list[int]) -> None:
    params = [addr, 1]
    for sid, v in zip(ids, vals):
        params.extend([sid, v & 0xFF])
    ser.write(packet(0xFE, 0x83, params))


def sync_write_u16(ser: serial.Serial, ids: list[int], addr: int, vals: list[int]) -> None:
    params = [addr, 2]
    for sid, v in zip(ids, vals):
        v16 = int(v) & 0xFFFF
        params.extend([sid, v16 & 0xFF, (v16 >> 8) & 0xFF])
    ser.write(packet(0xFE, 0x83, params))


def _wrap_signed(delta: int) -> int:
    d = ((delta + 2048) % 4096) - 2048
    return max(-2047, min(2047, d))


def decode_offset(lo: int, hi: int) -> int:
    """Decode 16-bit Homing_Offset (int16 two's complement / STS sign-mag)."""
    raw = lo | (hi << 8)
    if raw >= 0xF000:
        return raw - 0x10000
    if raw >= 0x8000:
        return -(raw & 0x7FFF)
    if raw >= 0x0800:
        return -(raw & 0x07FF)
    return raw


def encode_int16_offset(val: int) -> list[int]:
    """Encode signed offset (-2047..+2047) as 16-bit little-endian two's complement (HD-1910)."""
    val = max(-2047, min(2047, int(val)))
    raw = val & 0xFFFF
    return [raw & 0xFF, (raw >> 8) & 0xFF]


def write_new_offset(ser: serial.Serial, sid: int, new_offset: int) -> bool:
    """Unlock EEPROM, write new Homing_Offset (reg 31), and re-lock EEPROM."""
    if not write_regs(ser, sid, REG_EEPROM_LOCK, [0]):
        return False
    time.sleep(0.015)
    try:
        ok = write_regs(ser, sid, REG_HOMING_OFFSET, encode_int16_offset(new_offset))
        time.sleep(0.025)
        return ok
    finally:
        write_regs(ser, sid, REG_EEPROM_LOCK, [1])
        time.sleep(0.015)


# ---------------------------------------------------------------------------
# IMU Tilt Reader (matches real/README.md +90 deg Z mounting)
# ---------------------------------------------------------------------------


class TiltIMU:
    def __init__(self, bus_num: int = 3) -> None:
        self.bus = smbus.SMBus(bus_num)
        self.addr = self._detect()
        self.bus.write_byte_data(self.addr, REG_CTRL3_C, 0x44)
        self.bus.write_byte_data(self.addr, REG_CTRL1_XL, 0x58)
        self.bus.write_byte_data(self.addr, REG_CTRL2_G, 0x58)
        time.sleep(0.04)

    def _detect(self) -> int:
        for a in (0x6B, 0x6A):
            try:
                if self.bus.read_byte_data(a, REG_WHO_AM_I) == 0x6A:
                    return a
            except OSError:
                continue
        raise RuntimeError("未找到 LSM6DS3TR-C IMU (0x6b / 0x6a)")

    def read_pitch_roll_deg(self, samples: int = 5) -> tuple[float, float]:
        ax_s = ay_s = az_s = 0.0
        for _ in range(samples):
            raw = self.bus.read_i2c_block_data(self.addr, REG_OUTX_L_XL, 6)
            axc, ayc, azc = struct.unpack("<3h", bytes(raw))
            ax_s += -ayc * ACC_G_PER_LSB
            ay_s += axc * ACC_G_PER_LSB
            az_s += azc * ACC_G_PER_LSB
        ax, ay, az = ax_s / samples, ay_s / samples, az_s / samples
        norm = math.sqrt(ax * ax + ay * ay + az * az)
        if norm < 1e-6:
            return 0.0, 0.0
        # projected_gravity = -acc / |acc|
        pgx, pgy, pgz = -ax / norm, -ay / norm, -az / norm
        pitch = math.degrees(math.atan2(pgx, -pgz))
        roll = math.degrees(math.atan2(-pgy, -pgz))
        return pitch, roll

    def close(self) -> None:
        self.bus.close()


# ---------------------------------------------------------------------------
# Terminal UI & Interactive Loop
# ---------------------------------------------------------------------------


def read_key(timeout: float = 0.15) -> str | None:
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    if not r:
        return None
    ch = sys.stdin.read(1)
    if ch == "\x1b":
        # Parse arrow escape sequence
        r2, _, _ = select.select([sys.stdin], [], [], 0.02)
        if r2:
            c2 = sys.stdin.read(1)
            r3, _, _ = select.select([sys.stdin], [], [], 0.02)
            if c2 == "[" and r3:
                c3 = sys.stdin.read(1)
                if c3 == "C":
                    return "RIGHT"
                if c3 == "D":
                    return "LEFT"
                if c3 == "A":
                    return "UP"
                if c3 == "B":
                    return "DOWN"
        return "ESC"
    return ch


def render_screen(
    trims_deg: list[float],
    sel: int,
    step_deg: float,
    pair_mode: bool,
    pitch: float,
    roll: float,
    status_msg: str,
) -> None:
    sys.stdout.write("\x1b[2J\x1b[H")
    p_ok = "OK" if abs(pitch) <= 1.5 else ("偏前" if pitch > 0 else "偏后")
    r_ok = "OK" if abs(roll) <= 1.5 else ("偏右" if roll > 0 else "偏左")
    print("=== BoxMini V2 带电微调归零工具 ===")
    print(
        f"实时 IMU: pitch={pitch:+5.1f}° ({p_ok}) | roll={roll:+5.1f}° ({r_ok})  "
        f"[目标: 两者均在 ±1.5° 内]"
    )
    print(
        f"步进: {step_deg:.1f}° [w切换] | 联动模式: {'开(左右同步)' if pair_mode else '关(单关节)'} [m切换]"
    )
    print("-" * 62)
    print(f"{'键':<2} {'ID':>2} {'关节':<11} {'微调(°)':>8} {'目标刻度':>8}   {'键':<2} {'ID':>2} {'关节':<11} {'微调(°)':>8} {'目标刻度':>8}")
    print("-" * 62)
    for row in range(5):
        li, lsid, lname, lsign, _, _, _ = JOINTS[row]
        ri, rsid, rname, rsign, _, _, _ = JOINTS[row + 5]
        lt = HOME_TICKS + lsign * round(trims_deg[li] * TICKS_PER_DEG)
        rt = HOME_TICKS + rsign * round(trims_deg[ri] * TICKS_PER_DEG)
        lm = ">" if (sel == li or (pair_mode and JOINTS[sel][6] == li)) else " "
        rm = ">" if (sel == ri or (pair_mode and JOINTS[sel][6] == ri)) else " "
        print(
            f"{lm}{li} {lsid:2d} {lname:<11s} {trims_deg[li]:+7.1f}° {lt:5d}   "
            f"{rm}{ri} {rsid:2d} {rname:<11s} {trims_deg[ri]:+7.1f}° {rt:5d}"
        )
    print("-" * 62)
    print("快捷键: [0-9]选关节 | [a/d 或 ←/→]减/加角度 | [w]改步进 | [m]左右联动")
    print("        [r]重置微调 | [s]保存当前姿态为新2048 | [q / Ctrl+C]卸力退出")
    if status_msg:
        print(f"\n状态: {status_msg}")
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description="Live powered trim & zero-calibration for BoxMini V2.")
    parser.add_argument("--port", default="/dev/ttyS4", help="Servo serial port (default: /dev/ttyS4).")
    parser.add_argument("--baud", type=int, default=1_000_000, help="Baud rate (default: 1000000).")
    parser.add_argument("--i2c-bus", type=int, default=3, help="IMU I2C bus (default: 3).")
    parser.add_argument("--speed", type=int, default=350, help="Servo move speed in ticks/s (default: 350).")
    args = parser.parse_args()

    ids = [j[1] for j in JOINTS]
    imu = TiltIMU(bus_num=args.i2c_bus)
    ser = serial.Serial(args.port, baudrate=args.baud, timeout=0.01)

    trims_deg = [0.0] * len(JOINTS)
    sel = 1  # start on l_hip_roll (most commonly trimmed for roll)
    steps = [0.5, 1.0, 2.0]
    step_i = 1
    pair_mode = True
    status_msg = "已保持当前 2048 站立，按 0-9 选关节、a/d 微调至 pitch/roll 接近 0° 后按 s 保存。"

    def _apply_targets() -> None:
        goals = [
            max(0, min(4095, HOME_TICKS + j[3] * round(trims_deg[j[0]] * TICKS_PER_DEG)))
            for j in JOINTS
        ]
        sync_write_u16(ser, ids, REG_GOAL_POS, goals)

    fd = sys.stdin.fileno()
    orig_term = termios.tcgetattr(fd) if sys.stdin.isatty() else None
    try:
        missing = [sid for sid in ids if not ping(ser, sid)]
        if missing:
            print(f"以下舵机未响应: {missing}，中止启动。", file=sys.stderr)
            return 1

        # Hold current 2048 standing pose gently
        sync_write_u16(ser, ids, REG_GOAL_TIME, [0] * len(ids))
        sync_write_u16(ser, ids, REG_GOAL_SPEED, [args.speed] * len(ids))
        sync_write_u8(ser, ids, REG_TORQUE_ENABLE, [1] * len(ids))
        _apply_targets()
        time.sleep(0.8)

        if orig_term is not None:
            tty.setcbreak(fd)

        while True:
            pitch, roll = imu.read_pitch_roll_deg(samples=5)
            render_screen(trims_deg, sel, steps[step_i], pair_mode, pitch, roll, status_msg)

            key = read_key(timeout=0.18)
            if key is None:
                continue
            if key in ("q", "Q"):
                break
            elif key in "0123456789" and len(key) == 1:
                sel = int(key)
                status_msg = f"已选中 [{sel}] ID={JOINTS[sel][1]} {JOINTS[sel][2]}"
            elif key == "UP":
                sel = (sel - 1) % 10
            elif key == "DOWN":
                sel = (sel + 1) % 10
            elif key in ("w", "W"):
                step_i = (step_i + 1) % len(steps)
                status_msg = f"步进已切换为 {steps[step_i]:.1f}°"
            elif key in ("m", "M"):
                pair_mode = not pair_mode
                status_msg = f"左右联动已{'开启' if pair_mode else '关闭'}"
            elif key in ("r", "R"):
                trims_deg = [0.0] * len(JOINTS)
                _apply_targets()
                status_msg = "已重置全部微调回 0°（当前 2048）"
            elif key in ("a", "A", "-", "_", "LEFT", "d", "D", "+", "=", "RIGHT"):
                delta = -steps[step_i] if key in ("a", "A", "-", "_", "LEFT") else +steps[step_i]
                targets_idx = [sel]
                if pair_mode:
                    targets_idx.append(JOINTS[sel][6])
                for idx in targets_idx:
                    lo, hi = JOINTS[idx][4], JOINTS[idx][5]
                    trims_deg[idx] = max(lo + 2.0, min(hi - 2.0, trims_deg[idx] + delta))
                _apply_targets()
                names = "+".join(JOINTS[i][2] for i in targets_idx)
                status_msg = f"{names} 调整 {delta:+.1f}°"
            elif key in ("s", "S"):
                # Temporarily restore cooked terminal for safe confirmation
                if orig_term is not None:
                    termios.tcsetattr(fd, termios.TCSADRAIN, orig_term)
                print(
                    f"\n当前实时 IMU: pitch={pitch:+.1f}°, roll={roll:+.1f}°\n"
                    "⚠️  写入新零位需要短暂卸力约 1 秒，请【双手轻扶机身保持当前姿势不动】！"
                )
                ans = input("确认将当前姿态永久写入 10 颗舵机作为新中位 2048？[y/N]: ").strip().lower()
                if ans in ("y", "yes"):
                    # 1. Read exact positions & current offsets WHILE TORQUE IS STILL ON (no sag!)
                    plan: list[tuple[int, int]] = []
                    read_failed: list[int] = []
                    for j in JOINTS:
                        sid = j[1]
                        pb = read_regs(ser, sid, REG_PRESENT_POS, 2)
                        ob = read_regs(ser, sid, REG_HOMING_OFFSET, 2)
                        if pb is None or ob is None:
                            read_failed.append(sid)
                        else:
                            pos_now = pb[0] | (pb[1] << 8)
                            off_now = decode_offset(ob[0], ob[1])
                            new_off = _wrap_signed(off_now + (pos_now - HOME_TICKS))
                            plan.append((sid, new_off))

                    if read_failed:
                        status_msg = f"读取失败 {read_failed}，未写入任何寄存器，请重试。"
                    else:
                        # 2. Brief torque-off -> write precomputed Homing_Offset -> re-enable at 2048
                        sync_write_u8(ser, ids, REG_TORQUE_ENABLE, [0] * len(ids))
                        time.sleep(0.03)
                        failed: list[int] = []
                        for sid, new_off in plan:
                            if not write_new_offset(ser, sid, new_off):
                                failed.append(sid)
                        trims_deg = [0.0] * len(JOINTS)
                        sync_write_u16(ser, ids, REG_GOAL_TIME, [0] * len(ids))
                        sync_write_u16(ser, ids, REG_GOAL_SPEED, [args.speed] * len(ids))
                        sync_write_u8(ser, ids, REG_TORQUE_ENABLE, [1] * len(ids))
                        _apply_targets()
                        time.sleep(0.5)
                        if failed:
                            status_msg = f"警告：以下舵机写入失败 {failed}，请重试！"
                        else:
                            status_msg = "新零位 2048 已全部写入 EEPROM！当前已重新使能保持。"
                else:
                    status_msg = "已取消保存，继续微调。"
                if orig_term is not None:
                    tty.setcbreak(fd)
    except KeyboardInterrupt:
        pass
    finally:
        if orig_term is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, orig_term)
        for _ in range(2):
            try:
                sync_write_u8(ser, ids, REG_TORQUE_ENABLE, [0] * len(ids))
                time.sleep(0.02)
            except Exception:
                pass
        ser.close()
        imu.close()
        print("\n所有舵机已卸力退出。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
