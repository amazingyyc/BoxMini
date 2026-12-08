#!/usr/bin/env python3
"""Zero-position calibration (Homing_Offset -> 2048) for BoxMini 10-DoF Feetech HD-1910 servos.

Workflow:
  1. Verify all 10 servos (IDs 1..10) are online.
  2. Disable torque on all servos so you can pose BoxMini into the CAD neutral stance
     (boxmini_v2.FCStd: level trunk, flat parallel feet, ~120 deg knee angle, hip height ~131 mm).
  3. After confirmation, unlock EEPROM, trigger Feetech midpoint calibration (reg 40 = 128)
     so the current physical pose is permanently saved as 2048, then lock EEPROM.
  4. Re-read all 10 positions and verify each reads 2048 +- 3 ticks.

Usage (on Radxa ZERO 3W):
  python3 ~/boxmini_real/scripts/calibrate_zero.py
  python3 ~/boxmini_real/scripts/calibrate_zero.py --dry-run
  python3 ~/boxmini_real/scripts/calibrate_zero.py --ids 3 4
  python3 ~/boxmini_real/scripts/calibrate_zero.py --reset-offset
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import struct
import sys
import time

import serial

ORDERED_SERVOS: tuple[tuple[int, str], ...] = (
    (1, "l_hip_yaw"),
    (3, "l_hip_roll"),
    (5, "l_hip_pitch"),
    (7, "l_knee"),
    (9, "l_ankle"),
    (2, "r_hip_yaw"),
    (4, "r_hip_roll"),
    (6, "r_hip_pitch"),
    (8, "r_knee"),
    (10, "r_ankle"),
)
JOINT_MAP: dict[int, str] = dict(ORDERED_SERVOS)
TICKS_SIGN: dict[int, int] = {
    1: +1,
    3: -1,
    5: -1,
    7: +1,
    9: -1,
    2: +1,
    4: -1,
    6: +1,
    8: -1,
    10: +1,
}

# Reference joint angles (deg) in sim/v2/boxmini.xml for each calibration pose:
# - cad    : default CAD neutral bend stance (all 0 deg)
# - seated : sitting on table, trunk upright (pitch=0, roll=0), legs straight 180 deg forward, feet 90 deg to shanks
# - straight: standing with straight 180 deg vertical legs, feet flat 90 deg to shanks
POSE_REF_DEG: dict[str, dict[int, float]] = {
    "cad": {sid: 0.0 for sid, _ in ORDERED_SERVOS},
    "seated": {
        1: 0.0, 3: 0.0, 5: -128.60, 7: +60.00, 9: -21.40,
        2: 0.0, 4: 0.0, 6: -128.60, 8: +60.00, 10: -21.40,
    },
    "straight": {
        1: 0.0, 3: 0.0, 5: -38.60, 7: +60.00, 9: -21.40,
        2: 0.0, 4: 0.0, 6: -38.60, 8: +60.00, 10: -21.40,
    },
}

# Feetech STS / HD-1910 registers
REG_HOMING_OFFSET = 31  # 2 bytes (EEPROM, sign-magnitude bit 11)
REG_TORQUE_ENABLE = 40  # 0=off, 1=on, 128=calibrate current pos as 2048
REG_GOAL_POS = 42       # 2 bytes
REG_GOAL_SPEED = 46     # 2 bytes
REG_EEPROM_LOCK = 55    # 0=unlock, 1=lock
REG_PRESENT_POS = 56    # 2 bytes

HOME_TICKS = 2048
TICKS_PER_DEG = 4096.0 / 360.0


def checksum(data: list[int]) -> int:
    return (~sum(data)) & 0xFF


def build_packet(servo_id: int, inst: int, params: list[int] | None = None) -> bytes:
    params = params or []
    length = len(params) + 2
    body = [servo_id, length, inst, *params]
    return bytes([0xFF, 0xFF, *body, checksum(body)])


def read_response(
    ser: serial.Serial, expected_id: int, timeout: float = 0.03
) -> tuple[int, list[int]] | None:
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            buf.extend(chunk)
        while len(buf) >= 2 and not (buf[0] == 0xFF and buf[1] == 0xFF):
            buf.pop(0)
        if len(buf) >= 6:
            pkt_id = buf[2]
            length = buf[3]
            total_len = 4 + length
            if len(buf) >= total_len:
                pkt = list(buf[:total_len])
                if pkt_id == expected_id and checksum(pkt[2:-1]) == pkt[-1]:
                    return pkt[4], pkt[5:-1]
                buf.pop(0)
    return None


def ping(ser: serial.Serial, servo_id: int) -> int | None:
    ser.reset_input_buffer()
    ser.write(build_packet(servo_id, 0x01))
    res = read_response(ser, servo_id)
    return res[0] if res is not None else None


def read_regs(
    ser: serial.Serial, servo_id: int, addr: int, count: int
) -> list[int] | None:
    ser.reset_input_buffer()
    ser.write(build_packet(servo_id, 0x02, [addr, count]))
    res = read_response(ser, servo_id)
    if res is None or len(res[1]) != count:
        return None
    return res[1]


def write_regs(
    ser: serial.Serial, servo_id: int, addr: int, values: list[int]
) -> bool:
    ser.reset_input_buffer()
    ser.write(build_packet(servo_id, 0x03, [addr, *values]))
    res = read_response(ser, servo_id)
    return res is not None and res[0] == 0


def decode_sign_mag15(lo: int, hi: int) -> int:
    """Decode HD-1910 16-bit sign-magnitude integer (bit 15 = sign, bits 0..14 = magnitude)."""
    raw = lo | (hi << 8)
    mag = raw & 0x7FFF
    return -mag if (raw & 0x8000) else mag


def encode_sign_mag15(val: int) -> list[int]:
    """Encode signed integer (-2047..+2047) into HD-1910 bit-15 sign-magnitude (2 bytes LE)."""
    val = max(-2047, min(2047, int(val)))
    raw = (abs(val) & 0x7FFF) | (0x8000 if val < 0 else 0)
    return [raw & 0xFF, (raw >> 8) & 0xFF]


def read_pos_and_offset(ser: serial.Serial, sid: int) -> tuple[int | None, int | None]:
    pos_b = read_regs(ser, sid, REG_PRESENT_POS, 2)
    off_b = read_regs(ser, sid, REG_HOMING_OFFSET, 2)
    pos = decode_sign_mag15(pos_b[0], pos_b[1]) if pos_b else None
    off = decode_sign_mag15(off_b[0], off_b[1]) if off_b else None
    return pos, off


def set_torque(ser: serial.Serial, ids: list[int], enable: bool) -> None:
    val = 1 if enable else 0
    for sid in ids:
        write_regs(ser, sid, REG_TORQUE_ENABLE, [val])


def _wrap_signed(delta: int) -> int:
    """Wrap tick difference into [-2047, +2047]."""
    d = ((delta + 2048) % 4096) - 2048
    return max(-2047, min(2047, d))


def write_and_strict_verify(
    ser: serial.Serial, sid: int, target_ticks: int, expected_new_off: int
) -> tuple[bool, int | None, str]:
    """Write Homing_Offset for ONE servo and strictly verify Present_Position == target_ticks (+-8).

    Strict (non-modulo!) check guarantees the servo is on the exact same turn as 2048
    and can NEVER spin 360 deg. Restores original EEPROM bytes on any mismatch.
    """
    orig_b = read_regs(ser, sid, REG_HOMING_OFFSET, 2)
    if orig_b is None:
        return False, None, "无法读取原 Offset"

    # Try exact non-wrapped offset first; if out of [-2047, 2047], also test +-4096
    # in case the encoder wraps cleanly into [0, 4095] on this servo.
    candidates: list[int] = []
    for c in (expected_new_off, expected_new_off - 4096, expected_new_off + 4096):
        if -2047 <= c <= 2047 and c not in candidates:
            candidates.append(c)
    if not candidates:
        return False, None, f"所需偏移 {expected_new_off:+d} 超出 [-2047, +2047]"

    if not write_regs(ser, sid, REG_EEPROM_LOCK, [0]):
        return False, None, "解锁 EEPROM 失败"
    time.sleep(0.015)

    last_pos: int | None = None
    try:
        for cand in candidates:
            enc = encode_sign_mag15(cand)
            if not write_regs(ser, sid, REG_HOMING_OFFSET, enc):
                continue
            time.sleep(0.035)
            pos_after, _ = read_pos_and_offset(ser, sid)
            last_pos = pos_after
            # STRICT linear check (NO % 4096): rejects any +-4096 multi-turn wrap immediately!
            if pos_after is not None and abs(pos_after - target_ticks) <= 8:
                return True, pos_after, f"OK (Offset={cand:+d}, 读数={pos_after})"

        # Restore original EEPROM bytes immediately on failure
        write_regs(ser, sid, REG_HOMING_OFFSET, orig_b)
        time.sleep(0.025)
        return (
            False,
            last_pos,
            f"回读={last_pos} != 目标={target_ticks}（已跨圈/超范围，已自动恢复原值）",
        )
    finally:
        write_regs(ser, sid, REG_EEPROM_LOCK, [1])
        time.sleep(0.015)


def calibrate_midpoint(ser: serial.Serial, sid: int) -> bool:
    pos, off = read_pos_and_offset(ser, sid)
    if pos is None or off is None:
        return False
    ok, _, _ = write_and_strict_verify(ser, sid, HOME_TICKS, off + (pos - HOME_TICKS))
    return ok


def _open_optional_imu(bus_num: int = 3):
    """Best-effort open LSM6DS3TR-C for live pitch/roll hint during countdown."""
    try:
        try:
            import smbus2 as smbus  # type: ignore[import-not-found]
        except ImportError:
            import smbus  # type: ignore[import-not-found]
        bus = smbus.SMBus(bus_num)
        for addr in (0x6B, 0x6A):
            try:
                if bus.read_byte_data(addr, 0x0F) == 0x6A:
                    bus.write_byte_data(addr, 0x12, 0x44)
                    bus.write_byte_data(addr, 0x10, 0x58)
                    time.sleep(0.02)
                    return bus, addr
            except OSError:
                continue
        bus.close()
    except Exception:
        pass
    return None, None


def _read_imu_tilt(bus, addr: int) -> tuple[float, float] | None:
    if bus is None:
        return None
    try:
        raw = bus.read_i2c_block_data(addr, 0x28, 6)
        axc, ayc, azc = struct.unpack("<3h", bytes(raw))
        ax, ay, az = -ayc * 0.122e-3, axc * 0.122e-3, azc * 0.122e-3
        n = math.sqrt(ax * ax + ay * ay + az * az)
        if n < 1e-6:
            return None
        pgx, pgy, pgz = -ax / n, -ay / n, -az / n
        return math.degrees(math.atan2(pgx, -pgz)), math.degrees(math.atan2(-pgy, -pgz))
    except Exception:
        return None


def reset_offset(ser: serial.Serial, sid: int) -> bool:
    if not write_regs(ser, sid, REG_EEPROM_LOCK, [0]):
        return False
    time.sleep(0.015)
    ok = write_regs(ser, sid, REG_HOMING_OFFSET, [0, 0])
    time.sleep(0.05)
    write_regs(ser, sid, REG_EEPROM_LOCK, [1])
    time.sleep(0.015)
    return ok


def hold_home(ser: serial.Serial, ids: list[int], speed: int = 400) -> None:
    sp_lo, sp_hi = speed & 0xFF, (speed >> 8) & 0xFF
    p_lo, p_hi = HOME_TICKS & 0xFF, (HOME_TICKS >> 8) & 0xFF
    for sid in ids:
        write_regs(ser, sid, REG_GOAL_SPEED, [sp_lo, sp_hi])
        write_regs(ser, sid, REG_TORQUE_ENABLE, [1])
        write_regs(ser, sid, REG_GOAL_POS, [p_lo, p_hi])


def find_default_port() -> str | None:
    if os.path.exists("/dev/ttyS4"):
        return "/dev/ttyS4"
    for pat in ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/ttyACM*", "/dev/ttyUSB*"):
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0]
    return None


def print_status_table(
    rows: list[tuple[int, str, int | None, int | None]], title: str
) -> None:
    print(f"\n{title}")
    print(f"{'ID':>2} {'关节':<11} {'读数':>5} {'偏离2048':>9} {'角度差':>7} {'Offset':>7}")
    print("-" * 47)
    for sid, jname, pos, off in rows:
        if pos is None:
            print(f"{sid:>2} {jname:<11} {'?':>5} {'?':>9} {'?':>7} {'?':>7}")
        else:
            diff = pos - HOME_TICKS
            deg = diff / TICKS_PER_DEG
            off_s = f"{off:+d}" if off is not None else "?"
            print(f"{sid:>2} {jname:<11} {pos:>5d} {diff:>+9d} {deg:>+6.2f}° {off_s:>7}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate BoxMini Feetech HD-1910 zero positions (current pose -> 2048)."
    )
    parser.add_argument(
        "--port", default=None, help="Serial port (default: /dev/ttyS4 on Radxa, else USB)."
    )
    parser.add_argument("--baud", type=int, default=1_000_000, help="Baud rate (default: 1000000).")
    parser.add_argument(
        "--ids",
        type=int,
        nargs="+",
        default=None,
        help="Subset of servo IDs to calibrate (default: all 10 joints).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Disable torque and print current positions without writing EEPROM.",
    )
    parser.add_argument(
        "--reset-offset",
        action="store_true",
        help="Clear Homing_Offset to 0 on target servos instead of calibrating to 2048.",
    )
    parser.add_argument(
        "--hold",
        action="store_true",
        help="After calibration, enable torque at 2048 (slow speed) to check posture.",
    )
    parser.add_argument(
        "--countdown",
        type=int,
        default=0,
        help="Hands-free countdown seconds: release torque, show live IMU pitch/roll, snapshot & save automatically at 0.",
    )
    parser.add_argument(
        "--pose",
        choices=("cad", "seated", "straight"),
        default="cad",
        help="Calibration reference pose: 'cad' (default 120-deg bend), 'seated' (sit flat, legs 180 deg forward, feet 90 deg), or 'straight' (standing straight 180 deg).",
    )
    args = parser.parse_args()

    port = args.port or find_default_port()
    if not port:
        print("未检测到串口设备，请用 --port 指定（例如 /dev/ttyS4）。", file=sys.stderr)
        return 1

    target_ids = args.ids if args.ids is not None else [sid for sid, _ in ORDERED_SERVOS]
    print(f"串口: {port} | 波特率: {args.baud} | 目标舵机: {target_ids}")

    try:
        ser = serial.Serial(port, baudrate=args.baud, timeout=0.01)
    except serial.SerialException as e:
        print(f"打开串口失败: {e}", file=sys.stderr)
        return 1

    with ser:
        missing = [sid for sid in target_ids if ping(ser, sid) is None]
        if missing:
            print(f"以下舵机未响应: {missing}，请先排查总线与供电后再标零。", file=sys.stderr)
            return 1

        # Always release torque first so the robot can be posed cleanly without fighting servos.
        set_torque(ser, target_ids, enable=False)
        time.sleep(0.05)

        if args.dry_run:
            rows = [(sid, JOINT_MAP.get(sid, "-"), *read_pos_and_offset(ser, sid)) for sid in target_ids]
            print_status_table(rows, "当前舵机读数（已卸力，仅只读未写入）：")
            return 0

        if args.reset_offset:
            rows_before = [(sid, JOINT_MAP.get(sid, "-"), *read_pos_and_offset(ser, sid)) for sid in target_ids]
            print_status_table(rows_before, "清零前读数：")
            ans = input("\n确认将以上舵机的 Homing_Offset 全部清零为 0？[y/N]: ").strip().lower()
            if ans not in ("y", "yes"):
                print("已取消。")
                return 0
            for sid in target_ids:
                if not reset_offset(ser, sid):
                    print(f"清零 ID={sid} 失败。", file=sys.stderr)
                    return 1
            rows_after = [(sid, JOINT_MAP.get(sid, "-"), *read_pos_and_offset(ser, sid)) for sid in target_ids]
            print_status_table(rows_after, "清零后读数：")
            return 0

        if args.countdown > 0:
            pose_deg = POSE_REF_DEG[args.pose]
            imu_bus, imu_addr = _open_optional_imu(3)
            try:
                if args.pose == "seated":
                    print(
                        f"\n[坐姿直腿标零模式] 所有舵机已卸力！请在 {args.countdown} 秒内摆好以下姿势：\n"
                        "  1) 臀部(髋横滚舵机)与大腿平坐桌面，上半身竖直（盯着 IMU pitch≈0° roll≈0°）\n"
                        "  2) 双腿向前完全伸直呈 180° 且左右平行，双脚掌与小腿垂直呈 90°（脚跟可略悬于桌沿更平）"
                    )
                elif args.pose == "straight":
                    print(
                        f"\n[直腿站立标零模式] 所有舵机已卸力！请在 {args.countdown} 秒内摆好笔直站姿（大小腿 180°、脚平贴地、pitch≈0° roll≈0°）："
                    )
                else:
                    print(
                        f"\n[CAD 中立站姿标零模式] 所有舵机已卸力！请在 {args.countdown} 秒内扶正放在水平桌面："
                    )
                t_end = time.monotonic() + float(args.countdown)
                while True:
                    rem = t_end - time.monotonic()
                    if rem <= 0.0:
                        break
                    tilt = _read_imu_tilt(imu_bus, imu_addr)
                    tilt_s = (
                        f" | 实时 IMU: pitch={tilt[0]:+5.1f}°  roll={tilt[1]:+5.1f}°"
                        if tilt is not None
                        else ""
                    )
                    sys.stdout.write(f"\r  倒计时 {rem:4.1f}s{tilt_s}   ")
                    sys.stdout.flush()
                    time.sleep(0.1)
                print("\n>>> 倒计时结束，正在瞬间抓拍当前角度（尚未写入 EEPROM）...")
                snap: list[tuple[int, int, int, int, int, float]] = []
                for sid in target_ids:
                    pos, off = read_pos_and_offset(ser, sid)
                    if pos is None or off is None:
                        print(f"读取 ID={sid} 失败，中止。", file=sys.stderr)
                        return 1
                    ref_d = pose_deg.get(sid, 0.0)
                    exp_ticks = HOME_TICKS + TICKS_SIGN[sid] * round(ref_d * TICKS_PER_DEG)
                    # Exact linear offset without silent modulo wrap
                    new_off = off + (pos - exp_ticks)
                    snap.append((sid, pos, off, exp_ticks, new_off, ref_d))

                print(f"\n抓拍完成（pose={args.pose}，尚未写入任何寄存器）：")
                print(f"{'ID':>2} {'关节':<11} {'抓拍读数':>7} {'目标刻度':>8} {'参考角':>8} {'旧Off':>6} {'预计新Off':>9}")
                print("-" * 62)
                invalid_bounds: list[str] = []
                for sid, pos, off, exp_ticks, new_off, ref_d in snap:
                    flags: list[str] = []
                    if pos < 0 or pos > 4095:
                        flags.append(f"读数越界[0..4095]")
                    if exp_ticks < 0 or exp_ticks > 4095:
                        flags.append(f"目标越界[0..4095]")
                    if abs(new_off) > 2047:
                        flags.append(f"新Off超[-2047..2047]")
                    flag_s = f" (!{', '.join(flags)})" if flags else ""
                    if flags:
                        invalid_bounds.append(f"ID={sid}({JOINT_MAP.get(sid, '-')}): {', '.join(flags)}")
                    print(
                        f"{sid:>2} {JOINT_MAP.get(sid, '-'):<11} {pos:>7d} {exp_ticks:>8d} "
                        f"{ref_d:>+7.1f}° {off:>+6d} {new_off:>+9d}{flag_s}"
                    )

                if invalid_bounds:
                    print("\n检测到以下舵机读数/偏移越界（<0 或 >4095 或超 ±2047），已自动中止且未做任何写入或上电：", file=sys.stderr)
                    for line in invalid_bounds:
                        print(f"  - {line}", file=sys.stderr)
                    print("请先断电重启总开关（清除多圈计数），或先执行 --reset-offset 后重试。", file=sys.stderr)
                    return 1

                ans = input(
                    "\n全部 10 颗均在安全区间内！保持机器人当前姿势不动，开始【逐颗写入并严格校验】？[y/N]: "
                ).strip().lower()
                if ans not in ("y", "yes"):
                    print("已取消，未修改任何寄存器。")
                    return 0

                print("\n开始逐颗写入并校验（严格匹配目标刻度 ±8 ticks，绝不跨圈）：")
                for idx_s, (sid, _, _, exp_ticks, new_off, ref_d) in enumerate(snap, 1):
                    jname = JOINT_MAP.get(sid, "-")
                    ok, pos_a, msg = write_and_strict_verify(ser, sid, exp_ticks, new_off)
                    if not ok:
                        print(
                            f"  [{idx_s:2d}/{len(snap)}] ID={sid:2d} {jname:<11s} -> FAIL: {msg}",
                            file=sys.stderr,
                        )
                        print(
                            "\n检测到异常已立即中止退出（未上电）。\n"
                            "若提示已跨圈/超范围，请先将该舵机断电手动转回正常圈数或拆舵盘对齐 2048。",
                            file=sys.stderr,
                        )
                        return 1
                    print(f"  [{idx_s:2d}/{len(snap)}] ID={sid:2d} {jname:<11s} -> {msg}")

                print("\n全部 10 颗逐一写入并严格校验通过（当前仍为卸力状态，未上电）。")
                go_step = input(
                    "如需逐颗低速回中 2048 检查（先将机器人【悬空架起】），输入 y 继续，直接回车安全退出: "
                ).strip().lower()
                if go_step not in ("y", "yes"):
                    print("已安全退出（舵机保持卸力）。")
                    return 0

                # Move ONE servo at a time slowly to 2048; user can abort anytime before next joint!
                try:
                    for idx_s, (sid, _, _, _, _, _) in enumerate(snap, 1):
                        jname = JOINT_MAP.get(sid, "-")
                        pos_before, _ = read_pos_and_offset(ser, sid)
                        if pos_before is None or not (0 <= pos_before <= 4095):
                            print(f"  ID={sid} ({jname}) 读数异常 ({pos_before})，立即卸力退出！", file=sys.stderr)
                            set_torque(ser, target_ids, enable=False)
                            return 1
                        step_ans = input(
                            f"  [{idx_s:2d}/{len(snap)}] ID={sid:2d} {jname:<11s} 当前={pos_before} -> 回中 2048 "
                            f"(移动 {HOME_TICKS - pos_before:+d} ticks)，Enter 执行 / q 立即卸力退出: "
                        ).strip().lower()
                        if step_ans == "q":
                            set_torque(ser, target_ids, enable=False)
                            print("已卸力退出。")
                            return 0
                        write_regs(ser, sid, REG_GOAL_SPEED, [250 & 0xFF, (250 >> 8) & 0xFF])
                        write_regs(ser, sid, REG_TORQUE_ENABLE, [1])
                        write_regs(ser, sid, REG_GOAL_POS, [HOME_TICKS & 0xFF, (HOME_TICKS >> 8) & 0xFF])
                        time.sleep(0.6)
                        pos_now, _ = read_pos_and_offset(ser, sid)
                        print(f"       -> 到位读数: {pos_now}")
                    print("\n全部 10 颗已逐一安全回中 2048！可轻放桌面查看 IMU，按 Ctrl+C 卸力退出。")
                    while True:
                        time.sleep(0.5)
                        tilt_now = _read_imu_tilt(imu_bus, imu_addr)
                        if tilt_now is not None:
                            sys.stdout.write(
                                f"\r  当前 2048 站姿 IMU: pitch={tilt_now[0]:+5.1f}°  roll={tilt_now[1]:+5.1f}°   "
                            )
                            sys.stdout.flush()
                except KeyboardInterrupt:
                    set_torque(ser, target_ids, enable=False)
                    print("\n已卸力退出。")
                return 0
            finally:
                if imu_bus is not None:
                    imu_bus.close()

        print(
            "\n所有舵机已卸力。请用手将机器人摆成 CAD (boxmini_v2.FCStd) 标准中立站姿：\n"
            "  1) 躯干 Hip_Top_Plate 水平；双脚掌平贴桌面且左右平行朝前\n"
            "  2) 大小腿呈默认 ~120° 折角（大腿向后斜下、小腿向前斜下，髋轴距桌面约 131 mm）"
        )
        input("\n摆好姿势并保持不动后，按 Enter 读取当前角度...")

        rows_before = [(sid, JOINT_MAP.get(sid, "-"), *read_pos_and_offset(ser, sid)) for sid in target_ids]
        print_status_table(rows_before, "标零前当前姿势读数：")

        ans = input("\n确认将当前物理姿势写入全部目标舵机作为中位 2048？[y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("已取消，未修改任何寄存器。")
            return 0

        failed: list[int] = []
        for sid in target_ids:
            if not calibrate_midpoint(ser, sid):
                failed.append(sid)

        if failed:
            print(f"\n以下舵机标零写入失败: {failed}", file=sys.stderr)
            return 1

        time.sleep(0.05)
        rows_after = [(sid, JOINT_MAP.get(sid, "-"), *read_pos_and_offset(ser, sid)) for sid in target_ids]
        print_status_table(rows_after, "标零完成（已永久写入 EEPROM）：")

        bad = [
            sid
            for sid, _, pos, _ in rows_after
            if pos is None or abs(pos - HOME_TICKS) > 5
        ]
        if bad:
            print(f"\n警告：舵机 {bad} 标零后读数偏离 2048 超过 5 ticks，请检查是否移动或重试。", file=sys.stderr)
            return 1

        print("\n全部目标舵机已对齐 2048 (±5 ticks)。")
        if args.hold:
            input("如需悬空上电保持 2048 检查姿态，请先架空双脚后按 Enter（Ctrl+C 退出）...")
            hold_home(ser, target_ids, speed=400)
            print("已低速使能保持在 2048。按 Ctrl+C 卸力退出。")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                set_torque(ser, target_ids, enable=False)
                print("\n已卸力退出。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
