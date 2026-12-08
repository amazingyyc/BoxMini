#!/usr/bin/env python3
"""Interactive +8 deg per-joint direction & smoothness check for BoxMini V2 (suspended).

Uses the exact servo IDs, ticks_sign, and soft limits from sim/v2/boxmini.xml.
Always keep the robot SUSPENDED (feet off the table) while running this script.

Usage (on Radxa ZERO 3W):
  python3 ~/boxmini_real/scripts/test_joints.py
  python3 ~/boxmini_real/scripts/test_joints.py --deg 10
  python3 ~/boxmini_real/scripts/test_joints.py --ids 5 6
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

import serial

# (servo_id, joint_name, ticks_sign, lo_deg, hi_deg, expected_plus_motion)
JOINTS: tuple[tuple[int, str, int, float, float, str], ...] = (
    (1, "l_hip_yaw",   +1, -60.0,  60.0, "左脚尖向【左】转（俯视逆时针）"),
    (3, "l_hip_roll",  -1, -39.0,  25.0, "左腿向【左(外侧)】摆 ~18 mm"),
    (5, "l_hip_pitch", -1, -90.0,  90.0, "左腿整条向【后】摆 ~18 mm"),
    (7, "l_knee",      +1, -72.0, 100.0, "左小腿向【后】摆 ~12 mm"),
    (9, "l_ankle",     -1, -95.0,  80.0, "左脚尖向【下】踩（绷脚背）"),
    (2, "r_hip_yaw",   +1, -60.0,  60.0, "右脚尖向【左】转（俯视逆时针）"),
    (4, "r_hip_roll",  -1, -25.0,  39.0, "右腿向【左(内侧)】摆 ~18 mm"),
    (6, "r_hip_pitch", +1, -90.0,  90.0, "右腿整条向【后】摆 ~18 mm"),
    (8, "r_knee",      -1, -72.0, 100.0, "右小腿向【后】摆 ~12 mm"),
    (10, "r_ankle",    +1, -95.0,  80.0, "右脚尖向【下】踩（绷脚背）"),
)

REG_TORQUE_ENABLE = 40
REG_GOAL_POS = 42
REG_GOAL_SPEED = 46
REG_PRESENT_POS = 56

HOME_TICKS = 2048
TICKS_PER_RAD = 4096.0 / (2.0 * math.pi)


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


def read_pos(ser: serial.Serial, servo_id: int) -> int | None:
    ser.reset_input_buffer()
    ser.write(build_packet(servo_id, 0x02, [REG_PRESENT_POS, 2]))
    res = read_response(ser, servo_id)
    if res is None or len(res[1]) != 2:
        return None
    return res[1][0] | (res[1][1] << 8)


def write_regs(
    ser: serial.Serial, servo_id: int, addr: int, values: list[int]
) -> bool:
    ser.reset_input_buffer()
    ser.write(build_packet(servo_id, 0x03, [addr, *values]))
    res = read_response(ser, servo_id)
    return res is not None and res[0] == 0


def move_to_ticks(ser: serial.Serial, sid: int, ticks: int, speed: int = 300) -> None:
    ticks = max(0, min(4095, int(ticks)))
    write_regs(ser, sid, REG_GOAL_SPEED, [speed & 0xFF, (speed >> 8) & 0xFF])
    write_regs(ser, sid, REG_TORQUE_ENABLE, [1])
    write_regs(ser, sid, REG_GOAL_POS, [ticks & 0xFF, (ticks >> 8) & 0xFF])


def set_torque_all(ser: serial.Serial, ids: list[int], enable: bool) -> None:
    val = 1 if enable else 0
    for sid in ids:
        write_regs(ser, sid, REG_TORQUE_ENABLE, [val])


def find_default_port() -> str | None:
    if os.path.exists("/dev/ttyS4"):
        return "/dev/ttyS4"
    for pat in ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/ttyACM*", "/dev/ttyUSB*"):
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Interactive per-joint +deg direction check for BoxMini V2 (keep suspended)."
    )
    parser.add_argument("--port", default=None, help="Serial port (default: /dev/ttyS4).")
    parser.add_argument("--baud", type=int, default=1_000_000, help="Baud rate (default: 1000000).")
    parser.add_argument("--deg", type=float, default=8.0, help="Jog angle in degrees (default: 8.0).")
    parser.add_argument("--speed", type=int, default=300, help="Servo speed in ticks/s (default: 300).")
    parser.add_argument("--ids", type=int, nargs="+", default=None, help="Subset of servo IDs to test.")
    parser.add_argument(
        "--keep-torque",
        action="store_true",
        help="Keep servos holding 2048 after finishing instead of disabling torque.",
    )
    args = parser.parse_args()

    port = args.port or find_default_port()
    if not port:
        print("未检测到串口设备，请用 --port 指定（例如 /dev/ttyS4）。", file=sys.stderr)
        return 1

    all_ids = [j[0] for j in JOINTS]
    selected = [j for j in JOINTS if args.ids is None or j[0] in args.ids]
    if not selected:
        print("未匹配到任何有效关节 ID。", file=sys.stderr)
        return 1

    print(f"串口: {port} | 波特率: {args.baud} | 点动角度: +{args.deg:.1f}° | 速度: {args.speed}")

    try:
        ser = serial.Serial(port, baudrate=args.baud, timeout=0.01)
    except serial.SerialException as e:
        print(f"打开串口失败: {e}", file=sys.stderr)
        return 1

    wrong: list[tuple[int, str, int]] = []
    with ser:
        missing = [sid for sid in all_ids if ping(ser, sid) is None]
        if missing:
            print(f"以下舵机未响应: {missing}，请检查连接后再测试。", file=sys.stderr)
            return 1

        try:
            input("\n⚠️  请确认机器人已【悬空架起（双脚离地）】，按 Enter 使能回中 2048 开始测试...")
            for sid in all_ids:
                move_to_ticks(ser, sid, HOME_TICKS, speed=args.speed)
            time.sleep(0.8)

            print("\n提示：站在机器人背后看（以机器人自身朝前为正前方）。")
            for idx, (sid, jname, sign, lo_deg, hi_deg, desc) in enumerate(selected, 1):
                q_deg = max(lo_deg + 2.0, min(hi_deg - 2.0, args.deg))
                delta_ticks = sign * round(math.radians(q_deg) * TICKS_PER_RAD)
                target_ticks = HOME_TICKS + delta_ticks

                while True:
                    print(f"\n[{idx}/{len(selected)}] ID={sid:2d} {jname:<11s} (sign={sign:+d}) -> 目标 {target_ticks} ({delta_ticks:+d} ticks)")
                    print(f"  预期动作: {desc}")
                    ans_go = input("  按 Enter 执行点动（输入 s 跳过 / q 退出）: ").strip().lower()
                    if ans_go == "q":
                        return 0
                    if ans_go == "s":
                        break

                    move_to_ticks(ser, sid, target_ticks, speed=args.speed)
                    time.sleep(0.7)
                    actual = read_pos(ser, sid)
                    err = (actual - target_ticks) if actual is not None else None
                    err_s = f"{err:+d}" if err is not None else "?"
                    print(f"  到位读数: {actual} (目标 {target_ticks}, 误差 {err_s} ticks)")
                    time.sleep(0.4)

                    move_to_ticks(ser, sid, HOME_TICKS, speed=args.speed)
                    time.sleep(0.6)

                    chk = input("  方向是否与预期一致？[Y=正确 / n=反向 / r=重动一次]: ").strip().lower()
                    if chk == "r":
                        continue
                    if chk == "n":
                        wrong.append((sid, jname, sign))
                        print(f"  -> 已记录 ID={sid} ({jname}) 方向相反！")
                    break

            print("\n================ 测试汇总 ================")
            if not wrong:
                print("全部已测关节方向与 sim/v2/boxmini.xml 完全一致！")
            else:
                print("以下关节方向相反（需核对舵机安装或 ticks_sign）：")
                for sid, jname, sign in wrong:
                    print(f"  - ID={sid:2d} {jname:<11s}: 当前 sign={sign:+d}, 实测需 {-sign:+d}")
        except KeyboardInterrupt:
            print("\n已中断。")
        finally:
            if not args.keep_torque:
                set_torque_all(ser, all_ids, enable=False)
                print("已卸力（Torque = 0）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
