#!/usr/bin/env python3
"""Scan and inspect Feetech (HD-1910 / STS) bus servos on BoxMini."""

from __future__ import annotations

import argparse
import glob
import sys
import time

import serial

JOINT_MAP: dict[int, str] = {
    1: "l_hip_yaw",
    3: "l_hip_roll",
    5: "l_hip_pitch",
    7: "l_knee",
    9: "l_ankle",
    2: "r_hip_yaw",
    4: "r_hip_roll",
    6: "r_hip_pitch",
    8: "r_knee",
    10: "r_ankle",
}


def checksum(data: list[int]) -> int:
    return (~sum(data)) & 0xFF


def build_packet(servo_id: int, inst: int, params: list[int] | None = None) -> bytes:
    params = params or []
    length = len(params) + 2
    body = [servo_id, length, inst, *params]
    return bytes([0xFF, 0xFF, *body, checksum(body)])


def read_response(ser: serial.Serial, expected_id: int, timeout: float = 0.03) -> tuple[int, list[int]] | None:
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            buf.extend(chunk)
        # Look for 0xFF 0xFF header
        while len(buf) >= 2 and not (buf[0] == 0xFF and buf[1] == 0xFF):
            buf.pop(0)
        if len(buf) >= 6:
            pkt_id = buf[2]
            length = buf[3]
            total_len = 4 + length
            if len(buf) >= total_len:
                pkt = list(buf[:total_len])
                if pkt_id == expected_id and checksum(pkt[2:-1]) == pkt[-1]:
                    error = pkt[4]
                    params = pkt[5:-1]
                    return error, params
                buf.pop(0)
    return None


def ping(ser: serial.Serial, servo_id: int) -> int | None:
    ser.reset_input_buffer()
    ser.write(build_packet(servo_id, 0x01))
    res = read_response(ser, servo_id)
    return res[0] if res is not None else None


def read_regs(ser: serial.Serial, servo_id: int, addr: int, count: int) -> list[int] | None:
    ser.reset_input_buffer()
    ser.write(build_packet(servo_id, 0x02, [addr, count]))
    res = read_response(ser, servo_id)
    if res is None or len(res[1]) != count:
        return None
    return res[1]


def write_regs(ser: serial.Serial, servo_id: int, addr: int, values: list[int]) -> bool:
    ser.reset_input_buffer()
    ser.write(build_packet(servo_id, 0x03, [addr, *values]))
    res = read_response(ser, servo_id)
    return res is not None and res[0] == 0


def scan_servos(ser: serial.Serial, min_id: int, max_id: int) -> list[int]:
    return [sid for sid in range(min_id, max_id + 1) if ping(ser, sid) is not None]


def inspect_servo(ser: serial.Serial, sid: int) -> tuple[int, str, str, str, str, str]:
    err = ping(ser, sid)
    joint = JOINT_MAP.get(sid, "-")
    pos_bytes = read_regs(ser, sid, 56, 2)
    vt_bytes = read_regs(ser, sid, 62, 2)
    pd_bytes = read_regs(ser, sid, 21, 2)

    pos_str = str(pos_bytes[0] | (pos_bytes[1] << 8)) if pos_bytes else "?"
    volt_str = f"{vt_bytes[0] / 10:.1f}V" if vt_bytes else "?"
    temp_str = f"{vt_bytes[1]}C" if vt_bytes else "?"
    pd_str = f"{pd_bytes[0]}/{pd_bytes[1]}" if pd_bytes else "?"
    if err is not None and err != 0:
        joint = f"{joint}(err={err})"
    return sid, joint, pos_str, volt_str, temp_str, pd_str


def print_table(rows: list[tuple[int, str, str, str, str, str]]) -> None:
    print(f"\n共检测到 {len(rows)} 颗舵机：")
    print(f"{'ID':>3}  {'关节':<12}  {'位置':>5}  {'电压':>5}  {'温度':>4}  {'P/D':>5}")
    print("-" * 44)
    for sid, joint, pos_str, volt_str, temp_str, pd_str in rows:
        print(f"{sid:>3}  {joint:<12}  {pos_str:>5}  {volt_str:>5}  {temp_str:>4}  {pd_str:>5}")


def configure_servo(
    ser: serial.Serial,
    current_id: int,
    new_id: int,
    kp: int,
    kd: int,
    center: bool,
) -> bool:
    if not write_regs(ser, current_id, 55, [0]):  # Unlock EEPROM
        print(f"解锁 ID={current_id} EEPROM 失败", file=sys.stderr)
        return False
    time.sleep(0.02)

    active_id = current_id
    if new_id != current_id:
        # Note: some servos respond with old ID or don't respond when ID changes; write then ping new_id
        write_regs(ser, current_id, 5, [new_id])
        time.sleep(0.05)
        if ping(ser, new_id) is None:
            print(f"修改 ID {current_id} -> {new_id} 后未检测到新 ID", file=sys.stderr)
            return False
        active_id = new_id

    if not write_regs(ser, active_id, 21, [kp, kd]):  # Set P (21) & D (22)
        print(f"设置 ID={active_id} P={kp}, D={kd} 失败", file=sys.stderr)
        return False
    time.sleep(0.02)

    write_regs(ser, active_id, 55, [1])  # Lock EEPROM
    time.sleep(0.02)

    if center:
        write_regs(ser, active_id, 40, [1])  # Torque enable
        write_regs(ser, active_id, 46, [0xE8, 0x03])  # Goal speed = 1000
        write_regs(ser, active_id, 42, [0x00, 0x08])  # Goal position = 2048
        time.sleep(0.8)

    return True


def find_default_port() -> str | None:
    patterns = [
        "/dev/cu.usbmodem*",
        "/dev/cu.usbserial*",
        "/dev/ttyACM*",
        "/dev/ttyUSB*",
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect and configure Feetech bus servos for BoxMini.")
    parser.add_argument("--port", default=None, help="Serial port (auto-detected if omitted)")
    parser.add_argument("--baud", type=int, default=1_000_000, help="Baud rate (default: 1000000)")
    parser.add_argument("--min-id", type=int, default=0, help="Start ID to scan (default: 0)")
    parser.add_argument("--max-id", type=int, default=20, help="End ID to scan (default: 20)")
    parser.add_argument("--set-id", type=int, default=None, help="Target ID to assign (also sets P/D and centers to 2048)")
    parser.add_argument("--from-id", type=int, default=None, help="Current servo ID (auto-detected when only 1 servo is connected)")
    parser.add_argument("--p", type=int, default=32, help="Position P gain (default: 32)")
    parser.add_argument("--d", type=int, default=0, help="Position D gain (default: 0)")
    parser.add_argument("--center", action="store_true", help="Set P/D and move servo to 2048 without changing ID")
    parser.add_argument("--no-center", action="store_true", help="Skip moving to 2048 when using --set-id")
    args = parser.parse_args()

    port = args.port or find_default_port()
    if not port:
        print("未检测到 USB 串口设备，请检查 USB-C 线或驱动板跳线帽。", file=sys.stderr)
        return 1

    print(f"串口: {port} | 波特率: {args.baud} | 扫描 ID: {args.min_id}..{args.max_id}")

    try:
        ser = serial.Serial(port, baudrate=args.baud, timeout=0.01)
    except serial.SerialException as e:
        print(f"打开串口失败: {e}", file=sys.stderr)
        return 1

    with ser:
        if args.set_id is not None or args.center:
            if args.from_id is not None:
                if ping(ser, args.from_id) is None:
                    print(f"未检测到指定舵机 ID={args.from_id}。", file=sys.stderr)
                    return 1
                target_id = args.from_id
            else:
                ids = scan_servos(ser, args.min_id, args.max_id)
                if not ids:
                    print("未扫描到任何舵机，无法设置。", file=sys.stderr)
                    return 1
                if len(ids) > 1:
                    print(f"检测到多颗舵机 {ids}，请只接 1 颗舵机或使用 --from-id 指定。", file=sys.stderr)
                    return 1
                target_id = ids[0]

            new_id = args.set_id if args.set_id is not None else target_id
            do_center = not args.no_center
            print(f"正在配置: ID {target_id} -> {new_id}, P={args.p}, D={args.d}, 回中2048={do_center} ...")
            if not configure_servo(ser, target_id, new_id, args.p, args.d, do_center):
                return 1

        ids = scan_servos(ser, args.min_id, args.max_id)
        if not ids:
            print("未扫描到任何舵机。请检查：1) 电池供电 DC+/DC- 2) 跳线帽在 USB 档 3) 舵机线插紧。")
            return 1

        rows = [inspect_servo(ser, sid) for sid in ids]
        print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
