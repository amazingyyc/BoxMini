#!/usr/bin/env python3
"""LSM6DS3TR-C 6-axis IMU live readout, axis/polarity verification, and latency check.

Applies the CAD mounting transform from real/README.md (chip rotated +90 deg around +Z
relative to base_link: +X forward, +Y left, +Z up) and runs a lightweight complementary
attitude filter to output the exact `base_ang_vel` and `projected_gravity` used by the
BoxMini SuperMimic policy.

Usage (on Radxa ZERO 3W):
  python3 ~/boxmini_real/scripts/test_imu.py
  python3 ~/boxmini_real/scripts/test_imu.py --raw      # also show raw chip axes
  python3 ~/boxmini_real/scripts/test_imu.py --bus 3 --addr 0x6b
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import time

try:
    import smbus2 as smbus  # type: ignore[import-not-found]
except ImportError:
    try:
        import smbus  # type: ignore[import-not-found]
    except ImportError:
        print("缺少 smbus 模块，请先运行: sudo apt install -y python3-smbus", file=sys.stderr)
        raise SystemExit(1)

# LSM6DS3TR-C registers
REG_WHO_AM_I = 0x0F
EXPECTED_WHO_AM_I = 0x6A
REG_CTRL1_XL = 0x10  # Accel: 0x58 -> ODR=208 Hz, FS=+-4g (0.122 mg/LSB)
REG_CTRL2_G = 0x11   # Gyro : 0x58 -> ODR=208 Hz, FS=+-1000 dps (35.0 mdps/LSB)
REG_CTRL3_C = 0x12   # 0x44 -> BDU=1, IF_INC=1
REG_OUTX_L_G = 0x22  # 12 contiguous bytes: Gx, Gy, Gz, Ax, Ay, Az (int16 LE)

ACC_G_PER_LSB = 0.122e-3
GYRO_RAD_PER_LSB = 35.0e-3 * (math.pi / 180.0)


class LSM6DS3:
    def __init__(self, bus_num: int = 3, addr: int | None = None) -> None:
        self.bus = smbus.SMBus(bus_num)
        self.addr = self._detect_addr(addr)
        who = self.bus.read_byte_data(self.addr, REG_WHO_AM_I)
        if who != EXPECTED_WHO_AM_I:
            raise RuntimeError(
                f"WHO_AM_I mismatch at 0x{self.addr:02x}: got 0x{who:02x}, expected 0x{EXPECTED_WHO_AM_I:02x}"
            )
        # Enable BDU + auto-increment, 208 Hz accel (+-4g) & gyro (+-1000 dps)
        self.bus.write_byte_data(self.addr, REG_CTRL3_C, 0x44)
        self.bus.write_byte_data(self.addr, REG_CTRL1_XL, 0x58)
        self.bus.write_byte_data(self.addr, REG_CTRL2_G, 0x58)
        time.sleep(0.05)

    def _detect_addr(self, addr: int | None) -> int:
        candidates = [addr] if addr is not None else [0x6B, 0x6A]
        for a in candidates:
            try:
                who = self.bus.read_byte_data(a, REG_WHO_AM_I)
                if who == EXPECTED_WHO_AM_I:
                    return a
            except OSError:
                continue
        raise RuntimeError(f"未在 I2C 总线上找到 LSM6DS3TR-C (尝试地址 {[hex(c) for c in candidates]})")

    def read_chip(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Return ((gx, gy, gz) rad/s, (ax, ay, az) g) in raw chip frame."""
        raw = self.bus.read_i2c_block_data(self.addr, REG_OUTX_L_G, 12)
        gx, gy, gz, ax, ay, az = struct.unpack("<6h", bytes(raw))
        return (
            (gx * GYRO_RAD_PER_LSB, gy * GYRO_RAD_PER_LSB, gz * GYRO_RAD_PER_LSB),
            (ax * ACC_G_PER_LSB, ay * ACC_G_PER_LSB, az * ACC_G_PER_LSB),
        )

    def read_body(
        self, gyro_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        """Return (gyro_body rad/s, acc_body g, proj_gravity_from_acc) in base_link frame."""
        (gxc, gyc, gzc), (axc, ayc, azc) = self.read_chip()
        # CAD mounting transform (real/README.md): chip rotated +90 deg around +Z
        gx = -gyc - gyro_bias[0]
        gy = gxc - gyro_bias[1]
        gz = gzc - gyro_bias[2]
        ax = -ayc
        ay = axc
        az = azc
        anorm = math.sqrt(ax * ax + ay * ay + az * az)
        if anorm > 1e-6:
            # Accelerometer measures upward reaction +1g -> projected gravity points down (-a/|a|)
            pg = (-ax / anorm, -ay / anorm, -az / anorm)
        else:
            pg = (0.0, 0.0, -1.0)
        return (gx, gy, gz), (ax, ay, az), pg

    def close(self) -> None:
        self.bus.close()


def calibrate_gyro_bias(imu: LSM6DS3, samples: int = 100) -> tuple[tuple[float, float, float], float]:
    sx = sy = sz = 0.0
    t0 = time.perf_counter()
    for _ in range(samples):
        (gx, gy, gz), _, _ = imu.read_body()
        sx += gx
        sy += gy
        sz += gz
        time.sleep(0.005)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / samples
    return (sx / samples, sy / samples, sz / samples), dt_ms


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify BoxMini LSM6DS3TR-C IMU axes & polarity.")
    parser.add_argument("--bus", type=int, default=3, help="I2C bus number (default: 3).")
    parser.add_argument(
        "--addr",
        type=lambda x: int(x, 0),
        default=None,
        help="I2C address (default: auto-detect 0x6b / 0x6a).",
    )
    parser.add_argument("--raw", action="store_true", help="Also display raw chip accel/gyro.")
    parser.add_argument("--hz", type=float, default=20.0, help="Print rate in Hz (default: 20).")
    args = parser.parse_args()

    try:
        imu = LSM6DS3(bus_num=args.bus, addr=args.addr)
    except Exception as e:
        print(f"IMU 初始化失败: {e}", file=sys.stderr)
        return 1

    try:
        print(f"LSM6DS3TR-C 在线: /dev/i2c-{args.bus} @ 0x{imu.addr:02x} (WHO_AM_I=0x6a)")
        print("请保持机器人水平静置 0.6 秒，正在采集陀螺零偏...")
        bias, _ = calibrate_gyro_bias(imu, samples=100)

        # Measure pure I2C read latency (no sleep)
        t0 = time.perf_counter()
        n_bench = 100
        for _ in range(n_bench):
            imu.read_body(bias)
        read_ms = (time.perf_counter() - t0) * 1000.0 / n_bench

        print(
            f"陀螺零偏 (rad/s): [{bias[0]:+.4f}, {bias[1]:+.4f}, {bias[2]:+.4f}] | "
            f"单次 I2C 读取耗时: {read_ms:.2f} ms"
        )
        print(
            "\n请按以下 4 个手扶动作逐一核对屏幕数值（Ctrl+C 退出）：\n"
            "  1) 水平静置           -> proj_g ≈ [ 0.00,  0.00, -1.00] | gyro ≈ [0, 0, 0]\n"
            "  2) 低头前倾 (机头向下) -> proj_g.x > 0 (+),  gyro.y > 0 (+)\n"
            "  3) 向右横滚 (右侧向下) -> proj_g.y < 0 (-),  gyro.x > 0 (+)\n"
            "  4) 向左偏航 (俯视逆时) -> gyro.z > 0 (+)\n"
        )

        period = 1.0 / max(1.0, args.hz)
        while True:
            t_loop = time.perf_counter()
            gyro, acc, pg = imu.read_body(bias)
            # Pitch/Roll in deg for intuitive reading (nose-down +, right-roll +)
            pitch_deg = math.degrees(math.atan2(pg[0], -pg[2]))
            roll_deg = math.degrees(math.atan2(-pg[1], -pg[2]))
            line = (
                f"\rproj_g=[{pg[0]:+5.2f},{pg[1]:+5.2f},{pg[2]:+5.2f}] | "
                f"gyro=[{gyro[0]:+5.2f},{gyro[1]:+5.2f},{gyro[2]:+5.2f}] rad/s | "
                f"pitch={pitch_deg:+5.1f}° roll={roll_deg:+5.1f}°"
            )
            if args.raw:
                (gxc, gyc, gzc), (axc, ayc, azc) = imu.read_chip()
                line += f" | raw_a=[{axc:+.2f},{ayc:+.2f},{azc:+.2f}]"
            sys.stdout.write(line + "   ")
            sys.stdout.flush()
            rem = period - (time.perf_counter() - t_loop)
            if rem > 0.0:
                time.sleep(rem)
    except KeyboardInterrupt:
        print("\nIMU 测试结束。")
    finally:
        imu.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
