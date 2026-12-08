# BoxMini Real-Robot Deployment Guide

English | [中文](./README_zh.md)

## 1. IMU (`LSM6DS3TR-C` / `LGA-14L`) Frame & Polarity Alignment

In simulation (`sim/v2/boxmini.xml`), `<site name="imu"/>` is directly aligned with the body frame `base_link` (**+X forward, +Y left, +Z up**). On the physical robot (`data/boxmini/boxmini_v2.FCStd`), however, the center-mounted `LGA-14L` chip is rotated **`+90°` around `+Z`** relative to `base_link`.

Raw `LSM6DS3TR-C` readings `(x_chip, y_chip, z_chip)` **must not be fed directly** into the policy network; map them to the body frame first:

```python
# CAD mounting transform: LGA-14L chip frame -> base_link (+X fwd, +Y left, +Z up)
gx_body = -gy_chip   # roll rate around +X (rad/s)
gy_body =  gx_chip   # pitch rate around +Y (rad/s)
gz_body =  gz_chip   # yaw rate around +Z (rad/s)

ax_body = -ay_chip
ay_body =  ax_chip
az_body =  az_chip
```

### `projected_gravity` Sign Convention
- In `sim2real`, `projected_gravity = R_body^T @ [0, 0, -1]` (unit vector pointing toward Earth's center).
- **Watch accelerometer specific-force sign**: a MEMS accelerometer at rest on a flat surface measures upward reaction force `a_body ≈ [0, 0, +1g]`, whereas the policy expects `projected_gravity ≈ [0, 0, -1]`. After attitude estimation (Mahony / Madgwick / complementary filter) yields `q_body`, compute `R(q_body)^T @ [0, 0, -1]`.

### Pre-Power Hand-Held Verification Table (Servo Torque OFF)

| Hand-Held Motion | `base_ang_vel` | `projected_gravity` |
| :--- | :--- | :--- |
| Level at rest | `[0, 0, 0]` | `[0, 0, -1]` |
| Pitch nose down (positive around `+Y`) | `gy > 0` | `gx > 0` (`[+sinθ, 0, -cosθ]`) |
| Pitch nose up (negative around `+Y`) | `gy < 0` | `gx < 0` (`[-sinθ, 0, -cosθ]`) |
| Roll right side down (positive around `+X`) | `gx > 0` | `gy < 0` (`[0, -sinφ, -cosφ]`) |
| Roll left side down (negative around `+X`) | `gx < 0` | `gy > 0` (`[0, +sinφ, -cosφ]`) |
| Yaw left (positive around `+Z`) | `gz > 0` | `[0, 0, -1]` |

> Quick rule of thumb: `projected_gravity` points downward — **nose down gives `gx > 0`, left side down gives `gy > 0`**.

---

## 2. Servo (`HD-1910`) Joint Order & Encoder Polarity Mapping

The 10-DoF policy joint order and Feetech encoder mapping (`0..4095`, midpoint `2048`, `651.8986 ticks/rad`) must match the `<custom>` section of `sim/v2/boxmini.xml`:

`goal_ticks = 2048 + ticks_sign * round(q_rad * 651.8986)`

| Index | Joint Name | ID | `ticks_sign` | Soft Limits (deg) |
| :---: | :--- | :---: | :---: | :---: |
| 0 | `l_hip_yaw` | 1 | `+1` | `[-60, 60]` |
| 1 | `l_hip_roll` | 3 | `-1` | `[-39, 25]` |
| 2 | `l_hip_pitch` | 5 | `-1` | `[-90, 90]` |
| 3 | `l_knee` | 7 | `+1` | `[-72, 100]` |
| 4 | `l_ankle` | 9 | `-1` | `[-95, 80]` |
| 5 | `r_hip_yaw` | 2 | `+1` | `[-60, 60]` |
| 6 | `r_hip_roll` | 4 | `-1` | `[-25, 39]` |
| 7 | `r_hip_pitch` | 6 | `+1` | `[-90, 90]` |
| 8 | `r_knee` | 8 | `-1` | `[-72, 100]` |
| 9 | `r_ankle` | 10 | `+1` | `[-95, 80]` |

- **Controller Gain Alignment**: Verify Feetech registers `P = 32`, `D = 0` (matches simulation `kp = 7.345 N·m/rad`), and calibrate `Homing_Offset` so the neutral standing stance reads `2048`.
- **50 Hz Action Low-Pass Filter**: Simulation uses first-order EMA (`action_ema_alpha = 0.6`). Keep the 50 Hz onboard loop identical: `u = 0.6 * clip(raw_action, -4, 4) + 0.4 * prev_u`, command `q_rad = q_default + 0.5 * u`, and store `u` into the next frame's `actions` history slot.
- **Mechanical Clearance Warning**: `hip_roll` adduction (left `-39°` / right `+39°`) has only ~`1°` margin before foot-to-foot contact, and `ankle` dorsiflexion (`-95°`) has ~`2°` before hard stop. Always clamp `goal_ticks` before sending commands.

---

## 3. Hardware Wiring & Pinout

### 3.1 `Radxa ZERO 3W` 40-Pin Physical Orientation

Hold the board **top side up** (RK3566 SoC and Wi-Fi shield facing you), with the **40-pin header at the top** and Micro-HDMI / dual USB-C ports at the bottom:
- **Left side**: Wi-Fi shield / Micro-HDMI; **Right side**: USB-C and rear microSD slot.
- The **white triangle** on the top-left inner silkscreen marks **`Pin 1`**; pin numbers increase from left (Wi-Fi side) to right:
  - **Outer row (board edge) = even**: `2, 4, 6, ..., 40`
  - **Inner row (SoC side) = odd**: `1, 3, 5, ..., 39`

```text
  Outer row (edge): [2:5V] [4:5V] [6:GND] [8:NC] [10:NC] [12] [14:GND] [16:RX] [18:TX] [20:GND]
  Inner row (SoC):  [▲1:3V3][3:SDA][5:SCL] [7]   [9:GND] [11] [13]     [15]    [17]    [19]
                     ▲ Wi-Fi side                                                      microSD ►
```

### 3.2 `Radxa ZERO 3W` Pin-by-Pin Wiring Table

| Pin | Position (from left) | Signal / Function | Connects To | Critical Notes |
| :---: | :---: | :--- | :--- | :--- |
| **`Pin 1`** | Inner col 1 | `+3.3V` | `LSM6DS3TR-C` IMU `VCC` | Never plug into outer `Pin 2` (5V) |
| **`Pin 2`** / **`Pin 4`** | Outer col 1 / 2 | `+5.0V` | `UBEC 5V/3A` output red wire | 3-pin plug on `2(NC)/4(red)/6(black)`; **do not power via USB-C simultaneously** |
| **`Pin 3`** | Inner col 2 | `I2C3_SDA_M0` | IMU `SDI` (lower row pin 4) | Enable `Enable I2C3-M0` in `rsetup` |
| **`Pin 5`** | Inner col 3 | `I2C3_SCL_M0` | IMU `SCK` (lower row pin 3) | Paired with `Pin 3` |
| **`Pin 6`** | Outer col 3 | `GND` | `UBEC` output black wire (or IMU `GND`) | Common ground with `Pin 9 / 14 / 20` |
| **`Pin 8 / 10`** | Outer col 4 / 5 | `UART2` debug console | **Leave unconnected** | Reserved for system serial console |
| **`Pin 9`** | Inner col 5 | `GND` | IMU `GND` (if `Pin 6` is used by UBEC) | Dedicated ground pin |
| **`Pin 14`** | Outer col 7 | `GND` | Waveshare adapter UART `GND` | Adjacent to `16 / 18` |
| **`Pin 16`** | Outer col 8 | `UART4_RX_M1` | Waveshare adapter UART **`RX`** | **Straight-through (no crossover)**; native `3.3V` logic |
| **`Pin 18`** | Outer col 9 | `UART4_TX_M1` | Waveshare adapter UART **`TX`** | **Straight-through (no crossover)**; enable `Enable UART4-M1` in `rsetup` |

> **Waveshare `Bus Servo Adapter (A)` Jumper Setting**: Hold the board upright (white servo ports and `TX RX GND` on top, USB-C and green terminal on bottom). Place the two yellow jumpers vertically on the **upper two rows (`A | UART-SERVO` mode)**. Switch back to the lower `B` position only when debugging servos over USB-C from a PC.

### 3.3 Power, Bulk Capacitors, Main Switch & Dual-Leg Servo Bus

| Circuit | From | To | Notes |
| :--- | :--- | :--- | :--- |
| **Battery Positive (`+7.4~8.4V`)** | `NP-F550` holder red wire → `MTS-202` switch | Waveshare green terminal **left `DC+`** | `ON-ON` switch inline on red wire only (center + one side pin) |
| **Battery Negative (`GND`)** | `NP-F550` holder black wire | Waveshare green terminal **right `DC-`** | Direct to `DC-`, bypassing switch |
| **Transient Bulk Capacitors** | 2× `1000µF/16V` electrolytic | Parallel across `DC+` / `DC-` | **Long lead → `DC+`, striped short lead → `DC-`**; insulate carefully |
| **5V Regulator Input** | Waveshare terminal `DC+` / `DC-` | `UBEC 5V/3A` input red / black | Parallel with servo board; **verify `5.0V` output unloaded before plugging into Radxa** |
| **Left Leg Servo Bus** | Waveshare left white `5264-3P` | `ID 1 → 3 → 5 → 7 → 9` | `5264-3P` to `AMP2.0-3P` reversed silicone harness, 1 Mbps |
| **Right Leg Servo Bus** | Waveshare right white `5264-3P` | `ID 2 → 4 → 6 → 8 → 10` | Internally paralleled on board to split current and reduce voltage drop |

### 3.4 Peripheral Overlays & Verification Commands

On `Radxa ZERO 3W`, run `sudo rsetup` → `Overlays` → `Manage overlays`, enable **`Enable I2C3-M0`** and **`Enable UART4-M1`**, reboot, then run:

```bash
# 1. Check device nodes
ls -l /dev/i2c-3 /dev/ttyS4

# 2. Verify LSM6DS3TR-C IMU (expect address 6b/6a and WHO_AM_I 0x0f -> 0x6a)
sudo /usr/sbin/i2cdetect -y 3 && sudo /usr/sbin/i2cget -y 3 0x6b 0x0f

# 3. Verify UART4 bus with all 10 HD-1910 servos (ID 1..10, P/D=32/0)
python3 ~/boxmini_real/scripts/check_servos.py --port /dev/ttyS4 --baud 1000000
```

## 4. References
- [Radxa ZERO 3W Hardware Interface](https://docs.radxa.com/en/zero/zero3/hardware-design/hardware-interface)
- [Waveshare Bus Servo Adapter (A) UART Guide](https://www.waveshare.net/wiki/Bus_Servo_Adapter_(A)#.E9.80.9A.E8.BF.87UART.E6.8E.A7.E5.88.B6)
