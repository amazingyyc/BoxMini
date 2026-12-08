# BoxMini 真机部署注意事项

[English](./README.md) | 中文

## 1. IMU (`LSM6DS3TR-C` / `LGA-14L`) 坐标轴与极性对齐

仿真 `sim/v2/boxmini.xml` 中的 `<site name="imu"/>` 已直接对齐机身坐标系 `base_link`（**+X 朝前、+Y 朝左、+Z 朝上**），但 `data/boxmini/boxmini_v2.FCStd` 中底盘中心的 `LGA-14L` 芯片实物相对机身绕 `+Z` 旋转了 `+90°`。

真机读取 `LSM6DS3TR-C` 原始寄存器 `(x_chip, y_chip, z_chip)` 后，**不能原样直接输入策略网络**，必须先映射到机身坐标系：

```python
# CAD 装配基准映射：LGA-14L 芯片坐标系 -> base_link (+X前, +Y左, +Z上)
gx_body = -gy_chip   # 绕 +X 滚转角速度 (rad/s)
gy_body =  gx_chip   # 绕 +Y 俯仰角速度 (rad/s)
gz_body =  gz_chip   # 绕 +Z 偏航角速度 (rad/s)

ax_body = -ay_chip
ay_body =  ax_chip
az_body =  az_chip
```

### 重力投影 `projected_gravity` 符号约定
- `sim2real` 中 `projected_gravity = R_body^T @ [0, 0, -1]`（单位向量，指向地心）。
- **注意区分加速度计比力符号**：MEMS 加速度计静置平放时测得向上支撑比力 `a_body ≈ [0, 0, +1g]`，而策略需要的 `projected_gravity` 平放时为 **`[0, 0, -1]`**。姿态解算（Mahony / Madgwick / 互补滤波）输出四元数 `q_body` 后，应按 `R(q_body)^T @ [0, 0, -1]` 计算。

### 上电闭环前必做手扶核对表（断开舵机动力测观测）

| 手扶动作 | `base_ang_vel` | `projected_gravity` |
| :--- | :--- | :--- |
| 水平静置 | `[0, 0, 0]` | `[0, 0, -1]` |
| 低头前倾 (绕 `+Y` 正转) | `gy > 0` | `gx > 0` (`[+sinθ, 0, -cosθ]`) |
| 抬头后仰 (绕 `+Y` 反转) | `gy < 0` | `gx < 0` (`[-sinθ, 0, -cosθ]`) |
| 向右横滚 (绕 `+X` 正转) | `gx > 0` | `gy < 0` (`[0, -sinφ, -cosφ]`) |
| 向左横滚 (绕 `+X` 反转) | `gx < 0` | `gy > 0` (`[0, +sinφ, -cosφ]`) |
| 向左偏航 (绕 `+Z` 正转) | `gz > 0` | `[0, 0, -1]` |

> 直观口诀：`projected_gravity` 指向地心——**机头朝下则 `+X` 分量为正（`gx > 0`），左侧朝下则 `+Y` 分量为正（`gy > 0`）**。

---

## 2. 舵机 (`HD-1910`) 关节顺序与编码器极性映射

策略输出的 10 维关节顺序及实机飞特编码器（`0..4095`，中位 `2048`，`651.8986 ticks/rad`）映射必须与 `sim/v2/boxmini.xml` 的 `<custom>` 段一致：

`goal_ticks = 2048 + ticks_sign * round(q_rad * 651.8986)`

| 索引 | 关节名 | ID | `ticks_sign` | 软限位 (deg) |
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

- **控制参数对齐**：飞特寄存器需确认 `P = 32`、`D = 0`（对应仿真 `kp = 7.345 N·m/rad`），站立零位标定写入 `Homing_Offset` 使直立姿态读数为 `2048`。
- **50 Hz 动作低通滤波对齐**：仿真启用了一阶 EMA 低通（`action_ema_alpha = 0.6`），真机 50 Hz 推理循环需保持一致：`u = 0.6 * clip(raw_action, -4, 4) + 0.4 * prev_u`，用 `q_rad = q_default + 0.5 * u` 下发舵机，并将 `u` 写入下一帧观测历史的 `actions` 槽位。
- **机械余量提醒**：`hip_roll` 内收（左 `-39°` / 右 `+39°`）距双脚互碰仅约 `1°`，`ankle` 背屈（`-95°`）距硬干涉仅约 `2°`，真机下发前务必对 `goal_ticks` 做限幅裁剪。

---

## 3. 硬件接线与 Pin 引脚对照

### 3.1 `Radxa ZERO 3W` 40Pin 物理定位

将主板**正面朝上**（RK3566 芯片与 Wi-Fi 金属屏蔽罩朝向自己），**40Pin 排针在上方**、Micro-HDMI 与两个 USB-C 口在下方：
- **左侧**为 Wi-Fi 屏蔽罩 / Micro-HDMI，**右侧**为 USB-C 与背面 TF 卡槽；
- 正面最左侧内排丝印 **白色小三角** 指向 **`Pin 1`**，编号从左（Wi-Fi 侧）往右递增：
  - **靠外排（贴板边）= 偶数**：`2, 4, 6, ..., 40`
  - **靠内排（靠芯片）= 奇数**：`1, 3, 5, ..., 39`

```text
  靠外排(贴板边): [2:5V] [4:5V] [6:GND] [8:禁] [10:禁] [12] [14:GND] [16:RX] [18:TX] [20:GND]
  靠内排(靠芯片): [▲1:3V3][3:SDA][5:SCL] [7]    [9:GND] [11] [13]     [15]    [17]    [19]
                   ▲ Wi-Fi 侧                                                         TF卡侧 ►
```

### 3.2 `Radxa ZERO 3W` 逐脚接线表

| 物理脚 | 位置（从左数） | 信号 / 功能 | 连接到 | 关键注意 |
| :---: | :---: | :--- | :--- | :--- |
| **`Pin 1`** | 内排第 1 列 | `+3.3V` | `LSM6DS3TR-C` IMU `VCC` | 严禁误插外排 `Pin 2` (5V) |
| **`Pin 2`** / **`Pin 4`** | 外排第 1 / 2 列 | `+5.0V` | `UBEC 5V/3A` 输出红线 | 3 孔舵机头插 `2(空)/4(红)/6(黑)`；**勿与 USB-C 同时供电** |
| **`Pin 3`** | 内排第 2 列 | `I2C3_SDA_M0` | IMU `SDI` (下排第 4 针) | `rsetup` 开启 `Enable I2C3-M0` |
| **`Pin 5`** | 内排第 3 列 | `I2C3_SCL_M0` | IMU `SCK` (下排第 3 针) | 与 `Pin 3` 成对 |
| **`Pin 6`** | 外排第 3 列 | `GND` | `UBEC` 输出黑线（或 IMU `GND`） | 与 `Pin 9 / 14 / 20` 内部共地 |
| **`Pin 8 / 10`** | 外排第 4 / 5 列 | `UART2` 调试口 | **悬空勿接** | 系统串口控制台占用 |
| **`Pin 9`** | 内排第 5 列 | `GND` | IMU `GND`（若 `Pin 6` 被 UBEC 占用） | 独立占针不冲突 |
| **`Pin 14`** | 外排第 7 列 | `GND` | 微雪驱动板串口 `GND` | 与 `16 / 18` 连续三针 |
| **`Pin 16`** | 外排第 8 列 | `UART4_RX_M1` | 微雪驱动板串口 **`RX`** | **直连不交叉**；原生 `3.3V` 逻辑 |
| **`Pin 18`** | 外排第 9 列 | `UART4_TX_M1` | 微雪驱动板串口 **`TX`** | **直连不交叉**；`rsetup` 开启 `Enable UART4-M1` |

> **微雪 `Bus Servo Adapter (A)` 跳线帽设置**：将板子立起（白色舵机口与 `TX RX GND` 在上、USB-C 与绿色端子在下），右侧 2 个黄色跳线帽必须竖插在**靠上两排针（`A | UART-SERVO` 档）**；仅用电脑 USB-C 调试舵机时才拨回下方 `B` 档。

### 3.3 电源、电容、总开关与双腿舵机总线接线

| 回路 | 起点 | 终点 | 注意事项 |
| :--- | :--- | :--- | :--- |
| **电池正极 (`+7.4~8.4V`)** | `NP-F550` 电池仓红线 → `MTS-202` 总开关 | 微雪绿端子 **左孔 `DC+`** | `ON-ON` 开关仅串在红线（接中脚+一侧脚，另一侧空置） |
| **电池负极 (`GND`)** | `NP-F550` 电池仓黑线 | 微雪绿端子 **右孔 `DC-`** | 不经过总开关，直接入右孔 |
| **瞬态滤波电容** | 2 颗 `1000µF/16V` 电解电容 | 并入绿端子 `DC+` / `DC-` | **无条长脚→`DC+`，灰白条短脚→`DC-`**，严禁反接并做好绝缘 |
| **降压模块输入** | 微雪绿端子 `DC+` / `DC-` | `UBEC 5V/3A` 输入红 / 黑线 | 与驱动板并联取电；**首次合开关先悬空量输出确认为 `5.0V` 再插主板** |
| **左腿舵机总线** | 微雪左白色 `5264-3P` 口 | `ID 1 → 3 → 5 → 7 → 9` | `5264-3P` 转 `AMP2.0-3P` 双头反向硅胶线，1 Mbps |
| **右腿舵机总线** | 微雪右白色 `5264-3P` 口 | `ID 2 → 4 → 6 → 8 → 10` | 与左口板内并联，分流减压降 |

### 3.4 系统外设配置与验证命令

在 `Radxa ZERO 3W` 上执行 `sudo rsetup` → `Overlays` → `Manage overlays`，勾选 **`Enable I2C3-M0`** 与 **`Enable UART4-M1`** 并重启，随后运行：

```bash
# 1. 检查设备节点
ls -l /dev/i2c-3 /dev/ttyS4

# 2. 验证 LSM6DS3TR-C IMU（扫见 6b/6a 且 0x0f 返回 0x6a）
sudo /usr/sbin/i2cdetect -y 3 && sudo /usr/sbin/i2cget -y 3 0x6b 0x0f

# 3. 验证 UART4 直驱 10 颗 HD-1910 舵机（ID 1..10, P/D=32/0）
python3 ~/boxmini_real/scripts/check_servos.py --port /dev/ttyS4 --baud 1000000
```

## 4. Ref
- [radxa](https://docs.radxa.com/en/zero/zero3/hardware-design/hardware-interface)
- [waveshare](https://www.waveshare.net/wiki/Bus_Servo_Adapter_(A)#.E9.80.9A.E8.BF.87UART.E6.8E.A7.E5.88.B6)
