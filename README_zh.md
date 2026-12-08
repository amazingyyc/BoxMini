# BoxMini

[English](./README.md) | 中文

仅用 **一台 Mac** 从零打造 10-DoF 双足机器人 —— 涵盖 AI 辅助 CAD 设计、MuJoCo 仿真、SuperMimic sim2real 训练与真机部署全流程。

> [!WARNING]
> **开发中 / 实验性硬件**：当前 `v2` 机械结构仍存在已知缺陷（整体重心偏高、舵机齿轮虚位与结构柔顺性 —— 站立尚可，但行走容易前后倾倒），**暂不建议直接打样复刻**。重新设计的 **BoxMini v3** 正在积极开发中（详见 [5. TODO](#5-todo)）。

> **One Mac 全流程**：整个项目从 3D 结构设计（FreeCAD）、MuJoCo 模型导出、SuperMimic 强化学习训练到导出 ONNX 部署真机，**仅需一台 Mac 即可完成**，无需独立 NVIDIA GPU 服务器或额外 Linux 工作站。

---

## 1. 双足机器人设计（Design Bipedal Robot）

借助 **AI + FreeCAD** 工作流，可以通过自然语言对话直接完成双足机器人的结构设计、装配校验与参数迭代。

- **依赖工具**：
  - [FreeCAD](https://www.freecad.org/) —— 开源参数化 3D CAD 建模软件
  - **Gemini Neon** —— 用于方案设计、结构参数计算与驱动建模
  - [freecad-mcp](https://github.com/neka-nat/freecad-mcp) —— 连接 AI 与 FreeCAD 的 MCP 工具，让 AI 直接读写与操作 CAD 模型
- **模型与硬件清单**：
  - 机械结构 CAD 装配体与标准件：`data/boxmini/`（`boxmini_v2.FCStd`）
  - 主要硬件清单与规格：[`data/HARDWARE_zh.md`](./data/HARDWARE_zh.md)

<p align="center">
  <img src="./img/cad_demo.webp" width="60%" alt="AI-Driven FreeCAD Assembly Demo via freecad-mcp" />
</p>
<p align="center"><em>通过 <code>freecad-mcp</code> 由 AI 驱动的 FreeCAD 逐层装配、爆炸拆解与 360° 展示。</em></p>

---

## 2. 仿真（Simulation）

将 FreeCAD 装配体自动导出为 MuJoCo MJCF 模型，并预览参考动作以确认关节限位、运动学和姿态是否合理。

- **依赖软件**：
  - `FreeCAD`（需可用 `freecadcmd`）
  - `Python 3.10+`、`uv`、`MuJoCo`
- **从 CAD 导出 MuJoCo 模型**：
  ```bash
  python3 sim/export_mjcf.py --input data/boxmini/boxmini_v2.FCStd --output sim/v2
  ```
  导出产物包括 `sim/v2/boxmini.xml`、`sim/v2/scene.xml`、`sim/v2/model_report.json` 及 `meshes/`（详见 [`sim/README_zh.md`](./sim/README_zh.md)）。
- **转换并查看参考动作是否合理**：
  ```bash
  # 1. 将 50 Hz CSV 参考动作转换为 MotionLoader .npz 格式
  uv run sim2real/scripts/csv_to_npz.py --version v2

  # 2. 校验运动学并在 MuJoCo Viewer 中回放检查动作质量
  uv run sim2real/scripts/verify_and_play_npz.py sim2real/data/motions/v2/walk_fwd_medium.npz --play
  ```

<p align="center">
  <img src="./img/sim_walk.webp" width="60%" alt="BoxMini MuJoCo Walking Simulation" />
</p>
<p align="center"><em>步行参考动作在 MuJoCo 中的回放展示。</em></p>

<p align="center">
  <img src="./img/sim_dance.webp" width="60%" alt="BoxMini MuJoCo Dance Simulation" />
</p>
<p align="center"><em>舞蹈参考动作在 MuJoCo 中的回放展示。</em></p>

---

## 3. Sim2Real 与 SuperMimic

基于 [`sim2real/`](./sim2real/)（参考 [SuperMimic](https://github.com/HybridRobotics/supermimic)），在 **一台 Mac** 上直接完成 MuJoCo 世界模型与强化学习跟踪策略训练，并导出用于真机部署的 ONNX 模型包。

- **环境验证**：
  ```bash
  uv run --project sim2real python sim2real/scripts/verify_sim_env.py
  ```
- **SuperMimic 训练与闭环回放**：
  ```bash
  # 单动作冒烟训练（默认 walk_fwd_medium.npz）
  uv run --project sim2real python sim2real/scripts/train_smoke.py

  # 加载训练好的权重在 MuJoCo 中闭环回放
  uv run --project sim2real python sim2real/scripts/train_smoke.py --play
  ```
- **导出 ONNX 真机部署包**：
  ```bash
  uv run --project sim2real --with onnx --with onnxruntime python sim2real/scripts/export_onnx.py \
      --ckpt sim2real/logs/<run_name>/checkpoint.pt \
      --out sim2real/logs/<run_name>/deploy
  ```
  完整训练路线详见 [`sim2real/README_zh.md`](./sim2real/README_zh.md)。

<p align="center">
  <img src="./img/sim2real_tracking.webp" width="60%" alt="BoxMini SuperMimic Policy Tracking vs Reference Motion" />
</p>
<p align="center"><em>MuJoCo 中 SuperMimic 闭环策略驱动（实体）与参考动作（青色虚影）同屏对比。</em></p>

---

## 4. 真机验证（Real）

真机基于 **Radxa ZERO 3W + 10 颗飞特 HD-1910 总线舵机 + LSM6DS3TR-C IMU**，以 50 Hz 运行导出的 ONNX 策略（无需 PyTorch / MuJoCo 依赖）。

- **接线与系统配置**：参考 [`real/README_zh.md`](./real/README_zh.md) 完成 40Pin 接线、IMU 坐标系对齐以及通过 `rsetup` 开启 `I2C3-M0` 与 `UART4-M1`。
- **真机逐步验证流程**（在 Radxa ZERO 3W 上按顺序执行）：
  1. **扫描舵机总线**：`python3 real/scripts/check_servos.py --port /dev/ttyS4 --baud 1000000`
  2. **核对 IMU 轴向与重力极性**：`python3 real/scripts/test_imu.py`
  3. **标定站立零位**：`python3 real/scripts/calibrate_zero.py`（必要时用 `trim_zero.py` 微调）
  4. **悬空单关节方向与限位测试**：`python3 real/scripts/test_joints.py`
  5. **干跑与闭环部署**：先运行 `python3 real/scripts/deploy_policy.py --model-dir <deploy_dir> --dry-run` 在断力矩状态下确认控制周期延迟与观测无误，再去掉 `--dry-run` 开启力矩进行实机测试。

<p align="center">
  <img src="./img/real_test.webp" width="40%" alt="BoxMini Real Robot Standing and Walking Demo" />
</p>
<p align="center"><em>真机站立与行走动作演示。</em></p>

---

## 5. TODO

- **当前设计（`v2`）的已知问题**：
  - 整体机身偏高、重心过高，简单站立时上身的轻微摆动就会导致 IMU 读数大幅波动。
  - 叠加舵机齿轮虚位、3D 打印误差以及结构非绝对刚体等因素，虽然维持站立还可以，但行走时非常容易前后倾倒。
- **下一步计划**：
  - 重新设计双足机器人机械结构，降低整体高度与重心 —— **BoxMini v3** 正在设计开发中。

---

## 致谢（Acknowledgements）

- `sim2real/` 中的世界模型与动作跟踪训练流程参考并适配自 [SuperMimic](https://github.com/HybridRobotics/supermimic)。
- 基于 [FreeCAD](https://www.freecad.org/)、[freecad-mcp](https://github.com/neka-nat/freecad-mcp) 与 [MuJoCo](https://mujoco.org/) 构建。

---

## License

Copyright (c) 2026 amazingyyc. 本项目采用 [CC BY-NC-SA 4.0](./LICENSE)（署名-非商业性使用-相同方式共享 4.0 国际）协议开源。
