# BoxMini

English | [中文](./README_zh.md)

Build a 10-DoF bipedal robot from scratch on **one Mac** — from AI-assisted CAD design and MuJoCo simulation to SuperMimic sim2real training and real-robot deployment.

> [!WARNING]
> **Work in Progress / Experimental Hardware**: The current `v2` mechanical design still has known structural limitations (high center of mass, gear backlash, and compliance — standing works, but walking is unstable and prone to pitching forward/backward). **Not recommended for direct fabrication yet.** A redesigned **BoxMini v3** is actively under development (see [5. TODO](#5-todo)).

> **One Mac End-to-End Workflow**: Everything from 3D mechanical design (FreeCAD), MuJoCo model export, and SuperMimic RL training to ONNX export for real-robot deployment runs on **one Mac** — no dedicated NVIDIA GPU server or separate Linux workstation required.

---

## 1. Design Bipedal Robot

With an **AI + FreeCAD** workflow, you can design, assemble, and iterate on your own custom bipedal robot directly through natural language.

- **Dependencies**:
  - [FreeCAD](https://www.freecad.org/) — open-source parametric 3D CAD modeler
  - **Gemini Neon** — AI-assisted mechanical design, parameter sizing, and CAD modeling
  - [freecad-mcp](https://github.com/neka-nat/freecad-mcp) — MCP server connecting AI directly to FreeCAD
- **CAD Models & Hardware**:
  - Mechanical CAD assemblies and standard parts: `data/boxmini/` (`boxmini_v2.FCStd`)
  - Core hardware list and specs: [`data/HARDWARE.md`](./data/HARDWARE.md)

<p align="center">
  <img src="./img/cad_demo.webp" width="60%" alt="AI-Driven FreeCAD Assembly Demo via freecad-mcp" />
</p>
<p align="center"><em>AI-driven FreeCAD assembly, exploded view, and 360° inspection via <code>freecad-mcp</code>.</em></p>

---

## 2. Simulation

Export the FreeCAD assembly into a MuJoCo MJCF model and inspect reference motions to verify joint limits, kinematics, and balance.

- **Dependencies**:
  - `FreeCAD` (with `freecadcmd` available)
  - `Python 3.10+`, `uv`, `MuJoCo`
- **Export CAD to MuJoCo**:
  ```bash
  python3 sim/export_mjcf.py --input data/boxmini/boxmini_v2.FCStd --output sim/v2
  ```
  This generates `sim/v2/boxmini.xml`, `sim/v2/scene.xml`, `sim/v2/model_report.json`, and `meshes/` (see [`sim/README.md`](./sim/README.md) for details).
- **Convert & Inspect Reference Motions**:
  ```bash
  # 1. Convert 50 Hz CSV reference motions to MotionLoader .npz files
  uv run sim2real/scripts/csv_to_npz.py --version v2

  # 2. Verify kinematics and replay in MuJoCo Viewer to check motion quality
  uv run sim2real/scripts/verify_and_play_npz.py sim2real/data/motions/v2/walk_fwd_medium.npz --play
  ```

<p align="center">
  <img src="./img/sim_walk.webp" width="60%" alt="BoxMini MuJoCo Walking Simulation" />
</p>
<p align="center"><em>Walking reference motion replayed in MuJoCo.</em></p>

<p align="center">
  <img src="./img/sim_dance.webp" width="60%" alt="BoxMini MuJoCo Dance Simulation" />
</p>
<p align="center"><em>Groove dance reference motion replayed in MuJoCo.</em></p>

---

## 3. Sim2Real & SuperMimic

Train the world model and RL tracking policy in MuJoCo under [`sim2real/`](./sim2real/) (based on [SuperMimic](https://github.com/HybridRobotics/supermimic)) directly on **one Mac**, then export an ONNX bundle for onboard deployment.

- **Verify the Simulation Environment**:
  ```bash
  uv run --project sim2real python sim2real/scripts/verify_sim_env.py
  ```
- **Train & Replay with SuperMimic**:
  ```bash
  # Single-clip smoke training (defaults to walk_fwd_medium.npz)
  uv run --project sim2real python sim2real/scripts/train_smoke.py

  # Replay the trained checkpoint closed-loop in MuJoCo
  uv run --project sim2real python sim2real/scripts/train_smoke.py --play
  ```
- **Export ONNX Deployment Bundle**:
  ```bash
  uv run --project sim2real --with onnx --with onnxruntime python sim2real/scripts/export_onnx.py \
      --ckpt sim2real/logs/<run_name>/checkpoint.pt \
      --out sim2real/logs/<run_name>/deploy
  ```
  See [`sim2real/README.md`](./sim2real/README.md) for the full training roadmap.

<p align="center">
  <img src="./img/sim2real_tracking.webp" width="60%" alt="BoxMini SuperMimic Policy Tracking vs Reference Motion" />
</p>
<p align="center"><em>Closed-loop SuperMimic policy rollout (solid) vs. reference motion (cyan ghost) in MuJoCo.</em></p>

---

## 4. Real

The physical robot runs on a **Radxa ZERO 3W + 10× Feetech HD-1910 bus servos + LSM6DS3TR-C IMU**, executing the exported ONNX policy at 50 Hz with zero PyTorch/MuJoCo dependency.

- **Wiring & System Setup**: Follow [`real/README.md`](./real/README.md) for 40-pin wiring, IMU frame alignment, and enabling `I2C3-M0` / `UART4-M1` via `rsetup`.
- **Hardware Verification Checklist** (run in order on Radxa ZERO 3W):
  1. **Scan servo bus**: `python3 real/scripts/check_servos.py --port /dev/ttyS4 --baud 1000000`
  2. **Verify IMU axes & gravity polarity**: `python3 real/scripts/test_imu.py`
  3. **Calibrate zero stance**: `python3 real/scripts/calibrate_zero.py` (fine-tune with `trim_zero.py` if needed)
  4. **Suspended per-joint direction & limit check**: `python3 real/scripts/test_joints.py`
  5. **Dry-run & closed-loop deployment**: Run `python3 real/scripts/deploy_policy.py --model-dir <deploy_dir> --dry-run` first to verify loop timing and observations with torque off, then drop `--dry-run` to enable torque for real-world testing.

<p align="center">
  <img src="./img/real_test.webp" width="40%" alt="BoxMini Real Robot Standing and Walking Demo" />
</p>
<p align="center"><em>Real-robot standing and walking demonstration.</em></p>

---

## 5. TODO

- **Known Limitations in Current Design (`v2`)**:
  - The overall robot is too tall with a high center of mass (CoM), so even slight upper-body sway during standing produces large fluctuations in IMU readings.
  - Combined with servo gear backlash, 3D-printing tolerances, and structural compliance (non-ideal rigid body), the robot can maintain a standing stance reasonably well, but tends to pitch forward or backward easily while walking.
- **Next Steps**:
  - Redesign the bipedal robot mechanical structure with a lower profile and lower CoM — **BoxMini v3** is currently under design and development.

---

## Acknowledgements

- The world-model & motion-tracking training pipeline in `sim2real/` is inspired by and adapted from [SuperMimic](https://github.com/HybridRobotics/supermimic).
- Built with [FreeCAD](https://www.freecad.org/), [freecad-mcp](https://github.com/neka-nat/freecad-mcp), and [MuJoCo](https://mujoco.org/).

---

## License

Copyright (c) 2026 amazingyyc. Licensed under [CC BY-NC-SA 4.0](./LICENSE) (Attribution-NonCommercial-ShareAlike 4.0 International).
