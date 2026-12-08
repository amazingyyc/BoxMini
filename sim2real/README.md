# BoxMini SuperMimic Training Roadmap

English | [中文](./README_zh.md)

1. **Step 1: Reference Motion Conversion & Verification**
   Convert the 50 Hz CSV reference motions under `sim/motion/boxmini_v2/` into the MotionLoader `.npz` format (`sim2real/data/motions/v2/`, including model version and kinematics verification metadata), then replay in MuJoCo to confirm whole-body trajectories are valid.

2. **Step 2: Environment Setup & Verification**
   Install dependencies via `uv`, wire `sim/v2/scene.xml` and the converted motions into `BoxMiniSimEnv`, and verify parallel environment reset, stepping, and state readouts.

3. **Step 3: Single-Clip Smoke Training**
   Train the world model + policy end-to-end on a single basic walking clip to verify BoxMini converges and tracks the reference motion cleanly.

4. **Step 4: Multi-Clip Joint Training**
   Train a unified multi-skill policy across the full motion library.

5. **Step 5: Evaluation & ONNX Export**
   Evaluate tracking performance across clips and export the final ONNX + NumPy deployment bundle for onboard inference.
