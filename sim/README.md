# BoxMini MuJoCo Simulation

English | [中文](./README_zh.md)

The MuJoCo model is generated directly from CAD — do not hand-edit `boxmini.xml` or `scene.xml`. Run from the repository root:

```bash
python3 sim/export_mjcf.py --input data/boxmini/boxmini_v2.FCStd --output sim/v2
```

`--input` is the source `.FCStd` file and `--output` is a target directory. All exported artifacts are written there: `boxmini.xml`, `scene.xml`, `model_report.json`, and `meshes/`. The directory is created automatically if missing; use a dedicated output folder since re-exporting overwrites model files and prunes unreferenced STLs in `meshes/`.

The exporter automatically locates FreeCAD; if installed in a non-default location, pass `--freecadcmd /path/to/freecadcmd`. Relative paths are resolved against the current working directory. No environment variables are required.

The exporter validates the V2 layout against CAD objects (four parametric leg plates and unified feet) and exports at the neutral pose saved in CAD. `model_report.json` records the source file, layout, and exact CAD objects used. V2 joint limits currently inherit earlier sweep values and have not yet been re-validated over full travel.

`boxmini.xml` contains only the standalone robot body (no floor, lighting, or skybox); flat-ground or terrain scenes include it via `<include file="boxmini.xml"/>` (default flat scene: `scene.xml`).

## Where the Model Data Comes From

| Data | Source |
| :--- | :--- |
| Joint axes, servo polarity & neutral pose | Extracted from the 10 servo output horn cylindrical faces, outward normals, and stator/rotor membership in CAD; automatically exports real encoder polarity `ticks_sign (±1)` and `home_ticks=2048` into `<custom>` and `model_report.json` |
| Body mass, CoM & inertia tensors | CAD solids + slicer-calibrated effective densities + lumped point masses for peripherals and wiring |
| Servo `HD-1910-C001` | Feetech M6 identified motor parameters (`vin=7.4V, kt=0.5645, R=2.9665Ω`): 100% duty electromagnetic stall torque `1.4082 N·m`, `max_pwm=0.97` clamped `1.3660 N·m`, `P=32` (`kp=7.3452 N·m/rad`), back-EMF + viscous damping `0.112190 N·m·s/rad`, reflected inertia `0.001827 kg·m²`, dry friction `0.011951 N·m` |
| 3D-printed parts | Volume × per-part effective PETG density calibrated from slicer (0.4 mm nozzle / 3 walls / 5 top & bottom layers / 40% infill) |
| Fasteners | Screw counts defined in `export_mjcf.py`, steel mass estimated from geometry and lumped at the CoM of the pierced printed part |
| Off-the-shelf & non-CAD masses | Battery 102 g, battery holder 12 g, compute/driver/IMU/switch/bearings in `FIXED_MASS_G`; unmodeled UBEC, capacitors, and harnesses in `EXTRA_POINT_MASSES` |
| Colliders & contact friction | 11 rigid bodies, 35 exterior collision geoms (`group=3`, press `4` to toggle; `<mesh maxhullvert="64"/>` + bitmask filtering out intra-leg self-collisions for MuJoCo MJX GPU compatibility): foot sole `7.5 mm` rolling arcs (`friction=0.80`), remaining shells/servos/PCBs use low-friction `0.20` OBBs or convex hulls |
| IMU & bipedal RL sensors | Extracts true CAD `LGA-14L` chip pose `<site name="imu"/>` and foot contact centers `<site name="left_foot" / "right_foot"/>`; built-in 13-channel sensor suite (`imu_gyro`, `imu_acc`, `imu_quat`, `upvector`, `local/global_linvel`, `global_angvel`, and foot positions/velocities/normals) |
| Visual mesh optimization | Automatically strips PCB vias/tiny SMD parts and decimates visual meshes; scene disables shadows, floor reflection, and fog |
| Joint limits | CAD collision sweep results with 5° margin |

Servos are modeled as DC motors: `torque = stall_torque * (duty - omega / no_load_speed)`, `duty = clip(0.163 * P * angle_error, ±0.97)`. See `SERVO` / `CONTACT` at the top of `export_mjcf.py` for active parameters.

Coordinate frame: `+X` forward, `+Y` left, `+Z` up, in meters (CAD uses `+X` left, `-Y` forward, in millimeters).
