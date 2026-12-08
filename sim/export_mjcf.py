"""从 FreeCAD 原始文件导出 MuJoCo 模型、场景、网格与报告。

    python3 sim/export_mjcf.py --input data/boxmini/boxmini_v2.FCStd --output /tmp/boxmini-v2
"""
import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import traceback
from pathlib import Path


MAC_FREECADCMD = Path("/Applications/FreeCAD.app/Contents/Resources/bin/freecadcmd")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="从 FreeCAD 导出 BoxMini 的 MuJoCo 模型")
    parser.add_argument("--input", required=True, type=Path, help="输入 .FCStd 文件（V2）")
    parser.add_argument("--output", required=True, type=Path, help="保存所有导出文件的目录")
    parser.add_argument("--freecadcmd", help="FreeCAD 命令行程序路径（仅在自动找不到时需要）")
    args = parser.parse_args(argv)
    args.input = args.input.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not args.input.is_file() or args.input.suffix.lower() != ".fcstd":
        parser.error(f"--input 必须是存在的 .FCStd 文件：{args.input}")
    if args.output.exists() and not args.output.is_dir():
        parser.error(f"--output 必须是目录：{args.output}")
    return parser, args


def run_with_freecad():
    parser, args = parse_args(sys.argv[1:])
    runner = (shutil.which(os.path.expanduser(args.freecadcmd)) if args.freecadcmd else
              shutil.which("freecadcmd") or shutil.which("FreeCADCmd") or
              shutil.which(str(MAC_FREECADCMD)))
    if not runner:
        parser.error("找不到 FreeCAD 命令行程序，请用 --freecadcmd 指定路径。")
    # FreeCAD 只接收一个 --pass 值；保留带空格、引号等字符的路径。
    forwarded = shlex.join(["--input", str(args.input), "--output", str(args.output)])
    return subprocess.run([runner, str(Path(__file__).resolve()), f"--pass={forwarded}"],
                          stdin=subprocess.DEVNULL).returncode


if __name__ == "__main__":
    # 普通 Python 负责参数解析，FreeCAD 内嵌 Python 负责 CAD 几何操作。
    try:
        import FreeCAD
    except ModuleNotFoundError as exc:
        if exc.name != "FreeCAD":
            raise
        raise SystemExit(run_with_freecad())


import FreeCAD
import MeshPart
import numpy as np
import Part

# ==============================================================================
# 1. 全局仿真与接触超参数
# ==============================================================================
SIM = {
    "timestep": 0.002,              # 物理步长 [s] (500 Hz；配合 50 Hz 控制外环 decimation=10)
    "integrator": "implicitfast",   # 隐式快速积分器 (兼容 CPU MuJoCo 与 GPU MJX)
    "disable_eulerdamp": True,      # 关闭额外隐式欧拉阻尼，避免与电机反电动势阻尼重复叠加
    "maxhullvert": 64,              # 对齐 MuJoCo MJX GPU 并行要求：每个网格凸包顶点数上限 64
}

CONTACT = {
    # 接触优先级链：sole(0) < floor(1) < body_collision(2)
    # 1) 脚底踩地面 (0 vs 1)：听 floor，默认 0.80，且 RL 随机修改地面摩擦 (如冰面 0.1) 直接生效
    # 2) 机身/脚耳擦地 (2 vs 1) 或 脚底蹭对侧腿外壳 (0 vs 2)：均听外壳低摩擦 0.20，顺滑不绊腿
    "sole_friction": (0.80, 0.005, 0.0001),  # 足底摩擦：(滑动, 扭转, 滚动)
    "sole_solref": (0.02, 1.0),              # 足底接触软化 (timeconst, dampratio)
    "sole_solimp": (0.90, 0.95, 0.001),      # 足底阻抗包络 (dmin, dmax, width)
    "sole_condim": 3,                        # 足底三维摩擦接触
    "sole_priority": 0,                      # 足底优先级 0 (低于 floor=1，支持地面摩擦域随机化)
    "floor_priority": 1,                     # 地面优先级 1 (对齐 Open_Duck_Playground scene_flat_terrain.xml)
    "sole_slice_mm": 7.5,                    # 仅截取脚底 R7.5mm 滚动弧及平底区作为 sole_collision
    "body_condim": 3,                        # 外廓碰撞体启用轻量滑动接触 (兼容倒地与起身)
    "body_friction": (0.20, 0.005, 0.0001),  # PETG 外壳/舵机擦地与自碰低摩擦系数 (防粘滞)
    "body_priority": 2,                      # 外壳优先级 2 (高于 floor=1 与 sole=0，防擦地粘滞与防脚底绊腿)
}

# 外廓碰撞白名单：保留全部外露结构件、10 颗舵机、电池/仓与前后外露电路板 (仅剔除内部埋入式轴承/铜柱/夹层 IMU)
COLLISION_PARTS = {
    "Hip_Top_Plate", "Trunk_Base", "Servo_Hip_Top", "L_Servo_Hip_Top",
    "Battery_NP_F550", "Battery_Holder_NP_F", "ZREO_3W", "PCB", "_3221_Mini_Panel_Mount_Switch_v2",
    "L_Hip_Yaw_Bracket", "L_Hip_Roll_Plate", "L_Servo_Hip_Yaw",
    "Hip_Yaw_Bracket", "R_Hip_Roll_Plate", "Servo_Hip_Yaw",
    "Left_Hip_Roll_col0", "Left_Hip_Roll_col1",
    "Right_Hip_Roll_col0", "Right_Hip_Roll_col1",
    "L_Thigh_Plate", "L_Servo_J3_Hip", "L_Servo_J4_Knee",
    "Thigh_Plate", "Servo_J3_Hip", "Servo_J4_Knee",
    "L_Shank_Plate", "L_Servo_J5_Ankle",
    "Shank_Plate", "Servo_J5_Ankle",
    "Left_Foot_sole_col", "Left_Foot_ear0_col", "Left_Foot_ear1_col",
    "Right_Foot_sole_col", "Right_Foot_ear0_col", "Right_Foot_ear1_col",
}

# 用解析有向包围盒 (OBB box 原语) 替代网格凸包的规则长方体部件 (10 颗舵机 + 电池/电池仓 + 外露电路板/开关)
BOX_COLLISION_PARTS = {
    "Battery_NP_F550", "Battery_Holder_NP_F", "ZREO_3W", "PCB", "_3221_Mini_Panel_Mount_Switch_v2",
    "Servo_Hip_Top", "L_Servo_Hip_Top", "Servo_Hip_Yaw", "L_Servo_Hip_Yaw",
    "Servo_J3_Hip", "L_Servo_J3_Hip", "Servo_J4_Knee", "L_Servo_J4_Knee",
    "Servo_J5_Ankle", "L_Servo_J5_Ankle",
}

# ==============================================================================
# 2. 舵机 (飞特 Feetech HD-1910-C001, 7.4V) 原始 M6 辨识物理与编码器参数
# ==============================================================================
_KT, _R, _VIN = 0.5644993, 2.9664762, 7.4
SERVO = {
    "mass_g": 21.0,                     # 单颗舵机质量 [g] (规格书 21 ± 2 g)
    "vin_v": _VIN,                      # 供电电压 [V] (2S 标称 7.4V)
    "kt_nm_a": _KT,                     # 飞特 M6 辨识转矩常数 [N·m/A] (反射至输出端)
    "r_ohm": _R,                        # 飞特 M6 辨识电枢电阻 [Ω]
    "stall_torque_nm": _KT * _VIN / _R, # 100% 占空比零速电磁堵转力矩 [N·m] (≈ 1.4082)
    "rated_torque_nm": 0.363,           # 额定连续力矩 [N·m] (规格书 3.7 kg·cm)
    "armature_kgm2": 0.001827386,       # 飞特 M6 辨识转子反射惯量 [kg·m²]
    "friction_base_nm": 0.0119507,      # 飞特 M6 辨识基础库仑干摩擦 [N·m] (静态 XML <joint frictionloss>)
    "friction_viscous_nms_rad": 0.0047672,  # 飞特 M6 辨识粘滞摩擦系数 [N·m·s/rad]
    "command_delay_s": 0.000978,        # 飞特 M6 辨识通信与控制延迟 [s] (供 RL 环境读取建模)
    "max_duty": 0.97,                   # 固件 H 桥最大占空比限幅 (±0.97)
    "duty_per_rad_per_p": 0.163,        # 固件比例系数：duty = clip(0.163 * P * error_rad, ±0.97)
    "p_gain": 32,                       # 飞特 M6 专用控制器与出厂默认寄存器 P=32 (kp ≈ 7.3452 N·m/rad)
    "d_gain": 0,                        # 专用控制器默认 D=0
    "encoder_resolution": 4096,         # 12-bit 磁编码器单圈脉冲数 (0..4095, 0.08789 deg/tick)
    "home_raw_ticks": 2048,             # CAD 站立零位对应的舵机中位刻度 (配合 Homing_Offset 寄存器标定归零)
    # 飞特 STS/SMS/HD 默认 (Phase bit0=0)：正视输出舵盘时，顺时针(CW)编码器值增大 -> 右手定则绕外法向为 -1
    "horn_ccw_ticks_sign": -1,
}

KP = SERVO["duty_per_rad_per_p"] * SERVO["p_gain"] * SERVO["stall_torque_nm"]
FORCE_LIMIT = SERVO["max_duty"] * SERVO["stall_torque_nm"]
BACK_EMF_DAMPING = (SERVO["kt_nm_a"] ** 2) / SERVO["r_ohm"]
JOINT_DAMPING = BACK_EMF_DAMPING + SERVO["friction_viscous_nms_rad"]

# ==============================================================================
# 3. 质量、3D 切片等效密度、未入 CAD 外设与线束配重超参数
# ==============================================================================
# 按 0.4mm 喷嘴 / 3 层壁厚 / 5 层顶底 / 40% 填充 / PETG (1.27 g/cm³) 切片标定的各打印件等效密度 [g/cm³]
PRINTED_EFF_DENSITY_G_CM3 = {
    "Hip_Top_Plate": 0.991,             # 一体式髋躯干主支架 (78.0% 等效实心率)
    "Trunk_Base": 1.020,                # 躯干下底座 (80.3% 等效实心率)
    "L_Hip_Yaw_Bracket": 1.200,         # 左髋高架连接板 (94.5% 等效实心率)
    "Hip_Yaw_Bracket": 1.200,           # 右髋高架连接板
    "L_Hip_Roll_Plate": 1.178,          # 左髋横滚轴承压板 (92.7% 等效实心率)
    "R_Hip_Roll_Plate": 1.178,          # 右髋横滚轴承压板
    "Left_Hip_Roll": 1.110,             # 左髋 roll 件 (87.4% 等效实心率)
    "Right_Hip_Roll": 1.110,            # 右髋 roll 件
    "L_Thigh_Plate": 1.035,             # 左大腿加固板 (81.5% 等效实心率)
    "Thigh_Plate": 1.035,               # 右大腿加固板
    "L_Shank_Plate": 0.990,             # 左膝踝 70mm 走线连接板 (78.0% 等效实心率)
    "Shank_Plate": 0.990,               # 右膝踝 70mm 走线连接板
    "Left_Foot": 1.209,                 # 左脚掌一体式 U 型壳 (95.2% 等效实心率)
    "Right_Foot": 1.209,                # 右脚掌一体式 U 型壳
}
DEFAULT_PRINTED_DENSITY_G_CM3 = 1.050   # 新增未标定打印件的回退等效密度 [g/cm³]

# 标准外购件固定质量 [g]
FIXED_MASS_G = {
    "Battery_NP_F550": 102.0,           # NP-F550 2S 锂电池
    "Battery_Holder_NP_F": 12.0,        # 通用型带线电池扣座
    "ZREO_3W": 12.0,                    # Radxa ZERO 3W 主控板 (含排针)
    "PCB": 12.0,                        # 微雪串口总线舵机驱动板 Adapter (A)
    "Adafruit_LSM6DSOX_v1": 2.0,        # LSM6DS3TR-C 六轴 IMU 模块
    "_3221_Mini_Panel_Mount_Switch_v2": 5.0,  # MTS-202 迷你摇头总开关
}
BEARING_MASS_G = 3.0                    # ET2216 (16×22×4 mm) 薄壁深沟球轴承 [g]
BRASS_G_CM3 = 8.5                       # M2 双通黄铜柱密度 [g/cm³]

# 尚未装入 CAD 的硬件模块与全机线束配重质点 (CAD 坐标 [x, y, z] mm：+X 左, -Y 前, +Z 上)
EXTRA_POINT_MASSES = {
    "base_link": [
        {"name": "UBEC_5V_3A", "mass_g": 8.0, "pos_cad_mm": [-22.75, -13.00, 49.40]},
        {"name": "Capacitor_1000uF_1", "mass_g": 2.0, "pos_cad_mm": [33.70, 27.50, 63.50]},
        {"name": "Capacitor_1000uF_2", "mass_g": 2.0, "pos_cad_mm": [33.70, 27.50, 75.80]},
        {"name": "Trunk_Wiring_Harness", "mass_g": 22.0, "pos_cad_mm": [0.00, 6.00, 50.00]},
    ],
    "l_hip_yaw_link": [{"name": "L_Hip_Servo_Cable", "mass_g": 2.5, "pos_cad_mm": [29.50, 5.00, 12.00]}],
    "r_hip_yaw_link": [{"name": "R_Hip_Servo_Cable", "mass_g": 2.5, "pos_cad_mm": [-29.50, 5.00, 12.00]}],
    "l_thigh_link": [{"name": "L_Thigh_Servo_Cable", "mass_g": 3.5, "pos_cad_mm": [62.00, 10.00, -18.00]}],
    "r_thigh_link": [{"name": "R_Thigh_Servo_Cable", "mass_g": 3.5, "pos_cad_mm": [-62.00, 10.00, -18.00]}],
    "l_shank_link": [{"name": "L_Shank_Servo_Cable", "mass_g": 2.5, "pos_cad_mm": [50.00, 16.00, -65.00]}],
    "r_shank_link": [{"name": "R_Shank_Servo_Cable", "mass_g": 2.5, "pos_cad_mm": [-50.00, 16.00, -65.00]}],
}

# 螺丝单重估算 [g] 与各宿主打印件上的螺丝数量 (对齐 data/HARDWARE.md 紧固件明细)
SCREW_G = {
    "M2x5_cap": 0.26, "M2x8_cap": 0.32, "M2x5_csk": 0.14, "M2x8_csk": 0.21,
    "M2x5_tap": 0.20, "M2.5x6_tap": 0.35, "M2.5x6_csk": 0.28, "M3x6_csk_nut": 0.80,
}
SCREWS = {
    "Hip_Top_Plate": {"M2x5_cap": 4, "M2x8_csk": 4, "M2x5_tap": 2, "M2.5x6_tap": 8, "M3x6_csk_nut": 2, "M2x5_csk": 2},
    "Trunk_Base": {"M2x5_csk": 6, "M2x5_cap": 4},
}
for _p, _hip, _rp in (("L_", "Left", "L_"), ("", "Right", "R_")):
    SCREWS[_p + "Hip_Yaw_Bracket"] = {"M2x8_cap": 4, "M2x5_cap": 4}
    SCREWS[_rp + "Hip_Roll_Plate"] = {"M2x5_csk": 2, "M2x5_cap": 2}
    SCREWS[_hip + "_Hip_Roll"] = {"M2x8_cap": 8}
    SCREWS[_p + "Thigh_Plate"] = {"M2x5_csk": 4, "M2x5_cap": 4}
    SCREWS[_p + "Shank_Plate"] = {"M2x8_cap": 4, "M2x5_cap": 4}
    SCREWS[_hip + "_Foot"] = {"M2x8_cap": 5}

# ==============================================================================
# 4. 关节限位、运动学树与外观颜色配置
# ==============================================================================
JOINT_RANGE = {
    "l_hip_yaw": (-60, 60), "r_hip_yaw": (-60, 60),
    # 新版脚部碰撞体在 home 单轴扫描中约 ±39.7° 开始互碰。
    "l_hip_roll": (-39, 25), "r_hip_roll": (-25, 39),
    "l_hip_pitch": (-90, 90), "r_hip_pitch": (-90, 90),
    "l_knee": (-72, 100), "r_knee": (-72, 100),
    "l_ankle": (-95, 80), "r_ankle": (-95, 80),
}

BASE_PARTS = [
    "Hip_Top_Plate", "Trunk_Base", "Standoff_M2_Front", "Standoff_M2_Rear",
    "Servo_Hip_Top", "L_Servo_Hip_Top", "Bearing_L_Hip_Yaw", "Bearing_R_Hip_Yaw",
    "Adafruit_LSM6DSOX_v1", "Battery_NP_F550", "Battery_Holder_NP_F", "ZREO_3W", "PCB",
    "_3221_Mini_Panel_Mount_Switch_v2",
]

COLORS = [
    ("Servo", "0.16 0.17 0.19 1"), ("Bearing", "0.75 0.77 0.80 1"), ("Thigh_Plate", "0.95 0.48 0.12 1"),
    ("Shank_Plate", "0.18 0.72 0.52 1"), ("Foot", "0.48 0.32 0.78 1"),
    ("Hip_Roll_Plate", "0.85 0.62 0.15 1"), ("Hip_Roll", "0.20 0.45 0.85 1"), ("Hip_Yaw_Bracket", "0.95 0.78 0.15 1"),
    ("Hip_Top_Plate", "0.90 0.28 0.32 1"), ("Trunk_Base", "0.85 0.62 0.15 1"), ("Standoff", "0.80 0.65 0.25 1"),
    ("Battery_NP", "0.12 0.12 0.13 1"), ("Battery_Holder", "0.30 0.31 0.33 1"), ("ZREO", "0.10 0.45 0.25 1"),
    ("PCB", "0.12 0.25 0.60 1"), ("Adafruit", "0.10 0.10 0.12 1"), ("_3221", "0.70 0.70 0.72 1"),
]

# CAD 坐标系 (+X 左, -Y 前, +Z 上, mm) -> MuJoCo 坐标系 (+X 前, +Y 左, +Z 上, m)
R_CAD2MJ = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
AXIS = {"yaw": (0, 0, 1), "roll": (1, 0, 0), "pitch": (0, 1, 0)}

# 逻辑名保持稳定：沿用密度、螺丝、颜色和碰撞配置，只替换 CAD 实体来源。
V2_PLATES = {name: name + "_Parametric" for name in (
    "L_Thigh_Plate", "Thigh_Plate", "L_Shank_Plate", "Shank_Plate",
)}


def cad_layout(doc):
    bottoms = [doc.getObject(side + "_Foot_Bottom") is not None for side in ("Left", "Right")]
    plates = [doc.getObject(name) is not None for name in V2_PLATES.values()]
    if not any(bottoms) and all(plates):
        return "v2", V2_PLATES
    raise ValueError("不支持的 CAD 结构：需要配有四块参数化腿板与一体脚掌的 V2 模型。")


# ==============================================================================
# 5. 导出实现逻辑
# ==============================================================================
def leg_chain(side):
    p = "L_" if side == "l" else ""
    name = "Left" if side == "l" else "Right"
    rp = "L_" if side == "l" else "R_"
    b = "L" if side == "l" else "R"
    ids = (1, 3, 5, 7, 9) if side == "l" else (2, 4, 6, 8, 10)
    return [
        dict(link=f"{side}_hip_yaw_link", joint=f"{side}_hip_yaw", servo_id=ids[0], servo=f"{p}Servo_Hip_Top", kind="yaw",
             parts=[f"{p}Hip_Yaw_Bracket", f"{p}Servo_Hip_Yaw", f"{rp}Hip_Roll_Plate", f"Bearing_{b}_Hip_Roll"]),
        dict(link=f"{side}_hip_roll_link", joint=f"{side}_hip_roll", servo_id=ids[1], servo=f"{p}Servo_Hip_Yaw", kind="roll",
             parts=[f"{name}_Hip_Roll"]),
        dict(link=f"{side}_thigh_link", joint=f"{side}_hip_pitch", servo_id=ids[2], servo=f"{p}Servo_J3_Hip", kind="pitch",
             parts=[f"{p}Servo_J3_Hip", f"{p}Servo_J4_Knee", f"{p}Thigh_Plate", f"Bearing_{b}_Hip_Pitch", f"Bearing_{b}_Knee_Pitch"]),
        dict(link=f"{side}_shank_link", joint=f"{side}_knee", servo_id=ids[3], servo=f"{p}Servo_J4_Knee", kind="pitch",
             parts=[f"{p}Shank_Plate", f"{p}Servo_J5_Ankle"]),
        dict(link=f"{side}_foot_link", joint=f"{side}_ankle", servo_id=ids[4], servo=f"{p}Servo_J5_Ankle", kind="pitch",
             parts=[f"{name}_Foot"]),
    ]


def global_shape(obj):
    shape = Part.getShape(obj)
    # Part.getShape 已包含对象本地 Placement；仅补上所属容器的变换。
    shape.Placement = obj.getGlobalPlacement() * obj.Placement.inverse() * shape.Placement
    return shape


def rot_to_np(rot):
    m = rot.toMatrix()
    return np.array([[m.A11, m.A12, m.A13], [m.A21, m.A22, m.A23], [m.A31, m.A32, m.A33]])


def mat_to_quat(r):
    """3x3 正交旋转矩阵转单位四元数 (w, x, y, z)，约定 w >= 0。"""
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return -q if q[0] < 0.0 else q


def oriented_box_mj(obj, sh_world, origin):
    """提取零件在 MuJoCo 连杆坐标系下的有向包围盒 (pos_m, quat_wxyz, half_size_m)。"""
    if obj.TypeId == "Part::Feature":
        pl = obj.getGlobalPlacement()
        sh_loc = obj.Shape.copy()
        sh_loc.Placement = FreeCAD.Placement()
        bl = sh_loc.BoundBox
        cv = pl.multVec(FreeCAD.Vector(bl.Center.x, bl.Center.y, bl.Center.z))
        pos = R_CAD2MJ.dot(np.array([cv.x, cv.y, cv.z]) - origin) / 1000.0
        quat = mat_to_quat(R_CAD2MJ.dot(rot_to_np(pl.Rotation)))
        half = np.array([bl.XLength, bl.YLength, bl.ZLength]) / 2000.0
        return pos, quat, half
    bb = sh_world.BoundBox
    pos = R_CAD2MJ.dot(np.array([bb.Center.x, bb.Center.y, bb.Center.z]) - origin) / 1000.0
    half = np.array([bb.YLength, bb.XLength, bb.ZLength]) / 2000.0
    return pos, np.array([1.0, 0.0, 0.0, 0.0]), half


def box_inertia(mass, bb):
    lx, ly, lz = bb.XLength, bb.YLength, bb.ZLength
    return np.diag([mass * (ly * ly + lz * lz) / 12.0, mass * (lx * lx + lz * lz) / 12.0, mass * (lx * lx + ly * ly) / 12.0])


def part_properties(name, shape):
    """计算单个 CAD 零件的质量 [g]、质心 [mm] 与相对质心惯量张量 [g·mm²]。"""
    bb = shape.BoundBox
    solids = [s for s in shape.Solids if s.Volume > 1e-6]
    volume = sum(s.Volume for s in solids)
    if name in FIXED_MASS_G:
        mass = FIXED_MASS_G[name]
        return mass, np.array([bb.Center.x, bb.Center.y, bb.Center.z]), box_inertia(mass, bb), "fixed mass, uniform box"
    if "Servo" in name:
        mass, note = SERVO["mass_g"], "spec-sheet mass, uniform density"
    elif name.startswith("Bearing"):
        mass, note = BEARING_MASS_G, "assumed mass, uniform density"
    elif name.startswith("Standoff"):
        mass, note = volume / 1000.0 * BRASS_G_CM3, "brass, solid"
    else:
        eff_rho = PRINTED_EFF_DENSITY_G_CM3.get(name, DEFAULT_PRINTED_DENSITY_G_CM3)
        mass = volume / 1000.0 * eff_rho
        note = "slicer eff_rho=%.3f g/cm3" % eff_rho

    com = sum(np.array([s.CenterOfMass.x, s.CenterOfMass.y, s.CenterOfMass.z]) * s.Volume for s in solids) / volume
    density = mass / volume
    inertia = np.zeros((3, 3))
    for s in solids:
        m = s.MatrixOfInertia
        i_s = np.array([[m.A11, m.A12, m.A13], [m.A21, m.A22, m.A23], [m.A31, m.A32, m.A33]]) * density
        d = np.array([s.CenterOfMass.x, s.CenterOfMass.y, s.CenterOfMass.z]) - com
        inertia += i_s + s.Volume * density * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return mass, com, inertia, note


def horn_axis(shape):
    """提取舵机输出舵盘 R=7.9mm 圆柱面的中心与由舵机壳体指向舵盘外侧的单位轴向量。"""
    bc = shape.BoundBox.Center
    body_c = np.array([bc.x, bc.y, bc.z])
    for face in shape.Faces:
        surf = face.Surface
        if isinstance(surf, Part.Cylinder) and abs(surf.Radius - 7.9) < 1e-3:
            fc = face.BoundBox.Center
            ax = np.array([surf.Axis.x, surf.Axis.y, surf.Axis.z], dtype=np.float64)
            ax /= np.linalg.norm(ax)
            if np.dot(np.array([fc.x, fc.y, fc.z]) - body_c, ax) < 0.0:
                ax = -ax
            return np.array([surf.Center.x, surf.Center.y, surf.Center.z]), ax
    raise RuntimeError("no output-horn cylinder found")


def color_of(name):
    return next((rgba for key, rgba in COLORS if key in name), "0.6 0.6 0.6 1")


def fmt(v, digits=6):
    return " ".join(("%." + str(digits) + "f") % x for x in v)


def write_stl(mesh, origin, filename, mesh_dir):
    t = -R_CAD2MJ.dot(origin)
    mat = FreeCAD.Matrix(
        R_CAD2MJ[0, 0], R_CAD2MJ[0, 1], R_CAD2MJ[0, 2], t[0],
        R_CAD2MJ[1, 0], R_CAD2MJ[1, 1], R_CAD2MJ[1, 2], t[1],
        R_CAD2MJ[2, 0], R_CAD2MJ[2, 1], R_CAD2MJ[2, 2], t[2],
        0, 0, 0, 1,
    )
    mesh.transform(mat)
    mesh.write(str(mesh_dir / (filename + ".stl")))


def visual_mesh_for(name, shape):
    if name in ("ZREO_3W", "PCB", "_3221_Mini_Panel_Mount_Switch_v2", "Adafruit_LSM6DSOX_v1"):
        faces = [f for f in shape.Faces if f.Area >= 2.0]
        src = Part.makeCompound(faces) if faces else shape
        mesh = MeshPart.meshFromShape(Shape=src, LinearDeflection=0.6, AngularDeflection=0.7, Relative=False)
        mesh.decimate(0.35, 0.85)
        return mesh
    if name.startswith("Bearing"):
        mesh = MeshPart.meshFromShape(Shape=shape, LinearDeflection=0.6, AngularDeflection=0.8, Relative=False)
        mesh.decimate(0.30, 0.90)
        return mesh
    return MeshPart.meshFromShape(Shape=shape, LinearDeflection=0.22, AngularDeflection=0.55, Relative=False)


def split_concave_collisions(pname, sh, origin, col_meshes, mesh_dir):
    """将凹形髋横滚支架与 U 型脚掌拆分为多块凸包：脚底仅保留底部滚动弧为高摩擦，耳板用低摩擦。"""
    bb = sh.BoundBox
    if pname in ("Left_Hip_Roll", "Right_Hip_Roll"):
        x_cut = bb.XMax - 7.0 if bb.Center.x > 0 else bb.XMin + 7.0
        slices = [
            (f"{pname}_col0", Part.makeBox(abs(x_cut - bb.XMin) + 0.2, bb.YLength + 2, bb.ZLength + 2, FreeCAD.Vector(bb.XMin - 0.1, bb.YMin - 1, bb.ZMin - 1))),
            (f"{pname}_col1", Part.makeBox(abs(bb.XMax - x_cut) + 0.2, bb.YLength + 2, bb.ZLength + 2, FreeCAD.Vector(x_cut - 0.1, bb.YMin - 1, bb.ZMin - 1))),
        ]
    else:
        # 下部保留完整接地弧；上部按左右拆开，避免一个凸包封住 U 槽。
        z_sole = sh.optimalBoundingBox(False, False).ZMin + CONTACT["sole_slice_mm"]
        x_mid = bb.Center.x
        slices = [
            (f"{pname}_sole_col", Part.makeBox(bb.XLength + 2, bb.YLength + 2, z_sole - bb.ZMin + 1, FreeCAD.Vector(bb.XMin - 1, bb.YMin - 1, bb.ZMin - 1))),
            (f"{pname}_ear0_col", Part.makeBox(x_mid - bb.XMin + 1, bb.YLength + 2, bb.ZMax - z_sole + 1, FreeCAD.Vector(bb.XMin - 1, bb.YMin - 1, z_sole))),
            (f"{pname}_ear1_col", Part.makeBox(bb.XMax - x_mid + 1, bb.YLength + 2, bb.ZMax - z_sole + 1, FreeCAD.Vector(x_mid, bb.YMin - 1, z_sole))),
        ]
    names = []
    for cname, box in slices:
        sub = sh.common(box)
        if sub.Volume > 1.0:
            write_stl(MeshPart.meshFromShape(Shape=sub, LinearDeflection=0.25, AngularDeflection=0.6, Relative=False), origin, cname, mesh_dir)
            col_meshes.append(cname)
            names.append(cname)
    return names


def export_model(source, out_dir):
    mesh_dir = out_dir / "meshes"
    doc = FreeCAD.openDocument(str(source))
    version, overrides = cad_layout(doc)
    legs = {side: leg_chain(side) for side in ("l", "r")}
    part_names = set(BASE_PARTS) | {p for chain in legs.values() for it in chain for p in it["parts"]}
    objects = {name: doc.getObject(overrides.get(name, name)) for name in part_names}
    missing = sorted(overrides.get(name, name) for name, obj in objects.items() if obj is None)
    if missing:
        raise ValueError(f"{source} 缺少必需的 CAD 对象：{', '.join(missing)}")
    shapes = {name: global_shape(obj) for name, obj in objects.items()}
    empty = sorted(name for name, shape in shapes.items() if shape.isNull())
    if empty:
        raise ValueError(f"{source} 中存在空几何：{', '.join(empty)}")
    mesh_dir.mkdir(parents=True, exist_ok=True)

    # 1. 从舵盘圆柱轴线提取各连杆坐标系原点
    origins = {}
    for side, chain in legs.items():
        yaw_p, _ = horn_axis(shapes[chain[0]["servo"]])
        roll_p, _ = horn_axis(shapes[chain[1]["servo"]])
        hip = np.array([yaw_p[0], yaw_p[1], roll_p[2]])
        x_leg = shapes[chain[2]["servo"]].CenterOfMass.x
        origins[chain[0]["link"]] = origins[chain[1]["link"]] = hip
        for k in (2, 3, 4):
            p, _ = horn_axis(shapes[chain[k]["servo"]])
            origins[chain[k]["link"]] = np.array([x_leg, p[1], p[2]])
    origins["base_link"] = np.array([0.0, 0.5 * (origins["l_hip_yaw_link"][1] + origins["r_hip_yaw_link"][1]), 0.5 * (origins["l_hip_yaw_link"][2] + origins["r_hip_yaw_link"][2])])

    links = [dict(link="base_link", parts=BASE_PARTS, parent=None)]
    for chain in legs.values():
        parent = "base_link"
        for item in chain:
            item["parent"] = parent
            links.append(item)
            parent = item["link"]

    # 2. 汇总各连杆质量、质心、惯量并导出 STL 网格
    report = {
        "cad_source": os.path.basename(source), "cad_layout": version,
        "joint_range_note": "V2 uses legacy limits; collision sweep not validated",
        "sim": SIM, "servo": SERVO, "contact": CONTACT,
        "printed_eff_density_g_cm3": PRINTED_EFF_DENSITY_G_CM3, "fixed_mass_g": FIXED_MASS_G,
        "extra_point_masses": EXTRA_POINT_MASSES, "bearing_mass_g": BEARING_MASS_G, "screw_unit_g": SCREW_G,
        "actuator": {"kp": KP, "force_limit": FORCE_LIMIT, "back_emf_damping": BACK_EMF_DAMPING, "joint_damping": JOINT_DAMPING},
        "links": {}, "parts": {},
    }
    mesh_assets, col_meshes, split_col_map, bodies = [], [], {}, {}
    sole_parts = ["Left_Foot", "Right_Foot"]
    sole_z = {name: shapes[name].optimalBoundingBox(False, False).ZMin for name in sole_parts}
    ground_z = min(sole_z.values())

    for item in links:
        lname = item["link"]
        origin = origins[lname]
        mass, first, inertia, props = 0.0, np.zeros(3), np.zeros((3, 3)), []
        for pname in item["parts"]:
            m, c, i, note = part_properties(pname, shapes[pname])
            props.append((m, c, i))
            mass += m
            first += m * c
            report["parts"][pname] = {"label": objects[pname].Label, "cad_object": objects[pname].Name,
                                      "link": lname, "mass_g": round(m, 3), "note": note}

            screws_g = sum(SCREW_G[k] * n for k, n in SCREWS.get(pname, {}).items())
            if screws_g:
                props.append((screws_g, c, np.zeros((3, 3))))
                mass += screws_g
                first += screws_g * c
                report["parts"][pname]["screws_g"] = round(screws_g, 3)

            write_stl(visual_mesh_for(pname, shapes[pname]), origin, pname, mesh_dir)
            mesh_assets.append(pname)
            if pname in ("Left_Hip_Roll", "Right_Hip_Roll", "Left_Foot", "Right_Foot"):
                split_col_map[pname] = split_concave_collisions(pname, shapes[pname], origin, col_meshes, mesh_dir)

        extra_g = 0.0
        for ep in EXTRA_POINT_MASSES.get(lname, []):
            em, ec = float(ep["mass_g"]), np.array(ep["pos_cad_mm"], dtype=np.float64)
            props.append((em, ec, np.zeros((3, 3))))
            mass += em
            first += em * ec
            extra_g += em

        com = first / mass
        for m, c, i in props:
            d = c - com
            inertia += i + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        bodies[lname] = dict(
            mass=mass / 1000.0,
            com=R_CAD2MJ.dot(com - origin) / 1000.0,
            inertia=R_CAD2MJ.dot(inertia).dot(R_CAD2MJ.T) * 1e-9,
            geoms=item["parts"],
            item=item,
        )
        report["links"][lname] = {"mass_g": round(mass, 3), "extra_point_mass_g": round(extra_g, 3),
                                  "com_cad_mm": [round(x, 3) for x in com], "origin_cad_mm": [round(x, 4) for x in origin]}

    total = sum(b["mass"] for b in bodies.values())
    base_height = (origins["base_link"][2] - ground_z) / 1000.0
    base_xy = R_CAD2MJ.dot(origins["base_link"]) / 1000.0
    com_world = sum(b["mass"] * (R_CAD2MJ.dot(np.array(report["links"][k]["com_cad_mm"])) / 1000.0) for k, b in bodies.items()) / total
    report["total_mass_kg"] = total
    report["base_height_m"] = base_height
    report["com_world_m"] = [float(com_world[0] - base_xy[0]), float(com_world[1] - base_xy[1]), float(com_world[2] - base_xy[2] + base_height)]
    report["joint_anchor_world_m"] = {it["joint"]: [float(x) for x in (R_CAD2MJ.dot(origins[it["link"]] - origins["base_link"]) / 1000.0 + np.array([0, 0, base_height]))] for it in links[1:]}
    report["sole_box_world_m"] = {}
    foot_site_pos_mj = {}
    for side_link, foot_part in zip(("l_foot_link", "r_foot_link"), sole_parts):
        zmin = sole_z[foot_part]
        sole_face = max((f for f in shapes[foot_part].Faces if isinstance(f.Surface, Part.Plane) and abs(abs(f.Surface.Axis.z) - 1) < 1e-6 and f.BoundBox.ZMax < zmin + 0.5), key=lambda f: f.Area)
        bb = sole_face.BoundBox
        centre_mj = R_CAD2MJ.dot(np.array([bb.Center.x, bb.Center.y, bb.ZMin + 3.0]) - origins["base_link"]) / 1000.0 + np.array([0, 0, base_height])
        report["sole_box_world_m"][side_link] = {"centre": [float(x) for x in centre_mj], "half": [bb.YLength / 2000.0, bb.XLength / 2000.0, 0.003]}
        foot_site_pos_mj[side_link] = R_CAD2MJ.dot(np.array([bb.Center.x, bb.Center.y, zmin]) - origins[side_link]) / 1000.0

    # 3. 提取 10 颗舵机的实机 Sim-to-Real 旋转极性 (±1)、定转子拓扑与编码器零位映射
    part_to_link = {pname: it["link"] for it in links for pname in it["parts"]}
    ticks_per_rad = SERVO["encoder_resolution"] / (2.0 * math.pi)
    home_ticks = SERVO["home_raw_ticks"]
    servo_map = {}
    for it in links[1:]:
        jname, sname = it["joint"], it["servo"]
        _, horn_out_cad = horn_axis(shapes[sname])
        horn_out_mj = R_CAD2MJ.dot(horn_out_cad)
        mj_ax = np.array(AXIS[it["kind"]], dtype=np.float64)
        stator_link = part_to_link[sname]
        # 若舵机壳体固连在父连杆、舵盘驱动子连杆，则 q_mj 方向与舵盘绕 horn_out 右手旋转点积一致；
        # 若反装（如大腿 J3_Hip：壳体在大腿子连杆、舵盘锁在髋横滚父连杆），相对旋转反号 (-1)
        mount_sign = 1 if stator_link == it["parent"] else -1
        ccw_to_mj = int(round(mount_sign * float(np.dot(horn_out_mj, mj_ax))))
        ticks_sign = int(SERVO["horn_ccw_ticks_sign"] * ccw_to_mj)
        lo_deg, hi_deg = JOINT_RANGE[jname]
        t_a = int(round(home_ticks + ticks_sign * math.radians(lo_deg) * ticks_per_rad))
        t_b = int(round(home_ticks + ticks_sign * math.radians(hi_deg) * ticks_per_rad))
        servo_map[jname] = {
            "servo_id": it["servo_id"],
            "cad_part": sname,
            "stator_link": stator_link,
            "rotor_link": "parent" if mount_sign == -1 else "child",
            "horn_out_mj": [round(float(x), 4) for x in horn_out_mj],
            "mj_axis": list(AXIS[it["kind"]]),
            "ccw_to_mj_sign": ccw_to_mj,
            "ticks_sign": ticks_sign,
            "zero_offset_rad": 0.0,
            "home_ticks": home_ticks,
            "limit_ticks": [min(t_a, t_b), max(t_a, t_b)],
            "formula": "goal_ticks = %d + (%+d) * round((q_mj_rad - 0.0) * %.4f)" % (home_ticks, ticks_sign, ticks_per_rad),
        }
    report["servo_mapping"] = servo_map

    # 4. 提取 IMU 传感芯片 (LGA-14L) 的真实 CAD 中心；site 姿态对齐 base_link (+X前, +Y左, +Z上)
    imu_mod = doc.getObject("Adafruit_LSM6DSOX_v1")
    imu_chip = next((o for o in doc.Objects if o.TypeId == "Part::Feature" and o.Label == "LGA-14L"), imu_mod)
    imu_sh = global_shape(imu_chip)
    imu_cad_mm = np.array([imu_sh.BoundBox.Center.x, imu_sh.BoundBox.Center.y, imu_sh.BoundBox.Center.z])
    imu_pos_mj = R_CAD2MJ.dot(imu_cad_mm - origins["base_link"]) / 1000.0
    report["imu"] = {
        "chip_label": imu_chip.Label,
        "pos_cad_mm": [round(float(x), 4) for x in imu_cad_mm],
        "pos_base_m": [round(float(x), 6) for x in imu_pos_mj],
        "quat_base_wxyz": [1.0, 0.0, 0.0, 0.0],
    }

    # 5. 清理历史遗留孤儿网格，生成纯净机器人模型 boxmini.xml 与环境解耦测试场景 scene.xml
    sf, sr, si = CONTACT["sole_friction"], CONTACT["sole_solref"], CONTACT["sole_solimp"]
    bf = CONTACT["body_friction"]
    used_col_meshes = [cm for cm in col_meshes if cm in COLLISION_PARTS]
    valid_stls = {name + ".stl" for name in mesh_assets + used_col_meshes}
    for fname in os.listdir(mesh_dir):
        if fname.endswith(".stl") and fname not in valid_stls:
            (mesh_dir / fname).unlink()

    # 碰撞位掩码：bit0=地面(1), bit1=躯干与髋部(2), bit2=双腿下肢(4)
    # - 地面 (1, 0) 碰撞全身；躯干/髋 (2, 1) 碰地面与下肢，跳过不可能互碰的躯干/髋内部几何对
    # - 双腿大腿/小腿/脚掌 (4, 7) 碰地面 + 躯干/髋 + 对侧腿 + 同侧跨关节(脚掌<->大腿)，相邻父子由 MuJoCo 自动过滤
    out = [
        '<mujoco model="boxmini">',
        '  <!-- Generated by sim/export_mjcf.py (CAD layout %s). Do not edit by hand. -->' % version,
        '  <compiler angle="radian" meshdir="meshes" autolimits="true"/>',
        '  <option timestep="%.4f" integrator="%s">' % (SIM["timestep"], SIM["integrator"]),
    ]
    if SIM["disable_eulerdamp"]:
        out.append('    <flag eulerdamp="disable"/>')
    out += [
        '  </option>',
        '  <default>',
        '    <mesh maxhullvert="%d"/>' % SIM["maxhullvert"],
        '    <joint damping="%.6f" armature="%.6f" frictionloss="%.6f"/>' % (JOINT_DAMPING, SERVO["armature_kgm2"], SERVO["friction_base_nm"]),
        '    <position kp="%.4f" forcerange="%.4f %.4f"/>' % (KP, -FORCE_LIMIT, FORCE_LIMIT),
        '    <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" mass="0"/></default>',
        '    <default class="collision"><geom contype="2" conaffinity="1" group="3" rgba="0.2 0.8 0.3 1" mass="0" condim="%d" priority="%d" friction="%.4f %.4f %.5f"/></default>' % (
            CONTACT["body_condim"], CONTACT["body_priority"], bf[0], bf[1], bf[2]),
        '    <default class="sole_collision"><geom contype="2" conaffinity="1" group="3" rgba="0.2 0.8 0.3 1" mass="0" condim="%d" priority="%d" friction="%.4f %.4f %.5f" solref="%.3f %.2f" solimp="%.2f %.2f %.4f"/></default>' % (
            CONTACT["sole_condim"], CONTACT["sole_priority"], sf[0], sf[1], sf[2], sr[0], sr[1], si[0], si[1], si[2]),
        '  </default>',
        '  <custom>',
        '    <numeric name="servo_ids" data="%s"/>' % " ".join(str(servo_map[it["joint"]]["servo_id"]) for it in links[1:]),
        '    <numeric name="servo_ticks_sign" data="%s"/>' % " ".join(str(servo_map[it["joint"]]["ticks_sign"]) for it in links[1:]),
        '    <numeric name="servo_zero_offset_rad" data="%s"/>' % " ".join("%.4f" % servo_map[it["joint"]]["zero_offset_rad"] for it in links[1:]),
        '    <numeric name="servo_home_ticks" data="%s"/>' % " ".join(str(servo_map[it["joint"]]["home_ticks"]) for it in links[1:]),
        '  </custom>',
        '  <asset>',
    ]
    for name in mesh_assets + used_col_meshes:
        out.append('    <mesh name="%s" file="%s.stl" scale="0.001 0.001 0.001"/>' % (name, name))
    out += [
        '  </asset>',
        '  <worldbody>',
    ]

    children = {}
    for item in links[1:]:
        children.setdefault(item["parent"], []).append(item)

    def write_body(name, indent):
        b, item, origin, pad = bodies[name], bodies[name]["item"], origins[name], "  " * indent
        if item["parent"] is None:
            out.append('%s<body name="%s" pos="0 0 %.6f">' % (pad, name, base_height))
            out.append('%s  <freejoint name="root"/>' % pad)
        else:
            pos = R_CAD2MJ.dot(origin - origins[item["parent"]]) / 1000.0
            lo, hi = JOINT_RANGE[item["joint"]]
            ax = AXIS[item["kind"]]
            out.append('%s<body name="%s" pos="%s">' % (pad, name, fmt(pos)))
            out.append('%s  <joint name="%s" type="hinge" axis="%d %d %d" range="%.5f %.5f"/>' % (
                (pad, item["joint"]) + ax + (math.radians(lo), math.radians(hi))))

        i = b["inertia"]
        out.append('%s  <inertial pos="%s" mass="%.6f" fullinertia="%s"/>' % (
            pad, fmt(b["com"]), b["mass"], " ".join("%.4e" % x for x in (i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]))))
        for g in b["geoms"]:
            out.append('%s  <geom class="visual" mesh="%s" rgba="%s"/>' % (pad, g, color_of(g)))
        if name in ("l_thigh_link", "l_shank_link", "l_foot_link", "r_thigh_link", "r_shank_link", "r_foot_link"):
            mask_attr = ' contype="4" conaffinity="7"'
        else:
            mask_attr = ""
        for g in b["geoms"]:
            for cname in split_col_map.get(g, [g]):
                if cname not in COLLISION_PARTS:
                    continue
                cls = "sole_collision" if cname.endswith("_sole_col") else "collision"
                if cname in BOX_COLLISION_PARTS:
                    c, q, half = oriented_box_mj(objects[cname], shapes[cname], origin)
                    q_attr = "" if abs(q[0] - 1.0) < 1e-6 else ' quat="%s"' % fmt(q)
                    out.append('%s  <geom name="col_%s" class="%s"%s type="box" pos="%s"%s size="%s"/>' % (pad, cname, cls, mask_attr, fmt(c), q_attr, fmt(half)))
                else:
                    out.append('%s  <geom name="col_%s" class="%s"%s type="mesh" mesh="%s"/>' % (pad, cname, cls, mask_attr, cname))
        if name == "base_link":
            out.append('%s  <site name="imu" pos="%s" size="0.003" group="4"/>' % (pad, fmt(imu_pos_mj)))
        elif name in ("l_foot_link", "r_foot_link"):
            sname_foot = "left_foot" if name.startswith("l_") else "right_foot"
            out.append('%s  <site name="%s" pos="%s" size="0.003" group="4"/>' % (pad, sname_foot, fmt(foot_site_pos_mj[name])))
        for child in children.get(name, []):
            write_body(child["link"], indent + 1)
        out.append('%s</body>' % pad)

    write_body("base_link", 2)
    out.append('  </worldbody>')
    out.append('  <actuator>')
    for item in links[1:]:
        out.append('    <position name="%s" joint="%s" inheritrange="1"/>' % (item["joint"], item["joint"]))
    out += [
        '  </actuator>',
        '  <sensor>',
        '    <gyro name="imu_gyro" site="imu"/>',
        '    <accelerometer name="imu_acc" site="imu"/>',
        '    <framequat name="imu_quat" objtype="site" objname="imu"/>',
        '    <framezaxis name="upvector" objtype="site" objname="imu"/>',
        '    <velocimeter name="local_linvel" site="imu"/>',
        '    <framelinvel name="global_linvel" objtype="body" objname="base_link"/>',
        '    <frameangvel name="global_angvel" objtype="body" objname="base_link"/>',
        '    <framepos name="left_foot_pos" objtype="site" objname="left_foot"/>',
        '    <framepos name="right_foot_pos" objtype="site" objname="right_foot"/>',
        '    <framelinvel name="left_foot_linvel" objtype="site" objname="left_foot"/>',
        '    <framelinvel name="right_foot_linvel" objtype="site" objname="right_foot"/>',
        '    <framezaxis name="left_foot_upvector" objtype="site" objname="left_foot"/>',
        '    <framezaxis name="right_foot_upvector" objtype="site" objname="right_foot"/>',
        '  </sensor>',
        '  <keyframe>',
        '    <key name="home" qpos="0 0 %.6f 1 0 0 0 %s" ctrl="%s"/>' % (base_height, " ".join(["0"] * 10), " ".join(["0"] * 10)),
        '  </keyframe>',
        '</mujoco>',
    ]

    scene_out = [
        '<mujoco model="boxmini_scene">',
        '  <!-- Generated by sim/export_mjcf.py. Flat-ground test scene wrapping boxmini.xml. -->',
        '  <include file="boxmini.xml"/>',
        '  <statistic center="0 0 %.3f" extent="0.32"/>' % (0.9 * base_height),
        '  <visual>',
        '    <global azimuth="135" elevation="-18"/>',
        '    <quality shadowsize="0" offsamples="0"/>',
        '    <headlight diffuse="0.75 0.75 0.75" ambient="0.45 0.45 0.45" specular="0 0 0"/>',
        '    <rgba haze="0 0 0 1"/>',
        '  </visual>',
        '  <asset>',
        '    <texture type="skybox" builtin="gradient" rgb1="0.22 0.26 0.34" rgb2="0.10 0.12 0.16" width="64" height="384"/>',
        '    <texture type="2d" name="grid" builtin="checker" rgb1="0.20 0.24 0.30" rgb2="0.14 0.17 0.22" width="128" height="128"/>',
        '    <material name="grid" texture="grid" texuniform="true" texrepeat="10 10" reflectance="0" specular="0" shininess="0"/>',
        '  </asset>',
        '  <worldbody>',
        '    <light pos="0 0 2" dir="0 0 -1" directional="true" castshadow="false" specular="0 0 0"/>',
        '    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="1" conaffinity="0" condim="%d" priority="%d" friction="%.4f %.4f %.5f" solref="%.3f %.2f" solimp="%.2f %.2f %.4f"/>' % (
            CONTACT["sole_condim"], CONTACT["floor_priority"], sf[0], sf[1], sf[2], sr[0], sr[1], si[0], si[1], si[2]),
        '  </worldbody>',
        '</mujoco>',
    ]

    with open(out_dir / "boxmini.xml", "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    with open(out_dir / "scene.xml", "w", encoding="utf-8") as fh:
        fh.write("\n".join(scene_out) + "\n")
    with open(out_dir / "model_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print("EXPORT %s (%s) -> %s: %.1f g, base %.2f mm, %d visual meshes, %d collision geoms" % (
        source, version, out_dir, total * 1000.0, base_height * 1000.0, len(mesh_assets),
        sum('<geom name="col_' in line for line in out)))


def freecad_args(argv):
    for i, arg in enumerate(argv):
        if arg.startswith("--pass="):
            return shlex.split(arg.split("=", 1)[1])
        if arg == "--pass" and i + 1 < len(argv):
            return shlex.split(argv[i + 1])
    return argv if __name__ == "__main__" else []


_, args = parse_args(freecad_args(sys.argv[1:]))
try:
    export_model(args.input, args.output)
except Exception:
    traceback.print_exc()
    raise SystemExit(1)
