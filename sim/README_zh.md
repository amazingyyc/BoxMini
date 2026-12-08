# BoxMini MuJoCo 仿真

[English](./README.md) | 中文

模型由 CAD 生成，不要手改 `boxmini.xml` 和 `scene.xml`。在仓库根目录执行：

```bash
python3 sim/export_mjcf.py --input data/boxmini/boxmini_v2.FCStd --output sim/v2
```

`--input` 是源 `.FCStd` 文件，`--output` 是一个目录。所有导出文件都保存在该目录：`boxmini.xml`、`scene.xml`、`model_report.json` 和 `meshes/`。目录不存在时自动创建；请使用专用输出目录，重复导出会覆盖同名模型文件，并清理 `meshes/` 中不再引用的 STL。

脚本会自动查找 FreeCAD；如安装在非默认位置，可加 `--freecadcmd /path/to/freecadcmd`。相对路径按当前工作目录解析。不需要设置环境变量。

导出器按 CAD 对象校验 V2 结构（四块参数化腿板与一体脚掌），导出姿态以 CAD 保存时的中立姿态为准。`model_report.json` 会记录源文件、布局和实际使用的 CAD 对象。V2 的关节限位暂沿用早期扫描值，尚未重新验证全行程干涉。

`boxmini.xml` 只包含纯净机器人本体（无地面、光照与天空盒），平地或复杂地形场景通过 `<include file="boxmini.xml"/>` 引入（默认平地场景为 `scene.xml`）。

## 模型里的数据来自哪里

| 数据 | 来源 |
| :--- | :--- |
| 关节轴线、舵机极性与零位 | CAD 中 10 颗舵机输出舵盘圆柱面位置、外法向及定转子归属，自动导出实机编码器极性 `ticks_sign (±1)` 与零位 `home_ticks=2048` 至 `<custom>` 和 `model_report.json` |
| 各刚体质量、质心、惯量张量 | CAD 实体 + 切片标定等效密度 + 外设与线束质点配重 |
| 舵机 `HD-1910-C001` | 飞特 M6 原始辨识参数（`vin=7.4V, kt=0.5645, R=2.9665Ω`）：100% 占空比电磁堵转 `1.4082 N·m`，`max_pwm=0.97` 限幅 `1.3660 N·m`，`P=32`（`kp=7.3452 N·m/rad`），反电动势+粘滞阻尼 `0.112190 N·m·s/rad`，反射惯量 `0.001827 kg·m²`，基础干摩擦 `0.011951 N·m` |
| 3D 打印件 | 体积 × 按 0.4 mm 喷嘴 / 3 层壁 / 5 层顶底 / 40% 填充 PETG 切片标定的各零件等效密度 |
| 螺丝 | 数量按 `export_mjcf.py` 内置紧固件清单，单颗重量按钢制螺丝几何估算，加在所穿过的打印件质心处 |
| 外购件与未入 CAD 配重 | 电池 102 g、电池仓 12 g、主控/驱动板/IMU/开关/轴承见 `FIXED_MASS_G`；未装入 CAD 的 UBEC、电容及线束见 `EXTRA_POINT_MASSES` |
| 碰撞体与接触摩擦 | 全机 11 个刚体、35 个外廓碰撞体（`group=3`，按 `4` 切换显示；`<mesh maxhullvert="64"/>` + 位掩码过滤同腿无效互碰，适配 MuJoCo MJX GPU 并行）：脚底 `7.5 mm` 滚动弧（`friction=0.80`），其余外壳/舵机/电路板用低摩擦 `0.20` 有向包围盒或凸包 |
| IMU 与双足 RL 传感器 | 提取 CAD `LGA-14L` 芯片真实位姿 `<site name="imu"/>` 及双足贴地中心 `<site name="left_foot" / "right_foot"/>`；内置 `imu_gyro`、`imu_acc`、`imu_quat`、`upvector`、`local/global_linvel`、`global_angvel` 及双足位置/线速度/法向共 13 路传感器 |
| 视觉渲染优化 | 导出时自动剔除电路板过孔/微型贴片元件并减面；场景侧关闭阴影、地面反光与雾效 |
| 关节限位 | CAD 碰撞扫描结果，留 5° 余量 |

舵机按直流电机模型建模：力矩 = 堵转力矩 ×（占空比 − 转速 / 空载转速），占空比 = clip(0.163 × P × 角度误差, ±0.97)，当前导出配置见 `export_mjcf.py` 顶部 `SERVO` / `CONTACT`。

坐标系：+X 向前，+Y 向左，+Z 向上，单位米（CAD 中是 +X 向左、−Y 向前、毫米）。
