# BoxMini Core Hardware List

English | [中文](./HARDWARE_zh.md)

| Module | Model / Spec | Qty | Notes |
| :--- | :--- | :---: | :--- |
| **Compute** | `Radxa ZERO 3W` (RK3566, 4GB+32GB eMMC recommended, with headers) | 1 | Runs Linux and 50 Hz policy inference |
| **Servos** | `Feetech HD-1910-C001` (7.4V single-shaft serial bus) | 10 | 10-DoF bipedal actuation (5 per leg) |
| **Servo Driver** | `Waveshare Bus Servo Adapter (A)` | 1 | Half-duplex serial bus driver for both legs |
| **IMU** | `LSM6DS3TR-C` 6-axis module (I²C, 23.0×16.3 mm, 18.0 mm hole spacing) | 1 | Body angular velocity and attitude estimation |
| **Battery** | `NP-F550` (7.4V 2S Li-ion) + generic wired battery holder | 1 set | Main power supply for servos and compute |
| **Regulator** | `UBEC 5V/3A` (2S–6S synchronous buck) | 1 | Steps 7.4V down to 5V for the compute board |
| **Bearings** | `ET2216` (16×22×4 mm thin-section deep-groove ball bearing) | 8 | Supports 8 joints (hips + knees; ankles excluded) |
