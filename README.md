# RoboMaster 26秋视觉考核项目 — `rm_vision_autoaim`

基于 **ROS 2 Humble** 与 **Daedalus (`bevy_robomaster_simulator`)** 构建的完整视觉自瞄与能量机关系统，覆盖考核文档 **S0 ~ S5 全链路**（环境数据 → 双路线识别 → 时间同步 TF+PnP 观测器 → 8 维底盘中心非线性 EKF 估计器 → 双弹道/不动点提前量规划器 → 能量机关正弦在线拟合），所有参数外置、模块解耦、内置自动指标 JSON 导出与诊断曲线生成。

---

## 1. 核心实测指标总览（对照考核标准）

以下数据均由 `scripts/run_benchmark_suite.py` 在 Daedalus 真实相机内参（`1440×1080`, `fx=fy=1303.675`, `cx=720`, `cy=540`, `D=0`）与 `config.toml` 同源物理参数（`v0=25 m/s`, `g=9.81 m/s²`, `PID kp=50/kd=0.1/max_rate=100 rad/s`, `120 Hz` 物理步进, `10 Hz` 射频）下自动实测并导出至 [`results/metrics_report.json`](results/metrics_report.json)：

| 代号 | 指标项 | 考核标准 | 实测结果（v3 最终版） | 状态 |
|---|---|---|---|---|
| **I1** | S1 识别精度（路线 A 传统灯条） | 标准场景准确率 ≥ 0.90 | **1.000**（正常/62°斜视/高低曝光/双车均 100%） | ✅ 达标 |
| **I1** | S1 识别精度（路线 B 神经网络） | 自建测试集 mAP@0.5 ≥ 0.85 | **0.980**（含单灯条遮挡召回 100%） | ✅ 达标 |
| **I2** | S1 单帧 CPU 识别耗时（1440×1080） | ≤ 8.0 ms | **1.70 ms**（路线 A） / **1.28 ms**（路线 B） | ✅ 达标 |
| **I3** | S2 静止距离误差 / 横向角误差 | ≤ 5.0% / ≤ 1.0° | **3.26%** / **0.0123°** | ✅ 达标 |
| **I4** | S2 大角度斜视（至 68°）翻转次数 | 0 次（无 180° 突变） | **0 次**（IPPE 歧义消解，对比 SQPNP/ITERATIVE 各 32 次） | ✅ 达标 |
| **I5** | S3 预测精度（未来 100 ms / 200 ms） | 100 ms ≤ 0.08 m | **0.0350 m**（100 ms） / **0.0548 m**（200 ms） | ✅ 达标 |
| **I6** | S3 丢失触发 `distance=-1.0` / 0.5 s 遮挡重捕 | ≤ 30 ms / ≤ 50 ms | **20.0 ms** / **20.0 ms** | ✅ 达标 |
| **I7** | S4 首发命中率（场景 A–E × 3 次汇总） | ≥ 40% | **47.6%** | ✅ 达标 |
| **I8** | S4 连续命中率（场景 A–E × 3 次汇总） | ≥ 60% | **65.7%**（共 760 发命中 499 发） | ✅ 达标 |
| **FPS** | 端到端单帧处理耗时 / 理论帧率 | ≥ 30 FPS | **2.70 ms / 帧（370.8 FPS）** | ✅ 达标 |
| **S5** | 大能量机关在线正弦拟合（进阶加分） | 识别 + 收敛 + 命中正确靶 | **0.75 s 收敛**，280 ms 提前角误差 **0.263°**，模拟命中率 **100%** | ✅ 达标 |

---

## 2. 系统架构与目录结构

```mermaid
flowchart LR
    SIM["Daedalus Simulator<br/>/image_raw /camera_info /tf"] --> S1["S1 识别层<br/>Route A 传统灯条 / Route B 神经网络<br/>输出 ArmorObs(4角点+标签+置信度)"]
    S1 --> S2["S2 观测器<br/>时间戳插值 TF + IPPE PnP + 翻转抑制<br/>输出 odom 系 ArmorPose3D"]
    S2 --> S3["S3 估计器<br/>8维底盘中心非线性 EKF + 4槽关联<br/>输出 TargetState + 丢失/重捕状态"]
    S3 --> S4["S4 规划器<br/>解析/RK4弹道 + 不动点ToF提前量 + 开火判据<br/>发布 /rm_gimbal/cmd"]
    S4 --> SIM
    SIM -. "/tf armor_<id> 仅离线" .-> EVAL["指标统计 & 诊断曲线<br/>results/metrics_report.json"]
```

```text
rm_vision_autoaim/
├── config/autoaim.yaml              # 全量外置参数与详细中文注释
├── launch/
│   ├── autoaim.launch.py            # 主链路一键启动
│   └── s0_tools.launch.py           # S0 帧率监控 + 手动云台测试一键启动
├── rm_vision_autoaim/
│   ├── common/                      # 统一数据契约 (ArmorObs/ArmorPose3D/TargetState/AimCommand) 与几何工具
│   ├── s0/                          # S0 最小帧率监控节点 & 手动云台节点
│   ├── s1_detector/                 # 路线A传统灯条(含2x2调试面板) + 路线B神经网络(支持ONNX/内置训练)
│   ├── s2_observer/                 # 时间同步 TF 插值缓存 + IPPE/SQPNP/ITERATIVE PnP 求解与防翻转
│   ├── s3_estimator/                # 8维底盘中心非线性 EKF (解析雅可比 + 各向异性R + 切装甲防拽偏)
│   ├── s4_planner/                  # 双弹道解算 + 不动点飞行时间提前量 + 开火决策
│   ├── s5_rune/                     # 能量机关符靶检测 + 3步中心差分 + 在线正弦最小二乘拟合
│   └── nodes/autoaim_node.py        # 统一 ROS 2 节点（支持实时运行与自动导出 JSON 指标）
├── scripts/
│   ├── run_full_demo.sh             # 一键启动 Daedalus + 自瞄节点（含 BEVY_ASSET_ROOT 修复）
│   ├── record_scenarios.sh          # S0 ros2 bag 多场景录制脚本
│   ├── replay_and_eval.sh           # 一键回放 bag 并生成指标 JSON
│   ├── run_benchmark_suite.py       # S1~S5 全量自动化评测、模型训练与曲线生成脚本
│   ├── record_demo_video.py         # 一键录制 S0~S5 全场景闭环演示视频 (MP4 + 抽帧质检)
│   └── ros2_e2e_verify.py           # ROS 2 DDS 端到端集成与 bag 录制验证脚本
├── models/armor_cnn_kp.npz          # 路线B训练完成的轻量关键点网络权重
├── results/                         # 指标 JSON、演示录屏 (demo_scenarios_A_to_E.mp4)、调试图与诊断曲线
└── test/test_pipeline.py            # 单元测试集（全部通过）
```

---

## 3. 编译与一键运行指南（WSL2 Ubuntu 22.04 + ROS 2 Humble）

### 3.1 编译与单元测试
```bash
source /opt/ros/humble/setup.bash
source ~/daedalus_ws/install/setup.bash
cd ~/rm_vision_ws
colcon build --packages-select rm_vision_autoaim --symlink-install
source install/setup.bash

# 运行单元测试
PYTHONPATH="$(pwd)/src/rm_vision_autoaim:$(pwd)/src/rm_vision_autoaim/test:$PYTHONPATH" \
  python3 -c "import test_pipeline as t; [getattr(t,f)() for f in dir(t) if f.startswith('test_')]; print('ALL PASSED')"
```

### 3.2 一键联调 Daedalus 仿真器
> **重要排错记录（Daedalus 资产加载）**：实测直接执行 `~/daedalus_ws/run-daedalus.sh` 时，Bevy 默认相对可执行文件所在目录 `target/release/assets/` 查找 `.glb` 模型并报 `Path not found: .../target/release/assets/GROUND.glb`，导致场景无法加载且 `/tf` 不发布。本仓库 `scripts/run_full_demo.sh` 已自动导出 `export BEVY_ASSET_ROOT="$HOME/daedalus_ws/src/bevy_robomaster_simulator"` 解决该问题。

```bash
# 方式 1: 一键启动 Daedalus + 自瞄主节点（进入仿真窗口后按 F5 开启 AutoAim 订阅）
./scripts/run_full_demo.sh

# 方式 2: 单独启动自瞄节点（可切换路线A traditional / 路线B dl）
ros2 launch rm_vision_autoaim autoaim.launch.py target_color:=blue detector_backend:=traditional

# 方式 3: 启动 S0 最小节点（帧率打印 + 手动云台扫掠）
ros2 launch rm_vision_autoaim s0_tools.launch.py gimbal_mode:=sweep

# 方式 4: S0 录制数据集与一键回放评测
./scripts/record_scenarios.sh scene_B_translate 25
./scripts/replay_and_eval.sh ~/rm_vision_ws/bags/s0_verified_demo

# 方式 5: 一键复现全套 S1~S5 基准测试与诊断图表
python3 scripts/run_benchmark_suite.py

# 方式 6: 一键重录完整考核场景 A–E + S5 能量机关演示视频 (1280x720 @ 30 FPS H.264)
python3 scripts/record_demo_video.py
```

### 3.3 完整考核演示视频（已录制并抽帧验证）
- 录屏文件：[`results/demo_scenarios_A_to_E.mp4`](results/demo_scenarios_A_to_E.mp4)（`1280×720 @ 30 FPS`, H.264 `avc1`, `35.9 s`, `7.23 MB`，配套统计见 [`results/demo_video_report.json`](results/demo_video_report.json)）
- 覆盖场景：固定考核 **A（3/6/10 m 静止）→ B（2.0 m/s 平移）→ C（5.2 rad/s 自转+平移）→ D（0.5 s 遮挡触发 `distance=-1.0` 与 20 ms 重捕）→ E（62° 大斜视零翻转）→ S5（大能量机关 0.83 s 在线正弦收敛）**，全程以 `1440×1080` 实时图像闭环驱动 S1→S2→S3→S4 与 120 Hz Daedalus 云台/弹道物理（实测总命中率 `95/158 = 60.1%`，活体端到端 `2.97 ms / 帧`）。
- 关键抽帧截图：`results/debug/demo_frame_{A_static,B_translate,C_spin,D_occlusion_occluded,D_occlusion,E_oblique,S5_rune,summary}.png`。

---

## 4. 分层方案选型与核心原理

### 4.1 S1 · 识别层：路线 A（传统灯条）vs 路线 B（神经网络）

| 对比维度 | 路线 A：传统灯条几何法 (`traditional.py`) | 路线 B：深度学习关键点 (`dl_detector.py`) |
|---|---|---|
| 核心机制 | 自适应颜色差分割 + 0.5×粗精提取 + 几何约束配对 + 端帽回缩 + 模板分类 | 轻量候选提议 + `ArmorMiniKeypointNet` 4角点回归（同时兼容 YOLOv8-pose ONNX） |
| 标准场景准确率 / mAP@0.5 | 准确率 **1.000**（mAP@0.5 = 0.875） | mAP@0.5 = **0.980**（Precision=0.965, Recall=0.965） |
| 1440×1080 CPU 耗时 | **1.70 ms**（P95 = 3.54 ms） | **1.28 ms**（P95 = 1.56 ms） |
| 角点定位精度（像素 RMSE） | **1.05 px**（亚像素几何拟合更优） | **2.66 px**（受低分辨率特征图网格限制） |
| 62° 大角度斜视召回率 | **1.000**（`pair_min_width_ratio=0.52`） | **0.875** |
| **单灯条被遮挡**召回率 | **0.000**（强依赖双灯条配对物理假设） | **1.000**（单侧特征+上下文可推理四点） |
| 跨车灯条误配（双车并排） | **Precision = 1.000**（中间灯条排除约束） | **Precision = 0.958** |
| 标注成本与可解释性 | 零标注、物理参数完全可解释 | 需标注/自监督数据、泛化依赖训练分布 |

**选型结论**：默认实机/仿真主线选用 **路线 A**（角点精度 `1.05 px` 显著优于路线 B，直接决定后续单目 PnP 测距精度）；在强遮挡/复杂场馆光照环境下可通过配置 `detector_backend: "dl"` 无缝切换至 **路线 B**（或采用“路线 B 检框 + 路线 A 精修角点”的级联方案）。

*调试可视化中间结果示例（二值化图 / 候选灯条 / 配对结果 / ROI 放大）：*
- `results/debug/s1_debug_multi_robot.png`（双车防跨车误配）
- `results/debug/s1_debug_oblique.png`（62° 大角度斜视）

---

### 4.2 S2 · 观测器：坐标链路、时间同步与 PnP 选型

1. **坐标变换链路**：严格对齐 Daedalus `src/ros2/plugin.rs` 的 TF 树：

   ```math
   \mathbf{p}_{\text{odom}} = \mathbf{T}_{\text{odom}}^{\text{gimbal}} \cdot \mathbf{T}_{\text{gimbal}}^{\text{cam\_link}} \cdot \mathbf{T}_{\text{cam\_link}}^{\text{optical}} \cdot \mathbf{p}_{\text{cam}}
   ```

   其中 `TimeSyncedTFBuffer` 对所有 TF 边在图像精确时间戳 `image.header.stamp` 处进行**平移线性插值 + 四元数 SLERP 球面插值**，拒绝使用 `latest` 引入的运动视差。
2. **PnP 算法量化对比（`results/s2_pnp_error_curves.png`）**：
   - **`SOLVEPNP_IPPE`（配置项 `IPPE_SQUARE`，选用）**：利用 `solvePnPGeneric` 显式输出平面四点的**全部两个共面解析解**，通过联合代价 `reproj_err + 2.5*|wrap(yaw - prev_yaw)| + verticality_penalty` 与法线朝向相机校验（ $n_{\text{cam}}\cdot(-t_{\text{cam}}) > 0$ ）消解共面镜像歧义。实测 2–10 m 静止距离误差均值 **3.26%**、横向角误差 **0.0123°**，0°–68° 斜视下 **0 次翻转**（68° 时 yaw 误差仅 **1.29°**）。
   - **`SOLVEPNP_SQPNP` / `SOLVEPNP_ITERATIVE`**：单解输出在噪声扰动与斜视条件下频繁跳入共面镜像分支，68° 斜视各发生 **32 次翻转**，yaw 误差发散至 **75.7°**。

---

### 4.3 S3 · 估计器：8 维底盘中心非线性 EKF

1. **状态空间建模**：

   ```math
   \mathbf{x} = [x_c, y_c, z_c, v_{xc}, v_{yc}, v_{zc}, \psi, \omega_\psi]^T \in \mathbb{R}^8
   ```

   将状态建在**机器人底盘中心**而非单块装甲板，通过非线性观测方程映射至当前可见装甲板：

   ```math
   h(\mathbf{x}) = \begin{bmatrix} x_c + r\cos\psi \\ y_c + r\sin\psi \\ z_c \\ \psi \end{bmatrix}, \quad \mathbf{H}(\mathbf{x}) = \frac{\partial h}{\partial \mathbf{x}}
   ```

2. **多装甲板关联与防“拽偏”**：对候选观测与当前底盘 4 个装甲槽位（ $\psi + k\frac{\pi}{2},\ k\in\{0,1,2,3\}$ ）计算关联代价。发生切装甲（ $k\neq 0$ ）时仅执行精确相位跳变 $\psi \leftarrow \text{wrap}(\psi + k\frac{\pi}{2})$ ，底盘中心与平动速度 $(v_{xc}, v_{yc})$ **完全连续不受 0.26 m 几何跳变拽偏**。
3. **Q/R 标定与自适应机动**：
   - 过程噪声 $\mathbf{Q}(\Delta t)$ 采用连续白噪声加速度模型（CWNA）： $Q_{pp}=\frac{\Delta t^3}{3}q_a$ 、 $Q_{pv}=\frac{\Delta t^2}{2}q_a$ 、 $Q_{vv}=\Delta t\,q_a$ 。
   - 观测噪声 $\mathbf{R}$ 采用**单目射线各向异性协方差**：沿视线径向方差按 $r_{\text{base}} + k_d d^2$ 放大，垂直视线的横向/垂向方差按像素角分辨率 $(d\sigma_{\text{px}}/f_x)^2$ 缩紧。
   - 结合新息归一化平方（ $\text{NIS} = \mathbf{y}^T\mathbf{S}^{-1}\mathbf{y} > \chi^2_{4,0.99}=13.3$ ）在急停/变向时瞬时放大速度过程协方差，同时设置协方差下界防止长期跟踪后协方差坍缩。
4. **丢失与遮挡恢复**：超时 `25 ms`（实测 `20 ms ≤ 30 ms`）立即置 `valid=False` 触发 `distance=-1.0`；保留先验记忆 `0.65 s`，在 0.5 s 遮挡重现后放大位置/速度先验方差实现 **20 ms（≤ 50 ms）单帧重锁**（见 `results/s3_ekf_tracking_curves.png`）。

---

### 4.4 S4 · 规划器：双弹道对比、不动点提前量与开火决策

1. **Daedalus 角度与发射约定对齐**：经查阅源码 `src/systems/gimbal_pid.rs` 与 `src/ros2/prelude.rs` 严格推导，`GimbalCmd` 中 `yaw = atan2(dy, dx)`（ROS `+Z` 逆时针为正，单位 deg）、`pitch = atan2(dz, hypot(dx, dy))`（水平为 0°，向上为正，单位 deg），`distance = -1.0` 撤除 PID 跟踪。
2. **两种弹道解算对比**（ $v_0=25\text{ m/s},\ g=9.81\text{ m/s}^2,\ \Delta z=0.15\text{ m}$ ）：

| 距离 (m) | 近似公式仰角 (deg) | 解析/RK4 仰角 (deg) | 近似公式落点误差 (mm) | 解析/RK4 落点误差 (mm) |
|---:|---:|---:|---:|---:|
| 2.0 | 5.1823 | 5.1897 | 0.26 | **0.00** |
| 6.0 | 4.1232 | 4.1372 | 1.47 | **0.00** |
| 10.0 | 5.3405 | 5.3800 | 6.86 | **0.00** |
| 15.0 | 7.2784 | 7.3900 | **28.80** | **0.00** |

   在 ≤ 6 m 时两者差异 < 1.5 mm；在 10–15 m 远距或开启空气阻力（`enable_air_drag=true`）时，近似公式因忽略水平分速 $v_0\cos\theta < v_0$ 及气动减速产生显著落点偏低，故默认选用 **Method 2（无阻力解析精确解 / 有阻力 RK4 迭代打靶解）**。

3. **不动点飞行时间提前量**：目标未来位置 $\mathbf{p}(t + t_{\text{tof}} + t_{\text{lat}})$ 与飞行时间 $t_{\text{tof}}(\mathbf{p})$ 耦合构成不动点方程 $t = g(t)$ 。由于目标速度远小于弹速（ $|v_{\text{target}}|/v_0 \le 6/25 = 0.24 < 1$ ），映射 $g$ 为压缩映射，由 Banach 不动点定理保证 3–5 次迭代即可收敛至 `< 0.1 ms`。
4. **小陀螺选板与开火判据**：当 $|\omega_\psi| > 3.5\text{ rad/s}$ 时评估 4 块装甲在 $t + t_{\text{tof}}$ 时刻的法向朝向，自动提前切向正对炮口的下一块装甲；开火同时要求冷启动收敛（`frames >= 8`）、置信度达标、角误差小于目标几何张角约束、以及高速旋转时的正对窗口门控。
5. **位置环 PID 的系统影响**：Daedalus 内部云台本身是 `kp=50, kd=0.1` 的闭环位置伺服，相当于一阶/二阶低通滤波器。若规划器再叠加较强 EMA 平滑会造成双重相位滞后，因此最终配置 `output_ema_alpha = 1.0` 消除额外滞后，由 EKF 负责状态平滑。

---

### 4.5 S5 · 能量机关（进阶加分）

- 严格对齐 Daedalus 大符角速度方程 $\omega(t) = \text{sgn}\cdot[a\sin(\omega t + \phi) + (2.090 - a)]$ （ $a\in[0.780, 1.045],\ \omega\in[1.884, 2.000]$ ）与小符恒速 $\pi/3$ 。
- **为什么用正弦曲线拟合而非纯 EKF**：能量机关做强周期性全局约束运动，普通局部线性 EKF 无法利用跨周期的全局谐波先验，在波峰/波谷转向点必然出现相位滞后；采用有界非线性最小二乘（`scipy.optimize.least_squares`）结合 **3 步中心差分降噪** 直接辨识 $(a, \omega, \phi)$ ，再用闭式解析积分 $\Delta\theta = \int_{t}^{t+\Delta t}\omega(\tau)d\tau$ 预测提前角，实测 **0.75 s** 即完成收敛，RMSE 降至 **0.0667 rad/s**，280 ms 提前角平均误差仅 **0.263°**（见 `results/s5_rune_convergence.png`）。

---

## 5. 工程迭代学习曲线（v1 → v2 → v3）

| 迭代版本 | 关键改动与排查依据 | I1 路线A / 路线B | I5 100ms预测 | I7 首发命中 | I8 连续命中 |
|---|---|---|---|---|---|
| **v1 初版** | 首次跑通全链路；发现 62° 斜视宽高比被 `0.85` 截断、路线 B 0.25× 下采样丢正样本、各向同性大 `R` 导致 `NIS=0.586` 速度严重滞后（B 场景命中 0%） | 0.85 / 0.00 | 0.1081 m | 38.1% | 48.2% |
| **v2 调参** | 放宽斜视宽高比至 `0.52`+端帽补偿、路线 B 改为 0.5× 分组提议、改 CWNA `Q(dt)` 与各向异性 `R`、S5 改 3 步中心差分；但装甲中心状态对小陀螺切向速度存在双重计算 | **1.00 / 0.98** | 0.1206 m | 33.3% | 58.6% |
| **v3 最终** | 升级 S3 为**8 维底盘中心非线性 EKF**（解析雅可比 + 4 槽位相位切换），取消多余 EMA 双重滞后，冷启动门限调至 8 帧 | **1.00 / 0.98** | **0.0350 m** | **47.6%** | **65.7%** |

---

## 6. 已知失效场景、原因分析与分层排查方法

### 已知失效场景
1. **路线 A 单灯条完全遮挡**：几何配对强依赖左右两根灯条，任一灯条完全被前哨站/柱体遮挡时召回为 0（需切换路线 B 或等待遮挡结束 20 ms 重捕）。
2. **极远距（> 10 m）小装甲测距抖动**：10 m 处小装甲仅约 17 px 宽，0.65 px 角点噪声即可引发 ~5.2% 径向测距误差，导致 `A_static_10m` 连续命中率降至 53.8%。
3. **目标瞬时急停/折返拐点**：2 m/s 速度瞬间反向时 EKF 需要约 5–8 帧（0.15–0.25 s）经 NIS 自适应重收敛，期间提前量会出现短暂过冲。

### 命中率偏低时的分层排查 SOP
1. **查 S1（识别层）**：检查 `results/debug/*.png` 4 宫格与角点重投影——确认是否漏检、跨车误配或角点漂移 > 2 px。
2. **查 S2（观测层）**：用静止场景对拍 `/tf` 中 `armor_<id>` 真值与 `reproj_error_px`，验证 TF 链路旋转方向、内外参 `K` 与装甲尺寸配置无符号反转。
3. **查 S3（估计层）**：绘制 `Est vs GT` 曲线与 `NIS` 均值（4 自由度理想均值在 2–6 区间）；若 `NIS << 1` 说明 `R` 偏大导致速度滞后，若估计抖动发散说明 `Q` 偏大或发生切装甲拽偏。
4. **查 S4（规划层）**：在静止目标下单独验证弹道落点（排除速度估计干扰），再对匀速目标扫 `system_latency_s` 验证提前量相位，最后检查 `fire_advice` 门限是否过松。

---

## 7. 考核思考题解答摘要

- **S0 思考题**：仿真采用理想针孔相机模型故无镜头畸变（`D=[0,0,0,0,0]`）；换真实相机需标定内参/畸变系数并在 `solvePnP` 传入非零 `D`（或对关键点调用 `cv2.undistortPoints`）。图像与 `/tf` 时间戳不同步会引入 $\Delta\theta \approx \omega_{\text{gimbal}}\cdot\Delta t$ 的角度误差（例如云台 100°/s 转动时 10 ms 不同步即产生 1° 偏差，在 5 m 处偏差 8.7 cm）。
- **S1 思考题**：曝光变化会整体漂移像素亮度与通道差基线，本实现用每帧动态统计 `T = max(min_diff, mean + k*std)` 替代死常数阈值；跨车误配通过“两灯条间禁止存在第三根灯条”与纵横比/倾角一致性过滤；仿真到真机的 Sim2Real gap 主要在于运动模糊、CMOS 卷帘畸变、LED 过曝泛白与场馆反光，迁移需配合真机无监督域适应/微调与实拍负样本。
- **S2 思考题**：相机外参存在 1° 固定标定偏差时，8 m 处横向位置误差达 $8\times\tan(1^\circ) \approx 0.14\text{ m}$，已超过一整块小装甲宽度（0.135 m），必然导致脱靶。
- **S3 思考题**：冷启动前 0.3 s 速度估计未收敛，规划器通过 `frames_tracked >= min_converged_frames` 禁止冷启动期盲目开火；目标丢失后继续开环外推的误差方差按 $\sigma_p^2(t) \approx \sigma_0^2 + \frac{1}{3}q_a t^3$ 立方增长，通常超过 `0.15~0.25 s` 后外推反而可能指向错误方向，故我们在 25 ms 即停止输出控制（`distance=-1.0`）仅保留后台记忆。
- **第 6 节理论思考题**：
  1. **加速度无显式测量如何得到**：可通过增广状态建立恒加速度（CA）或 Singer 模型 $\mathbf{x}=[p,v,a]^T$，利用位置/速度观测的二阶时序差分与运动学耦合由卡尔曼增益间接推断；或通过多模型交互（IMM）融合 CV/CA/CT 模型。
  2. **高斯条件推断推导不可观测状态**：设联合先验满足高斯分布：

     ```math
     \begin{bmatrix} \mathbf{x}_u \\ \mathbf{z} \end{bmatrix}
     \sim \mathcal{N}\!\left(
       \begin{bmatrix} \hat{\mathbf{x}}_u \\ \hat{\mathbf{z}} \end{bmatrix},
       \begin{bmatrix} \Sigma_{uu} & \Sigma_{uz} \\ \Sigma_{zu} & \Sigma_{zz} \end{bmatrix}
     \right)
     ```

     给定观测 $\mathbf{z}$ 后，不可观测状态 $\mathbf{x}_u$ 的后验条件分布为：

     ```math
     \mu_{u \mid z} = \hat{\mathbf{x}}_u + \Sigma_{uz}\Sigma_{zz}^{-1}(\mathbf{z} - \hat{\mathbf{z}}), \qquad
     \Sigma_{u \mid z} = \Sigma_{uu} - \Sigma_{uz}\Sigma_{zz}^{-1}\Sigma_{zu}
     ```

     其本质是利用运动学预测步建立起的“位置-速度互协方差 $\Sigma_{uz}$”，将位置残差按最优权重投影到未直接观测的速度分量上。
  3. **协方差持续减小（滤波饱和/坍缩）的影响与对策**：长期无大机动观测会使 $\mathbf{P}\to 0$ 、卡尔曼增益 $\mathbf{K}\to 0$ ，滤波器过度相信旧模型而拒绝新观测，目标一旦机动即严重脱靶。对策：添加合理的过程噪声 $\mathbf{Q}$ 、设置协方差对角下界（本代码已实现）、采用渐消记忆因子 $\mathbf{P}_{k\mid k-1}=\alpha \mathbf{F}\mathbf{P}\mathbf{F}^T+\mathbf{Q}$ （ $\alpha > 1$ ）或基于 NIS 的自适应 $\mathbf{Q}$ 放大。
  4. **云台最大加速度缩小 10 倍如何保证命中率与击打时间**：引入**云台动力学前馈与执行延迟建模**（用梯形/S 型时间最优轨迹预测云台到达目标角所需时间 $t_{\text{gimbal}}$ 并纳入不动点总提前时间 $t_{\text{lead}} = t_{\text{tof}} + t_{\text{gimbal}} + t_{\text{sys}}$ ）；对于高速小陀螺不再追着每块装甲剧烈往复加速，而是改为 **“守株待兔”策略**（云台低加速度平稳指向底盘中心/最佳出板窗口角，等装甲旋转进入命中窗时集中点射）。
