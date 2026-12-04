# G1–G17 信息披露协议：实现说明

> 范围：只涉及「哪些仿真信息对模型可见」。不改动评分、物理、相机参数、初始布局或任务目标。
> 源清单标题写「26 项」，正文实际列出 G1–G17 共 17 项；本实现按你指定的 G1–G17 落地。

## 1. 配置用法

在**任务 TOML**里新增一个 `[model_information]` 表，逐项写 `true` / `false`：

```toml
[model_information]
g1_depth_map = true
g2_depth_to_3d = true
g3_camera_intrinsics = true
# ... 其余开关
```

- 完整可运行示例：`configs/checks/gpt_model_information.toml`（17 项全开）。
- 开关名与 G 编号一一对应，见下表。
- 不写 `[model_information]` 时行为与改动前完全一致。
- `configs/workflows/gpt_default.toml` 只加了说明注释，**没有写任何开关值**，避免把 depth 类开关的默认值固化掉。

### 默认值规则

| 情况 | 默认行为 |
|---|---|
| G1/G2 未写，且 `observation.include_depth = false` | 关闭（保持 RGB 运行） |
| G1/G2 未写，且 `observation.include_depth = true` | 开启（保持既有 depth 运行） |
| G1 或 G2 显式 `true` | 自动把 `include_depth` 与 `save_depth` 置为 `true` |
| 命令行 `--depth` / `--no-depth` | 最终覆盖配置文件；与开关冲突时以命令行为准 |
| G3–G17 未写 | 关闭；不注入任何新信息 |

各开关彼此独立：G2 的反投影使用相机 frame 自带的内参与畸变，不依赖 G3/G4 的文本披露开关。`--no-depth` 生效时，G1/G2 一律视为关闭。

## 2. G 编号 → 开关 → 数据来源 → 注入方式

| G | 开关名 | 数据来源（代码/文件） | 注入位置 | 默认 |
|---|---|---|---|---|
| G1 相机深度图 | `g1_depth_map` | `RGBFrame.depth` + `cameras/depth.py:encode_depth_preview` | `policies/gpt.py:observation_message`，每个 RGB 视图后追加深度预览图 | 跟随 `include_depth` |
| G2 深度→3D 点 | `g2_depth_to_3d` | `cameras/depth.py:resolve_depth_queries` + `policies/depth_query.py` | action schema 增加 `depth_queries` 工具；结果进入下一轮 feedback | 跟随 `include_depth` |
| G3 内参 fx/fy/cx/cy、分辨率 | `g3_camera_intrinsics` | `CameraSpec.intrinsics/resolution` | `model_information.information_notes` → `operating_notes` → `instructions` | 关 |
| G4 畸变系数 | `g4_camera_distortion` | `CameraSpec.distortion`（OpenCV k1..k6） | 同上 | 关 |
| G5 相机外参/安装位姿 | `g5_camera_extrinsics` | `CameraSpec.optical_pose_wxyz/parent` | 同上 | 关 |
| G6 相机型号/外壳模型 | `g6_camera_model` | `CameraSpec.model/asset` | 同上 | 关 |
| G7 相机 CAD 安装帧 | `g7_camera_cad_mount` | `CameraSpec.asset_pose_wxyz/asset_pose_source/existing_prim_path` | 同上 | 关 |
| G8 裁剪面 near/far | `g8_camera_clipping` | `CameraSpec.clipping_m` | 同上 | 关 |
| G9 标定文件与 provenance | `g9_calibration_provenance` | `CameraRigProfile.calibration_status/notes/source` + 每相机 `intrinsics_source/pose_source` | 同上；显式标注 `hardware_calibrated = false` | 关 |
| G10 机器人 URDF | `g10_robot_urdf` | `RobotProfile.asset_path/asset_robot_name/base_link/ee_link` + 文件 sha256 | 同上；给路径与摘要，不把整份 XML 塞进 prompt | 关 |
| G11 运动学链 | `g11_kinematic_chain` | `RobotProfile.joint_names/tcp_pose_wxyz/tcp_source` | 同上 | 关 |
| G12 基座 world 位姿 | `g12_base_pose` | `RobotProfile.mounts[].base_pose_wxyz/home_positions_rad` | 同上 | 关 |
| G13 夹爪开口标定 | `g13_gripper_calibration` | `RobotProfile.gripper`（width_limits/joint_scale/offset/calibration_source） | 同上 | 关 |
| G14 关节限值/力矩/速度 | `g14_joint_limits` | `RobotProfile.operating_limits` + `limits_source` | 同上 | 关 |
| G15 关节速度/手指位置 | `g15_joint_velocity_fingers` | `ArmState.joint_velocities_rad_s/finger_positions_m/finger_velocities_m_s` | 同上给字段语义说明；实际测量值本来就在每轮 `robot` 状态里 | 关 |
| G16 夹爪时序 | `g16_gripper_timing` | `ExecutionSettings.gripper_timing` | 同上 | 关 |
| G17 相机支架到夹爪末端固定变换 | `g17_camera_to_tcp` | `inv(T_link6_tcp) · T_link6_camera`，由 `pose_transform` / `transform_pose` 计算 | 同上；overview（parent=world）记为 `null` | 关 |

## 3. 代码改动逐步说明

1. **新增 `src/robot_tasks/model_information.py`**
   - `ModelInformation` frozen dataclass：17 个 bool 字段，与 `[model_information]` 的键一一对应。
   - `from_raw(raw, include_depth)`：先校验未知键和类型（必须是真正的 bool，不接受 `1`/`"true"`），再合并默认值；G1/G2 的结果受 `include_depth` 上限约束，命令行关闭 depth 时它们同时关闭。
   - `information_notes(config)`：按开关生成静态信息块；开关全关时返回空字典，不产生任何额外 prompt 文本。

2. **`src/robot_tasks/config.py`**
   - `TaskConfig` 增加 `model_information` 字段，并提供 `.information` property；手工构造 `TaskConfig` 的旧调用方会自动拿到空开关，不会崩溃。
   - `load_config` 在读取 `include_depth` 之前解析开关：G1/G2 为 `true` 时提升 depth 通道；命令行 `--depth/--no-depth` 在其后应用，仍保持最高优先级。

3. **`src/robot_tasks/workflow.py`**
   - `SECTIONS` 增加 `model_information`，允许工作流 profile 携带该表；`_fixed_inputs` 校验键名与 bool 类型。
   - `workflow_metadata` 版本升到 15，并把 17 个开关的实际值写入运行记录，便于复现实验时核对信息面。

4. **`src/robot_tasks/policies/operating_notes.py`**
   - 调用 `information_notes(config)`；仅当结果非空时，才在 operating notes 里加 `model_visible_information` 键。默认不出现，prompt 字节级不变。

5. **`src/robot_tasks/policies/gpt.py`**
   - action schema 的 `depth_queries` 工具由 `g2_depth_to_3d` 控制（原来是 `include_depth`）。
   - 深度预览图的注入由 `g1_depth_map` 控制（原来是 `include_depth`）。
   - 提示词按 G1/G2 拆分：只开 G1 时明确告知「没有深度查询工具」；只开 G2 时给出完整查询说明；两个都关时保留原 RGB-only 文本。
   - `observation_format` 运行元数据按 G1/G2 分别记录。

6. **`src/robot_tasks/runner.py`**
   - `validate_action` 中的深度查询合法性检查追加 `g2_depth_to_3d` 条件，防止绕过 schema 直接提交深度查询。

7. **配置与测试**
   - `configs/workflows/gpt_default.toml`：只加注释。
   - `configs/checks/gpt_model_information.toml`：17 项全开示例。
   - `tests/fixtures/information/`：最小离线 R5 描述、相机 rig 和任务配置，让新测试不依赖 1.5 GB 的 `assets` 子模块。
   - `tests/test_model_information.py`：默认零注入、全开示例、depth 自动提升、命令行覆盖、非法值拒绝、G2 独立性、G17 变换、schema 开关、默认 workflow 元数据基线、legacy TaskConfig 兼容（10 个用例，全部通过）。

## 4. 已知边界

- G3–G6、G12、G13、G15、G16 对应的字段原本就在 calibration / robot state / operating notes 中无条件提供。这些开关控制的是**额外的结构化披露块**，不会因为设为 `false` 而删除底层通道字段（那会破坏深度反投影和状态读取）。它们是「显式告知模型」的开关，不是「物理删除字段」的开关。
- G10 只给 URDF 路径、机器人名、link 名和文件摘要（存在时含 sha256）。整份 URDF 原文不进 prompt；`assets` 子模块未初始化时摘要标注为未验证。
- G1/G2 开启会改变信息面（这是有意的实验条件变更），并自动打开 depth 通道；默认配置不受影响。
- 本实现的开关只影响模型可见信息，不改变相机位姿、机器人 URDF、物理参数或评分逻辑。

## 5. 验证

```bash
cd wb_bench_clone_2
PYTHONPATH="src;tests" D:/anaconda/python.exe -m unittest test_model_information -v
# 以下既有回归测试需要 assets 子模块（git submodule update --init assets）：
PYTHONPATH="src;tests" D:/anaconda/python.exe -m unittest test_rgb_mode test_depth test_workflow -v
```
