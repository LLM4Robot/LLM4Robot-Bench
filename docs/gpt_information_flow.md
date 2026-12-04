# GPT 调用逻辑与仿真信息输入全链路核对

范围：当前 `dev_2.0.0_xcb` 分支的实际代码。只描述已实现的路径；未验证或不存在的内容明确标注。

## 0. 四层总览

| 层 | 何时构造 | 载体 | 代码位置 |
|---|---|---|---|
| 静态指令层 | `GPTPolicy.__init__`，每回合一次 | `instructions` 字符串 → developer message | `policies/gpt.py:43-215` |
| 仿真采集层 | 每个观察 tick | `Observation`（rgb / robot / feedback / grasp_references） | `runner.py:156-161`，`backends/isaacsim.py:387`，`cameras/isaac_rig.py:104`，`robots/adapters.py:502` |
| 请求构造层 | 每次模型调用 | `messages = 历史 pair + 当前 user message` | `policies/gpt.py:240-308`（`observation_message`）、`:328-364`（`act`） |
| 传输层 | 每次模型调用 | `codex_cli` 或 Responses API payload | `policies/codex_cli.py:83-132,231-285`；`policies/responses.py:236-262` |

**模型在每个请求里实际拿到三样东西**：`instructions`（静态文本，含 schema 和全部 operating notes）、`messages`（当前观察 + 前 `history_steps` 轮文本历史）、`schema`（结构化输出约束）。当前默认 `transport = "codex_cli"`，schema 经 `--output-schema` 传给 `codex exec`，不是 Responses API 的 `text.format`。

---

## 1. 静态指令层（`instructions`）

| 信息 | 原始来源 | 进入 instructions 的形式 | 配置来源 |
|---|---|---|---|
| 动作契约 | `gpt.py:61-78` 硬编码 | 绝对世界 TCP、角度制、null=保持测量值、gripper 0/1、stop 语义 | 无开关，固定 |
| 动作 schema | `sparse_schema()` + `with_depth_queries()` + `with_decision_note()` | `json.dumps(self.schema)` 直接嵌入 | `execution.return_home`；`g2_depth_to_3d` |
| 可命令臂 / 物理夹爪宽度 | `config.command_arms`、`config.robot.gripper.width_limits_m` | f-string 注入 | `[robot].active_arms / observation_arms`；robot profile `[gripper]` |
| 夹爪时序 | `ExecutionSettings.from_config(config).gripper_timing` | 固定值 `after_motion` | `[execution]`，该属性不可配置 |
| 臂角色 | `config.arm_roles` | JSON：manipulation / observation / fixed | `[robot]` 三个列表 |
| 观察臂建议 | `config.observation_arms` + `task_id == "L1-02"` 特例 | 长文本建议 | `[robot].observation_arms`、`[task].prompt_protocol` |
| 工作台几何 | `bench_geometry(config)` | `bench.centre_m / size_m / surface_world_z_m` | `[simulation].environment` 决定哪种台面 |
| 基座 world 位姿 | `profile.mounts[].base_pose_wxyz` | `base_poses_world_wxyz` | robot profile `[arms.*]` |
| TCP 定义 | `profile.tcp_pose_wxyz / tcp_source` | `tcp.pose_in_link6_wxyz / source / meaning / axes` | robot profile `[kinematics]` |
| 夹爪标定 | `profile.gripper` | `total_width_limits_m / command / calibration_source` | robot profile `[gripper]` |
| 保守可达半径 | `R5Kinematics.reach_bound_m`（读 URDF） | `conservative_reach_bound_m` + 警告 | robot profile `[asset]`、`[kinematics]` |
| 接触说明 | `operating_notes.py` 固定文本 | `contact` 字段；无力传感器 | 固定 |
| 信息边界声明 | `operating_notes.py` | `information_boundary` | 固定 |
| 操作建议 | `manipulation_guidance(config)` | 长文本：抓取、遮挡、间隙、规划限制 | `grasp_check_mode`、`include_depth` |
| 任务执行协议 | `task_execution_guidance(include_depth=...)` | 阶段规划、复核、512 字符 note 规则 | `include_depth` |
| 碰撞反馈说明 | 仅 `environment == "tuojing_lab_v4"` | `rigid_collision_feedback` | `[simulation].environment` |
| 臂身份协议 | `arm_identities(config)` | `arm_naming`：真机/仿真命名映射、相机归属、坐标规则 | `video_delivery.enabled(config)` |
| 真机技能观察建议 | 同上环境 | `real_skill_observation_guidance` | 固定 |
| 相机角色 | `load_camera_rig().select(config.cameras)` | `camera_roles[name] = {model, parent}` | `[simulation].camera_profile`、`[observation].cameras` |
| 运动后端 / 启动准备 | 固定文本 + `initial_state_description` | `motion_backend`、`startup_preparation` | task factory 的 `prepare_config` |
| G3–G17 披露块 | `information_notes(config)` | `model_visible_information`（仅非空时加入） | `[model_information]` 17 个 bool |
| 深度模式说明 | `g1_depth_map` / `g2_depth_to_3d` | 三段互斥/组合文本 | `[model_information]`、`include_depth` |

**不在 instructions 里的信息**：物体位姿、目标点、评分细则、成功标签、规划器内部几何细节（只有定性的"近似碰撞几何"说明）。

---

## 2. 动态观察层（当前 user message）

`observation_message()` 按固定顺序 append 到 `content` 列表：

| 顺序 | 项 | 原始来源 | GPT 收到字段 |
|---|---|---|---|
| 1 | 文本主块 | `PolicyInput.instruction`（task factory 填充后的模板）、`step`、`observation.time_s` | `instruction / step / simulation_time_s` |
| 2 | 机器人状态 | `R5Adapter.state()` 读关节 + `read_ee_pose` + `kinematics.tcp` | `robot[name] = asdict(ArmState)` + `gripper_normalized_measured` + `tcp_orientation_reference_deg` |
| 3 | 执行反馈 | `R5Adapter.feedback()` 或 runner 改写的 feedback | `feedback = asdict(Feedback)`（status / message / metrics） |
| 4 | 抓取对比图 | `GraspGuard` 生成的 `GraspReference` → `comparison_images()` | 一组 label + BEFORE/CURRENT 并排 PNG，含相机位姿与时间戳 |
| 5 | 每路 RGB | `IsaacSimBackend.capture_rgb()` → `isaac_rig.read()` → `prepare_frame()` | `label`（camera / timestamp / rgb_image_size / owner / calibration）+ `input_image` PNG |
| 6 | 每路深度（G1） | `distance_to_image_plane` annotator → `DepthFrame` → `encode_depth_preview()` | `depth_info`（source / 单位 / 有效比例 / min-max / capture_id）+ 伪彩深度 PNG |
| 7 | 历史 | `GPTPolicy.remember()` 保留的 pair | `messages = [历史 user/assistant...] + [当前 user]` |

### 2.1 相机标定的实际流转

`CameraSpec`（来自 `[simulation].camera_profile` TOML）→ `calibration_metadata()` 生成 `intrinsics_fx_fy_cx_cy`、`distortion`、`resolution`、`T_world_camera_pose_wxyz`、`camera_axes`、`pixel_axes`、`source`、`hardware_calibrated=False`、`capture_id`、`simulation_time_s` → 写入 `RGBFrame.calibration` → `prepare_frame()` **先在原始分辨率上画标注，再缩图**，随后把 `resolution` 改为缩图尺寸、`intrinsics` 用 `resized_intrinsics()` 同步缩放 → 随每帧 label 发给模型。

### 2.2 图像标注（在缩图之前画在原图上）

`visual_aids.annotate()` 用 `project_world()` 把台面网格点（0.1 m 间隔）和每个臂实测 TCP 投影到像素，画白点/青色十字；最多选 12 个 XY 标签以避开 TCP 标签。**不使用物体位姿、分割或抓取点**，原文图在 `recording.save_rgb` 中不受影响。

### 2.3 深度与测距

- G1：`encode_depth_preview()` 的最近邻采样伪彩图，固定显示范围 0.02–2.00 m（裁剪显示），原始 float32 深度不量化、只用于查询。
- G2：`depth_queries` 工具在模型回复中解析，runner 用 `resolve_depth_queries()` 反投影出 `depth_z_m`、`point_camera_opencv_m`、`point_world_m`，通过下一轮 `Feedback("observed", metrics={"depth_queries": ...})` 返回。查询不能与 motion/stop 同发，不推进物理，但消耗同等调用预算。

### 2.4 反馈的所有来源

普通执行：`R5Adapter.feedback()`（`completed / executing / collision_blocked / rejected / not_initialized` + TCP/关节误差）；runner 改写：`stop_rejected`（只给 `task_complete=False` 和 `remaining_decisions`）、`invalid_action`、`action_timeout`、`target_not_reached`、`observed`（深度查询结果）。抓取核验：`GraspGuard` 的 `grasp_check` 状态并入 observation。

---

## 3. 调用逻辑（严格顺序）

1. `cli.run` / `batch` → `resolve_task()` → `load_config()`（合并 workflow profile，校验所有开关）。
2. `execution.execute_task()` → task factory 的 `prepare_config()` 填充 instruction 模板 → `require_cartesian_sim_ready()` → `POLICIES["gpt"] = _gpt_policy`。
3. `_gpt_policy()`：`load_gpt_settings(configs/models/gpt.toml)`；`[policy].reasoning_effort` 可覆盖；`execution.max_decisions` 覆盖 `max_calls`；构造 Codex client 时 `require_chatgpt_login()`。
4. `GPTPolicy.__init__`：校验 workflow；构造 schema、instructions、arm_identities、bench。
5. `runner.run_episode()` 每步：
   - `budget()` 检查外部 deadline / `max_wall_time_s` / `max_steps`；
   - `observe()` 组装 `Observation`；
   - 调用 `policy.act(PolicyInput(instruction, observation, step))`；
   - `act()`：`observation_message()` → 拼历史 → `self.calls += 1` → `client.generate(instructions, messages, schema)`；
   - 解码：`split_decision_note()` → `split_depth_reply()`（G2）→ `decode_sparse_action()`；
   - `remember()` 写入历史，`history_steps=2`，旧轮只剥图片、保留文本；
   - runner 校验并执行动作，失败模型请求无限重试（退避 2/4/8s，预算共享，观察不变）。
6. 传输层：
   - `codex_cli`（当前默认）：`serialize_observations()` 把 instruction 抽成 `task_instruction_ref`，正文压缩成 `Record N, role=...` 文本，PNG 落临时目录；写 `action.schema.json` 与 `robot.instructions.txt`；`codex exec --ephemeral --sandbox read-only --output-schema ... --image ...`；文本超 1 MiB 直接报错，不丢历史。
   - `responses`：`developer` message + `messages` + `text.format=json_schema`；`store=False`、流式、`reasoning.summary=auto`。

---

## 4. 配置形式

| 文件 / 入口 | 管什么 | 关键字段 |
|---|---|---|
| `configs/tasks/*.toml` | 单任务实验条件 | `schema_version=2`、`workflow_profile`、`[task]`、`[robot]`、`[simulation]`、`[observation]`、`[recording]`、`[runtime]`、`[policy]` |
| `configs/workflows/gpt_default.toml` | 共享参数 | seed / max_steps / max_wall_time_s / dt / cameras / include_depth / execution / 相机总览位姿 |
| `configs/models/gpt.toml` | 模型与传输 | `transport="codex_cli"`、`model="gpt-6-astra"`、`reasoning_effort="xhigh"`、`history_steps=2`、`max_calls=150`、`image_max_edge=768`、`timeout_s=9000` |
| `configs/robots/*.toml` | 机器人与夹爪 | URDF 路径、link/joint、TCP、gripper 标定、基座位姿、操作限值 |
| `configs/cameras/*.toml` | 相机内外参 | model / parent / resolution / intrinsics / distortion / optical_pose / asset / clipping |
| `[model_information]`（任务 TOML） | G1–G17 开关 | 17 个 true/false；默认不披露；G1/G2 跟随 `include_depth` |
| CLI `run` / `batch` | 运行期覆盖 | `--depth`、`--policy`、`--model-config`、`--max-calls`、`--wall-time-s`、`--seed`、`--reasoning-effort` |
| 环境变量 `GPT_BENCHMARK_WALL_DEADLINE_MONOTONIC` | 外部墙钟兜底 | batch 写入，runner/host 都检查 |

**优先级**：命令行 > task TOML > workflow profile > 仓库默认。`[policy]` 只允许 `model_config` 和 `reasoning_effort`；`execution.gripper_timing` 等能力开关固定不可配。

---

## 5. 明确不进入 GPT 的内容

`EvaluationState`（评测真值）只对 task evaluator 可见；物体位姿、目标点、详细评分、`success` 标签、规划器碰撞几何内部数据、后处理诊断均不进入 observation 或 instructions。被拒绝的 stop 只泄露"未完成"和剩余决策数。图像标注里的台面网格与 TCP 是**已知固定几何 + 实测机器人状态**，不是任务物体真值。

## 6. 需求 → 文档/代码位置验证表

| 需求 | 位置 |
|---|---|
| 静态指令层逐字段来源 | `policies/gpt.py:61-215`、`policies/operating_notes.py` |
| 每轮观察字段顺序 | `policies/gpt.py:240-308` |
| 原始 RGB / 深度 / 标定生成 | `backends/isaacsim.py:387`、`cameras/isaac_rig.py:104-130`、`cameras/geometry.py:41` |
| 机器人状态字段 | `robots/adapters.py:502-531`、`types.py:ArmState` |
| 图像标注 | `cameras/visual_aids.py:14-76` |
| 深度反投影 | `cameras/depth.py:resolve_depth_queries` |
| 调用与重试 | `policies/gpt.py:328-364`、`runner.py:284-380` |
| 传输 payload | `policies/codex_cli.py:231-285`、`policies/responses.py:236-262` |
| 配置优先级 | `workflow.py:load_workflow`、`config.py:load_config`、`execution.py:_gpt_policy` |
