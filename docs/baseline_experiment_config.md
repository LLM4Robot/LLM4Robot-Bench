# 无 skill 基线实验配置（GPT Direct / ASPIRE System2）

本轮范围（用户 2026-12-04 确认）：

- 只落地**两个无 skill 基线**：GPT Direct、ASPIRE（System2 MCP 模式）。
- `+skill` 条件本轮不做；skill library 保持上游 ASPIRE 官方原样（见 §5），不注入任何一侧。
- 子任务**同一 seed 跑 3 遍**：seed 固定 0，3 个独立输出目录，不做自动重试或择优。
- 时间预算 **90 分钟（5400 s）**，**保留 150 次调用上限**，两者先到者为准。

## 1. 条件定义

| 条件 | 入口 | 预算落点 | 停止规则 |
|---|---|---|---|
| GPT Direct 无 skill | `tools/batch_run.py` → `robot_tasks.batch` → `GPTPolicy` | `--wall-time-s 5400 --max-calls 150 --seed 0` 冻结进 batch 配置 | `evaluator_gated_continue_within_total_call_budget`（现有规则，未改） |
| ASPIRE System2 无 skill | `python -m robot_tasks.aspire --system2-port` → `R5Host` + MCP 工具 | wall time 来自 task TOML 的 `[runtime].max_wall_time_s`；`--max-decisions 150` 为动作上限 | 原生 evaluator 的 TERMINAL 状态 / max_steps / wall_time_limit |

**重要口径差异**：GPT 的 150 是**模型调用**上限；ASPIRE 的 `--max-decisions` 是**提交的 motion action 数**（含规划器拒绝），不是模型调用数。两者共用 5400 s 墙钟与 seed=0，但"150"计的不是同一个量。这是 adapter 的既有语义，本轮未改。

## 2. 新增文件

| 文件 | 作用 |
|---|---|
| `configs/workflows/gpt_90min_150calls.toml` | 与 `gpt_default.toml` 相比仅两处实质差异：`max_wall_time_s` 18000→5400、`max_steps` 注释更新；`max_decisions = 150` 原本就在默认 profile 中，沿用不改 |
| `tools/experiment_baselines.py` | 生成/执行两个条件的三次重复命令；为 ASPIRE 生成指向 90 分钟 profile 的 task TOML（所有相对路径已绝对化） |

## 3. 命令

在 `wb_bench_clone_2/` 下执行；只打印计划、不启动 Isaac 或模型：

```bash
D:/anaconda/python.exe tools/experiment_baselines.py \
  --output runs/baselines_90min \
  --tasks L1-01 L2-01 L3-04
```

真正执行（需要 Isaac Sim、Codex 登录、assets 子模块、上游 ASPIRE）：

```bash
D:/anaconda/python.exe tools/experiment_baselines.py \
  --output runs/baselines_90min \
  --tasks L1-01 L2-01 L3-04 --execute
```

计划写到 `runs/baselines_90min/experiment_plan.json`，含每条命令的完整 argv。输出目录结构：

```
runs/baselines_90min/
├── experiment_plan.json
├── configs_aspire/<task>.toml             # ASPIRE 专用，指向 90min profile
├── gpt_direct_no_skill/repeat{1,2,3}/<task>/
└── aspire_system2_no_skill/repeat{1,2,3}/<task>/
```

ASPIRE 的 3 个 repeat 用 MCP 端口 8765/8766/8767，避免并发冲突；串行执行时也不会复用同一 server。

## 4. 已验证 / 未验证

| 项 | 状态 | 证据 |
|---|---|---|
| 实验计划脚本生成 2 条件 × 3 repeat × N 任务 | 已验证 | 默认 32 个已实现 benchmark 任务（16 原始 + 16 variant01）生成 192 条命令；`experiment_plan.json` 记录 seed=0 / repeats=3 / wall=5400 / max_calls=150 |
| ASPIRE 专用 task TOML 的路径绝对化 | 已验证（文本层） | 生成的 TOML 中 workflow_profile / profile / camera_profile / model_config 均为绝对路径 |
| 90 分钟 profile 能被 `load_config` 接受 | **已验证** | L1-01 / L2-01 / L3-04 的 ASPIRE 专用配置均解析为 `wall=5400.0, max_decisions=150`；GPT Direct 的 `freeze_config` 冻结配置同样为 5400/150 |
| 相关回归测试 | **已验证** | `test_model_information test_experiment_baselines test_workflow test_rgb_mode test_depth` 共 47 项全部通过 |
| GPT Direct 正式运行 | 未运行 | 需要 Isaac Sim + Codex 登录；本轮未启动付费调用 |
| ASPIRE System2 正式运行 | 未运行 | 同上，且需外部 MCP 客户端提供模型 |

### 验证中发现并修复的两个问题

1. `gpt_90min_150calls.toml` 曾重复写 `max_decisions = 150`（默认 profile 已有该行），导致 `tomllib` 报 `Cannot overwrite a value`。已删除重复行。
2. `experiment_baselines.py` 生成 ASPIRE 配置时，(a) 正则误匹配 `initial_placement_profile` 的路径值；(b) 部分任务自带 `[runtime].max_wall_time_s = 18000` 会覆盖 profile 的 5400。两者已修正，现按任务级强制写 5400。
3. 另修复一个 G1/G2 回归：`dataclasses.replace(config, include_depth=True)` 后 `model_information` 未跟随 depth 变化，导致 depth 相关测试失败；现由 `ModelInformation.with_depth()` 在读取时重新解析未显式写的开关。
4. 全分支复查又发现三处：`information_notes()` 直接读 `model_information` 会在 legacy `TaskConfig` 上抛 `AttributeError`（已改为读 `config.information`）；`baseline_tasks()` 只按 TOML 的 `id` 去重，漏掉全部 16 个 v3 变体（已改用 registry 的公开 ID，现为 32 个任务 / 192 条命令）；`--tasks` 传无效 ID 时报错不清晰（已加前置校验）。

## 5. skill library 的官方配置（仅记录，本轮不接入）

从上游 `NVlabs/ASPIRE` pin `fa00f0e...`（本地 `upstream_ASPIRE/`，HEAD 已核对）读取：

- 位置：`.claude/skills/iterative-debugging/skills/`
- 文件：`grasp.md` (8391 B)、`localize.md` (5799 B)、`manipulation.md` (2538 B)、`task-exploration.md` (6404 B)、`transport.md` (4473 B)、`README.md` (2570 B)，共 30175 B。
- Codex 入口 `.codex/skills/iterative-debugging/SKILL.md` 只是指向 `.claude/.../SKILL.md` 的指针，不重复内容。
- 条目结构：failure signature + when-to-apply guard + validated repair + provenance；由 verifier 独立复现后才 promote。
- 该 library 属于 **LIBERO-Pro / Robosuite CaP iterative-debugging campaign**；上游 `cap_harness` 没有 PhysLadder / LLM4Robot / R5 adapter，本 benchmark 的 `robot_tasks.aspire` adapter 也不加载 skill library。因此"与 ASPIRE 一模一样的 skill 配置"不能通过给 GPT Direct 拼文本实现，需要另行实现 R5 的 CaP campaign（本轮不做）。

## 6. 需求 → 位置验证表

| 需求 | 位置 |
|---|---|
| 无 skill GPT Direct 命令 | `tools/experiment_baselines.py:gpt_commands` |
| 无 skill ASPIRE System2 命令 | `tools/experiment_baselines.py:aspire_commands` |
| 同 seed 3 次重复 | `tools/experiment_baselines.py:SEED/REPEATS`，3 个独立输出目录 |
| 90 分钟 + 150 调用 | `configs/workflows/gpt_90min_150calls.toml`；GPT 侧另有 `--max-calls 150 --wall-time-s 5400` |
| ASPIRE 预算注入 | `tools/experiment_baselines.py:aspire_commands` 生成绝对化 task TOML |
| 官方 skill 配置溯源 | §5；本地 `upstream_ASPIRE/.claude/skills/iterative-debugging/skills/` |
| 停止规则 | 未改；见 `docs/gpt_information_flow.md` 与 `runner.py:391-425` |
