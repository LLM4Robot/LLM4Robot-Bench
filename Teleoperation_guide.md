# R5 双臂遥操作（Teleoperation）使用指南

本指南面向**第一次使用**的团队成员：在服务器上启动 Isaac Sim 仿真，通过**浏览器**用键盘实时控制 R5 双臂机械臂，任何人只要能连上这台服务器、本地有一个浏览器即可，**无需安装 Isaac Sim / Kit Remote / 任何插件**。

- 代码位置：`/home/chenbo/llm4robot/third-party/xcb_teleoperation_dev`（独立分支 `xcb_teleoperation_dev`，与 GPT 仿真实验 `dev_2.0.0_xcb` 完全隔离，可同时运行、互不干扰）。
- 画面方案：`--viewer-port` 起一个标准库 HTTP 服务，把三路相机帧推到网页；网页同时捕获键盘按键回传服务器。
- 前提：服务器已就绪（Isaac Sim 5.1 在 `/data/isaac/venv51`，cuRobo 在 `/home/chenbo/llm4robot/runtime/r5-curobo`），本仓库 assets 子模块已初始化。这些由维护者负责，使用者无需关心。

---

## 1. 一句话启动（最常用）

在**服务器的一个新终端**里执行：

```bash
cd /home/chenbo/llm4robot/third-party/xcb_teleoperation_dev
bash tools/teleop.sh --gpu 4 --arm left --viewer-port 8085
```

看到下面两行就是启动成功：

```
VIEWER http://127.0.0.1:8085  (VSCode-forward this port, open in browser)
TELEOP_READY L/R select arm | W S A D Q E jog ...
```

> `--gpu` 请按当前空闲显卡选（见 §6）；每人用**不同的 `--viewer-port`**（如 8085 / 8086 / 8087 …），互不冲突。

---

## 2. 正确启动的四条铁律（重要）

之前的 segfault（段错误）和"画面突然断流"几乎都源于违反下面几条，请务必遵守：

1. **用全新终端启动**：不要在一个跑过旧遥操作、按过 `Ctrl+Z`、或有过后台任务（`[1]+`）的终端里重启。最稳妥是关掉旧 VSCode 终端标签，开一个全新的。
2. **全程前台运行**：命令末尾**不要加 `&`**，运行期间**不要按 `Ctrl+Z`**（它会把进程挂起成 `T` 状态，导致画面冻结、原生库状态错乱）。要停止就按 `Ctrl+C`。
3. **命令不要带多余转义符**：直接复制本指南的命令，不要在 `bash` 前加 `\`、不要粘贴 Markdown 的 ```` ```bash ```` 标记。
4. **一次只开一个实例占用同一端口**：重启前确认上一个实例已退出。若不确定，换新端口（如 8086）最省事。

自检命令（不启动仿真，1 秒完成，可随时验证环境是否正常）：

```bash
cd /home/chenbo/llm4robot/third-party/xcb_teleoperation_dev
python3 tools/teleop_keyboard.py --self-test
# 输出 CONTROLLER_SELF_TEST_OK 即正常
```

---

## 3. 打开网页画面（VSCode 端口转发）

1. 在 VSCode 的 **PORTS（端口）面板**点 **Forward a Port**，输入 `8085`（与你启动时的 `--viewer-port` 一致）。
2. 本地浏览器打开：`http://127.0.0.1:8085`
3. 页面顶部会显示连接状态和三路相机画面：
   - `overview`（全局视角）、`left_wrist`（左腕）、`right_wrist`（右腕）
   - 画面约每 200 ms 自动刷新。
4. 页面顶部状态栏：
   - 绿色 **状态正常** = 一切正常；
   - 红色 **⚠ REJECT arm=... code=goal_ik_not_found ...** = 该次移动目标不可达（见 §7），机械臂保持原位，换方向即可。

> 若多人同时使用：每人转发各自的端口（8085/8086/…），并在各自浏览器打开对应地址。

---

## 4. 网页键盘操作

先**点击网页任意位置**让页面获得键盘焦点，然后：

1. **选臂**：按 `L` 选左臂、`R` 选右臂（顶部状态栏显示当前臂）。
2. **移动**：**长按**方向键移动末端执行器（EEF 局部坐标系），松开即停：

| 按键 | 方向 | 按键 | 方向 |
|------|------|------|------|
| `W` | 前 | `S` | 后 |
| `A` | 左 | `D` | 右 |
| `Q` | 上 | `E` | 下 |

3. **夹爪**：`Z` 闭合、`X` 张开。
4. **腕部旋转**：`J` 顺时针、`K` 逆时针（绕局部 +X）。
5. **速度**：`1`/`2`/`3`/`4` = x1/x2/x3/x4（默认 x1，越快的档位每步位移越大）。
6. **注意**：网页用 keydown/keyup 主动推送，**必须长按**才会连续移动；轻点一下只走一步。

---

## 5. 一次完整的实际测试流程（推荐照做）

目标是验证"网页按键 → 机械臂真实运动"整条链路：

1. **启动 + 转发 + 开网页**：按 §1、§3 做，确认三路画面出现、状态栏绿色。
2. **选臂**：网页按 `R`（选右臂），状态栏显示 `arm=right`。
3. **小步移动**：按 `2`（x2 速度），长按 `W` 约 2 秒，观察 `overview` 画面里右臂末端是否前移。
4. **看终端反馈**：服务器终端会打印 `STEP n arm=right tcp=(...)`，表示目标已下发（这是下发值，不是实测到达值）。
5. **换方向**：长按 `S` 让机械臂退回，再试 `A`/`D`/`Q`/`E` 感受各方向。
6. **夹爪**：按 `Z`/`X` 看夹爪开合。
7. **异常演示**：若长按 `W` 一直顶到工作空间边界，会出现 `REJECT ... goal_ik_not_found`，网页变红——这是**正常的保护机制**，按 `S` 退回、状态栏会恢复绿色。
8. **结束**：回服务器终端按 `Ctrl+C`，看到 `TELEOP_DONE` 即正常退出。

---

## 6. 参数与显卡选择

### 选择空闲显卡

启动前先看哪张卡空闲（在服务器上）：

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
```

选**已用显存最小**的那张（本机常有多人/他人任务占卡）。例如卡 4 空闲就用 `--gpu 4`。注意：即使显示占用较高，只要还剩十几 GB 通常也能启动；但如果启动即 segfault，优先换一张更空的卡或等占用下降。

### 常用启动参数

```bash
bash tools/teleop.sh --gpu 4 --arm left --viewer-port 8085 [其他参数]
```

| 参数 | 含义 | 默认 |
|------|------|------|
| `--gpu N` | 仿真使用的 GPU 编号 | 0（config 默认，通常需显式指定） |
| `--arm left\|right` | 初始选中的臂 | `left` |
| `--viewer-port N` | 网页查看器 HTTP 端口 | 0（不启用，必须指定才能用浏览器） |
| `--step-m X` | x1 速度下每步位移（米） | 0.012 |
| `--jog-ticks N` | 每步连续执行多少控制周期（越大越连贯） | 24 |
| `--timeout-s N` | N 秒后自动停止（0=不限时） | 0 |
| `--config PATH` | 指定任务 config | `configs/tasks/l2_02_middle_book_extraction.toml` |
| `--self-test` | 离线自检，不启动仿真 | — |

### 速度/流畅度调节（seeds）

默认 `IK_SEEDS=6 / TRAJOPT_SEEDS=2`，兼顾速度与成功率。想更快可加前缀（响应更快，但复杂姿态偶尔 IK 失败——失败会显示红字且不会崩溃）：

```bash
GPT_BENCHMARK_IK_SEEDS=1 GPT_BENCHMARK_TRAJOPT_SEEDS=1 \
  bash tools/teleop.sh --gpu 4 --arm left --viewer-port 8085
```

---

## 7. 常见问题排查

| 现象 | 原因 | 处理 |
|------|------|------|
| 网页三路画面变裂图、终端程序退出 | 进程崩溃/被挂起 | 用**全新终端**重启，勿按 `Ctrl+Z`；详见 §2 |
| `Segmentation fault (core dumped)` | 多半是旧终端残留的挂起进程组/后台 job 状态错乱 | 关掉旧终端开新的；确认无残留（§8）；换新端口 |
| `ModuleNotFoundError: No module named 'numpy'` | 用错 Python | 用 `tools/teleop.sh` 启动（它自动选对 Python），不要直接 `python tools/teleop_keyboard.py` |
| `ModuleNotFoundError: No module named 'curobo'` | planner Python 环境变量丢失 | 用 `tools/teleop.sh` 启动；它会设置 `GPT_BENCHMARK_PLANNER_PYTHON` |
| 端口访问 404 / 连不上 | `--viewer-port` 与 VSCode 转发端口不一致 | 确认两处端口相同 |
| 网页红色 `REJECT ... goal_ik_not_found` | 目标点超出工作空间或奇异位形 | 正常保护；反向移动或降速（`1`/`2`）即可，会话不会中断 |
| 按键无反应 | 网页没获得键盘焦点 / 轻点未长按 | 先点击网页，再**长按**按键 |
| 启动报端口被占用 | 同一端口已有实例 | 换一个 `--viewer-port`，或结束旧实例 |

---

## 8. 清理残留（维护用）

正常情况下使用者无需做这一步；排查异常时可执行：

```bash
# 查看是否有本仓库的遥操作进程
ps -eo pid,stat,args | grep -E 'teleop_keyboard|xcb_teleoperation' | grep -v grep

# 若确认是自己的残留进程，结束它（把 PID 换成实际值）
kill <PID>
```

> 注意：服务器上还有他人的仿真与 planner 进程（如 lzhaowang、bowenjing 的任务），**只结束你自己启动的**进程，勿误杀他人任务。

---

## 9. 与你日常 GPT 实验的关系

本工具位于独立分支/目录 `xcb_teleoperation_dev`，对架构代码 `src/robot_tasks/backends/settings.py` 的改动是**默认关闭**的可选字段（`livestream_port` 等，默认 0 时行为不变），对 `planning/worker.py` 的 IK seeds 改为环境变量可配（默认仍是原值）。因此：

- 你在 `dev_2.0.0_xcb` 上跑的 GPT 仿真实验**完全不受影响**；
- 两套可以同时运行，只是各自占用不同的 GPU 与端口。
