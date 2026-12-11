# teleop_keyboard — R5 双臂键盘遥操作（独立分支 xcb_teleoperation_dev）

本工具位于**独立目录/分支** `/home/chenbo/llm4robot/third-party/xcb_teleoperation_dev`
（分支 `xcb_teleoperation_dev`，HEAD 基于 `dev_2.0.0_xcb`），与真正的 GPT 仿真实验
（`dev_2.0.0_xcb`）完全隔离，可同时运行、互不干扰。浏览器一体化：`--viewer-port` 提供
三路相机画面 + 网页键盘控制，本地只需浏览器。

## 性能（卡顿原因与优化，实测）

- 根因：cuRobo `num_ik_seeds=32` 时每次 jog 的 solve 稳定 3.4–3.6 秒，是瓶颈（非网络/画面）。
- 本分支把 seeds 改为**环境变量可配置、默认仍是 32**（不影响实验），`teleop.sh` 启动时
  默认设 `GPT_BENCHMARK_IK_SEEDS=6 / TRAJOPT_SEEDS=2`；设成 `1/1` 实测 solve 降到 0.83 秒/次
  （首次含 JIT 仍 ~3.4s）。
- 工具层把 jog 连续执行长度从 8 tick 提到 24 tick、步长 0.005→0.012 m：一次规划后机械臂
  连续运动更久，观感明显连贯。
- 想更快：`GPT_BENCHMARK_IK_SEEDS=1 GPT_BENCHMARK_TRAJOPT_SEEDS=1 bash tools/teleop.sh ...`
  （seeds 越低越快，但复杂姿态 IK 成功率可能下降；当前 0.83s/步是流畅与成功的折中）。

## IK 失败不再杀死会话（容错修复）

曾出现：连续同向 jog 到工作空间边界/奇异位形时，planner 返回 `goal_ik_not_found`
（`PlanningFailure`），异常从 `worker → client.plan → robot.apply → 主循环 bridge.apply`
一路冒泡，导致**整个进程退出、viewer 停止、浏览器画面变裂图**。这曾表现为"运行中突然断流"。

已修复（commit `cac751e`，仅工具层 `tools/teleop/r5_bridge.py`，不动架构）：
`R5Bridge.apply()` 捕获 `ValueError`（`PlanningFailure` 是其子类），把失败转成
`REJECT arm=... code=...` 日志并调用一次 `idle_step()` 保持场景存活，**跳过该步而非退出**。
架构在拒绝时会保留上一目标（adapters.py: "Retain previous targets"），因此跳过是安全的。
验证：用真实 `PlanningFailure` mock `robot.apply` 抛错，`apply()` 返回 REJECT、backend 存活、`RESILIENCE_TEST_OK`。

**使用影响**：现在遇到不可达目标，终端会打印 `STEP n REJECT arm=... code=goal_ik_not_found ...`，
机械臂保持原位，你可以换方向/降速继续，会话不会中断。若连续 REJECT，说明目标已在工作空间
边界，反向 jog 或按 `2/1` 降速即可。

### IK 失败显示在网页 + 按键说明修正（commit `d5dc075`）

- **网页显示**：viewer 增加事件状态；`bridge.apply` 返回 REJECT 时主循环调 `viewer.set_event()`，
  网页顶部状态栏由绿色"状态正常"变为红色 `⚠ REJECT arm=... code=goal_ik_not_found ...`，
  所有人都能看到；下一次成功 jog 后自动恢复绿色。其他执行/空闲异常也会显示且不杀进程。
- **按键说明修正**：网页原写成 `W A S D` = 前/后/左/右（A/S 标反了）。正确映射（与 controller 一致）：
  **W=前 S=后 A=左 D=右 Q=上 E=下**（EEF 局部坐标）。网页已改为逐键标注。

通过长按键盘按键，在 SSH 终端里 jog 选中机械臂的末端执行器（EEF）。控制链路与仓库固有仿真架构**完全解耦**：改键位、速度或坐标逻辑不会触碰任何 `robot_tasks` 代码。

## 分层结构（独立性设计）

| 文件 | 职责 | 依赖 |
|------|------|------|
| `tools/teleop/controller.py` | 控制链路全部逻辑：键位映射、选臂/速度、长按判定、EEF 局部 jog 数学 | **零** `robot_tasks` / Isaac Sim / numpy；纯 Python，可独立测试 |
| `tools/teleop/r5_bridge.py` | 仿真适配：把控制意图翻译成原生 `Action`，驱动 `R5Adapter` + cuRobo IK | 唯一 import `robot_tasks` 的层 |
| `tools/teleop_keyboard.py` | CLI 入口，只把上面两者接起来 | 仅组装 |
| `tools/teleop.sh` | 命令启动脚本，封装环境变量与默认 config | bash |

控制意图以纯数据 `MotionIntent(arm, target_pose, grip)` 在两层之间传递。要改方向、加速度、换键位 → 只改 `controller.py`；要换仿真后端 → 只换 `r5_bridge.py`；两者都不需要改 `src/robot_tasks/**`。

**已核验**：部署后 `git diff --stat` 为空——现有架构文件零改动，全部为新增文件。

## 命令行启动接口（逐步）

`teleop.sh` 会自己 `cd` 到仓库根，所以**可以从任意目录用绝对路径调用**，不需要先进仓库。登录 shell 默认在 `/home/chenbo`，那里没有 `tools/teleop.sh`，这就是 `No such file or directory` 的原因。

参数之间用**空格**分隔，不要用 `/`。

第 1 步 — 确认脚本存在并从任意目录跑离线自检（不需要仿真环境）：

```bash
bash /home/chenbo/llm4robot/third-party/xcb_teleoperation_dev/tools/teleop.sh --self-test
```

预期输出末尾为 `CONTROLLER_SELF_TEST_OK`，`python = /usr/bin/python3`。

第 2 步 — 选一个带依赖的 Python。本机现实情况：`/usr/bin/python3` 无 numpy，不能跑仿真；`/data/isaac/venv51/bin/python` 有 numpy/isaacsim/torch 但**无 curobo**。用下面的命令核对：

```bash
/data/isaac/venv51/bin/python -c "import numpy,isaacsim; print('base deps OK')"
/data/isaac/venv51/bin/python -c "import curobo; print('curobo OK')"
```

第 3 步 — 完整启动命令（参数空格分隔，不要用 `/`）。`teleop.sh` 会**自动探测**带 isaacsim+numpy 的 Python（本机为 `/data/isaac/venv51/bin/python`），无需手动设 `TELEOP_PYTHON`：

```bash
cd /home/chenbo/llm4robot/third-party/xcb_teleoperation_dev
bash tools/teleop.sh --gpu 3 --arm right
```

也可从任意目录用绝对路径。可选覆盖：`TELEOP_PYTHON=/path/to/python`（显式指定仿真 Python）。

**不要加 `--gui`**：这台机器没有 X display（DISPLAY 为空、无 Xvfb/x11vnc），`--gui` 不会弹出任何窗口，反而不符合当前 headless 配置。当前版本是纯终端遥操作——画面需另配 Isaac Sim livestream（见下）。

不用脚本、直接调 CLI：

```bash
cd /home/chenbo/llm4robot/third-party/xcb_teleoperation_dev
PYTHONPATH=src /data/isaac/venv51/bin/python tools/teleop_keyboard.py --config configs/tasks/l2_02_middle_book_extraction.toml
```

离线自检与帮助（不需要 Isaac Sim / assets）：

```bash
bash /home/chenbo/llm4robot/third-party/xcb_teleoperation_dev/tools/teleop.sh --self-test
bash /home/chenbo/llm4robot/third-party/xcb_teleoperation_dev/tools/teleop.sh --help
```

关于默认 config：`teleop.sh` 默认用 `configs/tasks/l2_02_middle_book_extraction.toml`。必须是 `configs/tasks/` 下的标准任务 config（这样 `get_spec()` 才认），且双臂都在 `command_arms` 里才能同时控制左右臂。不要用 `configs/checks/tuojing_lab.toml`——它是 integrationtest 专用，`get_spec()` 会报 `Unknown task ID: TUOJING-LAB`。

**当前实测状态（全部打通）**：assets 已接入、cuRobo 独立环境已装好、L2-02 config 双臂解析通过，已在服务器上完成仿真实跑：进入 `TELEOP_READY`、注入 `r`+`p` 显示 `STATE arm=right speed=x1`、长按 `w` 触发 `STEP 1 arm=right tcp=(...)` 实际下发 jog、Ctrl-C 正常退出。详见"验证记录"章节。

GPU 选择：机器有多张卡，部分被他人任务占满。用 `--gpu N` 指定仿真使用的卡（运行时 config 覆盖，不改文件）。**不要用 `CUDA_VISIBLE_DEVICES` 选卡**——Omniverse 对此有警告且会导致 "CUDA bad state"。planner 子进程会通过 `GPT_BENCHMARK_PLANNER_PYTHON` 继承主进程的 GPU 设置。

## 键位

先按 `L` 或 `R` 选中左/右臂；未选臂时运动键无效。之后**长按**动作键持续 jog，松开即停（依赖 SSH 终端按键自动重复）。

| 键 | 动作 | 局部轴 / 语义 |
|----|------|---------------|
| `L` / `R` | 选择左 / 右臂 | — |
| `W` / `S` | TCP 前 / 后 | ±X（沿手指前方） |
| `A` / `D` | TCP 左 / 右 | −Y / +Y |
| `Q` / `E` | TCP 上 / 下 | ±Z（横向） |
| `Z` / `X` | 闭合 / 张开夹爪 | gripper = 0 / 1 |
| `J` / `K` | 腕部顺 / 逆时针 | 绕局部 +X |
| `1` `2` `3` `4` | 速度 x1 / x2 / x3 / x4 | 位移与转角同步放大 |
| `H` / `P` | 帮助 / 打印状态 | — |
| `Ctrl-C` | 退出 | — |

局部轴取自仓库 `src/robot_tasks/policies/operating_notes.py` 的 TCP 约定：`+X forward along the fingers, +Y jaw closing, +Z transverse`。符号是设计选择，翻转方向只需改 `controller.py` 顶部 `TRANSLATE` / `ROTATE` 表。

**语义**：这是"按一步走一步、按住连续走"的离散 jog，不是 60 Hz 实时位置流控。每步是新的 world TCP 目标，交给 cuRobo 解 IK；`--step-m`（默认 0.005 m）/ `--rot-deg`（默认 3°）是 x1 的单步量，x4 乘四。每次目标变化都要重新规划，存在求解延迟。

## 运行前提

1. **双 Python 架构**（这是本框架的官方设计，不是权宜之计）：
   - 主进程（Isaac Sim + robot_tasks）：`/data/isaac/venv51/bin/python`，有 `isaacsim`/`torch`/`numpy`，用 `TELEOP_PYTHON` 指定。
   - planner 子进程（cuRobo）：独立的 `r5-curobo` venv，通过 `GPT_BENCHMARK_PLANNER_PYTHON` 环境变量指定。`teleop.sh` 已自动把它设为 `/home/chenbo/llm4robot/runtime/r5-curobo/bin/python`。
   - cuRobo venv 按仓库官方 `tools/setup_curobo.sh` 的版本安装：Python 3.11 + torch 2.9.1 + cuda-core[cu12] + NVlabs/curobo 固定 commit `78fd485`，源放在 `/home/chenbo/llm4robot/runtime/`。因为机器无 conda，改用 `python3.11 -m venv` 等效实现（清华 PyPI 镜像加速）。
2. 资产：**已接入**。用户把 `PhysLadder-Assets`（commit `9693683`，1.7G，与 gitlink 锁定版本一致）放在 `/home/chenbo/llm4robot/third-party/PhysLadder-Assets`。在 `dev_2.0.0_xcb/` 下用它作源做了标准 submodule 初始化（不是软链接，这样 `git status` 干净、架构零改动）：
   ```bash
   cd /home/chenbo/llm4robot/third-party/xcb_teleoperation_dev
   git config submodule.assets.url /home/chenbo/llm4robot/third-party/PhysLadder-Assets
   git -c protocol.file.allow=always submodule update --init assets
   ```
   `assets` 现 checkout 到锁定 commit `96936831`，`assets/tuojing/l1_scoring_geometry.json` 可见，`robot_tasks.registry` 导入成功（33 个任务）。若换 checkout，重跑上面两条命令即可（从本地源克隆，不重复从 GitHub 下载）。
3. 交互式 SSH TTY（`termios` 读原始键盘；管道/非 TTY 会拒绝启动）。
4. 不与机器上他人正在运行的 Isaac Sim 实验抢 GPU（用 `nvidia-smi` / `ps` 先确认）。

## 验证记录

| 项 | 结果 | 证据 |
|----|------|------|
| 控制链路离线自检 | ✅ | `CONTROLLER_SELF_TEST_OK`（本地+服务器）、四文件编译通过 |
| 架构零改动 | ✅ | `git diff --stat` 空，仅 4 个新增工具文件 |
| 资产完整性 | ✅ | `verify_runtime_assets.py`：325 文件 / 1434.7 MiB |
| cuRobo 安装 | ✅ | `CUROBO_INSTALL_OK 2.9.1+cu128`，torch/curobo/warp/robot_tasks 均可 import，GPU 可见 |
| planner 初始化 | ✅ | `CUROBO_WORKER_INIT_OK`，Warp kernel 编译成功，curobo commit `78fd485` 与仓库 `assets.py` 的 `REVISION` 一致 |
| 仿真启动到 READY | ✅ | `TELEOP_READY` + `EXIT=0`，L2-02 场景构建/preparation 完成 |
| 按键→选臂/速度/状态 | ✅ | 注入 `r`/`p` → `STATE arm=right speed=x1` |
| 长按→jog 下发 | ✅ | 长按 `w` → `STEP 1 arm=right tcp=(0.404, 1.318, 1.054)` |
| Ctrl-C 退出 | ✅ | `TELEOP_STOP by user`，`EXIT=0` |

## 验证边界（未验证项，勿当作已确认结论）

- **控制链路已充分验证**：终端键盘与网页键盘两条路径都做过端到端实跑（选臂、长按 jog、TCP 目标下发、IK 失败推送网页、进程容错），STEP 目标值如 `(0.404, 1.318, 1.054)` 是**下发值**，不是机械臂实测到达值。
- **仍未验证**：机械臂实际物理运动的幅度/精度/轨迹跟踪误差，以及完整手感（需你在真实场景操作确认）；这些不是工具逻辑问题，属物理执行层。
- A/D、Q/E、J/K 的符号依据仓库 TCP 约定做映射，属设计选择，需你按场景确认手感后决定是否翻转（网页现已逐键标注 W前/S后/A左/D右/Q上/E下）。
- 网页模式用 keydown/keyup 主动推送按键，不依赖 SSH 客户端的自动重复；终端模式才依赖，若客户端关闭重复需连按或调大 `--hold-timeout`。
- `--gui` 模式未验证（机器无 X display，只测了 headless）。画面查看走 `--viewer-port` 浏览器方案，与 `--gui` 无关。

## 关于图形界面与实时画面

后端默认 `headless=true`，不渲染窗口；本机无 X display/Xvfb/x11vnc，加 `--gui` 也不会弹窗。启动后只看到终端 `TELEOP_READY` 属正常。

### 推荐：`--viewer-port`（浏览器一体化：看画面 + 键盘控制，零本地配置）

这是完全服务器侧的方案，**本地只需要一个浏览器**——不需要 Kit Remote、不需要 UDP 隧道、不需要装任何包。实现在 `tools/teleop/viewer.py`：标准库 HTTP 服务，一个网页同时提供三路相机实时画面和键盘捕获；按键经 `POST /key` 发给服务器，与本地终端键盘走同一条控制链路。

**单人/每人独立实例用法**：

```bash
cd /home/chenbo/llm4robot/third-party/xcb_teleoperation_dev
bash tools/teleop.sh --gpu 3 --arm left --viewer-port 8080
```

不同人各自启动独立实例（各自选 GPU、各自 `--viewer-port`，如 8080/8081/8082），VSCode 分别转发各自端口，各自浏览器打开 `http://127.0.0.1:对应端口` 即可。实例之间进程、场景、控制状态完全隔离。

浏览器页面里：先按 `L`/`R` 选臂，再长按 `WASDQE`/`ZX`/`JK`、`1-4` 调速；页面顶部状态栏显示当前臂与速度。松开键即停。

实测：`0.0.0.0:8080` LISTEN；`GET /` 200 HTML 含三路相机；`/frame?cam=overview` 200 image/jpeg（1280×954, 84KB）；`POST /key?k=r&v=down` → `/keys` 返回 `arm=right`；长按 `w` → `STEP 1 arm=right tcp=(0.404,1.318,1.054)` 实际 jog 下发。查看器独立线程，异常隔离，不影响控制链路。

**与 Viser 的区别（如实说明）**：本查看器显示的是 Isaac Sim 相机**原生渲染帧**（overview/双腕），不提供 Viser 那种可旋转的 URDF 3D 机器人模型。它满足"在浏览器里看到仿真、用键盘控制机械臂"，但不是可自由转视角的全 3D 场景。

### 备选：`--stream-port`（Isaac WebRTC，需 Kit Remote 客户端）

如果你更习惯 Isaac 原生 WebRTC / Kit Remote，也支持（下面）。但它是 WebRTC 流，需要桌面客户端 + TCP/UDP 双端口转发，比上面的浏览器方案重。

经你授权，对架构做了**最小且默认关闭**的改动，仅 `src/robot_tasks/backends/settings.py` 一个文件（+45/-2 行）：新增 `livestream_port` / `livestream_public_address` / `livestream_media_port` 三个可选字段，`application_config()` 在端口 >0 时把 Kit experience 切到 `isaacsim.exp.full.streaming.kit` 完整路径并加 livestream 参数。默认值 0 时返回的 config 与改动前**完全一致**，所有既有实验不受影响。

工具层用法：

```bash
cd /home/chenbo/llm4robot/third-party/xcb_teleoperation_dev
bash tools/teleop.sh --gpu 3 --arm right --stream-port 49200
```

启动后终端打印 `LIVESTREAM endpoint = 8.146.234.217:49200`。实测 `0.0.0.0:49200` 正常 LISTEN，`omni.kit.livestream.core/webrtc`、`omni.services.livestream.nvcf` 扩展均加载成功。

**客户端连接（实测结论）**：Isaac Sim 5.1 WebRTC 服务端**不提供网页客户端**，须用 **Omniverse Kit Remote**（Launcher 桌面客户端）。在客户端的 Server 栏填服务端 IP（本机 `8.146.234.217`）后 Connect；不需要在浏览器开 http 地址（`curl` 该端口返回 501 是正常的，它是 WebRTC 信令端口）。服务器本身没装 Kit Remote，客户端装在你本地机器。

**端口（本机 Isaac Sim 5.1 实测/配置确认）**：
- 信令（WebRTC signaling）：`--stream-port` 指定的端口，例 49200（TCP）。
- 媒体（RTP/UDP）：默认 `47998–48020` 动态分配；传 `--stream-media-port 47998` 可固定为单一 UDP 端口（`fixedHostPort=47998`），便于 VSCode 只转一个 UDP 口。
- 若本地与服务器直连：安全组/防火墙放行上述端口，客户端填服务器公网 IP。
- **VSCode 端口转发（你采用的方案）**：VSCode 自带转发只支持 TCP，UDP 媒体口必须装 `Remote UDP Tunnel`（作者 efokschaner）插件补。步骤见下。

### VSCode 转发 + Kit Remote 完整步骤

1. VSCode 连到服务器（Remote-SSH）。在 PORTS 面板转发信令：`49200 → 127.0.0.1:49200`（TCP）。
2. 装 `Remote UDP Tunnel` 插件，`Ctrl+Shift+P` → `Remote UDP Tunnel: Forward a Port` → 输 `47998`，确认本地监听的 UDP 口严格是 47998。
3. 服务器启动（媒体口固定为 47998、SDP 宣告回环地址）：
   ```bash
   cd /home/chenbo/llm4robot/third-party/xcb_teleoperation_dev
   bash tools/teleop.sh --gpu 3 --arm right \
     --stream-port 49200 --stream-address 127.0.0.1 --stream-media-port 47998
   ```
4. 本地 Kit Remote 的 Server 栏填 `127.0.0.1`，Connect。若连上黑屏，几乎都是 UDP 47998 隧道没通（VSCode 只转了 TCP）。

注意：新参数名（Isaac 6.x 的 `primaryStream/publicIp`）本机 5.1 不支持，别混用。`fixedHostPort=47998` 的参数已注入并确认出现在 Kit 启动参数里，但 UDP 口是 WebRTC 按需绑定的，启动时 `ss -lun` 看不到它属正常——实际是否固定需客户端连上后验证。

**已验证 stream 不影响控制**：`--stream-port 49200` 下长按 `w` 仍产生 `STEP ... tcp=(...)` 正常 jog（`TELEOP_READY` / `TELEOP_STOP` 均正常）。日志里 `ROS2 Bridge startup failed` 是 streaming app 默认加载 ROS2 扩展但机器无 ROS2 环境所致，与遥操作/画面无关，可忽略。

### 备选：虚拟显示 + VNC

装 Xvfb + x11vnc 后用 `--gui` 从 VNC 看，需要装系统包（未实施）。
