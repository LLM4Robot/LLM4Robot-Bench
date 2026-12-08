# ARX R5 workbench

Use this frontend with the GPT6-ARX5 R5 workbench backend. It provides manual jogging and return-to-start for an operator supervising a tabletop task. The backend supplies arm and camera feedback, command routing, and the existing SDK protection and heartbeat handling. [Upstream workbench revision](https://github.com/zijianzhang30/GPT6-ARX5/commit/8772080aee108143698e024d686dde93af34ba51)

## Install

Use a dedicated GPT6-ARX5 checkout at the upstream revision or a compatible revision. Copy the four files in this directory's `web/` into that checkout's `web/` directory. From the Bench repository root, run the following after setting `r5_checkout` to the actual checkout path.

```bash
r5_checkout=/path/to/GPT6-ARX5
workbench_web=src/harness_v1/r5_workbench/web
cp -- "$workbench_web"/{index.html,app.js,dual.js,style.css} "$r5_checkout/web/"
```

Start the R5 controllers and the recording workbench using the deployment instructions. Open `http://127.0.0.1:8768/` and refresh the page after updating the frontend. The page uses the same-origin workbench API and its control token. [GPT6-ARX5 deployment instructions](https://github.com/zijianzhang30/GPT6-ARX5/blob/8772080aee108143698e024d686dde93af34ba51/MACHINE_INITIALIZATION_RUNBOOK.md)

## Jog at low speed

1. Select the intended arm in 「当前控制对象」 and wait for fresh feedback. Pause any active control before switching arms or entering 「低速点动」.
2. Select 「低速点动」 and click the enable button for that arm. Jogging uses the base frame at 10% of the workbench speed setting.
3. Hold a direction button or a jog key to move. Release it to stop jogging while the arm stays enabled. Use the gripper's separate buttons to open or close it.

| Keys | Action |
| --- | --- |
| `W/S`, `A/D`, `R/F` | Translate on X, Y, Z |
| `I/K`, `J/L`, `U/O` | Rotate about base X, Y, Z |
| `1`–`6` and `↑/↓` | Select and jog an axis |
| `[`, `]` | Close or open the gripper |
| Space or Esc | Request a pause |

## Record and return to a start pose

1. With the selected arm stationary, click 「记录当前为起点」. The browser stores six measured joint angles for that arm and channel on the current workbench origin. Simulated and live references use separate storage keys. Record a new reference after changing the arm or deployment.
2. Move away from the start pose. With the arm enabled and stationary, check that the gripper is empty and the full return path is clear, then click 「返回起点」 once. The workbench sends that arm's saved joint target at the 10% speed setting.
3. Use 「暂停」 to cancel the return. The button is unavailable without a valid start pose or when the measured joints are already within 0.5° of the reference.

The return path follows the backend's joint-target controller. The operator clears the path before using the button and keeps the physical emergency stop accessible.
