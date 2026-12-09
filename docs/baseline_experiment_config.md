# GPT Direct 基线

正式复现使用 `python tools/reproduce.py --suite original` 或 `--suite variant01`。默认只打印计划。每轮上限为 150 次模型请求或 18,000 秒，先到即止。原始实验与变体保留各自的配置和记录 ID。

需要为同一配置生成三次重复时，使用 `python tools/experiment_baselines.py --tasks L1-01 --output runs/plan`。该入口从公共工作流读取预算，记录每次的命令和种子。传入 `--execute` 才会开始实验。
