"""Per-episode measurements and tables; never feed evaluator state to policy."""
import json
import time


def progress(evaluation):
    metrics = evaluation.get("metrics", {})
    fields = ("stage", "stages", "criteria", "goal_complete", "process_constraints_satisfied",
              "constraint_violations", "failure_category", "grasp_lift_confirmed")
    return {"status": evaluation.get("status"), "reason": evaluation.get("reason"),
            **{key: metrics[key] for key in fields if key in metrics}}


def blockage(row):
    feedback = row.get("feedback") or {}
    if row.get("error"):
        return row["error"]
    if feedback.get("status") not in {None, "completed"}:
        return f"{feedback.get('status')}: {feedback.get('message', '')}"
    evaluation = progress(row.get("progress") or {})
    return {key: evaluation[key] for key in ("stage", "stages", "criteria", "reason") if key in evaluation}


class Metrics:
    def __init__(self, cap, basis):
        self.cap, self.basis = cap, basis
        self.requests = self.completed = self.usage_samples = 0
        self.input_tokens = self.output_tokens = 0
        self.first_frame = self.first_success = None
        self.last_capture = None
        self.last_evaluation = {}
        self.rows = []
        self.request_timeouts = 0
        self.tensor_rejections = 0
        self.events = []
        self.current_step = None
        self.connection_retries = 0
        self.connection_waits = {}

    def check_limit(self):
        from robot_tasks.runner import EpisodeLimit
        used = self.requests if self.basis == "all_requests" else self.completed
        if used >= self.cap:
            raise EpisodeLimit("model_call_limit")

    def policy_event(self, row):
        event, data = row["event"], row["data"]
        if event == "network_connection":
            self.connection_retries += data.get("event") == "retry"
            self.connection_waits[data["connection_id"]] = data["elapsed_s"]
        if event == "budget" and data.get("event") == "reserved":
            self.requests += 1
        if event == "budget" and data.get("event") == "response":
            usage = data["usage"]
            self.usage_samples += 1
            self.input_tokens += usage["input_tokens"]
            self.output_tokens += usage["output_tokens"]
        if event == "http_transport":
            self.completed += data.get("event") == "completed"
            self.request_timeouts += data.get("event") == "request_timeout"
        self.tensor_rejections += event == "action_rejections"
        # Keep compact cost/failure evidence, not image payloads or hidden reasoning.
        if event in {"budget", "http_transport", "action_rejections", "controller_rejections", "network_recovery", "policy_termination", "network_connection"}:
            self.events.append(row)
        if (event in {"action_rejections", "network_recovery", "policy_termination", "network_connection"}
                or event == "http_transport" and data.get("event") in {"http_error", "request_timeout", "connection_error", "invalid_response"}):
            self.rows.append({"step": self.current_step,
                "elapsed_s": None if self.first_frame is None else time.monotonic() - self.first_frame,
                "event": event + ":" + data.get("event", ""), "feedback": data,
                "error": data.get("error"),
                "progress": self.last_evaluation, "requests": self.requests,
                "input_tokens": self.input_tokens if self.usage_samples else None,
                "output_tokens": self.output_tokens if self.usage_samples else None})

    def native_event(self, row):
        event = row.get("event")
        if event == "reset" and self.first_frame is None:
            self.first_frame = self.last_capture or time.monotonic()
            if self.last_evaluation.get("status") == "succeeded":
                self.first_success = self.first_frame
        evaluation = row.get("evaluation")
        if evaluation:
            self.last_evaluation = evaluation
            if evaluation.get("status") == "succeeded" and self.first_success is None and self.first_frame is not None:
                self.first_success = time.monotonic()
        if event in {"transition", "policy_action_rejected", "action_rejected", "grasp_check_rejected", "collision_blocked"}:
            observation = row.get("observation", {})
            self.rows.append({"step": row.get("step"), "elapsed_s": None if self.first_frame is None else time.monotonic() - self.first_frame,
                "event": event, "action": row.get("action"), "feedback": observation.get("feedback", row.get("collision", {})),
                "error": row.get("error"), "progress": evaluation or self.last_evaluation,
                "requests": self.requests, "input_tokens": self.input_tokens if self.usage_samples else None,
                "output_tokens": self.output_tokens if self.usage_samples else None})

    def result(self, native):
        return {**native, "connection_retries": self.connection_retries,
            "connection_recovery_s": sum(self.connection_waits.values()), "model_calls": self.requests, "completed_generations": self.completed,
            "usage_samples": self.usage_samples, "input_tokens": self.input_tokens if self.usage_samples else None,
            "output_tokens": self.output_tokens if self.usage_samples else None,
            "usage_coverage": f"{self.usage_samples}/{self.requests}",
            "first_frame_to_success_s": (max(0., self.first_success - self.first_frame)
                if self.first_success is not None and self.first_frame is not None else None),
            "request_timeouts": self.request_timeouts, "tensor_rejections": self.tensor_rejections,
            "native_progress": progress(native.get("assessment") or self.last_evaluation), "model_budget_basis": self.basis,
            "model_call_cap": self.cap}


def cell(value):
    if value is None:
        return "N/A"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, float):
        value = f"{value:.3f}"
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def markdown(result, rows):
    fields = [("任务", "task_id"), ("seed", "seed"), ("模型", "model"), ("协议", "protocol"),
        ("动作长度", "horizon"), ("重力补偿", "robot_gravity_compensation"), ("原生成功", "success"), ("首帧到达标(s)", "first_frame_to_success_s"),
        ("模型请求数", "model_calls"), ("完成生成数", "completed_generations"), ("输入token", "input_tokens"),
        ("输出token", "output_tokens"), ("usage覆盖率", "usage_coverage"), ("动作拒绝", "rejected_actions"),
        ("接口动作拒绝", "invalid_model_actions"), ("张量拒绝", "tensor_rejections"),
        ("动作超时", "action_timeouts"), ("请求超时", "request_timeouts"), ("建连重试", "connection_retries"), ("建连恢复耗时(s)", "connection_recovery_s"), ("结束原因", "termination_reason"),
        ("错误", "error"), ("策略结束错误", "policy_error"), ("最终进度", "native_progress")]
    lines = ["| " + " | ".join(label for label, _ in fields) + " |",
             "| " + " | ".join("---" for _ in fields) + " |",
             "| " + " | ".join(cell(result.get(key)) for _, key in fields) + " |", "",
             "| 步骤 | 距首帧(s) | 请求数 | 输入token | 输出token | 动作 | 事件 | 执行反馈/错误 | 原生进度 | 卡点依据 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        values = [row.get(k) for k in ("step", "elapsed_s", "requests", "input_tokens", "output_tokens", "action", "event")]
        values += [row.get("error") or row.get("feedback"), progress(row.get("progress") or {}), blockage(row)]
        lines.append("| " + " | ".join(map(cell, values)) + " |")
    return "\n".join(lines) + "\n"
