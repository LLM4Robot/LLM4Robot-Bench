"""Policy-only interpreter. JSONL IPC; upstream logs are streamed, never saved.

Uses the upstream dialogue, bounded memory, validation and HTTP transport.
Only embodiment/role instructions and native controller receipts are adapted.
"""
import base64
from copy import deepcopy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from roboicl.policy.astra_policy import plain
from roboicl.policy.bounded_policy import BudgetExceeded, RequestTransportError, IncompleteResponseError
from roboicl.policy.dialogue_policy import Model


def send(value):
    print(json.dumps(plain(value), ensure_ascii=False, allow_nan=False), flush=True)


class BenchModel(Model):
    def __init__(self, options):
        self.completed_requests = 0
        self.options = options
        super().__init__({"model": options["model"], "api_mode": "responses",
                          "endpoint": options["endpoint"]})
        self.max_requests = None  # The pre-send hook below enforces both accounting modes.
        self.max_seconds = options["remaining_s"] or None
        self.prompt = self.prompt.replace("dual ARX X5", "dual ARX R5")
        self.prompt = self.prompt.replace("EE means link6, not fingertip/TCP.",
                                          "EE means the benchmark's calibrated TCP.")
        self.prompt = self.prompt.replace("environment-origin positions", "world positions")
        self.prompt = self.prompt.replace("Commands run at 25Hz.",
            "Commands are sequential native benchmark targets. Each waits for completion, "
            "rejection or the native per-action time limit; they are NOT a 25Hz trajectory.")
        self.prompt += "\nLLM4Robot-Bench command-arm roles and identities: " + json.dumps(options["roles"])
        self.prompt += ("\nThe tensor left/right columns use command IDs, not inferred image sides. "
            "For a fixed arm return zero EE delta and its unchanged gripper target. "
            "An observation arm may move its camera but must keep its gripper target unchanged "
            "and must not manipulate objects. Permission violations reject the WHOLE step. "
            "cam_head is the benchmark overview camera; wrist names follow command IDs. "
            "No task-evaluator state is supplied. Execution feedback is controller evidence only.")
        self.base_prompt = self.prompt
        if os.environ.get("ASTRA_NETWORK_MODE", "system") == "system":
            from .transport import install
            install(lambda: max(0., self.max_seconds - (time.monotonic()-self.started))
                    if self.max_seconds is not None else 600.,
                    lambda row: self._log("network_connection.jsonl", row))

    def _log(self, name, value):
        if name == "budget.jsonl" and value.get("event") == "reserved":
            # Called before the upstream HTTP request. Native completed-generation
            # budgets still count every successful generation, including repairs.
            if (self.options["budget_basis"] == "completed_generations"
                    and self.completed_requests >= self.options["max_calls"]):
                raise BudgetExceeded("model_call_limit")
            if self.options["budget_basis"] == "all_requests" and value["request"] > self.options["max_calls"]:
                raise BudgetExceeded("model_call_limit")
        if name == "http_transport.jsonl" and value.get("event") == "completed":
            self.completed_requests += 1
        if name == "exchanges.jsonl":
            value = {k: v for k, v in value.items() if k not in {"request", "response"}}
        elif name == "requests.jsonl":
            value = {k: v for k, v in value.items() if k != "payload"}
        elif name not in {"budget.jsonl", "http_transport.jsonl", "action_rejections.jsonl",
                          "controller_rejections.jsonl", "tool_results.jsonl", "decisions.jsonl",
                          "network_recovery.jsonl", "safety_holds.jsonl", "dialogue_final.jsonl", "policy_termination.jsonl", "network_connection.jsonl"}:
            return
        send({"event": name.removesuffix(".jsonl"), "data": value, "monotonic": time.monotonic()})

    def infer(self):
        try:
            actions = self.get_action()
        except RequestTransportError as exc:
            # Keep upstream retry/prompt/history behavior intact. Only this
            # explicitly identified provider limit is a terminal policy result;
            # network/auth/unknown provider errors remain infrastructure errors.
            # Upstream uses "raise ... from None"; the typed provider error
            # is retained in __context__ even though its traceback is hidden.
            cause = exc.__cause__ or exc.__context__
            if (exc.error_code != "provider_incomplete"
                    or not isinstance(cause, IncompleteResponseError)
                    or cause.error_code != "max_messages"):
                raise
            detail = {"termination_reason": "provider_max_messages", "provider_reason": "max_messages",
                      "error": "Responses generation incomplete: max_messages; upstream retry limit exhausted",
                      "actions_dispatched": 0}
            self._log("policy_termination.jsonl", detail)
            return detail
        return {"actions": actions, "note": (self.pending or {}).get("execution_note", "")}

    def reject_native(self, event):
        if self.pending is None or event["step"] != self.step:
            raise ValueError("Rejection must refer to a pending action at the current observation")
        executed = self.step - self.pending["start"]
        if not 0 <= executed < self.pending["returned"]:
            raise ValueError("Invalid rejected chunk index")
        detail = {"type": "llm4robotbench_action_rejected", "rejected_action_executed": False,
                  "action_index": executed, "discarded_commands": self.pending["returned"] - executed,
                  "native_feedback": event["feedback"]}
        if self.pending.get("local_safety_hold"):
            # A rejected fallback is a terminal policy outcome, not a transport
            # failure. Upstream finalize requires an EXECUTED hold; record the
            # rejection explicitly and retire it without fabricating execution.
            detail.update(local_safety_hold=True, executed_steps=0,
                          termination_reason="controller_safety_hold_rejected")
            self._log("controller_rejections.jsonl", detail)
            self.pending = None
            return {"termination_reason": "controller_safety_hold_rejected"}
        self.pending["controller_rejection"] = detail
        self.controller_rejection_streak += int(executed == 0)
        self._log("controller_rejections.jsonl", detail)


def decode_observation(obs):
    obs = deepcopy(obs)
    for entry in obs["vision"].values():
        shape = entry.pop("shape")
        entry["color"] = np.frombuffer(base64.b64decode(entry["color"], validate=True), dtype=np.uint8).reshape(shape)
    return obs


def main():
    model = None
    for line in sys.stdin:
        try:
            command = json.loads(line)
            op = command["op"]
            if op == "init":
                options = command["options"]
                os.environ["ASTRA_HARNESS_CONFIG"] = options["harness_path"]
                os.environ["ASTRA_ENDPOINT"] = options["endpoint"]
                os.environ["ASTRA_API_MODE"] = "responses"
                os.environ["ASTRA_REASONING_EFFORT"] = options["effort"]
                # Do not silently inherit a RoboDojo reference, alternate API mode,
                # streaming mode, or a previous experiment's policy switches.
                for key in ("ASTRA_DEMO_MANIFEST", "ASTRA_RETRIEVABLE_HISTORY", "ASTRA_STREAM"):
                    os.environ.pop(key, None)
                model = BenchModel(options)
                result = {"ready": True}
            elif model is None:
                raise RuntimeError("Worker is not initialized")
            elif op == "observe":
                observation = decode_observation(command["observation"])
                # Native episodes are call-budgeted, not RoboDojo-step-budgeted.
                # Supply a conservative finite bound for upstream safety holds.
                observation["astra_meta"]["max_episode_steps"] = model.options["max_calls"] * (model.dialogue_config.predict_horizon + 1)
                model.update_obs(observation)
                result = {}
            elif op == "infer":
                result = model.infer()
            elif op == "reject":
                result = model.reject_native(command) or {}
            elif op == "finalize":
                result = model.finalize()
            else:
                raise ValueError(f"Unknown worker operation: {op}")
            send({"ok": True, "result": result})
        except Exception as exc:
            message = str(exc)
            secret = os.environ.get("ASTRA_API_KEY")
            if secret:
                message = message.replace(secret, "[REDACTED]")
            send({"ok": False, "error_type": type(exc).__name__, "error": message})


if __name__ == "__main__":
    main()
