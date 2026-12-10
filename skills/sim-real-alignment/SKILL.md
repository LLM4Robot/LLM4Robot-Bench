---
name: sim-real-alignment
description: Align real-robot task setup, model inputs and success evidence with a versioned LLM4Robot-Bench scene task. Use when preparing a paired trial or reviewing a real-team handoff.
---

# Prepare a paired trial

1. Record the repository revision, scene, stable task ID and chosen variant. Inspect the task with `python -m robot_tasks inspect <id>` from the installed benchmark. For a sequence, read its ordered stage contracts. Keep the original task code and level as reporting labels.
2. Copy the execution instruction verbatim. Agree on initial object placement, whether either hand starts occupied, arm permissions, camera roles and what feedback the model can see. Record physical units, the reference frame, actual equipment and any differences. Mark an unmeasured item as pending.
3. Give the operator the success conditions separately. For each condition agree on the real observation, camera view or measurement that can confirm it and how to identify the same event in simulation. Record the shared limits (150 total model requests or 5 hours, whichever comes first) and the actual termination reason.
4. For a sequence, start one episode, keep the physical arrangement between stages and take a final observation. A stage record includes its ID, time and evidence. Score the final condition independently. For example, a marker placed in the holder earlier may fall out during sweeping.
5. Return a record with paired trial ID, environment, revision, task ID, instruction, initial-state reference, differences, per-condition observations, outcome, stopping reason and references to evidence. Use `succeeded`, `failed` or `insufficient_evidence` for an assessed trial. If the camera is occluded, specify which condition is undecidable; report infrastructure errors separately.

For W3, the platform placeholders and the proposed sequence are awaiting physical calibration. The scene definition, task descriptions and evidence requirements are in [configs/scenarios/w3](../../configs/scenarios/w3/). The real team implements execution and collects evidence in its own repository.
