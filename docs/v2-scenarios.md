# V2 task development

W identifies the physical work scenario. Each operation has a stable ID and a separate L1–L3 label for reporting. The W3 desk-cleanup scenario contains four operation definitions and a proposed continuous sequence. The definitions can be inspected now. Physical adapters, calibration and formal release membership are pending.

| Owner | Location | Responsibility |
| --- | --- | --- |
| Platform and reusable objects | `configs/scenarios/{platforms,assets,criteria}.json` | R5 defaults, stable object IDs, observable success conditions |
| Scenario | `configs/scenarios/w3/scene.json` | Work surface, shared objects, reset boundary, scene-specific settings |
| Operation or sequence | `configs/scenarios/w3/tasks/` | Instruction, initial state, evidence, stage order and terminal success |
| GPT Direct and runner | `src/robot_tasks/{policies,runner.py}` | Model-visible input, action execution, request and wall-clock limits |
| Physical implementation | `src/robot_tasks/tasks/scenarios/<scene>/<operation>.py` | Scene creation, measured evidence and adapter-specific execution |
| Real-robot handoff | [Alignment skill](../skills/sim-real-alignment/SKILL.md) | Shared task contract and independently collected evidence |
| Released experiments | `configs/benchmark/experiments.json`, `v2.json` | Explicit membership, variants, seeds and budgets |

## Inspect and extend

```sh
python -m robot_tasks list --scene W3
python -m robot_tasks list --scene W3 --level L2
python -m robot_tasks inspect w3.desk-cleanup
python tools/reproduce.py --suite original
```

Add the scene's object references and one JSON definition per operation. Reuse stable object and criterion IDs across tasks. A sequence refers to operation IDs, runs in one episode without intermediate resets, and has a separate final predicate. Missing evidence remains undecided. Include measured values when available and identify the source.

To bind a physical implementation, provide a module named for the stable ID (hyphens become underscores) exporting a `Task` adapter with the existing task interface, and `<scene>/runtime/<operation>.toml` with the stable task ID, arm roles and physical runtime settings. Declare the task implemented after it is ready. The loader supplies the instruction and initial-state description from the contract. Platform defaults are applied first, followed by scene and operation overrides. A candidate becomes a published experiment only when included in a versioned release manifest.

## Evidence and reproducibility

Each new standalone scored V1 simulation stores its private measured score inputs in `score_evidence.jsonl.gz` and its effective camera rig in `effective_cameras.json`. The GPT information switches determine which camera facts the policy sees. Use `python -m robot_tasks replay-score RUN_DIRECTORY` to recompute the outcome using the evaluator code in the recording revision. This compares the full assessment, including release, home-position and fixed-arm checks. Interrupted runs, dry runs and historical recordings without the evidence stream cannot be replayed this way.

The shared benchmark defaults are 150 model requests and 18,000 seconds. Failed requests consume the request ceiling. Recovered episodes start with the recorded attempts. The historical manifest records the original decision-count convention, including tasks that counted completed generations. A transport failure that exhausts the cap is recorded as an error. Earlier completed experiment results remain in their original records.

`python tools/release/check_task_contract.py --semantics-only` compares all frozen V1 per-task hashes. The default command also compares protected source bytes against the release. The byte check is expected to identify intentional source changes on a development branch.
