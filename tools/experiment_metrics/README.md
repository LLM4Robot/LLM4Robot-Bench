# Robot experiment efficiency metrics

Use this Python 3.10+ tool to report four measures for both simulated and real-robot experiments: success rate, token usage, elapsed time, and estimated model cost. The runner or model client writes the event log. The summarizer runs offline.

## Run the summarizer

From the repository root, provide one or more JSONL files. Each line records one event.

```bash
python3 tools/experiment_metrics/metrics.py baseline.jsonl with_skill.jsonl \
  --pair baseline with_skill \
  --output reports/efficiency.json --csv reports/episodes.csv
```

`--pair` is optional. The JSON contains individual episodes, cohort statistics, and the requested pairwise comparison. The CSV lists each episode's outcome, input and output tokens, elapsed time, and estimated cost. Missing measurements appear as `null` in JSON and blank cells in CSV. The current report schema is version 2. Input events from version 1 are still accepted.

## Write an episode log

Give each launched episode a unique `episode_id`, including technical retries. Assign the same `case_id` to matching evaluation episodes across methods. Include the replicate in `case_id` if the same layout is evaluated more than once. Set `protocol_id` to a registered evaluation protocol that fixes the settings intended to match, such as model, budget, task variant, and termination rules. `phase` is `development`, `verification`, or `evaluation`. `environment` is `sim` or `real`.

Log elapsed seconds on a single monotonic clock per episode. A simulation tick, frame number, camera time from another machine, or Unix timestamp mixed with a monotonic clock cannot serve as that clock. In a distributed run, the controlling process should timestamp when events enter its own timeline.

| Event | Required fields beyond `episode_id`, `event`, and `t_s` |
|---|---|
| `episode_start` | `protocol_id`, `environment`, `method`, `task`, `case_id`, `phase` |
| `first_frame` | None. Emit when the first usable observation is available to the model or fixed policy. |
| `request_sent` | `request_id`, unique per actual inference attempt, including each retry. Optional `price_id` identifies the rate for this request. |
| `request_end` | Matching `request_id` and `status` of `completed`, `failed`, or `cancelled`. Optional `response_id` and provider-reported `usage`. |
| `first_success` | None. Optional legacy milestone for validating event order. |
| `episode_result` | `outcome` of `success`, `failure`, or `invalid`, and `request_logging_complete`. Optional `reason`. Emit once when the run has a result, before reporting or teardown. |
| `session_end` | None. Optional legacy event marking cleanup or a run that ended without a result. |

Example of one simulated evaluation episode:

```jsonl
{"episode_id":"example-a","event":"episode_start","t_s":0,"protocol_id":"l2-01-eval-v1","environment":"sim","method":"baseline","task":"L2-01","case_id":"layout-01-r1","phase":"evaluation"}
{"episode_id":"example-a","event":"first_frame","t_s":1}
{"episode_id":"example-a","event":"request_sent","t_s":2,"request_id":"req-1","price_id":"example-model"}
{"episode_id":"example-a","event":"request_end","t_s":4,"request_id":"req-1","status":"completed","response_id":"resp-1","usage":{"input_tokens":1000,"cached_input_tokens":250,"cache_write_input_tokens":0,"output_tokens":100}}
{"episode_id":"example-a","event":"first_success","t_s":7}
{"episode_id":"example-a","event":"episode_result","t_s":8,"outcome":"success","request_logging_complete":true}
{"episode_id":"example-a","event":"session_end","t_s":10}
```

For Python integrations, import `EpisodeLog` from `metrics.py` on the runner's Python path. `EpisodeLog(path, episode_id).emit(event, **fields)` supplies `time.perf_counter()` as `t_s`. Pass `t_s` explicitly if the runner already records the event on its own consistent clock.

## Read the statistics

- **Success rate** divides successful episodes by valid episodes. Valid episodes include `success` and `failure`. The JSON includes the numerator and denominator. `invalid` and unfinished episodes are excluded from this rate. A cohort with no valid episodes has no success rate.
- **Token use** sums provider-reported input and output from `episode_start` through `episode_result`. Duplicate provider response IDs count once. Input includes cache hits and cache writes. Output preserves the provider total, including any reported reasoning. Set `request_logging_complete` to `true` only when all actual inference sends were captured. A verified no-model run uses `true` and no request events. An unobserved send or missing usage leaves the affected metric blank.
- **Elapsed time** is `first_frame` to `episode_result`. This includes model waiting and robot execution during the task window and excludes teardown. The same definition applies to simulation and hardware.
- **Estimated cost** uses the cache breakdown and rate card below. `cost_all_attempts` includes known costs of invalid attempts, while the evaluation's cost metric uses valid episodes. Development and verification costs appear in their own cohorts. Online skill use is charged to the episode that uses it.

Request events are kept as accounting inputs. Include actually sent retries and their outcomes. Exclude tool calls, robot actions, authentication, connection attempts that never sent inference, and post-result reporting. The reports do not include request or completion counts as metrics.

Cohort consumption statistics include measured sample count `n`. Pairing uses protocol, environment, task, and case. It reports matches and joint successes, then compares token use, elapsed time, and cost on jointly successful pairs where both measurements exist.

## Estimate model cost

Pass `--rates prices.json` with a fixed price card. Rates are USD per million tokens. Choose `price_id` at request time to reflect the correct model, provider, and pricing tier. The following rates are illustrative:

```json
{"id":"example-price-card","prices":{"example-model":{"uncached_input":2.0,"cached_input":0.1,"cache_write":2.5,"output":10.0}}}
```

The estimate applies the appropriate rate to uncached input, cache hits, cache writes, and output. Missing coverage or an unavailable rate leaves the full estimate blank. Actual billing, robot costs, and simulator compute charges are outside this estimate.

Historical ASPIRE, PyRUA-Lean, RoboICL, and ARX logs may use different event boundaries and counting rules. Convert only equivalent records. Historical completion totals or budget reservations cannot establish the number of inference requests actually sent. Existing runners need to emit the events above before this tool can calculate fully comparable metrics from their runs.
