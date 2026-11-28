# Robot experiment efficiency metrics

Use this Python 3.10+ tool to calculate the same efficiency metrics for robot experiments in simulation and on hardware. The runner or model client writes the event log. The summarizer runs offline, calls no model, and sends no robot commands.

## Run the summarizer

From the repository root, provide one or more JSONL files. Each line records one event.

```bash
python3 tools/experiment_metrics/metrics.py baseline.jsonl with_skill.jsonl \
  --pair baseline with_skill \
  --output reports/efficiency.json --csv reports/episodes.csv
```

`--pair` is optional. The JSON contains individual episodes, cohort statistics, and the requested pairwise comparison. The CSV lists individual episodes. Missing measurements appear as `null` in JSON and blank cells in CSV.

## Write an episode log

Give each launched episode a unique `episode_id`, including technical retries. Assign the same `case_id` to matching evaluation episodes across methods. Include the replicate in `case_id` if the same layout is evaluated more than once. Set `protocol_id` to a registered evaluation protocol that fixes the settings intended to match, such as model, budget, task variant, and termination rules. `phase` is `development`, `verification`, or `evaluation`. `environment` is `sim` or `real`.

Log elapsed seconds on a single monotonic clock per episode. A simulation tick, frame number, camera time from another machine, or Unix timestamp mixed with a monotonic clock cannot serve as that clock. In a distributed run, the controlling process should timestamp when events enter its own timeline.

| Event | Required fields beyond `episode_id`, `event`, and `t_s` |
|---|---|
| `episode_start` | `protocol_id`, `environment`, `method`, `task`, `case_id`, `phase` |
| `first_frame` | None. Emit when the first usable observation is available to the model or fixed policy. |
| `request_sent` | `request_id`, unique per actual inference attempt, including each retry. Optional `price_id` identifies the rate for this request. |
| `request_end` | Matching `request_id` and `status` of `completed`, `failed`, or `cancelled`. Optional `response_id` and provider-reported `usage`. |
| `first_success` | None. Emit at the first confirmed success using the evaluation's stated criterion. This event can be omitted if the time is unavailable. |
| `episode_result` | `outcome` of `success`, `failure`, or `invalid`, and `request_logging_complete`. Optional `reason`. Emit once when the run has a result, before reporting or teardown. |
| `session_end` | None. Optional timestamp after cleanup, for diagnosis of session overhead. |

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

- **Model requests** are actual inference sends from `episode_start` through `episode_result`. Include retries that were actually sent. Exclude tool calls, robot actions, authentication, connection attempts that never sent inference, and unrelated post-result reporting. Set `request_logging_complete` to `true` only if all sends in this window were captured. A positively verified no-model run uses `true` and no request events.
- **Completed generations** count completed responses. Duplicate provider response IDs within an episode count once for generations and token usage. The send count still counts the distinct attempts. Failed and cancelled attempts are counted separately from completions. Unmatched request ends in an incomplete log can contribute observed counts only. Exact totals stay blank if unavailable.
- **Token use** comes from provider usage. Cached and cache-write tokens are parts of input. If output includes reasoning, preserve the provider total. Supply explicit zero values only when the provider or request configuration establishes zero. A missing usage field stays missing. JSON includes per-field usage coverage and the CSV includes the number of usage slots.
- **Online wall time** is `first_frame` to `episode_result`. **Time to first success** is `first_frame` to `first_success` for successful episodes. **Session wall time** is `episode_start` to `session_end`. **Request latency sum** adds the time from each send to its matching terminal event. It includes network and queue delay and can exceed online wall time when requests overlap. It is not server-only inference time.
- **Cohorts** report all valid episodes, including unsuccessful ones. `cost_all_attempts` also shows covered costs from invalid attempts. Each statistic includes its measured sample count `n`. Comparisons pair on protocol, environment, task, and case. They report the number of matches and joint successes, then compare each metric on jointly successful pairs where both measurements exist.
- **Development and verification** stay in their own cohorts, separate from evaluation. Online skill use is charged to the episode that uses it.

## Estimate model cost

Pass `--rates prices.json` with a fixed price card. Rates are USD per million tokens. Choose `price_id` at request time to reflect the correct model, provider, and pricing tier. The following rates are illustrative:

```json
{"id":"example-price-card","prices":{"example-model":{"uncached_input":2.0,"cached_input":0.1,"cache_write":2.5,"output":10.0}}}
```

The estimate applies the appropriate rate to uncached input, cache hits, cache writes, and output. Missing coverage or an unavailable rate leaves the full estimate blank. Actual billing, robot costs, and simulator compute charges are outside this estimate.

Historical ASPIRE, PyRUA-Lean, RoboICL, and ARX logs may use different event boundaries and counting rules. Convert only equivalent records. Historical completion totals or budget reservations cannot establish the number of inference requests actually sent. Existing runners need to emit the events above before this tool can calculate fully comparable metrics from their runs.
