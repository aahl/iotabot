# IotaBot Schedule Plugin Specification

## Overview

This document specifies a built-in scheduled task plugin for IotaBot. The plugin registers a `schedule` channel type. Each enabled `channels.<instance>` entry with `type: schedule` defines one scheduled job driven by a cron expression. A job invokes the agent with a configured prompt, using the job's own model, system prompt, and tool permissions; delivery is performed by the model through authorized tools.

This document describes the intended behavior of the scheduled task plugin. It supplements the core design specification in [2026-12-15-iotabot-design.md](./2026-12-15-iotabot-design.md).

## Scope

### Goals

- Provide a built-in plugin named `schedule` that registers the `schedule` channel type.
- Trigger jobs from standard 5-field cron expressions with timezone support.
- Run each job through the normal runtime `complete` path so model selection, system prompts, tool authorization, session policies, and context management apply unchanged.
- Support configurable session continuity per job.
- Deliver results through authorized tools via `extra_tools` / channel permissions, not through implicit channel output.

### Non-Goals

- Runtime creation, update, deletion, or listing of jobs through commands or model tools.
- Configuration hot reload; YAML changes require restart.
- Interval syntax, one-shot `at` syntax, random jitter, or catch-up of missed occurrences.
- Built-in delivery targets or automatic channel replies for job results.
- Retry of failed scheduled runs.

## Configuration

Jobs are declared in YAML only. Each enabled instance of `type: schedule` is one job. The standard channel fields apply unchanged:

`model`, `fast_model`, `system_prompt`, `system_prompt_append`, `include`, `exclude`, `extra_tools`, `tools`, `max_iterations`, `session_ttl`, and other channel-level execution policies.

Plugin-specific channel settings:

| Setting | Required | Behavior |
| --- | --- | --- |
| `cron` | Yes | 5-field cron expression: `minute hour day month weekday`. Must be a non-empty string; expressions with no occurrence within 8 years are rejected synchronously during startup. |
| `timezone` | No | Optional IANA timezone name such as `Asia/Shanghai` (requires system zoneinfo or `tzdata`), trimmed of leading and trailing whitespace. Explicit non-string or invalid non-empty values fail startup; omitted, empty, or whitespace-only values fall back in order: valid `TZ` environment value, system local IANA zone, then process local fixed offset. A fixed-offset fallback has no DST transitions. |
| `prompt` | Yes | Non-empty, non-whitespace literal string submitted as the user message on each trigger. YAML block scalars are allowed; `file://` references are not supported. |
| `session_id` | No | Optional fixed session ID string. When omitted, `null`, empty, or whitespace-only, each run is stateless and neither loads nor persists session history. When set to a non-empty string, leading and trailing whitespace is trimmed and all runs reuse that session, retaining context under normal session policies and `session_ttl`. Non-string values fail startup. |

Invalid values for `cron`, `prompt`, `timezone`, or `session_id` (including syntactically valid cron expressions with no occurrence within 8 years) fail startup with a configuration error; cron validation runs synchronously during channel startup before any scheduling task starts. Setting `enabled: false` disables the channel instance using the existing channel behavior.

### Example

```yaml
channels:
  daily_brief:
    type: schedule
    cron: "0 8 * * *"
    timezone: Asia/Shanghai
    prompt: Summarize overnight project activity and send the report to the dev group.
    include:
      - github.list_*
    extra_tools:
      - telegram.send_message
    tools:
      telegram.send_message:
        defaults:
          chat_id: ${TG_DEV_GROUP_ID}
    # session_id: daily_brief  # Optional: reuse one session across runs
```

## Cron Semantics

Expressions use five whitespace-separated fields:

| Field | Range | Notes |
| --- | --- | --- |
| Minute | `0-59` | |
| Hour | `0-23` | |
| Day of month | `1-31` | |
| Month | `1-12` | Names `JAN`–`DEC` are accepted (case-insensitive). |
| Day of week | `0-7` | Names `SUN`–`SAT` are accepted (case-insensitive, `SUN` = `0`). `0` and `7` both mean Sunday. |

Each field supports `*`, comma-separated lists, ranges (`a-b`), and steps (`*/n`, `a-b/n`, `a/n`, where `a/n` is equivalent to `a-<field_max>/n`). For day-of-week, the field range is `0-7` for both range and step expansion; bounds are validated and expanded before normalizing `7` to `0` (so `5-7` is valid and means Friday–Sunday, `1/2` means `1,3,5,7` → Monday/Wednesday/Friday/Sunday, while `FRI-SUN` is rejected as an inverted range). Invalid tokens, out-of-range values, zero steps, inverted ranges, and wrong field counts are rejected.

Day matching follows standard cron semantics:

- If both day-of-month and day-of-week are restricted (neither field is `*`), a day matches when either field matches.
- If only day-of-month is restricted, only day-of-month is evaluated.
- If only day-of-week is restricted, only day-of-week is evaluated.
- If neither is restricted, every day matches.

Occurrences are evaluated in the job's configured timezone using IANA timezone rules when an IANA zone is resolved; a fixed-offset fallback applies no DST transitions. Nonexistent local times skipped by daylight-saving transitions do not fire; ambiguous repeated local times fire at their first occurrence. Each trigger time is computed strictly after the reference time. If no occurrence exists within 8 years (for example, `0 0 31 2 *`), startup fails with a configuration error.

## Lifecycle and Execution

### Startup and shutdown

On channel `start()`, the job computes the next matching time strictly after the current time and waits for it. The wait is cancellable: `start()` does not block the service, and `stop()` cancels waiting or in-progress work promptly. When stopping an in-progress stateful run (with `session_id` configured), `stop()` also calls `channel_runtime.cancel(session_id)` so the underlying session run is cancelled promptly rather than left running in the session scheduler; cancellation errors are logged and do not block shutdown. Shutdown cancellation never writes `last_run`. The channel runs as part of the normal `serve` channel lifecycle and is not started in standalone ACP mode (which only runs ACP channels).

### Trigger execution

When the scheduled time arrives, the job executes `run_once`:

1. Build interaction metadata identifying the job. The object is a flat mapping with root-level additive keys; there is no nested `schedule` object and no separate job-name field because the channel instance name identifies the job:

   ```json
   {
     "channel": "daily_brief",
     "cron": "0 8 * * *",
     "scheduled_for": "2026-12-27T08:00:00+08:00"
   }
   ```

   `scheduled_for` is an ISO 8601 timestamp with the job timezone offset.
2. Call `runtime.complete` with:
   - `content` set to the configured `prompt`,
   - `session_id` set to the configured session ID or `None` for stateless runs,
   - `interaction` set to the metadata above.
3. The model runs with the job channel's resolved model, prompts, and tool permissions. To notify users or perform actions, the model calls tools granted through `include` or `extra_tools`. Target-specific defaults may be supplied through `tools.<name>.defaults`. The plugin itself never forwards model text to any conversation and never replies automatically.
4. Record the run result in logs and channel state. Do not automatically retry failures.

### Overlap and downtime

The job executes triggers sequentially. If a run takes longer than the cron interval, occurrences that become due while the run is in progress are skipped rather than queued; after the run finishes, the next occurrence is computed from the current time. After restart or downtime, missed occurrences are not replayed, consistent with the core no-replay rule for interrupted tasks.

### Failure behavior

- Model, tool, or other execution exceptions are caught, logged, and recorded as an error status; they do not terminate the scheduling loop or retry automatically. Raised exceptions are recorded with the full `last_run` schema, using `status: "error"`, `iterations: 0`, `text: ""`, and the exception text in `error`.
- Cancellation during shutdown (`asyncio.CancelledError`) propagates normally and never writes `last_run`, even if `channel_runtime.cancel(session_id)` races with task cancellation.
- If `runtime.complete` returns a `cancelled` result while the job is not shutting down (for example, the session was cancelled externally), it is recorded in `last_run` with status `cancelled`.
- If persisting `last_run` fails (for example, the database is unavailable), log a warning and continue; state persistence failures do not fail the run or terminate the scheduling loop.
- Invalid configuration fails startup.

## State and Logging

Each job stores its most recent run summary in its channel KV state under the key `last_run`:

```json
{
  "scheduled_for": "2026-12-27T08:00:00+08:00",
  "started_at": "2026-12-27T08:00:00+08:00",
  "elapsed": 1.234,
  "status": "completed",
  "iterations": 2,
  "text": "truncated output text",
  "error": null
}
```

Fields:

| Field | Behavior |
| --- | --- |
| `scheduled_for` | ISO 8601 scheduled trigger time in the job timezone. |
| `started_at` | ISO 8601 time when execution started in the job timezone. |
| `elapsed` | Execution duration in seconds, rounded to 3 decimal places. |
| `status` | Run result status (`completed`, `error`, or `cancelled`); `error` for raised exceptions. |
| `iterations` | Model/tool iteration count from the runtime result; `0` if an exception was raised before a result was returned. |
| `text` | First 200 characters of final model text; `""` if empty or when an exception was raised. |
| `error` | First 500 characters of error text for `error` or `cancelled` results; `null` otherwise. |

Logs include the job name, scheduled time, next-run scheduling event with delay, session ID, status, iteration count, truncated text, and failure messages. Do not log credentials, full prompt text, or untruncated model output.

## Acceptance Scenarios

| Scenario | Expected result |
| --- | --- |
| A schedule job fires according to its cron expression. | Submit `prompt` with the job's configured model, prompts, and tool permissions; honor `timezone`, field syntax, and day/weekday matching semantics. Do not send model output unless the model calls an authorized tool. |
| A schedule job omits/empties `session_id` versus configures a non-empty string. | Omitted, `null`, empty, or whitespace-only `session_id` runs are stateless and persist no session history. Configured runs reuse the same session and carry context across firings. |
| Day-of-month and day-of-week are both restricted. | A day matches when either field matches. |
| A cron occurrence falls in a daylight-saving spring-forward gap. | Skip that occurrence and fire at the next valid matching time. |
| A schedule omits `timezone`. | Resolve the default timezone from a valid `TZ` value, then the system local IANA zone, then the process local fixed offset; use the resolved zone for cron evaluation. |
| A day-of-week field uses `a/n` or `7`. | Expand over `0-7` and normalize `7` to `0` before matching (e.g. `1/2` matches Sunday, Monday, Wednesday, and Friday). |
| The service is down across several occurrences or a run exceeds its interval. | Do not replay missed occurrences and do not queue overlapping runs; compute the next occurrence from the current time. |
| `stop()` is called while a job is waiting or running (stateless or stateful). | Cancel the task and any active stateful session run promptly without retrying, and do not overwrite `last_run`. |
| A scheduled run fails during model or tool execution. | Record the failure in `last_run` and logs without automatic retry or loop termination. |
| A schedule channel has an invalid or unmatchable cron expression (e.g. `0 0 31 2 *`), missing/whitespace/non-string prompt, invalid timezone, or non-string `session_id`. | Fail startup with a configuration error. |
| A model calls an authorized notification tool during a scheduled run. | Execute the tool with the job's interaction metadata and channel permissions; allow target defaults from `tools` settings. |