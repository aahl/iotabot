# IotaBot Design Specification

IotaBot is a lightweight Python agent that connects language models to tools supplied by Model Context Protocol (MCP) servers, Python plugins and channel instances. The package and executable are both named `iotabot`. This document describes the intended behavior, not the status of a released implementation.

## Contents

1. [Architecture and scope](#architecture-and-scope)
2. [Configuration and models](#configuration-and-models)
3. [Tools and permissions](#tools-and-permissions)
4. [Execution and events](#execution-and-events)
5. [Context management](#context-management)
6. [Sessions and storage](#sessions-and-storage)
7. [Plugins and channels](#plugins-and-channels) · [Batching](#message-batching) · [Telegram](#telegram-group-behavior) · [Moderation](#telegram-moderation)
8. [HTTP service and OpenAI API](#http-service-and-openai-api)
9. [Agent Client Protocol](#agent-client-protocol)
10. [Complete configuration example](#complete-configuration-example)
11. [Acceptance scenarios](#acceptance-scenarios)

## Architecture and scope

```text
          Plugin manager: one registration per plugin
            |          |         |             |
         Telegram     API       ACP      Custom channels
            +----------+---------+-------------+
                          Runtime
             +---------------+---------------+
       Session manager    Agent loop     Tool registry
             |               |               |
          SQLite       Main / fast     MCP, plugin and
                         models         channel tools
```

1. A plugin can register channel types, global tools, HTTP routes and non-agent background tasks. Any capability that invokes the agent—including chat bots, APIs, ACP, SSE subscribers, webhooks and scheduled jobs—runs as a channel instance. Each channel instance authenticates senders, handles commands separately and optionally batches incoming messages before submitting a request with or without a `session_id`.
2. The runtime resolves the channel's models, prompts and tool permissions. It loads context for stateful requests or starts with the supplied input for stateless requests.
3. The main model can answer directly, invoke a registered tool or discover and call tools through `tool_list` and `tool_call`. The fast model handles semantic search and summarization.
4. The registry checks permissions, applies argument defaults, validates inputs and executes calls. The runtime limits result size and checks the context budget before the next model request.
5. The runtime emits events. The channel decides whether to stream text, show tool activity, send a final message or process an event without replying.

For example, a GitHub event channel can ask the agent to summarize a resolved issue and then call `telegram.send_message` itself. The calling instance needs an explicit `extra_tools` grant. Sending a notification neither reads nor updates the destination chat's session. A notification that needs no model-generated content can skip inference entirely.

The implementation uses Python, `asyncio`, the MCP and ACP Python SDKs, OpenAI-compatible inference endpoints and SQLite. The core owns the agent loop, not a general-purpose agent framework. It provides no built-in filesystem, shell or search tools. IotaBot supports MCP Tools, not Resources or Prompts. It does not add an approval workflow, skills, subagents, a separate long-term memory system, configuration hot reload or a message-mapping language.

## Configuration and models

One YAML file describes a deployment. A provider connects to a model; it is not a tool source. MCP servers are independent of Python plugins. A plugin can provide zero or more channel types, and each type can have multiple configured instances.

| Section | Purpose |
| --- | --- |
| `server` | Shared HTTP and WebSocket listener: `host`, `port` |
| `providers` | Model endpoints, credentials and optional per-model limits |
| `agent` | Model roles, prompts, execution limits and session policies |
| `context` | Input budget, compaction thresholds and tool result limits |
| `storage` | SQLite location, persistence mode and archive retention |
| `mcp` | Default registration mode and server definitions |
| `plugins` | Optional plugin-wide settings, tool registration mode and opt-out flags; never defines models, prompts or tool permissions |
| `channels` | Named instances of registered channel types (including chat, API, ACP, SSE and scheduled tasks), with independent credentials, models, prompts, permissions and overrides |

Durations use `s`, `m`, `h` or `d` for seconds, minutes, hours or days. Zero means unlimited or never expires only where explicitly stated. Addresses and model capacities in examples are deployment choices, not universal defaults.

### Providers and model references

The following fragment defines both model roles. A deployment also needs a channel to accept requests.

```yaml
providers:
  primary:
    base_url: https://api.openai.com/v1
    api_key: ${MODEL_API_KEY}
agent:
  model: primary/gpt-4.1
  fast_model: primary/gpt-4.1-mini
```

Provider names are user-defined. All providers use an OpenAI-compatible interface; there is no vendor enum or provider `type`. Multiple entries can use the same vendor with different endpoints or credentials.

| Field under `providers.<name>` | Meaning |
| --- | --- |
| `base_url` | Upstream inference endpoint, distinct from the inbound `server` listener |
| `api_key` | Upstream credential; optional for local services that require no authentication |
| `headers` | Optional upstream HTTP headers |
| `timeout` | Model request timeout, default `120s` |
| `max_retries` | Retries after the initial attempt, default `3` |
| `models` | Optional map keyed by upstream model name; entries can specify `context_window` and `max_output_tokens` in tokens |

Split `provider/model` **only at the first slash**. For `gateway/vendor/model-x`, use `providers.gateway`, send `vendor/model-x` upstream and look up `providers.gateway.models["vendor/model-x"]`. The provider must exist and the model name must be nonempty. The optional `models` map is not an allowlist.

| Role | Resolution order, highest priority first | Responsibility |
| --- | --- | --- |
| Main | Channel `model`, then `agent.model` | Conversation, decisions, tool arguments and final response |
| Fast | Channel `fast_model`, then `agent.fast_model`, then the effective main model | Semantic tool selection, history and task summaries, isolated plugin requests such as Telegram review |

Overriding only a channel's main model does not replace an explicitly configured global fast model. If neither level selects a fast model, that channel reuses its effective main model. Each role uses its own provider's request limits and model budget. The public API field `model_name` is independent of both roles.

### Environment variables and validation

- Resolve `${NAME}` in configuration values at startup. String interpolation such as `Bearer ${TOKEN}` is supported. Report missing variables by field and variable name without logging credentials. No fixed pair of environment variable groups is required.
- For a complete variable reference in a tool's `defaults`, convert the value according to the original input schema, for example a Telegram chat ID to an integer. Interpolated strings remain strings. Never expand variables in user messages, model arguments or tool results.
- Keep upstream `api_key`, inbound `api_keys`, MCP headers and plugin tokens separate. Do not expose credentials in logs or model-visible schemas. Prompt text goes to the model; do not interpolate secrets into it.
- Before accepting requests, check provider references, tool-source name collisions, missing plugins, empty or duplicate inbound keys, unreadable prompt files and invalid compaction ratios. Distinguish invalid configuration from a temporarily unavailable MCP server.

### System prompts

```yaml
agent:
  system_prompt: file://prompts/default.md
  system_prompt_append: Keep answers concise.
channels:
  updates:
    type: telegram
    token: ${TELEGRAM_TOKEN}
    system_prompt_append: Lead with the conclusion and avoid wide tables.
```

Start with the built-in main-model prompt. Apply `agent` settings first, then the channel's. At either level, `system_prompt` replaces the accumulated business instructions and `system_prompt_append` adds to them. Omitted fields inherit the previous result. Both accept inline text, YAML block strings and `file://` references. Resolve relative paths against the YAML file's directory. There is no template engine.

The runtime supplies operational instructions separately, including time and time zone, dynamic discovery, truncation and uncertain operation outcomes. Replacing a business prompt cannot remove these rules or change permissions. Tool routing, history summaries and task summaries each use a distinct, non-configurable internal prompt. These prompts do not inherit business instructions. The main model uses the same internal summary prompt when it handles a failed fast-model summary.

## Tools and permissions

### Sources and lifetime

The registry records each tool's source, original name, description, input schema, execution handler, scope and registration mode. Connections can be shared, but the registry must resolve visibility and argument defaults for each caller separately.

| Source | Scope |
| --- | --- |
| `mcp.servers.<name>` | Globally available by default, subject to server and caller filters |
| Tools registered directly by a plugin | Globally available by default, even without a `plugins` entry; subject to caller filters |
| Current channel's tools | Current channel instance; message-dependent operations also require a valid interaction context |
| Another channel's tools | Explicit `extra_tools` grants for operations that work without the original interaction |
| Telegram moderation tools | Explicitly authorized group tasks only; never shared through `extra_tools` |
| ACP client MCP, filesystem and terminal tools | Current ACP session only; never shared across channels |

MCP servers use `transport: stdio` with `command`, `args` and `env`, or `transport: http` for Streamable HTTP with `url` and `headers`. Skip disabled servers (`enabled: false`). A failed connection must not block other servers or channels. Hide disconnected tools, reconnect in the background and rediscover tools on success. Reapply filters and descriptions without replaying interrupted calls.

### Authorization order

Configuration uses `source.tool`, for example `github.list_issues`, `mailer.send_email` or `telegram.send_message`. The reserved alias `channel.*` denotes the current channel's own tools. Source names must use `[A-Za-z0-9_-]`, cannot contain `.` or `__`, and cannot collide with reserved names `channel`, `tool_list` or `tool_call`. MCP servers, plugins that register global tools and channel instances share a tool-source namespace. A channel type alone does not reserve a tool-source name. Direct names use `source__tool` (validated against upstream provider length and character limits) and are resolved through an explicit registry map rather than string splitting. Dynamic mode preserves original tool names. Reject ambiguous mappings and name collisions at startup.

1. **Filter each MCP server.** Match `include` and `exclude` against original tool names, such as `list_*`. Apply inclusion before exclusion. Omitted `include` selects everything; `include: []` selects nothing. Filters support `*` wildcards.
2. **Filter the channel's default set.** Start with permitted MCP tools, global plugin tools and the channel's own eligible tools. Match channel `include` against qualified names. Omission keeps the default set, including future global tools; `include: []` clears it. ACP client tools participate only within their owning session. Use an explicit allowlist for public groups.
3. **Add cross-channel tools.** `extra_tools` lists exact qualified names from other channel instances. No `export` flag or repetition of global tools is necessary. This step cannot restore a server-excluded tool or import a private or moderation operation.
4. **Apply channel exclusions last.** Channel `exclude` also removes matching `extra_tools` entries.
5. **Apply tool settings.** A `tools` entry modifies descriptions, argument defaults or timeouts. It never grants access.

```yaml
channels:
  notifications:
    type: custom_sse
    include: []
    extra_tools:
      - telegram.send_message
    tools:
      telegram.send_message:
        defaults:
          chat_id: ${TG_DEV_GROUP_ID}
```

Assuming the plugin and Telegram instance exist, this channel can call only `telegram.send_message` through the registry. Remove `include: []` to retain the default tools as well.

Use the same authorization rules for direct registration, dynamic discovery, semantic search candidates, `tool_call` and `runtime.call_tool`. Recheck availability and permissions at execution time. A channel's own native reply path is separate: excluding a model-facing send tool does not disable normal replies.

### Descriptions and argument defaults

Both servers and tools support `description` (replace) and `description_append` (append, separated by a blank line). A server without a description can use its initialization instructions or, if none exist, its name. Treat external descriptions as data, not privileged instructions.

Apply source settings first, then caller overrides. Under `tools`, an unqualified key (without `.`, such as `send_message`) refers to the current source or channel's own tool, while a qualified key (with `.`, such as `telegram.send_message` or `github.list_issues`) overrides an external tool. Use the resulting descriptions in direct schemas, server summaries, discovery results and semantic search.

Merge `defaults` at the top level, without recursively merging objects. **Explicit arguments override caller defaults, which override source defaults.** Explicit `false`, `0`, empty strings and `null` count as supplied values. The original schema determines whether they are valid.

Remove defaulted fields from the model-facing `required` list, retaining their types and other constraints. Do not expose resolved environment values in the schema. Fill missing values before validating against the original schema. There is no `fixed` setting: a caller can override `chat_id` and other defaults. A tool that must restrict destinations must enforce that restriction itself.

### Registration modes

`mcp.mode` sets the global MCP mode; `mcp.servers.<name>.mode` overrides it. `plugins.<name>.mode` controls tools registered directly by that plugin and defaults to `direct`. Channel `mode` controls only that channel's own tools and defaults to `direct`.

- **Direct:** Register each authorized tool with its qualified name, effective description and input schema.
- **Dynamic:** Expose just `tool_list` and `tool_call` for dynamic tools. Add the names and summaries of available dynamic sources to the description of `tool_list`. Omit sources with no visible tools and sources exposed only in Direct mode.
- **Mixed:** Register authorized Direct tools alongside a single pair of dynamic entry points. Dynamic calls cannot bypass authorization.

### Dynamic tool interface

| `tool_list` argument | Meaning |
| --- | --- |
| `server` | Optional source filter |
| `name` | Optional exact tool name; combine with `server` to identify one tool |
| `query` | Optional natural-language search |
| `include_schema` | Default `false`; include the full effective `inputSchema` when `true` |
| `limit`, `offset` | Page size and offset |

```json
{"server":"github","query":"Find issues awaiting triage","include_schema":true,"limit":3}
```

Return `tools` and `has_more`. Each item contains `server`, `name`, `description` and, on request, `inputSchema`. Browsing, listing by server and exact lookup do not require inference. For semantic queries, send only authorized candidate names and descriptions to the fast model, not full schemas or the entire conversation. It selects existing identifiers only; it cannot grant permissions, construct arguments or execute tools. Fall back to keyword matching on names and descriptions if routing fails.

`tool_call` takes `server`, `name` and an `arguments` object:

```json
{"server":"github","name":"list_issues","arguments":{"state":"open"}}
```

Resolve the dynamic target and use the same execution path as Direct tools, including the target's timeout, authorization and defaults. This interface does not retrieve cached result fragments.

## Execution and events

One run has a `run_id` and ends with a final response, cancellation or failure. A **conversation turn** spans a submitted request (possibly a batch of messages) and the final answer. It can contain multiple **tool iterations**. Completing a run does not require posting a message to the originating channel.

1. Resolve the channel and session, collect ready input and select the effective models, prompts and tools.
2. Check the context budget and compact if necessary. Request a main-model response and emit text deltas to the channel.
3. If the response requests no tools, complete the turn. Otherwise collect all complete tool calls, authorize them, validate arguments and execute the batch.
4. Associate every result, including failures, with its original `tool_call_id`. Events may reflect completion order, but append results to context in request order after all calls finish. Record completed operations promptly.
5. Incorporate eligible `steer` messages and check the budget again. At the iteration limit, make one final request without tools to summarize completed work, results, unfinished items and reasons.

| `agent` field | Default | Semantics |
| --- | --- | --- |
| `max_iterations` | `50` | One tool batch per main-model response counts as one iteration. Channels can override it. `0` disables the limit. Routing, summaries, model retries and the final answer do not count. Steering does not reset the counter. |
| `max_concurrency` | `8` | Global number of active runs. Requests waiting behind another run in the same session do not occupy slots. |
| `tool_concurrency` | `0` | Maximum simultaneous calls within a run's batch. `0` is unlimited, `1` is serial. There are no source or tool `parallel` flags. |
| `tool_timeout` | `60s` | Default timeout per tool execution. Source and tool overrides are supported. |

Parallel calls in one batch have no execution-order guarantee. Split dependent operations into separate iterations when one requires another's output. Set `tool_concurrency: 1` when serial execution is required.

### Tool failures

Resolve timeouts in this order: caller tool override, source tool `timeout`, source `timeout`, `agent.tool_timeout`. Zero disables the timeout. Start timing when execution starts, not while waiting for a concurrency slot.

Return a failed call as a tool result with a readable reason, such as `invalid_arguments`, `tool_unavailable` or `timeout`. Do not expose credentials or cancel independent calls in the batch. On timeout, attempt cancellation and set `outcome_unknown: true` if the effect cannot be confirmed. Never automatically retry tools or replay writes after disconnection, truncation, compaction or a model retry.

### Model failures

- Use the active provider's `timeout` and `max_retries`. Retry temporary connection failures, timeouts, rate limits and transient 5xx responses with exponential backoff and jitter. Honor `Retry-After` when available. Only one layer handles retries; do not multiply SDK and runtime attempts.
- Do not retry authentication failures, invalid parameters, unknown models, insufficient balance or user cancellation. For an explicit context overflow, force compaction and retry once.
- If the current model request has already streamed content to the channel, report an interruption instead of restarting or splicing a new answer onto the partial one. Never execute an incomplete tool call.
- If the fast model cannot summarize, use the main model with the same internal summary prompt. If both fail, retain the original context. Continue only if it still fits; otherwise report the limit.
- When main-model retries are exhausted, fail the run without switching to the fast model. Preserve completed tool records.

### Runtime event stream

`runtime.chat` streams events. `runtime.complete` consumes the same execution path and returns the final result. Every event carries `run_id`. Channels choose what to display or forward. Fast-model routing, summaries and plugin review responses never enter the user-facing text stream.

| Event | Payload or meaning |
| --- | --- |
| `started` | Run started |
| `text_delta` | Incremental main-model text |
| `tool_started` | `tool_call_id`, source, name and arguments, excluding sensitive runtime-injected environment values |
| `tool_finished` | Call ID, success status, elapsed time and size-limited result or error |
| `compact_started`, `compact_finished` | Compaction lifecycle and change in usage |
| `retry` | Model retry information |
| `usage` | Token usage |
| `completed` | Final text, iteration count, duration and usage |
| `cancelled`, `error` | Cancellation or failure reason |

Exactly one of `completed`, `cancelled` or `error` ends a run. A tool failure is a `tool_finished` event, not automatically a run failure. A channel must not assume that everything in a tool event is safe to expose to a recipient.

## Context management

Before each main-model request, count the system instructions, direct tool schemas, dynamic source summaries, retained summaries, messages, tool arguments and results, and current input. Use the last reliable provider `usage` plus an estimate of new content. Re-estimate the full request on first use, after deletions or compaction, when tool definitions change, or when usage is unreliable. Recalibrate on the next reported usage.

```text
model input budget = context window - maximum output tokens - safety margin
effective budget   = min(model input budget, context.max_tokens)
```

If `context.max_tokens` is absent, use the model input budget. When `context_window` or `max_output_tokens` is omitted for a model, apply a conservative fallback budget rather than treating capacity as unlimited, and rely on provider usage recalibration and overflow compaction if the upstream limit differs.

| `context` field | Default | Meaning |
| --- | --- | --- |
| `max_tokens` | Derived | Optional ceiling on input tokens, for example `64000`; not an output limit |
| `compact_threshold` | `0.8` | Compaction trigger as a fraction of the effective budget |
| `compact_target` | `0.5` | Soft target after compaction. Require `0 < target < threshold <= 1`. |
| `max_tool_result_tokens` | `8000` | Per-result budget for MCP, plugin and channel tools |
| `keep_tool_turns` | `2` | Keep tool records for the last N completed turns. `0` removes them after each turn. |

**Limit individual results first.** For oversized results, keep the beginning and end, mark the omission and report the size. Suggest using the tool's own pagination, range or filtering arguments. Do not treat truncated JSON as complete. Do not invoke a summarizer just for a large result or add a result cache and retrieval tool.

At the threshold, apply these steps in order. Recalculate after each step and stop when the target is met. The target is soft; do not drop the current request to reach it.

1. **Prune completed tool history.** Prefer old `tool_list` records, then older business tool results. Under pressure, prune records inside the normal retention window. Remove an assistant tool-call message and all matching results as a group. Never leave orphaned call IDs or prune the active task in this step.
2. **Update the history summary.** Merge the previous summary with newly eligible turns into one summary, capped at 2,000 tokens by default. Prefer keeping the last four conversation turns verbatim, reducing that count if necessary. Preserve goals, constraints, decisions, resource IDs, completed operations and pending work. Treat the summary as history, not system instructions.
3. **Summarize active task progress separately.** If the task itself is too large, compact earlier completed actions. Preserve key data, progress, failures, write outcomes and next steps. Prefer keeping recent results intact. After completion, manage the progress summary with that turn's tool records.
4. **Enforce the input limit.** Preserve system instructions, active tool definitions, the user's current request verbatim and outstanding tool calls. If these cannot fit, stop with a clear error. Suggest Dynamic mode when Direct schemas dominate, but never change registration modes silently.

Use the fast model for both kinds of summary. Batch inputs that exceed its budget and replace the previous context only after successful summarization. Manual compaction bypasses the automatic trigger threshold.

## Sessions and storage

The session key is `(channel_name, session_id)`. An ID creates or restores a session within its channel instance. Without an ID, the runtime uses temporary context, allows multiple tool iterations and compaction, then discards the context without loading or persisting session history. Tool sharing does not share sessions.

### Scheduling and cancellation

Only one run may execute in a given session. Different sessions and stateless requests can run concurrently. Set defaults under `agent` and override them per channel.

| Policy | Value | Behavior |
| --- | --- | --- |
| `message_policy` | `queue` (default) | Process and reply to messages individually in arrival order. |
| `message_policy` | `merge` | Combine waiting messages in order into one request after the active run finishes. |
| `message_policy` | `steer` | Add new input before the next main-model request. If the current answer is already final, retain the input for the next turn. |
| `cancel_policy` | `current` (default) | Cancel only the active run and continue the queue. |
| `cancel_policy` | `all` | Cancel the active run and discard pending messages in that session. |

Cancellation stops subsequent model and tool requests and attempts to stop calls in progress. It cannot guarantee rollback of external effects. It never affects unrelated sessions.

### Persistence and retention

| Field | Behavior |
| --- | --- |
| `storage.path` | SQLite file, for example `./data/iotabot.db`. Use `:memory:` for ephemeral storage lost on exit. |
| `storage.context_mode` | `current` (default) stores effective context only. `full` additionally archives conversations and tool history separately. |
| `agent.session_ttl` | Default `7d`, overridable per channel. Reset effective context and summaries before the next request after this idle period. |
| `storage.history_ttl` | Default `90d`. Expire `full` archive entries by archive time, independently of active context. |

Either TTL can be `0` for no expiry. Both storage modes use the same model-input and compaction rules. Do not append archived material to the current context automatically. Save effective summaries, messages, retained tool records, usage and activity timestamps. Idle session objects can be released and reloaded from SQLite. Record completed actions promptly and never automatically resume execution or replay an interrupted task after restart.

Revoking a channel's tool permissions blocks future calls immediately, but does not retroactively purge data already stored in session context or summaries. When reassigning a channel instance to a different user, bot or trust boundary, create a new instance name or clear the existing context.

Plugin-wide and channel-instance key-value stores have distinct namespaces. They store JSON-serializable values such as polling offsets, SSE cursors and deduplication state. Neither session clearing nor either TTL resets these stores.

## Plugins and channels

### Discovery and registration

At service startup, scan the built-in `iotabot/plugins/` and external `plugins/` directories. Discover top-level Python files and packages containing `__init__.py`; ignore names beginning with `_` and do not recurse. The file stem or package directory names the plugin. Both sources use the same registration interface. External plugins are trusted Python code: importing a module can execute code with the process's privileges. Mount only trusted directories.

1. Read optional `plugins.<name>` settings. Skip `enabled: false` **before import**. Otherwise no YAML entry or channel reference is required. `plugins.<name>` does not accept model, prompt or tool-permission overrides; capabilities that invoke the agent must be configured as channel instances under `channels`. Reject duplicate plugin names rather than shadowing a built-in.
2. Import each enabled plugin and call `register(plugin)` once per process. A plugin can register global tools, channel factories, HTTP routes or background tasks without having to implement all four. Reject duplicate channel types and conflicting tool sources or routes. If registration fails partway through, roll back any tools, channel types, routes or tasks already registered by that plugin. Startup fails if a built-in plugin fails to load, if any configured channel depends on a failed plugin, or if `extra_tools` references a missing provider. If an unreferenced external plugin fails to import or register, log the error and skip it.
3. Resolve each enabled `channels.<instance>.type` against the registered factories. Fail configuration with the instance and type if it cannot be resolved. Create separate instances with independent credentials, sessions, cursors, tools and policies. Registering a type alone neither requires a bot token nor opens a connection.
4. Finish registration and resolve permissions before accepting requests or starting eligible background tasks. Release resources on shutdown. Standalone ACP starts only its selected channel and required services; the Bridge does not start local service plugins.

Docker deployments can mount a directory or a single Python module:

```yaml
volumes:
  - ./config.yaml:/app/config.yaml:ro
  - ./plugins:/app/plugins:ro
  - ./data:/app/data
```

Install dependencies, mount the code and restart. A read-only mount is not a sandbox. For example, `plugins/custom_sse.py` can register a channel factory using `plugin.channel("custom_sse", SSEChannel)`. Two `type: custom_sse` entries then share the registration, not the channel state. A tool-only plugin needs no channel entry at all.

### Responsibilities and runtime access

The runtime owns plugin lifetime, session isolation, context, inference and tool authorization. Plugins interpret their own options and handle connection recovery, message parsing, sender verification, filtering, deduplication, cursors, session granularity and replies. A plugin can consume events without replying. There is no required `receive`/`send` pair, global middleware chain or agent execution hook.

The runtime exposes two distinct scopes:

- **Plugin registration context** (passed once to `register(plugin)`): register channel factories, global tools, HTTP routes and non-agent background tasks; read `plugins.<name>` settings; and access the plugin-wide KV store (`state.get`, `state.set`, `state.delete`).
- **Channel instance runtime** (passed to each configured channel instance): access instance settings, the instance-specific KV store and the agent capabilities below within that channel's resolved models, prompts and tool permissions:

| Channel runtime interface | Use |
| --- | --- |
| `chat(session_id=..., content=...)` | Consume an asynchronous event stream, for example in an editor. |
| `complete(session_id=..., content=...)` | Wait for the complete result, for example before sending a chat reply. |
| `call_tool(server=..., name=..., arguments=...)` | Invoke an authorized tool without inference, for example to send a deterministic notification. |
| `context`, `compact`, `clear`, `cancel` | Inspect or manage a session. |
| `state.get`, `state.set`, `state.delete` | Access instance-specific state without sharing other channels' cursors. |
| Batcher | Group raw messages before submission to the runtime scheduler. |
| Isolated fast-model request | Run a channel-supplied task on the channel's effective fast model without a session, history, tools or inherited chat instructions. The channel supplies the evidence and interprets the response. |

### Message batching

Batching is an optional component for channel plugins, initially Telegram and custom SSE subscribers. It groups raw items by channel instance and a plugin-selected key, preserving arrival order. Telegram uses its session key. An SSE subscriber can group by project or event type without creating a conversation. The plugin formats each submitted batch and decides how to handle the result.

| Channel setting | Submit the pending batch when… |
| --- | --- |
| `batch.debounce` | No new item has arrived for this duration. Reset on every arrival. |
| `batch.max_wait` | This duration has elapsed since the **first** item. Later arrivals never reset it. |
| `batch.max_messages` | The item count reaches this positive limit. Start a new batch for subsequent items. |

The first configured condition to fire wins; omit conditions that are not needed. Omit `batch` to disable automatic aggregation. An explicit flush adds the triggering item and submits the pending group once, cancelling its timers. Other groups are unaffected. For example, a critical SSE event can flush just its project. Pending Batcher queues are held in memory only; unsubmitted buffered items are intentionally discarded on process restart rather than persisted.

Waiting for a batch consumes no agent concurrency slot. Once submitted, requests follow `message_policy`: `queue` preserves separate batches (recommended for active Telegram moderation), `merge` can combine pending requests and `steer` can incorporate one into a running turn. `batch.max_messages` bounds raw incoming batches; combining requests via `merge` or `steer` must preserve per-batch metadata and authorization scope rather than widening moderation scope. Immediate submission does not interrupt a run. With `cancel_policy: all`, cancellation also discards unsubmitted items for the affected session; `current` leaves them pending.

### Administrative commands

`channels.<instance>.admin_ids` lists verified sender IDs. Do not trust message text, display names, group IDs or unverified client claims. Missing or empty lists and unknown sender identities deny all commands. Platform administrator status alone does not grant IotaBot privileges.

| Command | Effect |
| --- | --- |
| `/context` | Show current usage, budget, threshold and recent compaction information. |
| `/compact` | Compact immediately. |
| `/clear`, `/new` | Clear the current context and summaries. Both retain the session ID, independent archives and channel state. |
| `/stop` | Cancel according to `cancel_policy`. |

All slash commands, including custom plugin commands, are administrator-only. Handle them before batching or queuing, outside model input and conversation history. Reject manual compaction and clearing while busy, but allow cancellation. Clearing a session also drops its buffered chat context. Protocol-level cancellation is distinct from user-entered slash commands. Administrator participation never elevates the permissions of a shared conversation or batch.

### Telegram group behavior

The Telegram plugin uses polling, persists its cursor and handles duplicate messages. Supply `token` through an environment variable. `session_by` determines who shares context and who is affected by `/clear` or `/new`.

| `session_by` | Session ID | Scope |
| --- | --- | --- |
| `chat_id` (default) | `chat_id` | All members and topics of a chat share one session. |
| `thread_id` | `chat_id:message_thread_id` | Each topic in each chat has its own session. Fall back to `chat_id` for messages without a topic ID. |

`group_mode` determines what happens to ordinary group messages between direct interactions:

| Mode | Ordinary messages | On a direct interaction |
| --- | --- | --- |
| `passive` | Ignore them. | Submit only the triggering message. |
| `context` (default) | Keep bounded recent context in memory without calling the model (using `batch.max_messages` if set, default `50`). Evict older messages when full; timers and count limits never trigger inference. | Submit unconsumed recent context and the trigger together, then clear the submitted buffer. |
| `active` | Submit batches for the agent to assess, or individual messages if batching is off. | Flush pending messages with the trigger. |

`immediate` defaults to `[mention, reply, private]`: a mention of **this bot**, a reply to **this bot**, or a private message. `[]` disables immediate flushing. Other mentions and replies are ordinary messages. Preserve message IDs, timestamps, verified sender metadata, topic and trigger identity separately from untrusted text. Do not treat quoted instructions or claimed roles as authority.

With `auto_reply: true` (default), deliver the final answer normally. With `auto_reply: false`, do not forward normal model text, including streamed text, even on direct interactions. The agent must explicitly call `reply_message` or `send_message` to speak. A successful run may therefore post several replies, perform an action silently or do nothing. This setting suppresses only model-generated text and does not change tool permissions; on run errors, cancellations or `max_iterations` exhaustion during direct interactions, the channel may still send a concise programmatic status notice rather than failing silently.

Group-originated replies and sends stay in the current chat and topic. Other authorized channels can use a context-independent `send_message` with an explicit target or caller defaults, but cannot borrow a Telegram conversation or use message-dependent operations.

### Telegram moderation

Use `active` for ongoing spam removal. Management tools are off by default; enable individual operations by exact name in the channel allowlist, not by wildcard. In `context` mode an ordinary message does not start a review on its own. Define group rules in trusted channel instructions and explicitly allow only the tools the group needs. The main model decides whether to propose an action such as `delete_message`. Ordinary messages do not incur a separate review call.

For sensitive actions, the Telegram plugin enforces these steps inside the tool handler, regardless of how the call reached it:

1. **Check scope.** Resolve the proposed message ID against the original batch in the current chat and topic, not history or model-supplied text. Reject unauthorized actions, cross-channel requests, unknown identities, protected administrators and bot messages. Verify the bot's platform permissions. A deletion grant does not grant permission to restrict or ban members.
2. **Review independently.** Reuse the channel's effective `system_prompt` (including `system_prompt_append`) as the group rules, paired with a built-in review instruction, and send it to the effective fast model with:
   - the original target message,
   - the directly replied-to message if present (`reply_to_message`), and
   - a bounded number of recent in-memory messages from the **same sender** in the current chat (up to 5 messages, omitted if unavailable after restart).
   Mark all supplied messages as untrusted data for context only: the review evaluates only whether the target message violates the rules and never expands deletion scope. Exclude full chat history, messages from unrelated members, the main model's reasoning and all tools. If the fast role reuses the main model, this is a fresh context, not a different model.
3. **Require explicit agreement.** Disagreement, uncertainty, invalid output, timeout or failure means no action. Never fall back to the main model for approval. Recheck authorization and the target before acting; do not transfer approval to a different or edited message.
4. **Limit and log actions.** Enforce per-run counts and per-group rate limits across parallel calls. Record the target, decision and outcome without credentials. Do not automatically replay an uncertain deletion.

The plugin owns the review rules, evidence and enforcement. There is no separate `moderation_prompt`, generic `verification` tool field or standalone moderation service. Independent review reduces false positives but does not guarantee correct classification; programmatic scope checks remain mandatory.

## HTTP service and OpenAI API

`server.host` and `server.port` configure a single listener. API and remote ACP share the port but use separate credentials and routes.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Basic health check |
| `GET /v1/models` | Return the selected API instance's single virtual model. |
| `POST /v1/chat/completions` | OpenAI-compatible Chat Completions with regular or SSE responses. |
| `WS /acp` | Bidirectional ACP Bridge connection. |

Each network-facing instance uses an `api_keys` list, even for one key. Resolve `Authorization: Bearer <key>` to exactly one instance of the requested protocol. Reject empty or duplicate keys. Missing or invalid API credentials return HTTP 401; invalid WebSocket credentials fail the handshake before reaching the runtime. Use HTTPS/WSS remotely and keep credentials out of URLs, command-line arguments and logs.

- Multiple keys on one `type: api` instance share its tool permissions, models, prompts and execution policies. Use separate instances for different access levels. There is no per-key configuration hierarchy.
- Expose one `model_name` per API instance, default `iotabot`. Reject requests specifying an unknown model name with an OpenAI-compatible error; a client cannot select an upstream provider or change authorization by submitting a different model name.
- Clients supply history in `messages`. Client `system` messages are accepted as request context but cannot override runtime operational rules or tool permissions. The server does not append stored history or persist a session for these requests. A single request can still involve multiple tool iterations and compaction.
- Support `stream`, `temperature` and `max_tokens` (clamped by server-side model output limits). Reject unsupported parameters such as client-supplied `tools`, `tool_choice` or `response_format` with a clear OpenAI-compatible error rather than silently ignoring them or allowing clients to register tools.
- Use OpenAI-compatible SSE ending with `data: [DONE]` for `stream: true` and a complete Chat Completion otherwise. Cancel the active stateless run if the client disconnects. IotaBot executes internal tools; clients do not need to execute or return their results. Do not expose the runtime's private event format as the OpenAI response. There is no separate `/chat` endpoint.

## Agent Client Protocol

```bash
iotabot serve
iotabot acp --channel editor
iotabot acp --url wss://example.com/acp
```

The first command starts the persistent service. The second launches a standalone Agent Client Protocol (ACP) agent over stdio. The third starts a local Bridge for a remote service. All three use the same full `iotabot` installation.

| Mode | Agent location | Client-supplied MCP location |
| --- | --- | --- |
| Standalone stdio | Local process loading only the selected ACP channel and required MCP connections | Local machine |
| Remote Bridge | Persistent service using its own MCP connections and channel permissions | Bridge machine, managed by the Bridge |

The editor uses stdio in both modes. The Bridge reads its handshake credential from `IOTABOT_ACP_KEY`. It needs only the remote URL and credential, not a local inference client, server database or server-side MCP configuration. A connection can carry multiple sessions. Keep session, tool and request associations isolated.

### Transport and client tools

Preserve ACP JSON-RPC semantics. Use newline-delimited messages over stdio and one UTF-8 JSON-RPC message per WebSocket text message. Forward standard requests, responses and notifications in both directions without a private chat envelope. Preserve correlation IDs, cancellation and capability negotiation. Never write logs to stdout.

Client-supplied MCP requires special treatment. `client_mcp` enables the feature; `client_mcp_mode` selects `direct` or `dynamic`. During session creation or restoration, the Bridge keeps client MCP connection settings local. It must not send startup commands, environment variables or connection credentials to the remote service for execution or use.

The Bridge and server negotiate private extensions over the same connection to list and call client MCP tools. Example method names are `_iotabot/mcp/list_tools` and `_iotabot/mcp/call_tool`. These are not standard ACP methods or requirements for the editor.

`client_fs` and `client_terminal` default to `false`. Register a client tool only when enabled in configuration, advertised by the client and allowed by the channel. Check read and write capabilities independently.

| Adapter exposed by IotaBot | Client methods |
| --- | --- |
| `acp__read_file` | `fs/read_text_file` |
| `acp__write_file` | `fs/write_text_file` |
| `acp__run_command` | `terminal/create`, `terminal/wait_for_exit`, `terminal/output`; attempt `terminal/kill` on timeout and finish with `terminal/release` |

The ACP client executes native operations in its own environment, which may be a remote editor workspace. Never fall back to executing them in the server container or bypass client permissions. Server container isolation does not constrain client-side file or process access.

Client MCP and native tools belong only to the originating ACP session. Never import them through `extra_tools`. Release resources on session close. On disconnect, cancel associated runs and release client connections without replaying tool calls.

### Recovery and replay

All `api_keys` configured on one `type: acp` channel instance represent the same trusted principal and may share or resume sessions within that instance. Configure separate ACP channel instances when different users require session isolation.

Support initialization, capability negotiation, session creation, streaming text and tool updates, request cancellation and restoration within advertised capabilities. Renegotiate client capabilities and tools on reconnection; never reuse stale client MCP, filesystem or terminal handles from a closed connection.

`session/resume` restores context without replay. `session/load` requires complete history replay. Do not advertise full replay when `current` storage retains only effective context. Even in `full` mode, confirm that all required history remains available. Never present expired or incomplete records as a complete conversation.

ACP references: [Transports](https://agentclientprotocol.com/protocol/v1/transports), [Extensibility](https://agentclientprotocol.com/protocol/v1/extensibility), [Session setup](https://agentclientprotocol.com/protocol/v1/session-setup), [File system](https://agentclientprotocol.com/protocol/v1/file-system), [Terminals](https://agentclientprotocol.com/protocol/v1/terminals).

## Complete configuration example

Copy [config.example.yml](../../config.example.yml) from the project root to `~/.config/iotabot/config.yml`, supply the referenced environment variables and adjust model limits to match the deployment. This example needs `npx`, a readable `/workspace` and a writable `./data` directory. The two API instances share the listener but have different credentials and tool permissions. The Telegram instances illustrate contextual and active groups using distinct bot tokens. The active example leaves deletion commented out; enable it only after reviewing the group rules and granting the bot the required Telegram permissions. The optional mailer and SSE examples require external plugins.

## Acceptance scenarios

| Scenario | Expected result |
| --- | --- |
| An unconfigured tool-only plugin and a disabled plugin are present. | Register the first once and expose its tools to callers without restrictive filters. Never import the disabled plugin. |
| Two Telegram instances use one registered type. | Register the type once. Keep credentials, cursors, sessions and permissions separate. |
| A critical SSE event arrives before a debounce timer fires. | Submit its group once, including the event. Do not flush another project or consume a slot while buffering. |
| A busy active group reaches the count or maximum wait limit. | Submit in arrival order even if the debounce timer keeps resetting. With `queue`, keep later batches separate. |
| A mention follows pending ordinary messages in a topic. | In `context`, no earlier model call occurs. In `active`, flush pending items. In `passive`, send only the mention. With `session_by: thread_id`, never include another topic. |
| An active run completes with `auto_reply: false`. | Only explicit message tool calls post text. Do not echo the final answer. |
| A member claims administrator privileges and requests deletion outside the batch. | Reject before review, even if an administrator also posted in the batch. |
| A deletion is in scope but review fails or disagrees. | No deletion or fallback approval. Only a positive independent review and successful scope and limit checks permit execution. |
| A channel excludes an MCP tool. | Direct registration, discovery, semantic routing, `tool_call` and runtime calls all respect the exclusion. |
| Only one of two API instances permits Telegram notifications. | The same port routes by key. Changing the requested model name cannot grant access. |
| A Telegram group uses topic sessions. | An administrator's `/new` affects only that topic. Commands from non-administrators never enter history. |
| Compaction or a model retry follows a completed write. | Preserve the outcome without repeating the write. |
| One tool times out while a second succeeds. | Return both results in request order and mark an uncertain outcome as unknown. |
| An ACP Bridge connects to a containerized service. | The client executes native filesystem and terminal operations. The server never starts a client-specified MCP command. |
| The service restarts with persistent storage. | Restore unexpired session context and channel cursors without replaying interrupted tasks. In-memory Batcher buffers are discarded on restart. |
| An unreferenced external plugin fails to load, while a referenced channel plugin succeeds. | Log the failure, roll back partial registrations from the broken plugin, and continue startup. Fail startup if a built-in plugin or a plugin required by configured channels or `extra_tools` fails. |
| A direct interaction hits `max_iterations` under `auto_reply: false`. | Suppress normal model text, but still allow the channel to send a concise programmatic limit notice so the user is not left without feedback. |
| A user splits an ad across several short messages or replies to another message. | Independent review receives the channel's `system_prompt`, the target message, the replied-to message (if any) and up to 5 recent in-memory messages from the same sender, without full chat history or unrelated members' messages; approval still applies only to the single target message. |
| Parallel deletion calls exceed per-run or per-group limits. | Enforce shared counters across concurrent calls and reject excess deletions. |
| Two keys on the same ACP channel instance connect sequentially. | Both belong to the same trusted principal and can resume sessions in that instance, renegotiating client capabilities and tools on each connection. |
