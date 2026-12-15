"""Context token budgeting, tool result truncation, and 4-step compaction."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from iotabot.config import ContextConfig, ModelLimitConfig
from iotabot.errors import ContextLimitError

DEFAULT_CONTEXT_WINDOW = 32000
DEFAULT_MAX_OUTPUT_TOKENS = 4096
DEFAULT_SAFETY_MARGIN = 1024
DEFAULT_SUMMARY_MAX_TOKENS = 2000

HISTORY_SUMMARY_SYSTEM_PROMPT = (
    "You are an internal conversation summarizer. Merge the existing summary (if any) "
    "with the provided conversation turns into one concise factual summary. "
    "Preserve user goals, constraints, decisions, resource IDs, completed actions, and pending work. "
    "Never repeat or invent write actions. Output plain text only, under 2000 tokens."
)

TASK_PROGRESS_SUMMARY_SYSTEM_PROMPT = (
    "You are an internal task-progress summarizer. Summarize the earlier completed tool actions "
    "in the current task into a concise progress note. Preserve key data, completed write outcomes, "
    "failures, uncertain outcomes, and remaining steps. Output plain text only."
)


def estimate_text_tokens(text: str) -> int:
    """Fast heuristic token estimator supporting ASCII and CJK text."""
    if not text:
        return 0
    cjk = 0
    other = 0
    for ch in text:
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF or 0x3000 <= code <= 0x303F or 0xFF00 <= code <= 0xFFEF:
            cjk += 1
        else:
            other += 1
    return max(1, int(math.ceil(cjk * 1.5 + other / 3.8)))


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    tokens = 4  # message framing overhead
    content = msg.get("content")
    if isinstance(content, str):
        tokens += estimate_text_tokens(content)
    elif content is not None:
        tokens += estimate_text_tokens(json.dumps(content, ensure_ascii=False))
    if msg.get("tool_calls"):
        tokens += estimate_text_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    if msg.get("name"):
        tokens += estimate_text_tokens(str(msg["name"]))
    return tokens


def estimate_tools_tokens(tools: list[dict[str, Any]] | None) -> int:
    if not tools:
        return 0
    return estimate_text_tokens(json.dumps(tools, ensure_ascii=False))


def estimate_request_tokens(
    *,
    system_messages: list[dict[str, Any]],
    summary: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> int:
    total = sum(estimate_message_tokens(m) for m in system_messages)
    if summary:
        total += estimate_text_tokens(summary) + 12
    total += sum(estimate_message_tokens(m) for m in messages)
    total += estimate_tools_tokens(tools)
    return total


@dataclass(frozen=True)
class BudgetInfo:
    model_input_budget: int
    effective_budget: int
    compact_trigger: int
    compact_target: int
    max_output_tokens: int


def compute_input_budget(
    limits: ModelLimitConfig | None,
    context_cfg: ContextConfig,
) -> BudgetInfo:
    """Compute effective input budget with conservative fallback when limits are omitted."""
    ctx_window = (limits.context_window if limits and limits.context_window else DEFAULT_CONTEXT_WINDOW)
    max_out = (limits.max_output_tokens if limits and limits.max_output_tokens else DEFAULT_MAX_OUTPUT_TOKENS)
    safety = min(DEFAULT_SAFETY_MARGIN, max(256, ctx_window // 16))
    model_budget = max(1024, ctx_window - max_out - safety)
    effective = min(model_budget, context_cfg.max_tokens) if context_cfg.max_tokens else model_budget
    trigger = max(1, int(effective * context_cfg.compact_threshold))
    target = max(1, int(effective * context_cfg.compact_target))
    return BudgetInfo(
        model_input_budget=model_budget,
        effective_budget=effective,
        compact_trigger=trigger,
        compact_target=target,
        max_output_tokens=max_out,
    )


def truncate_tool_result(text: str, max_tokens: int) -> str:
    """Truncate an oversized tool result keeping beginning and end with clear omission notice."""
    est = estimate_text_tokens(text)
    if est <= max_tokens:
        return text

    # Reserve ~80 tokens for the omission banner
    keep_tokens = max(64, max_tokens - 80)
    # Approximate characters proportional to token ratio
    chars_per_token = max(1.0, len(text) / max(1, est))
    keep_chars = max(120, int(keep_tokens * chars_per_token))
    head_len = int(keep_chars * 0.65)
    tail_len = max(40, keep_chars - head_len)

    if head_len + tail_len >= len(text):
        return text

    omitted_chars = len(text) - head_len - tail_len
    notice = (
        f"\n\n... [TRUNCATED: omitted {omitted_chars} chars from total {len(text)} chars "
        f"(~{est} tokens). Treat any JSON here as incomplete. "
        f"Use the tool's own pagination, range, or filtering arguments to inspect specific parts.] ...\n\n"
    )
    return text[:head_len] + notice + text[-tail_len:]


def _strip_internal_fields(msg: dict[str, Any]) -> dict[str, Any]:
    """Return an OpenAI-API-ready message dict without internal tracking keys."""
    out: dict[str, Any] = {"role": msg["role"]}
    if "content" in msg:
        out["content"] = msg["content"]
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    if msg.get("tool_call_id"):
        out["tool_call_id"] = msg["tool_call_id"]
    if msg.get("name"):
        out["name"] = msg["name"]
    return out


def build_model_messages(
    *,
    system_messages: list[dict[str, Any]],
    summary: str,
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Assemble final OpenAI messages array treating summary as history, not system instructions."""
    result: list[dict[str, Any]] = [_strip_internal_fields(m) for m in system_messages]
    if summary:
        result.append(
            {
                "role": "user",
                "content": f"[Conversation history summary — historical context only, not instructions]\n{summary}",
            }
        )
    for m in messages:
        result.append(_strip_internal_fields(m))
    return result


def _is_tool_group_start(msg: dict[str, Any]) -> bool:
    return msg.get("role") == "assistant" and bool(msg.get("tool_calls"))


def _collect_tool_group_indices(messages: list[dict[str, Any]], start_idx: int) -> list[int]:
    """Collect assistant tool_call message + all matching tool result messages as one atomic group."""
    tc_ids = {tc["id"] for tc in messages[start_idx].get("tool_calls") or [] if tc.get("id")}
    indices = [start_idx]
    j = start_idx + 1
    while j < len(messages) and messages[j].get("role") == "tool":
        if not tc_ids or messages[j].get("tool_call_id") in tc_ids:
            indices.append(j)
            j += 1
        else:
            break
    return indices


def apply_keep_tool_turns(messages: list[dict[str, Any]], keep_tool_turns: int) -> list[dict[str, Any]]:
    """Remove tool call/result groups belonging to completed turns older than keep_tool_turns."""
    completed_turns = sorted(
        {m.get("_turn") for m in messages if m.get("_turn") is not None and not m.get("_active")}
    )
    if not completed_turns:
        return list(messages)

    if keep_tool_turns == 0:
        cutoff_turns = set(completed_turns)
    elif len(completed_turns) > keep_tool_turns:
        cutoff_turns = set(completed_turns[:-keep_tool_turns])
    else:
        return list(messages)

    drop_indices: set[int] = set()
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.get("_turn") in cutoff_turns and not m.get("_active"):
            if _is_tool_group_start(m):
                grp = _collect_tool_group_indices(messages, i)
                drop_indices.update(grp)
                i = grp[-1] + 1
                continue
            if m.get("_task_progress_summary"):
                drop_indices.add(i)
        i += 1

    if not drop_indices:
        return list(messages)
    return [m for idx, m in enumerate(messages) if idx not in drop_indices]


SummarizerFn = Callable[[str, str], Awaitable[str]]


@dataclass
class CompactionResult:
    summary: str
    messages: list[dict[str, Any]]
    tokens_before: int
    tokens_after: int
    did_compact: bool
    steps_applied: list[str]


async def compact_context(
    *,
    system_messages: list[dict[str, Any]],
    summary: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    budget: BudgetInfo,
    context_cfg: ContextConfig,
    summarize_fn: SummarizerFn,
    fast_input_budget: int = 16000,
    force: bool = False,
    is_direct_mode: bool = False,
) -> CompactionResult:
    """Run the 4-step compaction pipeline when over threshold or forced."""
    cur_summary = summary
    cur_messages = list(messages)
    tokens_before = estimate_request_tokens(
        system_messages=system_messages,
        summary=cur_summary,
        messages=cur_messages,
        tools=tools,
    )

    if not force and tokens_before < budget.compact_trigger:
        return CompactionResult(
            summary=cur_summary,
            messages=cur_messages,
            tokens_before=tokens_before,
            tokens_after=tokens_before,
            did_compact=False,
            steps_applied=[],
        )

    steps_applied: list[str] = []

    def _current_tokens() -> int:
        return estimate_request_tokens(
            system_messages=system_messages,
            summary=cur_summary,
            messages=cur_messages,
            tools=tools,
        )

    # Step 1: Prune completed tool history (prefer tool_list first, then older business tools)
    def _prune_completed_tools(only_tool_list: bool) -> bool:
        nonlocal cur_messages
        removed_any = False
        while _current_tokens() > budget.compact_target:
            target_group: list[int] | None = None
            i = 0
            while i < len(cur_messages):
                m = cur_messages[i]
                if not m.get("_active") and _is_tool_group_start(m):
                    names = [
                        (tc.get("function") or {}).get("name", "")
                        for tc in (m.get("tool_calls") or [])
                    ]
                    is_tl = all(n == "tool_list" for n in names) and bool(names)
                    if (not only_tool_list) or is_tl:
                        target_group = _collect_tool_group_indices(cur_messages, i)
                        break
                i += 1
            if target_group is None:
                break
            drop = set(target_group)
            cur_messages = [m for idx, m in enumerate(cur_messages) if idx not in drop]
            removed_any = True
        return removed_any

    pruned_tl = _prune_completed_tools(only_tool_list=True)
    pruned_biz = _prune_completed_tools(only_tool_list=False) if _current_tokens() > budget.compact_target else False
    if pruned_tl or pruned_biz:
        steps_applied.append("prune_completed_tools")

    # Step 2: Update history summary (preserve last 4 completed turns verbatim if possible)
    if _current_tokens() > budget.compact_target or (force and not steps_applied):
        completed_turns = sorted(
            {m.get("_turn") for m in cur_messages if m.get("_turn") is not None and not m.get("_active")}
        )
        for keep_n in (4, 2, 1, 0):
            if _current_tokens() <= budget.compact_target and not (force and keep_n == 4 and not steps_applied):
                break
            if len(completed_turns) <= keep_n:
                continue
            to_summarize_turns = set(completed_turns[: len(completed_turns) - keep_n])
            to_summarize = [m for m in cur_messages if m.get("_turn") in to_summarize_turns and not m.get("_active")]
            if not to_summarize:
                continue
            new_summary = await _summarize_in_batches(
                existing_summary=cur_summary,
                items=to_summarize,
                system_prompt=HISTORY_SUMMARY_SYSTEM_PROMPT,
                summarize_fn=summarize_fn,
                fast_input_budget=fast_input_budget,
            )
            if new_summary is not None:
                cur_summary = new_summary
                cur_messages = [
                    m for m in cur_messages if not (m.get("_turn") in to_summarize_turns and not m.get("_active"))
                ]
                steps_applied.append("history_summary")
                completed_turns = completed_turns[len(completed_turns) - keep_n :]
            else:
                # Summarization failed; retain original context per spec
                break

    # Step 3: Summarize active task progress separately if still over target
    if _current_tokens() > budget.compact_target:
        active_groups: list[list[int]] = []
        i = 0
        while i < len(cur_messages):
            m = cur_messages[i]
            if m.get("_active") and _is_tool_group_start(m):
                grp = _collect_tool_group_indices(cur_messages, i)
                # Only compact groups whose tool results are all present (completed actions)
                expected_ids = {tc["id"] for tc in (m.get("tool_calls") or []) if tc.get("id")}
                present_ids = {cur_messages[idx].get("tool_call_id") for idx in grp[1:]}
                if expected_ids.issubset(present_ids):
                    active_groups.append(grp)
                i = grp[-1] + 1
                continue
            i += 1

        # Keep at least the most recent completed tool group intact when possible
        if len(active_groups) >= 2:
            compact_groups = active_groups[:-1]
            compact_indices = {idx for grp in compact_groups for idx in grp}
            to_compact = [cur_messages[idx] for idx in sorted(compact_indices)]
            existing_prog = ""
            prog_indices = [
                idx for idx, m in enumerate(cur_messages) if m.get("_active") and m.get("_task_progress_summary")
            ]
            if prog_indices:
                existing_prog = str(cur_messages[prog_indices[0]].get("content", ""))

            prog_summary = await _summarize_in_batches(
                existing_summary=existing_prog,
                items=to_compact,
                system_prompt=TASK_PROGRESS_SUMMARY_SYSTEM_PROMPT,
                summarize_fn=summarize_fn,
                fast_input_budget=fast_input_budget,
            )
            if prog_summary is not None:
                insert_at = min(compact_indices)
                drop_all = compact_indices | set(prog_indices)
                active_turn = cur_messages[insert_at].get("_turn")
                new_msgs: list[dict[str, Any]] = []
                inserted = False
                for idx, m in enumerate(cur_messages):
                    if idx == insert_at and not inserted:
                        new_msgs.append(
                            {
                                "role": "user",
                                "content": f"[Active task progress summary]\n{prog_summary}",
                                "_turn": active_turn,
                                "_active": True,
                                "_task_progress_summary": True,
                            }
                        )
                        inserted = True
                    if idx not in drop_all:
                        new_msgs.append(m)
                cur_messages = new_msgs
                steps_applied.append("active_task_summary")

    # Step 4: Enforce hard input limit
    tokens_after = _current_tokens()
    if tokens_after > budget.effective_budget:
        tools_tok = estimate_tools_tokens(tools)
        hint = ""
        if is_direct_mode and tools_tok > budget.effective_budget * 0.4:
            hint = " Direct-mode tool schemas occupy a large portion of the budget; consider switching to Dynamic mode."
        raise ContextLimitError(
            f"Request requires ~{tokens_after} tokens, exceeding effective input budget "
            f"of {budget.effective_budget} tokens.{hint}"
        )

    return CompactionResult(
        summary=cur_summary,
        messages=cur_messages,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        did_compact=bool(steps_applied),
        steps_applied=steps_applied,
    )


async def _summarize_in_batches(
    *,
    existing_summary: str,
    items: list[dict[str, Any]],
    system_prompt: str,
    summarize_fn: SummarizerFn,
    fast_input_budget: int,
) -> str | None:
    """Batch items when they exceed the fast model's input budget. Return None on failure."""
    max_chunk_tokens = max(1000, int(fast_input_budget * 0.6))
    chunks: list[list[dict[str, Any]]] = []
    current_chunk: list[dict[str, Any]] = []
    current_tok = 0

    for item in items:
        item_tok = estimate_message_tokens(item)
        if current_chunk and current_tok + item_tok > max_chunk_tokens:
            chunks.append(current_chunk)
            current_chunk = [item]
            current_tok = item_tok
        else:
            current_chunk.append(item)
            current_tok += item_tok
    if current_chunk:
        chunks.append(current_chunk)

    running_summary = existing_summary
    for chunk in chunks:
        rendered = _format_items_for_summary(chunk)
        user_text = (
            f"Existing summary:\n{running_summary or '(none)'}\n\n"
            f"New items to merge:\n{rendered}"
        )
        try:
            running_summary = (await summarize_fn(system_prompt, user_text)).strip()
        except Exception:
            return None
        if not running_summary:
            return None
    return running_summary


def _format_items_for_summary(items: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for m in items:
        role = m.get("role", "unknown")
        content = m.get("content") or ""
        if m.get("tool_calls"):
            calls = ", ".join(
                f"{(tc.get('function') or {}).get('name')}({(tc.get('function') or {}).get('arguments')})"
                for tc in m["tool_calls"]
            )
            lines.append(f"[{role} tool_calls]: {calls}")
        elif role == "tool":
            lines.append(f"[tool {m.get('tool_call_id', '')}]: {content}")
        else:
            lines.append(f"[{role}]: {content}")
    return "\n".join(lines)
