"""Parse JSONL session files into typed Session objects.

Resilient to malformed lines, missing fields, and unknown event types.
Never raises on a single bad record.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from models import MessageEvent, Session, TokenUsage
from scanner import SessionFile
from utils import normalize_timestamp


# ── public API ────────────────────────────────────────────────────────────────

def parse_session(sf: SessionFile) -> Session:
    session = Session(
        session_id=sf.session_id,
        project=sf.project_name,
        file_path=sf.file_path,
    )
    try:
        path = Path(sf.file_path)
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                _process_line(line, session)
    except OSError as exc:
        session.parse_errors += 1
        session.messages.append(
            MessageEvent(
                role="system",
                content=f"[File read error: {exc}]",
            )
        )
    _finalize_session(session)
    return session


# ── internal helpers ───────────────────────────────────────────────────────────

def _process_line(line: str, session: Session) -> None:
    try:
        record: dict[str, Any] = json.loads(line)
    except json.JSONDecodeError:
        session.parse_errors += 1
        return

    if not isinstance(record, dict):
        session.parse_errors += 1
        return

    # Support both "type" (Anthropic API) and "event_type" (concrete schema)
    event_type = record.get("type") or record.get("event_type") or ""
    try:
        _dispatch(event_type, record, session)
    except Exception:
        session.parse_errors += 1


def _dispatch(event_type: str, record: dict[str, Any], session: Session) -> None:
    # ── Concrete schema: event_type field ─────────────────────────────────────
    if event_type in ("human_message",):
        _handle_human(record, session)

    elif event_type in ("assistant_message",):
        _handle_assistant(record, session)

    elif event_type in ("tool_execution", "tool_call_result"):
        _handle_tool_execution(record, session)

    elif event_type in ("reasoning_step", "thinking_step"):
        _handle_thinking(record, session)

    # ── Claude Code / Anthropic-style events ──────────────────────────────────
    elif event_type in ("user", "human"):
        _handle_human(record, session)

    elif event_type in ("assistant", "ai"):
        _handle_assistant(record, session)

    elif event_type in ("tool_use", "tool_call"):
        _handle_tool_use(record, session)

    elif event_type in ("tool_result", "tool_response"):
        _handle_tool_result(record, session)

    elif event_type in ("thinking", "reasoning"):
        _handle_thinking(record, session)

    elif event_type == "usage":
        _handle_usage(record, session)

    # ── Generic / message-style events ───────────────────────────────────────
    elif "role" in record:
        _handle_role_based(record, session)

    # ── Session metadata ──────────────────────────────────────────────────────
    elif event_type in ("session_start", "session_init", "metadata"):
        _handle_metadata(record, session)

    # Unknown event types are silently skipped (resilience requirement)


def _handle_human(record: dict[str, Any], session: Session) -> None:
    # Unwrap optional "message" envelope: {"type":"user","message":{...}}
    record = record.get("message", record) if isinstance(record.get("message"), dict) else record
    content = _extract_content(record)
    ts = normalize_timestamp(record.get("timestamp") or record.get("ts"))
    _set_session_timestamps(session, ts)
    if content:
        session.messages.append(
            MessageEvent(role="user", content=content, timestamp=ts, raw=record)
        )


def _handle_assistant(record: dict[str, Any], session: Session) -> None:
    ts = normalize_timestamp(record.get("timestamp") or record.get("ts"))
    _set_session_timestamps(session, ts)

    # Unwrap optional "message" envelope: {"type":"assistant","message":{...}}
    payload = record.get("message", record) if isinstance(record.get("message"), dict) else record
    # Assistant records may embed content blocks or tool_use blocks
    content_blocks = payload.get("content", [])
    usage = _extract_usage(record)
    if usage:
        session.tokens = session.tokens + usage

    if isinstance(content_blocks, str):
        if content_blocks:
            session.messages.append(
                MessageEvent(role="assistant", content=content_blocks, timestamp=ts, tokens=usage, raw=record)
            )
        return

    if isinstance(content_blocks, list) and content_blocks:
        for block in content_blocks:
            if not isinstance(block, dict):
                continue
            btype = block.get("type", "")
            if btype == "text":
                text = block.get("text", "").strip()
                if text:
                    session.messages.append(
                        MessageEvent(role="assistant", content=text, timestamp=ts, tokens=usage, raw=record)
                    )
            elif btype == "thinking":
                thought = block.get("thinking", block.get("content", "")).strip()
                if thought:
                    session.messages.append(
                        MessageEvent(role="thinking", content=thought, timestamp=ts, raw=record)
                    )
            elif btype == "tool_use":
                _register_tool_from_block(block, ts, session, record)
        return

    # Fallback: try plain text fields (also reached when content is an empty list)
    text = record.get("text") or record.get("message", "")
    if isinstance(text, str) and text.strip():
        session.messages.append(
            MessageEvent(role="assistant", content=text.strip(), timestamp=ts, tokens=usage, raw=record)
        )


def _handle_tool_use(record: dict[str, Any], session: Session) -> None:
    ts = normalize_timestamp(record.get("timestamp") or record.get("ts"))
    _set_session_timestamps(session, ts)
    tool_name = record.get("name") or record.get("tool_name") or record.get("tool") or "unknown"
    tool_input = record.get("input") or record.get("parameters") or {}
    session.tool_invocations.append(str(tool_name))
    session.messages.append(
        MessageEvent(
            role="tool",
            content=f"Tool: {tool_name}",
            timestamp=ts,
            tool_name=str(tool_name),
            tool_input=tool_input if isinstance(tool_input, dict) else {},
            raw=record,
        )
    )


def _handle_tool_result(record: dict[str, Any], session: Session) -> None:
    ts = normalize_timestamp(record.get("timestamp") or record.get("ts"))
    _set_session_timestamps(session, ts)
    output = record.get("content") or record.get("output") or record.get("result") or ""
    if isinstance(output, list):
        texts = []
        for item in output:
            if isinstance(item, dict):
                texts.append(item.get("text", ""))
            elif isinstance(item, str):
                texts.append(item)
        output = "\n".join(texts)
    # Attach result to the last tool message if present
    for msg in reversed(session.messages):
        if msg.role == "tool" and msg.tool_output is None:
            msg.tool_output = str(output)[:2000]
            break


def _handle_tool_execution(record: dict[str, Any], session: Session) -> None:
    """Handle concrete schema: event_type=tool_execution."""
    ts = normalize_timestamp(record.get("timestamp") or record.get("ts"))
    _set_session_timestamps(session, ts)
    tool_name = record.get("tool") or record.get("name") or record.get("tool_name") or "unknown"
    status = record.get("status", "")
    tool_input = record.get("input") or record.get("parameters") or {}
    session.tool_invocations.append(str(tool_name))
    session.messages.append(
        MessageEvent(
            role="tool",
            content=f"Tool: {tool_name}" + (f" [{status}]" if status else ""),
            timestamp=ts,
            tool_name=str(tool_name),
            tool_input=tool_input if isinstance(tool_input, dict) else {},
            tool_output=str(record.get("output") or record.get("result") or "")[:2000] or None,
            raw=record,
        )
    )


def _handle_thinking(record: dict[str, Any], session: Session) -> None:
    ts = normalize_timestamp(record.get("timestamp") or record.get("ts"))
    _set_session_timestamps(session, ts)
    content = _extract_content(record) or record.get("thinking", "")
    if content:
        session.messages.append(
            MessageEvent(role="thinking", content=str(content), timestamp=ts, raw=record)
        )


def _handle_usage(record: dict[str, Any], session: Session) -> None:
    usage = _extract_usage(record)
    if usage:
        session.tokens = session.tokens + usage


def _handle_role_based(record: dict[str, Any], session: Session) -> None:
    role = str(record.get("role", "")).lower()
    ts = normalize_timestamp(record.get("timestamp") or record.get("ts") or record.get("created_at"))
    _set_session_timestamps(session, ts)
    usage = _extract_usage(record)
    if usage:
        session.tokens = session.tokens + usage

    if role in ("user", "human"):
        content = _extract_content(record)
        if content:
            session.messages.append(
                MessageEvent(role="user", content=content, timestamp=ts, tokens=usage, raw=record)
            )
    elif role in ("assistant", "ai", "model"):
        content_raw = record.get("content", "")
        if isinstance(content_raw, list):
            for block in content_raw:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type", "")
                if btype == "text":
                    text = block.get("text", "").strip()
                    if text:
                        session.messages.append(
                            MessageEvent(role="assistant", content=text, timestamp=ts, tokens=usage, raw=record)
                        )
                elif btype == "thinking":
                    thought = block.get("thinking", block.get("content", "")).strip()
                    if thought:
                        session.messages.append(
                            MessageEvent(role="thinking", content=thought, timestamp=ts, raw=record)
                        )
                elif btype == "tool_use":
                    _register_tool_from_block(block, ts, session, record)
        elif isinstance(content_raw, str) and content_raw.strip():
            session.messages.append(
                MessageEvent(role="assistant", content=content_raw.strip(), timestamp=ts, tokens=usage, raw=record)
            )
    elif role in ("tool", "tool_use"):
        tool_name = record.get("name") or record.get("tool_name") or "unknown"
        tool_input = record.get("input") or {}
        session.tool_invocations.append(str(tool_name))
        session.messages.append(
            MessageEvent(
                role="tool",
                content=f"Tool: {tool_name}",
                timestamp=ts,
                tool_name=str(tool_name),
                tool_input=tool_input if isinstance(tool_input, dict) else {},
                raw=record,
            )
        )


def _handle_metadata(record: dict[str, Any], session: Session) -> None:
    ts = normalize_timestamp(record.get("timestamp") or record.get("created_at") or record.get("ts"))
    if ts and not session.created_at:
        session.created_at = ts
    if not session.session_id or session.session_id == Path(session.file_path).stem:
        sid = record.get("session_id") or record.get("id")
        if sid:
            session.session_id = str(sid)


def _register_tool_from_block(
    block: dict[str, Any], ts: Optional[str], session: Session, raw: dict[str, Any]
) -> None:
    tool_name = block.get("name") or "unknown"
    tool_input = block.get("input") or {}
    session.tool_invocations.append(str(tool_name))
    session.messages.append(
        MessageEvent(
            role="tool",
            content=f"Tool: {tool_name}",
            timestamp=ts,
            tool_name=str(tool_name),
            tool_input=tool_input if isinstance(tool_input, dict) else {},
            raw=raw,
        )
    )


def _extract_content(record: dict[str, Any]) -> str:
    content = record.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(block.get("text") or block.get("content") or "")
        return "\n".join(p for p in parts if p).strip()
    text = record.get("text") or record.get("message") or ""
    return str(text).strip()


def _extract_usage(record: dict[str, Any]) -> Optional[TokenUsage]:
    # Support both standard usage dicts and the concrete "metrics" schema.
    # Use explicit key presence check to avoid dropping {"usage": {}} in favour of later keys.
    # Also check inside a "message" envelope if present.
    search_records = [record]
    if isinstance(record.get("message"), dict):
        search_records.append(record["message"])

    usage_data: dict = {}
    for _rec in search_records:
        for _key in ("usage", "token_usage", "tokens", "metrics"):
            if _key in _rec:
                candidate = _rec[_key]
                if isinstance(candidate, dict):
                    usage_data = candidate
                break
        if usage_data:
            break
    if not usage_data:
        return None

    def _get(*keys: str) -> int:
        for k in keys:
            v = usage_data.get(k)
            if isinstance(v, (int, float)):
                return int(v)
        return 0

    # input_units / output_units / cache_hits / cache_writes  (concrete schema)
    # input_tokens / output_tokens / cache_read_input_tokens  (Anthropic API schema)
    inp = _get("input_tokens", "prompt_tokens", "input", "input_units")
    out = _get("output_tokens", "completion_tokens", "output", "output_units")
    cr = _get("cache_read_input_tokens", "cache_read_tokens", "cache_read", "cache_hits")
    cw = _get("cache_creation_input_tokens", "cache_write_tokens", "cache_write", "cache_writes")

    if inp == 0 and out == 0 and cr == 0 and cw == 0:
        return None
    return TokenUsage(input_tokens=inp, output_tokens=out, cache_read_tokens=cr, cache_write_tokens=cw)


def _set_session_timestamps(session: Session, ts: Optional[str]) -> None:
    if not ts:
        return
    if not session.created_at:
        session.created_at = ts
    session.last_activity = ts


def _finalize_session(session: Session) -> None:
    # Ensure last_activity is set
    if session.messages and not session.last_activity:
        for msg in reversed(session.messages):
            if msg.timestamp:
                session.last_activity = msg.timestamp
                break
    if not session.created_at:
        for msg in session.messages:
            if msg.timestamp:
                session.created_at = msg.timestamp
                break
