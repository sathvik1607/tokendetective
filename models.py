from __future__ import annotations
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

_ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})")


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total(self) -> int:
        """Input + output tokens (primary LLM compute cost)."""
        return self.input_tokens + self.output_tokens

    @property
    def model_tokens(self) -> int:
        """Input + output (model compute cost)."""
        return self.input_tokens + self.output_tokens

    @property
    def cache_tokens(self) -> int:
        """Cache read + cache write."""
        return self.cache_read_tokens + self.cache_write_tokens

    @property
    def grand_total(self) -> int:
        """All token counts including cache read/write."""
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


@dataclass
class MessageEvent:
    role: str                          # "user" | "assistant" | "thinking" | "tool"
    content: str
    timestamp: Optional[str] = None
    tool_name: Optional[str] = None
    tool_input: Optional[dict[str, Any]] = None
    tool_output: Optional[str] = None
    tokens: Optional[TokenUsage] = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Session:
    session_id: str
    project: str
    file_path: str
    messages: list[MessageEvent] = field(default_factory=list)
    tokens: TokenUsage = field(default_factory=TokenUsage)
    tool_invocations: list[str] = field(default_factory=list)
    created_at: Optional[str] = None
    last_activity: Optional[str] = None
    parse_errors: int = 0

    @property
    def message_count(self) -> int:
        return len(self.messages)

    @property
    def tool_count(self) -> int:
        return len(self.tool_invocations)

    @property
    def user_messages(self) -> list[MessageEvent]:
        return [m for m in self.messages if m.role == "user"]

    @property
    def assistant_messages(self) -> list[MessageEvent]:
        return [m for m in self.messages if m.role == "assistant"]

    @property
    def thinking_messages(self) -> list[MessageEvent]:
        return [m for m in self.messages if m.role == "thinking"]

    @property
    def tool_messages(self) -> list[MessageEvent]:
        return [m for m in self.messages if m.role == "tool"]

    @property
    def duration_seconds(self) -> Optional[int]:
        if not self.created_at or not self.last_activity:
            return None
        try:
            def _parse(ts: str) -> Optional[datetime]:
                m = _ISO_RE.search(ts)
                if not m:
                    return None
                return datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S")
            t0 = _parse(self.created_at)
            t1 = _parse(self.last_activity)
            if t0 and t1 and t1 >= t0:
                return int((t1 - t0).total_seconds())
        except Exception:
            pass
        return None


@dataclass
class Project:
    name: str
    root_path: str
    sessions: list[Session] = field(default_factory=list)

    @property
    def session_count(self) -> int:
        return len(self.sessions)

    @property
    def total_messages(self) -> int:
        return sum(s.message_count for s in self.sessions)

    @property
    def total_tokens(self) -> TokenUsage:
        result = TokenUsage()
        for s in self.sessions:
            result = result + s.tokens
        return result

    @property
    def total_tool_invocations(self) -> int:
        return sum(s.tool_count for s in self.sessions)

    @property
    def total_thinking_blocks(self) -> int:
        return sum(len(s.thinking_messages) for s in self.sessions)

    @property
    def first_activity(self) -> Optional[str]:
        dates = [s.created_at for s in self.sessions if s.created_at]
        return min(dates) if dates else None

    @property
    def last_activity(self) -> Optional[str]:
        dates = [s.last_activity or s.created_at for s in self.sessions if s.created_at]
        return max(dates) if dates else None


@dataclass
class SearchResult:
    project: str
    session_id: str
    file_path: str
    role: str
    content_preview: str
    timestamp: Optional[str]
    message_index: int
