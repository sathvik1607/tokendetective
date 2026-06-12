"""Aggregate and compute analytics from parsed sessions and projects."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

from models import Project, SearchResult, Session, TokenUsage
from utils import (
    safe_ratio, timestamp_to_date, timestamp_to_hour, timestamp_to_weekday,
    truncate, word_count,
)


# ── Conversation classification ───────────────────────────────────────────────

_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "Debugging":    ["bug", "error", "fix", "traceback", "debug", "exception", "crash",
                     "issue", "not working", "stack trace", "undefined", "broken", "fail"],
    "Coding":       ["implement", "write", "function", "class", "method", "algorithm",
                     "refactor", "snippet", "variable", "loop", "import", "module", "code"],
    "Architecture": ["design", "architecture", "system", "pattern", "structure", "schema",
                     "microservice", "monolith", "database", "service", "scalab", "api design"],
    "Research":     ["explain", "what is", "how does", "why", "compare", "difference",
                     "overview", "summarize", "concept", "theory", "research"],
    "Planning":     ["plan", "roadmap", "strategy", "priority", "timeline", "milestone",
                     "sprint", "todo", "next steps", "schedule", "estimate"],
    "Learning":     ["tutorial", "example", "teach", "beginner", "how to", "step by step",
                     "guide", "walk me through", "learn", "understand"],
    "Operations":   ["deploy", "production", "server", "infrastructure", "config", "setup",
                     "install", "ci", "cd", "docker", "kubernetes", "pipeline", "environment"],
    "Analysis":     ["analyze", "review", "audit", "check", "test", "validate", "measure",
                     "performance", "metrics", "benchmark", "profil"],
}

CATEGORY_COLORS: dict[str, str] = {
    "Debugging":    "#f38ba8",
    "Coding":       "#89b4fa",
    "Architecture": "#cba6f7",
    "Research":     "#f9e2af",
    "Planning":     "#a6e3a1",
    "Learning":     "#94e2d5",
    "Operations":   "#fab387",
    "Analysis":     "#b4befe",
    "General":      "#6c7086",
}


def classify_conversation(session: Session) -> str:
    user_text = " ".join(m.content.lower() for m in session.user_messages[:15])
    text = user_text or " ".join(m.content.lower() for m in session.assistant_messages[:5])
    if not text.strip():
        return "General"
    scores: dict[str, int] = {}
    for category, keywords in _CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        if score > 0:
            scores[category] = score
    return max(scores, key=lambda k: scores[k]) if scores else "General"


# ── Project-level analytics ───────────────────────────────────────────────────

@dataclass
class ProjectStats:
    name: str
    session_count: int
    total_messages: int
    user_messages: int
    assistant_messages: int
    thinking_blocks: int
    tool_invocations: int
    tokens: TokenUsage
    avg_tokens_per_session: float
    avg_messages_per_session: float
    first_activity: Optional[str]
    last_activity: Optional[str]
    largest_session_tokens: int
    smallest_session_tokens: int
    total_parse_errors: int
    most_active_session_id: Optional[str]
    most_active_session_msgs: int
    most_expensive_session_id: Optional[str]
    most_expensive_session_tokens: int
    longest_session_id: Optional[str]
    longest_session_duration: Optional[int]
    most_used_tool: Optional[str]
    largest_assistant_response_chars: int
    largest_assistant_response_preview: str
    largest_thinking_chars: int
    largest_thinking_preview: str


def compute_project_stats(project: Project) -> ProjectStats:
    sessions = project.sessions
    n = len(sessions)
    tokens = project.total_tokens
    user_msgs = sum(len(s.user_messages) for s in sessions)
    asst_msgs = sum(len(s.assistant_messages) for s in sessions)
    thinking_blocks = sum(len(s.thinking_messages) for s in sessions)
    token_totals = [s.tokens.grand_total for s in sessions if s.tokens.grand_total > 0]

    most_active_s = max(sessions, key=lambda s: s.message_count, default=None)
    most_expensive_s = max(sessions, key=lambda s: s.tokens.grand_total, default=None)
    sessions_with_dur = [s for s in sessions if s.duration_seconds is not None]
    longest_s = max(sessions_with_dur, key=lambda s: s.duration_seconds or 0, default=None)

    tool_counter: Counter = Counter()
    for s in sessions:
        tool_counter.update(s.tool_invocations)
    most_used_tool = tool_counter.most_common(1)[0][0] if tool_counter else None

    largest_asst_chars = 0
    largest_asst_preview = ""
    largest_think_chars = 0
    largest_think_preview = ""
    for s in sessions:
        for m in s.assistant_messages:
            if len(m.content) > largest_asst_chars:
                largest_asst_chars = len(m.content)
                largest_asst_preview = m.content[:200]
        for m in s.thinking_messages:
            if len(m.content) > largest_think_chars:
                largest_think_chars = len(m.content)
                largest_think_preview = m.content[:200]

    return ProjectStats(
        name=project.name,
        session_count=n,
        total_messages=project.total_messages,
        user_messages=user_msgs,
        assistant_messages=asst_msgs,
        thinking_blocks=thinking_blocks,
        tool_invocations=project.total_tool_invocations,
        tokens=tokens,
        avg_tokens_per_session=safe_ratio(tokens.grand_total, n),
        avg_messages_per_session=safe_ratio(project.total_messages, n),
        first_activity=project.first_activity,
        last_activity=project.last_activity,
        largest_session_tokens=max(token_totals, default=0),
        smallest_session_tokens=min(token_totals, default=0),
        total_parse_errors=sum(s.parse_errors for s in sessions),
        most_active_session_id=most_active_s.session_id if most_active_s else None,
        most_active_session_msgs=most_active_s.message_count if most_active_s else 0,
        most_expensive_session_id=most_expensive_s.session_id if most_expensive_s else None,
        most_expensive_session_tokens=most_expensive_s.tokens.grand_total if most_expensive_s else 0,
        longest_session_id=longest_s.session_id if longest_s else None,
        longest_session_duration=longest_s.duration_seconds if longest_s else None,
        most_used_tool=most_used_tool,
        largest_assistant_response_chars=largest_asst_chars,
        largest_assistant_response_preview=largest_asst_preview,
        largest_thinking_chars=largest_think_chars,
        largest_thinking_preview=largest_think_preview,
    )


# ── Session-level analytics ───────────────────────────────────────────────────

@dataclass
class SessionRow:
    session_id: str
    project: str
    created_at: Optional[str]
    last_activity: Optional[str]
    message_count: int
    tool_count: int
    input_tokens: int
    output_tokens: int
    cache_read: int
    cache_write: int
    total_tokens: int
    parse_errors: int


def session_to_row(session: Session) -> SessionRow:
    return SessionRow(
        session_id=session.session_id,
        project=session.project,
        created_at=session.created_at,
        last_activity=session.last_activity,
        message_count=session.message_count,
        tool_count=session.tool_count,
        input_tokens=session.tokens.input_tokens,
        output_tokens=session.tokens.output_tokens,
        cache_read=session.tokens.cache_read_tokens,
        cache_write=session.tokens.cache_write_tokens,
        total_tokens=session.tokens.grand_total,
        parse_errors=session.parse_errors,
    )


@dataclass
class SessionStats:
    session_id: str
    project: str
    start_time: Optional[str]
    end_time: Optional[str]
    duration_seconds: Optional[int]
    message_count: int
    user_count: int
    assistant_count: int
    thinking_count: int
    tool_count: int
    tokens: TokenUsage
    avg_tokens_per_message: float
    output_input_ratio: float
    largest_message_chars: int
    largest_message_preview: str
    largest_thinking_chars: int
    largest_thinking_preview: str
    tools_used: list[str]
    tool_breakdown: dict[str, int]
    conversation_category: str
    parse_errors: int


def compute_session_stats(session: Session) -> SessionStats:
    user_msgs = session.user_messages
    asst_msgs = session.assistant_messages
    think_msgs = session.thinking_messages
    tool_msgs = session.tool_messages

    largest_msg_chars = 0
    largest_msg_preview = ""
    for m in asst_msgs + user_msgs:
        if len(m.content) > largest_msg_chars:
            largest_msg_chars = len(m.content)
            largest_msg_preview = m.content[:200]

    largest_think_chars = 0
    largest_think_preview = ""
    for m in think_msgs:
        if len(m.content) > largest_think_chars:
            largest_think_chars = len(m.content)
            largest_think_preview = m.content[:200]

    tool_counter: Counter = Counter(session.tool_invocations)

    msgs_with_tokens = [m for m in session.messages if m.tokens and m.tokens.grand_total > 0]
    total_msg_tokens = sum(m.tokens.grand_total for m in msgs_with_tokens)
    avg_tokens = safe_ratio(total_msg_tokens, len(msgs_with_tokens))
    if avg_tokens == 0:
        avg_tokens = safe_ratio(session.tokens.grand_total, max(session.message_count, 1))

    return SessionStats(
        session_id=session.session_id,
        project=session.project,
        start_time=session.created_at,
        end_time=session.last_activity,
        duration_seconds=session.duration_seconds,
        message_count=session.message_count,
        user_count=len(user_msgs),
        assistant_count=len(asst_msgs),
        thinking_count=len(think_msgs),
        tool_count=len(tool_msgs),
        tokens=session.tokens,
        avg_tokens_per_message=avg_tokens,
        output_input_ratio=safe_ratio(
            session.tokens.output_tokens, max(session.tokens.input_tokens, 1)
        ),
        largest_message_chars=largest_msg_chars,
        largest_message_preview=largest_msg_preview,
        largest_thinking_chars=largest_think_chars,
        largest_thinking_preview=largest_think_preview,
        tools_used=list(tool_counter.keys()),
        tool_breakdown=dict(tool_counter),
        conversation_category=classify_conversation(session),
        parse_errors=session.parse_errors,
    )


# ── Message analytics ─────────────────────────────────────────────────────────

def compute_message_rows(session: Session) -> list[dict]:
    """Per-message analytics as a list of dicts (for DataFrame)."""
    rows = []
    for idx, msg in enumerate(session.messages):
        chars = len(msg.content)
        words = word_count(msg.content)
        inp = msg.tokens.input_tokens if msg.tokens else 0
        out = msg.tokens.output_tokens if msg.tokens else 0
        rows.append({
            "Index": idx,
            "Role": msg.role,
            "Chars": chars,
            "Words": words,
            "Input Tok": inp,
            "Output Tok": out,
            "Tool": msg.tool_name or "",
            "Preview": truncate(msg.content, 100),
        })
    return rows


# ── Thinking analytics ────────────────────────────────────────────────────────

def compute_thinking_stats(projects: list[Project]) -> dict:
    """Aggregate thinking block statistics across projects."""
    all_chars: list[int] = []
    by_date: dict[str, list[int]] = defaultdict(list)
    before_tool_count = 0
    before_large_resp = 0
    LARGE_RESP_THRESHOLD = 1000

    for project in projects:
        for session in project.sessions:
            msgs = session.messages
            for i, msg in enumerate(msgs):
                if msg.role != "thinking":
                    continue
                chars = len(msg.content)
                all_chars.append(chars)
                date = timestamp_to_date(msg.timestamp or session.created_at)
                if date:
                    by_date[date].append(chars)
                for j in range(i + 1, min(i + 4, len(msgs))):
                    if msgs[j].role == "tool":
                        before_tool_count += 1
                        break
                    if msgs[j].role == "assistant" and len(msgs[j].content) >= LARGE_RESP_THRESHOLD:
                        before_large_resp += 1
                        break
                    if msgs[j].role == "thinking":
                        continue
                    break

    if not all_chars:
        return {
            "total_blocks": 0, "total_chars": 0, "avg_chars": 0,
            "max_chars": 0, "min_chars": 0, "longest_preview": "",
            "before_tool_count": 0, "before_large_response": 0,
            "daily": [], "distribution": [],
        }

    buckets = [
        ((0, 500), "<500"),
        ((500, 1000), "500–1K"),
        ((1000, 2000), "1K–2K"),
        ((2000, 5000), "2K–5K"),
        ((5000, 10000), "5K–10K"),
        ((10000, float("inf")), ">10K"),
    ]
    distribution = [
        {"Range": label, "Count": sum(1 for c in all_chars if lo <= c < hi)}
        for (lo, hi), label in buckets
    ]

    daily = sorted([
        {"Date": date, "Count": len(chars), "Avg Chars": int(sum(chars) / len(chars))}
        for date, chars in by_date.items()
    ], key=lambda d: d["Date"])

    all_thinking_msgs = [
        m for p in projects for s in p.sessions for m in s.thinking_messages
    ]
    longest_msg = max(all_thinking_msgs, key=lambda m: len(m.content), default=None)
    longest_preview = truncate(longest_msg.content, 300) if longest_msg else ""

    return {
        "total_blocks": len(all_chars),
        "total_chars": sum(all_chars),
        "avg_chars": int(sum(all_chars) / len(all_chars)),
        "max_chars": max(all_chars),
        "min_chars": min(all_chars),
        "longest_preview": longest_preview,
        "before_tool_count": before_tool_count,
        "before_large_response": before_large_resp,
        "daily": daily,
        "distribution": distribution,
    }


# ── Insight engine ────────────────────────────────────────────────────────────

@dataclass
class Insight:
    icon: str
    title: str
    value: str
    detail: str
    color: str


def _fmt(n: int) -> str:
    if n < 1_000:
        return str(n)
    if n < 1_000_000:
        return f"{n / 1_000:.1f}K"
    return f"{n / 1_000_000:.1f}M"


def generate_insights(projects: list[Project]) -> list[Insight]:
    insights: list[Insight] = []
    all_sessions = [(s, p.name) for p in projects for s in p.sessions]
    if not all_sessions:
        return insights

    # Most expensive session
    most_exp_s, most_exp_p = max(all_sessions, key=lambda sp: sp[0].tokens.grand_total)
    insights.append(Insight(
        icon="💰", title="Most Expensive Session",
        value=_fmt(most_exp_s.tokens.grand_total) + " tokens",
        detail=f"{most_exp_p} / {truncate(most_exp_s.session_id, 28)}",
        color="#f38ba8",
    ))

    # Most active project
    if projects:
        most_active_proj = max(projects, key=lambda p: p.total_messages)
        insights.append(Insight(
            icon="🔥", title="Most Active Project",
            value=most_active_proj.name,
            detail=f"{_fmt(most_active_proj.total_messages)} messages · {most_active_proj.session_count} sessions",
            color="#f9e2af",
        ))

    # Largest assistant response
    largest_chars, largest_detail = 0, ""
    for s, pname in all_sessions:
        for m in s.assistant_messages:
            if len(m.content) > largest_chars:
                largest_chars = len(m.content)
                largest_detail = f"{pname} / {truncate(s.session_id, 24)}"
    if largest_chars > 0:
        insights.append(Insight(
            icon="📝", title="Largest Response",
            value=f"{largest_chars:,} chars",
            detail=largest_detail, color="#a6e3a1",
        ))

    # Highest tool usage session
    most_tools_s, most_tools_p = max(all_sessions, key=lambda sp: sp[0].tool_count)
    if most_tools_s.tool_count > 0:
        insights.append(Insight(
            icon="🔧", title="Highest Tool Usage",
            value=f"{most_tools_s.tool_count} calls",
            detail=f"{most_tools_p} / {truncate(most_tools_s.session_id, 24)}",
            color="#cba6f7",
        ))

    # Best cache efficiency (cache_read / grand_total)
    best_eff, best_eff_proj = 0.0, ""
    for p in projects:
        tok = p.total_tokens
        if tok.grand_total > 0:
            eff = tok.cache_read_tokens / tok.grand_total
            if eff > best_eff:
                best_eff, best_eff_proj = eff, p.name
    if best_eff > 0:
        insights.append(Insight(
            icon="⚡", title="Best Cache Efficiency",
            value=f"{best_eff:.1%}",
            detail=f"{best_eff_proj} — cache read ratio",
            color="#89b4fa",
        ))

    # Longest reasoning (most total thinking chars)
    most_think_chars, most_think_detail = 0, ""
    for s, pname in all_sessions:
        total_think = sum(len(m.content) for m in s.thinking_messages)
        if total_think > most_think_chars:
            most_think_chars = total_think
            most_think_detail = f"{pname} / {truncate(s.session_id, 24)}"
    if most_think_chars > 0:
        insights.append(Insight(
            icon="🧠", title="Longest Reasoning",
            value=f"{most_think_chars:,} chars",
            detail=most_think_detail, color="#f9e2af",
        ))

    # Most common category
    categories = [classify_conversation(s) for s, _ in all_sessions]
    if categories:
        cat_counter: Counter = Counter(categories)
        top_cat, top_count = cat_counter.most_common(1)[0]
        insights.append(Insight(
            icon="📊", title="Most Common Category",
            value=top_cat,
            detail=f"{top_count} of {len(categories)} sessions",
            color=CATEGORY_COLORS.get(top_cat, "#6c7086"),
        ))

    # Most common tool
    all_tools: Counter = Counter()
    for p in projects:
        for s in p.sessions:
            all_tools.update(s.tool_invocations)
    if all_tools:
        top_tool, top_tool_count = all_tools.most_common(1)[0]
        insights.append(Insight(
            icon="🔨", title="Most Common Tool",
            value=top_tool,
            detail=f"Used {_fmt(top_tool_count)} times globally",
            color="#cba6f7",
        ))

    return insights


# ── Tool analytics ────────────────────────────────────────────────────────────

@dataclass
class ToolStats:
    tool_counts: Counter
    tool_by_session: dict[str, Counter]
    tool_by_project: dict[str, Counter]
    tool_timeline: list[dict]


def compute_tool_stats(projects: list[Project]) -> ToolStats:
    global_counter: Counter = Counter()
    by_project: dict[str, Counter] = defaultdict(Counter)
    by_session: dict[str, Counter] = defaultdict(Counter)
    timeline_data: dict[str, Counter] = defaultdict(Counter)

    for project in projects:
        for session in project.sessions:
            session_key = f"{project.name}/{session.session_id}"
            for msg in session.messages:
                if msg.role == "tool" and msg.tool_name:
                    name = msg.tool_name
                    global_counter[name] += 1
                    by_project[project.name][name] += 1
                    by_session[session_key][name] += 1
                    date = timestamp_to_date(msg.timestamp)
                    if date:
                        timeline_data[date][name] += 1

    timeline: list[dict] = []
    for date in sorted(timeline_data.keys()):
        for tool, count in timeline_data[date].items():
            timeline.append({"date": date, "tool": tool, "count": count})

    return ToolStats(
        tool_counts=global_counter,
        tool_by_session=dict(by_session),
        tool_by_project=dict(by_project),
        tool_timeline=timeline,
    )


def compute_tool_post_tokens(projects: list[Project]) -> list[dict]:
    """For each tool, compute avg output tokens of the next assistant message."""
    tool_data: dict[str, list[int]] = defaultdict(list)
    for project in projects:
        for session in project.sessions:
            msgs = session.messages
            for i, msg in enumerate(msgs):
                if msg.role != "tool" or not msg.tool_name:
                    continue
                for j in range(i + 1, min(i + 5, len(msgs))):
                    if msgs[j].role == "assistant":
                        out_tok = msgs[j].tokens.output_tokens if msgs[j].tokens else 0
                        if out_tok > 0:
                            tool_data[msg.tool_name].append(out_tok)
                        break
                    if msgs[j].role not in ("tool", "thinking"):
                        break
    rows = []
    for tool, vals in sorted(tool_data.items(), key=lambda kv: -sum(kv[1]) // max(len(kv[1]), 1)):
        avg = int(sum(vals) / len(vals))
        rows.append({"Tool": tool, "Avg Output Tok": avg, "Max Output Tok": max(vals), "Samples": len(vals)})
    return rows


def compute_activity_heatmap(projects: list[Project]) -> list[dict]:
    """Hour-of-day × day-of-week session count heatmap."""
    counts: dict[tuple[str, int], int] = defaultdict(int)
    for project in projects:
        for session in project.sessions:
            weekday = timestamp_to_weekday(session.created_at)
            hour = timestamp_to_hour(session.created_at)
            if weekday and hour is not None:
                counts[(weekday, hour)] += 1
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    return [
        {"Day": day, "Hour": hour, "Sessions": counts.get((day, hour), 0)}
        for day in days
        for hour in range(24)
    ]


# ── Token analytics ───────────────────────────────────────────────────────────

@dataclass
class TokenTimelinePoint:
    date: str
    input_tokens: int
    output_tokens: int
    cache_read: int
    cache_write: int
    total: int


def compute_token_timeline(project: Project) -> list[TokenTimelinePoint]:
    daily: dict[str, TokenUsage] = defaultdict(TokenUsage)
    for session in project.sessions:
        date = timestamp_to_date(session.created_at)
        if date:
            daily[date] = daily[date] + session.tokens
    return [
        TokenTimelinePoint(
            date=d,
            input_tokens=t.input_tokens,
            output_tokens=t.output_tokens,
            cache_read=t.cache_read_tokens,
            cache_write=t.cache_write_tokens,
            total=t.grand_total,
        )
        for d, t in sorted(daily.items())
    ]


def compute_token_distribution(sessions: list[Session]) -> list[dict]:
    """Bucket sessions by total token count for a distribution chart."""
    buckets = [
        (0, 1_000, "<1K"),
        (1_000, 5_000, "1K–5K"),
        (5_000, 10_000, "5K–10K"),
        (10_000, 50_000, "10K–50K"),
        (50_000, 100_000, "50K–100K"),
        (100_000, float("inf"), ">100K"),
    ]
    counts: dict[str, int] = {label: 0 for _, _, label in buckets}
    for s in sessions:
        t = s.tokens.grand_total
        for lo, hi, label in buckets:
            if lo <= t < hi:
                counts[label] += 1
                break
    return [{"Range": label, "Sessions": count} for label, count in counts.items()]


# ── Activity timeline ─────────────────────────────────────────────────────────

def compute_daily_activity(projects: list[Project]) -> list[dict]:
    daily: dict[str, dict] = defaultdict(lambda: {"sessions": 0, "messages": 0, "tokens": 0})
    for project in projects:
        for session in project.sessions:
            date = timestamp_to_date(session.created_at)
            if date:
                daily[date]["sessions"] += 1
                daily[date]["messages"] += session.message_count
                daily[date]["tokens"] += session.tokens.grand_total
    return [{"date": d, **v} for d, v in sorted(daily.items())]


# ── Search ────────────────────────────────────────────────────────────────────

def search_conversations(
    projects: list[Project],
    query: str,
    max_results: int = 200,
    include_thinking: bool = True,
) -> list[SearchResult]:
    if not query or not query.strip():
        return []
    q = query.strip().lower()
    results: list[SearchResult] = []
    search_roles = {"user", "assistant", "tool"}
    if include_thinking:
        search_roles.add("thinking")

    for project in projects:
        for session in project.sessions:
            for idx, msg in enumerate(session.messages):
                if msg.role not in search_roles:
                    continue
                text = msg.content.lower()
                if msg.tool_name:
                    text += " " + msg.tool_name.lower()
                if q in text:
                    results.append(SearchResult(
                        project=project.name,
                        session_id=session.session_id,
                        file_path=session.file_path,
                        role=msg.role,
                        content_preview=truncate(msg.content, 300),
                        timestamp=msg.timestamp,
                        message_index=idx,
                    ))
                if len(results) >= max_results:
                    return results
    return results


# ── Project comparison ────────────────────────────────────────────────────────

@dataclass
class ProjectComparison:
    names: list[str]
    session_counts: list[int]
    message_counts: list[int]
    token_counts: list[int]
    tool_counts: list[int]
    thinking_counts: list[int]


def compare_projects(projects: list[Project]) -> ProjectComparison:
    return ProjectComparison(
        names=[p.name for p in projects],
        session_counts=[p.session_count for p in projects],
        message_counts=[p.total_messages for p in projects],
        token_counts=[p.total_tokens.grand_total for p in projects],
        tool_counts=[p.total_tool_invocations for p in projects],
        thinking_counts=[p.total_thinking_blocks for p in projects],
    )
