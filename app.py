"""AI Conversation Analytics Explorer — Professional observability platform."""
from __future__ import annotations

import html as _html
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics import (
    CATEGORY_COLORS,
    classify_conversation,
    compare_projects,
    compute_activity_heatmap,
    compute_daily_activity,
    compute_message_rows,
    compute_project_stats,
    compute_session_stats,
    compute_thinking_stats,
    compute_token_distribution,
    compute_token_timeline,
    compute_tool_post_tokens,
    compute_tool_stats,
    generate_insights,
    search_conversations,
    session_to_row,
)
from models import Project, Session
from parser import parse_session
from scanner import ScanResult, scan_root
from utils import (
    format_duration, format_number, format_timestamp, format_tokens,
    truncate, word_count,
)

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Conversation Analytics",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border: 1px solid #313244;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 4px 0;
    }
    .metric-label {
        font-size: 11px;
        color: #a6adc8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 24px;
        font-weight: 700;
        color: #cdd6f4;
    }
    .insight-card {
        border-radius: 10px;
        padding: 14px 16px;
        margin: 4px 0;
        min-height: 90px;
    }
    .insight-label {
        font-size: 10px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #a6adc8;
        margin-bottom: 4px;
    }
    .insight-value {
        font-size: 20px;
        font-weight: 700;
        margin: 4px 0;
    }
    .insight-detail {
        font-size: 11px;
        color: #585b70;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .chat-user {
        background: #1e1e2e;
        border-left: 3px solid #89b4fa;
        padding: 10px 14px;
        border-radius: 6px;
        margin: 6px 0;
    }
    .chat-assistant {
        background: #181825;
        border-left: 3px solid #a6e3a1;
        padding: 10px 14px;
        border-radius: 6px;
        margin: 6px 0;
    }
    .chat-thinking {
        background: #11111b;
        border-left: 3px solid #f9e2af;
        padding: 10px 14px;
        border-radius: 6px;
        margin: 6px 0;
        opacity: 0.9;
    }
    .chat-tool {
        background: #11111b;
        border-left: 3px solid #cba6f7;
        padding: 10px 14px;
        border-radius: 6px;
        margin: 6px 0;
    }
    .role-badge {
        font-size: 10px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 4px;
    }
    .msg-stats {
        font-size: 10px;
        color: #585b70;
        margin-top: 6px;
        padding-top: 4px;
        border-top: 1px solid #313244;
    }
    .ts-small {
        font-size: 10px;
        color: #585b70;
        float: right;
    }
    .section-header {
        font-size: 16px;
        font-weight: 600;
        color: #cdd6f4;
        margin: 16px 0 8px 0;
        padding-bottom: 4px;
        border-bottom: 1px solid #313244;
    }
    .cat-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    div[data-testid="stExpander"] {
        border: 1px solid #313244 !important;
        border-radius: 8px !important;
    }
</style>
""", unsafe_allow_html=True)

_CHART = dict(
    plot_bgcolor="#1e1e2e", paper_bgcolor="#1e1e2e",
    font_color="#cdd6f4", margin=dict(l=0, r=0, t=30, b=0),
)


# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_scan(root_path: str) -> ScanResult:
    return scan_root(root_path)


@st.cache_data(show_spinner=False)
def load_projects(root_path: str) -> list[Project]:
    scan = load_scan(root_path)
    projects: list[Project] = []
    for project_name, session_files in scan.projects.items():
        sessions = [parse_session(sf) for sf in session_files]
        projects.append(Project(name=project_name, root_path=root_path, sessions=sessions))
    return sorted(projects, key=lambda p: p.name)


def get_project(projects: list[Project], name: str) -> Optional[Project]:
    return next((p for p in projects if p.name == name), None)


def get_session(project: Project, session_id: str) -> Optional[Session]:
    return next((s for s in project.sessions if s.session_id == session_id), None)


# ── Sidebar ────────────────────────────────────────────────────────────────────

_PAGES = [
    "Overview", "Project Dashboard", "Session Explorer",
    "Session Analytics", "Conversation Replay",
    "Token Analytics", "Tool Analytics", "Thinking Analytics",
    "Search", "Compare",
]


def render_sidebar(projects: list[Project]) -> tuple[Optional[str], Optional[str], str, str]:
    with st.sidebar:
        st.markdown("## 💬 Analytics Explorer")
        st.markdown("---")

        root_display = st.session_state.get("root_path", "")
        st.caption(f"📁 `{root_display}`")

        st.markdown("---")
        st.markdown("**Filters**")

        project_names = [p.name for p in projects]
        selected_project = st.selectbox(
            "Project", ["All Projects"] + project_names, key="project_filter",
        )
        if selected_project == "All Projects":
            selected_project = None

        st.markdown("---")
        st.markdown("**Navigation**")
        page = st.radio("Page", _PAGES, label_visibility="collapsed")

        search_query = ""
        if page == "Search":
            st.markdown("---")
            search_query = st.text_input(
                "Search query", key="search_input", placeholder="Search messages…"
            )

        selected_session = None
        if selected_project:
            proj = get_project(projects, selected_project)
            if proj and page in ("Conversation Replay", "Session Analytics"):
                st.markdown("---")
                session_options = [s.session_id for s in proj.sessions]
                sel = st.selectbox("Session", ["—"] + session_options, key="session_filter")
                if sel != "—":
                    selected_session = sel

        return selected_project, selected_session, page, search_query


# ── Metric helpers ────────────────────────────────────────────────────────────

def metric_row(items: list[tuple[str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


def insight_cards(insights: list) -> None:
    for i in range(0, len(insights), 4):
        cols = st.columns(4)
        for col, ins in zip(cols, insights[i:i + 4]):
            with col:
                st.markdown(
                    f'<div class="insight-card" style="background:#1e1e2e;border:1px solid #313244;'
                    f'border-left:4px solid {ins.color}">'
                    f'<div class="insight-label">{ins.icon} {_html.escape(ins.title)}</div>'
                    f'<div class="insight-value" style="color:{ins.color}">{_html.escape(ins.value)}</div>'
                    f'<div class="insight-detail">{_html.escape(ins.detail)}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )


def cat_badge(category: str) -> str:
    color = CATEGORY_COLORS.get(category, "#6c7086")
    safe = _html.escape(category)
    return (
        f'<span class="cat-badge" '
        f'style="background:{color}22;color:{color};border:1px solid {color}55">'
        f'{safe}</span>'
    )


# ── Overview ──────────────────────────────────────────────────────────────────

def render_overview(projects: list[Project]) -> None:
    st.markdown("## Overview")

    total_sessions = sum(p.session_count for p in projects)
    total_messages = sum(p.total_messages for p in projects)
    total_tokens = sum(p.total_tokens.grand_total for p in projects)
    total_tools = sum(p.total_tool_invocations for p in projects)
    total_thinking = sum(p.total_thinking_blocks for p in projects)

    metric_row([
        ("Projects", str(len(projects))),
        ("Sessions", format_number(total_sessions)),
        ("Messages", format_number(total_messages)),
        ("Total Tokens", format_tokens(total_tokens)),
        ("Tool Calls", format_number(total_tools)),
        ("Thinking Blocks", format_number(total_thinking)),
    ])

    # Insight engine
    with st.spinner("Generating insights…"):
        insights = generate_insights(projects)
    if insights:
        st.markdown('<div class="section-header">Executive Insights</div>', unsafe_allow_html=True)
        insight_cards(insights)

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        activity = compute_daily_activity(projects)
        if activity:
            st.markdown('<div class="section-header">Daily Activity</div>', unsafe_allow_html=True)
            df_act = pd.DataFrame(activity)
            fig = px.bar(df_act, x="date", y="sessions",
                         color_discrete_sequence=["#89b4fa"],
                         labels={"date": "Date", "sessions": "Sessions"})
            fig.update_layout(**_CHART, height=220)
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        # Category distribution across all projects
        all_sessions = [s for p in projects for s in p.sessions]
        if all_sessions:
            st.markdown('<div class="section-header">Category Distribution</div>', unsafe_allow_html=True)
            cats = [classify_conversation(s) for s in all_sessions]
            from collections import Counter
            cat_counts = Counter(cats)
            df_cat = pd.DataFrame(
                [{"Category": k, "Count": v} for k, v in cat_counts.most_common()],
            )
            colors = [CATEGORY_COLORS.get(c, "#6c7086") for c in df_cat["Category"]]
            fig_cat = px.pie(df_cat, values="Count", names="Category",
                             color_discrete_sequence=colors, hole=0.4)
            fig_cat.update_layout(**_CHART, height=220)
            st.plotly_chart(fig_cat, use_container_width=True)

    # Project comparison
    if len(projects) > 1:
        st.markdown('<div class="section-header">Project Comparison</div>', unsafe_allow_html=True)
        comp = compare_projects(projects)
        df_comp = pd.DataFrame({
            "Project": comp.names,
            "Sessions": comp.session_counts,
            "Messages": comp.message_counts,
            "Tokens": comp.token_counts,
            "Tools": comp.tool_counts,
            "Thinking": comp.thinking_counts,
        })
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

        fig2 = px.bar(df_comp, x="Project", y=["Sessions", "Messages", "Tools"],
                      barmode="group",
                      color_discrete_sequence=["#89b4fa", "#a6e3a1", "#cba6f7"])
        fig2.update_layout(**_CHART, height=280)
        st.plotly_chart(fig2, use_container_width=True)


# ── Project Dashboard ─────────────────────────────────────────────────────────

def render_project_dashboard(project: Project) -> None:
    stats = compute_project_stats(project)
    st.markdown(f"## {project.name}")

    # Row 1 — message counts
    metric_row([
        ("Sessions", format_number(stats.session_count)),
        ("Total Messages", format_number(stats.total_messages)),
        ("User Messages", format_number(stats.user_messages)),
        ("Assistant Messages", format_number(stats.assistant_messages)),
        ("Thinking Blocks", format_number(stats.thinking_blocks)),
        ("Tool Invocations", format_number(stats.tool_invocations)),
    ])

    st.markdown("")
    # Row 2 — token breakdown
    metric_row([
        ("Input Tokens", format_tokens(stats.tokens.input_tokens)),
        ("Output Tokens", format_tokens(stats.tokens.output_tokens)),
        ("Model Tokens", format_tokens(stats.tokens.model_tokens)),
        ("Cache Read", format_tokens(stats.tokens.cache_read_tokens)),
        ("Cache Write", format_tokens(stats.tokens.cache_write_tokens)),
        ("Grand Total", format_tokens(stats.tokens.grand_total)),
    ])

    st.markdown("")
    # Row 3 — averages + dates
    metric_row([
        ("Avg Tokens / Session", f"{stats.avg_tokens_per_session:,.0f}"),
        ("Avg Messages / Session", f"{stats.avg_messages_per_session:.1f}"),
        ("First Activity", format_timestamp(stats.first_activity)),
        ("Last Activity", format_timestamp(stats.last_activity)),
        ("Parse Errors", str(stats.total_parse_errors)),
    ])

    st.markdown("---")

    # Notable sessions row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="section-header">Most Active Session</div>', unsafe_allow_html=True)
        if stats.most_active_session_id:
            st.markdown(f"`{truncate(stats.most_active_session_id, 36)}`")
            st.caption(f"{stats.most_active_session_msgs} messages")
    with col2:
        st.markdown('<div class="section-header">Most Expensive Session</div>', unsafe_allow_html=True)
        if stats.most_expensive_session_id:
            st.markdown(f"`{truncate(stats.most_expensive_session_id, 36)}`")
            st.caption(f"{format_tokens(stats.most_expensive_session_tokens)} tokens")
    with col3:
        st.markdown('<div class="section-header">Longest Session</div>', unsafe_allow_html=True)
        if stats.longest_session_id:
            st.markdown(f"`{truncate(stats.longest_session_id, 36)}`")
            st.caption(format_duration(stats.longest_session_duration))

    st.markdown("")
    col4, col5 = st.columns(2)
    with col4:
        st.markdown('<div class="section-header">Most Used Tool</div>', unsafe_allow_html=True)
        if stats.most_used_tool:
            st.markdown(f"**{_html.escape(stats.most_used_tool)}**")
        else:
            st.caption("No tool usage")
    with col5:
        st.markdown('<div class="section-header">Largest Response</div>', unsafe_allow_html=True)
        if stats.largest_assistant_response_chars > 0:
            st.caption(f"{stats.largest_assistant_response_chars:,} characters")
            with st.expander("Preview"):
                st.text(stats.largest_assistant_response_preview)

    st.markdown("---")

    # Charts
    rows = [session_to_row(s) for s in project.sessions]
    if rows:
        df = pd.DataFrame([{
            "Session": r.session_id[:22],
            "Input": r.input_tokens,
            "Output": r.output_tokens,
            "Cache Read": r.cache_read,
            "Total": r.total_tokens,
            "Messages": r.message_count,
            "Tools": r.tool_count,
        } for r in rows])

        tab1, tab2, tab3 = st.tabs(["Tokens Per Session", "Token Timeline", "Session Distribution"])

        with tab1:
            fig = px.bar(df, x="Session", y=["Input", "Output"],
                         barmode="stack",
                         color_discrete_sequence=["#89b4fa", "#a6e3a1"],
                         title="Token Breakdown Per Session")
            fig.update_layout(**_CHART, height=300)
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            timeline = compute_token_timeline(project)
            if timeline:
                df_t = pd.DataFrame([{
                    "Date": tp.date, "Input": tp.input_tokens,
                    "Output": tp.output_tokens, "Total": tp.total,
                } for tp in timeline])
                fig2 = px.line(df_t, x="Date", y=["Input", "Output", "Total"],
                               markers=True,
                               color_discrete_sequence=["#89b4fa", "#a6e3a1", "#f38ba8"],
                               title="Token Usage Over Time")
                fig2.update_layout(**_CHART, height=300)
                fig2.update_xaxes(type="date", tickformat="%b %d", dtick="D1")
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("No dated sessions for timeline.")

        with tab3:
            dist = compute_token_distribution(project.sessions)
            df_dist = pd.DataFrame(dist)
            fig3 = px.bar(df_dist, x="Range", y="Sessions",
                          color_discrete_sequence=["#cba6f7"],
                          title="Sessions by Token Count")
            fig3.update_layout(**_CHART, height=280)
            st.plotly_chart(fig3, use_container_width=True)


# ── Session Explorer ──────────────────────────────────────────────────────────

def render_session_explorer(projects: list[Project]) -> None:
    st.markdown("## Session Explorer")

    project_names = [p.name for p in projects]
    selected_proj = st.selectbox("Project", ["All Projects"] + project_names, key="se_project_filter")

    col1, col2, col3 = st.columns([2, 2, 2])
    with col1:
        sort_by = st.selectbox("Sort by", ["Newest", "Oldest", "Most Tokens", "Most Messages"])
    with col2:
        min_msgs = st.number_input("Min messages", min_value=0, value=0, step=1)
    with col3:
        filter_text = st.text_input("Filter session ID", placeholder="partial ID…")

    if selected_proj == "All Projects":
        sessions = [s for p in projects for s in p.sessions]
    else:
        proj = next((p for p in projects if p.name == selected_proj), None)
        sessions = proj.sessions if proj else []

    rows = [session_to_row(s) for s in sessions]
    if not rows:
        st.info("No sessions found.")
        return

    df = pd.DataFrame([{
        "Project": r.project,
        "Session ID": r.session_id,
        "_created_raw": r.created_at or "",
        "Created": format_timestamp(r.created_at),
        "Last Active": format_timestamp(r.last_activity),
        "Messages": r.message_count,
        "Tools": r.tool_count,
        "Input Tok": r.input_tokens,
        "Output Tok": r.output_tokens,
        "Total Tokens": r.total_tokens,
        "Errors": r.parse_errors,
    } for r in rows])

    if selected_proj != "All Projects":
        df = df.drop(columns=["Project"])

    if filter_text:
        df = df[df["Session ID"].str.contains(filter_text, case=False, na=False)]
    if min_msgs > 0:
        df = df[df["Messages"] >= min_msgs]

    sort_map = {
        "Newest": ("_created_raw", False),
        "Oldest": ("_created_raw", True),
        "Most Tokens": ("Total Tokens", False),
        "Most Messages": ("Messages", False),
    }
    sort_col, sort_asc = sort_map[sort_by]
    df = df.sort_values(sort_col, ascending=sort_asc).drop(columns=["_created_raw"])

    st.markdown(f"**{len(df)} sessions**")
    st.dataframe(df, use_container_width=True, hide_index=True, height=500)

    metric_row([
        ("Shown Sessions", str(len(df))),
        ("Total Tokens", format_tokens(int(df["Total Tokens"].sum()))),
        ("Avg Tokens", format_tokens(int(df["Total Tokens"].mean()) if len(df) else 0)),
        ("Total Messages", format_number(int(df["Messages"].sum()))),
    ])


# ── Session Analytics ─────────────────────────────────────────────────────────

def render_session_analytics(project: Project, session: Session) -> None:
    stats = compute_session_stats(session)
    category = stats.conversation_category
    cat_color = CATEGORY_COLORS.get(category, "#6c7086")

    st.markdown(
        f"## Session Analytics &nbsp;"
        f'<span class="cat-badge" style="background:{cat_color}22;color:{cat_color};'
        f'border:1px solid {cat_color}55;font-size:13px">{_html.escape(category)}</span>',
        unsafe_allow_html=True,
    )
    st.caption(f"`{session.session_id}` · {project.name}")

    tab_ov, tab_msg, tab_think, tab_tools = st.tabs(
        ["Overview", "Messages", "Thinking", "Tools"]
    )

    # ── Overview tab ──────────────────────────────────────────────────────────
    with tab_ov:
        metric_row([
            ("Start Time", format_timestamp(stats.start_time)),
            ("End Time", format_timestamp(stats.end_time)),
            ("Duration", format_duration(stats.duration_seconds)),
            ("Parse Errors", str(stats.parse_errors)),
        ])
        st.markdown("")
        metric_row([
            ("Total Messages", format_number(stats.message_count)),
            ("User", format_number(stats.user_count)),
            ("Assistant", format_number(stats.assistant_count)),
            ("Thinking", format_number(stats.thinking_count)),
            ("Tool Calls", format_number(stats.tool_count)),
        ])
        st.markdown("")
        metric_row([
            ("Input Tokens", format_tokens(stats.tokens.input_tokens)),
            ("Output Tokens", format_tokens(stats.tokens.output_tokens)),
            ("Model Tokens", format_tokens(stats.tokens.model_tokens)),
            ("Cache Read", format_tokens(stats.tokens.cache_read_tokens)),
            ("Cache Write", format_tokens(stats.tokens.cache_write_tokens)),
            ("Grand Total", format_tokens(stats.tokens.grand_total)),
        ])
        st.markdown("")
        metric_row([
            ("Avg Tok / Message", f"{stats.avg_tokens_per_message:,.0f}"),
            ("Output / Input Ratio", f"{stats.output_input_ratio:.2f}"),
            ("Largest Message", f"{stats.largest_message_chars:,} chars"),
            ("Largest Thinking", f"{stats.largest_thinking_chars:,} chars"),
        ])

        if stats.largest_message_preview:
            with st.expander("Largest Message Preview"):
                st.text(stats.largest_message_preview)
        if stats.largest_thinking_preview:
            with st.expander("Largest Thinking Preview"):
                st.text(stats.largest_thinking_preview)

    # ── Messages tab ──────────────────────────────────────────────────────────
    with tab_msg:
        msg_rows = compute_message_rows(session)
        if not msg_rows:
            st.info("No messages.")
        else:
            df_msg = pd.DataFrame(msg_rows)
            st.markdown('<div class="section-header">All Messages</div>', unsafe_allow_html=True)
            st.dataframe(df_msg, use_container_width=True, hide_index=True, height=320)

            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown('<div class="section-header">Top 20 by Character Count</div>', unsafe_allow_html=True)
                top_chars = df_msg.nlargest(20, "Chars")[
                    ["Index", "Role", "Chars", "Words", "Preview"]
                ]
                st.dataframe(top_chars, use_container_width=True, hide_index=True)

            with col_b:
                st.markdown('<div class="section-header">Top 20 by Output Tokens</div>', unsafe_allow_html=True)
                top_tok = df_msg.nlargest(20, "Output Tok")[
                    ["Index", "Role", "Output Tok", "Input Tok", "Preview"]
                ]
                st.dataframe(top_tok, use_container_width=True, hide_index=True)

    # ── Thinking tab ──────────────────────────────────────────────────────────
    with tab_think:
        think_msgs = session.thinking_messages
        if not think_msgs:
            st.info("No thinking blocks in this session.")
        else:
            metric_row([
                ("Total Blocks", str(len(think_msgs))),
                ("Total Chars", f"{sum(len(m.content) for m in think_msgs):,}"),
                ("Avg Chars", f"{sum(len(m.content) for m in think_msgs) // len(think_msgs):,}"),
                ("Max Chars", f"{max(len(m.content) for m in think_msgs):,}"),
            ])
            st.markdown("")
            for i, m in enumerate(think_msgs):
                chars = len(m.content)
                with st.expander(
                    f"Block {i + 1} — {chars:,} chars · {format_timestamp(m.timestamp, '%H:%M:%S')}",
                    expanded=(i == 0),
                ):
                    safe = _html.escape(m.content[:4000])
                    st.markdown(
                        f'<div class="chat-thinking">'
                        f'<pre style="white-space:pre-wrap;font-size:12px;color:#cdd6f4">{safe}</pre>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    # ── Tools tab ─────────────────────────────────────────────────────────────
    with tab_tools:
        if not stats.tool_breakdown:
            st.info("No tool usage in this session.")
        else:
            metric_row([
                ("Unique Tools", str(len(stats.tools_used))),
                ("Total Calls", str(stats.tool_count)),
            ])
            st.markdown("")
            df_tools = pd.DataFrame(
                [{"Tool": k, "Calls": v} for k, v in
                 sorted(stats.tool_breakdown.items(), key=lambda x: -x[1])]
            )
            col_a, col_b = st.columns(2)
            with col_a:
                fig = px.bar(df_tools, x="Calls", y="Tool", orientation="h",
                             color_discrete_sequence=["#cba6f7"])
                fig.update_layout(**_CHART, height=320,
                                  yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig, use_container_width=True)
            with col_b:
                st.dataframe(df_tools, use_container_width=True, hide_index=True)

            # Full tool message log
            st.markdown('<div class="section-header">Tool Call Log</div>', unsafe_allow_html=True)
            for i, msg in enumerate(session.tool_messages):
                safe_name = _html.escape(msg.tool_name or "unknown")
                with st.expander(f"🔧 {safe_name} #{i + 1} · {format_timestamp(msg.timestamp, '%H:%M:%S')}"):
                    if msg.tool_input:
                        st.json(msg.tool_input)
                    if msg.tool_output:
                        st.code(msg.tool_output[:2000], language=None)


# ── Conversation Replay ───────────────────────────────────────────────────────

def render_conversation_replay(session: Session) -> None:
    category = classify_conversation(session)
    cat_color = CATEGORY_COLORS.get(category, "#6c7086")

    st.markdown(
        f"## Conversation &nbsp;"
        f'<span class="cat-badge" style="background:{cat_color}22;color:{cat_color};'
        f'border:1px solid {cat_color}55">{_html.escape(category)}</span>',
        unsafe_allow_html=True,
    )

    metric_row([
        ("Session", truncate(session.session_id, 30)),
        ("Messages", str(session.message_count)),
        ("Tools", str(session.tool_count)),
        ("Thinking Blocks", str(len(session.thinking_messages))),
        ("Tokens", format_tokens(session.tokens.grand_total)),
        ("Duration", format_duration(session.duration_seconds)),
    ])

    st.markdown("---")

    if not session.messages:
        st.info("No messages in this session.")
        return

    COLLAPSE_THRESHOLD = 2000

    for msg in session.messages:
        ts_html = (
            f'<span class="ts-small">{format_timestamp(msg.timestamp, "%H:%M:%S")}</span>'
            if msg.timestamp else ""
        )
        chars = len(msg.content)
        words = word_count(msg.content)

        if msg.role == "user":
            body = _render_message_body(msg.content, COLLAPSE_THRESHOLD)
            stats_str = f"{words:,} words · {chars:,} chars"
            st.markdown(
                f'<div class="chat-user">'
                f'<div class="role-badge" style="color:#89b4fa">USER {ts_html}</div>'
                f"<div>{body}</div>"
                f'<div class="msg-stats">{stats_str}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        elif msg.role == "assistant":
            body = _render_message_body(msg.content, COLLAPSE_THRESHOLD)
            tok_info = ""
            if msg.tokens and msg.tokens.grand_total > 0:
                tok_info = f" · {format_tokens(msg.tokens.output_tokens)} out tok"
            stats_str = f"{words:,} words · {chars:,} chars{tok_info}"
            st.markdown(
                f'<div class="chat-assistant">'
                f'<div class="role-badge" style="color:#a6e3a1">ASSISTANT {ts_html}</div>'
                f"<div>{body}</div>"
                f'<div class="msg-stats">{stats_str}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        elif msg.role == "thinking":
            safe_thought = _html.escape(msg.content[:4000])
            label = f"🧠 Thinking — {chars:,} chars · {format_timestamp(msg.timestamp, '%H:%M:%S')}"
            with st.expander(label, expanded=False):
                st.markdown(
                    f'<div class="chat-thinking">'
                    f'<pre style="white-space:pre-wrap;font-size:12px;color:#cdd6f4">{safe_thought}</pre>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

        elif msg.role == "tool":
            safe_name = _html.escape(msg.tool_name or "unknown")
            label = f"🔧 {safe_name} · {format_timestamp(msg.timestamp, '%H:%M:%S')}"
            with st.expander(label, expanded=False):
                st.markdown(
                    f'<div class="role-badge" style="color:#cba6f7">TOOL — {safe_name}</div>',
                    unsafe_allow_html=True,
                )
                if msg.tool_input:
                    st.json(msg.tool_input)
                if msg.tool_output:
                    st.markdown("**Output:**")
                    st.code(msg.tool_output[:2000], language=None)


def _render_message_body(content: str, threshold: int = 2000) -> str:
    if len(content) <= threshold:
        return _html.escape(content).replace("\n", "<br>")
    preview = _html.escape(content[:threshold]).replace("\n", "<br>")
    return preview + '<br><span style="color:#585b70;font-size:11px">… (truncated)</span>'


# ── Token Analytics ───────────────────────────────────────────────────────────

def render_token_analytics(project: Project) -> None:
    st.markdown(f"## Token Analytics — {project.name}")

    tokens = project.total_tokens
    metric_row([
        ("Input Tokens", format_tokens(tokens.input_tokens)),
        ("Output Tokens", format_tokens(tokens.output_tokens)),
        ("Model Tokens", format_tokens(tokens.model_tokens)),
        ("Cache Read", format_tokens(tokens.cache_read_tokens)),
        ("Cache Write", format_tokens(tokens.cache_write_tokens)),
        ("Grand Total", format_tokens(tokens.grand_total)),
    ])

    sessions = project.sessions
    avg = safe_ratio(tokens.grand_total, len(sessions))
    token_totals = [s.tokens.grand_total for s in sessions]
    cache_eff = safe_ratio(tokens.cache_read_tokens, max(tokens.grand_total, 1))

    st.markdown("")
    metric_row([
        ("Avg Per Session", format_tokens(int(avg))),
        ("Largest Session", format_tokens(max(token_totals, default=0))),
        ("Smallest Session", format_tokens(min(token_totals, default=0))),
        ("Cache Efficiency", f"{cache_eff:.1%}"),
    ])

    st.markdown("---")

    rows = [session_to_row(s) for s in sessions]
    df = pd.DataFrame([{
        "Session": r.session_id[:24],
        "Input": r.input_tokens,
        "Output": r.output_tokens,
        "Cache Read": r.cache_read,
        "Cache Write": r.cache_write,
        "Model": r.input_tokens + r.output_tokens,
        "Total": r.total_tokens,
        "Out/In": round(safe_ratio(r.output_tokens, max(r.input_tokens, 1)), 2),
        "Cache%": round(safe_ratio(r.cache_read, max(r.total_tokens, 1)) * 100, 1),
    } for r in sorted(rows, key=lambda r: r.total_tokens, reverse=True)])

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["By Session", "Over Time", "Cumulative", "Distribution", "Rankings"]
    )

    with tab1:
        if not df.empty:
            fig = px.bar(df, x="Session", y=["Input", "Output"],
                         barmode="stack",
                         color_discrete_sequence=["#89b4fa", "#a6e3a1"],
                         title="Input + Output Tokens Per Session")
            fig.update_layout(**_CHART, height=340)
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df[["Session", "Input", "Output", "Model", "Cache Read", "Total"]],
                     use_container_width=True, hide_index=True)

    with tab2:
        timeline = compute_token_timeline(project)
        if timeline:
            df_t = pd.DataFrame([{
                "Date": tp.date, "Input": tp.input_tokens,
                "Output": tp.output_tokens, "Total": tp.total,
            } for tp in timeline])
            fig2 = px.line(df_t, x="Date", y=["Input", "Output", "Total"],
                           markers=True,
                           color_discrete_sequence=["#89b4fa", "#a6e3a1", "#f38ba8"],
                           title="Token Usage Over Time")
            fig2.update_layout(**_CHART, height=340)
            fig2.update_xaxes(type="date", tickformat="%b %d", dtick="D1")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No dated sessions for timeline.")

    with tab3:
        if timeline:
            df_t["Cumulative"] = df_t["Total"].cumsum()
            fig3 = px.area(df_t, x="Date", y="Cumulative",
                           color_discrete_sequence=["#cba6f7"],
                           title="Cumulative Token Growth")
            fig3.update_layout(**_CHART, height=340)
            st.plotly_chart(fig3, use_container_width=True)

    with tab4:
        dist = compute_token_distribution(sessions)
        df_dist = pd.DataFrame(dist)
        fig4 = px.bar(df_dist, x="Range", y="Sessions",
                      color_discrete_sequence=["#89b4fa"],
                      title="Session Token Distribution")
        fig4.update_layout(**_CHART, height=320)
        st.plotly_chart(fig4, use_container_width=True)

    with tab5:
        st.markdown("**Session Cost Ranking**")
        st.dataframe(df[["Session", "Total", "Model", "Cache Read", "Out/In", "Cache%"]].head(20),
                     use_container_width=True, hide_index=True)

        st.markdown("**Output / Input Ratio Ranking**")
        st.dataframe(df.nlargest(20, "Out/In")[["Session", "Out/In", "Output", "Input"]],
                     use_container_width=True, hide_index=True)

        st.markdown("**Cache Efficiency Ranking**")
        st.dataframe(df.nlargest(20, "Cache%")[["Session", "Cache%", "Cache Read", "Total"]],
                     use_container_width=True, hide_index=True)


def safe_ratio(num: float, den: float) -> float:
    return num / den if den else 0.0


# ── Tool Analytics ────────────────────────────────────────────────────────────

def render_tool_analytics(projects: list[Project], selected_project: Optional[str]) -> None:
    scope = [p for p in projects if p.name == selected_project] if selected_project else projects
    title_suffix = f" — {selected_project}" if selected_project else " (All Projects)"
    st.markdown(f"## Tool Analytics{title_suffix}")

    tool_stats = compute_tool_stats(scope)
    if not tool_stats.tool_counts:
        st.info("No tool usage found.")
        return

    total_calls = sum(tool_stats.tool_counts.values())
    unique_tools = len(tool_stats.tool_counts)
    top_tool, top_count = tool_stats.tool_counts.most_common(1)[0]

    metric_row([
        ("Total Tool Calls", format_number(total_calls)),
        ("Unique Tools", str(unique_tools)),
        ("Most Used Tool", top_tool),
        ("Top Tool Calls", format_number(top_count)),
    ])

    st.markdown("---")

    top_tools = tool_stats.tool_counts.most_common(20)
    df_tools = pd.DataFrame(top_tools, columns=["Tool", "Count"])

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Top Tools", "Timeline", "By Project", "Activity Heatmap", "Post-Tool Tokens"]
    )

    with tab1:
        col1, col2 = st.columns([3, 2])
        with col1:
            fig = px.bar(df_tools, x="Count", y="Tool", orientation="h",
                         color_discrete_sequence=["#cba6f7"],
                         title="Top 20 Tools by Usage")
            fig.update_layout(**_CHART, height=500,
                              yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig2 = px.pie(df_tools.head(10), values="Count", names="Tool",
                          color_discrete_sequence=px.colors.qualitative.Pastel,
                          hole=0.4, title="Top 10 Distribution")
            fig2.update_layout(**_CHART, height=500)
            st.plotly_chart(fig2, use_container_width=True)
        st.dataframe(df_tools, use_container_width=True, hide_index=True)

    with tab2:
        if tool_stats.tool_timeline:
            df_tl = pd.DataFrame(tool_stats.tool_timeline)
            top_names = [t for t, _ in tool_stats.tool_counts.most_common(8)]
            df_tl_f = df_tl[df_tl["tool"].isin(top_names)]
            if not df_tl_f.empty:
                fig3 = px.line(df_tl_f, x="date", y="count", color="tool",
                               markers=True, title="Top 8 Tools Over Time")
                fig3.update_layout(**_CHART, height=380)
                st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("No timeline data.")

    with tab3:
        if len(scope) > 1:
            proj_data = []
            for pname, counter in tool_stats.tool_by_project.items():
                for tname, cnt in counter.most_common(6):
                    proj_data.append({"Project": pname, "Tool": tname, "Count": cnt})
            if proj_data:
                df_pt = pd.DataFrame(proj_data)
                fig4 = px.bar(df_pt, x="Project", y="Count", color="Tool",
                              barmode="stack",
                              color_discrete_sequence=px.colors.qualitative.Pastel,
                              title="Top Tools Per Project")
                fig4.update_layout(**_CHART, height=360)
                st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("Load multiple projects to see per-project breakdown.")

    with tab4:
        heatmap_data = compute_activity_heatmap(scope)
        df_hm = pd.DataFrame(heatmap_data)
        if df_hm["Sessions"].sum() > 0:
            df_pivot = df_hm.pivot(index="Day", columns="Hour", values="Sessions")
            day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            df_pivot = df_pivot.reindex([d for d in day_order if d in df_pivot.index])
            fig5 = px.imshow(
                df_pivot,
                color_continuous_scale=[[0, "#1e1e2e"], [0.01, "#313244"], [1, "#89b4fa"]],
                aspect="auto",
                title="Session Activity Heatmap (Hour × Day of Week)",
            )
            fig5.update_layout(**_CHART, height=320)
            st.plotly_chart(fig5, use_container_width=True)
        else:
            st.info("Not enough timestamped sessions to build heatmap.")

    with tab5:
        post_tok = compute_tool_post_tokens(scope)
        if post_tok:
            df_pt2 = pd.DataFrame(post_tok)
            st.markdown("**Average output tokens generated after each tool call**")
            st.dataframe(df_pt2, use_container_width=True, hide_index=True)
            fig6 = px.bar(df_pt2.head(15), x="Tool", y="Avg Output Tok",
                          color_discrete_sequence=["#a6e3a1"],
                          title="Avg Output Tokens After Tool Usage")
            fig6.update_layout(**_CHART, height=320)
            st.plotly_chart(fig6, use_container_width=True)
        else:
            st.info("No post-tool token data.")


# ── Thinking Analytics ────────────────────────────────────────────────────────

def render_thinking_analytics(projects: list[Project], selected_project: Optional[str]) -> None:
    scope = [p for p in projects if p.name == selected_project] if selected_project else projects
    title_suffix = f" — {selected_project}" if selected_project else " (All Projects)"
    st.markdown(f"## Thinking Analytics{title_suffix}")

    with st.spinner("Analysing thinking blocks…"):
        ts = compute_thinking_stats(scope)

    if ts["total_blocks"] == 0:
        st.info("No thinking blocks found in the selected scope.")
        return

    metric_row([
        ("Total Blocks", format_number(ts["total_blocks"])),
        ("Total Chars", f"{ts['total_chars']:,}"),
        ("Avg Chars / Block", f"{ts['avg_chars']:,}"),
        ("Max Block", f"{ts['max_chars']:,}"),
        ("Min Block", f"{ts['min_chars']:,}"),
    ])
    st.markdown("")
    metric_row([
        ("Blocks Before Tool", format_number(ts["before_tool_count"])),
        ("Blocks Before Large Response", format_number(ts["before_large_response"])),
    ])

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["Distribution", "Timeline", "Longest Blocks"])

    with tab1:
        df_dist = pd.DataFrame(ts["distribution"])
        fig = px.bar(df_dist, x="Range", y="Count",
                     color_discrete_sequence=["#f9e2af"],
                     title="Thinking Block Size Distribution")
        fig.update_layout(**_CHART, height=320)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        if ts["daily"]:
            df_daily = pd.DataFrame(ts["daily"])
            fig2 = px.bar(df_daily, x="Date", y="Count",
                          color_discrete_sequence=["#f9e2af"],
                          title="Thinking Blocks Per Day")
            fig2.update_layout(**_CHART, height=280)
            st.plotly_chart(fig2, use_container_width=True)

            fig3 = px.line(df_daily, x="Date", y="Avg Chars",
                           markers=True, color_discrete_sequence=["#f38ba8"],
                           title="Average Thinking Size Over Time")
            fig3.update_layout(**_CHART, height=240)
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("No timeline data.")

    with tab3:
        all_think = sorted(
            [(m, s.session_id, p.name)
             for p in scope for s in p.sessions for m in s.thinking_messages],
            key=lambda t: -len(t[0].content),
        )[:20]
        if all_think:
            df_top = pd.DataFrame([{
                "Project": pname,
                "Session": truncate(sid, 28),
                "Chars": len(m.content),
                "Words": word_count(m.content),
                "Preview": truncate(m.content, 120),
            } for m, sid, pname in all_think])
            st.dataframe(df_top, use_container_width=True, hide_index=True)

            st.markdown('<div class="section-header">Longest Block Preview</div>', unsafe_allow_html=True)
            longest_m = all_think[0][0]
            safe = _html.escape(longest_m.content[:3000])
            st.markdown(
                f'<div class="chat-thinking">'
                f'<pre style="white-space:pre-wrap;font-size:12px;color:#cdd6f4">{safe}</pre>'
                f"</div>",
                unsafe_allow_html=True,
            )


# ── Search ────────────────────────────────────────────────────────────────────

def render_search(projects: list[Project], query: str, selected_project: Optional[str]) -> None:
    st.markdown("## Search Conversations")

    scope = [p for p in projects if p.name == selected_project] if selected_project else projects

    col_a, col_b = st.columns([3, 1])
    with col_a:
        if not query:
            st.info("Enter a search query in the sidebar.")
            return
    with col_b:
        include_thinking = st.checkbox("Include Thinking", value=True)

    with st.spinner(f"Searching for '{query}'…"):
        results = search_conversations(scope, query, include_thinking=include_thinking)

    role_colors = {
        "user": "#89b4fa",
        "assistant": "#a6e3a1",
        "thinking": "#f9e2af",
        "tool": "#cba6f7",
    }

    st.markdown(f"**{len(results)} result(s)** for `{_html.escape(query)}`")
    if not results:
        st.warning("No results found.")
        return

    for r in results:
        color = role_colors.get(r.role, "#6c7086")
        with st.expander(
            f"[{r.role.upper()}] {r.project} / {truncate(r.session_id, 24)} · {format_timestamp(r.timestamp)}"
        ):
            st.markdown(
                f'<span style="color:{color};font-weight:700">{r.role.upper()}</span> &nbsp;'
                f'**{_html.escape(r.project)}** / `{_html.escape(r.session_id)}`',
                unsafe_allow_html=True,
            )
            st.markdown(f"> {_html.escape(r.content_preview)}")


# ── Compare ───────────────────────────────────────────────────────────────────

def render_compare(projects: list[Project]) -> None:
    st.markdown("## Project Comparison")

    if len(projects) < 2:
        st.info("Load at least two projects to compare.")
        return

    comp = compare_projects(projects)
    df = pd.DataFrame({
        "Project": comp.names,
        "Sessions": comp.session_counts,
        "Messages": comp.message_counts,
        "Tokens": comp.token_counts,
        "Tools": comp.tool_counts,
        "Thinking": comp.thinking_counts,
    })

    st.dataframe(df, use_container_width=True, hide_index=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Sessions", "Messages", "Tokens", "Tools", "Thinking"])

    def _bar(col: str, color: str, title: str = "") -> None:
        fig = px.bar(df, x="Project", y=col, color_discrete_sequence=[color], title=title)
        fig.update_layout(**_CHART, height=320)
        st.plotly_chart(fig, use_container_width=True)

    with tab1:
        _bar("Sessions", "#89b4fa", "Sessions Per Project")
    with tab2:
        _bar("Messages", "#a6e3a1", "Messages Per Project")
    with tab3:
        _bar("Tokens", "#f38ba8", "Total Tokens Per Project")
    with tab4:
        _bar("Tools", "#cba6f7", "Tool Invocations Per Project")
    with tab5:
        _bar("Thinking", "#f9e2af", "Thinking Blocks Per Project")


# ── Setup screen ──────────────────────────────────────────────────────────────

def render_setup() -> None:
    st.markdown("## AI Conversation Analytics Explorer")
    st.markdown(
        "Enter the path to your conversation data root folder.\n\n"
        "**Expected structure:**\n"
        "```\nroot/\n  Project_A/\n    session_1.jsonl\n  Project_B/\n    ...\n```"
    )
    col1, col2 = st.columns([3, 1])
    with col1:
        path = st.text_input(
            "Root folder path",
            value=st.session_state.get("root_path", ""),
            placeholder="C:\\Users\\you\\conversations or /home/you/conversations",
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        load = st.button("Load", type="primary", use_container_width=True)
    if load and path:
        if not Path(path).exists():
            st.error(f"Path does not exist: {path}")
            return
        st.session_state["root_path"] = path
        st.rerun()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    root_path: Optional[str] = st.session_state.get("root_path")

    if not root_path:
        render_setup()
        return

    with st.spinner("Loading conversation data…"):
        projects = load_projects(root_path)

    scan = load_scan(root_path)
    if scan.errors:
        for err in scan.errors:
            st.warning(err)
        if not projects:
            st.error("No data loaded. Check your folder path and structure.")
            if st.button("Change path"):
                del st.session_state["root_path"]
                st.rerun()
            return

    selected_project, selected_session, page, search_query = render_sidebar(projects)

    active_project: Optional[Project] = None
    if selected_project:
        active_project = get_project(projects, selected_project)

    active_session: Optional[Session] = None
    if active_project and selected_session:
        active_session = get_session(active_project, selected_session)

    # ── Routing ───────────────────────────────────────────────────────────────
    if page == "Overview":
        render_overview(projects)

    elif page == "Project Dashboard":
        if active_project:
            render_project_dashboard(active_project)
        else:
            st.info("Select a project from the Filters dropdown.")

    elif page == "Session Explorer":
        render_session_explorer(projects)

    elif page == "Session Analytics":
        if active_project and active_session:
            render_session_analytics(active_project, active_session)
        elif active_project:
            st.info("Select a session from the sidebar.")
        else:
            st.info("Select a project and session from the sidebar.")

    elif page == "Conversation Replay":
        if active_project and active_session:
            render_conversation_replay(active_session)
        elif active_project:
            st.info("Select a session from the sidebar.")
        else:
            st.info("Select a project and session from the sidebar.")

    elif page == "Token Analytics":
        if active_project:
            render_token_analytics(active_project)
        else:
            st.info("Select a project from the Filters dropdown.")

    elif page == "Tool Analytics":
        render_tool_analytics(projects, selected_project)

    elif page == "Thinking Analytics":
        render_thinking_analytics(projects, selected_project)

    elif page == "Search":
        render_search(projects, search_query, selected_project)

    elif page == "Compare":
        render_compare(projects)

    # Footer
    st.markdown("---")
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("↺ Change data folder"):
            del st.session_state["root_path"]
            st.cache_data.clear()
            st.rerun()


if __name__ == "__main__":
    main()
