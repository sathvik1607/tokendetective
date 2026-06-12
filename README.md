# AI Conversation Analytics Explorer

A local-first, professional analytics dashboard for exploring AI assistant conversation logs stored as JSONL files.

## Features

### Pages

| Page | What it shows |
|---|---|
| **Overview** | Global KPIs + 8 automated insight cards + category distribution pie |
| **Project Dashboard** | Per-project KPIs, notable sessions (most active / expensive / longest), token timeline, tool breakdown, token distribution |
| **Session Explorer** | Sortable/filterable table of all sessions across all projects |
| **Session Analytics** | 4-tab drill-down per session: Stats / Messages / Thinking / Tools |
| **Conversation Replay** | Full chat-style replay with category badge, per-message word/char/token counts, collapsible thinking and tool blocks |
| **Token Analytics** | Input / output / cache breakdown, timeline, distribution histogram, session rankings |
| **Tool Analytics** | Top tools, usage timeline, per-project breakdown, hour×day activity heatmap, post-tool token analysis |
| **Thinking Analytics** | Thinking block distribution, daily timeline, longest blocks table |
| **Search** | Full-text search across messages, tools, and optionally thinking blocks |
| **Compare** | Side-by-side bar charts across projects (sessions, messages, tokens, tools, thinking blocks) |

### Insight Engine

The Overview page automatically surfaces 8 executive summary cards:
- Most expensive session (by total tokens)
- Most active project (by message count)
- Largest assistant response (by character count)
- Highest tool usage session
- Best cache efficiency (cache-read ratio)
- Longest reasoning (most thinking chars in one session)
- Most common conversation category
- Most common tool globally

### Conversation Classification

Sessions are automatically classified into one of 9 categories by keyword frequency scoring on the first 15 user messages: **Debugging / Coding / Architecture / Research / Planning / Learning / Operations / Analysis / General**.

## Setup

```bash
# Create and activate virtual environment
python -m venv myenv
myenv\Scripts\activate        # Windows
# source myenv/bin/activate   # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## Data Format

Point the app at a **root folder** containing one subfolder per project:

```
root/
  Project_A/
    session_abc.jsonl
    session_def.jsonl
    subdir/
      session_ghi.jsonl
  Project_B/
    session_xyz.jsonl
```

Each `.jsonl` file is one session. Each line is a JSON object (one event per line). Files in nested subdirectories are discovered automatically; the session ID includes the relative path to avoid collisions.

### Supported event schemas

The parser handles both the **Anthropic API schema** (`type` field) and a **concrete/custom schema** (`event_type` field):

```jsonl
{"type":"user","content":"Hello","timestamp":"2024-01-15T10:00:00Z"}
{"type":"assistant","content":[{"type":"text","text":"Hi"},{"type":"thinking","thinking":"..."}],"usage":{"input_tokens":10,"output_tokens":5}}
{"type":"tool_use","name":"Read","input":{"file_path":"/foo.py"},"timestamp":"2024-01-15T10:00:01Z"}
{"event_type":"assistant_message","content":"...","metrics":{"input_units":10,"output_units":5,"cache_hits":100}}
{"role":"user","content":"Follow-up","timestamp":"2024-01-15T10:01:00Z"}
```

Fields the parser recognises (all optional):

| Field | Purpose |
|---|---|
| `type` / `event_type` / `role` | Event classification |
| `content` | String, content-block array, or `message` envelope |
| `timestamp` / `ts` / `created_at` | ISO-8601 or Unix epoch (ms or s) |
| `usage` / `token_usage` / `tokens` / `metrics` | Token counts dict |
| `input_tokens` / `input_units` | Input token count |
| `output_tokens` / `output_units` | Output token count |
| `cache_read_input_tokens` / `cache_hits` | Cache read count |
| `cache_creation_input_tokens` / `cache_writes` | Cache write count |
| `name` / `tool_name` | Tool identifier |
| `input` / `parameters` | Tool input payload |

### Resilience

- Malformed JSON lines are counted and skipped (shown as `parse_errors` per session)
- Missing fields use safe defaults
- Unknown event types are silently ignored
- File read errors are reported inline, not crashed on

## Architecture

```
app.py        Streamlit UI — 10 pages, caching, sidebar routing
scanner.py    Discovers project subfolders and .jsonl files (one level deep for projects)
parser.py     Parses JSONL events into typed Session objects (dual-schema dispatch)
analytics.py  Aggregation, classification, insight engine, search
models.py     Dataclasses: TokenUsage, MessageEvent, Session, Project, SearchResult
utils.py      Timestamp normalization, number/duration formatting helpers
```

## Requirements

- Python 3.10+
- streamlit >= 1.32
- pandas >= 2.0
- plotly >= 5.18
