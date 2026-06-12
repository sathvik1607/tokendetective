"""Discovers project folders and session JSONL files under a root directory."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SessionFile:
    project_name: str
    file_path: str
    session_id: str
    size_bytes: int
    modified_at: float


@dataclass
class ScanResult:
    root_path: str
    projects: dict[str, list[SessionFile]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def total_sessions(self) -> int:
        return sum(len(files) for files in self.projects.values())

    @property
    def project_names(self) -> list[str]:
        return sorted(self.projects.keys())


def scan_root(root_path: str) -> ScanResult:
    """Walk root_path and collect all .jsonl files grouped by project folder."""
    result = ScanResult(root_path=root_path)
    root = Path(root_path)

    if not root.exists():
        result.errors.append(f"Root path does not exist: {root_path}")
        return result

    if not root.is_dir():
        result.errors.append(f"Root path is not a directory: {root_path}")
        return result

    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        project_name = entry.name
        session_files = _collect_jsonl(entry, project_name)
        if session_files:
            result.projects[project_name] = session_files

    if not result.projects:
        result.errors.append(
            f"No project folders with .jsonl files found under: {root_path}"
        )

    return result


def _collect_jsonl(project_dir: Path, project_name: str) -> list[SessionFile]:
    files: list[SessionFile] = []
    try:
        for entry in sorted(project_dir.rglob("*.jsonl")):
            if not entry.is_file():
                continue
            try:
                stat = entry.stat()
                # Use path relative to project dir to avoid duplicate stems
                # across subdirectories (e.g. subA/session.jsonl vs subB/session.jsonl)
                rel = entry.relative_to(project_dir)
                session_id = str(rel.with_suffix("")).replace("\\", "/")
                files.append(
                    SessionFile(
                        project_name=project_name,
                        file_path=str(entry),
                        session_id=session_id,
                        size_bytes=stat.st_size,
                        modified_at=stat.st_mtime,
                    )
                )
            except OSError:
                pass
    except PermissionError:
        pass
    return files


def format_size(size_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes //= 1024
    return f"{size_bytes:.1f} TB"
