#!/usr/bin/env python3
"""Append one handoff to agent/events.jsonl. One open task at a time.

Each line is a uq-pino.agent-task/v1 object. See AGENTS.md. `show` prints the
log. `append` reads one JSON object from stdin and adds a single line.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCHEMA = "uq-pino.agent-task/v1"
STATUSES = {"pending", "in_progress", "blocked", "done", "failed"}
OPEN = {"pending", "in_progress", "blocked"}
TASK_ID = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$")
KEYS = (
    "schema",
    "task_id",
    "status",
    "inputs",
    "outputs",
    "rationale",
    "artifacts",
    "blockers",
    "depends_on",
)
NEXT = {
    None: {"pending", "in_progress"},
    "pending": {"in_progress", "blocked", "failed"},
    "in_progress": {"in_progress", "blocked", "done", "failed"},
    "blocked": {"in_progress", "blocked", "failed"},
    "done": set(),
    "failed": set(),
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_log() -> Path:
    return repo_root() / "agent" / "events.jsonl"


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    events = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number}: invalid JSON") from exc
    return events


def latest_status(events: list[dict]) -> dict[str, str]:
    status = {}
    for event in events:
        status[event["task_id"]] = event["status"]
    return status


def _reject_constant(name: str) -> None:
    raise ValueError(name)


def parse_payload(raw: str) -> dict:
    try:
        payload = json.loads(raw, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(f"stdin is not one JSON object: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit("stdin must be a JSON object")
    return payload


def validate(payload: dict, events: list[dict], root: Path) -> None:
    extra = set(payload) - set(KEYS)
    missing = [key for key in KEYS if key not in payload]
    if extra or missing:
        raise SystemExit(f"payload keys must be {', '.join(KEYS)}")
    if payload["schema"] != SCHEMA:
        raise SystemExit(f"schema must be {SCHEMA}")
    task_id = payload["task_id"]
    if not isinstance(task_id, str) or not TASK_ID.fullmatch(task_id):
        raise SystemExit("task_id must match [a-z0-9]+([._-][a-z0-9]+)*")
    status = payload["status"]
    if status not in STATUSES:
        raise SystemExit(f"status must be one of {', '.join(sorted(STATUSES))}")
    if not isinstance(payload["inputs"], dict) or not isinstance(payload["outputs"], dict):
        raise SystemExit("inputs and outputs must be objects")
    if not isinstance(payload["rationale"], str):
        raise SystemExit("rationale must be a string")
    for key in ("artifacts", "blockers", "depends_on"):
        value = payload[key]
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise SystemExit(f"{key} must be an array of strings")
    if status == "done" and not payload["outputs"]:
        raise SystemExit("done requires non-empty outputs")
    if status == "blocked" and not payload["blockers"]:
        raise SystemExit("blocked requires non-empty blockers")
    if status != "blocked" and payload["blockers"]:
        raise SystemExit("blockers must be empty unless status is blocked")

    known = latest_status(events)
    previous = known.get(task_id)
    if status not in NEXT[previous]:
        raise SystemExit(f"cannot move {task_id} from {previous} to {status}")
    open_tasks = {tid for tid, state in known.items() if state in OPEN}
    if open_tasks - {task_id}:
        raise SystemExit(f"another task is open: {', '.join(sorted(open_tasks))}")
    if task_id in payload["depends_on"]:
        raise SystemExit("depends_on cannot include this task_id")
    for dependency in payload["depends_on"]:
        if known.get(dependency) != "done":
            raise SystemExit(f"depends_on {dependency} is not done")
    for artifact in payload["artifacts"]:
        path = Path(artifact)
        if path.is_absolute() or ".." in path.parts:
            raise SystemExit(f"artifact must be a repo-relative path: {artifact}")
        if not (root / path).exists():
            raise SystemExit(f"artifact does not exist: {artifact}")


def append_event(path: Path, payload: dict, root: Path) -> None:
    events = read_events(path)
    validate(payload, events, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Read or append the agent event log.")
    parser.add_argument("command", choices=("show", "append"))
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()
    path = args.log if args.log is not None else default_log()
    if args.command == "show":
        sys.stdout.write(path.read_text(encoding="utf-8") if path.exists() else "")
        return
    append_event(path, parse_payload(sys.stdin.read()), repo_root())


if __name__ == "__main__":
    main()
