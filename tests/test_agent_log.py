"""Sequential agent event log."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("agent_log", ROOT / "scripts" / "agent_log.py")
agent_log = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(agent_log)


def payload(task_id: str, status: str, **overrides) -> dict:
    body = {
        "schema": agent_log.SCHEMA,
        "task_id": task_id,
        "status": status,
        "inputs": {"command": "uv run pytest"},
        "outputs": {},
        "rationale": "recorded for the next agent",
        "artifacts": [],
        "blockers": [],
        "depends_on": [],
    }
    body.update(overrides)
    return body


def test_append_then_refuse_a_second_open_task(tmp_path: Path) -> None:
    log = tmp_path / "events.jsonl"
    agent_log.append_event(log, payload("math-checks", "in_progress"), ROOT)
    with pytest.raises(SystemExit, match="another task is open"):
        agent_log.append_event(log, payload("recovery", "in_progress"), ROOT)
    done = payload("math-checks", "done", outputs={"exit_code": 0})
    agent_log.append_event(log, done, ROOT)
    agent_log.append_event(log, payload("recovery", "in_progress", depends_on=["math-checks"]), ROOT)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["task_id"] for line in lines] == ["math-checks", "math-checks", "recovery"]


def test_done_requires_outputs(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="non-empty outputs"):
        agent_log.append_event(tmp_path / "events.jsonl", payload("math-checks", "done"), ROOT)
