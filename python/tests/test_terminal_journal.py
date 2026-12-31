# SPDX-License-Identifier: MIT OR Apache-2.0
"""T-11 journal contract, crash recovery, exact/fork replay and live reexecution."""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import cast

import pytest
from replen_runtime.journal import (
    JournalSchemaError,
    canonical_json,
    validate_journal_dict,
    validate_journal_records,
)
from replen_runtime.replen_api import ReplenToolError
from replen_runtime.terminal_host import TerminalHost

ROOT = pathlib.Path(__file__).resolve().parents[2]


def as_int(value: object) -> int:
    """Assert one integer and return it typed."""
    assert isinstance(value, int)
    assert not isinstance(value, bool)
    return value


def as_dict(value: object) -> dict[str, object]:
    """Assert one JSON object and return it typed."""
    assert isinstance(value, dict)
    return cast("dict[str, object]", value)


def as_list(value: object) -> list[object]:
    """Assert one JSON array and return it typed."""
    assert isinstance(value, list)
    return cast("list[object]", value)


def wait_for_file(path: pathlib.Path, timeout: float = 5.0) -> None:
    """Wait until a subprocess fixture file exists."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.01)
    raise AssertionError(f"{path} was not written")


def source_records(host: TerminalHost, chat: str) -> list[dict[str, object]]:
    """Return original-generation journal records for one chat."""
    return [
        record.to_dict()
        for record in host.journal
        if record.chat_session_id == chat and record.replay_mode == "none"
    ]


def outcome_by_span(host: TerminalHost, span_id: str) -> dict[str, object]:
    """Return the outcome record for one action span."""
    matches = [
        record.to_dict()
        for record in host.journal
        if record.kind == "outcome" and record.span_id == span_id
    ]
    assert matches, f"no outcome for {span_id}"
    return matches[-1]


def test_journal_contract_intent_outcome_causal_artifacts_and_secret_absence(  # noqa: PLR0915
    tmp_path: pathlib.Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state = tmp_path / "state"
    secret = "canary-journal-secret-98765"  # noqa: S105
    host = TerminalHost(ws, state_dir=state, secrets=[secret], yield_ms=0)
    created = as_dict(
        host.call_json_tool(
            "chat",
            "main",
            "terminal_create",
            {"id": "worker", "purpose": "worker " + secret},
            host_call_id="host-create-1",
        )
    )
    assert created["id"] == "worker"
    code = "replen.fs.write('note.txt', 'hello world')\nprint('x' * 20000)\n21 * 2"
    run = as_dict(
        host.call_json_tool(
            "chat",
            "main",
            "terminal_run",
            {"id": "worker", "code": code},
            host_call_id="host-run-1",
        )
    )
    assert run["state"] == "ok", run
    assert run["last_expression"] == "42"
    assert run["artifacts"], "long stdout must produce an artifact"
    records = host.journal_records("chat")
    validate_journal_records(records)
    by_seq = {str(as_dict(item)["seq"]): as_dict(item) for item in records}
    intents = [item for item in records if as_dict(item).get("kind") == "intent"]
    outcomes = [item for item in records if as_dict(item).get("kind") == "outcome"]
    artifacts = [item for item in records if as_dict(item).get("kind") == "artifact"]
    assert intents
    assert outcomes
    assert artifacts
    intent_spans = {str(as_dict(item)["span_id"]) for item in intents}
    outcome_spans = {str(as_dict(item)["span_id"]) for item in outcomes}
    assert intent_spans == outcome_spans
    for intent in intents:
        intent_dict = as_dict(intent)
        assert str(intent_dict["tool"]).startswith("replen.")
        assert intent_dict["request_id"]
        parent = intent_dict.get("parent_seq")
        if parent is not None:
            assert as_int(parent) < as_int(intent_dict["seq"])
            assert str(as_int(parent)) in by_seq
    for outcome in outcomes:
        outcome_dict = as_dict(outcome)
        parent = outcome_dict.get("parent_seq")
        assert parent is not None
        intent = by_seq[str(as_int(parent))]
        assert as_dict(intent)["span_id"] == outcome_dict["span_id"]
        assert outcome_dict["status"] != "pending"
    run_intent = next(
        as_dict(item)
        for item in intents
        if as_dict(item)["tool"] == "replen.terminal.run"
    )
    run_outcome = next(
        as_dict(item)
        for item in outcomes
        if as_dict(item)["tool"] == "replen.terminal.run"
    )
    assert run_intent["layer"] == 2
    assert run_outcome["layer"] == 2
    assert run_intent["args_redacted"] == {"id": "worker", "code": code}
    assert str(run_intent["workspace_snapshot"]).startswith("ws-")
    for key in (
        "terminal_digest",
        "env_digest",
        "image_digest",
        "package_digest",
    ):
        assert len(str(run_intent[key])) == 64
    assert run_intent["host_call_id"] == "host-run-1"
    assert run_intent["request_id"] == "host-run-1"
    assert run_outcome["output_digest"]
    assert run_outcome["transcript"]
    assert run_outcome["artifacts"]
    fs_intent = next(
        as_dict(item) for item in intents if as_dict(item)["tool"] == "replen.fs.write"
    )
    assert fs_intent["layer"] == 3
    assert fs_intent["parent_seq"] == run_intent["seq"]
    artifact_records = [as_dict(item) for item in artifacts]
    assert all(item["layer"] == 4 for item in artifact_records)
    artifact_digests = {
        str(as_dict(artifact)["sha256"])
        for artifact in as_list(run_outcome["artifacts"])
    }
    recorded_artifact_digests = {
        str(as_dict(as_list(artifact["artifacts"])[0])["sha256"])
        for artifact in artifact_records
        if artifact["tool"] == "replen.terminal.run"
    }
    assert artifact_digests <= recorded_artifact_digests
    for artifact in artifact_records:
        assert len(str(artifact["output_digest"])) == 64
        assert artifact["parent_seq"] is not None
        assert str(as_int(artifact["parent_seq"])) in by_seq
    # Secret values never reach journal, snapshot, state, artifacts or snapshots.
    journal_json = json.dumps(host.journal_records(), sort_keys=True)
    snapshot_json = json.dumps(host.snapshot("chat"), sort_keys=True)
    assert secret not in journal_json
    assert secret not in snapshot_json
    assert any(record.secret_refs for record in host.journal)
    assert any(record.policy_decision == "redact" for record in host.journal)
    for path in sorted(state.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            assert secret.encode("utf-8") not in data, path
    # Invalid schema is rejected both standalone and on registry load.
    valid = copy.deepcopy(records[0])
    invalid_cases: list[dict[str, object]] = []
    missing = copy.deepcopy(valid)
    del missing["actor"]
    invalid_cases.append(missing)
    unexpected = copy.deepcopy(valid)
    unexpected["unexpected"] = True
    invalid_cases.append(unexpected)
    bad_digest = copy.deepcopy(valid)
    bad_digest["args_digest"] = "not-a-digest"
    invalid_cases.append(bad_digest)
    bad_tool = copy.deepcopy(valid)
    bad_tool["tool"] = "tools.bad"
    invalid_cases.append(bad_tool)
    bad_layer = copy.deepcopy(valid)
    bad_layer["layer"] = 9
    invalid_cases.append(bad_layer)
    for invalid in invalid_cases:
        with pytest.raises(JournalSchemaError):
            validate_journal_dict(invalid)
    host.close()
    state_file = state / "terminal-registry.json"
    persisted = json.loads(state_file.read_text(encoding="utf-8"))
    persisted_journal = as_list(persisted["journal"])
    first = as_dict(persisted_journal[0])
    first["unexpected"] = "field"
    persisted["journal"] = [first, *persisted_journal[1:]]
    state_file.write_text(json.dumps(persisted), encoding="utf-8")
    with pytest.raises(ReplenToolError) as invalid_load:
        TerminalHost(ws, state_dir=state)
    assert invalid_load.value.code == "journal.invalid_schema"


def test_crash_recovery_between_intent_and_outcome_marks_interrupted_no_rerun(  # noqa: PLR0915
    tmp_path: pathlib.Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state = tmp_path / "state"
    script = tmp_path / "crash_daemon.py"
    script.write_text(
        "import pathlib, sys, threading\n"
        "from replen_runtime.terminal_host import TerminalHost\n"
        "ws = pathlib.Path(sys.argv[1])\n"
        "state = pathlib.Path(sys.argv[2])\n"
        "ready = pathlib.Path(sys.argv[3])\n"
        "host = TerminalHost(ws, state_dir=state, yield_ms=20)\n"
        "host.call_json_tool('chat', 'main', 'terminal_create', {'id': 'worker'})\n"
        "result = host.call_json_tool(\n"
        "    'chat', 'main', 'terminal_run',\n"
        "    {\n"
        "        'id': 'worker',\n"
        "        'code': (\n"
        "            \"print('started', flush=True)\\n\"\n"
        "            \"replen.fs.write('marker.txt', 'ran')\\n\"\n"
        '            "while True:\\n"\n'
        '            "    pass"\n'
        "        ),\n"
        "        'timeout_ms': 60000,\n"
        "    },\n"
        ")\n"
        "assert result['state'] == 'running', result\n"
        "ready.write_text('ready', encoding='utf-8')\n"
        "threading.Event().wait()\n",
        encoding="utf-8",
    )
    ready = tmp_path / "ready.txt"
    env = os.environ.copy()
    python_path = str(ROOT / "python")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        python_path if existing is None else python_path + os.pathsep + existing
    )
    proc = subprocess.Popen(
        [sys.executable, str(script), str(ws), str(state), str(ready)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        wait_for_file(ready)
        wait_for_file(ws / "marker.txt")
        # Wait until the durable intent is present without a final outcome.
        state_file = state / "terminal-registry.json"
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if state_file.is_file():
                persisted = as_dict(json.loads(state_file.read_text(encoding="utf-8")))
                journal = [as_dict(item) for item in as_list(persisted["journal"])]
                if any(item.get("kind") == "intent" for item in journal):
                    break
            time.sleep(0.01)
        proc.kill()
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()
    assert (ws / "marker.txt").read_text(encoding="utf-8") == "ran"
    reloaded = TerminalHost(ws, state_dir=state, yield_ms=0)
    recovered = reloaded.journal_records("chat")
    validate_journal_records(recovered)
    intents = [item for item in recovered if as_dict(item).get("kind") == "intent"]
    outcomes = [item for item in recovered if as_dict(item).get("kind") == "outcome"]
    run_intent = next(
        as_dict(item)
        for item in intents
        if as_dict(item)["tool"] == "replen.terminal.run"
    )
    run_outcomes = [
        as_dict(item)
        for item in outcomes
        if as_dict(item)["span_id"] == run_intent["span_id"]
    ]
    assert len(run_outcomes) == 1
    assert run_outcomes[0]["status"] in {"interrupted", "unknown"}
    assert run_outcomes[0]["recovered"] is True
    assert run_outcomes[0]["parent_seq"] == run_intent["seq"]
    # Recovery never re-executes the pending action.
    assert (ws / "marker.txt").read_text(encoding="utf-8") == "ran"
    worker = reloaded._chats["chat"].terminals["worker"]
    assert worker.state == "interrupted"
    assert worker.interrupt_reason == "daemon_restart"
    assert worker.events
    transcript = reloaded.call_json_tool(
        "chat", "main", "terminal_read", {"id": "worker", "cursor": None}
    )
    assert "started" in str(as_dict(transcript)["text"])
    # New work is allowed in a fresh terminal id.
    reloaded.call_json_tool("chat", "main", "terminal_create", {"id": "fresh"})
    fresh_run = as_dict(
        reloaded.call_json_tool(
            "chat",
            "main",
            "terminal_run",
            {"id": "fresh", "code": "print('new work')"},
        )
    )
    assert fresh_run["state"] == "ok"
    assert fresh_run["stdout_text"] == "new work\n"
    reloaded.close()


def test_exact_review_and_recorded_fork_do_not_execute_or_mutate(  # noqa: PLR0915
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state = tmp_path / "state"
    (ws / "data.txt").write_text("original\n", encoding="utf-8")
    host = TerminalHost(ws, state_dir=state, yield_ms=0)
    host.call_json_tool("chat", "main", "terminal_create", {"id": "worker"})
    code = (
        "edit = replen.fs.edit('data.txt', 'original', 'changed')\n"
        "print('edited', edit['path'])\n"
        "raise ValueError('boom')\n"
    )
    run = as_dict(
        host.call_json_tool(
            "chat", "main", "terminal_run", {"id": "worker", "code": code}
        )
    )
    assert run["state"] == "error"
    assert "ValueError: boom" in str(run["exception"])
    assert (ws / "data.txt").read_text(encoding="utf-8") == "changed\n"
    original_events = copy.deepcopy(host._chats["chat"].terminals["worker"].events)
    original_journal = canonical_json(source_records(host, "chat"))
    original_workspace = (ws / "data.txt").read_bytes()

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("replay must not execute tools")

    monkeypatch.setattr(host, "dispatch", forbidden)
    monkeypatch.setattr(host, "_call_terminal", forbidden)
    monkeypatch.setattr(host, "_call_fs", forbidden)
    review = host.review_replay("chat")
    assert review["mode"] == "exact_recorded"
    assert review["diverged"] is False
    assert review["read_only"] is False
    assert as_int(review["action_count"]) >= 3
    # Transcript and model-visible results reconstruct byte-for-byte.
    assert json.dumps(review["transcript"], sort_keys=True) == json.dumps(
        original_events, sort_keys=True
    )
    outcomes = [
        record.to_dict()
        for record in host.journal
        if record.chat_session_id == "chat"
        and record.kind == "outcome"
        and record.replay_mode == "none"
    ]
    review_results = {
        str(as_dict(item)["action_id"]): as_dict(item)["result"]
        for item in as_list(review["results"])
    }
    for outcome in outcomes:
        if outcome["status"] == "ok":
            assert review_results[str(outcome["span_id"])] == outcome["result_redacted"]
    assert any(
        "ValueError: boom" in str(as_dict(item)["result"])
        for item in as_list(review["errors"])
    )
    assert any(
        as_dict(item)["tool"] == "replen.fs.edit"
        and as_dict(item)["path"] == "data.txt"
        for item in as_list(review["diffs"])
    )
    assert canonical_json(source_records(host, "chat")) == original_journal
    assert (ws / "data.txt").read_bytes() == original_workspace

    fork = host.fork_recorded_replay("chat", "fork")
    assert fork["original_journal_unchanged"] is True
    assert fork["diverged"] is False
    terminal_map = as_dict(fork["terminal_map"])
    assert terminal_map["worker"] != "worker"
    assert terminal_map["main"] != "main"
    assert canonical_json(source_records(host, "chat")) == original_journal
    fork_snapshot = as_dict(host.snapshot("fork"))
    fork_ids = {str(as_dict(row)["id"]) for row in as_list(fork_snapshot["terminals"])}
    assert {str(value) for value in terminal_map.values()} <= fork_ids
    fork_records = [
        record.to_dict() for record in host.journal if record.chat_session_id == "fork"
    ]
    validate_journal_records(
        [
            record.to_dict()
            for record in host.journal
            if record.replay_mode != "none" or record.chat_session_id == "chat"
        ]
    )
    assert all(
        record["replay_mode"] == "fork_replay"
        and record["fork_of_chat_session_id"] == "chat"
        and record["diverged"] is False
        for record in fork_records
    )
    actions = [as_dict(item) for item in as_list(fork["actions"])]
    edit_action = next(item for item in actions if item["tool"] == "replen.fs.edit")
    original_response = copy.deepcopy(edit_action["response"])
    # Change the live workspace after recording; fixed replay response must not.
    (ws / "data.txt").write_text("mutated later\n", encoding="utf-8")
    fixed = host.replay_recorded_tool(
        "fork", "fork", str(edit_action["source_action_id"])
    )
    assert fixed["fixed"] is True
    assert fixed["tool"] == "replen.fs.edit"
    assert fixed["response"] == original_response
    assert (ws / "data.txt").read_text(encoding="utf-8") == "mutated later\n"
    assert canonical_json(source_records(host, "chat")) == original_journal
    with pytest.raises(ReplenToolError) as mismatch:
        host.replay_recorded_tool(
            "fork",
            "fork",
            str(edit_action["source_action_id"]),
            {"path": "other.txt", "old": "a", "new": "b", "count": 1},
        )
    assert mismatch.value.code == "journal.replay_mismatch"
    host.close()


def test_live_reexecution_matches_controlled_and_reports_divergence_with_action_ids(  # noqa: PLR0915
    tmp_path: pathlib.Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state = tmp_path / "state"
    host = TerminalHost(ws, state_dir=state, yield_ms=0)
    host.call_json_tool("chat", "main", "terminal_create", {"id": "worker"})
    controlled = as_dict(
        host.call_json_tool(
            "chat",
            "main",
            "terminal_run",
            {
                "id": "worker",
                "code": (
                    "replen.fs.write('stable.txt', 'stable')\n"
                    "print('controlled')\n"
                    "6 * 7"
                ),
            },
        )
    )
    assert controlled["state"] == "ok"
    nondeterministic = as_dict(
        host.call_json_tool(
            "chat",
            "main",
            "terminal_run",
            {
                "id": "worker",
                "code": "import time\nprint(time.time_ns())",
            },
        )
    )
    assert nondeterministic["state"] == "ok"
    original_workspace = (ws / "stable.txt").read_bytes()
    original_journal = canonical_json(source_records(host, "chat"))
    time_outcome = next(
        record.to_dict()
        for record in host.journal
        if record.kind == "outcome"
        and record.canonical == "replen.terminal.run"
        and record.result_redacted == nondeterministic
    )
    report = host.live_reexecution("chat", "live")
    assert report["mode"] == "live_reexecution"
    assert report["diverged"] is True
    assert report["original_journal_unchanged"] is True
    assert as_int(report["matched_count"]) >= 2
    assert report["diverged_count"] == 1
    action_ids = [str(item) for item in as_list(report["action_ids"])]
    assert str(time_outcome["span_id"]) in action_ids
    divergences = [as_dict(item) for item in as_list(report["divergences"])]
    assert len(divergences) == 1
    divergence = divergences[0]
    assert divergence["action_id"] == time_outcome["span_id"]
    assert divergence["tool"] == "replen.terminal.run"
    assert divergence["reason"] == "output_hash_mismatch"
    assert divergence["recorded_output_digest"] != divergence["replayed_output_digest"]
    recorded_result = as_dict(divergence["recorded_result"])
    replayed_result = as_dict(divergence["replayed_result"])
    assert recorded_result["stdout_text"] != replayed_result["stdout_text"]
    assert report["recorded_generation"] == [host._generation]
    assert report["current_generation"] == host._generation
    assert str(report["workspace_snapshot"]).startswith("ws-")
    assert (ws / "stable.txt").read_bytes() == original_workspace
    assert canonical_json(source_records(host, "chat")) == original_journal
    validate_journal_records(
        [
            record.to_dict()
            for record in host.journal
            if record.chat_session_id == "chat" or record.replay_mode != "none"
        ]
    )
    # Controlled-only chat reports zero divergence and matching hashes.
    (tmp_path / "controlled_ws").mkdir(exist_ok=True)
    controlled_host = TerminalHost(
        tmp_path / "controlled_ws",
        state_dir=tmp_path / "controlled_state",
        yield_ms=0,
    )
    controlled_host.call_json_tool(
        "chat", "main", "terminal_run", {"code": "print('same')\n2 + 2"}
    )
    matched = controlled_host.live_reexecution("chat", "controlled_live")
    assert matched["diverged"] is False
    assert matched["diverged_count"] == 0
    assert as_int(matched["matched_count"]) >= 1
    assert matched["divergences"] == []
    controlled_host.close()
    # Missing or changed recorded generation is explicit, never silent.
    (tmp_path / "missing_ws").mkdir(exist_ok=True)
    missing_host = TerminalHost(tmp_path / "missing_ws", yield_ms=0)
    missing_host.call_json_tool("chat", "main", "terminal_run", {"code": "print('x')"})
    outcome_index = next(
        index
        for index, record in enumerate(missing_host._journal)
        if record.kind == "outcome" and record.canonical == "replen.terminal.run"
    )
    outcome = missing_host._journal[outcome_index]
    missing_host._journal[outcome_index] = dataclasses.replace(outcome, generation="")
    with pytest.raises(ReplenToolError) as missing_generation:
        missing_host.live_reexecution("chat", "missing_live")
    assert missing_generation.value.code == "journal.missing_generation"
    missing_host._journal[outcome_index] = dataclasses.replace(
        outcome, generation="gen-old"
    )
    changed = missing_host.live_reexecution("chat", "changed_live")
    assert changed["diverged"] is True
    changed_divergences = [as_dict(item) for item in as_list(changed["divergences"])]
    assert changed_divergences
    assert changed_divergences[0]["reason"] == "generation_mismatch"
    assert changed_divergences[0]["action_id"] == outcome.span_id
    missing_host.close()
    host.close()
