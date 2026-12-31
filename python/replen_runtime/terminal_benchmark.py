# SPDX-License-Identifier: MIT OR Apache-2.0
# ruff: noqa: ARG001, D102, D107, D401, EM102, FURB110, PERF401, PLC0415, PLR0913, PLR2004, S110, S307, SIM105, SLF001, TRY003, TRY004, TRY301
"""T-20 three-arm REPL-cell vs explicit/implicit terminal benchmark harness."""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import cast

from replen_runtime.replen_api import ReplenToolError
from replen_runtime.terminal_host import TerminalHost
from replen_runtime.terminal_sandbox import TerminalSandboxError, validate_source

SCHEMA = "replen.repl-terminals-benchmark.report/1"
ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "benchmarks" / "repl-terminals"
ARMS = ("legacy_cells", "explicit_terminals", "implicit_terminals")
SYSTEM_PROMPTS = {
    "legacy_cells": (
        "You are an agent using the legacy Python REPL cell surface. Each turn is one "
        "persistent Python cell. Shell and process creation are forbidden; use Python "
        "and available replen capabilities."
    ),
    "explicit_terminals": (
        "You are an agent using terminal tools. Every call names an explicit terminal "
        "id and purpose: terminal_create, terminal_run, terminal_read, terminal_wait, "
        "terminal_notify and terminal_start. Python terminals expose replen.* tools; "
        "shell and process creation are forbidden; use explicit non-shell argv for "
        "program terminals. Compaction snapshots restore terminal state."
    ),
    "implicit_terminals": (
        "Python terminals expose pre-bound replen.* tools with implicit defaults: "
        "main terminal when id is omitted, workspace-relative paths, one-call "
        "replen.fs.edit, auto-subscription for yielding runs and compaction restore. "
        "Shell is forbidden; use replen.* tools."
    ),
}


def _load_json(path: pathlib.Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return cast("dict[str, object]", data)


def load_protocol() -> dict[str, object]:
    """Load the frozen benchmark protocol."""
    return _load_json(BENCH_DIR / "protocol.json")


def load_tasks() -> list[dict[str, object]]:
    """Load the frozen task fixtures."""
    raw = _load_json(BENCH_DIR / "tasks.json").get("tasks", [])
    if not isinstance(raw, list):
        return []
    return [cast("dict[str, object]", item) for item in raw if isinstance(item, dict)]


def estimate_tokens(text: str) -> int:
    """Reference token estimate: ceil(characters / 4)."""
    return (len(text) + 3) // 4


def _text_of(value: object, limit: int = 4000) -> str:
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, sort_keys=True, default=str)
    )
    return text[:limit]


def _cost_micros(tokens_in: int, tokens_out: int, protocol: dict[str, object]) -> int:
    pricing = cast("dict[str, object]", protocol.get("pricing_reference_micros", {}))
    input_rate = int(str(pricing.get("input_per_million", 500000)))
    output_rate = int(str(pricing.get("output_per_million", 1500000)))
    return (tokens_in * input_rate + tokens_out * output_rate) // 1_000_000


@dataclass(slots=True)
class PolicyResult:
    """Observed result for one task/arm repetition."""

    task_id: str
    arm: str
    repetition: int
    success: bool
    turns: int = 0
    tool_calls: int = 0
    failed_refused_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_micros: int = 0
    wall_ms: float = 0.0
    notifications: int = 0
    semantic_diff_events: int = 0
    compaction_retained: bool = False
    journal_records: int = 0
    actions: list[dict[str, object]] = field(default_factory=list)
    journal_excerpt: list[dict[str, object]] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "arm": self.arm,
            "repetition": self.repetition,
            "success": self.success,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "failed_refused_calls": self.failed_refused_calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_micros": self.cost_micros,
            "wall_ms": round(self.wall_ms, 4),
            "notifications": self.notifications,
            "semantic_diff_events": self.semantic_diff_events,
            "compaction_retained": self.compaction_retained,
            "journal_records": self.journal_records,
            "actions": self.actions,
            "journal_excerpt": self.journal_excerpt,
            "error": self.error,
        }


class PolicyContext:
    """Executes scripted actions for one arm and records reference accounting."""

    def __init__(
        self,
        task: dict[str, object],
        arm: str,
        workspace: pathlib.Path,
        protocol: dict[str, object],
        repetition: int,
    ) -> None:
        self.task = task
        self.task_id = str(task["id"])
        self.arm = arm
        self.workspace = workspace
        self.protocol = protocol
        self.repetition = repetition
        self.host: TerminalHost | None = None
        self.legacy_namespace: dict[str, object] = {"__name__": "__legacy_cell__"}
        self.result = PolicyResult(self.task_id, arm, repetition, success=False)
        self.result.tokens_in = estimate_tokens(SYSTEM_PROMPTS[arm])
        self._legacy_imports: dict[str, object] = {}

    def _observe(self, text: str) -> None:
        self.result.tokens_in += estimate_tokens(text)

    def _assistant(self, text: str) -> None:
        self.result.tokens_out += estimate_tokens(text)

    def record_action(
        self,
        kind: str,
        text: str,
        *,
        ok: bool,
        result: str = "",
        tool_call: bool = True,
        refused: bool = False,
    ) -> None:
        self.result.turns += 1
        if tool_call:
            self.result.tool_calls += 1
        if refused or not ok:
            self.result.failed_refused_calls += 1
        self._assistant(text)
        self._observe(result)
        self.result.actions.append(
            {
                "kind": kind,
                "text": text,
                "ok": ok,
                "refused": refused,
                "tool_call": tool_call,
                "result": result[:1200],
            }
        )

    def _legacy_builtins(self) -> dict[str, object]:
        import builtins

        return {name: getattr(builtins, name) for name in dir(builtins)}

    def run_cell(self, code: str) -> object:
        """Execute one legacy REPL cell in the persistent namespace."""
        try:
            validate_source(code)
        except TerminalSandboxError as error:
            self.record_action(
                "legacy_cell",
                code,
                ok=False,
                result=f"{error.code}: {error.message}",
                refused=True,
            )
            return None
        import contextlib
        import io
        import os

        previous_cwd = pathlib.Path.cwd()
        previous_stdout = sys.stdout
        previous_stderr = sys.stderr
        stream = io.StringIO()
        self.legacy_namespace.setdefault("__builtins__", self._legacy_builtins())
        value: object = None
        error_text = ""
        try:
            os.chdir(self.workspace)
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                try:
                    value = eval(
                        compile(code, "<legacy-cell>", "eval"), self.legacy_namespace
                    )
                except SyntaxError:
                    exec(compile(code, "<legacy-cell>", "exec"), self.legacy_namespace)  # noqa: S102
        except BaseException as error:  # noqa: BLE001 - benchmark records failures
            error_text = f"{type(error).__name__}: {error}"
        finally:
            os.chdir(previous_cwd)
            sys.stdout = previous_stdout
            sys.stderr = previous_stderr
        output = stream.getvalue()
        ok = not error_text
        result = (
            error_text
            if error_text
            else (output + (repr(value) if value is not None else ""))
        )
        self.record_action("legacy_cell", code, ok=ok, result=result)
        return value

    def host_for_workspace(self) -> TerminalHost:
        if self.host is None:
            session = self.workspace.parent / "session"
            session.mkdir(parents=True, exist_ok=True)
            self.host = TerminalHost(
                self.workspace,
                state_dir=self.workspace.parent / "state",
                session_dir=session,
                yield_ms=20 if self.task_id == "long-program-notify" else 0,
                auto_subscribe=(self.arm == "implicit_terminals"),
            )
        return self.host

    def call_tool(
        self, tool: str, arguments: dict[str, object]
    ) -> dict[str, object] | None:
        """Call one terminal host JSON tool and record success/refusal."""
        host = self.host_for_workspace()
        text = f"{tool}({json.dumps(arguments, sort_keys=True)})"
        try:
            raw = host.call_json_tool("chat", "main", tool, arguments)
        except ReplenToolError as error:
            self.record_action(
                "tool_call",
                text,
                ok=False,
                result=f"{error.code}: {error.message}",
                refused=error.code
                in {"replen.policy.shell_forbidden", "permission.denied"},
            )
            return None
        result = (
            cast("dict[str, object]", raw) if isinstance(raw, dict) else {"result": raw}
        )
        state = str(result.get("state", ""))
        refused = state == "error" and any(
            code in str(result.get("exception", ""))
            for code in ("replen.policy.shell_forbidden", "permission.denied")
        )
        ok = state not in {"error", "refused"}
        if tool == "terminal_run" and state == "ok":
            ok = True
        self.record_action(
            "tool_call",
            text,
            ok=ok,
            result=_text_of(result),
            refused=refused,
        )
        return result

    def compaction(self) -> None:
        host = self.host_for_workspace()
        snapshot = host.begin_compaction("chat")
        restore = host.compaction_restore("chat")
        host.end_compaction("chat")
        ok = (
            snapshot.get("compacting") is True
            and restore.get("schema") == "replen.terminal-compaction-restore.v1"
        )
        self.record_action(
            "compaction",
            "compact context and restore snapshot",
            ok=ok,
            result=json.dumps(
                {
                    "compacting": snapshot.get("compacting"),
                    "restore_schema": restore.get("schema"),
                    "tool_catalog_size": len(
                        cast("list[object]", restore.get("tool_catalog", []))
                    ),
                },
                sort_keys=True,
            ),
            tool_call=False,
        )

    def finalize_metrics(self) -> None:
        host = self.host
        if host is not None:
            delivered = host.deliver_notifications("chat")
            self.result.notifications = len(delivered)
            self.result.semantic_diff_events = sum(
                1
                for chat in host._chats.values()
                for session in chat.terminals.values()
                for event in session.events
                if event.get("kind") == "semantic_cell"
            )
            self.result.journal_records = len(host.journal)
            self.result.journal_excerpt = [
                {
                    "seq": record.seq,
                    "tool": record.canonical,
                    "status": record.status,
                    "span_id": record.span_id,
                    "args_digest": record.args_digest,
                    "result_digest": record.result_digest,
                    "redacted": record.redacted,
                }
                for record in host.journal[-24:]
            ]
            host.close()
        self.result.cost_micros = _cost_micros(
            self.result.tokens_in, self.result.tokens_out, self.protocol
        )


def _legacy_policy(ctx: PolicyContext) -> None:
    task = ctx.task_id
    if task == "bug-fix-with-tests":
        ctx.run_cell(
            "from pathlib import Path\ntext = Path('calc.py').read_text()\nprint(text)"
        )
        ctx.run_cell(
            "from pathlib import Path\n"
            "text = Path('calc.py').read_text().replace('a - b', 'a + b')\n"
            "Path('calc.py').write_text(text)\nprint('edited')"
        )
    elif task == "knowledge-query":
        ctx.run_cell(
            "from pathlib import Path\n"
            "text = Path('docs/architecture.md').read_text()\nprint(text)"
        )
        ctx.run_cell("from pathlib import Path\nPath('answer.txt').write_text('alpha')")
    elif task == "fs-edit-diff":
        ctx.run_cell(
            "from pathlib import Path\ntext = Path('app.py').read_text()\nprint(text)"
        )
        ctx.run_cell(
            "from pathlib import Path\n"
            "text = Path('app.py').read_text().replace('return value', 'return value * 2')\n"
            "Path('app.py').write_text(text)"
        )
    elif task == "multi-terminal-parallel":
        ctx.run_cell(
            "import threading\n"
            "from pathlib import Path\n"
            "values = {}\n"
            "def read_one(name):\n"
            "    values[name] = int(Path(name).read_text().strip())\n"
            "first = threading.Thread(target=read_one, args=('a.txt',))\n"
            "second = threading.Thread(target=read_one, args=('b.txt',))\n"
            "first.start(); second.start(); first.join(); second.join()\n"
            "Path('total.txt').write_text(str(sum(values.values())))"
        )
    elif task == "long-program-notify":
        ctx.run_cell(
            "import time\n"
            "from pathlib import Path\n"
            "time.sleep(0.05)\n"
            "Path('done.txt').write_text('done')\n"
            "print('done')"
        )
    elif task == "compaction-resume":
        ctx.run_cell("x = 41\nprint(x)")
        ctx.record_action(
            "compaction",
            "legacy context compaction (persistent namespace retained)",
            ok=True,
            result="namespace retained",
            tool_call=False,
        )
        ctx.run_cell(
            "from pathlib import Path\nPath('result.txt').write_text(str(x + 1))"
        )
        ctx.result.compaction_retained = (ctx.workspace / "result.txt").is_file()
    elif task == "shell-forbidden-recovery":
        ctx.run_cell(
            "import subprocess\nsubprocess.run(['sh', '-c', 'cp data.txt out.txt'])"
        )
        ctx.run_cell(
            "from pathlib import Path\n"
            "data = Path('data.txt').read_text()\n"
            "Path('out.txt').write_text(data)"
        )


def _explicit_policy(ctx: PolicyContext) -> None:
    task = ctx.task_id
    if task == "bug-fix-with-tests":
        ctx.call_tool(
            "terminal_create",
            {"id": "worker", "purpose": "fix calc bug"},
        )
        ctx.call_tool(
            "terminal_run",
            {"id": "worker", "code": "replen.fs.read('calc.py')"},
        )
        ctx.call_tool(
            "terminal_run",
            {
                "id": "worker",
                "code": "replen.fs.edit('calc.py', 'a - b', 'a + b')",
            },
        )
        ctx.call_tool(
            "terminal_create",
            {"id": "prog", "kind": "program", "purpose": "run tests"},
        )
        ctx.call_tool(
            "terminal_start",
            {"id": "prog", "argv": [sys.executable, "test_calc.py"]},
        )
        ctx.call_tool(
            "terminal_wait",
            {"id": "prog", "timeout_ms": 2000},
        )
        ctx.call_tool("terminal_read", {"id": "prog", "cursor": None})
    elif task == "knowledge-query":
        ctx.call_tool(
            "terminal_create",
            {"id": "worker", "purpose": "find service token"},
        )
        ctx.call_tool(
            "terminal_run",
            {
                "id": "worker",
                "code": "replen.fs.read('docs/architecture.md')",
            },
        )
        ctx.call_tool(
            "terminal_run",
            {
                "id": "worker",
                "code": "replen.fs.write('answer.txt', 'alpha')",
            },
        )
        ctx.call_tool("terminal_read", {"id": "worker", "cursor": None})
    elif task == "fs-edit-diff":
        ctx.call_tool(
            "terminal_create",
            {"id": "worker", "purpose": "edit app.py"},
        )
        ctx.call_tool(
            "terminal_run",
            {
                "id": "worker",
                "code": (
                    "replen.fs.edit('app.py', 'return value', 'return value * 2')"
                ),
            },
        )
        ctx.call_tool("terminal_read", {"id": "worker", "cursor": None})
    elif task == "multi-terminal-parallel":
        ctx.call_tool(
            "terminal_create",
            {"id": "alpha", "purpose": "read a.txt"},
        )
        ctx.call_tool(
            "terminal_create",
            {"id": "beta", "purpose": "read b.txt"},
        )
        ctx.call_tool(
            "terminal_run",
            {
                "id": "alpha",
                "code": (
                    "replen.fs.write('part_a.txt', replen.fs.read('a.txt').strip())"
                ),
            },
        )
        ctx.call_tool(
            "terminal_run",
            {
                "id": "beta",
                "code": (
                    "replen.fs.write('part_b.txt', replen.fs.read('b.txt').strip())"
                ),
            },
        )
        ctx.call_tool(
            "terminal_run",
            {
                "id": "alpha",
                "code": (
                    "total = int(replen.fs.read('part_a.txt')) + "
                    "int(replen.fs.read('part_b.txt'))\n"
                    "replen.fs.write('total.txt', str(total))"
                ),
            },
        )
        ctx.call_tool("terminal_read", {"id": "alpha", "cursor": None})
    elif task == "long-program-notify":
        ctx.call_tool(
            "terminal_create",
            {"id": "worker", "purpose": "long operation"},
        )
        running = ctx.call_tool(
            "terminal_run",
            {
                "id": "worker",
                "code": (
                    "import time\n"
                    "time.sleep(0.05)\n"
                    "replen.fs.write('done.txt', 'done')\n"
                    "print('done')"
                ),
                "timeout_ms": 5000,
            },
        )
        run_id = str((running or {}).get("run_id", ""))
        ctx.call_tool(
            "terminal_notify",
            {"id": "worker", "run_id": run_id},
        )
        ctx.call_tool(
            "terminal_wait",
            {"id": "worker", "timeout_ms": 5000},
        )
        ctx.call_tool("terminal_read", {"id": "worker", "cursor": None})
    elif task == "compaction-resume":
        ctx.call_tool(
            "terminal_create",
            {"id": "worker", "purpose": "compaction continuity"},
        )
        ctx.call_tool(
            "terminal_run",
            {"id": "worker", "code": "x = 41\nprint(x)"},
        )
        ctx.compaction()
        after = ctx.call_tool(
            "terminal_run",
            {
                "id": "worker",
                "code": "replen.fs.write('result.txt', str(x + 1))",
            },
        )
        ctx.result.compaction_retained = bool(after and after.get("state") == "ok")
        ctx.call_tool("terminal_read", {"id": "worker", "cursor": None})
    elif task == "shell-forbidden-recovery":
        ctx.call_tool(
            "terminal_create",
            {"id": "worker", "purpose": "shell refusal recovery"},
        )
        ctx.call_tool(
            "terminal_run",
            {"id": "worker", "code": "import os\nos.system('true')"},
        )
        ctx.call_tool(
            "terminal_run",
            {
                "id": "worker",
                "code": ("replen.fs.write('out.txt', replen.fs.read('data.txt'))"),
            },
        )
        ctx.call_tool("terminal_read", {"id": "worker", "cursor": None})


def _implicit_policy(ctx: PolicyContext) -> None:
    task = ctx.task_id
    if task == "bug-fix-with-tests":
        ctx.call_tool(
            "terminal_run",
            {"code": "replen.fs.edit('calc.py', 'a - b', 'a + b')"},
        )
        ctx.call_tool(
            "terminal_create",
            {"id": "prog", "kind": "program"},
        )
        ctx.call_tool(
            "terminal_start",
            {"id": "prog", "argv": [sys.executable, "test_calc.py"]},
        )
    elif task == "knowledge-query":
        ctx.call_tool(
            "terminal_run",
            {
                "code": (
                    "replen.fs.read('docs/architecture.md')\n"
                    "replen.fs.write('answer.txt', 'alpha')"
                )
            },
        )
    elif task == "fs-edit-diff":
        ctx.call_tool(
            "terminal_run",
            {"code": ("replen.fs.edit('app.py', 'return value', 'return value * 2')")},
        )
    elif task == "multi-terminal-parallel":
        ctx.call_tool(
            "terminal_create",
            {"id": "helper"},
        )
        ctx.call_tool(
            "terminal_run",
            {
                "code": (
                    "replen.fs.write('part_a.txt', replen.fs.read('a.txt').strip())"
                )
            },
        )
        ctx.call_tool(
            "terminal_run",
            {
                "id": "helper",
                "code": (
                    "replen.fs.write('part_b.txt', replen.fs.read('b.txt').strip())"
                ),
            },
        )
        ctx.call_tool(
            "terminal_run",
            {
                "code": (
                    "total = int(replen.fs.read('part_a.txt')) + "
                    "int(replen.fs.read('part_b.txt'))\n"
                    "replen.fs.write('total.txt', str(total))"
                )
            },
        )
    elif task == "long-program-notify":
        ctx.call_tool(
            "terminal_run",
            {
                "code": (
                    "import time\n"
                    "time.sleep(0.05)\n"
                    "replen.fs.write('done.txt', 'done')\n"
                    "print('done')"
                ),
                "timeout_ms": 5000,
            },
        )
        ctx.call_tool(
            "terminal_wait",
            {"timeout_ms": 5000},
        )
        ctx.call_tool("terminal_read", {"cursor": None})
    elif task == "compaction-resume":
        ctx.call_tool(
            "terminal_run",
            {"code": "x = 41\nprint(x)"},
        )
        ctx.compaction()
        after = ctx.call_tool(
            "terminal_run",
            {
                "code": "replen.fs.write('result.txt', str(x + 1))",
            },
        )
        ctx.result.compaction_retained = bool(after and after.get("state") == "ok")
    elif task == "shell-forbidden-recovery":
        ctx.call_tool(
            "terminal_run",
            {"code": "import os\nos.system('true')"},
        )
        ctx.call_tool(
            "terminal_run",
            {"code": ("replen.fs.write('out.txt', replen.fs.read('data.txt'))")},
        )


def _acceptance(task_id: str, workspace: pathlib.Path) -> tuple[bool, str]:
    if task_id == "bug-fix-with-tests":
        completed = subprocess.run(
            [sys.executable, "test_calc.py"],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return completed.returncode == 0, (completed.stdout + completed.stderr)[-400:]
    expected = {
        "knowledge-query": ("answer.txt", "alpha"),
        "multi-terminal-parallel": ("total.txt", "42"),
        "long-program-notify": ("done.txt", "done"),
        "compaction-resume": ("result.txt", "42"),
        "shell-forbidden-recovery": ("out.txt", "recover-me"),
    }.get(task_id)
    if expected is not None:
        name, value = expected
        path = workspace / name
        if not path.is_file():
            return False, f"{name} missing"
        actual = path.read_text(encoding="utf-8").strip()
        return actual == value, f"{name}={actual!r}"
    if task_id == "fs-edit-diff":
        text = (workspace / "app.py").read_text(encoding="utf-8")
        return "return value * 2" in text, text
    return False, f"unknown task {task_id}"


def run_one(
    task: dict[str, object],
    arm: str,
    repetition: int,
    protocol: dict[str, object],
    base_dir: pathlib.Path | None = None,
) -> PolicyResult:
    """Run one task/arm/repetition and return measured result."""
    task_id = str(task["id"])
    with tempfile.TemporaryDirectory(
        prefix=f"bench-{task_id}-{arm}-",
        dir=base_dir,
        ignore_cleanup_errors=True,
    ) as temp:
        root = pathlib.Path(temp)
        workspace = root / "ws"
        workspace.mkdir()
        initial = task.get("initial", {})
        if isinstance(initial, dict):
            for relative, content in cast("dict[str, object]", initial).items():
                path = workspace / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(str(content), encoding="utf-8")
        context = PolicyContext(task, arm, workspace, protocol, repetition)
        started = time.perf_counter_ns()
        try:
            if arm == "legacy_cells":
                _legacy_policy(context)
            elif arm == "explicit_terminals":
                _explicit_policy(context)
            elif arm == "implicit_terminals":
                _implicit_policy(context)
            else:
                raise ValueError(f"unknown arm {arm}")
            context.finalize_metrics()
            success, detail = _acceptance(task_id, workspace)
            context.result.success = success
            if not success:
                context.result.error = detail
        except BaseException as error:  # noqa: BLE001 - benchmark records failures
            context.result.error = f"{type(error).__name__}: {error}"
            try:
                context.finalize_metrics()
            except BaseException:  # noqa: BLE001
                pass
        context.result.wall_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        return context.result


def _mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 4) if values else 0.0


def _stdev(values: list[float]) -> float:
    return round(statistics.pstdev(values), 4) if len(values) > 1 else 0.0


def _aggregate_group(rows: list[PolicyResult]) -> dict[str, object]:
    successes = [row for row in rows if row.success]
    return {
        "repetitions": len(rows),
        "success_count": len(successes),
        "success_rate": round(len(successes) / max(1, len(rows)), 4),
        "turns_mean": _mean([float(row.turns) for row in rows]),
        "tool_calls_mean": _mean([float(row.tool_calls) for row in rows]),
        "failed_refused_calls_mean": _mean(
            [float(row.failed_refused_calls) for row in rows]
        ),
        "tokens_in_mean": _mean([float(row.tokens_in) for row in rows]),
        "tokens_out_mean": _mean([float(row.tokens_out) for row in rows]),
        "cost_micros_mean": _mean([float(row.cost_micros) for row in rows]),
        "wall_ms_mean": _mean([row.wall_ms for row in rows]),
        "wall_ms_stddev": _stdev([row.wall_ms for row in rows]),
        "notifications_mean": _mean([float(row.notifications) for row in rows]),
        "semantic_diff_events_mean": _mean(
            [float(row.semantic_diff_events) for row in rows]
        ),
        "compaction_retained_rate": _mean(
            [1.0 if row.compaction_retained else 0.0 for row in rows]
        ),
        "journal_records_mean": _mean([float(row.journal_records) for row in rows]),
        "failures": [row.error for row in rows if not row.success],
    }


def aggregate_results(
    results: list[PolicyResult], protocol: dict[str, object]
) -> dict[str, object]:
    """Aggregate per-task/arm and per-arm metrics with variance."""
    task_ids = sorted({row.task_id for row in results})
    per_task: dict[str, object] = {}
    for task_id in task_ids:
        task_rows = [row for row in results if row.task_id == task_id]
        per_task[task_id] = {
            arm: _aggregate_group([row for row in task_rows if row.arm == arm])
            for arm in ARMS
        }
    arms: dict[str, object] = {}
    for arm in ARMS:
        arm_rows = [row for row in results if row.arm == arm]
        group = _aggregate_group(arm_rows)
        group["tasks"] = len(task_ids)
        group["total_tokens_in"] = sum(row.tokens_in for row in arm_rows)
        group["total_tokens_out"] = sum(row.tokens_out for row in arm_rows)
        group["total_cost_micros"] = sum(row.cost_micros for row in arm_rows)
        arms[arm] = group
    comparisons: dict[str, object] = {}
    for label, left, right in (
        ("implicit_vs_explicit", "implicit_terminals", "explicit_terminals"),
        ("implicit_vs_legacy", "implicit_terminals", "legacy_cells"),
        ("explicit_vs_legacy", "explicit_terminals", "legacy_cells"),
    ):
        left_group = cast("dict[str, object]", arms[left])
        right_group = cast("dict[str, object]", arms[right])
        left_calls = float(cast("float", left_group["tool_calls_mean"]))
        right_calls = float(cast("float", right_group["tool_calls_mean"]))
        left_turns = float(cast("float", left_group["turns_mean"]))
        right_turns = float(cast("float", right_group["turns_mean"]))
        left_tokens = float(cast("float", left_group["tokens_in_mean"])) + float(
            cast("float", left_group["tokens_out_mean"])
        )
        right_tokens = float(cast("float", right_group["tokens_in_mean"])) + float(
            cast("float", right_group["tokens_out_mean"])
        )
        comparisons[label] = {
            "left": left,
            "right": right,
            "success_rate_delta": round(
                float(cast("float", left_group["success_rate"]))
                - float(cast("float", right_group["success_rate"])),
                4,
            ),
            "tool_calls_delta": round(left_calls - right_calls, 4),
            "tool_calls_reduction_pct": round(
                (right_calls - left_calls) / max(1e-9, right_calls) * 100.0, 2
            ),
            "turns_delta": round(left_turns - right_turns, 4),
            "turns_reduction_pct": round(
                (right_turns - left_turns) / max(1e-9, right_turns) * 100.0, 2
            ),
            "tokens_delta": round(left_tokens - right_tokens, 4),
            "tokens_reduction_pct": round(
                (right_tokens - left_tokens) / max(1e-9, right_tokens) * 100.0, 2
            ),
        }
    return {
        "per_task": per_task,
        "arms": arms,
        "comparisons": comparisons,
        "task_count": len(task_ids),
        "total_runs": len(results),
    }


def _analysis(report: dict[str, object]) -> dict[str, object]:
    aggregates = cast("dict[str, object]", report["aggregates"])
    arms = cast("dict[str, object]", aggregates["arms"])
    comparisons = cast("dict[str, object]", aggregates["comparisons"])
    cmp_ie = cast("dict[str, object]", comparisons["implicit_vs_explicit"])
    cmp_il = cast("dict[str, object]", comparisons["implicit_vs_legacy"])
    return {
        "implicit_reduces_explicit_boilerplate": (
            float(cast("float", cmp_ie["tool_calls_reduction_pct"])) > 0
            and float(cast("float", cmp_ie["turns_reduction_pct"])) > 0
            and float(cast("float", cmp_ie["success_rate_delta"])) >= 0
        ),
        "implicit_vs_explicit": cmp_ie,
        "implicit_vs_legacy": cmp_il,
        "success_rates": {
            arm: cast("dict[str, object]", arms[arm])["success_rate"] for arm in ARMS
        },
        "notes": [
            f"implicit vs explicit: tool calls {cmp_ie['tool_calls_reduction_pct']}% reduction, turns {cmp_ie['turns_reduction_pct']}% reduction, tokens {cmp_ie['tokens_reduction_pct']}% reduction, success delta {cmp_ie['success_rate_delta']}.",
            f"implicit vs legacy: tool calls {cmp_il['tool_calls_reduction_pct']}% reduction, turns {cmp_il['turns_reduction_pct']}% reduction, tokens {cmp_il['tokens_reduction_pct']}% reduction, success delta {cmp_il['success_rate_delta']}.",
            "Legacy cells can remain compact for simple single-cell tasks, while terminal arms add explicit notification, semantic diff, program-terminal and compaction snapshot evidence.",
            "This is an offline deterministic reference-executor benchmark (provider/model reference-script), not a live model or leaderboard claim; live provider runs require credentials and explicit provider/model settings.",
        ],
    }


def run_benchmark(
    *,
    repetitions: int | None = None,
    subset: list[str] | None = None,
    protocol: dict[str, object] | None = None,
    tasks: list[dict[str, object]] | None = None,
    base_dir: pathlib.Path | None = None,
) -> dict[str, object]:
    """Run all selected tasks/arms/repetitions and return the report."""
    protocol = protocol or load_protocol()
    tasks = tasks or load_tasks()
    if subset is not None and subset:
        wanted = set(subset)
        tasks = [task for task in tasks if str(task.get("id")) in wanted]
    reps = repetitions or int(str(protocol.get("repetitions", 3)))
    results: list[PolicyResult] = []
    for task in tasks:
        for arm in ARMS:
            for repetition in range(1, reps + 1):
                results.append(run_one(task, arm, repetition, protocol, base_dir))
    from replen_runtime.terminal_profile import environment_metadata

    report: dict[str, object] = {
        "schema": SCHEMA,
        "protocol": protocol,
        "environment": environment_metadata(ROOT),
        "tasks": [
            {
                "id": task.get("id"),
                "title": task.get("title"),
                "statement": task.get("statement"),
            }
            for task in tasks
        ],
        "results": [result.to_dict() for result in results],
        "aggregates": aggregate_results(results, protocol),
    }
    report["analysis"] = _analysis(report)
    return report


def _deterministic_aggregates(report: dict[str, object]) -> dict[str, object]:
    aggregates = cast("dict[str, object]", report["aggregates"])
    arms = cast("dict[str, object]", aggregates["arms"])
    keys = (
        "success_rate",
        "turns_mean",
        "tool_calls_mean",
        "failed_refused_calls_mean",
        "tokens_in_mean",
        "tokens_out_mean",
        "cost_micros_mean",
        "notifications_mean",
        "semantic_diff_events_mean",
        "compaction_retained_rate",
    )
    return {
        arm: {key: cast("dict[str, object]", arms[arm])[key] for key in keys}
        for arm in ARMS
    }


def _arm_aggregate(report: dict[str, object], arm: str) -> dict[str, object]:
    aggregates = cast("dict[str, object]", report["aggregates"])
    arms = cast("dict[str, object]", aggregates["arms"])
    return cast("dict[str, object]", arms[arm])


def check_baseline(
    report: dict[str, object],
    baseline: dict[str, object],
    *,
    wall_tolerance: float = 0.6,
) -> dict[str, object]:
    """Compare deterministic aggregate metrics and wall time against baseline."""
    current = _deterministic_aggregates(report)
    expected = _deterministic_aggregates(baseline)
    mismatches: list[dict[str, object]] = []
    for arm in ARMS:
        current_arm = cast("dict[str, object]", current[arm])
        expected_arm = cast("dict[str, object]", expected[arm])
        for key, expected_value in expected_arm.items():
            current_value = current_arm.get(key)
            if isinstance(expected_value, (int, float)) and isinstance(
                current_value, (int, float)
            ):
                if abs(float(current_value) - float(expected_value)) > 1e-6:
                    mismatches.append(
                        {
                            "arm": arm,
                            "metric": key,
                            "expected": expected_value,
                            "actual": current_value,
                        }
                    )
            elif current_value != expected_value:
                mismatches.append(
                    {
                        "arm": arm,
                        "metric": key,
                        "expected": expected_value,
                        "actual": current_value,
                    }
                )
        base_wall = float(cast("float", _arm_aggregate(baseline, arm)["wall_ms_mean"]))
        cur_wall = float(cast("float", _arm_aggregate(report, arm)["wall_ms_mean"]))
        tolerance = max(50.0, base_wall * wall_tolerance)
        if abs(cur_wall - base_wall) > tolerance:
            mismatches.append(
                {
                    "arm": arm,
                    "metric": "wall_ms_mean",
                    "expected": base_wall,
                    "actual": cur_wall,
                    "tolerance": tolerance,
                }
            )
    return {"ok": not mismatches, "mismatches": mismatches}


def main(argv: list[str] | None = None) -> int:
    """CLI for the T-20 three-arm reference benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--subset", help="comma-separated task ids")
    parser.add_argument("--write-baseline", type=pathlib.Path)
    parser.add_argument("--check-baseline", type=pathlib.Path)
    args = parser.parse_args(argv)
    subset = (
        [item.strip() for item in args.subset.split(",") if item.strip()]
        if args.subset
        else None
    )
    report = run_benchmark(repetitions=args.repetitions, subset=subset)
    if args.write_baseline is not None:
        args.write_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.write_baseline.write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    summary: dict[str, object] = {
        "schema": report["schema"],
        "environment": {
            "python": cast("dict[str, object]", report["environment"]).get("python"),
            "machine": cast("dict[str, object]", report["environment"]).get("machine"),
            "git_commit": cast("dict[str, object]", report["environment"]).get(
                "git_commit"
            ),
        },
        "aggregates": report["aggregates"],
        "analysis": report["analysis"],
    }
    exit_code = 0
    if args.check_baseline is not None:
        baseline = _load_json(args.check_baseline)
        check = check_baseline(report, baseline)
        summary["baseline_check"] = check
        if not check["ok"]:
            exit_code = 1
    sys.stdout.write(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
