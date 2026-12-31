"""Fixtures for the runtime tests: one child process, one directory, one cleanup."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from driver import RuntimeProcess, fixture_dir, remove_fixture

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def isolate_runtime_environment() -> Iterator[None]:
    """Restore process environment variables tests may mutate directly."""
    import os

    names = (
        "REPLEN_REPL_TOOLS",
        "REPLEN_BUNDLED_TOOLS",
        "REPLEN_HOME",
        "REPLEN_SESSION_DIR",
        "REPLEN_AUDIT_LOG",
        "REPLEN_GUARDRAILS",
    )
    saved = {name: os.environ.get(name) for name in names}
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _make_tracked(original: object, instances: list[object]) -> Callable[..., None]:
    """Return an __init__ wrapper that records each constructed instance."""

    def tracked(self: object, *args: object, **kwargs: object) -> None:
        cast("Any", original)(self, *cast("Any", args), **cast("Any", kwargs))
        instances.append(self)

    return tracked


def _track_classes(
    monkeypatch: pytest.MonkeyPatch,
    classes: list[tuple[type[object], list[object]]],
) -> None:
    """Track instances created during a test by wrapping each __init__."""
    for cls, instances in classes:
        original = cast("Any", cls.__init__)
        monkeypatch.setattr(cls, "__init__", _make_tracked(original, instances))


def _close_child_streams(child: object) -> None:
    """Close the stdout, stderr and stdin pipe ends of a child process."""
    import contextlib

    child_any = cast("Any", child)
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(child_any, stream_name, None)
        if stream is None:
            continue
        with contextlib.suppress(OSError, ValueError):
            stream.close()


def _close_terminal_process(proc: object) -> None:
    """Terminate and reap one legacy terminal worker and close its pipes."""
    import contextlib

    child = cast("Any", proc)._proc
    if child is None:
        return
    if child.poll() is None:
        child.kill()
    with contextlib.suppress(Exception):
        child.wait(timeout=5)
    _close_child_streams(child)


@pytest.fixture(autouse=True)
def close_replen_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Close hosts, package workers and legacy terminals created by one test."""
    from replen_runtime import legacy_replen, repl_tools, terminal_host

    hosts: list[object] = []
    workers: list[object] = []
    processes: list[object] = []
    _track_classes(
        monkeypatch,
        [
            (terminal_host.TerminalHost, hosts),
            (repl_tools._PackageWorker, workers),
            (legacy_replen._TerminalProcess, processes),
        ],
    )
    try:
        yield
    finally:
        for host in reversed(hosts):
            cast("Any", host).close()
        for proc in reversed(processes):
            _close_terminal_process(proc)
        for worker in reversed(workers):
            cast("Any", worker)._close()


@pytest.fixture
def runtime_root() -> Iterator[Path]:
    """Yield a fixture directory and remove it, or raise saying it was not."""
    path = fixture_dir("runtime")
    try:
        yield path
    finally:
        remove_fixture(path)


@pytest.fixture
def runtime(runtime_root: Path) -> Iterator[RuntimeProcess]:
    """Yield a started runtime, drained and reaped when the test ends."""
    process = RuntimeProcess(runtime_root).start()
    try:
        yield process
    finally:
        process.close()


@pytest.fixture
def unguarded_runtime(runtime_root: Path) -> Iterator[RuntimeProcess]:
    """Yield a runtime with the cell guardrails off.

    The tests that use it are about the runtime's own guards - the writer's
    boundary, the error formatter, the snapshot - not the cell language.
    ``__getattribute__`` and ``globals`` are refused by the import policy, and
    ``REPLEN_GUARDRAILS=off`` is the diagnostic switch `python/replen_runtime/policy`
    documents for exactly this.
    """
    process = RuntimeProcess(runtime_root).start(
        env={"REPLEN_GUARDRAILS": "off", "REPLEN_AUDIT": "record"}
    )
    try:
        yield process
    finally:
        process.close()
