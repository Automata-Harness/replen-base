"""A path a cell can write is not a subject: the probes for R2.17's Python half.

R2.9 named the rule - a cell-controlled value is converted before it enters a
mark, and the runtime holds a kernel object rather than a name - and applied it
to the group registry and the bash output files. R2.17 applies it to the places
this package still resolved a name the cell could have planted first:

* the **snapshot** file, written or read on the host's instruction in a
  directory the cell's own `bash()` can write;
* the **durable audit sink**, `REPLEN_AUDIT_LOG`, which `audit.install` opened by
  path before the hook existed;
* **`PATH`**, which the runtime did not resolve at all, so a directory the cell
  can write could supply the `python3` a `bash()` command runs.

Every probe plants the same three shapes - a symlink, a hardlink and a FIFO -
**before** the runtime uses the path, and asks the same two questions: is the
decoy's victim untouched, and did the host read or write the inode it meant?
Each is red against the unfixed code and green against the fix, and each also
asserts the positive (a clean path still works), because a probe that cannot
fail proves nothing.

`python/tests/test_bash.py` holds the probe for the fourth surface of the same
rule, the process-group registry, because that fix landed in R2.9.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from driver import FRAME_TIMEOUT, PACKAGE_ROOT, RuntimeProcess
from replen_runtime import runtime as runtime_module

if TYPE_CHECKING:
    from pathlib import Path

#: What a victim file holds. The probes assert it still holds exactly this.
VICTIM = b"a file the cell did not create\n"

#: The sentence a runtime that will not serve leaves on stderr, before `ready`.
REFUSAL = "refused to start"


def _environment(root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build the kernel's environment shape, as ``driver.RuntimeProcess.start`` builds it."""
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", str(root)),
        "PYTHONPATH": str(PACKAGE_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONSAFEPATH": "1",
    }
    if bool(extra):
        environment.update(extra)
    return environment


def refused_before_ready(
    root: Path, extra: dict[str, str] | None = None
) -> tuple[int, str]:
    """Start a runtime that must refuse before `ready`, and return code and stderr.

    A refusal is not a frame: `ready` is the first thing the runtime writes, so
    one that will not serve has only its exit code and its stderr. The gate's
    own launcher refusal uses the same shape - a sentence on stderr and exit 2 -
    and the kernel reads both.
    """
    child = subprocess.Popen(
        [sys.executable, "-P", "-m", "replen_runtime"],
        cwd=root,
        env=_environment(root, extra),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _out, err = child.communicate(timeout=FRAME_TIMEOUT)
    except subprocess.TimeoutExpired:
        child.kill()
        _out, err = child.communicate()
        raise AssertionError(
            "the runtime neither served nor refused within "
            f"{FRAME_TIMEOUT}s; stderr={err.decode('utf-8', 'replace')!r}"
        ) from None
    finally:
        for stream in (child.stdin, child.stdout, child.stderr):
            if stream is not None:
                stream.close()
    code = child.returncode
    if code is None:
        return 0, err.decode("utf-8", "replace")
    return int(code), err.decode("utf-8", "replace")


def plant(kind: str, path: Path, victim: Path) -> None:
    """Create the plant a cell would leave at ``path``.

    A symlink and a hardlink both name ``victim``; a FIFO names nothing and is
    its own hazard - an unbounded open blocks the runtime, and a writer's bytes
    go to a reader that is not the host.
    """
    if kind == "symlink":
        path.symlink_to(victim)
    elif kind == "hardlink":
        os.link(victim, path)
    elif kind == "fifo":
        os.mkfifo(path)
    else:  # pragma: no cover - a typo in the test, not a runtime path
        raise AssertionError(f"unknown plant {kind!r}")


# ---------------------------------------------------------------------- PATH


def test_a_cell_writable_path_entry_refuses_the_start(runtime_root: Path) -> None:
    """`PATH` is resolved the way `PYTHONPATH` is: a writable directory is refused.

    The runtime starts in the workspace, and the cell's `bash()` can write every
    path under it. An entry there - a project `bin`, or a venv that is not the
    interpreter's own installation - lets the cell choose the `python3` a later
    command runs. The refusal comes before `ready`, names the directory, and
    exits 2 so the host attributes it rather than reading it as a crash.

    The positive is the same test's second half: a `PATH` that names no writable
    directory serves, and a `bash()` command still resolves a tool through it.
    """
    writable = runtime_root / "bin"
    writable.mkdir()
    planted = writable / "python3"
    planted.write_text("#!/bin/sh\necho planted\n", encoding="ascii")
    planted.chmod(0o755)

    code, stderr = refused_before_ready(
        runtime_root, {"PATH": f"{writable}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
    )
    assert code == 2, stderr
    assert REFUSAL in stderr, stderr
    assert str(writable) in stderr, stderr

    served = RuntimeProcess(runtime_root).start()
    try:
        done = served.execute("replen.workspace.info()")
        assert done["status"] == "ok", done
        assert "root" in str(done.get("result")), done
    finally:
        served.close()


def test_the_path_rule_refuses_a_writable_entry_and_exempts_the_installation() -> None:
    """One rule, two answers, exercised without a host's `PATH`.

    The exemption is the one `PYTHONPATH` already has: the interpreter's own
    installation is inside the checkout in a self-hosted run, and refusing it
    would refuse to start every such session. The residual - a cell can write
    the installation it runs from - is `PYTHONPATH`'s residual too, and the host
    closes it by resolving the interpreter outside the workspace.
    """
    with pytest.raises(runtime_module.StartupFailureError) as refusal:
        runtime_module._check_path(
            "/virtual/ws/bin:/usr/bin",
            workspace="/virtual/ws",
            installation=("/virtual/ws/.venv", "/usr"),
        )
    assert "/virtual/ws/bin" in str(refusal.value)

    # The installation inside the workspace is kept, and nothing outside the
    # workspace is this rule's business.
    runtime_module._check_path(
        "/virtual/ws/.venv/bin:/usr/bin",
        workspace="/virtual/ws",
        installation=("/virtual/ws/.venv", "/usr"),
    )


# ---------------------------------------------------------------- audit sink


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo"])
def test_the_audit_sink_is_never_opened_through_a_planted_name(
    runtime_root: Path, tmp_path: Path, kind: str
) -> None:
    """`REPLEN_AUDIT_LOG` is opened once, by descriptor, before the hook exists.

    The sink is the durable copy of the record, so a name the cell can redirect
    is the one file in the session that must not be written through. The three
    plants are the three ways a name lies: a symlink and a hardlink put another
    inode behind it, and a FIFO makes the open wait for a reader instead of
    failing. All three are refused before `ready`, the victim keeps its bytes,
    and a clean log still receives the records.
    """
    victim = runtime_root / "victim.txt"
    victim.write_bytes(VICTIM)
    log = runtime_root / "audit.jsonl"
    plant(kind, log, victim)

    code, stderr = refused_before_ready(runtime_root, {"REPLEN_AUDIT_LOG": str(log)})
    assert code == 2, stderr
    assert REFUSAL in stderr, stderr
    assert str(log) in stderr, stderr
    assert victim.read_bytes() == VICTIM, "the sink wrote through the planted name"

    # The healthy sink is outside the workspace: a plain file inside it is one
    # the cell can append to by name, which is the refusal below.
    healthy_log = tmp_path / "clean.jsonl"
    healthy = RuntimeProcess(runtime_root).start(
        env={"REPLEN_AUDIT_LOG": str(healthy_log)}
    )
    try:
        assert healthy.execute("replen.workspace.info()")["status"] == "ok"
    finally:
        healthy.close()
    assert healthy_log.read_text(encoding="ascii").splitlines()


def test_the_sink_inode_has_one_name_and_is_held(
    runtime_root: Path, tmp_path: Path
) -> None:
    """The identity check: a second name for the durable copy is a refusal.

    A pre-created hardlink is the one plant `O_NOFOLLOW` cannot see; a link
    count of one is what makes the sink the file this runtime created. A clean
    sink is a regular file with one link, held open across the session.
    """
    log = tmp_path / "audit.jsonl"
    runtime = RuntimeProcess(runtime_root).start(env={"REPLEN_AUDIT_LOG": str(log)})
    try:
        assert runtime.execute("replen.workspace.info()")["status"] == "ok"
        assert runtime.execute("replen.workspace.info()")["status"] == "ok"
    finally:
        runtime.close()
    info = log.lstat()
    assert stat.S_ISREG(info.st_mode), info
    assert info.st_nlink == 1, info.st_nlink
    assert len(log.read_text(encoding="ascii").splitlines()) >= 2


def test_the_audit_sink_is_refused_inside_the_workspace(runtime_root: Path) -> None:
    """The durable copy is not a file the cell can append to by name.

    Checking the final name only answers the wrong question: a *plain* file in
    the workspace is writable by the cell through the same name, so a sink there
    is a log the cell can extend, truncate or replace between two records. The
    refusal comes before `ready`, names the path and the workspace, and leaves no
    file behind.
    """
    sink = runtime_root / "audit.jsonl"

    code, stderr = refused_before_ready(runtime_root, {"REPLEN_AUDIT_LOG": str(sink)})
    assert code == 2, stderr
    assert REFUSAL in stderr, stderr
    assert str(sink) in stderr, stderr
    assert str(runtime_root) in stderr, stderr
    assert not sink.exists(), "the sink was created inside the workspace"


# ------------------------------------------------------------------- snapshot


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo"])
def test_a_snapshot_never_writes_through_a_planted_name(
    runtime_root: Path, kind: str
) -> None:
    """The snapshot is created fresh and written through its own descriptor.

    A cell that pre-creates the host's snapshot name is not writing the
    namespace, it is choosing the file the host's bytes land in. The plant's
    entry is removed - an unlink drops the name, never its target - the file is
    created `O_EXCL | O_NOFOLLOW`, and the bytes go through the descriptor that
    was created. The victim keeps every byte, and the snapshot is the regular
    file the frame names.
    """
    victim = runtime_root / "victim.txt"
    victim.write_bytes(VICTIM)
    snap = runtime_root / "namespace.snap"
    plant(kind, snap, victim)

    runtime = RuntimeProcess(runtime_root).start()
    try:
        assert runtime.execute("answer = 42")["status"] == "ok"
        report = runtime.snapshot(snap)
        assert report["status"] == "ok", report
        assert report["bytes"] == snap.stat().st_size
        info = snap.lstat()
        assert stat.S_ISREG(info.st_mode), info
        assert not snap.is_symlink(), "the snapshot is still the planted link"
        assert victim.read_bytes() == VICTIM, "the snapshot wrote through the plant"
        restored = runtime.restore(snap)
        assert restored["status"] == "ok", restored
        assert restored["bindings"] == ["answer"], restored
    finally:
        runtime.close()


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo"])
def test_a_restore_never_reads_through_a_planted_name(
    runtime_root: Path, kind: str
) -> None:
    """A restore opens the snapshot without following the last name, and reads it.

    The read direction is the same hazard one way over: a name that points at
    another inode makes the host's namespace come from a file the cell chose.
    The victim here *is* a valid snapshot, so an unfixed runtime restores it
    successfully and the proof cannot be mistaken for a format error.
    """
    snap = runtime_root / "namespace.snap"
    runtime = RuntimeProcess(runtime_root).start()
    try:
        assert runtime.execute("answer = 42")["status"] == "ok"
        assert runtime.snapshot(snap)["status"] == "ok"
        victim = runtime_root / "victim.snap"
        snap.replace(victim)
        plant(kind, snap, victim)

        report = runtime.restore(snap)
        assert report["status"] == "error", report
        assert report["error"]["kind"] == "unreadable", report
        assert victim.stat().st_size > 0, "the victim was emptied by the read"
    finally:
        runtime.close()


def test_a_snapshot_keeps_its_identity_across_the_write(runtime_root: Path) -> None:
    """The positive: the file the frame names is the inode the runtime wrote.

    After the write the runtime checks the name against the identity of the
    descriptor it created; nothing swaps the name here, so the check passes, the
    file holds the magic, and the restore reads it back. This is the half that
    would catch a runtime that wrote somewhere else and reported a size.
    """
    snap = runtime_root / "namespace.snap"
    runtime = RuntimeProcess(runtime_root).start()
    try:
        runtime.execute("held = 'a value'")
        report = runtime.snapshot(snap)
        assert report["status"] == "ok", report
        assert snap.read_bytes().startswith(b"replen-namespace-1\n")
        assert runtime.restore(snap)["status"] == "ok"
    finally:
        runtime.close()
