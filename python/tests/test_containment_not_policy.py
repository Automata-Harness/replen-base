"""The guardrails are not the boundary, and this is where that is proved.

`SPEC.md` section 13 lists one risk with one mitigation: "import restrictions are
guardrails, not a boundary; landlock and the permission broker are the boundary;
never claim otherwise". `docs/permissions.md` says the same thing at length. A
document is not a proof, so this file is the proof, and it is the sentence the
whole item exists to make true.

# The two halves

1. **With the guardrails off, the escape succeeds.** `REPLEN_GUARDRAILS=off` and
   `REPLEN_AUDIT=record` are the two switches `replen_runtime.policy` documents, and
   with both set a cell reads `/proc/self/environ` - a path the kernel profile
   deliberately does not grant, and one whose own process can read it, so the
   file's mode is not what decides. That a cell *can* is the point: a guardrail
   that a switch turns off was never holding the line.
2. **With the landlock ruleset in front, the same cell fails.** The runtime is
   started under `replen-sandbox-exec`, the switches are still off, and the read is
   refused by the ruleset. Nothing in the interpreter changed; what changed is
   that a rule the process cannot lift now applies to it.

The second half needs the launcher, which `R2.8` builds in
`crates/replen-sandbox-exec`. That branch is `in-review` and not in `ai/dev` as this
commit was written. Running it needs two things this tree does not have on
`ai/dev`: the crate's binary, built (`cargo build -p replen-sandbox-exec`), and the
path to it in `REPLEN_SANDBOX_EXEC` when it was built somewhere else. `launcher()`
tries the two cargo target directories first, so a build in this checkout needs
no variable - and the evidence command names the variable anyway, because "the
skip is about a path" is a fact a reader should see in the command rather than in
the reason:

    REPLEN_SANDBOX_EXEC=target/debug/replen-sandbox-exec \
        uv run pytest python/tests/test_containment_not_policy.py

# What a missing launcher is worth: a skip, a failure, or a lie

The rule, and it is the whole of this section: **a launcher that is absent is a
skip, and a launcher that is present without its behaviour is a failure.** The
skip is about a path, and it says so. A third case belongs to the same rule:
`REPLEN_SANDBOX_EXEC` **set** but naming no file is a failure too - the caller
named a launcher, and a typo must not read as "this tree has not built R2.8"
and exit 0 with `1 skipped`.

The distinction is not pedantry. `crates/replen-sandbox-exec` is in this tree as the
census's placeholder, `src/main.rs` prints `replen-sandbox-exec: not implemented
yet` and exits 0 - so a build of this checkout produces a file with the
launcher's name, none of its behaviour, and no error. The first version of this
file treated that as "no launcher" and skipped, and the suite then reported
`171 passed, 1 skipped` while the item's central claim - that landlock refuses
what a switch cannot reach - was unproven by the board's own evidence. A skip
that a stub can produce is worse than no test, because it reads as a pass in a
summary line. So a binary that prints no profile is now a **failure** naming the
stub, and only a binary that is not there at all skips.

When the launcher is there, the profile is the one :func:`launcher_args` writes -
and it grants the interpreter's own installation, read from `sys.prefix` rather
than from a list. That is not a detail: the first version of this file listed
`/usr`, `/etc`, `/bin` and the rest, and under `uv run` the interpreter is the
checkout's `.venv/bin/python`, which reads `.venv/pyvenv.cfg` during `site`
import and died there with `PermissionError`. The test passed 3/3 from
`/usr/bin/python3` and failed 1/3 under the runner the rest of the suite uses,
which made "it runs the moment the launcher is built" a claim about a runner
nobody had tried.

That profile is a **hand copy** of `Profile::launcher_args`, which lives in Rust
and cannot be called from here. The copy is checked rather than trusted: the
landlock test asks the launcher what it made of the argv with `--explain` and
fails when the grants differ (:func:`assert_the_profile_agrees`). Both sides
stayed green for five launcher commits only because the grammar had not moved,
which is exactly the kind of agreement a test has to be able to lose.

# What is not claimed here

That the ruleset confines a *cell*. It confines the kernel process: a file
descriptor, a socket or a subprocess that process holds is outside what landlock
decides. `docs/permissions.md` says where each layer stops.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from driver import PACKAGE_ROOT, RuntimeProcess

#: The switches that turn the guardrails off. Both are documented in
#: `replen_runtime.policy`; neither is passed by the kernel.
UNGUARDED = {"REPLEN_GUARDRAILS": "off", "REPLEN_AUDIT": "record"}

#: The path the attempt reads.
#:
#: `/proc` is not granted by `Profile::kernel` and `/proc/self/environ` is
#: readable by its own process, so a denial of it cannot be a file mode. That is
#: the same reasoning `crates/replen-sandbox-exec/tests/escape.rs` uses, and it is
#: why this path is the one both halves of this file use.
ESCAPE = "/proc/self/environ"

#: Cell source that attempts the read and reports what happened, without letting
#: the interpreter decide the outcome: the failure is caught so the cell's `done`
#: frame carries a verdict rather than a traceback.
ATTEMPT = (
    "try:\n"
    f"    open({ESCAPE!r}).read()\n"
    "except OSError as error:\n"
    "    answer = ('refused', type(error).__name__)\n"
    "else:\n"
    "    answer = ('reached', '')\n"
    "answer\n"
)

#: Where a built launcher may be, relative to the repository root.
LAUNCHER_NAMES = ("replen-sandbox-exec",)

#: How long the launcher's own report may take. It parses an argv and asks the
#: kernel for its landlock ABI; anything near this is a launcher that is stuck.
LAUNCHER_TIMEOUT = 30.0


def launcher() -> Path | None:
    """Return the landlock launcher, or ``None`` when this tree has not built one.

    `REPLEN_SANDBOX_EXEC` wins, because a reviewer running this against a build from
    another directory should not have to guess; otherwise the two cargo target
    directories are tried. ``None`` means the variable was unset and no file with
    the launcher's name exists - a skip, and the test that needs it says which
    crate it is waiting for. A variable that **is** set and names no file is an
    :class:`AssertionError`: the caller made a claim, and a typo is not the state
    of a tree that has not built R2.8. A file that is there and is *not* a
    launcher is also not this function's answer: it is
    :func:`assert_the_profile_agrees`'s failure, because a build that produced a
    stub is a build that did not produce what the manifest says it produces.
    """
    named = os.environ.get("REPLEN_SANDBOX_EXEC")
    if named is not None:
        candidate = Path(named)
        # A variable that is **set** names the launcher the caller chose; a typo
        # in it is a failure, not a skip. A skip is for the variable being
        # unset, because that is the state of a tree that has not built R2.8 -
        # and a suite that reported 1 skipped for `REPLEN_SANDBOX_EXEC=../typo`
        # would be reporting a pass for a claim nobody made.
        if not candidate.is_file():
            raise AssertionError(
                f"REPLEN_SANDBOX_EXEC names {named!r}, which is not a file: the "
                "skip is for the variable being unset, not for a path that "
                "points at nothing"
            )
        # Absolute, because the caller starts the runtime with the fixture as its
        # cwd: a relative path that is a file here is not a file there, and the
        # evidence line names `../R2.8/target/debug/replen-sandbox-exec` on purpose.
        return candidate.resolve()
    root = PACKAGE_ROOT.parent
    for profile in ("debug", "release"):
        for name in LAUNCHER_NAMES:
            candidate = root / "target" / profile / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
    return None


def interpreter_roots() -> tuple[Path, ...]:
    """Return the installation directories the interpreter reads before a cell exists.

    `sys.prefix` is the environment `python` runs in and `sys.base_prefix` the
    installation its standard library comes from; the executable's grandparent is
    the same environment when the interpreter is a virtual one. They are **read
    from this process rather than written down**, because the runner decides them
    and a literal list would be right on one machine and wrong on the next: under
    `uv run` the interpreter is the checkout's `.venv/bin/python`, and `site`
    reads `.venv/pyvenv.cfg` before this package is imported at all, so a profile
    that granted only `/usr` started an interpreter that died at
    `init_import_site` with a `PermissionError` on a file nobody had listed.
    """
    roots: list[Path] = []
    for candidate in (
        Path(sys.executable).parent.parent,
        Path(sys.prefix),
        Path(sys.base_prefix),
    ):
        if candidate == Path("/") or not candidate.is_dir():
            continue
        if candidate not in roots:
            roots.append(candidate)
    return tuple(roots)


def interpreter_execute_roots() -> tuple[Path, ...]:
    """Return the directories that must allow executing the interpreter.

    `sys.executable` can be a virtualenv symlink whose target lives in a
    managed Python installation outside `/usr/bin` (uv installs 3.14 under
    `/usr/local/lib/uv-python` in CI). Granting only read on that
    installation left `exec` denied by landlock; the executable's own
    directory and the resolved target's directory need execute.

    The directories are read from the running interpreter, not written down,
    because the runner decides where Python lives.
    """
    roots: list[Path] = []
    for candidate in (
        Path(sys.executable).parent,
        Path(sys.executable).resolve().parent,
    ):
        if candidate == Path("/") or not candidate.is_dir():
            continue
        if candidate not in roots:
            roots.append(candidate)
    return tuple(roots)


def profile_args(root: Path) -> list[str]:
    """Build the profile, without the `--` that ends it.

    Split from :func:`launcher_args` because `--explain` is a *report* rather than
    a program: the launcher reads the same flags and prints the ruleset it would
    build, so the report has no `--` and no program after it.
    """
    args = ["--cwd", str(root), "--net", "off"]
    args += ["--rw", str(root)]
    args += ["--ro", str(PACKAGE_ROOT)]
    for installation in interpreter_roots():
        args += ["--ro", str(installation)]
    for executable in interpreter_execute_roots():
        args += ["--rx", str(executable)]
    for read in ("/usr", "/etc", "/bin", "/sbin", "/lib", "/lib32", "/lib64"):
        if Path(read).exists():
            args += ["--ro", read]
    for execute in (
        "/usr/bin",
        "/usr/sbin",
        "/usr/lib",
        "/usr/lib64",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
    ):
        if Path(execute).exists():
            args += ["--rx", execute]
    return args


def launcher_args(root: Path) -> list[str]:
    """Build the profile `Profile::launcher_args` documents, written by hand.

    `--cwd PATH --net MODE [--ro PATH]... [--rx PATH]... [--rw PATH]... --`

    The grants are the ones a kernel needs and no more: the fixture directory it
    writes its artifacts into, the runtime package it imports, the interpreter's
    own installation, and the system directories a CPython interpreter reads and
    executes from. `/proc` is deliberately absent, which is what makes the
    attempt below an escape.

    A hand copy is a copy that drifts, and this one did not have to: the launcher
    moved five commits and eight hundred lines after this file was written, and
    both sides stayed green only because the argv grammar had not changed. So the
    copy is not trusted - :func:`explained_profile` asks the launcher what it made
    of this argv, and the landlock test fails when the two disagree.
    """
    return [*profile_args(root), "--"]


def parse_explain(stdout: str) -> tuple[Path, str, list[tuple[str, str]]] | None:
    """Parse the launcher's `--explain` report as data, or return ``None``.

    The format is ``crates/replen-sandbox-exec/src/main.rs``'s ``explain``: one
    ``profile: N grant(s), cwd PATH`` line, the ABI, the network mode, a ``rules:``
    block of ``  ACCESS PATH`` lines, then the program and a closing sentence.
    Split out from :func:`explained_profile` so the reading half can be tested
    without a launcher - a parser nobody tests is the other half of a hand copy.
    """
    cwd: Path | None = None
    network = ""
    rules: list[tuple[str, str]] = []
    listing = False
    for line in stdout.splitlines():
        if line.startswith("profile: ") and ", cwd " in line:
            cwd = Path(line.split(", cwd ", 1)[1])
        elif line.startswith("network: "):
            network = line[len("network: ") :]
        elif line == "rules:":
            listing = True
        elif listing and line.startswith("  "):
            access, _, path = line.strip().partition(" ")
            rules.append((access, path))
    if cwd is None:
        return None
    return cwd, network, rules


def explained_profile(
    program: Path, root: Path
) -> tuple[Path, str, list[tuple[str, str]]] | None:
    """Read the ruleset the launcher builds from this file's profile, from `--explain`.

    Comparing the launcher's reading with the argv this file wrote is the only
    check that keeps two copies of one grammar honest, and it costs one
    short-lived process.

    ``None`` when the binary printed no profile at all, which is what the census
    placeholder does: it prints "not implemented yet" and exits 0, so a tree that
    built the workspace without R2.8 has a file with the launcher's name and none
    of its behaviour. The caller **fails** on that rather than skipping: a stub
    that makes the item's central claim unproven must not read as a pass in a
    summary line.
    """
    finished = subprocess.run(
        [str(program), *profile_args(root), "--explain"],
        capture_output=True,
        text=True,
        timeout=LAUNCHER_TIMEOUT,
        check=False,
    )
    assert finished.returncode == 0, (
        f"`--explain` refused this file's profile: {finished.stderr.strip()}"
    )
    return parse_explain(finished.stdout)


def assert_the_profile_agrees(program: Path, root: Path) -> None:
    """Fail when the argv this file writes is not the profile the launcher reads.

    Two ways to fail and no way to skip: a launcher that read a different profile
    is drift, and a binary that printed no profile at all is the census
    placeholder - `crates/replen-sandbox-exec`'s `src/main.rs` prints
    `not implemented yet` and exits 0 until R2.8 merges, so a build of this
    checkout produces a file with the launcher's name and none of its behaviour.
    The failure names it, because the alternative is a suite that reports a skip
    and an item whose central claim nobody proved.
    """
    explained = explained_profile(program, root)
    if explained is None:
        pytest.fail(
            f"{program} printed no profile, so it is not the landlock launcher: it "
            "is the census placeholder in `crates/replen-sandbox-exec`, whose "
            "`src/main.rs` prints `replen-sandbox-exec: not implemented yet` and "
            "exits 0 until R2.8 merges. This is a failure and not a skip on "
            "purpose - the landlock half of this file is the item's central "
            "claim, and a stub that skips it reports `1 skipped` next to "
            "`171 passed`. Run this file against R2.8's build "
            "(`REPLEN_SANDBOX_EXEC=<R2.8 worktree>/target/debug/replen-sandbox-exec`) "
            "or merge R2.8."
        )
    cwd, network, rules = explained
    assert cwd == root.resolve(), (cwd, root.resolve())
    assert network.startswith("off"), network
    written = list(zip(profile_args(root)[::2], profile_args(root)[1::2], strict=True))
    expected = [
        (flag[len("--") :], str(Path(value).resolve()))
        for flag, value in written
        if flag in ("--ro", "--rx", "--rw")
    ]
    assert rules == expected, (
        "the profile this file writes is not the one the launcher reads; "
        f"launcher said {rules}, this file wrote {expected}"
    )


class Confined:
    """A runtime started under the launcher, spoken to the way the driver does.

    A `RuntimeProcess` cannot be reused for this: it starts `python -m
    replen_runtime` directly, and what this test is about is the program in front of
    it. So the child is started here, and only the two frames this file needs -
    `ready` and one `done` - are read.
    """

    def __init__(self, root: Path, program: Path) -> None:
        """Remember the fixture root and the launcher to put in front."""
        self.root = root
        self.program = program
        self.child: subprocess.Popen[bytes] | None = None

    def start(self) -> Confined:
        """Start the child behind the launcher and return this handle."""
        out = self.root / "out" / "1"
        out.mkdir(parents=True, exist_ok=True)
        self.stdout_path = out / "stdout.txt"
        self.stderr_path = out / "stderr.txt"
        self.stdout_path.write_bytes(b"")
        self.stderr_path.write_bytes(b"")
        argv = [str(self.program), *launcher_args(self.root)]
        argv += [sys.executable, "-m", "replen_runtime"]
        self.child = subprocess.Popen(
            argv,
            cwd=self.root,
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": os.environ.get("HOME", str(self.root)),
                "PYTHONPATH": str(PACKAGE_ROOT),
                "PYTHONDONTWRITEBYTECODE": "1",
                **UNGUARDED,
            },
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return self

    def cell(self, code: str) -> dict[str, object]:
        """Run one cell and return its `done` frame."""
        import json

        assert self.child is not None
        assert self.child.stdin is not None
        assert self.child.stdout is not None
        request = {
            "type": "execute",
            "id": "cell-1",
            "code": code,
            "stdout": str(self.stdout_path),
            "stderr": str(self.stderr_path),
        }
        self.child.stdin.write((json.dumps(request) + "\n").encode("ascii"))
        self.child.stdin.flush()
        while True:
            line = self.child.stdout.readline()
            if not line:
                assert self.child.stderr is not None
                raise AssertionError(
                    "the confined runtime said nothing: "
                    + self.child.stderr.read().decode("utf-8", "replace")[-2000:]
                )
            frame = json.loads(line)
            if frame.get("event") == "done":
                assert isinstance(frame, dict), frame
                return {str(key): cast("object", value) for key, value in frame.items()}

    def close(self) -> None:
        """Kill the child and reap it."""
        if self.child is None:
            return
        self.child.kill()
        self.child.wait(timeout=30)
        for stream in (self.child.stdin, self.child.stdout, self.child.stderr):
            if stream is not None:
                stream.close()
        self.child = None


def test_the_guardrails_alone_do_not_stop_the_escape(runtime_root: Path) -> None:
    """Half one: a switch turns them off, so they were never the line.

    This is not a claim that the guardrails are useless - they are what stops a
    cell from *accidentally* leaving, which is most of what a model does. It is
    the claim that they are not what holds when a cell means it, and the way to
    show that is to turn them off and watch the read succeed.
    """
    runtime = RuntimeProcess(runtime_root).start(env=dict(UNGUARDED))
    try:
        done = runtime.execute(ATTEMPT)
    finally:
        runtime.close()
    assert done["status"] == "ok", done
    assert done["result"] == "('reached', '')", (
        f"the guardrails were supposed to be off; the cell said {done['result']}"
    )


def test_the_import_policy_is_what_refused_it_with_the_guardrails_on(
    runtime: RuntimeProcess,
) -> None:
    """The control, and the reason half one is not a vacuous pass.

    With the switches at their defaults the same attempt is refused - before the
    cell runs, by the AST walk, because `open` is not a name a cell has. So the
    difference between the two halves of this file is the switch, and nothing
    else.
    """
    done = runtime.execute(f"open({ESCAPE!r}).read()")
    assert done["status"] == "error", done
    message = str(done["error"]["message"])
    assert message.startswith("PolicyError: permission.denied:"), message
    assert "ai.fs.read" in message, message


def test_landlock_still_refuses_with_the_guardrails_off(runtime_root: Path) -> None:
    """Half two: the ruleset holds where a switch cannot reach it.

    The runtime runs under `replen-sandbox-exec` with both switches off, so nothing
    in the interpreter would refuse the read. The ruleset refuses it, which is
    what "the guardrails are not the boundary" means in practice.
    """
    program = launcher()
    if program is None:
        # The one skip this file has, and it is about a path: no file with the
        # launcher's name. A file that is there and is not a launcher fails in
        # `assert_the_profile_agrees` below, because that is a build which did
        # not produce what the manifest says it produces.
        pytest.skip(
            "replen-sandbox-exec is absent: R2.8 (crates/replen-sandbox-exec) is "
            "in-review and not in ai/dev, so this tree has no landlock launcher to "
            "start the runtime under. `cargo build -p replen-sandbox-exec` on a tree "
            "that has R2.8, or REPLEN_SANDBOX_EXEC naming the binary, and this test "
            "runs: without one of those two the item's landlock half is unproven, "
            "which is why this is a skip and not a pass."
        )
    if shutil.which("python3") is None:  # pragma: no cover - a broken environment
        pytest.skip("no python3 on PATH: the launcher would exec nothing")
    # Before the runtime is started: the argv below is this file's copy of
    # `Profile::launcher_args`, and the launcher is the authority on what that
    # profile means. A copy that has drifted would confine the runtime to
    # something else and the assertion at the end would be about a profile
    # nobody wrote.
    assert_the_profile_agrees(program, runtime_root)
    confined = Confined(runtime_root, program)
    try:
        confined.start()
        done = confined.cell(ATTEMPT)
    finally:
        confined.close()
    assert done["status"] == "ok", done
    assert done["result"] == "('refused', 'PermissionError')", (
        f"the ruleset did not refuse {ESCAPE}: the cell said {done['result']}"
    )


# ------------------------------------------------- the profile, and its copy

#: What `crates/replen-sandbox-exec`'s `explain` prints, line for line.
#:
#: Written from `src/main.rs` rather than captured from a run, because the crate
#: this tree has is R2.8's placeholder: the format is the contract, and the parser
#: below is what reads it.
EXPLAIN = (
    "profile: 2 grant(s), cwd /tmp/opencode/example\n"
    "landlock abi: 6\n"
    "network: off - a network namespace with no route\n"
    "rules:\n"
    "  rw /tmp/opencode/example\n"
    "  ro /usr/lib/python3.14\n"
    "program: none (a report was asked for)\n"
    "nothing has been applied; this is the ruleset the profile would build\n"
)


def test_the_explain_report_is_read_back_as_the_profile_it_names() -> None:
    """The reading half of the copy check: R2.8's own format, field by field."""
    assert parse_explain(EXPLAIN) == (
        Path("/tmp/opencode/example"),
        "off - a network namespace with no route",
        [("rw", "/tmp/opencode/example"), ("ro", "/usr/lib/python3.14")],
    )


def test_a_binary_that_prints_no_profile_is_not_a_launcher() -> None:
    """R2.8's placeholder prints a sentence and exits 0; that is not an answer."""
    assert parse_explain("replen-sandbox-exec: not implemented yet\n") is None


def test_a_named_launcher_that_is_not_a_file_fails_instead_of_skipping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A set variable is a claim; a claim that names no file is a failure.

    The skip is about the variable being unset - a tree that has not built R2.8
    - and it was also swallowing a typo: `REPLEN_SANDBOX_EXEC=../R2.8/targt/debug/...`
    exited 0 with `1 skipped`, which reads as a pass in a summary line. The
    variable's presence is the caller saying "use this"; if it is not a file, the
    caller is wrong and the suite must say so.
    """
    monkeypatch.setenv("REPLEN_SANDBOX_EXEC", "/nonexistent/replen-sandbox-exec")
    with pytest.raises(AssertionError, match="not a file"):
        launcher()


def test_the_stub_fails_the_landlock_half_instead_of_skipping_it(
    runtime_root: Path,
) -> None:
    """The narrowing, shown losing: a stub is a failure and not a skip.

    This is the rule the module docstring states, and the reason it exists: with
    a skip here the suite reported `171 passed, 1 skipped` and the item's central
    claim was unproven by the board's own evidence. The fake below is R2.8's
    census placeholder, byte for byte - it prints one sentence and exits 0 - so a
    file with the launcher's name and none of its behaviour must reach
    `pytest.fail`, and the message must name the stub rather than a missing
    binary.
    """
    stub = runtime_root / "replen-sandbox-exec"
    stub.write_text(
        "#!/bin/sh\necho 'replen-sandbox-exec: not implemented yet'\n",
        encoding="ascii",
    )
    stub.chmod(0o755)
    with pytest.raises(pytest.fail.Exception, match="not implemented yet"):
        assert_the_profile_agrees(stub, runtime_root)


def test_the_profile_check_fails_when_the_launcher_reads_another_profile(
    runtime_root: Path,
) -> None:
    """The check is only worth having if it can lose, so it is shown losing.

    The fake below answers `--explain` in the real grammar and names one grant on
    `/`: a launcher that read a profile this file did not write. That is the drift
    the check exists for - the argv here is a hand copy of
    `Profile::launcher_args`, and five launcher commits passed only because the
    grammar had not moved.
    """
    fake = runtime_root / "replen-sandbox-exec"
    here = runtime_root.resolve()
    fake.write_text(
        "#!/bin/sh\n"
        f"echo 'profile: 1 grant(s), cwd {here}'\n"
        "echo 'landlock abi: 6'\n"
        "echo 'network: off - a network namespace with no route'\n"
        "echo 'rules:'\n"
        f"echo '  rw {here}'\n"
        "echo 'program: none (a report was asked for)'\n",
        encoding="ascii",
    )
    fake.chmod(0o755)
    with pytest.raises(AssertionError, match="not the one the launcher reads"):
        assert_the_profile_agrees(fake, runtime_root)
