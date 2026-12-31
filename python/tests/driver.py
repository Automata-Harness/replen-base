"""Driving a real runtime process from a test.

Every test here speaks the wire to a child process rather than importing the
runtime and calling it, because the properties under test are properties of a
process: that its fd 1 survives a cell's redirect, that a signal reaches the
thread executing a cell, that a namespace written to a file comes back in a
different interpreter.

Two rules shape the driver, and both come from the repository's own house rules.

* **Every wait has a deadline and a real condition.** A frame is read with
  ``selectors`` on the pipe, so a runtime that says nothing fails the test in ten
  seconds instead of hanging it. Nothing sleeps to "give the other side time".
* **A fixture lives under ``/tmp/opencode/`` and its cleanup raises.** A cleanup
  that cannot remove its directory is a leak with a witness rather than a silent
  ``ignore_errors``.
"""

from __future__ import annotations

import json
import os
import queue
import selectors
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Self

#: A frame as the test host reads it: a JSON object from the pipe. `Any` values
#: are the boundary: the protocol names each field's type, and the test asserts
#: the shape it reads; the driver cannot reconstruct a type the protocol does not
#: carry in the stream itself.
Frame = dict[str, Any]

#: The most a test waits for one frame. A runtime that has not answered by then
#: is not slow, it is stuck, and the failure should say so.
FRAME_TIMEOUT = 10.0

#: The repository's `python/` directory: what the kernel puts on `PYTHONPATH`.
PACKAGE_ROOT = Path(__file__).resolve().parent.parent

#: Where fixtures live. Not `target/`, which is inside a git checkout.
FIXTURE_ROOT = Path("/tmp/opencode/replen-runtime")


def fixture_dir(label: str) -> Path:
    """Create a fresh, uniquely named directory under the fixture root."""
    FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)
    path = FIXTURE_ROOT / f"{label}-{os.getpid()}-{time.monotonic_ns()}"
    path.mkdir()
    return path


def remove_fixture(path: Path) -> None:
    """Remove a fixture, raising when it will not go.

    The repository has a rule about this and a story behind it: a silent
    ``ignore_errors=True`` left thousands of directories behind over a hundred
    runs and nobody heard about it.
    """
    shutil.rmtree(path)


class Marker:
    """A rendezvous between a cell and the test, with a deadline.

    The cell writes one byte to a fifo; the test waits for that byte on a
    selector. Nothing sleeps and nothing polls: the wait is on the pipe becoming
    readable, which is the condition itself, and ``FRAME_TIMEOUT`` only bounds
    how long a broken cell may keep the test waiting.
    """

    def __init__(self, path: Path) -> None:
        """Create the fifo at ``path`` and open its read end."""
        self.path = path
        os.mkfifo(path)
        self._fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)

    def wait(self, timeout: float = FRAME_TIMEOUT) -> None:
        """Block until the cell has written its byte."""
        with selectors.DefaultSelector() as selector:
            selector.register(self._fd, selectors.EVENT_READ)
            if not selector.select(timeout):
                raise AssertionError(
                    f"the cell did not reach {self.path} in {timeout}s"
                )
        data = os.read(self._fd, 1)
        if data != b"x":
            raise AssertionError(f"the cell wrote {data!r} to {self.path}")

    def close(self) -> None:
        """Close the read end of the fifo."""
        os.close(self._fd)

    def __enter__(self) -> Self:
        """Enter the context with the fifo open."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the fifo on the way out."""
        self.close()


def open_writer(path: Path, payload: bytes = b"") -> int:
    """Open a fifo for writing and write ``payload``, bounded by a deadline.

    The ``open`` itself is the rendezvous: it returns when the cell has opened its
    read end. The thread and the queue are only a bound, so a cell that never gets
    there fails the test instead of hanging it.
    """
    result: queue.Queue[int | Exception] = queue.Queue()

    def run() -> None:
        try:
            fd = os.open(path, os.O_WRONLY)
            if payload:
                os.write(fd, payload)
            result.put(fd)
        except Exception as error:  # surfaced to the test below
            result.put(error)

    threading.Thread(target=run, daemon=True).start()
    try:
        opened = result.get(timeout=FRAME_TIMEOUT)
    except queue.Empty:
        raise AssertionError(f"the cell never opened {path} for reading") from None
    if isinstance(opened, Exception):
        raise opened
    return opened


def announce(path: Path) -> str:
    """Cell source that writes one byte to ``path``, as the cell's own signal.

    A cell used to announce itself to a test with ``open(path, 'w').write('x')``,
    and the cell language has no ``open`` any more - which is the point of the
    item that removed it. ``bash()`` is the sanctioned route to a process, and a
    shell redirection is a process writing one byte to a fifo the test is already
    reading.

    ``wait()`` is part of it rather than a bare ``bash(...)``: a test that asserts
    a sentinel *does not* exist must know that the command which would have
    created it has finished, or the assertion is a race with a shell.
    """
    return f"bash('printf x > {path}').wait()"


class RuntimeProcess:
    """One `python -m replen_runtime` child, and the frames it sends."""

    def __init__(self, root: Path, python: str | None = None) -> None:
        """Remember the fixture root and the interpreter to run."""
        self.root = root
        self._python = python or sys.executable
        self._child: subprocess.Popen[bytes] | None = None
        self._buffer = b""
        self._cells = 0
        self._requests = 0
        #: The `device:inode` each snapshot this host wrote reported, by path.
        #: A restore sends it back: the path between the two requests is a name
        #: a cell can replace, and the identity is what the runtime checks.
        self._snapshots: dict[str, str] = {}
        self._out = root / "out"
        #: The `stderr` notices the last `execute` collected, in order.
        self.notices: list[Frame] = []
        #: The `display` facts the last `execute` collected, in order.
        self.displays: list[Frame] = []
        #: The runtime's own stderr, a file rather than a pipe: reading a pipe
        #: to the end of a live child blocks, and a failure message must not.
        self._log = root / "runtime.stderr.log"

    # ------------------------------------------------------------ lifecycle

    @property
    def pid(self) -> int:
        """The child's pid, for the assertions that read its own `/proc` entry."""
        if self._child is None:
            raise AssertionError("the runtime is not running")
        return self._child.pid

    def start(
        self,
        env: dict[str, str] | None = None,
        preload: tuple[str, ...] = (),
        pythonpath: Path | None = None,
    ) -> RuntimeProcess:
        """Start the runtime with the kernel's own environment shape.

        ``preload`` names modules the **host** loads before the runtime starts.
        It exists because a family the audit hook watches can be unreachable for
        a second reason: with the guardrails off, a cell's own ``import`` opens
        the module's file, and that open is refused by the hook's own ``open``
        family - so ``ctypes`` can only be reached in a process that already
        loaded it. A module in ``sys.modules`` is a module the cell has, and how
        it got there is the host's decision, which is what this parameter says.

        ``pythonpath`` names where ``replen_runtime`` is imported from; the default
        is this checkout's package. A test that wants to prove a cell-written
        module on that path is never imported copies the package and points this
        at the copy.
        """
        self._out.mkdir(exist_ok=True)
        child_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", str(self.root)),
            "PYTHONPATH": str(pythonpath if pythonpath is not None else PACKAGE_ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            # The same path decision the kernel makes in `crates/replen-cli/src/run.rs`:
            # the working directory is the fixture the cell can write, so a
            # cell-written module there must not be on the import path.
            "PYTHONSAFEPATH": "1",
        }
        if bool(env):
            child_env.update(env)
        argv = [self._python, "-P", "-m", "replen_runtime"]
        if preload:
            argv = [
                self._python,
                "-P",
                "-c",
                "import " + ", ".join(preload) + "\n"
                "from replen_runtime.runtime import main\n"
                "raise SystemExit(main())",
            ]
        self._log.write_bytes(b"")
        with self._log.open("wb") as log:
            self._child = subprocess.Popen(
                argv,
                cwd=self.root,
                env=child_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
            )
        ready = self.read_frame()
        if ready.get("event") != "ready":
            raise AssertionError(f"the first frame is not `ready`: {ready}")
        return self

    def stop(self) -> None:
        """Drain the runtime and check that it left on its own."""
        if self._child is None:
            return
        self.send({"type": "shutdown"})
        frame = self.read_frame()
        if frame.get("event") != "exit":
            raise AssertionError(f"expected `exit`, got {frame}")
        code = self._child.wait(timeout=FRAME_TIMEOUT)
        if code != 0:
            raise AssertionError(
                f"the runtime exited with {code}: {self.stderr_tail()}"
            )
        self._close_pipes()
        self._child = None

    def _close_pipes(self) -> None:
        """Close the child's pipe ends after it has exited."""
        if self._child is None:
            return
        for pipe in (self._child.stdin, self._child.stdout):
            if pipe is not None:
                pipe.close()

    def kill(self) -> None:
        """Kill the runtime the way a lost daemon would: no shutdown, no drain."""
        if self._child is None:
            return
        self._child.send_signal(signal.SIGKILL)
        self._child.wait(timeout=FRAME_TIMEOUT)
        self._close_pipes()
        self._child = None

    def stderr_tail(self) -> str:
        """Return what the runtime wrote on its own stderr, for a failure message."""
        try:
            return self._log.read_bytes().decode("utf-8", "replace")[-2000:]
        except OSError:
            return ""

    def close(self) -> None:
        """Leave the runtime stopped, however it has to.

        A test that already called :meth:`stop` or :meth:`kill` has nothing left
        to do. A test that failed mid-cell leaves a runtime that is still serving,
        and the fixture's job is to end it rather than to leak it.
        """
        if self._child is None:
            return
        try:
            self.stop()
        except AssertionError, OSError, subprocess.TimeoutExpired:
            self.kill()

    # ---------------------------------------------------------------- frames

    def send(self, frame: dict[str, object]) -> None:
        """Write one request frame."""
        line = json.dumps(frame, ensure_ascii=True, separators=(",", ":"))
        self.send_raw(line)

    def send_raw(self, line: str) -> None:
        """Write one line the encoder did not produce, for a repair test."""
        if self._child is None or self._child.stdin is None:
            raise AssertionError("the runtime is not running")
        self._child.stdin.write(line.encode("ascii") + b"\n")
        self._child.stdin.flush()

    def read_frame(self, timeout: float = FRAME_TIMEOUT) -> Frame:
        """Read the next frame, or fail the test after ``timeout``."""
        deadline = time.monotonic() + timeout
        while True:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                line, self._buffer = self._buffer[:newline], self._buffer[newline + 1 :]
                return json.loads(line)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(
                    f"no frame within {timeout}s; buffer={self._buffer!r}; "
                    f"stderr={self.stderr_tail()!r}"
                )
            self._fill(remaining)

    def _fill(self, timeout: float) -> None:
        if self._child is None or self._child.stdout is None:
            raise AssertionError("the runtime is not running")
        with selectors.DefaultSelector() as selector:
            selector.register(self._child.stdout, selectors.EVENT_READ)
            if not selector.select(timeout):
                return
        chunk = os.read(self._child.stdout.fileno(), 65536)
        if not chunk:
            raise AssertionError(f"the runtime closed its stream: {self.stderr_tail()}")
        self._buffer += chunk

    def expect_done(self, cell_id: str) -> Frame:
        """Read until the `done` frame for ``cell_id``, keeping the facts it sent.

        The notices and the display facts a cell produced arrive before its
        `done`, so they are collected here rather than being left in the stream
        for the next read to trip over. `self.notices` is what the cell said on
        stderr and `self.displays` is what it showed.
        """
        self.notices = []
        self.displays = []
        while True:
            frame = self.read_frame()
            if frame.get("event") == "done" and frame.get("id") == cell_id:
                return frame
            if frame.get("event") == "stderr" and frame.get("id") == cell_id:
                self.notices.append(frame)
                continue
            if frame.get("event") == "display" and frame.get("id") == cell_id:
                self.displays.append(frame)
                continue
            if frame.get("event") in {"snapshot", "restored", "exit"}:
                raise AssertionError(f"expected `done`, got {frame}")

    def next_request_id(self, prefix: str) -> str:
        """Return the next request id, prefixed by the operation's name."""
        self._requests += 1
        return f"{prefix}-{self._requests}"

    # ------------------------------------------------------------ operations

    def cell_paths(self) -> tuple[Path, Path, str]:
        """Create the next cell's directory and files, as the host does."""
        self._cells += 1
        directory = self._out / str(self._cells)
        directory.mkdir(parents=True, exist_ok=True)
        stdout = directory / "stdout.txt"
        stderr = directory / "stderr.txt"
        stdout.write_bytes(b"")
        stderr.write_bytes(b"")
        return stdout, stderr, f"cell-{self._cells}"

    def execute(self, code: str) -> Frame:
        """Run one cell and return its `done` frame."""
        stdout, stderr, cell_id = self.cell_paths()
        self.send(
            {
                "type": "execute",
                "id": cell_id,
                "code": code,
                "stdout": str(stdout),
                "stderr": str(stderr),
            }
        )
        return self.expect_done(cell_id)

    def snapshot(self, path: Path) -> Frame:
        """Write the namespace to ``path``, and record the identity it reports."""
        request_id = self.next_request_id("snapshot")
        self.send({"type": "snapshot", "id": request_id, "path": str(path)})
        frame = self.expect_event("snapshot", request_id)
        identity = frame.get("identity")
        if frame.get("status") == "ok" and isinstance(identity, str):
            self._snapshots[str(path)] = identity
        return frame

    def restore(self, path: Path, identity: str | None = None) -> Frame:
        """Read a namespace back, naming the file the snapshot reported.

        The kernel records the identity a snapshot reply carries and sends it on
        the restore, because the path between the two requests is a name a cell
        can replace. A host that recorded nothing has nothing to send and
        refuses rather than asking the runtime to read whatever the name means;
        ``identity`` is for a snapshot a *different* process wrote, and it is
        always the value that process's frame reported.
        """
        recorded = identity or self._snapshots.get(str(path))
        if not bool(recorded):
            raise AssertionError(
                f"no identity recorded for {path}: a restore names the file a "
                "snapshot reported, not whatever the path means now"
            )
        request_id = self.next_request_id("restore")
        self.send(
            {
                "type": "restore",
                "id": request_id,
                "path": str(path),
                "identity": recorded,
            }
        )
        return self.expect_event("restored", request_id)

    def expect_event(self, event: str, request_id: str) -> Frame:
        """Read until the frame named by ``event`` and ``request_id`` arrives."""
        while True:
            frame = self.read_frame()
            if frame.get("event") == event and frame.get("id") == request_id:
                return frame
            if frame.get("event") == "protocol_error":
                raise AssertionError(f"the runtime refused a request: {frame}")
