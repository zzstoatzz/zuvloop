from __future__ import annotations

import io
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from . import _zuvloop

if TYPE_CHECKING:
    from ._connect import ConnectionOperations

_DEVNULL = -3
_NAMES = ("stdin", "stdout", "stderr")

# glibc's posix_spawn is clone(CLONE_VM|CLONE_VFORK): no page-table copy, so its
# cost does not grow with the parent's heap. libuv only takes that path on
# macOS; on Linux uv_spawn forks, which costs milliseconds per spawn from a
# large parent. Spawning here and watching a pidfd keeps libuv out of it.
_PIDFD_SPAWN = sys.platform == "linux" and hasattr(os, "pidfd_open")


class Popen:
    """The surface `asyncio.BaseSubprocessTransport` expects, over `uv_spawn`.

    asyncio's transport talks to a `subprocess.Popen`: it reads `pid`, reads and
    writes `returncode`, calls `poll`, `send_signal`, `terminate` and `kill`, and
    takes the three pipe objects. Presenting that surface is what lets the whole
    of that transport work over a libuv process handle.
    """

    def __init__(
        self,
        loop: ConnectionOperations,
        args: list[str],
        *,
        executable: str | None = None,
        env: dict[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        stdin: Any = None,
        stdout: Any = None,
        stderr: Any = None,
        start_new_session: bool = False,
        startupinfo: None = None,
        creationflags: int = 0,
        pass_fds: Sequence[int] = (),
        on_exit: Callable[[int], object],
        **unsupported: Any,
    ) -> None:
        if startupinfo is not None:
            raise ValueError("startupinfo is not supported by zuvloop's subprocess transport")
        if creationflags:
            raise ValueError("creationflags is not supported by zuvloop's subprocess transport")
        if pass_fds:
            raise ValueError("pass_fds is not supported by zuvloop's subprocess transport")
        if unsupported:
            name = next(iter(unsupported))
            raise ValueError(f"{name} is not supported by zuvloop's subprocess transport")

        self.stdin: io.BufferedWriter | None = None
        self.stdout: io.BufferedReader | None = None
        self.stderr: io.BufferedReader | None = None
        self.returncode: int | None = None
        self.pid: int = -1
        self._on_exit = on_exit
        self._loop = loop
        self._pidfd = -1

        child_fds: list[int] = []
        try:
            for index, request in enumerate((stdin, stdout, stderr)):
                child, mine = _open_stream(index, request, child_fds)
                child_fds.append(child)
                if mine is not None:
                    # Wrapping the descriptor hands it to the file object, which
                    # is what closes it from here.
                    setattr(self, _NAMES[index], open(mine, "wb" if index == 0 else "rb", 0))

            self._handle = None
            if _PIDFD_SPAWN:
                try:
                    self._spawn_pidfd(loop, args, executable, env, cwd, child_fds, start_new_session)
                except NotImplementedError:
                    # A libc without posix_spawn_file_actions_addchdir_np; the
                    # fork path can still honor cwd.
                    self._handle = self._spawn_uv(loop, args, executable, env, cwd, child_fds, start_new_session)
            else:
                self._handle = self._spawn_uv(loop, args, executable, env, cwd, child_fds, start_new_session)
        except BaseException:
            for opened in (self.stdin, self.stdout, self.stderr):
                if opened is not None:
                    opened.close()
            raise
        finally:
            # libuv dups what it inherits, so our copies of the child's ends are
            # closed either way. Leaving them open would hold a pipe that only
            # the child should still have.
            for fd in child_fds:
                if fd >= 0:
                    os.close(fd)

        if self._handle is not None:
            self.pid = self._handle.get_pid()

    def _spawn_uv(
        self,
        loop: ConnectionOperations,
        args: list[str],
        executable: str | None,
        env: dict[str, str] | None,
        cwd: str | os.PathLike[str] | None,
        child_fds: list[int],
        start_new_session: bool,
    ) -> Any:
        flags = _zuvloop.PROCESS_DETACHED if start_new_session else 0
        return loop._spawn_process(
            executable or args[0],
            args,
            None if env is None else [f"{k}={v}" for k, v in env.items()],
            None if cwd is None else os.fspath(cwd),
            child_fds,
            flags,
            0,
            0,
            self._exited,
        )

    def _spawn_pidfd(
        self,
        loop: ConnectionOperations,
        args: list[str],
        executable: str | None,
        env: dict[str, str] | None,
        cwd: str | os.PathLike[str] | None,
        child_fds: list[int],
        start_new_session: bool,
    ) -> None:
        if sys.platform != "linux":  # pragma: no cover - guarded by _PIDFD_SPAWN
            raise AssertionError("pidfd spawn is Linux-only")
        # The environment is always materialized: _spawn_posix takes no
        # "inherit" spelling, and building it here keeps that explicit.
        environment = os.environ if env is None else env
        self.pid = loop._spawn_posix(
            executable or args[0],
            args,
            [f"{k}={v}" for k, v in environment.items()],
            None if cwd is None else os.fspath(cwd),
            child_fds[0],
            child_fds[1],
            child_fds[2],
            start_new_session,
        )
        self._pidfd = os.pidfd_open(self.pid)
        loop.add_reader(self._pidfd, self._pidfd_ready)

    def _pidfd_ready(self) -> None:
        pid, status = os.waitpid(self.pid, os.WNOHANG)
        if pid == 0:  # not our child's exit; keep watching
            return
        self._loop.remove_reader(self._pidfd)
        os.close(self._pidfd)
        self._pidfd = -1
        self._exited(os.waitstatus_to_exitcode(status))

    def _exited(self, returncode: int) -> None:
        self.returncode = returncode
        self._on_exit(returncode)

    def poll(self) -> int | None:
        return self.returncode

    def send_signal(self, signum: int) -> None:
        if self._handle is not None:
            self._handle.send_signal(signum)
            return
        if sys.platform != "linux":  # pragma: no cover - guarded by _PIDFD_SPAWN
            raise AssertionError("pidfd spawn is Linux-only")
        if self.returncode is not None or self._pidfd < 0:
            # Signalling an exited child is a no-op, never a stray-pid signal.
            return
        signal.pidfd_send_signal(self._pidfd, signum)

    def kill(self) -> None:
        # `BaseSubprocessTransport.close()` reaches for this on a child that is
        # still running.
        self.send_signal(signal.SIGKILL)


def _open_stream(index: int, request: Any, child_fds: list[int]) -> tuple[int, int | None]:
    """Returns the descriptor the child inherits, and ours if there is one.

    `child_fds` holds what the earlier streams resolved to, which is what lets a
    redirected stderr follow the child's stdout wherever it was pointed.
    """
    if request is None:
        return -1 if index == 0 else _dup_std(index), None
    if request == subprocess.DEVNULL or request == _DEVNULL:
        return os.open(os.devnull, os.O_RDONLY if index == 0 else os.O_WRONLY), None
    if request == subprocess.PIPE:
        read_fd, write_fd = os.pipe()
        # Only the child's end may be inheritable. If our end leaked into the
        # child (as it would on Linux, where uv_spawn leaves inheritable
        # descriptors open), the child would hold a writer on its own stdin
        # pipe and never see EOF.
        child_fd, our_fd = (read_fd, write_fd) if index == 0 else (write_fd, read_fd)
        os.set_inheritable(child_fd, True)
        return child_fd, our_fd
    if request == subprocess.STDOUT:
        # Whatever stdout resolved to, which is a pipe back to us whenever one
        # was asked for - never our own stdout unless the child inherited it.
        return os.dup(child_fds[1]), None
    fd = request if isinstance(request, int) else request.fileno()
    return os.dup(fd), None


def _dup_std(index: int) -> int:
    return os.dup(index)
