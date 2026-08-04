from __future__ import annotations

import asyncio
import os
import signal
import socket
import subprocess
from asyncio import base_subprocess
from collections.abc import Mapping, Sequence
from typing import Any, cast

from . import _zuv


class NativeProcess:
    """The small Popen-shaped surface `BaseSubprocessTransport` needs."""

    def __init__(self, handle: object, parents: dict[int, socket.socket]) -> None:
        self._handle = handle
        self.parents = parents
        self.pid = _zuv._process_pid(handle)
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def send_signal(self, sig: int) -> None:
        _zuv._process_kill(self._handle, sig)

    def terminate(self) -> None:
        self.send_signal(signal.SIGTERM)

    def kill(self) -> None:
        self.send_signal(signal.SIGKILL)


class NativeSubprocessTransport(base_subprocess.BaseSubprocessTransport):
    """Asyncio's protocol contract over `uv_process_t` and native pipe transports."""

    def _start(
        self,
        args: str | bytes | Sequence[str | bytes],
        shell: bool,
        stdin: Any,
        stdout: Any,
        stderr: Any,
        bufsize: int,
        **kwargs: Any,
    ) -> None:
        del bufsize
        executable = kwargs.pop("executable", None)
        env = kwargs.pop("env", None)
        cwd = kwargs.pop("cwd", None)
        start_new_session = kwargs.pop("start_new_session", False)
        creationflags = kwargs.pop("creationflags", 0)
        startupinfo = kwargs.pop("startupinfo", None)
        pass_fds = kwargs.pop("pass_fds", ())
        if creationflags or startupinfo is not None or pass_fds:
            raise NotImplementedError(
                "native subprocess does not support non-default creationflags, startupinfo or pass_fds"
            )
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise NotImplementedError(f"native subprocess does not support: {names}")

        argv: tuple[bytes, ...]
        if shell:
            argv = (b"/bin/sh", b"-c", _as_bytes(args))
        else:
            assert not isinstance(args, (str, bytes))
            argv = tuple(_as_bytes(arg) for arg in args)
        if not argv:
            raise ValueError("program arguments may not be empty")
        file = _as_bytes(executable) if executable is not None else argv[0]
        environ = None if env is None else tuple(_environment(env))
        directory = None if cwd is None else _as_bytes(cwd)

        parents: dict[int, socket.socket] = {}
        child_fds: dict[int, int] = {}
        owned: list[socket.socket | int] = []
        try:
            for fd, value in ((0, stdin), (1, stdout)):
                child_fds[fd] = _stdio_fd(fd, value, parents, owned)
            if stderr == subprocess.STDOUT:
                child_fds[2] = child_fds[1]
            else:
                child_fds[2] = _stdio_fd(2, stderr, parents, owned)

            flags = _zuv.PROCESS_DETACHED if start_new_session else 0
            handle = cast(Any, self._loop)._spawn_process(
                self._process_exited,
                file,
                argv,
                environ,
                directory,
                flags,
                (child_fds[0], child_fds[1], child_fds[2]),
            )
            self._proc = cast(Any, NativeProcess(handle, parents))
        finally:
            for resource in owned:
                if isinstance(resource, int):
                    os.close(resource)
                else:
                    resource.close()

    async def _connect_pipes(self, waiter: asyncio.Future[None] | None) -> None:
        try:
            proc = self._proc
            loop = self._loop
            assert isinstance(proc, NativeProcess)

            for fd, protocol_type in (
                (0, base_subprocess.WriteSubprocessPipeProto),
                (1, base_subprocess.ReadSubprocessPipeProto),
                (2, base_subprocess.ReadSubprocessPipeProto),
            ):
                parent = proc.parents.pop(fd, None)
                if parent is None:
                    continue
                protocol = protocol_type(self, fd)
                connected = loop.create_future()
                loop._attach_transport(parent, protocol, connected, None)
                await connected
                self._pipes[fd] = protocol

            loop.call_soon(self._protocol.connection_made, self)
            for callback, data in self._pending_calls:
                loop.call_soon(callback, *data)
            self._pending_calls = None
        except SystemExit, KeyboardInterrupt:
            raise
        except BaseException as exc:
            if waiter is not None and not waiter.cancelled():
                waiter.set_exception(exc)
        else:
            if waiter is not None and not waiter.cancelled():
                waiter.set_result(None)
            self._pipes_connected = True


def _as_bytes(value: Any) -> bytes:
    encoded = os.fsencode(value)
    if b"\0" in encoded:
        raise ValueError("embedded null byte")
    return encoded


def _environment(env: Mapping[Any, Any]) -> list[bytes]:
    values: list[bytes] = []
    for key, value in env.items():
        key_bytes = _as_bytes(key)
        if b"=" in key_bytes:
            raise ValueError("illegal environment variable name")
        values.append(key_bytes + b"=" + _as_bytes(value))
    return values


def _stdio_fd(
    target: int,
    value: Any,
    parents: dict[int, socket.socket],
    owned: list[socket.socket | int],
) -> int:
    if value == subprocess.PIPE:
        parent, child = socket.socketpair()
        for sock in (parent, child):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 * 1024)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 64 * 1024)
        parent.setblocking(False)
        parents[target] = parent
        owned.append(child)
        return child.fileno()
    if value == subprocess.DEVNULL:
        flags = os.O_RDONLY if target == 0 else os.O_WRONLY
        fd = os.open(os.devnull, flags)
        owned.append(fd)
        return fd
    if value is None:
        return target
    if isinstance(value, int):
        return value
    return int(value.fileno())
