from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from zuv._process import NativeProcess, NativeSubprocessTransport

pytestmark = pytest.mark.anyio


async def test_subprocess_exec_with_all_pipes() -> None:
    payload = b"hello" * (1 << 18)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import sys; data = sys.stdin.buffer.read(); sys.stdout.buffer.write(data.upper()); sys.stderr.write('err')",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate(payload)
    assert process.returncode == 0
    assert stdout == payload.upper()
    assert stderr == b"err"
    assert isinstance(process._transport, NativeSubprocessTransport)


async def test_subprocess_shell() -> None:
    process = await asyncio.create_subprocess_shell(
        "printf shell",
        stdout=asyncio.subprocess.PIPE,
    )
    stdout, _stderr = await process.communicate()
    assert process.returncode == 0
    assert stdout == b"shell"


async def test_subprocess_env_cwd_and_merged_stderr(tmp_path: Path) -> None:
    env = {**os.environ, "ZUV_CHILD_VALUE": "native"}
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import os,sys; print(os.getcwd()); print(os.environ['ZUV_CHILD_VALUE']); print('err', file=sys.stderr)",
        cwd=tmp_path,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    stdout, stderr = await process.communicate()
    assert process.returncode == 0
    assert stderr is None
    assert set(stdout.decode().splitlines()) == {str(tmp_path), "native", "err"}


async def test_subprocess_signal_returncode() -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import time; time.sleep(60)",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    process.send_signal(signal.SIGTERM)
    assert await process.wait() == -signal.SIGTERM


async def test_subprocess_terminate_and_kill() -> None:
    for method, expected in (("terminate", signal.SIGTERM), ("kill", signal.SIGKILL)):
        process = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(60)")
        native = process._transport._proc
        assert native.poll() is None
        getattr(native, method)()
        assert await process.wait() == -expected


async def test_subprocess_executable_session_and_file_stdio(tmp_path: Path) -> None:
    output = tmp_path / "output"
    with output.open("wb") as stream:
        process = await asyncio.create_subprocess_exec(
            "python-alias",
            "-c",
            "import os; print(os.getsid(0))",
            executable=sys.executable,
            start_new_session=True,
            stdout=stream,
        )
        assert await process.wait() == 0
    assert int(output.read_text()) != os.getsid(0)


async def test_subprocess_integer_stdio() -> None:
    with tempfile.TemporaryFile() as output:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "print('fd')",
            stdout=output.fileno(),
        )
        assert await process.wait() == 0
        output.seek(0)
        assert output.read() == b"fd\n"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"creationflags": 1},
        {"startupinfo": object()},
        {"pass_fds": (1,)},
        {"preexec_fn": lambda: None},
    ],
)
async def test_subprocess_rejects_unsupported_options(kwargs: dict[str, Any]) -> None:
    with pytest.raises(NotImplementedError, match="native subprocess does not support"):
        await asyncio.create_subprocess_exec(sys.executable, "-c", "pass", **kwargs)


async def test_subprocess_rejects_invalid_strings() -> None:
    with pytest.raises(ValueError, match="embedded null byte"):
        await asyncio.create_subprocess_exec(b"bad\0program")
    with pytest.raises(ValueError, match="illegal environment variable name"):
        await asyncio.create_subprocess_exec(sys.executable, "-c", "pass", env={"BAD=KEY": "value"})


def test_native_transport_rejects_empty_arguments() -> None:
    transport = object.__new__(NativeSubprocessTransport)
    transport._closed = True
    with pytest.raises(ValueError, match="may not be empty"):
        transport._start((), False, None, None, None, 0)


async def test_native_transport_flushes_early_exit_callbacks() -> None:
    loop = asyncio.get_running_loop()
    called: list[str] = []
    proc = object.__new__(NativeProcess)
    proc.parents = {}
    transport = object.__new__(NativeSubprocessTransport)
    transport._closed = True
    transport._proc = proc
    transport._loop = loop
    transport._protocol = asyncio.SubprocessProtocol()
    transport._pending_calls = [(called.append, ("exit",))]
    transport._pipes = {}
    transport._pipes_connected = False

    await transport._connect_pipes(None)
    await asyncio.sleep(0)
    assert called == ["exit"]
    assert transport._pipes_connected


async def test_native_transport_reports_pipe_connection_failure() -> None:
    class BrokenLoop:
        def create_future(self) -> asyncio.Future[None]:
            return asyncio.get_running_loop().create_future()

        def _attach_transport(self, *_args: Any) -> None:
            raise RuntimeError("attach failed")

    proc = object.__new__(NativeProcess)
    proc.parents = {0: object()}  # type: ignore[dict-item]
    transport = object.__new__(NativeSubprocessTransport)
    transport._closed = True
    transport._proc = proc
    transport._loop = BrokenLoop()
    waiter = asyncio.get_running_loop().create_future()

    await transport._connect_pipes(waiter)
    with pytest.raises(RuntimeError, match="attach failed"):
        waiter.result()

    proc = object.__new__(NativeProcess)
    proc.parents = {0: object()}  # type: ignore[dict-item]
    transport = object.__new__(NativeSubprocessTransport)
    transport._closed = True
    transport._proc = proc
    transport._loop = BrokenLoop()
    cancelled_waiter = asyncio.get_running_loop().create_future()
    cancelled_waiter.cancel()
    await transport._connect_pipes(cancelled_waiter)


async def test_native_transport_propagates_process_setup_interrupt() -> None:
    class InterruptedLoop:
        def create_future(self) -> asyncio.Future[None]:
            return asyncio.get_running_loop().create_future()

        def _attach_transport(self, *_args: Any) -> None:
            raise KeyboardInterrupt

    proc = object.__new__(NativeProcess)
    proc.parents = {0: object()}  # type: ignore[dict-item]
    transport = object.__new__(NativeSubprocessTransport)
    transport._closed = True
    transport._proc = proc
    transport._loop = InterruptedLoop()

    with pytest.raises(KeyboardInterrupt):
        await transport._connect_pipes(None)


async def test_subprocess_start_failure() -> None:
    with pytest.raises(FileNotFoundError):
        await asyncio.create_subprocess_exec("/definitely/not/a/program")


async def test_connect_read_pipe() -> None:
    loop = asyncio.get_running_loop()
    read_fd, write_fd = os.pipe()
    received = loop.create_future()

    class Protocol(asyncio.Protocol):
        def data_received(self, data: bytes) -> None:
            received.set_result(data)

    read_pipe = os.fdopen(read_fd, "rb", buffering=0)
    try:
        transport, _protocol = await loop.connect_read_pipe(Protocol, read_pipe)
        os.write(write_fd, b"pipe")
        assert await received == b"pipe"
        transport.close()
    finally:
        os.close(write_fd)


async def test_connect_write_pipe() -> None:
    loop = asyncio.get_running_loop()
    read_fd, write_fd = os.pipe()
    write_pipe = os.fdopen(write_fd, "wb", buffering=0)
    try:
        transport, _protocol = await loop.connect_write_pipe(asyncio.Protocol, write_pipe)
        transport.write(b"pipe")
        assert await asyncio.to_thread(os.read, read_fd, 4) == b"pipe"
        transport.close()
    finally:
        os.close(read_fd)


async def test_private_writer_aliases_match_asyncio_pipe_transport_contract() -> None:
    loop = asyncio.get_running_loop()
    read_fd, write_fd = os.pipe()
    try:
        loop._add_writer(write_fd, lambda: None)
        assert loop._remove_writer(write_fd)
    finally:
        os.close(read_fd)
        os.close(write_fd)
