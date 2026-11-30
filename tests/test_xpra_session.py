import errno
import os
import subprocess
from contextlib import suppress
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from lacuscore.xpra_session import XpraSessionManager


def test_failed_spawn_closes_display_pipe(tmp_path: Path) -> None:
    with patch.dict(os.environ, {'XDG_RUNTIME_DIR': str(tmp_path)}):
        manager = XpraSessionManager(Mock())
    read_fd, write_fd = os.pipe()

    try:
        with (
            patch('lacuscore.xpra_session.os.pipe', return_value=(read_fd, write_fd)),
            patch('lacuscore.xpra_session.subprocess.Popen', side_effect=PermissionError),
            pytest.raises(PermissionError),
        ):
            manager.start_session(session_name='failed-spawn', ttl=30)

        for fd in (read_fd, write_fd):
            with pytest.raises(OSError) as error:
                os.fstat(fd)
            assert error.value.errno == errno.EBADF
    finally:
        for fd in (read_fd, write_fd):
            with suppress(OSError):
                os.close(fd)


def test_missing_socket_terminates_and_reaps_child(tmp_path: Path) -> None:
    with patch.dict(os.environ, {'XDG_RUNTIME_DIR': str(tmp_path)}):
        manager = XpraSessionManager(Mock())
    process = Mock(spec=subprocess.Popen)
    process.wait.side_effect = [subprocess.TimeoutExpired('xpra', 5), 0]

    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, b'14\n')
        with (
            patch('lacuscore.xpra_session.os.pipe', return_value=(read_fd, write_fd)),
            patch('lacuscore.xpra_session.subprocess.Popen', return_value=process),
            patch.object(manager, '_wait_for_socket_creation', return_value=False),
            pytest.raises(RuntimeError, match='did not create its unix socket'),
        ):
            manager.start_session(session_name='missing-socket', ttl=30)
    finally:
        for fd in (read_fd, write_fd):
            with suppress(OSError):
                os.close(fd)

    process.terminate.assert_called_once()
    process.kill.assert_called_once()
    assert process.wait.call_count == 2
