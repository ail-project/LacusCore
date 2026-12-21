import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from lookyloo_models import InteractiveBatch
from lacuscore.interactive import InteractiveSession, SessionAborted


def test_aborted_before_browser_launch() -> None:
    redis = Mock()
    redis.hget.return_value = b'aborting'
    session = InteractiveSession(redis, 'test')
    launch = AsyncMock()
    with pytest.raises(SessionAborted):
        asyncio.run(session.run(5, launch))
    launch.assert_not_called()


def test_batch_uses_one_queue_entry_and_one_reply() -> None:
    redis = Mock()
    redis.execute_command.return_value = None
    redis.blpop.return_value = (b'key', b'{"success": true}')
    session = InteractiveSession(redis, 'session')
    batch = InteractiveBatch.model_validate({'commands': [
        {'action': 'get_html', 'command_id': 'a'}, {'action': 'screenshot', 'command_id': 'b'}
    ]})
    assert session.execute(batch) == {'success': True}
    redis.execute_command.assert_called_once()
    assert redis.execute_command.call_args.args[-2:] == ('a', 'b')
    redis.blpop.assert_called_once_with('lacus:interactive:session:result:a', timeout=1)
