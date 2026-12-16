"""A single live page per capture. Only the worker touches Playwright."""
from __future__ import annotations

import asyncio
import json
import time
from base64 import b64encode
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from lookyloo_models import InteractiveAction, interactive_action
from playwright.async_api import Error as BrowserError, TimeoutError as BrowserTimeout
from redis import Redis
from redis.client import Pipeline

from .actions import PageActions

_T = TypeVar('_T')


class InteractiveError(Exception):
    def __init__(self, message: str, status: int = 409) -> None:
        super().__init__(message)
        self.status = status


class SessionAborted(Exception):
    pass


# Check state, reserve the command ID and append atomically with respect to
# finish/abort and concurrent requests handled by other web server processes.
_SUBMIT = """
local state = redis.call('HGET', KEYS[1], 'status')
if state ~= 'ready' then return 'Session is not ready' end
if redis.call('LLEN', KEYS[2]) >= 32 then return 'Queue full' end
if redis.call('SADD', KEYS[3], ARGV[1]) == 0 then return 'Duplicate command ID' end
redis.call('RPUSH', KEYS[2], ARGV[2])
local ttl = redis.call('PTTL', KEYS[1])
redis.call('PEXPIRE', KEYS[2], ttl)
redis.call('PEXPIRE', KEYS[3], ttl)
return ''
"""

_TRANSITION = """
local state = redis.call('HGET', KEYS[1], 'status')
if state ~= ARGV[1] and state ~= ARGV[2] then return 0 end
redis.call('HSET', KEYS[1], 'status', ARGV[3])
if ARGV[3] == 'finishing' then
    redis.call('RPUSH', KEYS[2], 'finish')
    redis.call('PEXPIRE', KEYS[2], redis.call('PTTL', KEYS[1]))
end
return 1
"""


class InteractiveSession:
    """Short-lived correlated replies and a FIFO mailbox for one capture."""

    def __init__(self, redis: Redis[bytes], uuid: str) -> None:
        self.redis = redis
        self.uuid = uuid
        self.key = f'lacus:interactive:{uuid}'
        self.queue = f'{self.key}:commands'
        self.seen = f'{self.key}:seen'

    def create(self, pipe: Pipeline[bytes], ttl: int) -> None:
        pipe.hset(self.key, mapping={'status': 'starting', 'created_at': int(time.time())})
        pipe.expire(self.key, ttl)

    def metadata(self) -> dict[str, Any] | None:
        values = self.redis.hgetall(self.key)
        if not values:
            return None
        return {'uuid': self.uuid, 'status': values[b'status'].decode(),
                'created_at': int(values[b'created_at']),
                'expires_at': int(values[b'expires_at']) if b'expires_at' in values else None}

    def transition(self, status: str, expected: str, other: str | None = None) -> None:
        if not self.redis.execute_command("EVAL", _TRANSITION, 2, self.key, self.queue, expected, other or expected, status):
            raise InteractiveError(f'Cannot enter {status} from the current session state')

    def request_finish(self) -> None:
        self.transition('finishing', 'ready')

    def request_abort(self) -> None:
        self.transition('aborting', 'starting', 'ready')

    def close(self, pipe: Pipeline[bytes], status: str, ttl: int) -> None:
        pipe.delete(self.queue, self.seen)
        pipe.hset(self.key, 'status', status)
        pipe.expire(self.key, ttl)

    def execute(self, action: InteractiveAction) -> dict[str, Any]:
        """Web process only. The timeout includes time waiting in the FIFO."""
        timeout = action.timeout_ms / 1000
        message = json.dumps([time.time() + timeout, action.model_dump(mode='json', exclude_none=True)])
        error = self.redis.execute_command("EVAL", _SUBMIT, 3, self.key, self.queue, self.seen, action.command_id, message)
        if error:
            raise InteractiveError(error.decode())
        # Leave time for the worker to return its timeout error. Never resubmit.
        deadline = time.monotonic() + timeout + 2
        while time.monotonic() < deadline:
            reply = self.redis.blpop(f'{self.key}:result:{action.command_id}', timeout=1)
            if reply:
                return json.loads(reply[1])
            if self.redis.hget(self.key, 'status') not in (b'ready', b'finishing'):
                raise InteractiveError('Session ended before a result was received')
        raise InteractiveError('Command timed out, outcome unknown', 504)

    async def serve(self, actions: PageActions) -> None:
        try:
            self.transition('ready', 'starting')
        except InteractiveError:
            if self.redis.hget(self.key, 'status') == b'aborting':
                raise SessionAborted() from None
            raise
        while True:
            data = self.redis.lpop(self.queue)
            if data is None:
                if actions.page.is_closed():
                    raise InteractiveError('Browser page closed')
                await asyncio.sleep(.05)
                continue
            if data == b'finish':
                return
            if self.redis.hget(self.key, 'status') == b'aborting':
                raise SessionAborted()
            deadline, payload = json.loads(data)
            command = interactive_action.validate_python(payload)
            reply: dict[str, Any] = {'command_id': command.command_id, 'success': False}
            try:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError
                # Apply the deadline to Playwright itself as well as the Python task.
                # A cancelled coroutine alone can leave a pending click in the driver.
                actions.page.set_default_timeout(max(1, int(remaining * 1000)))
                async with asyncio.timeout(remaining):
                    value = await actions.run(command)
                if isinstance(value, bytes):
                    reply['encoding'] = 'base64'
                    value = b64encode(value).decode('ascii')
                reply.update(success=True, result=value)
            except (TimeoutError, BrowserTimeout):
                reply['error'] = 'Action timed out'
                reply['timeout'] = True
            except (ValueError, BrowserError) as exc:
                reply['error'] = str(exc).partition('\n')[0][:512] or 'Browser action failed'
            key = f'{self.key}:result:{command.command_id}'
            with self.redis.pipeline() as pipe:
                pipe.rpush(key, json.dumps(reply))
                pipe.expire(key, 30)
                pipe.execute()

    async def run(self, lifetime: int, capture: Callable[[], Awaitable[_T]]) -> _T:
        """Abort must also interrupt a slow navigation or wait_for_selector."""
        if self.redis.hget(self.key, 'status') == b'aborting':
            raise SessionAborted()
        self.redis.hset(self.key, 'expires_at', int(time.time()) + lifetime)
        self.redis.expire(self.key, lifetime + 60)
        task = asyncio.ensure_future(capture())
        try:
            async with asyncio.timeout(lifetime):
                while not task.done():
                    await asyncio.wait({task}, timeout=.2)
                    if self.redis.hget(self.key, 'status') in (None, b'aborting'):
                        raise SessionAborted()
                return task.result()
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
