import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from lookyloo_models import interactive_action
from playwright.async_api import Page
from lacuscore.actions import PageActions
from lacuscore.interactive import InteractiveSession, SessionAborted


def test_reject_goto_before_browser_navigation() -> None:
    page = Mock(spec=Page)
    validate = AsyncMock(side_effect=ValueError('Destination rejected'))
    actions = PageActions(page, validate)
    action = interactive_action.validate_python({'action': 'goto', 'url': 'https://example.test/'})
    with pytest.raises(ValueError, match='Destination rejected'):
        asyncio.run(actions.run(action))
    validate.assert_awaited_once_with('https://example.test/')
    page.goto.assert_not_called()


def test_viewport_click() -> None:
    page = Mock(spec=Page)
    page.mouse.click = AsyncMock()
    page.evaluate = AsyncMock(return_value=[300, 160])
    actions = PageActions(page, AsyncMock())
    click = interactive_action.validate_python({'action': 'click', 'x': 50, 'y': 35})
    asyncio.run(actions.run(click))
    with pytest.raises(ValueError, match='outside the viewport'):
        asyncio.run(actions.run(click.model_copy(update={'y': 160})))
    page.mouse.click.assert_awaited_once_with(50, 35)


def test_resize_before_click() -> None:
    page = Mock(spec=Page)
    target = page.locator.return_value
    target.scroll_into_view_if_needed = AsyncMock()
    target.screenshot = AsyncMock(return_value=b'png')
    target.evaluate = AsyncMock(side_effect=[[100, 100, 2, 2, 2, 2, 100, 100],
                                             [150, 100, 2, 2, 2, 2, 150, 100]])
    actions = PageActions(page, AsyncMock())
    asyncio.run(actions.run(interactive_action.validate_python({'action': 'screenshot_element', 'selector': '#area'})))
    with pytest.raises(ValueError, match='dimensions'):
        asyncio.run(actions.run(interactive_action.validate_python(
            {'action': 'click', 'selector': '#area', 'x': 20, 'y': 30})))
    target.click.assert_not_called()


def test_aborted_before_browser_launch() -> None:
    redis = Mock()
    redis.hget.return_value = b'aborting'
    session = InteractiveSession(redis, 'test')
    launch = AsyncMock()
    with pytest.raises(SessionAborted):
        asyncio.run(session.run(5, launch))
    launch.assert_not_called()
