"""
Regression tests for terminal handoff between `run_in_terminal`,
`in_terminal()` and `Application.run_async()`.

These tests use the repository's pipe input fixture (`create_pipe_input`)
together with `DummyOutput`, so the whole handoff (including the event loop
reader callback) runs without a real terminal.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
from contextlib import asynccontextmanager
from typing import AsyncIterator

import pytest

from prompt_toolkit.application import Application, in_terminal, run_in_terminal
from prompt_toolkit.application.current import create_app_session
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import BufferControl
from prompt_toolkit.output import DummyOutput

if sys.platform != "win32":
    from prompt_toolkit.input.vt100 import _current_callbacks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _wait_for(predicate, timeout: float = 5.0, interval: float = 0.01) -> None:
    """Poll `predicate()` until it is true, or raise after `timeout`."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    raise AssertionError("Timed out waiting for condition.")


async def _wait_thread_event(event: threading.Event, timeout: float = 5.0) -> None:
    # Poll instead of `asyncio.to_thread` so that these tests also run on
    # Python 3.8 (which does not provide `asyncio.to_thread`).
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not event.is_set() and loop.time() < deadline:
        await asyncio.sleep(0.01)
    assert event.is_set(), "Timed out waiting for threading.Event."


@asynccontextmanager
async def _running_app() -> AsyncIterator[
    tuple[Application, Buffer, object, asyncio.Task]
]:
    """
    Create an `Application` backed by a pipe input and dummy output, run it as
    a task and clean it up when the scenario exits.
    """
    with create_pipe_input() as pipe_input:
        buffer = Buffer()
        app = Application(
            layout=Layout(Window(content=BufferControl(buffer=buffer))),
            input=pipe_input,
            output=DummyOutput(),
        )
        run_task = asyncio.create_task(app.run_async())

        await _wait_for(lambda: app._is_running and app.loop is not None)

        try:
            yield app, buffer, pipe_input, run_task
        finally:
            if not run_task.done():
                if not app.is_done:
                    with contextlib.suppress(Exception):
                        app.exit(result=None)
                with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError):
                    await asyncio.wait_for(run_task, timeout=5)

            if not run_task.done():
                run_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await run_task


def _prompt_callback_detached(app: Application, pipe_input: object) -> bool | None:
    """
    Return whether the prompt's input reader is currently detached.

    `_detached_input` stores `None` in `_current_callbacks` while the terminal
    is lent out. Returns `None` on platforms where this introspection is not
    available.
    """
    if sys.platform == "win32":
        return None
    loop = app.loop
    assert loop is not None
    return _current_callbacks.get((loop, pipe_input.fileno())) is None  # type: ignore[attr-defined]


def _assert_prompt_callback_state(
    app: Application, pipe_input: object, detached: bool
) -> None:
    """Assert the reader-callback slot state on POSIX; skip elsewhere."""
    if sys.platform != "win32":
        assert _prompt_callback_detached(app, pipe_input) is detached


# ---------------------------------------------------------------------------
# Basic return/exception behavior
# ---------------------------------------------------------------------------


def test_run_in_terminal_returns_value_and_exception() -> None:
    async def scenario() -> None:
        async with _running_app() as (app, _buffer, _inp, run_task):
            assert await run_in_terminal(lambda: 42) == 42
            assert await run_in_terminal(lambda: "hello", in_executor=True) == "hello"

            class Boom(Exception):
                pass

            def raise_boom() -> None:
                raise Boom("boom")

            with pytest.raises(Boom, match="boom"):
                await run_in_terminal(raise_boom)

            with pytest.raises(Boom, match="boom"):
                await run_in_terminal(raise_boom, in_executor=True)

            # A direct `in_terminal()` block propagates its exceptions too and
            # the queue remains usable afterwards.
            with pytest.raises(ValueError, match="block-boom"):
                async with in_terminal():
                    raise ValueError("block-boom")

            assert await run_in_terminal(lambda: "after") == "after"

            app.exit(result="done")
            assert await run_task == "done"

    asyncio.run(scenario())


def test_run_in_terminal_without_running_app_runs_directly() -> None:
    async def scenario() -> None:
        # A fresh AppSession has no running application.
        with create_app_session():
            assert await run_in_terminal(lambda: "direct", in_executor=True) == "direct"

            async with in_terminal():
                value = 7
            assert value == 7

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# FIFO ordering and cancellation while queued
# ---------------------------------------------------------------------------


def test_queue_is_fifo_and_cancelled_queued_operation_never_runs() -> None:
    async def scenario() -> None:
        async with _running_app() as (app, _buffer, _inp, run_task):
            order: list[str] = []

            a_started = threading.Event()
            a_release = threading.Event()
            b_ran = threading.Event()
            c_ran = threading.Event()

            def func_a() -> None:
                order.append("a-start")
                a_started.set()
                a_release.wait(10)
                order.append("a-end")

            def func_b() -> None:
                b_ran.set()
                order.append("b")

            def func_c() -> str:
                c_ran.set()
                order.append("c")
                return "c-result"

            # A takes over the terminal and blocks inside its thread.
            future_a = run_in_terminal(func_a, in_executor=True)
            await _wait_thread_event(a_started)

            # B and C queue behind A.
            future_b = run_in_terminal(func_b, in_executor=True)
            future_c = run_in_terminal(func_c, in_executor=True)
            handover = app._terminal_handover
            await _wait_for(lambda: len(handover._queue) == 2)

            # Cancel B before it ever takes over.
            future_b.cancel()
            with pytest.raises(asyncio.CancelledError):
                await future_b
            await asyncio.sleep(0.05)  # Let the cancellation callback settle.

            assert not b_ran.is_set()

            # Release A; C (not B) must take over next.
            a_release.set()
            assert await future_a is None

            assert await future_c == "c-result"
            await _wait_thread_event(c_ran)
            await handover.wait_until_idle()

            assert not b_ran.is_set()
            assert order == ["a-start", "a-end", "c"]

            app.exit()
            await run_task

    asyncio.run(scenario())


def test_direct_in_terminal_queued_task_cancellation_removes_it() -> None:
    async def scenario() -> None:
        async with _running_app() as (app, _buffer, _inp, run_task):
            active_started = threading.Event()
            active_release = threading.Event()

            def active_func() -> None:
                active_started.set()
                active_release.wait(10)

            future_active = run_in_terminal(active_func, in_executor=True)
            await _wait_thread_event(active_started)

            block_entered = asyncio.Event()

            async def queued_block() -> None:
                async with in_terminal():
                    block_entered.set()  # Must never be reached.

            queued_task = asyncio.create_task(queued_block())
            await _wait_for(lambda: len(app._terminal_handover._queue) == 1)

            # Cancel the task while its `__aenter__` is waiting for its turn.
            queued_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued_task

            assert not block_entered.is_set()

            # The queue is not wedged: releasing the active lease lets a new
            # block take over.
            active_release.set()
            await future_active
            await app._terminal_handover.wait_until_idle()

            ran: list[bool] = []

            async def next_block() -> None:
                async with in_terminal():
                    ran.append(True)

            await asyncio.wait_for(next_block(), timeout=5)
            assert ran == [True]

            app.exit()
            await run_task

    asyncio.run(scenario())


def test_run_in_terminal_and_in_terminal_share_fifo_queue() -> None:
    async def scenario() -> None:
        async with _running_app() as (app, _buffer, _inp, run_task):
            order: list[str] = []

            a_started = threading.Event()
            a_release = threading.Event()

            def func_a() -> None:
                order.append("a")
                a_started.set()
                a_release.wait(10)

            future_a = run_in_terminal(func_a, in_executor=True)
            await _wait_thread_event(a_started)

            async def block_b() -> None:
                async with in_terminal():
                    order.append("b")

            task_b = asyncio.create_task(block_b())
            handover = app._terminal_handover
            # Wait until block B has actually entered `in_terminal()` and is
            # queued, so that the enqueue order is B before C.
            await _wait_for(lambda: len(handover._queue) == 1)

            future_c = run_in_terminal(lambda: order.append("c") or "c")
            await _wait_for(lambda: len(handover._queue) == 2)

            a_release.set()
            await future_a
            await asyncio.wait_for(task_b, timeout=5)
            assert await future_c == "c"
            await handover.wait_until_idle()

            assert order == ["a", "b", "c"]

            app.exit()
            await run_task

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Cancellation of an already started executor operation: the terminal is only
# returned when the thread function actually finishes.
# ---------------------------------------------------------------------------


def test_cancel_started_executor_future_keeps_prompt_input_detached() -> None:
    async def scenario() -> None:
        with create_pipe_input() as pipe_input:
            buffer = Buffer()
            app = Application(
                layout=Layout(Window(content=BufferControl(buffer=buffer))),
                input=pipe_input,
                output=DummyOutput(),
            )
            run_task = asyncio.create_task(app.run_async())
            await _wait_for(lambda: app._is_running)

            try:
                thread_started = threading.Event()
                release_thread = threading.Event()

                def slow_foreground_operation() -> str:
                    # Simulates a foreground operation (e.g. an editor or a
                    # subprocess) still reading/writing the terminal.
                    thread_started.set()
                    release_thread.wait(timeout=10)
                    return "finished"

                future = run_in_terminal(slow_foreground_operation, in_executor=True)
                await _wait_thread_event(thread_started)

                # Cancel the returned Future while the thread is still running.
                future.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await future

                # Give the cancellation callbacks a chance to run.
                await asyncio.sleep(0.1)

                handover = app._terminal_handover
                assert handover._active is not None
                assert app._running_in_terminal is True

                # The prompt's input reader must still be detached, and bytes
                # sent to the pipe must not be consumed by the prompt.
                _assert_prompt_callback_state(app, pipe_input, True)

                pipe_input.send_text("z")
                await asyncio.sleep(0.2)
                assert buffer.text == ""

                # Only now let the thread function return.
                release_thread.set()
                await asyncio.wait_for(handover.wait_until_idle(), timeout=10)

                assert app._running_in_terminal is False
                _assert_prompt_callback_state(app, pipe_input, False)

                # The bytes that were written while the terminal was lent out
                # are now delivered to the prompt (input resumes).
                await _wait_for(lambda: buffer.text == "z", timeout=5)

                app.exit(result="done")
                assert await asyncio.wait_for(run_task, timeout=5) == "done"
            finally:
                if not run_task.done():
                    run_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await run_task

    asyncio.run(scenario())


def test_cancelling_enclosing_task_also_keeps_lease_until_thread_done() -> None:
    """
    Mirrors `Buffer.open_in_editor()`: a background task awaits the future
    returned by `run_in_terminal(..., in_executor=True)`; cancelling that
    background task must not return the terminal early while the executor
    thread is still alive.
    """

    async def scenario() -> None:
        async with _running_app() as (app, buffer, pipe_input, run_task):
            thread_started = threading.Event()
            release_thread = threading.Event()

            def slow_func() -> None:
                thread_started.set()
                release_thread.wait(10)

            async def caller() -> None:
                await run_in_terminal(slow_func, in_executor=True)

            caller_task = asyncio.create_task(caller())
            await _wait_thread_event(thread_started)
            await asyncio.sleep(0.05)

            caller_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller_task

            # The lease/guardian is independent and still owns the terminal.
            assert app._terminal_handover._active is not None
            _assert_prompt_callback_state(app, pipe_input, True)

            pipe_input.send_text("q")
            await asyncio.sleep(0.2)
            assert buffer.text == ""

            release_thread.set()
            await asyncio.wait_for(app._terminal_handover.wait_until_idle(), timeout=10)
            await _wait_for(lambda: buffer.text == "q", timeout=5)

            app.exit()
            await run_task

    asyncio.run(scenario())


def test_direct_in_terminal_cancellation_runs_cleanup() -> None:
    async def scenario() -> None:
        async with _running_app() as (app, _buffer, pipe_input, run_task):
            body_started = asyncio.Event()
            release_body = asyncio.Event()

            async def use_terminal() -> None:
                async with in_terminal():
                    body_started.set()
                    await release_body.wait()

            task = asyncio.create_task(use_terminal())
            await body_started.wait()
            await asyncio.sleep(0.05)

            assert app._running_in_terminal is True
            _assert_prompt_callback_state(app, pipe_input, True)

            # Cancel the task while the block is suspended inside the body.
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # The block exit and its restore cleanup must have completed.
            assert app._running_in_terminal is False
            await app._terminal_handover.wait_until_idle()
            _assert_prompt_callback_state(app, pipe_input, False)

            # Borrowing works again after the cancelled block.
            assert await run_in_terminal(lambda: "ok") == "ok"

            app.exit()
            await run_task

    asyncio.run(scenario())


def test_normal_borrow_restores_input_and_drawing() -> None:
    async def scenario() -> None:
        async with _running_app() as (app, buffer, pipe_input, run_task):
            # Keys sent while a normal borrow is active stay out of the buffer.
            done = threading.Event()

            def borrow_func() -> None:
                done.wait(5)

            future = run_in_terminal(borrow_func, in_executor=True)
            await _wait_for(lambda: app._running_in_terminal is True)
            await asyncio.sleep(0.05)

            pipe_input.send_text("a")
            await asyncio.sleep(0.2)
            assert buffer.text == ""

            done.set()
            await future
            await app._terminal_handover.wait_until_idle()

            await _wait_for(lambda: buffer.text == "a", timeout=5)

            app.exit()
            await run_task

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Application shutdown
# ---------------------------------------------------------------------------


def test_app_exit_cancels_queued_and_waits_for_active_borrow() -> None:
    async def scenario() -> None:
        async with _running_app() as (app, _buffer, pipe_input, run_task):
            active_started = threading.Event()
            active_release = threading.Event()

            def active_func() -> str:
                active_started.set()
                active_release.wait(10)
                return "active-result"

            future_active = run_in_terminal(active_func, in_executor=True)
            await _wait_thread_event(active_started)

            future_queued = run_in_terminal(lambda: "queued")
            await _wait_for(lambda: len(app._terminal_handover._queue) == 1)

            # Application exit is requested while one borrow is active and one
            # is still queued.
            app.exit(result="exit-result")

            await asyncio.sleep(0.1)

            # The queued operation ends with CancelledError and never runs.
            with pytest.raises(asyncio.CancelledError):
                await future_queued

            # The active borrow still owns the terminal: the prompt callback
            # must not be re-attached while we wait for the thread.
            assert not run_task.done()
            assert app._terminal_handover._active is not None
            _assert_prompt_callback_state(app, pipe_input, True)

            # Let the active thread finish.
            active_release.set()

            result = await asyncio.wait_for(run_task, timeout=10)
            assert result == "exit-result"

            # The already-taken-over operation completed and delivered its
            # result.
            assert await future_active == "active-result"
            assert app._running_in_terminal is False

    asyncio.run(scenario())


def test_run_async_cancellation_cancels_queued_and_drains_active() -> None:
    async def scenario() -> None:
        with create_pipe_input() as pipe_input:
            app = Application(
                layout=Layout(Window()),
                input=pipe_input,
                output=DummyOutput(),
            )
            run_task = asyncio.create_task(app.run_async())
            await _wait_for(lambda: app._is_running)

            try:
                active_started = threading.Event()
                active_release = threading.Event()

                def active_func() -> int:
                    active_started.set()
                    active_release.wait(10)
                    return 1

                future_active = run_in_terminal(active_func, in_executor=True)
                await _wait_thread_event(active_started)

                future_queued = run_in_terminal(lambda: 2)
                await _wait_for(lambda: len(app._terminal_handover._queue) == 1)

                # Cancel `run_async()` itself.
                run_task.cancel()
                await asyncio.sleep(0.1)

                with pytest.raises(asyncio.CancelledError):
                    await future_queued

                # Shutdown waits for the active borrow instead of detaching the
                # terminal handoff early.
                assert not run_task.done()
                _assert_prompt_callback_state(app, pipe_input, True)

                active_release.set()

                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(run_task, timeout=10)

                assert await future_active == 1
                assert app._running_in_terminal is False
            finally:
                if not run_task.done():
                    run_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await run_task

    asyncio.run(scenario())


def test_app_can_run_again_after_terminal_handoff_shutdown() -> None:
    """The handover state must be reset when the same app runs again."""

    async def scenario() -> None:
        with create_pipe_input() as pipe_input:
            app = Application(
                layout=Layout(Window()),
                input=pipe_input,
                output=DummyOutput(),
            )

            for expected in ("first", "second"):
                run_task = asyncio.create_task(app.run_async())
                await _wait_for(lambda: app._is_running)

                # A new run resets the handover state left by the previous
                # shutdown (`aclose()` had marked it closing).
                assert app._terminal_handover._closing is False

                assert await run_in_terminal(lambda: expected) == expected

                app.exit(result=expected)
                result = await asyncio.wait_for(run_task, timeout=10)
                assert result == expected

                handover = app._terminal_handover
                assert handover._active is None
                assert len(handover._queue) == 0

    asyncio.run(scenario())
