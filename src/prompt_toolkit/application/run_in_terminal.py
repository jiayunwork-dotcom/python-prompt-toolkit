"""
Tools for running functions on the terminal above the current application or prompt.
"""

from __future__ import annotations

import asyncio
from asyncio import Future, get_running_loop
from collections import deque
from contextlib import asynccontextmanager
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    TypeVar,
)

from prompt_toolkit.eventloop import run_in_executor_with_context

from .current import get_app_or_none

if TYPE_CHECKING:
    from .application import Application

__all__ = [
    "run_in_terminal",
    "in_terminal",
]

_T = TypeVar("_T")


class _Lease:
    """
    A single request to borrow the terminal.

    A lease is queued first. When its turn comes, `granted` is resolved.
    The lease stays active until the code block/function has finished and the
    terminal has been restored; then `released` is resolved and the next
    queued lease can take over.

    For `run_in_terminal`, `outcome` is the future returned to the caller.
    Cancelling that future while the lease is still queued removes the lease
    without running the function. Cancelling it after the function has started
    only cancels the caller's wait: the lease itself is still released only
    once the function actually returns or raises.
    """

    def __init__(
        self,
        handover: _TerminalHandover,
        render_cli_done: bool,
        outcome: Future[Any] | None = None,
    ) -> None:
        self.handover = handover
        self.render_cli_done = render_cli_done
        self.outcome = outcome

        loop = get_running_loop()
        # Resolved by the handover when this lease is the next one to take
        # over the terminal. Cancelled when the lease is dropped while queued.
        self.granted: Future[None] = loop.create_future()
        # Resolved after the terminal was restored and the lease is done.
        self.released: Future[None] = loop.create_future()

        # True once the lease was removed from the queue (cancelled before
        # taking over, or cancelled during application shutdown).
        self.discarded = False


class _TerminalHandover:
    """
    Serialize terminal borrowing for one :class:`~prompt_toolkit.application.
    Application`.

    Only one lease can own the terminal at a time. Waiting leases are handed
    over in FIFO order. The handover boundary is the moment the function or
    code block starts executing: the next lease is only granted after the
    previous lease has fully restored the terminal.
    """

    def __init__(self, app: Application[Any]) -> None:
        self.app = app

        self._queue: deque[_Lease] = deque()
        self._active: _Lease | None = None

        # Set when the application is shutting down. Queued leases are
        # cancelled then; no new leases are accepted through the public
        # `in_terminal`/`run_in_terminal` paths because `app._is_running` is
        # cleared before `aclose()` is called.
        self._closing = False

        # Strong references to the guardian tasks that drive `run_in_terminal`
        # calls, so they don't get garbage collected while running.
        self._guardians: set[asyncio.Task[None]] = set()

    def reset(self) -> None:
        """
        Reset the handover for a new `Application.run_async()` invocation.

        Any state left over from a previous run should have been drained by
        `aclose()`, but reset defensively in case the application is reused.
        """
        self._queue.clear()
        self._active = None
        self._closing = False
        self._guardians.clear()

    def enqueue(
        self, render_cli_done: bool, outcome: Future[Any] | None = None
    ) -> _Lease:
        """
        Add a new lease to the FIFO queue and grant it immediately if the
        terminal is currently idle.
        """
        lease = _Lease(self, render_cli_done=render_cli_done, outcome=outcome)
        self._queue.append(lease)

        if self._active is None and not self._closing:
            self._grant_next()

        return lease

    def _grant_next(self) -> None:
        """
        Pop the next usable lease from the queue and give it the terminal.
        """
        while self._queue:
            lease = self._queue.popleft()

            if lease.discarded or lease.granted.done():
                continue

            self._active = lease
            lease.granted.set_result(None)
            return

        self._active = None

    def discard_queued(self, lease: _Lease) -> None:
        """
        Remove a lease that was cancelled before it took over the terminal.

        If the lease is already active, this does nothing: the running
        operation keeps the terminal until it finishes.
        """
        if lease.discarded:
            return

        if lease in self._queue:
            lease.discarded = True
            try:
                self._queue.remove(lease)
            except ValueError:
                pass

            if not lease.granted.done():
                lease.granted.cancel()

    def release(self, lease: _Lease) -> None:
        """
        Mark an active lease as finished (terminal already restored) and hand
        the terminal to the next queued lease.
        """
        if self._active is lease:
            self._active = None

        if not lease.released.done():
            lease.released.set_result(None)

        self._grant_next()

    def cancel_queued(self) -> None:
        """
        Cancel every lease that has not taken over yet.

        Their `granted` futures (awaited by `in_terminal()` blocks and
        guardians) and their caller-facing outcome futures all end with
        `asyncio.CancelledError`.
        """
        while self._queue:
            lease = self._queue.popleft()
            lease.discarded = True

            if not lease.granted.done():
                lease.granted.cancel()

            if lease.outcome is not None and not lease.outcome.done():
                lease.outcome.cancel()

    async def aclose(self) -> None:
        """
        Called during `Application.run_async()` shutdown.

        Cancel all queued, not-yet-started operations, then wait for the
        operation that currently owns the terminal to finish. The terminal
        input callback stays detached until that operation has returned or
        raised and its cleanup has run.
        """
        self._closing = True
        self.cancel_queued()

        active = self._active
        if active is not None and not active.released.done():
            await active.released

        # Wait for the guardian tasks that drive `run_in_terminal` calls to
        # finish as well: the active one completes its cleanup after
        # `released`, and the queued ones unwind from the cancellation above.
        guardians = list(self._guardians)
        if guardians:
            await asyncio.wait(guardians, return_when=asyncio.ALL_COMPLETED)

    async def wait_until_idle(self) -> None:
        """
        Wait until no lease is active and the queue is empty. (Mostly useful
        for tests and for callers that need to synchronize with the handover.)
        """
        while True:
            active = self._active
            if active is None and not self._queue:
                return

            if active is not None:
                await active.released
            else:
                # A lease was enqueued but hasn't been granted yet. Granting
                # happens synchronously on enqueue/release; yield once.
                await asyncio.sleep(0)

    def spawn_guardian(
        self,
        lease: _Lease,
        func: Callable[[], _T],
        in_executor: bool,
    ) -> None:
        """
        Start the task that owns a `run_in_terminal` lease for its full
        lifetime.

        The guardian is independent of the caller-facing future, so cancelling
        that future after the function started does not release the terminal
        early.
        """
        task = get_running_loop().create_task(
            self._run_lease(lease, func, in_executor),
            name="prompt-toolkit-run-in-terminal",
        )
        self._guardians.add(task)
        task.add_done_callback(self._guardians.discard)

    async def _run_lease(
        self,
        lease: _Lease,
        func: Callable[[], _T],
        in_executor: bool,
    ) -> None:
        """
        Drive one `run_in_terminal` call from queue handover to cleanup.
        """
        try:
            await lease.granted
        except asyncio.CancelledError:
            # The lease was cancelled while still queued (caller cancelled the
            # returned future, or the application is shutting down). The
            # function must not run.
            self.discard_queued(lease)
            return

        app = self.app
        result: Any = None
        error: BaseException | None = None

        try:
            await _prepare_terminal(app, lease.render_cli_done)

            try:
                # Detach the application input and enable cooked mode while
                # the function runs. This is the same handoff used by
                # `in_terminal()`.
                with app.input.detach():
                    with app.input.cooked_mode():
                        if in_executor:
                            # The executor future can be cancelled from the
                            # caller side, but the underlying thread keeps
                            # running. We deliberately await the executor here
                            # in the guardian, which is never cancelled by the
                            # caller's future, so the lease is only released
                            # when the thread function really returns/raises.
                            result = await run_in_executor_with_context(func)
                        else:
                            result = func()
            except BaseException as exc:
                error = exc
            finally:
                _restore_terminal(app)
        except BaseException as exc:
            # Something failed during setup/restore. Still release the lease
            # and report the error to the caller.
            error = exc
        finally:
            self.release(lease)
            _resolve_outcome(lease.outcome, result, error)


async def _prepare_terminal(app: Application[Any], render_cli_done: bool) -> None:
    """
    Wait for pending CPR responses, then hide/erase the current UI and mark
    rendering as suspended. Caller still has to enter `input.detach()` and
    `input.cooked_mode()` around the actual operation.
    """
    # Wait for all CPRs to arrive. We don't want to detach the input until
    # all cursor position responses have been arrived. Otherwise, the tty
    # will echo its input and can show stuff like ^[[39;1R.
    if app.output.responds_to_cpr:
        await app.renderer.wait_for_cpr_responses()

    # Draw interface in 'done' state, or erase.
    if render_cli_done:
        app._redraw(render_as_done=True)
    else:
        app.renderer.erase()

    # Disable rendering while the terminal is lent out.
    app._running_in_terminal = True


def _restore_terminal(app: Application[Any]) -> None:
    """
    Restore the prompt after a borrowed operation finished: re-enable
    rendering, reset the renderer, request a fresh cursor position and
    redraw. The `input.detach()` context exit (in the caller) re-attaches the
    prompt input callback before this runs.
    """
    app._running_in_terminal = False
    app.renderer.reset()
    app._request_absolute_cursor_position()
    app._redraw()


def _resolve_outcome(
    outcome: Future[Any] | None,
    result: Any,
    error: BaseException | None,
) -> None:
    """
    Deliver the function result/exception to the caller-facing future, unless
    that future was cancelled in the meantime.
    """
    if outcome is None or outcome.done():
        return

    if error is not None:
        outcome.set_exception(error)
    else:
        outcome.set_result(result)


def run_in_terminal(
    func: Callable[[], _T], render_cli_done: bool = False, in_executor: bool = False
) -> Awaitable[_T]:
    """
    Run function on the terminal above the current application or prompt.

    What this does is first hiding the prompt, then running this callable
    (which can safely output to the terminal), and then again rendering the
    prompt which causes the output of this function to scroll above the
    prompt.

    ``func`` is supposed to be a synchronous function. If you need an
    asynchronous version of this function, use the ``in_terminal`` context
    manager directly.

    :param func: The callable to execute.
    :param render_cli_done: When True, render the interface in the
            'Done' state first, then execute the function. If False,
            erase the interface first.
    :param in_executor: When True, run in executor. (Use this for long
        blocking functions, when you don't want to block the event loop.)

    :returns: A `Future` that resolves to the function's return value (or
            raises its exception). Cancelling this future before the function
            takes over cancels the request; cancelling it after the function
            has started ends the caller's wait with
            `asyncio.CancelledError`, but the terminal is only returned to
            the prompt once the function has actually returned or raised.
    """
    app = get_app_or_none()

    # No running application: keep the previous behavior of running the
    # function directly (in the executor if requested).
    if app is None or not app._is_running:

        async def run_without_terminal() -> _T:
            if in_executor:
                return await run_in_executor_with_context(func)
            return func()

        return asyncio.ensure_future(run_without_terminal())

    handover = app._terminal_handover
    loop = get_running_loop()

    # This is the future returned to the caller. It is independent from the
    # guardian task that owns the actual terminal lease.
    outcome: Future[_T] = loop.create_future()

    lease = handover.enqueue(render_cli_done=render_cli_done, outcome=outcome)

    # If the caller cancels the returned future while the request is still
    # waiting in the queue, drop the lease so that the function never runs and
    # the FIFO queue keeps working for the requests before/after it.
    def _on_outcome_done(fut: Future[_T]) -> None:
        if fut.cancelled():
            handover.discard_queued(lease)

    outcome.add_done_callback(_on_outcome_done)

    # The guardian runs the function and owns the terminal handoff for as
    # long as the function (or its executor thread) is alive.
    handover.spawn_guardian(lease, func, in_executor)

    return outcome


@asynccontextmanager
async def in_terminal(render_cli_done: bool = False) -> AsyncGenerator[None, None]:
    """
    Asynchronous context manager that suspends the current application and runs
    the body in the terminal.

    .. code::

        async def f():
            async with in_terminal():
                call_some_function()
                await call_some_async_function()

    The terminal is lent to this block exclusively; other `in_terminal()`
    blocks and `run_in_terminal()` calls take over in FIFO order. If this
    block is cancelled while still waiting in the queue, the body never
    executes. If cancelled while the body is running, the block is exited and
    its terminal-restore cleanup completes before the next operation takes
    over.
    """
    app = get_app_or_none()
    if app is None or not app._is_running:
        yield
        return

    handover = app._terminal_handover
    lease = handover.enqueue(render_cli_done=render_cli_done)

    # Wait for the previous borrows to finish and for our turn in the queue.
    try:
        await lease.granted
    except asyncio.CancelledError:
        # Cancelled before the block started: make sure we're out of the
        # queue and don't hold a lease.
        handover.discard_queued(lease)
        raise

    # We have taken over. Make sure the lease is always released, even if
    # setup or the body raises/cancels.
    try:
        await _prepare_terminal(app, render_cli_done)

        try:
            # Detach input.
            with app.input.detach():
                with app.input.cooked_mode():
                    yield
        finally:
            # Redraw interface again. This also exits the `detach()` and
            # `cooked_mode()` context managers above, which re-attach the
            # prompt input callback and restore the terminal mode.
            _restore_terminal(app)
    finally:
        # Allow the next queued operation to take over only after the terminal
        # has been restored.
        handover.release(lease)
