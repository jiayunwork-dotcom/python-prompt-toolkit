"""
Tests for the ``FileHistory(forget_enabled=True)`` mode and
``History.forget_string``.

Covers:

* Persistent deletion of every exact match (duplicates, multiline records,
  order preservation, reopening the file, re-appending the same text).
* Argument/flag validation and the default (disabled) behavior.
* Atomic rewrite failure (``OSError``) leaving the old file readable.
* Serializability of interleaved ``append_string``/``forget_string`` calls
  across processes (file locking).
* Buffer integration for both ``FileHistory`` and
  ``ThreadedHistory(FileHistory)``: navigation, history search, suggestion
  generation/acceptance and submission never use deleted records; late
  background loads/suggestions are invalidated; edited recalled lines keep
  their origin; the draft is restored with text and cursor; surviving items
  keep their edits/cursor/order; an identical independent draft is kept.
* End-to-end key input through ``PromptSession`` using the same pipe-input
  fixture as ``tests/test_cli.py``.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from prompt_toolkit.auto_suggest import (
    AutoSuggest,
    AutoSuggestFromHistory,
    Suggestion,
)
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory, History, ThreadedHistory
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.search import SearchDirection, SearchState
from prompt_toolkit.shortcuts import PromptSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _call_history_load(history: History) -> list[str]:
    """Consume ``history.load()`` in a fresh event loop (like test_history)."""
    result: list[str] = []

    async def call_load() -> None:
        async for item in history.load():
            result.append(item)

    asyncio.run(call_load())
    return result


def _load_buffer(buff: Buffer) -> None:
    """Run the buffer's history-load coroutine to completion."""
    asyncio.run(buff._load_history())


def _make_history(path: str, records: list[str], *, forget_enabled: bool = True):
    history = FileHistory(path, forget_enabled=forget_enabled)
    for record in records:
        history.append_string(record)
    return history


def _fresh_records_oldest_first(path: str) -> list[str]:
    """Read the file through a fresh disabled reader, return file order."""
    return list(FileHistory(path).load_history_strings())[::-1]


def _run_prompt(
    path: str,
    history: History,
    keys: str | None = None,
    *,
    sender=None,
    auto_suggest=None,
    key_bindings: KeyBindings | None = None,
):
    """
    Create a ``PromptSession`` with pipe input and feed keys.

    Same fixture pattern as ``_feed_cli_with_input`` in ``test_cli.py``.
    If ``sender`` is given, it is called with the pipe input object from a
    background thread (useful when background suggestion tasks must run
    between key chunks); otherwise ``keys`` is sent before the prompt runs.
    Return ``(result, session)``.
    """
    with create_pipe_input() as inp:
        if sender is not None:
            thread = threading.Thread(target=sender, args=(inp,))
            thread.start()
        else:
            assert keys is not None
            inp.send_text(keys)

        session = PromptSession(
            input=inp,
            output=DummyOutput(),
            history=history,
            auto_suggest=auto_suggest,
            key_bindings=key_bindings,
        )
        result = session.prompt()

        if sender is not None:
            thread.join(timeout=10)

        return result, session


# ---------------------------------------------------------------------------
# FileHistory.forget_string: basic API and persistence
# ---------------------------------------------------------------------------


def test_forget_disabled_by_default_raises_value_error(tmp_path):
    path = str(tmp_path / "history")
    history = FileHistory(path)  # forget_enabled defaults to False

    history.append_string("hello")
    assert history.forget_enabled is False

    with pytest.raises(ValueError):
        history.forget_string("hello")

    # The default append-only mode must not create locking sidecars or change
    # the on-disk format/behavior.
    assert not os.path.exists(path + ".lock")
    assert _call_history_load(history) == ["hello"]


def test_forget_requires_str_argument(tmp_path):
    history = _make_history(str(tmp_path / "history"), ["secret"])

    with pytest.raises(TypeError):
        history.forget_string(123)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        history.forget_string(b"secret")  # type: ignore[arg-type]

    # Nothing was deleted by the failed calls.
    assert _call_history_load(history) == ["secret"]


def test_forget_removes_all_exact_matches_and_keeps_order(tmp_path):
    path = str(tmp_path / "history")
    records = [
        "first command",
        "secret --token=abc",
        "duplicate",
        "secret --token=abc",
        "multi line\nsecond line\nthird",
    ]
    history = _make_history(path, records)

    removed = history.forget_string("secret --token=abc")
    assert removed == 2

    # In-memory cache is reconciled (newest-first).
    assert history.get_strings() == [
        "first command",
        "duplicate",
        "multi line\nsecond line\nthird",
    ]

    # Reopening the file reads the rewritten result in original order.
    reopened = FileHistory(path, forget_enabled=True)
    assert _call_history_load(reopened) == [
        "multi line\nsecond line\nthird",
        "duplicate",
        "first command",
    ]
    assert _fresh_records_oldest_first(path) == [
        "first command",
        "duplicate",
        "multi line\nsecond line\nthird",
    ]

    # The deleted text is gone from the file bytes entirely.
    assert b"secret --token=abc" not in open(path, "rb").read()

    # Duplicates of other texts and multiline records survive intact.
    raw = open(path, "rb").read().decode("utf-8")
    assert "+multi line\n+second line\n+third\n" in raw
    assert raw.count("+duplicate\n") == 1


def test_forget_without_match_returns_zero_and_keeps_file(tmp_path):
    path = str(tmp_path / "history")
    history = _make_history(path, ["keep", "also keep"])

    assert history.forget_string("nothing here") == 0
    assert _fresh_records_oldest_first(path) == ["keep", "also keep"]


def test_same_text_can_be_stored_again_after_forget(tmp_path):
    path = str(tmp_path / "history")
    history = _make_history(path, ["safe", "secret"])

    assert history.forget_string("secret") == 1
    assert _fresh_records_oldest_first(path) == ["safe"]

    # Entering the same text again stores it as a new record.
    history.append_string("secret")

    reopened = FileHistory(path)
    assert _call_history_load(reopened) == ["secret", "safe"]
    assert _fresh_records_oldest_first(path) == ["safe", "secret"]

    # And it can be forgotten again (only the new record this time).
    enabled = FileHistory(path, forget_enabled=True)
    assert enabled.forget_string("secret") == 1
    assert _fresh_records_oldest_first(path) == ["safe"]


def test_forget_multiline_record_exact_match(tmp_path):
    path = str(tmp_path / "history")
    multi = "line one\nline two\nline three"
    history = _make_history(path, ["before", multi, "after"])

    assert history.forget_string(multi) == 1
    assert _fresh_records_oldest_first(path) == ["before", "after"]

    reopened = ThreadedHistory(FileHistory(path, forget_enabled=True))
    assert _call_history_load(reopened) == ["after", "before"]


def test_threaded_history_forget_proxy_and_reload(tmp_path):
    path = str(tmp_path / "history")
    backend = FileHistory(path, forget_enabled=True)
    history = ThreadedHistory(backend)

    history.append_string("alpha")
    history.append_string("secret")
    history.append_string("beta")

    assert _call_history_load(history) == ["beta", "secret", "alpha"]

    # Forget through the ThreadedHistory wrapper.
    assert history.forget_string("secret") == 1
    assert "secret" not in history.get_strings()
    assert history.get_strings() == ["alpha", "beta"]

    # A fresh threaded reader on the same file sees the persisted result.
    history2 = ThreadedHistory(FileHistory(path, forget_enabled=True))
    assert _call_history_load(history2) == ["beta", "alpha"]


def test_forget_listener_notifies_buffer_style_callbacks(tmp_path):
    path = str(tmp_path / "history")
    history = _make_history(path, ["secret", "keep"])
    events: list[tuple[str, int]] = []
    history.add_forget_listener(lambda text, count: events.append((text, count)))

    assert history.forget_string("secret") == 1
    assert events == [("secret", 1)]

    # No notification when nothing was removed.
    history.forget_string("secret")
    assert events == [("secret", 1)]


# ---------------------------------------------------------------------------
# Atomic rewrite failure
# ---------------------------------------------------------------------------


def test_failed_rewrite_raises_oserror_and_old_records_remain(tmp_path, monkeypatch):
    import prompt_toolkit.history as history_module

    path = str(tmp_path / "history")
    history = _make_history(path, ["keep", "secret", "secret"])
    original_bytes = open(path, "rb").read()

    def failing_replace(src: str, dst: str) -> None:
        raise OSError("simulated commit failure")

    monkeypatch.setattr(history_module.os, "replace", failing_replace)

    with pytest.raises(OSError):
        history.forget_string("secret")

    # The committed file is byte-for-byte the old history and still readable.
    assert open(path, "rb").read() == original_bytes
    assert _call_history_load(FileHistory(path)) == [
        "secret",
        "secret",
        "keep",
    ]

    # The temporary rewrite file was cleaned up; the lock sidecar remains.
    assert not [
        name
        for name in os.listdir(tmp_path)
        if name.startswith(".prompt-toolkit-history-")
    ]
    assert os.path.exists(path + ".lock")

    # The in-memory cache was not touched by the failed commit.
    assert history.get_strings() == ["keep", "secret", "secret"]


# ---------------------------------------------------------------------------
# Cross-process serializability
# ---------------------------------------------------------------------------


def _concurrent_worker(
    path: str, pid: int, iterations: int, queue: mp.Queue[tuple[int, int, int]]
) -> None:
    try:
        history = FileHistory(path, forget_enabled=True)
        secret_appends = 0
        removed_total = 0
        for i in range(iterations):
            history.append_string(f"item-p{pid}-i{i}")
            history.append_string("shared-secret")
            secret_appends += 1
            removed_total += history.forget_string("shared-secret")
        queue.put((pid, secret_appends, removed_total))
    except BaseException:  # pragma: no cover - reported via exit code
        import traceback

        traceback.print_exc()
        raise


def test_concurrent_process_append_and_forget_are_serializable(tmp_path):
    path = str(tmp_path / "history")
    context = mp.get_context("fork")
    queue: mp.Queue[tuple[int, int, int]] = context.Queue()

    processes = [
        context.Process(
            target=_concurrent_worker,
            args=(path, pid, 20, queue),
        )
        for pid in range(4)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0, "worker process failed"

    results = [queue.get(timeout=10) for _ in processes]

    records_oldest_first = _fresh_records_oldest_first(path)
    items = [r for r in records_oldest_first if r.startswith("item-p")]
    secrets = [r for r in records_oldest_first if r == "shared-secret"]

    iterations = 20
    # Every unique item append survives: no read-rewrite-replace lost an
    # append and no byte interleaving corrupted a record.
    assert len(items) == 4 * iterations
    assert sorted(items) == sorted(
        f"item-p{pid}-i{i}" for pid in range(4) for i in range(iterations)
    )

    # Accounting identity that holds for any serial order of the locked
    # append/forget critical sections:
    # surviving secrets == secret appends - sum of reported removals.
    total_secret_appends = sum(secret_appends for _, secret_appends, _ in results)
    total_removed = sum(removed_total for _, _, removed_total in results)
    assert total_secret_appends == 4 * iterations
    assert len(secrets) == total_secret_appends - total_removed

    # Only expected record texts are present (file format stays parseable).
    assert set(records_oldest_first) <= set(items) | {"shared-secret"}


def test_concurrent_threads_sharing_path_with_separate_instances(tmp_path):
    path = str(tmp_path / "history")
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def worker(pid: int) -> None:
        try:
            history = FileHistory(path, forget_enabled=True)
            barrier.wait(timeout=10)
            for i in range(25):
                history.append_string(f"thread-item-{pid}-{i}")
                history.append_string("shared-secret")
                history.forget_string("shared-secret")
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(pid,)) for pid in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert not errors
    records = _fresh_records_oldest_first(path)
    items = [r for r in records if r.startswith("thread-item-")]
    assert len(items) == 4 * 25


# ---------------------------------------------------------------------------
# Buffer reconciliation (deterministic, direct)
# ---------------------------------------------------------------------------


def _buffer_with_loaded_file_history(
    tmp_path: Path,
    records: list[str],
    *,
    history_cls=FileHistory,
    enable_history_search: bool = False,
) -> tuple[Buffer, History, str]:
    path = str(tmp_path / "buffer-history")
    if history_cls is ThreadedHistory:
        backend = FileHistory(path, forget_enabled=True)
        history: History = ThreadedHistory(backend)
        for record in records:
            backend.append_string(record)
    else:
        history = _make_history(path, records)

    buff = Buffer(
        history=history,
        enable_history_search=enable_history_search,
    )
    _load_buffer(buff)
    return buff, history, path


def test_buffer_forget_current_record_restores_draft_text_and_cursor(tmp_path):
    buff, history, _ = _buffer_with_loaded_file_history(
        tmp_path, ["alpha", "secret cmd", "beta"]
    )

    # This round's independent draft, with a cursor in the middle.
    buff.set_document(Document("my draft text", cursor_position=7))
    assert buff.working_index == len(buff._working_lines) - 1

    # Recall newest -> beta, then the deleted target -> secret cmd.
    buff.history_backward()
    assert buff.text == "beta"
    buff.history_backward()
    assert buff.text == "secret cmd"
    assert buff.cursor_position == len("secret cmd")

    removed = history.forget_string("secret cmd")
    assert removed == 1

    # The visible deleted record is replaced by the draft with its text and
    # cursor restored.
    assert buff.text == "my draft text"
    assert buff.cursor_position == 7
    assert buff._working_line_origins[buff.working_index] is None
    assert "secret cmd" not in buff._working_lines
    assert list(buff._working_line_origins) == [
        "alpha",
        "beta",
        None,
    ]


def test_buffer_edited_recalled_line_still_known_as_deleted_record(tmp_path):
    buff, history, _ = _buffer_with_loaded_file_history(
        tmp_path, ["secret cmd", "other"]
    )

    buff.set_document(Document("draft", cursor_position=1))
    buff.history_backward()  # newest = "other"
    buff.history_backward()  # "secret cmd"

    # User edits the recalled line; its current text no longer equals the
    # saved record, but its origin is still tracked.
    buff.insert_text(" --edited")
    assert buff.text == "secret cmd --edited"
    assert buff._working_line_origins[buff.working_index] == "secret cmd"

    history.forget_string("secret cmd")

    assert buff.text == "draft"
    assert buff.cursor_position == 1
    assert "secret cmd --edited" not in buff._working_lines


def test_buffer_forget_surviving_current_item_keeps_edits_and_cursor(tmp_path):
    buff, history, _ = _buffer_with_loaded_file_history(
        tmp_path, ["alpha", "secret", "beta"]
    )

    buff.set_document(Document("draft", cursor_position=1))
    buff.history_backward()  # beta
    buff.history_backward()  # secret
    buff.history_backward()  # alpha (oldest)

    buff.insert_text("!")
    assert buff.text == "alpha!"
    assert buff.cursor_position == 6

    # Delete a different record while the edited alpha is current.
    history.forget_string("secret")

    # Current surviving item keeps edits and cursor; index is remapped.
    assert buff.text == "alpha!"
    assert buff.cursor_position == 6
    assert buff.working_index == 0
    assert list(buff._working_lines) == ["alpha!", "beta", "draft"]
    assert list(buff._working_line_origins) == ["alpha", "beta", None]

    # Navigation follows the remaining history order.
    buff.history_forward()
    assert buff.text == "beta"
    buff.history_forward()
    assert buff.text == "draft"
    buff.history_backward()
    assert buff.text == "beta"
    buff.history_backward()
    assert buff.text == "alpha!"


def test_buffer_draft_identical_to_forgotten_text_is_kept(tmp_path):
    buff, history, _ = _buffer_with_loaded_file_history(tmp_path, ["secret"])

    # The user's own draft happens to be byte-identical to a history record.
    buff.set_document(Document("secret", cursor_position=3))
    assert buff.text == "secret"

    history.forget_string("secret")

    # The independent draft survives with its cursor; only the history slot
    # backed by the saved record was removed.
    assert buff.text == "secret"
    assert buff.cursor_position == 3
    assert len(buff._working_lines) == 1
    assert buff._working_line_origins[0] is None


def test_buffer_navigation_and_search_skip_forgotten_records(tmp_path):
    buff, history, _ = _buffer_with_loaded_file_history(
        tmp_path, ["keep one", "secret", "keep two"]
    )
    buff.set_document(Document("draft", cursor_position=0))

    history.forget_string("secret")

    # Up-arrow walk through the remaining entries (newest first).
    buff.history_backward()
    assert buff.text == "keep two"
    buff.history_backward()
    assert buff.text == "keep one"
    assert "secret" not in buff._working_lines

    # Programmatic history search (Ctrl-R backend) cannot find the record.
    result = buff._search(
        SearchState(text="secret", direction=SearchDirection.BACKWARD)
    )
    assert result is None
    buff.apply_search(SearchState(text="secret", direction=SearchDirection.BACKWARD))
    # apply_search with no match leaves the current line untouched.
    assert buff.text == "keep one"

    # Search for a surviving record applies and lands on it. First move back
    # to the draft slot so a backward search scans the newer history entries.
    buff.working_index = len(buff._working_lines) - 1
    assert buff.text == "draft"
    buff.apply_search(SearchState(text="keep two", direction=SearchDirection.BACKWARD))
    assert buff.text == "keep two"


def test_buffer_prefix_history_search_uses_remaining_order(tmp_path):
    buff, history, _ = _buffer_with_loaded_file_history(
        tmp_path,
        ["safe", "secret other", "secret cmd"],
        enable_history_search=True,
    )

    # Draft prefix "sec" enables prefix filtering on Up.
    buff.set_document(Document("sec", cursor_position=3))
    buff.history_backward()
    assert buff.text == "secret cmd"

    history.forget_string("secret cmd")

    # Reverted to the "sec" draft; the next Up matches the remaining record.
    assert buff.text == "sec"
    buff.history_backward()
    assert buff.text == "secret other"


def test_buffer_submit_after_forget_uses_reconciled_draft(tmp_path):
    """
    Accepting the input after a forget must submit the reconciled line and
    store it through the (reconciled) history.
    """
    path = str(tmp_path / "history")
    history = _make_history(path, ["secret cmd", "safe cmd"])
    accepted: list[str] = []
    buff = Buffer(
        history=history,
        accept_handler=lambda b: accepted.append(b.text) or True,
    )
    _load_buffer(buff)

    buff.set_document(Document("typed draft", cursor_position=4))
    buff.history_backward()  # newest = safe cmd
    buff.history_backward()  # secret cmd
    history.forget_string("secret cmd")

    # Simulate Enter: validate + accept + append to history.
    buff.validate_and_handle()

    assert accepted == ["typed draft"]
    # The submitted draft was stored as a new history record.
    assert history.get_strings()[-1] == "typed draft"
    assert "secret cmd" not in history.get_strings()


# ---------------------------------------------------------------------------
# Suggestions and background loading races
# ---------------------------------------------------------------------------


def test_buffer_suggestion_generated_after_forget_ignores_deleted(tmp_path):
    path = str(tmp_path / "history")
    history = _make_history(path, ["secret password=hunter2", "safe suggestion target"])
    buff = Buffer(history=history, auto_suggest=AutoSuggestFromHistory())
    _load_buffer(buff)

    buff.set_document(Document("secret", cursor_position=6))
    asyncio.run(buff._async_suggester())
    assert buff.suggestion is not None
    assert buff.suggestion.text == " password=hunter2"

    history.forget_string("secret password=hunter2")
    # The already displayed suggestion is cleared by reconciliation.
    assert buff.suggestion is None

    # The next suggestion generation is computed from the remaining history.
    asyncio.run(buff._async_suggester())
    assert buff.suggestion is None

    # A prefix matching a surviving record still suggests and can be accepted
    # with the same insertion the Right-arrow binding performs. (The real key
    # binding runs inside an Application; fire_event=False only skips the
    # background task scheduling here.)
    buff.set_document(Document("safe", cursor_position=4))
    asyncio.run(buff._async_suggester())
    assert buff.suggestion is not None
    assert buff.suggestion.text == " suggestion target"
    buff.insert_text(buff.suggestion.text, fire_event=False)
    assert buff.text == "safe suggestion target"


class _GatedAutoSuggest(AutoSuggest):
    """Auto-suggest that computes a stale suggestion before blocking."""

    def __init__(self) -> None:
        self.started: asyncio.Event | None = None
        self.release: asyncio.Event | None = None
        self.stale: Suggestion | None = None

    def get_suggestion(self, buffer: Buffer, document: Document) -> Suggestion | None:
        return AutoSuggestFromHistory().get_suggestion(buffer, document)

    async def get_suggestion_async(
        self, buff: Buffer, document: Document
    ) -> Suggestion | None:
        # Compute from the old history snapshot before the deletion.
        self.stale = AutoSuggestFromHistory().get_suggestion(buff, document)
        assert self.started is not None and self.release is not None
        self.started.set()
        await self.release.wait()
        return self.stale


def test_late_suggestion_started_before_forget_is_discarded(tmp_path):
    path = str(tmp_path / "history")
    history = _make_history(path, ["secret password=hunter2"])

    async def scenario() -> None:
        gated = _GatedAutoSuggest()
        gated.started = asyncio.Event()
        gated.release = asyncio.Event()
        buff = Buffer(history=history, auto_suggest=gated)
        await buff._load_history()
        buff.set_document(Document("secret", cursor_position=6))

        task = asyncio.create_task(buff._async_suggester())
        await asyncio.wait_for(gated.started.wait(), timeout=5)

        # Deletion happens while the suggestion is still in flight.
        assert history.forget_string("secret password=hunter2") == 1
        assert buff.suggestion is None

        gated.release.set()
        await asyncio.wait_for(task, timeout=5)

        # The late stale suggestion must not be applied.
        assert buff.suggestion is None
        assert gated.stale is not None and gated.stale.text == " password=hunter2"

    asyncio.run(scenario())


class _GatedLoadHistory(History):
    """In-memory history whose async ``load`` yields through an event gate."""

    def __init__(self, items: list[str]) -> None:
        super().__init__()
        self.items = items  # stream order (newest first)
        self.gate = asyncio.Event()
        self._loaded = True
        self._loaded_strings = list(items)

    def load_history_strings(self):
        return iter(self.items)

    def store_string(self, string: str) -> None:
        pass

    async def load(self):
        for item in self.items:
            await self.gate.wait()
            yield item

    def forget_string(self, text: str) -> int:
        removed = sum(1 for item in self._loaded_strings if item == text)
        self._loaded_strings = [item for item in self._loaded_strings if item != text]
        self._notify_forget(text, removed)
        return removed


def test_late_background_load_cannot_revive_deleted_records(tmp_path):
    async def scenario() -> None:
        history = _GatedLoadHistory(["secret old", "keep one", "secret old"])
        buff = Buffer(history=history)
        buff.set_document(Document("draft", cursor_position=2))

        task = asyncio.create_task(buff._load_history())
        # Let the load reach the gate before any item is yielded.
        await asyncio.sleep(0.05)

        assert history.forget_string("secret old") == 2
        history.gate.set()
        await asyncio.wait_for(task, timeout=5)

        assert "secret old" not in buff._working_lines
        assert "keep one" in buff._working_lines
        assert buff.text == "draft"
        assert buff._working_line_origins[-1] is None

    asyncio.run(scenario())


class _GatedFileHistory(FileHistory):
    """
    FileHistory whose background loader iteration is gated, while
    `forget_string`'s own parse uses the non-streaming reader.
    """

    def __init__(self, filename: str, gate: threading.Event, entered: threading.Event):
        super().__init__(filename, forget_enabled=True)
        self._gate = gate
        self._entered = entered

    def load_history_strings(self):
        for item in self._read_history_records():  # newest-first
            self._entered.set()
            if not self._gate.wait(timeout=10):
                raise RuntimeError("gated history timeout")
            yield item


def test_threaded_file_history_late_load_after_forget(tmp_path):
    path = str(tmp_path / "history")
    gate = threading.Event()
    entered = threading.Event()
    backend = _GatedFileHistory(path, gate, entered)
    backend.append_string("alpha")
    backend.append_string("secret")
    backend.append_string("beta")
    history = ThreadedHistory(backend)

    async def scenario() -> None:
        buff = Buffer(history=history)
        buff.set_document(Document("draft", cursor_position=2))
        task = asyncio.create_task(buff._load_history())

        # Wait until the loader thread is blocked before the first item.
        await asyncio.get_running_loop().run_in_executor(None, entered.wait, 5)
        assert history._loaded_strings == []

        # Forget through the inner FileHistory (the Buffer uses the wrapper).
        assert backend.forget_string("secret") == 1

        gate.set()
        await asyncio.wait_for(task, timeout=10)

        assert "secret" not in buff._working_lines
        assert "alpha" in buff._working_lines
        assert "beta" in buff._working_lines
        assert buff.text == "draft"
        assert history.get_strings() == ["alpha", "beta"]

    asyncio.run(scenario())


def test_load_history_task_wiring_with_dummy_app(tmp_path):
    """
    Exercise `load_history_if_not_yet_loaded` itself (the background-load
    fixture used by `BufferControl`) with a real Application context.
    """
    from prompt_toolkit.application import Application
    from prompt_toolkit.application.current import set_app
    from prompt_toolkit.layout import Layout, Window

    path = str(tmp_path / "history")
    history = _make_history(path, ["one", "secret", "two"])

    with create_pipe_input() as pipe_input:
        app = Application(
            layout=Layout(Window()),
            output=DummyOutput(),
            input=pipe_input,
        )
        with set_app(app):

            async def scenario() -> None:
                buff = Buffer(history=history)
                buff.load_history_if_not_yet_loaded()
                assert buff._load_history_task is not None
                await asyncio.wait_for(buff._load_history_task, timeout=5)
                assert "secret" in buff._working_lines

                history.forget_string("secret")
                assert "secret" not in buff._working_lines

            asyncio.run(scenario())


# ---------------------------------------------------------------------------
# End-to-end key input (PromptSession + pipe input fixture)
# ---------------------------------------------------------------------------


def _forget_current_binding(history: History, text: str, log: list[Any]) -> KeyBindings:
    bindings = KeyBindings()

    @bindings.add(Keys.F5)
    def forget_secret(event) -> None:  # type: ignore[no-untyped-def]
        buff = event.current_buffer
        log.append(
            (
                "before",
                buff.text,
                buff.suggestion.text if buff.suggestion else None,
                buff.cursor_position,
            )
        )
        removed = history.forget_string(text)
        log.append(("after", removed, buff.text, buff.cursor_position))

    return bindings


def test_key_feed_forget_then_navigate_and_accept(tmp_path):
    path = str(tmp_path / "history")
    history = _make_history(path, ["alpha command", "secret rm -rf"])
    log: list[Any] = []
    bindings = _forget_current_binding(history, "secret rm -rf", log)

    # hello (draft) -> Up recalls newest "secret rm -rf" -> F5 forgets it ->
    # Up recalls the remaining newest "alpha command" -> Enter accepts it.
    keys = "hello\x1b[A\x1b[15~\x1b[A\r"
    result, session = _run_prompt(path, history, keys=keys, key_bindings=bindings)

    assert result == "alpha command"
    assert session.default_buffer.text == "alpha command"
    assert log[0][0] == "before" and log[0][1] == "secret rm -rf"
    assert log[1] == ("after", 1, "hello", 5)
    assert history.get_strings() == ["alpha command"]
    assert _fresh_records_oldest_first(path) == ["alpha command"]


def test_key_feed_forget_with_threaded_history(tmp_path):
    path = str(tmp_path / "history")
    backend = FileHistory(path, forget_enabled=True)
    backend.append_string("alpha command")
    backend.append_string("secret rm -rf")
    history = ThreadedHistory(backend)

    log: list[Any] = []
    bindings = _forget_current_binding(history, "secret rm -rf", log)

    with create_pipe_input() as inp:
        session = PromptSession(
            input=inp,
            output=DummyOutput(),
            history=history,
            key_bindings=bindings,
        )

        def sender(pipe) -> None:
            # Wait until the threaded background load has populated the
            # buffer's working lines, then feed the navigation sequence.
            deadline = time.time() + 10
            while time.time() < deadline:
                if len(session.default_buffer._working_lines) >= 3:
                    break
                time.sleep(0.01)
            time.sleep(0.1)
            pipe.send_text("hello\x1b[A\x1b[15~\x1b[A\r")

        thread = threading.Thread(target=sender, args=(inp,))
        thread.start()
        result = session.prompt()
        thread.join(timeout=10)

    assert result == "alpha command"
    assert log[1] == ("after", 1, "hello", 5)
    assert _fresh_records_oldest_first(path) == ["alpha command"]


def test_key_feed_suggestion_accepted_from_remaining_history(tmp_path):
    path = str(tmp_path / "history")
    history = _make_history(path, ["secret password=hunter2", "safe suggestion target"])

    def sender(pipe) -> None:
        time.sleep(0.3)
        pipe.send_text("safe")  # triggers AutoSuggestFromHistory
        time.sleep(0.8)  # let the background suggestor complete
        pipe.send_text("\x1b[C")  # Right arrow accepts the suggestion
        time.sleep(0.3)
        pipe.send_text("\r")

    result, session = _run_prompt(
        path,
        history,
        sender=sender,
        auto_suggest=AutoSuggestFromHistory(),
    )

    assert result == "safe suggestion target"
    assert session.default_buffer.text == "safe suggestion target"


def test_key_feed_forget_clears_pending_suggestion_and_submits_draft(tmp_path):
    path = str(tmp_path / "history")
    history = _make_history(path, ["secret password=hunter2", "safe suggestion target"])
    log: list[Any] = []
    bindings = _forget_current_binding(history, "secret password=hunter2", log)

    def sender(pipe) -> None:
        time.sleep(0.3)
        pipe.send_text("secret")  # draft prefix; suggestion from doomed record
        time.sleep(0.8)  # let the suggestion be generated
        pipe.send_text("\x1b[15~")  # F5: forget the source record
        time.sleep(0.4)
        pipe.send_text("\x1b[C")  # Right: stale suggestion must be gone
        time.sleep(0.3)
        pipe.send_text("\r")

    result, session = _run_prompt(
        path,
        history,
        sender=sender,
        auto_suggest=AutoSuggestFromHistory(),
        key_bindings=bindings,
    )

    # The suggestion was present before the forget and cleared afterwards.
    assert log[0][1] == "secret"
    assert log[0][2] == " password=hunter2"
    assert log[1] == ("after", 1, "secret", 6)
    assert session.default_buffer.suggestion is None

    # The draft (identical to the deleted record's prefix) is submitted and
    # stored as a brand-new history record.
    assert result == "secret"
    assert history.get_strings() == ["safe suggestion target", "secret"]
    assert _fresh_records_oldest_first(path) == [
        "safe suggestion target",
        "secret",
    ]
