"""
Implementations for the history of a `Buffer`.

NOTE: There is no `DynamicHistory`:
      This doesn't work well, because the `Buffer` needs to be able to attach
      an event handler to the event when a history entry is loaded. This
      loading can be done asynchronously and making the history swappable would
      probably break this.
"""

from __future__ import annotations

import contextlib
import datetime
import os
import sys
import tempfile
import threading
from abc import ABCMeta, abstractmethod
from asyncio import get_running_loop
from typing import AsyncGenerator, Callable, Iterable, Iterator, Sequence, Union

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

__all__ = [
    "History",
    "ThreadedHistory",
    "DummyHistory",
    "FileHistory",
    "InMemoryHistory",
]


# Process-wide re-entrant locks, keyed by the canonical path of the sidecar
# lock file. The advisory ``flock``/``msvcrt`` lock below coordinates between
# processes; this lock also serializes threads and multiple
# ``FileHistory`` instances inside the same process, where locking the same
# sidecar file through separate descriptors could otherwise conflict.
_path_locks_guard = threading.Lock()
_path_locks: dict[str | bytes, threading.RLock] = {}


def _get_path_lock(lock_path: str | bytes) -> threading.RLock:
    with _path_locks_guard:
        lock = _path_locks.get(lock_path)
        if lock is None:
            lock = threading.RLock()
            _path_locks[lock_path] = lock
        return lock


@contextlib.contextmanager
def _cross_process_file_lock(lock_path: str | bytes) -> Iterator[None]:
    """
    Exclusive cross-process lock on a stable sidecar file.

    The history file itself is atomically replaced while forgetting, so its
    inode changes; locking a separate sidecar file keeps all read-modify-
    write and append critical sections ordered across processes.
    """
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        if sys.platform == "win32":
            # ``msvcrt.locking`` locks a byte range starting at the current
            # file position (offset 0 after ``os.open``). ``LK_LOCK`` retries
            # for a while instead of failing immediately.
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            if sys.platform == "win32":
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@contextlib.contextmanager
def _history_file_lock(lock_path: str | bytes) -> Iterator[None]:
    """Serialize history file mutations within this process and across processes."""
    process_lock = _get_path_lock(lock_path)
    with process_lock:
        with _cross_process_file_lock(lock_path):
            yield


class History(metaclass=ABCMeta):
    """
    Base ``History`` class.

    This also includes abstract methods for loading/storing history.
    """

    def __init__(self) -> None:
        # In memory storage for strings.
        self._loaded = False

        # History that's loaded already, in reverse order. Latest, most recent
        # item first.
        self._loaded_strings: list[str] = []

        # Listeners called as ``listener(text, removed_count)`` after
        # ``forget_string`` removed records. ``Buffer`` uses this to reconcile
        # its working lines and invalidate in-flight loads/suggestions.
        self._forget_listeners: list[Callable[[str, int], None]] = []

    def add_forget_listener(self, listener: Callable[[str, int], None]) -> None:
        """Register a callback notified when records are forgotten."""
        self._forget_listeners.append(listener)

    def remove_forget_listener(self, listener: Callable[[str, int], None]) -> None:
        """Remove a previously registered forget listener."""
        try:
            self._forget_listeners.remove(listener)
        except ValueError:
            pass

    def _notify_forget(self, text: str, removed_count: int) -> None:
        for listener in list(self._forget_listeners):
            listener(text, removed_count)

    def forget_string(self, text: str) -> int:
        """
        Remove all loaded records that are exactly equal to ``text``.

        Return the number of removed records.

        The default implementation only updates the in-memory cache. Persistent
        backends that support forgetting (currently :class:`FileHistory` with
        ``forget_enabled=True``) override this to rewrite their storage.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a str")

        removed_count = sum(1 for item in self._loaded_strings if item == text)
        if removed_count:
            self._loaded_strings = [
                item for item in self._loaded_strings if item != text
            ]
            self._notify_forget(text, removed_count)
        return removed_count

    #
    # Methods expected by `Buffer`.
    #

    async def load(self) -> AsyncGenerator[str, None]:
        """
        Load the history and yield all the entries in reverse order (latest,
        most recent history entry first).

        This method can be called multiple times from the `Buffer` to
        repopulate the history when prompting for a new input. So we are
        responsible here for both caching, and making sure that strings that
        were were appended to the history will be incorporated next time this
        method is called.
        """
        if not self._loaded:
            self._loaded_strings = list(self.load_history_strings())
            self._loaded = True

        for item in self._loaded_strings:
            yield item

    def get_strings(self) -> list[str]:
        """
        Get the strings from the history that are loaded so far.
        (In order. Oldest item first.)
        """
        return self._loaded_strings[::-1]

    def append_string(self, string: str) -> None:
        "Add string to the history."
        self._loaded_strings.insert(0, string)
        self.store_string(string)

    #
    # Implementation for specific backends.
    #

    @abstractmethod
    def load_history_strings(self) -> Iterable[str]:
        """
        This should be a generator that yields `str` instances.

        It should yield the most recent items first, because they are the most
        important. (The history can already be used, even when it's only
        partially loaded.)
        """
        while False:
            yield

    @abstractmethod
    def store_string(self, string: str) -> None:
        """
        Store the string in persistent storage.
        """


class ThreadedHistory(History):
    """
    Wrapper around `History` implementations that run the `load()` generator in
    a thread.

    Use this to increase the start-up time of prompt_toolkit applications.
    History entries are available as soon as they are loaded. We don't have to
    wait for everything to be loaded.
    """

    def __init__(self, history: History) -> None:
        super().__init__()

        self.history = history

        self._load_thread: threading.Thread | None = None

        # Lock for accessing/manipulating `_loaded_strings` and `_loaded`
        # together in a consistent state.
        self._lock = threading.Lock()

        # Events created by each `load()` call. Used to wait for new history
        # entries from the loader thread.
        self._string_load_events: list[threading.Event] = []

        # Texts that were forgotten while the single background load pass may
        # still be streaming a snapshot taken before the deletion. The loader
        # skips these, so a late snapshot cannot re-add deleted records. New
        # appends of the same text go through `append_string` and are not
        # affected.
        self._forgotten_strings: set[str] = set()

        # Keep this wrapper's cache and listeners in sync when the wrapped
        # backend forgets (also when `forget_string` is called directly on the
        # wrapped history while a `Buffer` uses this wrapper).
        self.history.add_forget_listener(self._on_inner_history_forgotten)

    def _on_inner_history_forgotten(self, text: str, removed_count: int) -> None:
        self._forgotten_strings.add(text)
        with self._lock:
            self._loaded_strings = [
                item for item in self._loaded_strings if item != text
            ]
        self._notify_forget(text, removed_count)

    def forget_string(self, text: str) -> int:
        """
        Forget ``text`` from the wrapped history.

        This delegates to the wrapped backend (for
        :class:`FileHistory`, pass ``forget_enabled=True`` to its constructor)
        and reconciles the threaded loader's in-memory list.
        """
        return self.history.forget_string(text)

    async def load(self) -> AsyncGenerator[str, None]:
        """
        Like `History.load(), but call `self.load_history_strings()` in a
        background thread.
        """
        # Start the load thread, if this is called for the first time.
        if not self._load_thread:
            self._load_thread = threading.Thread(
                target=self._in_load_thread,
                daemon=True,
            )
            self._load_thread.start()

        # Consume the `_loaded_strings` list, using asyncio.
        loop = get_running_loop()

        # Create threading Event so that we can wait for new items.
        event = threading.Event()
        event.set()
        self._string_load_events.append(event)

        items_yielded = 0

        try:
            while True:
                # Wait for new items to be available.
                # (Use a timeout, because the executor thread is not a daemon
                # thread. The "slow-history.py" example would otherwise hang if
                # Control-C is pressed before the history is fully loaded,
                # because there's still this non-daemon executor thread waiting
                # for this event.)
                got_timeout = await loop.run_in_executor(
                    None, lambda: event.wait(timeout=0.5)
                )
                if not got_timeout:
                    continue

                # Read new items (in lock).
                def in_executor() -> tuple[list[str], bool]:
                    with self._lock:
                        new_items = self._loaded_strings[items_yielded:]
                        done = self._loaded
                        event.clear()
                    return new_items, done

                new_items, done = await loop.run_in_executor(None, in_executor)

                items_yielded += len(new_items)

                for item in new_items:
                    yield item

                if done:
                    break
        finally:
            self._string_load_events.remove(event)

    def _in_load_thread(self) -> None:
        try:
            # Start with an empty list. In case `append_string()` was called
            # before `load()` happened. Then `.store_string()` will have
            # written these entries back to disk and we will reload it.
            self._loaded_strings = []

            for item in self.history.load_history_strings():
                # A forget may have happened after this load snapshot was
                # taken. Don't let stale records back into the cache.
                if item in self._forgotten_strings:
                    continue

                with self._lock:
                    self._loaded_strings.append(item)

                for event in self._string_load_events:
                    event.set()
        finally:
            with self._lock:
                self._loaded = True
            for event in self._string_load_events:
                event.set()

    def append_string(self, string: str) -> None:
        with self._lock:
            self._loaded_strings.insert(0, string)
        self.store_string(string)

    # All of the following are proxied to `self.history`.

    def load_history_strings(self) -> Iterable[str]:
        return self.history.load_history_strings()

    def store_string(self, string: str) -> None:
        self.history.store_string(string)

    def __repr__(self) -> str:
        return f"ThreadedHistory({self.history!r})"


class InMemoryHistory(History):
    """
    :class:`.History` class that keeps a list of all strings in memory.

    In order to prepopulate the history, it's possible to call either
    `append_string` for all items or pass a list of strings to `__init__` here.
    """

    def __init__(self, history_strings: Sequence[str] | None = None) -> None:
        super().__init__()
        # Emulating disk storage.
        if history_strings is None:
            self._storage = []
        else:
            self._storage = list(history_strings)

    def load_history_strings(self) -> Iterable[str]:
        yield from self._storage[::-1]

    def store_string(self, string: str) -> None:
        self._storage.append(string)

    def forget_string(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("text must be a str")

        removed_count = self._storage.count(text)
        if removed_count:
            self._storage = [item for item in self._storage if item != text]
            self._loaded_strings = [
                item for item in self._loaded_strings if item != text
            ]
            self._notify_forget(text, removed_count)
        return removed_count


class DummyHistory(History):
    """
    :class:`.History` object that doesn't remember anything.
    """

    def load_history_strings(self) -> Iterable[str]:
        return []

    def store_string(self, string: str) -> None:
        pass

    def append_string(self, string: str) -> None:
        # Don't remember this.
        pass


_StrOrBytesPath = Union[str, bytes, "os.PathLike[str]", "os.PathLike[bytes]"]


class FileHistory(History):
    """
    :class:`.History` class that stores all strings in a file.

    :param filename: Path of the history file.
    :param forget_enabled: When True, :meth:`forget_string` is available to
        permanently remove records exactly equal to a given text. The file is
        rewritten atomically (temporary file + rename) and access is
        coordinated with a sidecar lock so that interleaved
        ``append_string``/``forget_string`` calls from multiple processes are
        serializable. This mode is disabled by default, keeping the original
        append-only behavior.
    """

    def __init__(
        self,
        filename: _StrOrBytesPath,
        forget_enabled: bool = False,
    ) -> None:
        self.filename = filename
        self.forget_enabled = forget_enabled

        # Normalized path (str or bytes) used for the lock/rewrite bookkeeping.
        self._path: str | bytes = os.fspath(filename)
        if isinstance(self._path, bytes):
            self._lock_path: str | bytes = self._path + b".lock"
        else:
            self._lock_path = self._path + ".lock"

        super().__init__()

    def load_history_strings(self) -> Iterable[str]:
        # Reverse the order, because newest items have to go first.
        return iter(self._read_history_records())

    def _read_history_records(self) -> list[str]:
        """
        Parse the history file and return all records in newest-first order.

        This is the single place where the on-disk format is decoded;
        `load_history_strings` streams the result and `forget_string` uses it
        for its read-modify-write cycle.
        """
        strings: list[str] = []
        lines: list[str] = []

        def add() -> None:
            if lines:
                # Join and drop trailing newline.
                string = "".join(lines)[:-1]

                strings.append(string)

        if os.path.exists(self.filename):
            with open(self.filename, "rb") as f:
                for line_bytes in f:
                    line = line_bytes.decode("utf-8", errors="replace")

                    if line.startswith("+"):
                        lines.append(line[1:])
                    else:
                        add()
                        lines = []

                add()

        # `strings` is in file order (oldest first); reverse for newest first.
        return strings[::-1]

    def store_string(self, string: str) -> None:
        if self.forget_enabled:
            # Serialize appends against forget's read-rewrite-replace, both
            # within this process and across processes sharing the file.
            with _history_file_lock(self._lock_path):
                self._append_string_to_file(string)
        else:
            # Default mode: exactly the original append-only write path.
            self._append_string_to_file(string)

    def _append_string_to_file(self, string: str) -> None:
        # Save to file.
        with open(self.filename, "ab") as f:

            def write(t: str) -> None:
                f.write(t.encode("utf-8"))

            write(f"\n# {datetime.datetime.now()}\n")
            for line in string.split("\n"):
                write(f"+{line}\n")

    def forget_string(self, text: str) -> int:
        """
        Permanently remove every saved record exactly equal to ``text``.

        All matching records present in the history file when this call takes
        effect are removed (including duplicates and multiline commands). The
        remaining records keep their original order. Return the number of
        removed records.

        :raises TypeError: when ``text`` is not a ``str``.
        :raises ValueError: when this ``FileHistory`` was created without
            ``forget_enabled=True``.
        :raises OSError: when rewriting the file fails before the atomic
            commit; the original history file is left untouched and remains
            readable.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a str")

        if not self.forget_enabled:
            raise ValueError(
                "forget_string() is disabled for this FileHistory. "
                "Create it with FileHistory(path, forget_enabled=True) "
                "to enable forgetting history entries."
            )

        with _history_file_lock(self._lock_path):
            # Read the records that are currently saved. `_read_history_records`
            # yields them newest-first; turn it into file order (oldest-first).
            records_newest_first = self._read_history_records()
            records_oldest_first = records_newest_first[::-1]

            kept = [record for record in records_oldest_first if record != text]
            removed_count = len(records_oldest_first) - len(kept)

            if removed_count == 0:
                return 0

            # Rewrite atomically. Any failure before `os.replace` propagates
            # as OSError and the old file stays in place.
            self._rewrite_history_file(kept)

            # The commit succeeded: reconcile the in-memory cache (newest
            # first, like `_loaded_strings` convention) and notify buffers.
            self._loaded_strings = kept[::-1]
            self._loaded = True
            self._notify_forget(text, removed_count)

            return removed_count

    def _rewrite_history_file(self, records_oldest_first: Sequence[str]) -> None:
        """
        Rewrite the history file with the given records (oldest first) using
        the same on-disk format as :meth:`_append_string_to_file`.

        Write to a temporary file in the same directory, fsync it and atomically
        replace the history path. A failure before the replace raises OSError
        and leaves the previous file intact.
        """
        # ``mkstemp`` is typed for ``str`` paths; decode bytes paths with the
        # filesystem encoding (surrogateescape round-trips them).
        path = os.fsdecode(self._path)
        directory = os.path.dirname(path) or "."
        prefix = ".prompt-toolkit-history-"

        fd, temporary_name = tempfile.mkstemp(prefix=prefix, dir=directory)
        try:
            with os.fdopen(fd, "wb") as f:
                for record in records_oldest_first:
                    f.write(f"\n# {datetime.datetime.now()}\n".encode())
                    for line in record.split("\n"):
                        f.write(f"+{line}\n".encode())

                f.flush()
                os.fsync(f.fileno())

            # Atomic commit.
            os.replace(temporary_name, path)

            # Best-effort fsync of the directory so the rename is durable.
            try:
                dir_fd = os.open(directory, os.O_RDONLY)
            except OSError:
                dir_fd = -1
            if dir_fd >= 0:
                try:
                    os.fsync(dir_fd)
                except OSError:
                    pass
                finally:
                    os.close(dir_fd)
        except BaseException:
            # The commit did not happen; remove our temporary file and keep
            # the original history file readable.
            try:
                os.unlink(temporary_name)
            except OSError:
                pass
            raise

    def __repr__(self) -> str:
        return f"FileHistory({self.filename!r}, forget_enabled={self.forget_enabled!r})"
