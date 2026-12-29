"""
File system watcher for Orion.

Watches folders and says which files have to be taken in again. What that does to the index is up to
the caller, see ingest_with_watchdog() in src/core/ingest.py.
"""

import time
from collections.abc import Callable, Set
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from threading import Condition, Thread, current_thread
from typing import TYPE_CHECKING, Optional

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from src.utilities.utils import ensure_config, log_error, log_info, log_warning

if TYPE_CHECKING:
    from src.utilities.config import OrionConfig

# Windows reports a move to another folder as a deletion with a new file right behind it
MOVE_SECONDS = 2.0


@dataclass
class ChangedFile:
    """A file that is new, was written to, or got its present path."""

    path: str
    renamed_from: set[str] = field(default_factory=set)
    """The paths it had before, as reported by the system."""
    just_deleted: set[str] = field(default_factory=set)
    """Files and folders deleted right before it appeared. It may be one of them, in its new place."""
    due: float = 0.0


class FileWatcher(FileSystemEventHandler):
    """
    Watches folders and hands over each changed file once it has been quiet for a moment.

    One thread works through the files, one after the other, since the index takes one change at a
    time anyway. A file is listed under its present path, however many events led there.
    """

    def __init__(self, on_change: Callable[[ChangedFile], None], config: Optional["OrionConfig"] = None):
        """
        Initialize the file watcher.

        Args:
            on_change: Called with each changed file, in a thread of the watcher
            config: Orion configuration
        """
        super().__init__()
        self.config = ensure_config(config)
        self.watchdog_config = self.config.watchdog
        self._on_change = on_change
        self._observer: Observer | None = None
        self._worker: Thread | None = None
        self._watched_paths: list[str] = []
        self._changed: dict[str, ChangedFile] = {}  # in the order in which they are due
        self._deleted: list[tuple[float, set[str]]] = []
        self._news = Condition()

    # ---- What the system reports, in the observer's thread

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            with self._news:
                since = time.monotonic() - MOVE_SECONDS
                self._deleted = [(when, paths) for when, paths in self._deleted if when >= since]
                self._note(event.src_path, just_deleted=set().union(*(paths for _, paths in self._deleted)))

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            with self._news:
                self._note(event.src_path)

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:  # for a folder there is one more event for each file in it
            with self._news:
                before = self._changed.pop(event.src_path, ChangedFile(event.src_path))
                self._note(event.dest_path, before.renamed_from | {event.src_path}, before.just_deleted)

    def on_deleted(self, event: FileSystemEvent) -> None:
        # The document stays. The path is kept for a moment, in case the file turns up in another folder.
        with self._news:
            before = self._changed.pop(event.src_path, ChangedFile(event.src_path))
            self._deleted.append((time.monotonic(), before.renamed_from | {event.src_path}))

    def _note(self, path: str, renamed_from: Set[str] = frozenset(), just_deleted: Set[str] = frozenset()) -> None:
        file = self._changed.pop(path, None) or ChangedFile(path)
        file.renamed_from |= renamed_from
        file.just_deleted |= just_deleted
        file.due = time.monotonic() + self.watchdog_config.debounce_seconds
        self._changed[path] = file
        self._news.notify()

    # ---- Handing over, in the watcher's own thread

    def _work(self) -> None:
        while (file := self._next()) is not None:
            if self._is_ignored(file.path):
                continue
            log_info(f"File changed: {file.path}", config=self.config)
            try:
                self._on_change(file)
            except Exception as e:
                log_error(f"Error processing changed file {file.path}: {e}", config=self.config)

    def _next(self) -> ChangedFile | None:
        """Wait for the next file that is due. None once this thread is no longer the watcher's."""
        with self._news:
            while self._worker is current_thread():
                file = next(iter(self._changed.values()), None)
                left = file.due - time.monotonic() if file else None
                if left is not None and left <= 0:
                    return self._changed.pop(file.path)
                self._news.wait(left)
        return None

    def _is_ignored(self, path: str) -> bool:
        name = Path(path).name
        return any(fnmatch(name, pattern) or fnmatch(path, pattern) for pattern in self.watchdog_config.ignore_patterns)

    # ---- Start and stop

    def start(self, paths: list[str] | None = None) -> bool:
        """
        Start watching directories for file changes.

        Args:
            paths: List of directory paths to watch. If None, uses config.watchdog.paths

        Returns:
            True if started successfully, False otherwise
        """
        if self.is_watching():
            log_warning("File watcher is already running", config=self.config)
            return False

        valid_paths = []
        for path in map(Path, paths or self.watchdog_config.paths):
            if path.is_dir():
                valid_paths.append(str(path.resolve()))
            else:
                log_warning(f"Watch path is not a directory: {path}", config=self.config)

        if not valid_paths:
            log_error("No valid paths to watch", config=self.config)
            return False

        observer = Observer()
        try:
            for path in valid_paths:
                observer.schedule(self, path, recursive=self.watchdog_config.recursive)
            observer.start()
        except Exception as e:
            log_error(f"Failed to start file watcher: {e}", config=self.config)
            return False

        self._observer = observer
        self._watched_paths = valid_paths
        self._worker = Thread(target=self._work, name="watchdog_worker", daemon=True)
        self._worker.start()
        log_info(f"Watching {valid_paths} (recursive={self.watchdog_config.recursive})", config=self.config)
        return True

    def stop(self) -> bool:
        """
        Stop watching directories. A file that is being taken in at this moment is finished.

        Returns:
            True if stopped successfully, False if the watcher was not running
        """
        if not self.is_watching():
            log_warning("File watcher is not running", config=self.config)
            return False

        self._observer.stop()
        self._observer.join(timeout=5.0)
        with self._news:
            worker, self._worker = self._worker, None
            self._changed.clear()
            self._news.notify_all()
        worker.join(timeout=5.0)
        self._observer = None
        self._watched_paths = []
        log_info("File watcher stopped", config=self.config)
        return True

    def is_watching(self) -> bool:
        """Check if watcher is currently active."""
        return self._observer is not None

    def get_watched_paths(self) -> list[str]:
        """Get list of currently watched paths."""
        return self._watched_paths.copy()

    def get_status(self) -> dict:
        """
        Get watcher status information.

        Returns:
            Dictionary with status details
        """
        return {
            "is_watching": self.is_watching(),
            "watched_paths": self._watched_paths,
            "path_count": len(self._watched_paths),
            "debounce_seconds": self.watchdog_config.debounce_seconds,
            "max_workers": self.watchdog_config.max_workers,
            "ignore_patterns": self.watchdog_config.ignore_patterns,
            "recursive": self.watchdog_config.recursive,
        }
