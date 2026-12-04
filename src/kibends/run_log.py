"""A DEBUG log of each run, written to a file whatever the console's level.

`run_log` opens one file per run, a smooth or an unhop from the CLI or the
panel, in `log_directory` (the platform's user log directory), named by
the run's start time and operation (`2026-12-04T10-15-03-smooth.log`; a
second run in the same second gets `_2` after the time). Before opening
one it deletes the oldest run files, by modification time, since the
local time in a name goes back when daylight saving time ends, so that
`KEPT_LOGS` remain with the new one; no other file there is touched, and
one that cannot be read or deleted stays.
The file gets every record logged during the run at DEBUG, of one thread
when given one, and, for an exception leaving the run other than
`SystemExit`, its traceback. Past `MAX_LOG_BYTES` it stops writing and
ends with `CUT_NOTICE`.

The log never fails a run: a directory that cannot be created or written
logs one warning and the run goes on without a file, as does a write that
fails mid-run, which warns when the run ends.
"""

import re
import traceback
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

import platformdirs
from loguru import logger

if TYPE_CHECKING:
    from loguru import Message, Record

KEPT_LOGS = 10
"""How many run files the directory keeps, the new run's included."""
MAX_LOG_BYTES = 50 * 1024 * 1024
"""Bytes one run's file may hold before it is cut."""
CUT_NOTICE = "The log was cut here at its cap of {cap} bytes"
RUN_LOG_MESSAGE = "The run's log: {path}"
"""How the CLI and the panel name a failed run's file."""
LOG_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
    "{name}:{function}:{line} - {message}"
)
"""The console's format, loguru's default, uncoloured."""
STAMP_FORMAT = "%Y-%m-%dT%H-%M-%S"
RUN_FILE = re.compile(r"\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d(_\d+)?-[a-z]+\.log")
"""The names `run_log` gives, the only files its retention deletes."""
MAX_SAME_SECOND = 100
"""Runs starting in one second that get a file of their own."""


def log_directory() -> Path:
    """The platform's user log directory for kibends."""
    return Path(platformdirs.user_log_dir("kibends", appauthor=False))


class _CappedFile:
    """A loguru sink writing to `file` until it holds `cap` bytes, then one
    last line saying so; a failed write ends the writing."""

    def __init__(self, file: TextIO, cap: int) -> None:
        self.file = file
        self.cap = cap
        self.written = 0
        self.cut = False
        self.error: OSError | None = None

    def write(self, text: str) -> None:
        if self.cut or self.error is not None:
            return
        size = len(text.encode())
        try:
            if self.written + size > self.cap:
                self.cut = True
                self.file.write(CUT_NOTICE.format(cap=self.cap) + "\n")
                return
            self.file.write(text)
            self.written += size
        except OSError as e:
            self.error = e

    def __call__(self, message: Message) -> None:
        self.write(message)


def _prune(directory: Path) -> None:
    """Delete the oldest run files, by modification time and then name, so
    that `KEPT_LOGS - 1` remain; one that cannot be read or deleted is
    left."""
    runs: list[tuple[int, str, Path]] = []
    for p in directory.iterdir():
        if RUN_FILE.fullmatch(p.name):
            try:
                runs.append((p.stat().st_mtime_ns, p.name, p))
            except OSError as e:
                logger.debug(f"Cannot read the old run log {p}: {e}")
    runs.sort()
    for *_, old in runs[: max(0, len(runs) - (KEPT_LOGS - 1))]:
        try:
            old.unlink(missing_ok=True)
        except OSError as e:
            logger.debug(f"Cannot delete the old run log {old}: {e}")


def _open(directory: Path, operation: str, started: datetime) -> tuple[Path, TextIO]:
    """A new run file for `operation`, started at `started`."""
    stamp = started.strftime(STAMP_FORMAT)
    for n in range(1, MAX_SAME_SECOND + 1):
        time = stamp if n == 1 else f"{stamp}_{n}"
        if any(directory.glob(f"{time}-*.log")):
            continue
        path = directory / f"{time}-{operation}.log"
        try:
            return path, path.open("x", encoding="utf-8", buffering=1)
        except FileExistsError:
            continue
    raise FileExistsError(f"{MAX_SAME_SECOND} runs started at {stamp}")


@contextmanager
def run_log(
    operation: str, *, thread: int | None = None, cap: int = MAX_LOG_BYTES
) -> Generator[Path | None]:
    """Log the run of `operation` at DEBUG to a new file, only the records
    of `thread` when given, and yield its path, or None when it could not
    be opened."""
    directory = log_directory()
    opened: tuple[Path, TextIO] | None = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        _prune(directory)
        opened = _open(directory, operation, datetime.now())
    except OSError as e:
        logger.warning(f"Cannot write the run's log in {directory}: {e}")
    if opened is None:
        yield None
        return
    path, file = opened

    def ours(record: Record) -> bool:
        return thread is None or record["thread"].id == thread

    sink = _CappedFile(file, cap)
    handler = logger.add(sink, level="DEBUG", format=LOG_FORMAT, filter=ours)
    try:
        yield path
    except BaseException as e:
        if not isinstance(e, SystemExit):
            sink.write("".join(traceback.format_exception(e)))
        raise
    finally:
        logger.remove(handler)
        try:
            file.close()
        except OSError as e:
            sink.error = sink.error or e
        if sink.error is not None:
            logger.warning(f"Cannot write the run's log {path}: {sink.error}")
