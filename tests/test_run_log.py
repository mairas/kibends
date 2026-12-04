import errno
import os
import stat
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import TextIO

import pytest
from loguru import logger

from kibends import run_log as run_log_module
from kibends.run_log import CUT_NOTICE, KEPT_LOGS, RUN_FILE, run_log

OLD_RUNS = tuple(f"2026-01-01T00-00-{s:02d}-smooth.log" for s in range(KEPT_LOGS))
"""Earlier runs' files, oldest first."""
OLD_RUN_TIME = datetime(2026, 1, 1).timestamp()
"""When the newest of the earlier runs was last written."""


def files(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


class TestRunLog:
    def test_writes_one_file_at_debug_named_by_start_and_operation(
        self, run_logs: Path
    ) -> None:
        with run_log("smooth") as path:
            logger.debug("a burst")
        logger.debug("after the run")
        assert path is not None and path.parent == run_logs
        assert files(run_logs) == [path.name]
        assert RUN_FILE.fullmatch(path.name) and path.name.endswith("-smooth.log")
        (line,) = path.read_text().splitlines()
        assert line.endswith(" - a burst")
        assert " | DEBUG    | " in line
        datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S.%f")

    def test_quick_runs_get_distinct_files_in_start_order(self, run_logs: Path) -> None:
        paths: list[Path | None] = []
        for operation in ("unhop", "smooth", "smooth"):
            with run_log(operation) as path:
                paths.append(path)
        assert len(set(paths)) == len(paths)
        assert files(run_logs) == [p.name for p in paths if p is not None]

    def test_keeps_the_newest_runs_and_no_other_file_is_touched(
        self, run_logs: Path
    ) -> None:
        run_logs.mkdir()
        others = ("notes.txt", "kibends.log", "2026-01-01-smooth.log")
        for name in (*OLD_RUNS, *others):
            (run_logs / name).write_text("")
        with run_log("unhop") as path:
            pass
        assert path is not None
        assert files(run_logs) == sorted((*OLD_RUNS[1:], *others, path.name))

    def test_keeps_the_newest_runs_by_time_whatever_their_names(
        self, run_logs: Path
    ) -> None:
        run_logs.mkdir()
        # A run after the clock went back, named before the older runs.
        newest = "2025-12-31T23-59-59-smooth.log"
        names = (*OLD_RUNS[1:], newest)
        for age, name in enumerate(reversed(names)):
            (run_logs / name).write_text("")
            when = OLD_RUN_TIME - age
            os.utime(run_logs / name, (when, when))
        with run_log("smooth") as path:
            pass
        assert path is not None
        assert files(run_logs) == sorted((*OLD_RUNS[2:], newest, path.name))

    def test_an_old_file_that_cannot_be_deleted_leaves_the_new_one(
        self, run_logs: Path, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        run_logs.mkdir()
        for name in OLD_RUNS:
            (run_logs / name).write_text("")
        stuck = run_logs / OLD_RUNS[0]
        unlink = Path.unlink

        def refusing(self: Path, missing_ok: bool = False) -> None:
            if self == stuck:
                raise PermissionError(f"{self} is open")
            unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", refusing)
        with run_log("smooth") as path:
            logger.info("the run")
        assert path is not None and "the run" in path.read_text()
        assert not [line for line in log if line.startswith("WARNING")]

    def test_an_entry_that_cannot_be_read_leaves_the_new_one(
        self, run_logs: Path, log: list[str]
    ) -> None:
        run_logs.mkdir()
        for name in OLD_RUNS:
            (run_logs / name).write_text("")
        (run_logs / OLD_RUNS[0]).unlink()
        (run_logs / OLD_RUNS[0]).symlink_to(run_logs / "gone")
        with run_log("smooth") as path:
            logger.info("the run")
        assert path is not None and "the run" in path.read_text()
        assert not [line for line in log if line.startswith("WARNING")]

    def test_a_write_failing_mid_run_warns_once_and_the_run_goes_on(
        self, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        real = run_log_module._open  # pyright: ignore[reportPrivateUsage]
        files_opened: list[TextIO] = []

        def opening(
            directory: Path, operation: str, started: datetime
        ) -> tuple[Path, TextIO]:
            path, file = real(directory, operation, started)
            files_opened.append(file)
            return path, file

        def full(_text: str) -> int:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(run_log_module, "_open", opening)
        with run_log("smooth") as path:
            logger.debug("before")
            monkeypatch.setattr(files_opened[0], "write", full)
            logger.debug("during")
            logger.info("after")
        assert path is not None and "before" in path.read_text()
        warnings = [line for line in log if line.startswith("WARNING")]
        assert len(warnings) == 1 and "No space left" in warnings[0]
        assert "INFO after" in log[-2]

    def test_cuts_the_file_at_its_cap_with_a_notice_last(self, run_logs: Path) -> None:
        cap = 200
        with run_log("smooth", cap=cap) as path:
            for i in range(20):
                logger.debug(f"record {i}")
        assert path is not None
        lines = path.read_text().splitlines()
        assert lines[-1] == CUT_NOTICE.format(cap=cap)
        assert 0 < len(lines) - 1 < 20
        assert len("".join(f"{line}\n" for line in lines[:-1]).encode()) <= cap

    @pytest.mark.skipif(
        sys.platform == "win32" or os.geteuid() == 0,
        reason="needs a directory permissions can close",
    )
    def test_an_unwritable_directory_warns_once_and_the_run_goes_on(
        self, run_logs: Path, log: list[str]
    ) -> None:
        run_logs.mkdir()
        run_logs.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            with run_log("smooth") as path:
                logger.info("the run")
        finally:
            run_logs.chmod(stat.S_IRWXU)
        assert path is None
        warnings = [line for line in log if line.startswith("WARNING")]
        assert len(warnings) == 1 and "Cannot write the run's log" in warnings[0]
        assert "INFO the run\n" in log

    def test_a_directory_that_cannot_be_created_warns(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
    ) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("")
        monkeypatch.setattr(run_log_module, "log_directory", lambda: blocker / "logs")
        with run_log("unhop") as path:
            pass
        assert path is None
        assert [line[:7] for line in log] == ["WARNING"]

    def test_keeps_only_its_threads_records(self) -> None:
        with run_log("smooth", thread=threading.get_ident()) as path:
            logger.debug("ours")
            other = threading.Thread(target=lambda: logger.debug("theirs"))
            other.start()
            other.join()
        assert path is not None
        (line,) = path.read_text().splitlines()
        assert line.endswith(" - ours")

    def test_ends_with_the_traceback_of_an_exception_leaving_the_run(self) -> None:
        with pytest.raises(ValueError), run_log("smooth") as path:
            raise ValueError("odd copper")
        assert path is not None
        assert path.read_text().rstrip().endswith("ValueError: odd copper")

    def test_an_exit_adds_no_traceback(self) -> None:
        with pytest.raises(SystemExit), run_log("smooth") as path:
            logger.error("No board open")
            raise SystemExit(1)
        assert path is not None
        assert path.read_text().rstrip().endswith(" - No board open")
