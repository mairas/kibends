"""The benchmark's comparison of two checkouts (`scripts/benchmark.py`)."""

from pathlib import Path

import benchmark
import pytest

TIMES = ["| case | wall s |", "|---|---|", "| wrap | 1.00 |"]
GAPS = ["", "| case | gap p50 mm | length mm |", "|---|---|---|", "| wrap | 0.2 | 9 |"]


def compared(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    before: list[str],
    after: list[str],
) -> list[str]:
    """The lines `compare_trees` prints after both outputs, for a tree that
    printed `before` and this checkout `after`."""

    def output(tree: Path, python: Path, plot: str) -> list[str]:
        return before if plot == "before" else after

    def synced(*_: object, **__: object) -> None:
        """The tree's virtualenv needs no sync: nothing runs in it."""

    monkeypatch.setattr(benchmark, "run_tree", output)
    monkeypatch.setattr(benchmark.subprocess, "run", synced)
    benchmark.compare_trees(Path("tree"))
    return [line for line in capsys.readouterr().out.splitlines() if "| wrap |" in line]


class TestCompareTrees:
    def test_a_case_in_two_tables_meets_its_row_in_each(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        lines = compared(monkeypatch, capsys, TIMES + GAPS, TIMES + GAPS)

        assert lines == [
            "| wrap | before | 1.00 |",
            "| wrap | after | 1.00 |",
            "| wrap | before | 0.2 | 9 |",
            "| wrap | after | 0.2 | 9 |",
        ]

    def test_a_table_the_tree_lacks_shows_this_checkout_s_rows_alone(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        lines = compared(monkeypatch, capsys, TIMES, TIMES + GAPS)

        assert lines == [
            "| wrap | before | 1.00 |",
            "| wrap | after | 1.00 |",
            "| wrap | after | 0.2 | 9 |",
        ]
