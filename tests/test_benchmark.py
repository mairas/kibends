"""The benchmark's measures of where copper rests, and its comparison of
two checkouts (`scripts/benchmark.py`)."""

from pathlib import Path

import benchmark
import numpy as np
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


class TestWeightedQuantiles:
    def test_equal_weights_give_the_middle_value(self) -> None:
        values = np.array([0.3, 0.1, 0.2])

        (median,) = benchmark.weighted_quantiles(values, np.ones(3), [0.5])

        assert median == 0.2

    def test_a_value_counts_by_its_weight(self) -> None:
        values = np.array([0.1, 0.2])
        weights = np.array([1.0, 3.0])

        low, median = benchmark.weighted_quantiles(values, weights, [0.1, 0.5])

        # The values stand at the middles of their spans, 0.5 and 2.5 of 4.
        assert low == 0.1
        assert median == pytest.approx(0.1 + 0.1 * (2.0 - 0.5) / 2.0)


class TestSamples:
    def test_pieces_cover_the_polyline(self) -> None:
        points = np.array([[0.0, 0.0], [0.1, 0.0], [0.1, 0.035]])

        middles, pieces = benchmark.samples(points)

        assert pieces.sum() == pytest.approx(0.135)
        assert pieces.max() <= benchmark.SAMPLE_STEP + 1e-12
        assert np.all(middles[:, 0] <= 0.1)


class TestNearest:
    def test_each_point_s_nearest_other(self) -> None:
        points = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])

        assert list(benchmark.nearest(points)) == [1.0, 1.0, 2.0]
