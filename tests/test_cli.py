import builtins
import ctypes
import importlib.metadata
import itertools
import json
import math
import re
import signal
import subprocess
import sys
import types
from collections import Counter
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Literal, NoReturn, assert_never, cast, get_args

import conftest
import kipy.board
import kipy.board_types as kbt
import numpy as np
import pytest
import scenarios
import shapely
from conftest import (
    BOARD_FRAME,
    COMMIT_CALLS,
    HOLDERS,
    NM_ROUNDING,
    PAD_HALF_SIZE,
    PRESSED,
    REPORTED,
    RETURN_SIGNAL_VIA,
    RETURN_VIAS_APART,
    STRAIGHT_TOLERANCE,
    UNKNOWN_TYPE,
    BurstClock,
    CommitBoard,
    FakeKiCad,
    Hop,
    Ticking,
    gap_range,
    holding,
    hop,
    kipy_arc,
    kipy_circle,
    kipy_copper_zone,
    kipy_footprint,
    kipy_group,
    kipy_pad,
    kipy_rect,
    kipy_rectangle,
    kipy_text,
    kipy_track,
    kipy_via,
    kipy_zone,
    netclass,
    neutral_distance,
    nm,
    return_via_board,
    rotate_field,
    vec,
    via_ids,
)
from kipy.errors import ApiError
from kipy.errors import ConnectionError as KiCadConnectionError
from kipy.geometry import Vector2
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.proto.board.board_types_pb2 import DrillShape, PadType, ViaType
from kipy.proto.board.board_types_pb2 import FootprintInstance as FootprintProto
from kipy.proto.common.envelope_pb2 import ApiStatusCode
from kipy.util.board_layer import iter_copper_layers
from loguru import logger
from shapely.geometry import LineString, MultiLineString, Point, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import linemerge, unary_union

import kibends.optimize as optimize_module
from kibends import _core, cli, commit, plot, present, run_log
from kibends import run as pipeline
from kibends import unhop as unhop_module
from kibends.bursts import (
    DEFAULT_SETTINGS,
    INSIDE_TOLERANCE,
    Burst,
    Check,
    Objective,
    OptimizerSettings,
    Stop,
)
from kibends.chain import JUNCTION_TOLERANCE_NM, NM_PER_MM, Point2
from kibends.coords import UserFrame
from kibends.energy import (
    EnergyParams,
    FloatArray,
)
from kibends.inside import INSIDE_MESSAGE
from kibends.neighbours import ChainInput
from kibends.obstacles import (
    COURTYARD_GAP,
    EDGE_CLEARANCE,
    HOLE_CLEARANCE,
    HOLE_TO_HOLE,
    Obstacles,
)
from kibends.optimize import MAX_ABNORMAL_BURSTS, Progress, optimize_chains
from kibends.pair_blocks import Hold, PairBlock
from kibends.pairs import GAP_TOLERANCE, BendCheck, offset_pair
from kibends.polylines import measure
from kibends.results import PairResult, PolylineStats, RunResult, Termination
from kibends.run_log import RUN_LOG_MESSAGE
from kibends.snapshot import (
    KICAD_MAX_ERROR,
    BoardSnapshot,
    SelectionError,
    Via,
)
from kibends.via_moves import MovingVias
from kibends.vias import StaticPad, StaticVia, ViaInput

WIDTH = 0.25
CLEARANCE = 0.2
PAD = (3.2, 0.8)
"""Other-net pad inside the L's inner corner, between the L and its chord."""
LOCKED_ACROSS_CHORD = ((1.5, 2.5), (2.5, 1.5))
"""Other-net track across the chord the L would otherwise be pulled to."""
ON_CHORD = (2.2, 1.8)
"""Pad centre inside the L, near enough its chord to block it."""
STUB_TOUCH = (2, 0)
"""Where a same-net stub ends, mid-way along the L's first leg."""


SHORTENING_REPULSION = 0.3
SHORTENING_RANGE = 1.0
"""Repulsion and range under which `l_board`'s L and `z_bus_board`'s
tracks shorten: the defaults keep the L farther from its pad and spread
the bus's tracks apart, at the cost of their length."""
SHORTENING = (
    f"--repulsion={SHORTENING_REPULSION:g}",
    f"--range={SHORTENING_RANGE:g}",
)


def l_chain() -> list[kbt.Track]:
    return [
        kipy_track("a", "SIG", (0, 0), (4, 0), width=WIDTH),
        kipy_track("b", "SIG", (4, 0), (4, 4), width=WIDTH),
    ]


def l_board(
    *, refuse_create: bool = False, push_error: BaseException | None = None
) -> CommitBoard:
    chain = l_chain()
    return CommitBoard(
        selection=list(chain),
        tracks=list(chain),
        pads=[kipy_pad("pad", "GND", *PAD)],
        refuse_create=refuse_create,
        push_error=push_error,
    )


WIDE = 0.5
NARROW = 0.25
WIDTH_CHANGE = (12.0, 4.0)
"""Where `width_change` narrows, at its corner."""


def width_change() -> list[kbt.Track]:
    """A WIDE route from the origin narrowing to NARROW at `WIDTH_CHANGE`,
    ending at (20, 4): 20.396 mm straight."""
    return [
        kipy_track("w1", "SIG", (0, 0), (8, 0), width=WIDE),
        kipy_track("w2", "SIG", (8, 0), WIDTH_CHANGE, width=WIDE),
        kipy_track("n", "SIG", WIDTH_CHANGE, (20, 4), width=NARROW),
    ]


def straight_board() -> CommitBoard:
    """A straight chain in free space: nothing to optimise."""
    track = kipy_track("a", "SIG", (0, 0), (10, 0), width=WIDTH)
    return CommitBoard(selection=[track], tracks=[track])


@pytest.fixture(autouse=True)
def keep_test_log_sinks(monkeypatch: pytest.MonkeyPatch) -> None:
    def configure_logging(*, verbose: bool) -> None:
        pass

    monkeypatch.setattr(cli, "configure_logging", configure_logging)


COARSE = OptimizerSettings(spacing=0.3, settled_change=0.003, burst_maxiter=30)


SPACING_MEASURED = 1e-3
"""Relative difference between a reported bend radius and the committed
tracks' own at the same spacing, from their rounding to nanometres; a
different spacing scales the radius of a corner with it."""
RETURN_SETTLED = 0.01
"""mm from where their push and pull balance within which a via and its
return via settle, and by more than which the default's pull must bring
them nearer for "nearer" to be told apart from where they settle. A
measured margin, not a placement a user needs: on `return_via_board` they
settle within 0.005 mm of the balance, and the default brings them 0.59
mm nearer or more."""
BALANCED = "--attraction=0.25"
"""The argument for a weight whose pull stays below the push beyond the
clearance and standoff of `return_via_board`'s vias, so that they balance
about 2.25 mm apart; the default pulls harder."""
RETURN_TRADED = 0.01
"""mm the default's pull may lengthen a route by to bring its via nearer a
return via, against the run without attraction: a length no signal on a
board can tell apart."""


def at(settings: OptimizerSettings) -> Callable[..., RunResult]:
    """`optimize_chains` at `settings`, but the time limit and the weighting
    the run gives it."""
    real: Callable[..., RunResult] = optimize_chains

    def optimize(
        chains: object, params: object, given: OptimizerSettings, **kwargs: object
    ) -> RunResult:
        return real(
            chains,
            params,
            replace(
                settings,
                time_limit=given.time_limit,
                weight_by_width=given.weight_by_width,
            ),
            **kwargs,
        )

    return optimize


@pytest.fixture
def coarse_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real optimizer at coarse settings, about 5x faster.

    For tests of error mapping and commit wiring, which need a real smoothed
    chain but not a finely smoothed one.
    """
    monkeypatch.setattr(pipeline, "optimize_chains", at(COARSE))


GRID_ORIGIN = (1.0, 2.0)
"""A grid origin away from the page origin, in mm, which every printed
position is relative to."""


def off_grid(board: CommitBoard) -> CommitBoard:
    """`board` with its grid origin at GRID_ORIGIN."""
    board.grid_origin = GRID_ORIGIN
    return board


@pytest.fixture
def connect(monkeypatch: pytest.MonkeyPatch) -> Connector:
    return Connector(monkeypatch)


class Connector:
    """Points kipy.KiCad() at a fake board, or makes it fail."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.connections: list[dict[str, object]] = []
        """The options of each connection the run opened, in order."""

    def to(self, board: CommitBoard) -> CommitBoard:
        def kicad(**options: object) -> FakeKiCad:
            self.connections.append(options)
            return FakeKiCad(board)

        self.monkeypatch.setattr(pipeline.kipy, "KiCad", kicad)
        return board

    def failing(self, error: Exception) -> None:
        class Failing:
            def __init__(self, **options: object) -> None:
                pass

            def get_board(self) -> None:
                raise error

        self.monkeypatch.setattr(pipeline.kipy, "KiCad", Failing)


def run(*args: str) -> None:
    cli.main(["smooth", *args])


@pytest.fixture
def reports(monkeypatch: pytest.MonkeyPatch) -> list[pipeline.RunReport]:
    """The report of each run the command makes, which it does not print."""
    captured: list[pipeline.RunReport] = []
    real = cli.run_smooth

    def spy(
        options: pipeline.SmoothOptions,
        on_optimized: Callable[[pipeline.OptimizerReport], None],
        *,
        stop: Callable[[], bool] | None = None,
        on_stage: Callable[[pipeline.Stage], None] = lambda _stage: None,
    ) -> pipeline.RunReport:
        report = real(options, on_optimized, stop=stop, on_stage=on_stage)
        captured.append(report)
        return report

    monkeypatch.setattr(cli, "run_smooth", spy)
    return captured


def exit_message(log: list[str], *args: str) -> str:
    """The one error a failing run logs."""
    with pytest.raises(SystemExit) as raised:
        run(*args)
    assert raised.value.code == 1
    errors = [line for line in log if line.startswith("ERROR")]
    assert len(errors) == 1
    return errors[0]


class TestSmooth:
    def test_commits_tracks_that_clear_the_pad(self, connect: Connector) -> None:
        board = connect.to(l_board())

        run(*SHORTENING)

        assert sorted(board.deleted) == ["a", "b"]
        assert "push_commit" in board.calls
        created = cast(list[kbt.Track], board.created)
        assert all(type(t) is kbt.Track for t in created)
        assert {t.width for t in created} == {nm(WIDTH)}
        assert {t.net.name for t in created} == {"SIG"}
        x, y = PAD
        h = PAD_HALF_SIZE
        pad = box(x - h, y - h, x + h, y + h)
        required = CLEARANCE + WIDTH / 2
        for t in created:
            assert segment(t).distance(pad) >= required - NM_ROUNDING
        drawn = sum(segment(t).length for t in l_chain())
        assert created_path(board).length < drawn

    @pytest.mark.usefixtures("coarse_optimizer")
    @pytest.mark.parametrize("by", HOLDERS)
    def test_a_track_keepout_holds_the_chain_out(
        self, connect: Connector, by: str
    ) -> None:
        # Across the L's chord, which the chain straightens to without it.
        area = box(1.5, 1.5, 2.5, 2.5)
        keepout = kipy_zone(kipy_rect(*area.bounds), [BL.BL_F_Cu])
        chain = l_chain()
        board = CommitBoard(selection=list(chain), tracks=list(chain))
        connect.to(holding(board, by, keepout))

        run()

        assert sorted(board.deleted) == ["a", "b"]
        for t in cast(list[kbt.Track], board.created):
            assert segment(t).distance(area) >= WIDTH / 2 - NM_ROUNDING
        drawn = sum(segment(t).length for t in chain)
        assert created_path(board).length < drawn

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_tee_moves_its_junction_and_commits_branches_that_meet_there(
        self, connect: Connector
    ) -> None:
        tee = [
            kipy_track("a", "SIG", (0, 0), (5, 0), width=WIDTH),
            kipy_track("b", "SIG", (5, 0), (10, 0), width=WIDTH),
            kipy_track("c", "SIG", (5, 0), (5, 5), width=WIDTH),
        ]
        board = connect.to(CommitBoard(selection=list(tee), tracks=list(tee)))

        run()

        assert sorted(board.deleted) == ["a", "b", "c"]
        degree = Counter(
            (p.x, p.y)
            for t in cast(list[kbt.Track], board.created)
            for p in (t.start, t.end)
        )
        (junction,) = [p for p, n in degree.items() if n == 3]
        ends = {p for p, n in degree.items() if n == 1}
        assert ends == {(nm(0), nm(0)), (nm(10), nm(0)), (nm(5), nm(5))}
        assert set(degree.values()) <= {1, 2, 3}
        # Pulled toward the branches' Fermat point, 5 tan 30 deg below the bar.
        assert junction[0] == pytest.approx(nm(5), abs=nm(0.01))
        assert nm(2.0) < junction[1] < nm(3.2)

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_junction_reaching_a_branch_s_pad_commits_the_others_there(
        self, connect: Connector
    ) -> None:
        # The branch to the pad meets the bar at 157 deg, past the 120 deg
        # beyond which the Fermat point is the pad's anchor itself.
        anchor = (5.0, 1.0)
        tee = [
            kipy_track("a", "SIG", (0, 0), (5, 0), width=WIDTH),
            kipy_track("b", "SIG", (5, 0), (10, 0), width=WIDTH),
            kipy_track("c", "SIG", (5, 0), anchor, width=WIDTH),
        ]
        board = connect.to(anchored_board(tee, "pad", anchor))

        run()

        assert sorted(board.deleted) == ["a", "b", "c"]
        degree = Counter(
            (p.x, p.y)
            for t in cast(list[kbt.Track], board.created)
            for p in (t.start, t.end)
        )
        # The branch to the pad is gone, and the other two end on its
        # anchor, where KiCad's footprint drag carries them.
        assert degree == {(nm(0), nm(0)): 1, (nm(10), nm(0)): 1, (nm(5), nm(1)): 2}

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_track_ending_mid_track_joins_it_at_a_junction(
        self, connect: Connector
    ) -> None:
        tee = [
            kipy_track("a", "SIG", (0, 0), (10, 0), width=WIDTH),
            kipy_track("c", "SIG", (5, 5), (5, 0), width=WIDTH),
        ]
        board = connect.to(CommitBoard(selection=list(tee), tracks=list(tee)))

        run()

        assert sorted(board.deleted) == ["a", "c"]
        degree = Counter(
            (p.x, p.y)
            for t in cast(list[kbt.Track], board.created)
            for p in (t.start, t.end)
        )
        (junction,) = [p for p, n in degree.items() if n == 3]
        ends = {p for p, n in degree.items() if n == 1}
        assert ends == {(nm(0), nm(0)), (nm(10), nm(0)), (nm(5), nm(5))}
        assert nm(2.0) < junction[1] < nm(3.2)

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_neck_down_overlapping_along_its_line_stays_on_it(
        self, connect: Connector
    ) -> None:
        tracks = [
            kipy_track("thin", "SIG", (0, 0), (10, 0), width=0.25),
            kipy_track("w1", "SIG", (9.775, 0), (10, 0), width=0.5),
            kipy_track("w2", "SIG", (10, 0), (20, 0), width=0.5),
        ]
        board = connect.to(CommitBoard(selection=list(tracks), tracks=list(tracks)))

        run()

        created = cast(list[kbt.Track], board.created)
        line = LineString([(0, 0), (20, 0)])
        assert all(line.distance(segment(t)) <= NM_ROUNDING for t in created)
        thin, wide = (
            unary_union([segment(t) for t in created if t.width == nm(w)])
            for w in (0.25, 0.5)
        )
        assert thin.covers(LineString([(0, 0), (9.775, 0)]))
        assert wide.covers(LineString([(10, 0), (20, 0)]))
        assert thin.union(wide).covers(line)

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_width_change_moves_and_commits_one_straight_line(
        self, connect: Connector
    ) -> None:
        tracks = width_change()
        board = connect.to(CommitBoard(selection=list(tracks), tracks=list(tracks)))

        # Weighed by width, the change would slide to the wide end.
        run("--equal-weight")

        assert sorted(board.deleted) == ["n", "w1", "w2"]
        created = cast(list[kbt.Track], board.created)
        (wide,) = [t for t in created if t.width == nm(WIDE)]
        (narrow,) = [t for t in created if t.width == nm(NARROW)]
        assert (wide.start.x, wide.start.y) == (0, 0)
        assert (wide.end.x, wide.end.y) == (narrow.start.x, narrow.start.y)
        assert (narrow.end.x, narrow.end.y) == (nm(20), nm(4))
        line = LineString([(0, 0), (20, 4)])
        assert line.distance(Point(segment(wide).coords[-1])) < STRAIGHT_TOLERANCE

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_one_width_commits_the_same_with_equal_weight_to_the_bit(
        self, connect: Connector
    ) -> None:
        def committed(*args: str) -> list[tuple[int, int, int, int, int]]:
            board = connect.to(l_board())
            run(*args)
            return [
                (t.start.x, t.start.y, t.end.x, t.end.y, t.width)
                for t in cast(list[kbt.Track], board.created)
            ]

        weighed = committed()

        assert len(weighed) > len(l_chain())
        assert weighed == committed("--equal-weight")

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_weighed_by_width_a_loose_width_change_slides_to_the_wide_end(
        self, connect: Connector
    ) -> None:
        tracks = width_change()
        board = connect.to(CommitBoard(selection=list(tracks), tracks=list(tracks)))

        run()

        # A millimetre of the wide route costs twice one of the narrow, so
        # nothing of the wide route is left: one narrow straight track.
        assert sorted(board.deleted) == ["n", "w1", "w2"]
        (narrow,) = cast(list[kbt.Track], board.created)
        assert narrow.width == nm(NARROW)
        assert (narrow.start.x, narrow.start.y) == (0, 0)
        assert (narrow.end.x, narrow.end.y) == (nm(20), nm(4))

    @pytest.mark.usefixtures("coarse_optimizer")
    @pytest.mark.parametrize("holder", ["pad", "track"])
    def test_copper_at_a_width_change_keeps_both_ends_there(
        self, connect: Connector, holder: str
    ) -> None:
        tracks = width_change()
        board = CommitBoard(selection=list(tracks), tracks=list(tracks))
        if holder == "pad":
            board.pads = [kipy_pad("p", "SIG", *WIDTH_CHANGE)]
        else:
            board.tracks.append(
                kipy_track("u", "SIG", WIDTH_CHANGE, (12, 8), width=NARROW)
            )
        connect.to(board)

        run()

        # The narrow side, held at both ends, is straight and stays as drawn.
        assert sorted(board.deleted) == ["w1", "w2"]
        at = (nm(WIDTH_CHANGE[0]), nm(WIDTH_CHANGE[1]))
        assert at in ends(cast(list[kbt.Track], board.created))

    def test_an_untouched_tee_along_one_track_commits_nothing(
        self, connect: Connector, log: list[str]
    ) -> None:
        tee = [
            kipy_track("a", "SIG", (0, 0), (10, 0), width=WIDTH),
            kipy_track("c", "SIG", (5, 5), (5, 0), width=WIDTH),
        ]
        board = connect.to(
            CommitBoard(
                selection=list(tee),
                tracks=list(tee),
                pads=[kipy_pad("pad", "SIG", 5, 0)],
            )
        )

        run()

        assert board.calls == []
        assert any("Nothing to do" in line for line in log)

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_split_track_is_replaced_whole_when_one_part_changes(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        tee = [
            kipy_track("a", "SIG", (0, 0), (10, 0), width=WIDTH),
            kipy_track("b", "SIG", (10, 0), (10, 4), width=WIDTH),
            kipy_track("c", "SIG", (5, 5), (5, 0), width=WIDTH),
        ]
        board = connect.to(
            CommitBoard(
                selection=list(tee),
                tracks=list(tee),
                pads=[kipy_pad("pad", "SIG", 5, 0)],
            )
        )

        run()

        assert sorted(board.deleted) == ["a", "b"]
        (report,) = reports
        assert sorted(c.changed for c in report.chains) == [False, True, True]
        created = cast(list[kbt.Track], board.created)
        assert unary_union([segment(t) for t in created]).covers(
            LineString([(0, 0), (5, 0)])
        )

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_change_spreads_through_two_split_tracks(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        tracks = [
            kipy_track("a1", "SIG", (0, -3), (0, 0), width=WIDTH),
            kipy_track("a", "SIG", (0, 0), (10, 0), width=WIDTH),
            kipy_track("b", "SIG", (10, 0), (20, 0), width=WIDTH),
            kipy_track("s", "SIG", (5, 5), (5, 0), width=WIDTH),
            kipy_track("t", "SIG", (15, 5), (15, 0), width=WIDTH),
        ]
        board = connect.to(
            CommitBoard(
                selection=list(tracks),
                tracks=list(tracks),
                pads=[kipy_pad("p1", "SIG", 5, 0), kipy_pad("p2", "SIG", 15, 0)],
            )
        )

        run()

        assert sorted(board.deleted) == ["a", "a1", "b"]
        (report,) = reports
        assert sum(c.changed for c in report.chains) == 3
        created = cast(list[kbt.Track], board.created)
        assert unary_union([segment(t) for t in created]).covers(
            LineString([(15, 0), (20, 0)])
        )

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_locked_other_net_track_in_the_selection_stays_an_obstacle(
        self, connect: Connector
    ) -> None:
        chain = l_chain()
        locked = kipy_track(
            "locked", "GND", *LOCKED_ACROSS_CHORD, width=WIDTH, locked=True
        )
        board = connect.to(
            CommitBoard(selection=[*chain, locked], tracks=[*chain, locked])
        )

        run()

        assert sorted(board.deleted) == ["a", "b"]
        obstacle = LineString(LOCKED_ACROSS_CHORD)
        required = CLEARANCE + WIDTH
        for t in cast(list[kbt.Track], board.created):
            segment = LineString(
                [(t.start.x / 1e6, t.start.y / 1e6), (t.end.x / 1e6, t.end.y / 1e6)]
            )
            assert segment.distance(obstacle) >= required - NM_ROUNDING

    def test_same_net_stub_on_the_chain_keeps_its_touch_point(
        self, connect: Connector
    ) -> None:
        chain = l_chain()
        stub = kipy_track("stub", "SIG", (2, -3), STUB_TOUCH, width=WIDTH)
        board = connect.to(
            CommitBoard(
                selection=list(chain),
                tracks=[*chain, stub],
                pads=[kipy_pad("pad", "GND", *PAD)],
            )
        )

        run()

        assert sorted(board.deleted) == ["a", "b"]
        ends = Counter(
            (p.x, p.y)
            for t in cast(list[kbt.Track], board.created)
            for p in (t.start, t.end)
        )
        assert sorted(p for p, n in ends.items() if n == 1) == [
            (0, 0),
            (nm(4), nm(4)),
        ]
        assert ends[nm(STUB_TOUCH[0]), nm(STUB_TOUCH[1])] == 2
        assert (nm(4), 0) not in ends

    @pytest.mark.usefixtures("coarse_optimizer")
    @pytest.mark.parametrize("tip", [-0.25, -0.245, -0.24, -0.1])
    def test_selected_stub_ending_in_the_chains_copper_joins_it_at_a_junction(
        self, connect: Connector, tip: float
    ) -> None:
        chain = l_chain()
        stub = kipy_track("stub", "SIG", (2, -3), (2, tip), width=WIDTH)
        tracks = [*chain, stub]
        board = connect.to(CommitBoard(selection=list(tracks), tracks=list(tracks)))

        run()

        assert sorted(board.deleted) == ["a", "b", "stub"]
        degree = Counter(
            (p.x, p.y)
            for t in cast(list[kbt.Track], board.created)
            for p in (t.start, t.end)
        )
        assert sorted(p for p, n in degree.items() if n == 1) == [
            (0, 0),
            (nm(2), nm(-3)),
            (nm(4), nm(4)),
        ]
        assert list(degree.values()).count(3) == 1

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_stub_crossing_the_route_past_its_copper_is_left_behind(
        self,
        connect: Connector,
        reports: list[pipeline.RunReport],
        log: list[str],
    ) -> None:
        # Copper of one net does not interact, and the stub ends beyond the
        # route's copper, so nothing holds the two together: the route
        # straightens off the stub, which stays as drawn, two pieces of SIG.
        route = [
            kipy_track("r1", "SIG", (0, 0), (4, -1), width=WIDTH),
            kipy_track("r2", "SIG", (4, -1), (6, -1), width=WIDTH),
            kipy_track("r3", "SIG", (6, -1), (10, 0), width=WIDTH),
        ]
        stub = kipy_track("stub", "SIG", (5, -3), (5, -0.6), width=WIDTH)
        tracks = [*route, stub]
        board = connect.to(CommitBoard(selection=list(tracks), tracks=list(tracks)))

        run()

        (report,) = reports
        assert report.committed
        assert sorted(board.deleted) == ["r1", "r2", "r3"]
        assert board.selected_ids() == [
            "stub",
            *board.assigned_ids,
        ]
        created = cast(list[kbt.Track], board.created)
        points = [(p.x, p.y) for t in created for p in (t.start, t.end)]
        assert all(abs(y) < nm(0.01) for _, y in points)
        assert {(0, 0), (nm(10), 0)} <= set(points)
        # The fake board has no outline, which is the only warning.
        assert not any(
            line.startswith(("WARNING", "ERROR")) and "Edge.Cuts" not in line
            for line in log
        )

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_dry_run_prints_the_outcome_and_commits_nothing(
        self, connect: Connector, capsys: pytest.CaptureFixture[str]
    ) -> None:
        board = connect.to(l_board())

        run("--dry-run")

        assert board.calls == []
        assert board.selected_ids() == ["a", "b"]
        assert "Optimizer: converged" in capsys.readouterr().out

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_failure_to_select_after_the_push_still_reports_committed(
        self, connect: Connector, reports: list[pipeline.RunReport], log: list[str]
    ) -> None:
        board = connect.to(l_board())
        board.select_error = ApiError("busy", code=ApiStatusCode.AS_BUSY)

        run()

        (report,) = reports
        assert report.committed
        lines = [line for line in log if "Could not select" in line]
        assert [line.split()[0] for line in lines] == ["DEBUG"]

    def test_nothing_to_do_begins_no_commit(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(straight_board())

        run()

        assert board.calls == []
        assert any("Nothing to do" in line for line in log)

    def test_options_reach_the_optimizer(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connect.to(straight_board())
        seen: dict[str, object] = {}
        real_build: Callable[..., Obstacles] = pipeline.build_obstacles

        def build_spy(*args: object, **kwargs: object) -> Obstacles:
            seen.update(kwargs)
            return real_build(*args, **kwargs)

        def optimize_spy(*args: object, **kwargs: object) -> NoReturn:
            seen["params"] = args[1]
            seen["settings"] = args[2]
            raise SystemExit(0)

        monkeypatch.setattr(pipeline, "build_obstacles", build_spy)
        monkeypatch.setattr(pipeline, "optimize_chains", optimize_spy)

        with pytest.raises(SystemExit):
            run(
                "--repulsion=2",
                "--range=0.4",
                "--attraction=0.4",
                "--attraction-range=2.5",
                "--edge-clearance=0.5",
                "--hole-clearance=0.1",
                "--time-limit=30",
            )

        params = cast(EnergyParams, seen["params"])
        assert (params.repulsion, params.falloff_range) == (2.0, 0.4)
        assert (params.attraction, params.attraction_range) == (0.4, 2.5)
        assert (seen["edge_clearance"], seen["hole_clearance"]) == (0.5, 0.1)
        assert cast(OptimizerSettings, seen["settings"]).time_limit == 30.0

    @pytest.mark.usefixtures("coarse_optimizer")
    @pytest.mark.parametrize(
        ("args", "expected"), [((), 0.01), (("--chord-tolerance=0.025",), 0.025)]
    )
    def test_chord_tolerance_reaches_simplify(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        args: tuple[str, ...],
        expected: float,
    ) -> None:
        connect.to(l_board())
        seen: dict[str, object] = {}
        real_simplify: Callable[..., list[FloatArray]] = pipeline.simplify_chains

        def simplify_spy(*a: object, **kwargs: object) -> list[FloatArray]:
            seen.update(kwargs)
            return real_simplify(*a, **kwargs)

        monkeypatch.setattr(pipeline, "simplify_chains", simplify_spy)

        run("--dry-run", *args)

        assert seen["tolerance"] == expected

    def test_negative_weight_is_rejected(self) -> None:
        with pytest.raises(SystemExit) as raised:
            run("--repulsion=-1")

        assert raised.value.code == 2

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_iteration_cap_warns_and_still_commits(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
    ) -> None:
        board = connect.to(l_board())
        real: Callable[..., RunResult] = pipeline.optimize_chains

        def capped(*args: object, **kwargs: object) -> RunResult:
            return replace(real(*args, **kwargs), termination=Termination.ITERATION_CAP)

        monkeypatch.setattr(pipeline, "optimize_chains", capped)

        run("--max-iterations=350")

        (warning,) = [line for line in log if line.startswith("WARNING The optimizer")]
        assert "cap of 350 outer iterations per spacing level" in warning
        assert "final spacing without converging" in warning
        assert "push_commit" in board.calls

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_run_given_up_without_progress_says_so_and_commits_nothing(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        board = connect.to(l_board())

        def failing(
            objective: Objective,
            start: FloatArray,
            revert: Check,
            settings: OptimizerSettings,
            stop: Stop | None = None,
        ) -> Burst:
            return Burst(start.copy(), abnormal=True)

        monkeypatch.setattr(optimize_module, "run_burst", failing)

        run()

        (outcome,) = capsys.readouterr().out.splitlines()
        assert outcome.startswith(f"Optimizer: {Termination.GAVE_UP.value} after ")
        assert any("Nothing to do" in line for line in log)
        assert "begin_commit" not in board.calls

    def test_a_run_given_up_after_progress_says_so_and_commits(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        board = connect.to(l_board())
        real = optimize_module.run_burst

        def failing(
            objective: Objective,
            start: FloatArray,
            revert: Check,
            settings: OptimizerSettings,
            stop: Stop | None = None,
        ) -> Burst:
            return replace(
                real(objective, start, revert, settings, stop), abnormal=True
            )

        monkeypatch.setattr(optimize_module, "run_burst", failing)

        run()

        (outcome,) = capsys.readouterr().out.splitlines()
        assert outcome.startswith(f"Optimizer: {Termination.GAVE_UP.value} after ")
        assert "converged" not in outcome
        assert not any(
            line.startswith("WARNING") and "abnormal" in line for line in log
        )
        assert "push_commit" in board.calls

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_time_limit_commits_the_best_state_after_the_burst_past_it(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # At one spacing, as each coarse level would count the limit again.
        one_spacing = replace(COARSE, coarse_spacings=())
        capped = connect.to(l_board())
        monkeypatch.setattr(
            pipeline, "optimize_chains", at(replace(one_spacing, max_iterations=1))
        )
        run()
        monkeypatch.setattr(pipeline, "optimize_chains", at(one_spacing))
        monkeypatch.setattr(pipeline, "monotonic", BurstClock(monkeypatch))
        capsys.readouterr()
        board = connect.to(l_board())

        run("--time-limit=0.5")

        out = capsys.readouterr().out
        assert re.search(
            r"^Optimizer: time limit reached after 1 iterations in \d+\.\d s,",
            out,
            re.MULTILINE,
        )
        assert any(line.startswith("WARNING") and "time limit" in line for line in log)
        assert "push_commit" in board.calls
        # The one burst of a single chain is the first outer iteration.
        assert [segment(t) for t in cast(list[kbt.Track], board.created)] == [
            segment(t) for t in cast(list[kbt.Track], capped.created)
        ]

    @pytest.mark.parametrize(
        "coarse",
        # The limit passes with the first burst, which runs at the first
        # spacing of the schedule; at a coarse level the run still reaches
        # the final spacing.
        [COARSE.coarse_spacings, ()],
        ids=["at a coarse level", "at the final level"],
    )
    def test_a_time_limit_warns_that_it_stopped_without_converging(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
        coarse: tuple[float, ...],
    ) -> None:
        connect.to(l_board())
        optimized = at(replace(COARSE, coarse_spacings=coarse))
        runs: list[RunResult] = []

        def spy(*args: object, **kwargs: object) -> RunResult:
            result = optimized(*args, **kwargs)
            runs.append(result)
            return result

        monkeypatch.setattr(pipeline, "optimize_chains", spy)
        monkeypatch.setattr(pipeline, "monotonic", BurstClock(monkeypatch))

        run("--dry-run", "--time-limit=0.5")

        (result,) = runs
        assert result.termination is Termination.TIME_LIMIT
        assert not result.before_final_spacing
        (stopped,) = [
            line
            for line in log
            if line.startswith("WARNING The optimizer stopped at its time limit")
        ]
        assert "time limit without converging" in stopped
        assert not any("before reaching the final spacing" in line for line in log)

    def test_reports_the_optimize_stages_wall_time(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connect.to(l_board())
        options = cli.smooth_options(cli.parse_args(["smooth", "-n"]))
        clock = Ticking(step=0.0)
        monkeypatch.setattr(pipeline, "monotonic", clock)

        def optimizing(*args: object, **kwargs: object) -> RunResult:
            clock.now += 10.0
            return at(COARSE)(*args, **kwargs)

        monkeypatch.setattr(pipeline, "optimize_chains", optimizing)
        optimized: list[pipeline.OptimizerReport] = []

        report = pipeline.run_smooth(options, optimized.append)

        assert report.elapsed == optimized[0].elapsed == 10.0

    @pytest.mark.parametrize(
        "option",
        [
            "--time-limit=0",
            "--time-limit=-1",
            "--time-limit=nan",
            "--time-limit=inf",
            "--stall-tolerance=nan",
            "--settled-change=0",
            "--stall-tolerance=-0.001",
            "--stall-window=0",
            "--stall-window=1.5",
            "--max-iterations=0",
            "--burst-iterations=-3",
            "--lbfgs-ftol=0",
            "--lbfgs-gtol=-1e-6",
        ],
    )
    def test_stop_rules_must_be_positive(
        self, option: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as raised:
            run(option)

        assert raised.value.code == 2
        assert f"argument {option.split('=')[0]}:" in capsys.readouterr().err

    def test_stop_rules_reach_the_settings(self) -> None:
        options = cli.smooth_options(
            cli.parse_args(
                [
                    "smooth",
                    "--settled-change=0.002",
                    "--stall-tolerance=0.01",
                    "--stall-window=5",
                    "--max-iterations=50",
                    "--burst-iterations=40",
                    "--lbfgs-ftol=1e-8",
                    "--lbfgs-gtol=1e-6",
                    "--time-limit=60",
                ]
            )
        )

        s = options.settings
        assert s.settled_change == 0.002
        assert (s.stall_tolerance, s.stall_window) == (0.01, 5)
        assert (s.max_iterations, s.burst_maxiter, s.time_limit) == (50, 40, 60.0)
        assert (s.lbfgs_ftol, s.lbfgs_gtol) == (1e-8, 1e-6)

    def test_stop_rules_default_to_the_optimizers(self) -> None:
        options = cli.smooth_options(cli.parse_args(["smooth"]))

        assert options.settings == DEFAULT_SETTINGS

    def test_tracks_are_weighed_by_width_unless_equal_weight(self) -> None:
        def weighed(*args: str) -> bool:
            options = cli.smooth_options(cli.parse_args(["smooth", *args]))
            return options.settings.weight_by_width

        assert weighed()
        assert not weighed("--equal-weight")

    @pytest.mark.parametrize(
        ("args", "coarse", "final"),
        [
            (("--spacing", "1.6", "0.4", "0.1"), (1.6, 0.4), 0.1),
            (("--spacing", "0.05"), (), 0.05),
            (
                ("--spacing", "12.8", "6.4", "3.2", "1.6", "0.8", "0.4", "0.2", "0.1"),
                (12.8, 6.4, 3.2, 1.6, 0.8, 0.4, 0.2),
                0.1,
            ),
        ],
        ids=["levels", "one", "most"],
    )
    def test_the_spacing_schedule_ends_at_the_final_spacing(
        self, args: tuple[str, ...], coarse: tuple[float, ...], final: float
    ) -> None:
        options = cli.smooth_options(cli.parse_args(["smooth", *args]))

        assert options.settings.coarse_spacings == coarse
        assert options.settings.spacing == final

    @pytest.mark.parametrize(
        "values",
        [
            ("0.1", "0.4"),
            ("0.4", "0.4"),
            ("0",),
            ("-0.1",),
            ("nan",),
            ("inf", "0.1"),
            ("0.2",),
            ("0.4", "0.2"),
            ("25.6", "12.8", "6.4", "3.2", "1.6", "0.8", "0.4", "0.2", "0.1"),
        ],
        ids=[
            "increasing",
            "repeated",
            "zero",
            "negative",
            "nan",
            "infinite",
            "coarse-final",
            "coarse-final-after-levels",
            "nine",
        ],
    )
    def test_a_bad_spacing_schedule_is_rejected(
        self, values: tuple[str, ...], capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as raised:
            cli.parse_args(["smooth", "--spacing", *values])

        assert raised.value.code == 2
        assert "argument --spacing:" in capsys.readouterr().err

    def test_a_rising_schedule_is_named_as_typed(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit):
            cli.parse_args(["smooth", "--spacing", "0.4", "1.6"])

        assert "coarsest first, got 0.4 1.6\n" in capsys.readouterr().err

    def test_the_final_spacing_reaches_the_optimizer_and_the_reports(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        reports: list[pipeline.RunReport],
    ) -> None:
        board = connect.to(l_board())
        given: list[OptimizerSettings] = []
        real = at(COARSE)

        def spy(
            chains: object, params: object, settings: OptimizerSettings, **kw: object
        ) -> RunResult:
            given.append(settings)
            return real(chains, params, settings, **kw)

        monkeypatch.setattr(pipeline, "optimize_chains", spy)

        run("--spacing", "0.05")

        ((settings,), (report,)) = given, reports
        assert (settings.coarse_spacings, settings.spacing) == ((), 0.05)
        committed = np.array(created_path(board).coords)
        tightest = report.chains[0].after.tightest_bend_radius
        assert tightest == pytest.approx(
            measure(committed, 0.05).tightest_bend_radius, rel=SPACING_MEASURED
        )
        assert tightest != pytest.approx(
            measure(committed, DEFAULT_SETTINGS.spacing).tightest_bend_radius,
            rel=SPACING_MEASURED,
        )

    def test_settled_change_is_half_the_chord_tolerance(self) -> None:
        args = cli.parse_args(["smooth", "--chord-tolerance=0.04"])

        assert cli.smooth_options(args).settings.settled_change == 0.02

    def test_a_given_settled_change_wins_over_the_chord_tolerance(self) -> None:
        args = ["smooth", "--chord-tolerance=0.04", "--settled-change=0.003"]

        options = cli.smooth_options(cli.parse_args(args))

        assert options.settings.settled_change == 0.003


class TestProjectClearances:
    """Edge, hole and hole-to-hole clearance from the project file (`rules`),
    or the flags."""

    @staticmethod
    def seen(
        connect: Connector, monkeypatch: pytest.MonkeyPatch, *args: str
    ) -> dict[str, object]:
        """The clearances the obstacle fields and the optimizer get in a run
        of `straight_board` whose project file gives 0.5, 0.2 and 0.4 mm."""
        seen: dict[str, object] = {}
        real_build: Callable[..., Obstacles] = pipeline.build_obstacles

        def build_spy(*a: object, **kwargs: object) -> Obstacles:
            seen.update(kwargs)
            return real_build(*a, **kwargs)

        def optimize_spy(*_a: object, **kwargs: object) -> NoReturn:
            seen["optimizer"] = kwargs["hole_clearance"]
            seen["hole_to_hole"] = kwargs["hole_to_hole"]
            raise SystemExit(0)

        monkeypatch.setattr(pipeline, "build_obstacles", build_spy)
        monkeypatch.setattr(pipeline, "optimize_chains", optimize_spy)
        with pytest.raises(SystemExit):
            run(*args)
        return {
            k: seen[k]
            for k in ("edge_clearance", "hole_clearance", "optimizer", "hole_to_hole")
        }

    @pytest.fixture
    def project(self, connect: Connector, tmp_path: Path) -> CommitBoard:
        rules = {
            "min_copper_edge_clearance": 0.5,
            "min_hole_clearance": 0.2,
            "min_hole_to_hole": 0.4,
        }
        settings = {"board": {"design_settings": {"rules": rules}}}
        (tmp_path / "boat.kicad_pro").write_text(json.dumps(settings))
        board = straight_board()
        board.project_path, board.project_name = str(tmp_path), "boat"
        return connect.to(board)

    @pytest.mark.usefixtures("project")
    def test_come_from_the_project_file(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        assert self.seen(connect, monkeypatch) == {
            "edge_clearance": 0.5,
            "hole_clearance": 0.2,
            "optimizer": 0.2,
            "hole_to_hole": 0.4,
        }
        assert sum("from boat.kicad_pro" in line for line in log) == 1

    @pytest.mark.usefixtures("project")
    def test_flags_win_over_the_project_file(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self.seen(
            connect,
            monkeypatch,
            "--edge-clearance=0.1",
            "--hole-clearance=0.3",
            "--hole-to-hole=0.6",
        ) == {
            "edge_clearance": 0.1,
            "hole_clearance": 0.3,
            "optimizer": 0.3,
            "hole_to_hole": 0.6,
        }

    def test_without_a_project_are_the_defaults(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connect.to(straight_board())

        assert self.seen(connect, monkeypatch) == {
            "edge_clearance": EDGE_CLEARANCE,
            "hole_clearance": HOLE_CLEARANCE,
            "optimizer": HOLE_CLEARANCE,
            "hole_to_hole": HOLE_TO_HOLE,
        }

    def test_a_rule_below_the_default_warns_naming_its_flag(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        log: list[str],
    ) -> None:
        settings = {"board": {"design_settings": {"rules": {"min_hole_to_hole": 0}}}}
        (tmp_path / "boat.kicad_pro").write_text(json.dumps(settings))
        board = straight_board()
        board.project_path, board.project_name = str(tmp_path), "boat"
        connect.to(board)

        self.seen(connect, monkeypatch)

        (warning,) = [m for m in log if "min_hole_to_hole" in m]
        assert warning.startswith("WARNING")
        assert warning.rstrip().endswith("give --hole-to-hole to override it")

    def test_flags_default_to_the_project(self) -> None:
        options = cli.smooth_options(cli.parse_args(["smooth"]))

        assert (
            options.edge_clearance,
            options.hole_clearance,
            options.hole_to_hole,
        ) == (None, None, None)


def stopping(monkeypatch: pytest.MonkeyPatch, given: Callable[[], bool]) -> None:
    """Make the command's run ask `given` in place of its Ctrl-C stop, as the
    panel's runs do."""
    real = cli.run_smooth

    def asking(
        options: pipeline.SmoothOptions,
        on_optimized: Callable[[pipeline.OptimizerReport], None],
        *,
        stop: Callable[[], bool] | None = None,
        on_stage: Callable[[pipeline.Stage], None] = lambda _stage: None,
    ) -> pipeline.RunReport:
        return real(options, on_optimized, stop=given, on_stage=on_stage)

    monkeypatch.setattr(cli, "run_smooth", asking)


class TestStop:
    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_stop_while_optimizing_commits_the_best_state(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        reports: list[pipeline.RunReport],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        board = connect.to(l_board())
        clock = BurstClock(monkeypatch)
        stopping(monkeypatch, lambda: clock.bursts >= 1)

        run()

        (report,) = reports
        assert report.termination is Termination.STOPPED
        assert report.iterations == 1
        assert report.committed
        assert "push_commit" in board.calls
        assert capsys.readouterr().out.startswith("Optimizer: stopped after 1 ")

    @pytest.mark.parametrize(
        "stage", [pipeline.Stage.READING, pipeline.Stage.OBSTACLES]
    )
    def test_a_stop_before_optimizing_ends_the_run_with_nothing_changed(
        self,
        stage: pipeline.Stage,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        board = connect.to(l_board())

        def optimizing(*args: object, **kwargs: object) -> NoReturn:
            raise AssertionError("optimized after a stop")

        monkeypatch.setattr(pipeline, "optimize_chains", optimizing)
        options = cli.smooth_options(cli.parse_args(["smooth"]))
        stages: list[pipeline.Stage] = []
        optimized: list[pipeline.OptimizerReport] = []

        report = pipeline.run_smooth(
            options,
            optimized.append,
            stop=lambda: stage in stages,
            on_stage=stages.append,
        )

        assert stages[-1] is stage
        assert report.termination is Termination.STOPPED
        assert not report.changes and not report.committed
        assert report.scope.tracks == 2
        assert optimized == []
        assert "begin_commit" not in board.calls

    def test_a_stop_while_the_optimizer_sets_up_ends_the_run_with_nothing_changed(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        board = connect.to(l_board())
        built: list[object] = []
        real = cast(
            Callable[..., object],
            optimize_module._problem_of,  # pyright: ignore[reportPrivateUsage]
        )

        def building(*args: object, **kwargs: object) -> object:
            built.append(real(*args, **kwargs))
            return built[-1]

        monkeypatch.setattr(optimize_module, "_problem_of", building)
        options = cli.smooth_options(cli.parse_args(["smooth"]))
        optimized: list[pipeline.OptimizerReport] = []

        report = pipeline.run_smooth(
            options, optimized.append, stop=lambda: bool(built)
        )

        assert built
        assert report.termination is Termination.STOPPED
        assert report.iterations == 0
        assert not report.changes and not report.committed
        assert optimized == []
        assert "begin_commit" not in board.calls

    def test_a_stop_before_anything_changed_says_so(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        board = connect.to(l_board())
        stopping(monkeypatch, lambda: True)

        run()

        assert capsys.readouterr().out == ""
        assert any(line.startswith("INFO Stopped") for line in log)
        assert not any("Nothing to do" in line for line in log)
        assert "begin_commit" not in board.calls

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_skip_ends_coarse_levels_and_the_run_commits_from_the_final_one(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(l_board())
        options = cli.smooth_options(cli.parse_args(["smooth"]))

        report = pipeline.run_smooth(options, skip=lambda _level: True)

        assert report.termination is not Termination.STOPPED
        assert report.committed
        assert "push_commit" in board.calls
        assert any(line.startswith("INFO Next level asked for") for line in log)


class TestSettingsPath:
    def test_a_run_reports_the_settings_file_of_the_board_it_read(
        self, tmp_path: Path, connect: Connector
    ) -> None:
        board = l_board()
        board.project_path = str(tmp_path)
        connect.to(board)
        options = cli.smooth_options(cli.parse_args(["smooth"]))

        report = pipeline.run_smooth(options, stop=lambda: True)

        assert report.settings_path == tmp_path / "board.kibends.toml"

    @pytest.mark.usefixtures("coarse_optimizer")
    @pytest.mark.parametrize("project", [True, False], ids=["project", "none"])
    def test_a_committed_run_reports_it_and_a_board_without_a_project_none(
        self, project: bool, tmp_path: Path, connect: Connector
    ) -> None:
        board = l_board()
        if project:
            board.project_path = str(tmp_path / "board.kicad_pro")
        connect.to(board)
        options = cli.smooth_options(cli.parse_args(["smooth"]))

        report = pipeline.run_smooth(options)

        assert report.committed
        assert report.settings_path == (
            tmp_path / "board.kibends.toml" if project else None
        )


class Started:
    """Records the options of each run the command starts, which stops
    after reading and reports `committed`, and `switched_to` as its settings
    file where given."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.options: list[pipeline.SmoothOptions] = []
        self.committed = False
        self.switched_to: Path | None = None
        real = cli.run_smooth

        def spy(
            options: pipeline.SmoothOptions,
            on_optimized: Callable[[pipeline.OptimizerReport], None],
            *,
            stop: Callable[[], bool] | None = None,
            on_stage: Callable[[pipeline.Stage], None] = lambda _stage: None,
        ) -> pipeline.RunReport:
            self.options.append(options)
            report = real(options, on_optimized, stop=lambda: True, on_stage=on_stage)
            report = replace(report, committed=self.committed)
            if self.switched_to is not None:
                report = replace(report, settings_path=self.switched_to)
            return report

        monkeypatch.setattr(cli, "run_smooth", spy)

    @property
    def only(self) -> pipeline.SmoothOptions:
        (options,) = self.options
        return options


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> Started:
    return Started(monkeypatch)


SETTINGS_FILE = "board.kibends.toml"
"""The settings file of `l_board`'s board file."""


def settings_board(
    connect: Connector, directory: Path, text: str | None = None
) -> Path:
    """`l_board` in a project at `directory`, with a settings file holding
    `text` where given; the file's path."""
    board = l_board()
    board.project_path = str(directory)
    connect.to(board)
    path = directory / SETTINGS_FILE
    if text is not None:
        path.write_text(text)
    return path


OFF_SWITCHES: Mapping[str, Callable[[pipeline.SmoothOptions], bool]] = {
    "add_free_vias": lambda options: options.add_free_vias,
    "allow_via_in_pad": lambda options: options.allow_via_in_pad,
    "move_footprints": lambda options: options.move_footprints,
}
"""The switches, off by default, that the settings file may turn on, by
key, and what each sets."""


def above_debug(log: list[str], text: str) -> list[str]:
    """The lines of `log` above DEBUG that hold `text`."""
    return [line for line in log if not line.startswith("DEBUG") and text in line]


class TestSettingsFile:
    """The board's settings file as the defaults under the flags
    (`settings`)."""

    def test_a_value_it_sets_is_the_default(
        self, connect: Connector, tmp_path: Path, started: Started, log: list[str]
    ) -> None:
        settings_board(connect, tmp_path, "repulsion = 2\n")

        run()

        assert started.only.params.repulsion == 2
        (line,) = above_debug(log, SETTINGS_FILE)
        assert line.startswith(f"INFO Read the settings file {SETTINGS_FILE}: ")
        assert "repulsion 2 from the file" in line
        assert f"range {present.DEFAULT_RANGE:g} by default" in line

    def test_a_flag_wins_over_it(
        self, connect: Connector, tmp_path: Path, started: Started, log: list[str]
    ) -> None:
        settings_board(connect, tmp_path, "repulsion = 2\n")

        run("--repulsion", "3")

        assert started.only.params.repulsion == 3
        assert "repulsion 3 as given" in "".join(above_debug(log, SETTINGS_FILE))

    def test_gives_every_setting_it_holds(
        self, connect: Connector, tmp_path: Path, started: Started
    ) -> None:
        settings_board(
            connect,
            tmp_path,
            'ground_nets = ["GND", "AGND"]\n'
            "time_limit = 12\n"
            "max_iterations = 40\n"
            "weight_by_width = false\n"
            "add_free_vias = true\n"
            "allow_via_in_pad = true\n"
            "move_footprints = true\n"
            "rotate_footprints = false\n"
            "repulsion = 0.7\n"
            "range = 1.5\n"
            "attraction = 0.5\n"
            "attraction_range = 2.5\n"
            "spacing = [0.4, 0.05]\n"
            'kibends_version = "0.0.1"\n',
        )

        run()

        options = started.only
        assert options.ground_nets == ("GND", "AGND")
        assert options.settings.time_limit == 12
        assert options.settings.max_iterations == 40
        assert not options.settings.weight_by_width
        assert options.add_free_vias and options.allow_via_in_pad
        assert options.move_footprints and not options.rotate_footprints
        assert (options.params.repulsion, options.params.falloff_range) == (0.7, 1.5)
        assert (options.params.attraction, options.params.attraction_range) == (
            0.5,
            2.5,
        )
        assert options.settings.coarse_spacings == (0.4,)
        assert options.settings.spacing == 0.05

    @pytest.mark.parametrize("key", OFF_SWITCHES)
    def test_a_switch_it_turns_on_is_on_and_logged_unless_a_flag_turns_it_off(
        self,
        key: str,
        connect: Connector,
        tmp_path: Path,
        started: Started,
        log: list[str],
    ) -> None:
        switched = OFF_SWITCHES[key]
        label = key.replace("_", " ")
        flag = f"--no-{key.replace('_', '-')}"
        settings_board(connect, tmp_path, f"{key} = true\n")

        run()
        run(flag)

        on, off = started.options
        assert switched(on) and not switched(off)
        (line,) = [m for m in log if f"turns on {label}" in m]
        assert line == f"INFO {SETTINGS_FILE} turns on {label}; {flag} turns it off\n"

    def test_rotation_it_turns_off_is_off_and_logged_unless_a_flag_turns_it_on(
        self, connect: Connector, tmp_path: Path, started: Started, log: list[str]
    ) -> None:
        settings_board(connect, tmp_path, "rotate_footprints = false\n")

        run()
        run("--rotate-footprints")

        off, on = started.options
        assert not off.rotate_footprints and on.rotate_footprints
        (line,) = [m for m in log if "rotate footprints;" in m]
        assert line == (
            f"INFO {SETTINGS_FILE} turns off rotate footprints; "
            "--rotate-footprints turns it on\n"
        )

    def test_a_file_without_the_footprint_keys_moves_none_and_lets_them_rotate(
        self, connect: Connector, tmp_path: Path, started: Started, log: list[str]
    ) -> None:
        settings_board(connect, tmp_path, "repulsion = 2\n")

        run()

        assert not started.only.move_footprints
        assert started.only.rotate_footprints
        (line,) = above_debug(log, SETTINGS_FILE)
        assert "move footprints off by default" in line
        assert "rotate footprints on by default" in line

    @pytest.mark.parametrize("key", OFF_SWITCHES)
    def test_a_switch_is_off_without_a_file_or_a_flag_and_on_with_its_flag(
        self, key: str, connect: Connector, tmp_path: Path, started: Started
    ) -> None:
        switched = OFF_SWITCHES[key]
        settings_board(connect, tmp_path, f"{key} = false\n")

        run(f"--{key.replace('_', '-')}")
        (tmp_path / SETTINGS_FILE).unlink()
        run()

        given, plain = started.options
        assert switched(given) and not switched(plain)

    def test_its_weight_by_width_is_the_negation_of_equal_weight(
        self, connect: Connector, tmp_path: Path, started: Started
    ) -> None:
        settings_board(connect, tmp_path, "weight_by_width = false\n")

        run()
        run("--no-equal-weight")

        equal, weighed = started.options
        assert not equal.settings.weight_by_width
        assert weighed.settings.weight_by_width

    def test_ignore_settings_runs_with_the_defaults_and_no_extra_connection(
        self, connect: Connector, tmp_path: Path, started: Started, log: list[str]
    ) -> None:
        settings_board(
            connect, tmp_path, "repulsion = 2\nadd_free_vias = true\nspacing = [0.05]\n"
        )

        run("--ignore-settings")

        assert started.only == cli.smooth_options(cli.parse_args(["smooth"]))
        assert len(connect.connections) == 1
        assert above_debug(log, SETTINGS_FILE) == []

    @pytest.mark.parametrize("project", [False, True], ids=["no project", "no file"])
    def test_without_a_file_are_the_defaults_logged_only_at_debug(
        self,
        project: bool,
        connect: Connector,
        tmp_path: Path,
        started: Started,
        log: list[str],
    ) -> None:
        if project:
            settings_board(connect, tmp_path)
        else:
            connect.to(l_board())

        run()

        assert started.only == cli.smooth_options(cli.parse_args(["smooth"]))
        assert [m for m in log if "setting" in m.lower() and "DEBUG" not in m] == []
        assert len(connect.connections) == 2

    def test_a_key_it_ignores_warns_and_takes_the_default(
        self, connect: Connector, tmp_path: Path, started: Started, log: list[str]
    ) -> None:
        settings_board(connect, tmp_path, 'repulsion = "high"\ncolour = "red"\n')

        run()

        assert started.only.params.repulsion == present.DEFAULT_REPULSION
        warnings = [m for m in log if m.startswith("WARNING")]
        assert len(warnings) == 2
        assert "repulsion" in warnings[0] and "colour" in warnings[1]
        assert all(m.rstrip().endswith("it is ignored") for m in warnings)

    def test_a_footprint_switch_that_is_not_a_boolean_warns_and_is_its_default(
        self, connect: Connector, tmp_path: Path, started: Started, log: list[str]
    ) -> None:
        settings_board(
            connect, tmp_path, 'move_footprints = "yes"\nrotate_footprints = 0\n'
        )

        run()

        assert not started.only.move_footprints
        assert started.only.rotate_footprints
        assert [m for m in log if m.startswith("WARNING")] == [
            f"WARNING {SETTINGS_FILE} gives move_footprints as 'yes', which is "
            "not true or false; it is ignored\n",
            f"WARNING {SETTINGS_FILE} gives rotate_footprints as 0, which is "
            "not true or false; it is ignored\n",
        ]

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            (
                "spacing = [0.1, 0.4]\n",
                "spacing must fall strictly, coarsest first, got 0.1, 0.4",
            ),
            ("spacing = []\n", "spacing needs a value"),
            ("spacing = [0.4, -0.1]\n", "spacing must be positive"),
            ("spacing = [0.4, 0.2]\n", "spacing the final spacing"),
            ("repulsion = -1\n", "repulsion must not be negative"),
            ("attraction = nan\n", "attraction must be a finite number"),
            ("range = 0\n", "range must be positive"),
            ("attraction_range = 0\n", "attraction_range must be positive"),
            ("time_limit = 0\n", "time_limit must be positive"),
            ("max_iterations = 0\n", "max_iterations must be positive"),
            ("repulsion = = 2\n", "Cannot read board.kibends.toml, line 1: "),
        ],
        ids=[
            "rising",
            "empty",
            "negative spacing",
            "coarse final",
            "repulsion",
            "nan",
            "range",
            "attraction range",
            "time limit",
            "iterations",
            "unparseable",
        ],
    )
    def test_a_file_the_run_cannot_use_fails_before_the_run_naming_it(
        self,
        text: str,
        message: str,
        connect: Connector,
        tmp_path: Path,
        started: Started,
        log: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        settings_board(connect, tmp_path, text)

        error = exit_message(log)

        assert started.options == []
        assert SETTINGS_FILE in error
        assert message in error
        assert "Traceback" not in capsys.readouterr().err

    def test_an_ipc_failure_reading_the_board_is_worded_like_any_other(
        self, connect: Connector, started: Started, log: list[str]
    ) -> None:
        connect.failing(ApiError("busy", code=ApiStatusCode.AS_BUSY))

        assert present.BUSY_MESSAGE in exit_message(log)
        assert started.options == []

    @pytest.mark.parametrize(
        ("text", "args", "difference"),
        [
            (
                "repulsion = 2\n",
                ("--repulsion", "3"),
                "repulsion 3 where the file has 2",
            ),
            (
                "repulsion = 2\n",
                ("--time-limit", "10"),
                "time limit 10 s where the file has none",
            ),
            (
                "repulsion = 2\nadd_free_vias = true\n",
                ("--ignore-settings",),
                "add free vias off where the file has on, "
                f"repulsion {present.DEFAULT_REPULSION:g} where the file has 2",
            ),
            (
                "move_footprints = true\nrotate_footprints = false\n",
                ("--no-move-footprints", "--rotate-footprints"),
                "move footprints off where the file has on, "
                "rotate footprints on where the file has off",
            ),
        ],
        ids=["flag", "time limit", "ignored", "footprints"],
    )
    def test_a_committed_run_with_other_values_warns_it_no_longer_matches(
        self,
        text: str,
        args: tuple[str, ...],
        difference: str,
        connect: Connector,
        tmp_path: Path,
        started: Started,
        log: list[str],
    ) -> None:
        settings_board(connect, tmp_path, text)
        started.committed = True

        run(*args)

        (warning,) = [m for m in log if m.startswith("WARNING")]
        assert warning == (
            f"WARNING {SETTINGS_FILE} no longer matches the board: this run used "
            f"{difference}\n"
        )
        assert len(connect.connections) == (1 if "--ignore-settings" in args else 2)

    @pytest.mark.parametrize(
        ("text", "committed"),
        [("repulsion = 2\n", False), (None, True), ("repulsion = 3\n", True)],
        ids=["not committed", "no file", "same values"],
    )
    def test_a_run_warns_of_no_mismatch_uncommitted_without_a_file_or_matching(
        self,
        text: str | None,
        committed: bool,
        connect: Connector,
        tmp_path: Path,
        started: Started,
        log: list[str],
    ) -> None:
        settings_board(connect, tmp_path, text)
        started.committed = committed

        run("--repulsion", "3")

        assert [m for m in log if m.startswith("WARNING")] == []

    def test_ignore_settings_runs_over_an_unreadable_file_and_warns_after_a_commit(
        self, connect: Connector, tmp_path: Path, started: Started, log: list[str]
    ) -> None:
        settings_board(connect, tmp_path, "repulsion = = 2\n")
        started.committed = True

        run("--ignore-settings")

        assert started.only.params.repulsion == present.DEFAULT_REPULSION
        (warning,) = [m for m in log if m.startswith("WARNING")]
        assert warning.startswith(
            f"WARNING Cannot read {SETTINGS_FILE}, line 1 to compare it with this run: "
        )

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_real_committed_run_over_other_values_warns_and_leaves_the_file(
        self, connect: Connector, tmp_path: Path, log: list[str]
    ) -> None:
        board = connect.to(l_board())
        board.project_path = str(tmp_path)
        path = tmp_path / SETTINGS_FILE
        path.write_text("# tuned\nrepulsion = 2\n")
        before = path.read_bytes()

        run("--repulsion", "3")

        assert "push_commit" in board.calls
        assert path.read_bytes() == before
        (warning,) = [m for m in log if "no longer matches the board" in m]
        assert warning.startswith("WARNING")
        assert "repulsion 3 where the file has 2" in warning

    @pytest.mark.parametrize("committed", [True, False], ids=["committed", "not"])
    def test_a_board_switch_before_the_run_warns_the_file_was_not_applied(
        self,
        committed: bool,
        connect: Connector,
        tmp_path: Path,
        started: Started,
        log: list[str],
    ) -> None:
        settings_board(connect, tmp_path, "repulsion = 2\n")
        started.switched_to = tmp_path / "other.kibends.toml"
        started.committed = committed

        run()

        (warning,) = [m for m in log if m.startswith("WARNING")]
        assert "settings file was not the one applied" in warning
        assert SETTINGS_FILE in warning and "other.kibends.toml" in warning

    @pytest.mark.parametrize("ignore", [False, True], ids=["read", "ignored"])
    def test_never_creates_or_changes_the_file(
        self, ignore: bool, connect: Connector, tmp_path: Path, started: Started
    ) -> None:
        path = settings_board(connect, tmp_path, "# tuned\nrepulsion =    2\n")
        before = path.read_bytes()
        started.committed = True
        flags = ("--ignore-settings",) if ignore else ()

        run("--repulsion", "3", *flags)
        assert path.read_bytes() == before
        path.unlink()
        run(*flags)

        assert len(started.options) == 2
        assert list(tmp_path.iterdir()) == []

    def test_help_lists_the_switch_pairs_and_ignore_settings(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit):
            cli.parse_args(["smooth", "--help"])

        out = capsys.readouterr().out
        for switch in (
            "add-free-vias",
            "allow-via-in-pad",
            "equal-weight",
            "move-footprints",
            "rotate-footprints",
        ):
            assert re.search(rf"--{switch},\s+--no-{switch}\b", out)
        assert "--ignore-settings" in out
        assert "the board's settings file" in out

    def test_flags_default_to_none_so_the_file_can_fill_them(self) -> None:
        args = cli.parse_args(["smooth"])

        assert [
            getattr(args, name)
            for name in (
                "repulsion",
                "range",
                "attraction",
                "attraction_range",
                "spacing",
                "max_iterations",
                "time_limit",
                "ground_nets",
                "equal_weight",
                "add_free_vias",
                "allow_via_in_pad",
            )
        ] == [None] * 11
        assert not args.ignore_settings


class TestStages:
    @pytest.mark.usefixtures("coarse_optimizer")
    @pytest.mark.parametrize(
        ("board", "args", "committing"),
        [
            (l_board, [], True),
            (l_board, ["-n"], False),
            (straight_board, [], False),
        ],
        ids=["commit", "dry-run", "unchanged"],
    )
    def test_are_reported_in_order_committing_only_with_a_commit(
        self,
        board: Callable[[], CommitBoard],
        args: list[str],
        committing: bool,
        connect: Connector,
    ) -> None:
        connect.to(board())
        options = cli.smooth_options(cli.parse_args(["smooth", *args]))
        stages: list[pipeline.Stage] = []

        report = pipeline.run_smooth(options, on_stage=stages.append)

        Stage = pipeline.Stage
        expected = [Stage.READING, Stage.OBSTACLES, Stage.OPTIMIZING]
        expected += [Stage.SIMPLIFYING, *([Stage.COMMITTING] if committing else [])]
        assert stages == expected
        assert report.committed is committing

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_the_report_counts_the_tracks_arcs_and_vias_read(
        self, connect: Connector
    ) -> None:
        tracks = l_chain()
        arc = quarter_arc("ARC", down=-10.0)
        via = kipy_via("v", "GND", 20, 20, locked=True)
        group = kipy_group("Tuning Pattern", tracks[:1])
        connect.to(
            CommitBoard(
                selection=[group, tracks[1], arc, via],
                tracks=[*tracks, arc],
                vias=[via],
                pads=[kipy_pad("pad", "GND", *PAD)],
            )
        )
        options = cli.smooth_options(cli.parse_args(["smooth", "-n"]))

        report = pipeline.run_smooth(options)

        assert report.scope == pipeline.Scope(
            pipeline.ScopeKind.SELECTION, tracks=3, vias=1
        )


def board_with_more() -> CommitBoard:
    """`l_board`, its L selected, with a far track and a locked via not."""
    board = l_board()
    far = kipy_track("far", "OTHER", (20, 0), (30, 0), width=WIDTH)
    board.tracks = [*board.tracks, far]
    board.vias = [kipy_via("v", "GND", 20, 20, locked=True)]
    return board


class TestScope:
    @pytest.mark.usefixtures("coarse_optimizer")
    def test_all_reads_the_whole_board_whatever_is_selected(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        connect.to(board_with_more())

        run("--all", "-n")

        (report,) = reports
        assert report.scope == pipeline.Scope(
            pipeline.ScopeKind.BOARD, tracks=3, vias=1
        )
        assert {c.net for c in report.chains} == {"SIG", "OTHER"}

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_whole_board_run_commits_and_adds_nothing_to_the_selection(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = connect.to(board_with_more())
        board.selection = list(board.vias)

        run("--all")

        (report,) = reports
        assert report.committed
        assert board.calls == [c for c in COMMIT_CALLS if c != "select"]
        assert board.selected_ids() == ["v"]

    @pytest.mark.parametrize(
        "call", ["get_groups", "answer_items_by_id", "get_as_string"]
    )
    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (ApiError("busy", code=ApiStatusCode.AS_BUSY), "KiCad is busy"),
            (KiCadConnectionError("timed out"), "Cannot reach KiCad"),
        ],
    )
    def test_a_failure_reading_the_groups_ends_the_run(
        self,
        connect: Connector,
        log: list[str],
        monkeypatch: pytest.MonkeyPatch,
        call: str,
        error: Exception,
        expected: str,
    ) -> None:
        board = connect.to(board_with_more())
        board.groups = [kipy_group("Tuning Pattern", board.tracks[:1])]

        def fail(*_args: object) -> NoReturn:
            raise error

        monkeypatch.setattr(board, call, fail)

        assert expected in exit_message(log, "--all")
        assert "begin_commit" not in board.calls

    def test_all_on_a_board_without_tracks_or_vias_fails(
        self, connect: Connector, log: list[str]
    ) -> None:
        connect.to(CommitBoard(pads=[kipy_pad("pad", "GND", *PAD)]))

        assert "board has no tracks or vias" in exit_message(log, "--all")

    def test_without_all_an_empty_selection_still_fails(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = board_with_more()
        board.selection = []
        connect.to(board)

        assert "selection has no tracks or vias" in exit_message(log)

    @pytest.mark.parametrize(
        ("args", "scope"),
        [
            ((), pipeline.ScopeOption.SELECTION),
            (("--all",), pipeline.ScopeOption.BOARD),
        ],
    )
    def test_all_sets_the_option(
        self, args: tuple[str, ...], scope: pipeline.ScopeOption
    ) -> None:
        options = cli.smooth_options(cli.parse_args(["smooth", *args]))

        assert options.scope is scope

    @pytest.mark.usefixtures("coarse_optimizer")
    @pytest.mark.parametrize(
        ("selected", "scope"),
        [
            (False, pipeline.Scope(pipeline.ScopeKind.BOARD, tracks=3, vias=1)),
            (True, pipeline.Scope(pipeline.ScopeKind.SELECTION, tracks=2, vias=0)),
        ],
        ids=["nothing-selected", "selection"],
    )
    def test_selection_else_board_reads_the_board_only_without_a_selection(
        self, connect: Connector, selected: bool, scope: pipeline.Scope
    ) -> None:
        board = connect.to(board_with_more())
        if not selected:
            board.selection = []
        options = replace(
            cli.smooth_options(cli.parse_args(["smooth", "-n"])),
            scope=pipeline.ScopeOption.SELECTION_ELSE_BOARD,
        )

        assert pipeline.run_smooth(options).scope == scope


class TestProgress:
    @pytest.mark.usefixtures("coarse_optimizer")
    def test_comes_at_the_start_and_after_every_iteration_on_the_stages_clock(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connect.to(l_board())
        monkeypatch.setattr(pipeline, "monotonic", Ticking())
        options = cli.smooth_options(cli.parse_args(["smooth", "-n"]))
        records: list[Progress] = []

        report = pipeline.run_smooth(options, on_progress=records.append)

        assert [r.iteration for r in records] == list(range(report.iterations + 1))
        elapsed = [r.elapsed for r in records]
        assert elapsed == sorted(set(elapsed)) and elapsed[0] > 0


class TestPlot:
    @pytest.mark.usefixtures("coarse_optimizer")
    def test_writes_the_figure(self, connect: Connector, tmp_path: Path) -> None:
        board = connect.to(l_board())
        figure = tmp_path / "chain.png"

        run("--dry-run", f"--plot={figure}")

        assert figure.stat().st_size > 0
        assert board.calls == []

    def test_without_matplotlib_names_the_extra(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
        tmp_path: Path,
    ) -> None:
        board = connect.to(l_board())
        for name in [m for m in sys.modules if m.split(".")[0] == "matplotlib"]:
            monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.setitem(sys.modules, "matplotlib", None)
        monkeypatch.delitem(sys.modules, "kibends.plot", raising=False)

        message = exit_message(log, f"--plot={tmp_path / 'x.png'}")

        assert "plot" in message and "extra" in message
        assert board.calls == []


class TestErrors:
    def test_busy_kicad(self, connect: Connector, log: list[str]) -> None:
        connect.failing(ApiError("busy", code=ApiStatusCode.AS_BUSY))

        assert "KiCad is busy — close any open tool or dialog" in exit_message(log)

    def test_kicad_not_running(self, connect: Connector, log: list[str]) -> None:
        connect.failing(KiCadConnectionError("Failed to connect"))

        message = exit_message(log)

        assert "Cannot reach KiCad" in message
        assert "not running" in message and "timed out" in message

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_kicad_client_waits_longer_than_kipys_default(
        self, connect: Connector
    ) -> None:
        connect.to(l_board())

        run("--dry-run")

        settings, reading = connect.connections
        assert settings["timeout_ms"] == reading["timeout_ms"]
        assert reading["timeout_ms"] == pipeline.KICAD_TIMEOUT_MS
        assert pipeline.KICAD_TIMEOUT_MS > 2000

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_pushes_through_a_connection_that_waits_longer(
        self, connect: Connector
    ) -> None:
        board = connect.to(l_board())

        run()

        assert "push_commit" in board.calls
        _settings, reading, pushing = connect.connections
        assert reading["timeout_ms"] == pipeline.KICAD_TIMEOUT_MS
        assert pushing["timeout_ms"] == pipeline.PUSH_TIMEOUT_MS
        assert pipeline.PUSH_TIMEOUT_MS > pipeline.KICAD_TIMEOUT_MS
        # KiCad lets only the client that began a commit push it.
        assert reading["client_name"] == pushing["client_name"]

    def test_no_board_open(self, connect: Connector, log: list[str]) -> None:
        connect.failing(ApiError("Expected to be able to retrieve at least one board"))

        assert "No board" in exit_message(log)

    def test_empty_selection(self, connect: Connector, log: list[str]) -> None:
        connect.to(CommitBoard())

        assert "no tracks or vias" in exit_message(log)

    def test_a_selection_of_a_footprint_alone_is_refused(
        self, connect: Connector, log: list[str]
    ) -> None:
        part = kipy_footprint("fp", items=[kipy_pad("pad", "GND", *PAD)])
        board = connect.to(CommitBoard(selection=[part], footprints=[part]))

        assert "selection has no tracks or vias" in exit_message(log)
        assert "begin_commit" not in board.calls

    def test_selection_of_only_locked_tracks(
        self, connect: Connector, log: list[str]
    ) -> None:
        tracks = [
            kipy_track("a", "SIG", (0, 0), (4, 0), locked=True),
            kipy_track("b", "SIG", (4, 0), (4, 4), locked=True),
        ]
        board = connect.to(CommitBoard(selection=list(tracks), tracks=list(tracks)))

        assert "no tracks that can be modified" in exit_message(log)
        assert board.calls == []

    def test_selection_of_only_zero_length_tracks(
        self, connect: Connector, log: list[str]
    ) -> None:
        dots = [kipy_track("a", "SIG", (1, 1), (1, 1))]
        board = connect.to(CommitBoard(selection=list(dots), tracks=list(dots)))

        assert "no tracks of non-zero length" in exit_message(log)
        assert board.calls == []

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_refused_create_exits_with_the_reason(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(l_board(refuse_create=True))

        assert "KiCad created 0 of" in exit_message(log)
        assert board.calls[-1] == "drop_commit"

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_push_refused_by_kicad_exits_with_the_reason(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(l_board(push_error=ApiError("nope")))

        message = exit_message(log)

        assert "KiCad refused the request" in message and "nope" in message
        assert board.calls[-1] == "drop_commit"

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_lost_connection_on_push_exits_with_a_warning(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(l_board(push_error=KiCadConnectionError("timed out")))

        message = exit_message(log)

        assert "may have landed" in message and "undo history" in message
        assert "drop_commit" not in board.calls

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_interrupt_during_the_push_may_have_landed(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(l_board(push_error=KeyboardInterrupt()))

        message = exit_message(log)

        assert "Interrupted" in message and "may have landed" in message
        assert "drop_commit" not in board.calls

    def test_interrupt_before_the_push_commits_nothing(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        board = connect.to(l_board())

        def interrupted(*args: object, **kwargs: object) -> NoReturn:
            raise KeyboardInterrupt

        monkeypatch.setattr(pipeline, "optimize_chains", interrupted)

        assert exit_message(log) == "ERROR Interrupted: nothing committed\n"
        assert board.calls == []

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_vanished_track_exits_before_any_change(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
    ) -> None:
        board = connect.to(l_board())
        board.get_items_by_id = lambda ids: []

        assert "changed in KiCad" in exit_message(log)
        assert board.calls == []


@pytest.fixture
def sigint_handler() -> Iterator[None]:
    """Put back the SIGINT handler a test or a failed run leaves."""
    previous = signal.getsignal(signal.SIGINT)
    yield
    signal.signal(signal.SIGINT, previous)


def interrupting[**P, R](
    times: int, real: Callable[P, R], then: Callable[[], None] = lambda: None
) -> Callable[P, R]:
    """`real`, its first call after Ctrl-C pressed `times` times and `then`."""
    pressed = False

    def interrupted(*args: P.args, **kwargs: P.kwargs) -> R:
        nonlocal pressed
        if not pressed:
            pressed = True
            for _ in range(times):
                signal.raise_signal(signal.SIGINT)
            then()
        return real(*args, **kwargs)

    return interrupted


NOTICE = f"{cli.STOPPING_MESSAGE}\n"


def noting_handler[**P, R](seen: list[object], real: Callable[P, R]) -> Callable[P, R]:
    """`real`, noting in `seen` the SIGINT handler it runs under."""

    def noting(*args: P.args, **kwargs: P.kwargs) -> R:
        seen.append(signal.getsignal(signal.SIGINT))
        return real(*args, **kwargs)

    return noting


SIGNAL_AT = 10
"""The question of a burst's stop at which SIGINT is sent: past the first
L-BFGS iteration of the first burst on `l_board`, so that the stop keeps a
state that moved."""


def signal_in_a_burst(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """The answers a burst's stop gives, SIGINT sent from C at the
    SIGNAL_AT-th question."""
    real = cast(Callable[..., Burst], optimize_module.run_burst)
    libc_raise = getattr(ctypes.CDLL(None), "raise")
    libc_raise.argtypes = [ctypes.c_int]
    answers: list[bool] = []

    def sending(*args: object) -> Burst:
        stop = cast(Stop, args[4])

        def asked(iterated: bool) -> bool:
            # Asked for the SIGNAL_AT-th time, past the first iteration,
            # it sends SIGINT from C and answers no; the burst's next
            # ask runs the handler, then the run's stop.
            sent = len(answers) == SIGNAL_AT - 1 and libc_raise(signal.SIGINT) == 0
            answers.append(False if sent else stop(iterated))
            return answers[-1]

        return real(*args[:4], asked)

    monkeypatch.setattr(optimize_module, "run_burst", sending)
    return answers


@pytest.mark.usefixtures("sigint_handler")
class TestCtrlC:
    @pytest.mark.usefixtures("coarse_optimizer")
    def test_the_first_in_a_burst_stops_it_and_commits_the_best_state(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        reports: list[pipeline.RunReport],
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        board = connect.to(l_board())
        answers = signal_in_a_burst(monkeypatch)

        run()

        assert answers[SIGNAL_AT - 1 : SIGNAL_AT + 1] == [False, True], (
            "the burst ran on past the signal"
        )
        (report,) = reports
        assert report.termination is Termination.STOPPED
        assert report.committed
        assert "push_commit" in board.calls
        out, err = capfd.readouterr()
        assert out.startswith("Optimizer: stopped after ")
        assert err.count(NOTICE) == 1

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_second_ends_the_run_with_nothing_committed(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        board = connect.to(l_board())
        monkeypatch.setattr(
            optimize_module,
            "run_burst",
            interrupting(2, cast(Callable[..., Burst], optimize_module.run_burst)),
        )

        assert exit_message(log) == "ERROR Interrupted: nothing committed\n"
        assert "begin_commit" not in board.calls

    def test_the_first_while_reading_stops_before_anything_changed(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        board = connect.to(l_board())
        at_once: list[str] = []
        monkeypatch.setattr(
            pipeline,
            "read_clearances",
            interrupting(
                1,
                pipeline.read_clearances,
                lambda: at_once.append(capfd.readouterr().err),
            ),
        )

        run()

        assert at_once == [NOTICE], "the notice waited for the run to ask"
        assert NOTICE not in capfd.readouterr().err
        assert any(line.startswith("INFO Stopped before") for line in log)
        assert "begin_commit" not in board.calls

    def test_the_first_while_building_obstacles_stops_before_optimizing(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        reports: list[pipeline.RunReport],
        log: list[str],
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        board = connect.to(l_board())
        monkeypatch.setattr(
            pipeline, "build_obstacles", interrupting(1, pipeline.build_obstacles)
        )

        run()

        (report,) = reports
        assert report.termination is Termination.STOPPED
        assert report.iterations == 0
        assert not report.committed
        assert "Optimizer:" not in capfd.readouterr().out
        assert any(line.startswith("INFO Stopped before") for line in log)
        assert "begin_commit" not in board.calls

    @pytest.mark.parametrize("stage", ["read_clearances", "build_obstacles"])
    def test_a_second_before_optimizing_ends_the_run_with_nothing_committed(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
        stage: str,
    ) -> None:
        board = connect.to(l_board())
        real = cast(Callable[..., object], getattr(pipeline, stage))
        monkeypatch.setattr(pipeline, stage, interrupting(2, real))

        assert exit_message(log) == "ERROR Interrupted: nothing committed\n"
        assert "begin_commit" not in board.calls

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_one_while_simplifying_commits_nothing(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        board = connect.to(l_board())
        monkeypatch.setattr(
            pipeline, "simplify_chains", interrupting(1, pipeline.simplify_chains)
        )

        assert exit_message(log) == "ERROR Interrupted: nothing committed\n"
        assert "begin_commit" not in board.calls

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_one_during_the_push_may_have_landed(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        board = connect.to(l_board())
        monkeypatch.setattr(board, "push_commit", interrupting(1, board.push_commit))

        message = exit_message(log)

        assert "Interrupted" in message and "may have landed" in message
        assert "drop_commit" not in board.calls

    @staticmethod
    def handlers_while_reading(monkeypatch: pytest.MonkeyPatch) -> list[object]:
        """The SIGINT handler each read of the clearances runs under."""
        seen: list[object] = []
        monkeypatch.setattr(
            pipeline, "read_clearances", noting_handler(seen, pipeline.read_clearances)
        )
        return seen

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_the_previous_handler_is_back_after_a_run(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connect.to(l_board())
        seen = self.handlers_while_reading(monkeypatch)
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        run()

        assert seen and seen[0] is not signal.SIG_IGN
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN

    def test_the_previous_handler_is_back_after_a_failure(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        board = connect.to(l_board())
        seen = self.handlers_while_reading(monkeypatch)
        board.get_items_by_id = lambda ids: []
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        assert "changed in KiCad" in exit_message(log)
        assert seen and seen[0] is not signal.SIG_IGN
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN


@pytest.mark.usefixtures("coarse_optimizer")
class TestFailureAfterOptimizing:
    """The optimizer's outcome and warnings still reach the user before the
    error."""

    def assert_reported_before(
        self, error: str, log: list[str], capsys: pytest.CaptureFixture[str]
    ) -> None:
        out = capsys.readouterr().out
        assert re.search(r"^Optimizer: ", out, re.MULTILINE)
        (warning,) = [i for i, line in enumerate(log) if "without converging" in line]
        assert warning < log.index(error)

    def test_lost_connection_on_push(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        connect.to(l_board(push_error=KiCadConnectionError("timed out")))
        stopped_at_cap(monkeypatch)

        error = exit_message(log)

        assert "may have landed" in error
        self.assert_reported_before(error, log, capsys)


ARC_MID = (5 + 5 * math.sqrt(0.5), 5 - 5 * math.sqrt(0.5))
"""On the 90° arc from (5, 0) to (10, 5) around (5, 5)."""


def quarter_arc(
    net: str = "SIG", *, locked: bool = False, down: float = 0.0
) -> kbt.ArcTrack:
    """The arc of ARC_MID, `down` mm lower."""
    return kipy_arc(
        "arc",
        net,
        start=(5, down),
        mid=(ARC_MID[0], ARC_MID[1] + down),
        end=(10, 5 + down),
        width=WIDTH,
        locked=locked,
    )


def selected(*tracks: kbt.Track | kbt.ArcTrack) -> CommitBoard:
    return CommitBoard(selection=list(tracks), tracks=list(tracks))


def track_arc_track(
    net: str = "SIG", down: float = 0.0
) -> list[kbt.Track | kbt.ArcTrack]:
    """A track, a 90° arc and a track, from (0, 0) to (10, 10), `down` mm
    lower."""
    return [
        kipy_track("in", net, (0, down), (5, down), width=WIDTH),
        quarter_arc(net, down=down),
        kipy_track("out", net, (10, 5 + down), (10, 10 + down), width=WIDTH),
    ]


@pytest.mark.usefixtures("coarse_optimizer")
class TestArcs:
    def test_track_arc_and_track_become_straight_tracks_in_one_commit(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = connect.to(selected(*track_arc_track()))

        run()

        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == ["arc", "in", "out"]
        assert board.created and all(type(t) is kbt.Track for t in board.created)
        (report,) = reports
        assert [c.tracks for c in report.chains] == [3]

    def test_dry_run_with_an_arc_ends_without_an_error(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = connect.to(selected(*track_arc_track()))

        run("--dry-run")

        assert board.calls == []
        (report,) = reports
        assert [c.changed for c in report.chains] == [True]

    def test_arc_alone_becomes_one_straight_track(self, connect: Connector) -> None:
        board = connect.to(selected(quarter_arc()))

        run()

        assert board.deleted == ["arc"]
        (track,) = cast(list[kbt.Track], board.created)
        assert ends([track]) == {(nm(5), nm(0)), (nm(10), nm(5))}

    def test_locked_arc_stays_and_holds_the_chains_at_its_ends(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = connect.to(
            selected(
                kipy_track("a1", "SIG", (0, 3), (0, 0), width=WIDTH),
                kipy_track("a2", "SIG", (0, 0), (5, 0), width=WIDTH),
                quarter_arc(locked=True),
                kipy_track("c1", "SIG", (10, 5), (10, 10), width=WIDTH),
                kipy_track("c2", "SIG", (10, 10), (15, 10), width=WIDTH),
            )
        )

        run()

        assert sorted(board.deleted) == ["a1", "a2", "c1", "c2"]
        created = cast(list[kbt.Track], board.created)
        assert {(nm(5), nm(0)), (nm(10), nm(5))} <= ends(created)
        (report,) = reports
        assert [c.changed for c in report.chains] == [True, True]

    def test_chain_with_an_arc_left_as_it_was_is_not_committed(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        reports: list[pipeline.RunReport],
    ) -> None:
        board = connect.to(selected(*l_chain(), *track_arc_track("SIG2", down=20)))
        real: Callable[..., list[FloatArray]] = pipeline.simplify_chains

        def arc_chain_as_given(
            chains: Sequence[ChainInput], *args: object, **kwargs: object
        ) -> list[FloatArray]:
            return [
                c.centreline.points if c.centreline.net == "SIG2" else s
                for c, s in zip(chains, real(chains, *args, **kwargs), strict=True)
            ]

        monkeypatch.setattr(pipeline, "simplify_chains", arc_chain_as_given)

        run()

        assert sorted(board.deleted) == list(OUTER)
        created = cast(list[kbt.Track], board.created)
        assert {t.net.name for t in created} == {"SIG"}
        (report,) = reports
        assert [c.changed for c in report.chains] == [True, False]

    def test_arc_split_at_a_tee_is_replaced_whole_when_one_side_changes(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 2° past the vertex at the arc's middle, partway along a piece.
        angle = math.radians(-45 + 2)
        on_arc = (5 + 5 * math.cos(angle), 5 + 5 * math.sin(angle))
        tee = kipy_track("tee", "SIG", (12, -2), on_arc, width=WIDTH)
        board = connect.to(selected(*track_arc_track(), tee))
        real: Callable[..., list[FloatArray]] = pipeline.simplify_chains

        def out_side_as_given(
            chains: Sequence[ChainInput], *args: object, **kwargs: object
        ) -> list[FloatArray]:
            given = [c.centreline.points for c in chains]
            return [
                points if (10, 10) in (tuple(points[0]), tuple(points[-1])) else s
                for points, s in zip(given, real(chains, *args, **kwargs), strict=True)
            ]

        monkeypatch.setattr(pipeline, "simplify_chains", out_side_as_given)

        run()

        assert board.calls == COMMIT_CALLS
        assert board.deleted.count("arc") == 1
        assert {"in", "out"} <= set(board.deleted)
        created = cast(list[kbt.Track], board.created)
        assert {(nm(0), nm(0)), (nm(10), nm(5)), (nm(10), nm(10))} <= ends(created)

    def test_moving_via_carries_the_end_of_an_arc(self, connect: Connector) -> None:
        arc = kipy_arc(
            "arc",
            start=(0, 0),
            mid=(4 * math.sqrt(0.5), 4 - 4 * math.sqrt(0.5)),
            end=VIA,
            width=WIDTH,
        )
        route = [arc, *detour_back()]
        via = kipy_via("v", "SIG", *VIA)
        board = connect.to(
            CommitBoard(selection=[*route, via], tracks=list(route), vias=[via])
        )

        run()

        assert sorted(board.deleted) == ["arc", "e", "f", "v"]
        (moved_via,) = created_vias(board)
        moved = (moved_via.position.x, moved_via.position.y)
        assert moved != VIA_NM
        assert moved in ends(created_on(board, BL.BL_F_Cu))
        assert moved in ends(created_on(board, BL.BL_B_Cu))


INNER_OFFSET = 0.6
"""How far the inner L of `two_l_board` lies inside the outer one, mm: clear
of it, but their chords would be closer than clearance plus width."""
OUTER = ("a", "b")
INNER = ("c", "d")


def two_l_board(*, inner: list[kbt.Track] | None = None) -> CommitBoard:
    """Two nested L chains of different nets that must push each other apart."""
    o = INNER_OFFSET
    outer = l_chain()
    if inner is None:
        inner = [
            kipy_track("c", "SIG2", (0, o), (4 - o, o), width=WIDTH),
            kipy_track("d", "SIG2", (4 - o, o), (4 - o, 4), width=WIDTH),
        ]
    return CommitBoard(selection=[*outer, *inner], tracks=[*outer, *inner])


def far_straight() -> list[kbt.Track]:
    """A SIG2 chain in free space far from the L: nothing to optimise."""
    return [kipy_track("s", "SIG2", (0, 10), (10, 10), width=WIDTH)]


def segment(t: kbt.Track) -> LineString:
    return LineString(
        [(t.start.x / 1e6, t.start.y / 1e6), (t.end.x / 1e6, t.end.y / 1e6)]
    )


@pytest.mark.usefixtures("coarse_optimizer")
class TestSeveralChains:
    def test_commits_both_in_one_commit_and_reports_each(
        self,
        connect: Connector,
        capsys: pytest.CaptureFixture[str],
        reports: list[pipeline.RunReport],
    ) -> None:
        board = connect.to(two_l_board())

        run()

        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == [*OUTER, *INNER]
        created = cast(list[kbt.Track], board.created)
        by_net = {
            net: [segment(t) for t in created if t.net.name == net]
            for net in ("SIG", "SIG2")
        }
        assert all(by_net.values())
        required = CLEARANCE + WIDTH
        assert all(
            a.distance(b) >= required - NM_ROUNDING
            for a in by_net["SIG"]
            for b in by_net["SIG2"]
        )
        (report,) = reports
        assert [(c.net, c.layer, c.width, c.tracks) for c in report.chains] == [
            ("SIG", "F.Cu", WIDTH, 2),
            ("SIG2", "F.Cu", WIDTH, 2),
        ]
        assert capsys.readouterr().out.count("Optimizer: ") == 1

    def test_dry_run_reports_both_and_commits_nothing(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = connect.to(two_l_board())

        run("--dry-run")

        (report,) = reports
        assert [c.net for c in report.chains] == ["SIG", "SIG2"]
        assert board.calls == []

    def test_unchanged_chain_is_not_committed(
        self,
        connect: Connector,
        reports: list[pipeline.RunReport],
    ) -> None:
        board = connect.to(two_l_board(inner=far_straight()))

        run()

        assert sorted(board.deleted) == list(OUTER)
        assert {t.net.name for t in cast(list[kbt.Track], board.created)} == {"SIG"}
        (report,) = reports
        assert [c.changed for c in report.chains] == [True, False]

    def test_chain_that_only_gains_straight_vertices_stays_unchanged(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        reports: list[pipeline.RunReport],
    ) -> None:
        board = connect.to(two_l_board(inner=far_straight()))
        real: Callable[..., list[FloatArray]] = pipeline.simplify_chains

        def with_midpoints(*args: object, **kwargs: object) -> list[FloatArray]:
            outer, straight = real(*args, **kwargs)
            midpoints = (straight[:-1] + straight[1:]) / 2
            split = np.insert(straight, range(1, len(straight)), midpoints, axis=0)
            return [outer, split]

        monkeypatch.setattr(pipeline, "simplify_chains", with_midpoints)

        run()

        assert sorted(board.deleted) == list(OUTER)
        (report,) = reports
        straight = report.chains[1]
        assert not straight.changed
        assert (straight.before.segment_count, straight.after.segment_count) == (1, 1)

    def test_all_unchanged_commits_nothing(
        self, connect: Connector, log: list[str]
    ) -> None:
        tracks = [
            kipy_track("a", "SIG", (0, 0), (10, 0), width=WIDTH),
            *far_straight(),
        ]
        board = connect.to(CommitBoard(selection=list(tracks), tracks=list(tracks)))

        run()

        assert board.calls == []
        assert board.selection == tracks
        assert any("Nothing to do" in line for line in log)

    def test_chains_starting_inside_each_other_s_clearance_are_refused(
        self, connect: Connector, log: list[str]
    ) -> None:
        # 0.3 mm from the L's corner, inside clearance plus both half widths.
        across = [kipy_track("x", "SIG2", (4.3, -1), (4.3, 1), width=WIDTH)]
        board = connect.to(off_grid(two_l_board(inner=across)))

        message = exit_message(log)

        assert board.calls == []
        assert message.startswith(f"ERROR {INSIDE_MESSAGE}")
        apart = 0.3 - WIDTH
        assert "overlaps SIG2" not in message
        assert f" is {apart:.3f} mm from SIG2 on F.Cu" in message
        assert f"{CLEARANCE:.3f} mm required" in message

    def test_a_chain_of_no_net_across_copper_text_is_refused_naming_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        # KiCad's DRC counts copper text as sharing no net, not even with
        # copper of no net.
        loose = [kipy_track("a", "", (0, 0), (10, 0), width=WIDTH)]
        board = connect.to(
            CommitBoard(
                selection=list(loose),
                tracks=list(loose),
                texts=[kipy_text("LOGO", 5, 0)],
            )
        )

        message = exit_message(log)

        assert board.calls == []
        assert message.startswith(f"ERROR {INSIDE_MESSAGE}")
        assert "copper text 'LOGO'" in message

    def test_run_function_reports_each_chain(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        board = connect.to(two_l_board())
        options = cli.smooth_options(cli.parse_args(["smooth", "-n"]))
        simplified: list[FloatArray] = []
        real: Callable[..., list[FloatArray]] = pipeline.simplify_chains

        def spy(*args: object, **kwargs: object) -> list[FloatArray]:
            simplified.extend(real(*args, **kwargs))
            return simplified

        monkeypatch.setattr(pipeline, "simplify_chains", spy)

        report = pipeline.run_smooth(options)

        assert [(c.net, c.layer, c.width, c.tracks) for c in report.chains] == [
            ("SIG", "F.Cu", WIDTH, 2),
            ("SIG2", "F.Cu", WIDTH, 2),
        ]
        for c in report.chains:
            assert c.changed
            assert c.after.length < c.before.length
        assert report.abnormal == ()
        assert report.termination in (Termination.CONVERGED, Termination.ITERATION_CAP)
        assert report.iterations > 0
        assert not report.committed
        assert board.calls == []
        gap = LineString(simplified[0]).distance(LineString(simplified[1]))
        assert gap >= CLEARANCE + WIDTH - NM_ROUNDING

    def test_other_nets_pad_stays_an_obstacle_at_equal_widths(
        self, connect: Connector
    ) -> None:
        sig = kipy_track("s", "SIG", (0, 10), (10, 10), width=WIDTH)
        sig2 = [
            kipy_track("c", "SIG2", (0, 0), (4, 0), width=WIDTH),
            kipy_track("d", "SIG2", (4, 0), (4, 4), width=WIDTH),
        ]
        tracks = [sig, *sig2]
        board = connect.to(
            CommitBoard(
                selection=list(tracks),
                tracks=list(tracks),
                pads=[kipy_pad("pad", "SIG", *ON_CHORD)],
            )
        )

        run()

        assert sorted(board.deleted) == list(INNER)
        x, y = ON_CHORD
        h = PAD_HALF_SIZE
        pad = box(x - h, y - h, x + h, y + h)
        required = CLEARANCE + WIDTH / 2
        for t in cast(list[kbt.Track], board.created):
            assert segment(t).distance(pad) >= required - NM_ROUNDING

    def test_plot_draws_both_chains(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from kibends import plot

        connect.to(two_l_board())
        drawn: list[int] = []
        real = plot.render

        def spy(path: Path, panels: Sequence[plot.Panel]) -> None:
            drawn.append(len(panels))
            real(path, panels)

        monkeypatch.setattr(plot, "render", spy)
        figure = tmp_path / "chains.png"

        run("--dry-run", f"--plot={figure}")

        assert drawn == [2]
        assert figure.stat().st_size > 0


def with_abnormal_bursts(
    monkeypatch: pytest.MonkeyPatch, abnormal: Sequence[tuple[str, int]]
) -> None:
    """Make the optimizer report `abnormal` bursts per problem."""
    real: Callable[..., RunResult] = pipeline.optimize_chains

    def with_them(*args: object, **kwargs: object) -> RunResult:
        return replace(real(*args, **kwargs), abnormal=tuple(abnormal))

    monkeypatch.setattr(pipeline, "optimize_chains", with_them)


def stopped_at_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the optimizer report that it stopped at its iteration cap."""
    real: Callable[..., RunResult] = pipeline.optimize_chains

    def capped(*args: object, **kwargs: object) -> RunResult:
        return replace(real(*args, **kwargs), termination=Termination.ITERATION_CAP)

    monkeypatch.setattr(pipeline, "optimize_chains", capped)


FRONT = "the chains on F.Cu"
"""How the optimizer names the problem of F.Cu's chains."""


@pytest.mark.usefixtures("coarse_optimizer")
def test_abnormal_bursts_are_logged_only_at_debug(
    connect: Connector,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    log: list[str],
) -> None:
    connect.to(l_board())
    with_abnormal_bursts(monkeypatch, [(FRONT, 3)])

    run("--dry-run")

    assert "abnormal" not in capsys.readouterr().out
    (line,) = [ln for ln in log if "abnormally" in ln]
    assert line.startswith("DEBUG") and f"3 bursts of {FRONT}" in line


@pytest.mark.usefixtures("coarse_optimizer")
def test_prints_only_the_outcome(
    connect: Connector, capsys: pytest.CaptureFixture[str]
) -> None:
    connect.to(l_board())

    run("--dry-run")

    (outcome,) = capsys.readouterr().out.splitlines()
    assert re.fullmatch(
        r"Optimizer: converged after \d+ iterations in \d+\.\d s, "
        r"\d+ rejected edge moves",
        outcome,
    )


Z_BUS_TRACKS = 10
Z_BUS_PITCH = 0.6
Z_BUS_WIDTH = 0.2
Z_BUS_CLEARANCE = 0.2


def z_bus_board() -> CommitBoard:
    """The bus of issue 106: Z-shaped tracks at equal pitch, each centred
    between its neighbours."""
    tracks: list[kbt.Track] = []
    for i in range(Z_BUS_TRACKS):
        y = i * Z_BUS_PITCH
        corners = [
            (0.0, y),
            (10.0 - y, y),
            (16.0 - y, y + 6.0),
            (30.0, y + 6.0),
        ]
        tracks += [
            kipy_track(f"S{i}.{k}", f"S{i}", start, end, width=Z_BUS_WIDTH)
            for k, (start, end) in enumerate(itertools.pairwise(corners))
        ]
    bus = netclass("BUS", Z_BUS_CLEARANCE)
    return CommitBoard(
        selection=list(tracks),
        tracks=list(tracks),
        netclasses={f"S{i}": bus for i in range(Z_BUS_TRACKS)},
    )


Z_BUS_SPACING = 5.0
"""Vertex spacing for the bus, mm: coarse, so that the run converges
within a second, with still several vertices to each of its edges, each
at the tie between the tracks either side of it."""


def test_an_equally_spaced_bus_converges(
    connect: Connector,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    reports: list[pipeline.RunReport],
) -> None:
    """The energy is differentiable at the tie, so no problem gives up and
    every track of the bus shortens."""
    monkeypatch.setattr(
        pipeline,
        "optimize_chains",
        # At that spacing alone: it is coarser than the default coarse levels.
        at(replace(COARSE, spacing=Z_BUS_SPACING, coarse_spacings=())),
    )
    connect.to(z_bus_board())

    run("--dry-run", *SHORTENING)

    (outcome,) = capsys.readouterr().out.splitlines()
    assert outcome.startswith(f"Optimizer: {Termination.CONVERGED.value} ")
    (report,) = reports
    assert len(report.chains) == Z_BUS_TRACKS
    for chain in report.chains:
        assert chain.changed
        assert chain.after.length < chain.before.length


def triangle_loop(net: str = "SIG") -> list[kbt.Track]:
    """A closed triangle through (0, 0), (9, 0) and (9, 3)."""
    return [
        kipy_track("a", net, (0, 0), (9, 0), width=WIDTH),
        kipy_track("b", net, (9, 0), (9, 3), width=WIDTH),
        kipy_track("c", net, (9, 3), (0, 0), width=WIDTH),
    ]


IN_TRIANGLE = (7.75, 1.25)
"""Near the centre of the circle inside `triangle_loop`, 1.26 mm across."""


TRIANGLE_PADS = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0))
"""Pads of SIG on three corners of a square loop."""


def pad_box(x: float, y: float) -> BaseGeometry:
    h = PAD_HALF_SIZE
    return box(x - h, y - h, x + h, y + h)


def assert_round_the_pad(path: LineString, loop: Sequence[kbt.Track]) -> None:
    """`path` goes round the pad at `IN_TRIANGLE` at its clearance and is
    shorter than `loop`."""
    pad = pad_box(*IN_TRIANGLE)
    assert shapely.Polygon(path.coords).contains(pad)
    assert path.distance(pad) >= CLEARANCE + WIDTH / 2 - NM_ROUNDING
    assert path.length < sum(segment(t).length for t in loop)


def created_path(board: CommitBoard) -> LineString:
    """The created tracks merged into one line, which they must form."""
    tracks = [t for t in board.created if isinstance(t, kbt.Track)]
    merged = linemerge([segment(t) for t in tracks])
    assert isinstance(merged, LineString)
    return merged


@pytest.mark.usefixtures("coarse_optimizer")
class TestLoopsAndDots:
    @pytest.mark.parametrize(
        ("held_by", "at"),
        [
            ([kipy_track("t", "SIG", (-3, 0), (0, 0), width=WIDTH)], (0.0, 0.0)),
            ([kipy_pad("corner", "SIG", 0, 0)], (0.0, 0.0)),
        ],
        ids=["track", "pad"],
    )
    def test_a_loop_is_cut_where_its_net_touches_it_and_smoothed_round_a_pad(
        self,
        connect: Connector,
        held_by: list[kbt.BoardItem],
        at: Point2,
    ) -> None:
        loop = triangle_loop()
        board = connect.to(
            CommitBoard(
                selection=list(loop),
                tracks=[*loop, *(t for t in held_by if isinstance(t, kbt.Track))],
                pads=[
                    kipy_pad("pad", "GND", *IN_TRIANGLE),
                    *(p for p in held_by if isinstance(p, kbt.Pad)),
                ],
            )
        )

        run()

        assert sorted(board.deleted) == ["a", "b", "c"]
        path = created_path(board)
        assert path.is_closed
        assert at in path.coords[:]
        assert_round_the_pad(path, loop)

    @pytest.mark.parametrize(
        "coarse", [COARSE.coarse_spacings, ()], ids=["schedule", "one spacing"]
    )
    def test_a_loop_through_a_selected_via_moves_it_and_is_smoothed_round_a_pad(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        coarse: tuple[float, ...],
    ) -> None:
        monkeypatch.setattr(
            pipeline, "optimize_chains", at(replace(COARSE, coarse_spacings=coarse))
        )

        loop = triangle_loop()
        via = kipy_via("v", "SIG", 9, 0)
        board = connect.to(
            CommitBoard(
                selection=[*loop, via],
                tracks=list(loop),
                vias=[via],
                pads=[kipy_pad("pad", "GND", *IN_TRIANGLE)],
            )
        )

        run()

        assert sorted(board.deleted) == ["a", "b", "c", "v"]
        (moved,) = created_vias(board)
        centre = (moved.position.x, moved.position.y)
        assert centre != (nm(9), nm(0))
        path = created_path(board)
        assert path.is_closed
        assert (centre[0] / NM_PER_MM, centre[1] / NM_PER_MM) in path.coords[:]
        assert_round_the_pad(path, loop)

    def test_a_loop_off_a_junction_moves_with_it(self, connect: Connector) -> None:
        tracks = [
            kipy_track("a", "SIG", (0, 0), (5, 0), width=WIDTH),
            kipy_track("b", "SIG", (5, 0), (10, 0), width=WIDTH),
            kipy_track("c", "SIG", (5, 0), (7, 2), width=WIDTH),
            kipy_track("d", "SIG", (7, 2), (5, 4), width=WIDTH),
            kipy_track("e", "SIG", (5, 4), (3, 2), width=WIDTH),
            kipy_track("f", "SIG", (3, 2), (5, 0), width=WIDTH),
        ]
        board = connect.to(
            CommitBoard(
                selection=list(tracks),
                tracks=list(tracks),
                pads=[kipy_pad("pad", "GND", 5, 2)],
            )
        )

        run()

        assert sorted(board.deleted) == ["a", "b", "c", "d", "e", "f"]
        degree = Counter(
            (p.x, p.y)
            for t in cast(list[kbt.Track], board.created)
            for p in (t.start, t.end)
        )
        (junction,) = [p for p, n in degree.items() if n == 4]
        assert {p for p, n in degree.items() if n == 1} == {
            (nm(0), nm(0)),
            (nm(10), nm(0)),
        }
        assert set(degree.values()) == {1, 2, 4}
        # The loop round the pad pulls the junction off the straight route.
        assert junction[1] > nm(0.1)

    def test_a_loop_through_three_pads_of_its_net_settles_into_their_triangle(
        self, connect: Connector
    ) -> None:
        loop = [
            kipy_track("a", "SIG", (0, 0), (10, 0), width=WIDTH),
            kipy_track("b", "SIG", (10, 0), (10, 10), width=WIDTH),
            kipy_track("c", "SIG", (10, 10), (0, 10), width=WIDTH),
            kipy_track("d", "SIG", (0, 10), (0, 0), width=WIDTH),
        ]
        pads = [kipy_pad(f"p{k}", "SIG", *at) for k, at in enumerate(TRIANGLE_PADS)]
        board = connect.to(
            CommitBoard(selection=list(loop), tracks=list(loop), pads=pads)
        )

        run()

        assert sorted(board.deleted) == ["a", "b", "c", "d"]
        corners = {(nm(x), nm(y)) for x, y in TRIANGLE_PADS}
        created = cast(list[kbt.Track], board.created)
        assert {(p.x, p.y) for t in created for p in (t.start, t.end)} == corners
        assert len(created) == len(corners)

    @pytest.mark.parametrize("touched", [False, True], ids=["alone", "touched"])
    def test_a_loop_closed_by_an_arc_is_smoothed_round_a_pad(
        self, connect: Connector, touched: bool
    ) -> None:
        # The arc bulges below (0, 0)-(9, 0), round the pad of GND.
        arc = kipy_arc("arc", "SIG", (0, 0), (4.5, 3), (9, 0), width=WIDTH)
        back = kipy_track("back", "SIG", (9, 0), (0, 0), width=WIDTH)
        touch = kipy_track("t", "SIG", (-3, 0), (0, 0), width=WIDTH)
        board = connect.to(
            CommitBoard(
                selection=[arc, back],
                tracks=[arc, back, *([touch] if touched else [])],
                pads=[kipy_pad("pad", "GND", 4.5, 1.5)],
            )
        )

        run()

        assert sorted(board.deleted) == ["arc", "back"]
        path = created_path(board)
        assert path.is_closed and (0.0, 0.0) in path.coords[:]
        pad = pad_box(4.5, 1.5)
        assert shapely.Polygon(path.coords).contains(pad)
        assert path.distance(pad) >= CLEARANCE + WIDTH / 2 - NM_ROUNDING

    def test_a_zero_length_track_beside_a_chain_stays(
        self, connect: Connector, log: list[str]
    ) -> None:
        dot = kipy_track("dot", "SIG", (8, 8), (8, 8), width=WIDTH)
        board = l_board()
        board.selection.append(dot)
        board.tracks.append(dot)
        connect.to(board)

        run()

        assert sorted(board.deleted) == ["a", "b"]
        (left_out,) = [line for line in log if "Leaving out" in line]
        assert left_out.startswith("DEBUG") and "dot" in left_out

    def test_a_zero_length_track_on_a_chain_goes_with_it(
        self, connect: Connector
    ) -> None:
        dot = kipy_track("dot", "SIG", (4, 0), (4, 0), width=WIDTH)
        board = l_board()
        board.selection.append(dot)
        board.tracks.append(dot)
        connect.to(board)

        run()

        assert sorted(board.deleted) == ["a", "b", "dot"]

    def test_a_dot_of_another_width_left_out_pins_the_chain_it_lies_on(
        self, connect: Connector
    ) -> None:
        dot = kipy_track("dot", "SIG", (2, 0), (2, 0), width=0.4)
        board = l_board()
        board.selection.append(dot)
        board.tracks.append(dot)
        connect.to(board)

        run()

        assert sorted(board.deleted) == ["a", "b"]
        assert (nm(2), nm(0)) in ends(cast(list[kbt.Track], board.created))


VIA = (4.0, 4.0)
VIA_DIAMETER = 0.6
"""Where `l_chain` ends: the via that takes SIG down to B.Cu."""
BOARD_WIDE_READS = (
    "get_selection",
    "get_footprints",
    "get_tracks",
    "get_pads",
    "get_vias",
    "get_shapes",
    "get_text",
    "get_zones",
    "get_netclass_for_nets",
)


def back_l(layer: BL.ValueType = BL.BL_B_Cu) -> list[kbt.Track]:
    """An L on `layer` leaving the via at `VIA`."""
    return [
        kipy_track("e", "SIG", VIA, (8, 4), width=WIDTH, layer=layer),
        kipy_track("f", "SIG", (8, 4), (8, 8), width=WIDTH, layer=layer),
    ]


def via_route_board(
    pad: tuple[float, float] = PAD,
    pad_layers: Sequence[int] = (BL.BL_F_Cu, BL.BL_B_Cu),
    back_layer: BL.ValueType = BL.BL_B_Cu,
    unselected: Sequence[kbt.Track] = (),
) -> CommitBoard:
    """SIG along `l_chain` on F.Cu, down an unselected via, on along `back_l`
    on `back_layer`, with a GND pad at `pad`, an unselected GND track on B.Cu
    and the `unselected` tracks."""
    route = [*l_chain(), *back_l(back_layer)]
    gnd = kipy_track("g", "GND", (0, 10), (8, 10), width=WIDTH, layer=BL.BL_B_Cu)
    return CommitBoard(
        selection=list(route),
        tracks=[*route, gnd, *unselected],
        vias=[kipy_via("v", "SIG", *VIA, VIA_DIAMETER)],
        pads=[kipy_pad("pad", "GND", *pad, layers=pad_layers)],
    )


def created_on(board: CommitBoard, layer: BL.ValueType) -> list[kbt.Track]:
    return [t for t in board.created if isinstance(t, kbt.Track) and t.layer == layer]


def ends(tracks: Sequence[kbt.Track]) -> set[tuple[int, int]]:
    return {(p.x, p.y) for t in tracks for p in (t.start, t.end)}


VIA_NM = (nm(VIA[0]), nm(VIA[1]))
"""The via's centre in KiCad's nanometres, where the tracks ending at it
must end exactly, or dragging the via in KiCad leaves them behind."""
NEIGHBOUR = (4.9, 4.0)
"""0.9 mm from `VIA`: a 1 mm via here reaches the end of a 1 mm track on a
via at `VIA`."""


def layout(board: CommitBoard) -> set[tuple[int, int, int, int, int]]:
    return {
        (t.layer, t.start.x, t.start.y, t.end.x, t.end.y)
        for t in cast(list[kbt.Track], board.created)
    }


@pytest.mark.usefixtures("coarse_optimizer")
class TestSeveralLayers:
    def test_route_through_a_via_smooths_both_sides_in_one_commit(
        self, connect: Connector
    ) -> None:
        board = connect.to(via_route_board())

        run()

        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == ["a", "b", "e", "f"]
        front, back = created_on(board, BL.BL_F_Cu), created_on(board, BL.BL_B_Cu)
        assert len(front) + len(back) == len(board.created)
        assert {(0, 0), VIA_NM} <= ends(front)
        assert {VIA_NM, (nm(8), nm(8))} <= ends(back)

    def test_inner_layer_route_is_committed_on_it(self, connect: Connector) -> None:
        board = connect.to(via_route_board(back_layer=BL.BL_In1_Cu))

        run()

        assert sorted(board.deleted) == ["a", "b", "e", "f"]
        front, inner = created_on(board, BL.BL_F_Cu), created_on(board, BL.BL_In1_Cu)
        assert len(front) + len(inner) == len(board.created)
        assert {VIA_NM, (nm(8), nm(8))} <= ends(inner)

    def test_each_chain_keeps_touches_of_its_own_layers_copper(
        self, connect: Connector
    ) -> None:
        # Mid-leg on each side, where the smoothed L would otherwise leave.
        front_touch, back_touch = STUB_TOUCH, (8.0, 6.0)
        stubs = [
            kipy_track("fs", "SIG", (2, -3), front_touch, width=WIDTH),
            kipy_track("bs", "SIG", (11, 6), back_touch, width=WIDTH, layer=BL.BL_B_Cu),
        ]
        board = connect.to(via_route_board(unselected=stubs))

        run()

        assert sorted(board.deleted) == ["a", "b", "e", "f"]
        assert (nm(front_touch[0]), nm(front_touch[1])) in ends(
            created_on(board, BL.BL_F_Cu)
        )
        assert (nm(back_touch[0]), nm(back_touch[1])) in ends(
            created_on(board, BL.BL_B_Cu)
        )

    def test_each_layer_avoids_its_own_obstacles(self, connect: Connector) -> None:
        # On F.Cu only, on the chord the front L would otherwise be pulled to.
        on_chord = (2.0, 2.0)
        board = connect.to(via_route_board(on_chord, pad_layers=(BL.BL_F_Cu,)))

        run()

        x, y = on_chord
        h = PAD_HALF_SIZE
        pad = box(x - h, y - h, x + h, y + h)
        front = created_on(board, BL.BL_F_Cu)
        assert front
        assert all(
            segment(t).distance(pad) >= CLEARANCE + WIDTH / 2 - NM_ROUNDING
            for t in front
        )

    def test_other_net_via_on_other_layers_is_no_obstacle(
        self, connect: Connector
    ) -> None:
        back = [
            kipy_track("e", "SIG", (0, 0), (4, 0), width=WIDTH, layer=BL.BL_B_Cu),
            kipy_track("f", "SIG", (4, 0), (4, 4), width=WIDTH, layer=BL.BL_B_Cu),
        ]
        blind = kipy_via(
            "bv",
            "OTHER",
            2,
            0,
            via_type=ViaType.VT_BLIND,
            span=(BL.BL_F_Cu, BL.BL_In1_Cu),
        )
        board = connect.to(
            CommitBoard(selection=list(back), tracks=list(back), vias=[blind])
        )

        run()

        assert layout(board) == {(BL.BL_B_Cu, 0, 0, nm(4), nm(4))}

    def test_selected_fixed_via_leaves_the_run_as_without_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        def locked_via_board() -> CommitBoard:
            board = via_route_board()
            board.vias = [kipy_via("v", "SIG", *VIA, locked=True)]
            return board

        without = connect.to(locked_via_board())
        run()
        board = locked_via_board()
        board.selection.append(board.vias[0])
        connect.to(board)

        run()

        assert layout(board) == layout(without)
        assert board.reads == without.reads
        assert board.deleted == without.deleted
        assert len([line for line in log if "stays fixed" in line]) == 1
        assert VIA_NM in ends(created_on(board, BL.BL_F_Cu))
        assert VIA_NM in ends(created_on(board, BL.BL_B_Cu))

    def test_a_selected_locked_via_costs_no_reads(self, connect: Connector) -> None:
        # A through-hole pad of the via's net lists layers no run reads.
        pth = kipy_pad("pth", "SIG", 0, 8, layers=list(iter_copper_layers()))
        board = via_route_board()
        board.pads.append(pth)
        board.vias = [kipy_via("v", "SIG", *VIA, locked=True)]
        board.selection.append(board.vias[0])
        connect.to(board)

        run("--dry-run")

        assert board.reads["get_enabled_layers"] == 0
        assert board.reads["get_pad_shapes_as_polygons"] == 2

    def test_selected_via_that_must_stay_is_named(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = off_grid(via_route_board())
        board.vias = [kipy_via("v", "SIG", *VIA, locked=True)]
        board.selection.append(board.vias[0])
        connect.to(board)

        run()

        assert "push_commit" in board.calls
        (warning,) = [line for line in log if "stays fixed" in line]
        assert warning.startswith("DEBUG Via v at (3.000, 2.000) ")
        assert "locked" in warning

    def test_selected_via_with_an_unselected_track_is_named(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = via_route_board()
        third = kipy_track("g2", "SIG", VIA, (4, 9), width=WIDTH, layer=BL.BL_In1_Cu)
        board.tracks.append(third)
        board.selection.append(board.vias[0])
        connect.to(board)

        run()

        (warning,) = [line for line in log if "stays fixed" in line]
        assert warning.startswith("DEBUG Via v ") and "track g2 on In1.Cu" in warning

    def test_selected_via_held_by_other_copper_leaves_the_run_as_without_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        locked = kipy_track("k", "OTHER", (0, 7), (3, 7), width=WIDTH, locked=True)

        def held_via_board() -> CommitBoard:
            """The via may move by kind, but g2 on In1.Cu holds it."""
            board = via_route_board()
            third = kipy_track(
                "g2", "SIG", VIA, (4, 9), width=WIDTH, layer=BL.BL_In1_Cu
            )
            board.tracks += [third, locked]
            board.selection.append(locked)
            return board

        without = connect.to(held_via_board())
        run()
        board = held_via_board()
        board.selection.append(board.vias[0])
        connect.to(board)
        log.clear()

        run()

        assert layout(board) == layout(without)
        assert board.deleted == without.deleted
        assert len([line for line in log if "stays fixed" in line]) == 1
        assert len([line for line in log if "Leaving locked" in line]) == 1
        assert VIA_NM in ends(created_on(board, BL.BL_F_Cu))
        assert VIA_NM in ends(created_on(board, BL.BL_B_Cu))

    def test_reads_only_the_selected_layers_without_a_moving_via(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = via_route_board()
        board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
        connect.to(board)

        run("--dry-run")

        read = [line.split()[3].rstrip(":") for line in log if "Snapshot of" in line]
        assert read == ["B.Cu", "F.Cu"]
        assert board.reads["get_enabled_layers"] == 0

    def test_reads_each_board_wide_kind_once(self, connect: Connector) -> None:
        board = connect.to(via_route_board())

        run()

        assert {kind: board.reads[kind] for kind in BOARD_WIDE_READS} == dict.fromkeys(
            BOARD_WIDE_READS, 1
        )
        assert board.reads["get_pad_shapes_as_polygons"] == 2

    def test_two_front_chains_of_one_net_need_no_clearance_to_each_other(
        self, connect: Connector
    ) -> None:
        # Both ends of the two front chains lie closer than width plus
        # clearance, which only chains of one net may. Each chain's copper
        # reaches the other's via, so a stub, shared by b and d, joins the
        # two via centres.
        gap = WIDTH + CLEARANCE / 2
        inner_via = (VIA[0] - gap, VIA[1])
        tracks = [
            *l_chain(),
            kipy_track("m", "SIG", VIA, inner_via, width=WIDTH, layer=BL.BL_B_Cu),
            kipy_track("c", "SIG", (0, gap), (4 - gap, gap), width=WIDTH),
            kipy_track("d", "SIG", (4 - gap, gap), inner_via, width=WIDTH),
        ]
        connect.to(
            CommitBoard(
                selection=list(tracks),
                tracks=list(tracks),
                vias=[kipy_via("v", "SIG", *VIA), kipy_via("w", "SIG", *inner_via)],
            )
        )
        options = cli.smooth_options(cli.parse_args(["smooth", "-n"]))

        report = pipeline.run_smooth(options)

        assert [(c.layer, c.tracks, c.changed) for c in report.chains] == [
            ("B.Cu", 1, False),
            ("F.Cu", 2, True),
            ("F.Cu", 2, True),
            ("F.Cu", 2, True),
        ]

    def test_chains_crossing_on_two_layers_smooth_as_if_alone(
        self, connect: Connector
    ) -> None:
        front = l_chain()
        back = [
            kipy_track("e", "SIG2", (2, -2), (2, 2), width=WIDTH, layer=BL.BL_B_Cu),
            kipy_track("f", "SIG2", (2, 2), (6, 2), width=WIDTH, layer=BL.BL_B_Cu),
        ]

        def smoothed(tracks: list[kbt.Track]) -> set[tuple[int, int, int, int, int]]:
            board = connect.to(CommitBoard(selection=list(tracks), tracks=list(tracks)))
            run()
            return layout(board)

        together = smoothed([*front, *back])

        assert together == smoothed(front) | smoothed(back)

    def test_plot_titles_name_each_chains_layer(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from kibends import plot

        connect.to(via_route_board())
        titles: list[str] = []

        def spy(path: Path, panels: Sequence[plot.Panel]) -> None:
            titles.extend(p.title for p in panels)

        monkeypatch.setattr(plot, "render", spy)

        run("--dry-run", f"--plot={tmp_path / 'chains.png'}")

        assert [t.split(":")[0] for t in titles] == ["SIG on B.Cu", "SIG on F.Cu"]


def detour_back() -> list[kbt.Track]:
    """From the via at `VIA` back up to (8, 0) on B.Cu: with `l_chain`, a
    route whose straight line runs 4 mm from the via."""
    return [
        kipy_track("e", "SIG", VIA, (8, 4), width=WIDTH, layer=BL.BL_B_Cu),
        kipy_track("f", "SIG", (8, 4), (8, 0), width=WIDTH, layer=BL.BL_B_Cu),
    ]


INSIDE_PAD = (4.0, 4.65)
"""An other-net pad whose edge is 0.1 mm from the ring of the via at VIA,
inside its 0.2 mm clearance."""


AGAINST_PAD = 0.05
"""mm short of touching it within which a via that its route pulls onto a
pad of its net stops against the pad: a small part of the via's ring, so
that it sits at the pad rather than short of it."""


def moving_via_board(*, refuse_create_vias: bool = False) -> CommitBoard:
    """`l_chain` down the selected via `v` at `VIA` and on along
    `detour_back`, in free space."""
    route = [*l_chain(), *detour_back()]
    via = kipy_via("v", "SIG", *VIA)
    return CommitBoard(
        selection=[*route, via],
        tracks=list(route),
        vias=[via],
        refuse_create_vias=refuse_create_vias,
    )


def carried_end_board() -> CommitBoard:
    """`moving_via_board` with a 1 mm F.Cu route a-b to v's centre and a
    selected 0.2 mm track r at y = 4.55, through b's end copper but not v's
    ring."""
    board = moving_via_board()
    board.tracks = [
        kipy_track("a", "SIG", (0, 0), (4, 0), width=1.0),
        kipy_track("b", "SIG", (4, 0), VIA, width=1.0),
        kipy_track("r", "SIG", (1, 4.55), (7, 4.55), width=0.2),
        *detour_back(),
    ]
    board.selection = [*board.tracks, *board.vias]
    return board


DIFF_PAIR_GAP = 0.15
"""mm, the diff-pair gap of a pair's netclass, narrower than CLEARANCE."""


STILL_APART = 0.52
"""mm from the via at VIA to an unselected 0.4 mm via of its net: their rings
apart, so that it does not hold the via, their 0.3 mm holes 0.03 mm inside
hole-to-hole."""
STILL_DIAMETER = 0.4


PUSHED_STITCHING = (2.0, 3.0)


def pushed_stitching_board() -> CommitBoard:
    """A selected straight SIG track along y = -1.5, beyond the repulsion's
    range of the selected GND stitching via `s` at `PUSHED_STITCHING` in a
    GND plane wherever it is pushed, and an unselected PWR track within
    range above the via that pushes it down."""
    straight = [kipy_track("a", "SIG", (0, -1.5), (4, -1.5), width=WIDTH)]
    pwr = kipy_track("p", "PWR", (0, 3.8), (4, 3.8), width=WIDTH)
    stitching = kipy_via("s", "GND", *PUSHED_STITCHING)
    plane = kipy_rect(-2, -3, 10, 10)
    return CommitBoard(
        selection=[*straight, stitching],
        tracks=[*straight, pwr],
        vias=[stitching],
        zones=[kipy_copper_zone("plane", "GND", plane, [BL.BL_F_Cu, BL.BL_B_Cu])],
    )


def created_vias(board: CommitBoard) -> list[kbt.Via]:
    return [i for i in board.created if isinstance(i, kbt.Via)]


THROUGH = (5.0, 6.0)
"""Where the route of `through_via_board` turns at its via."""

STUB_END = (5.1408, 5.9872)
"""Inside the ring of `through_via_board`'s via, 0.1 mm along and 0.1 mm
beside its track to (10, 0)."""


def through_via_board(
    down: kbt.Track | None = None, unselected: kbt.Track | None = None
) -> CommitBoard:
    """SIG on F.Cu from (0, 0), bent, through a selected via at `THROUGH`
    to (10, 0), with `down` selected and `unselected` on the board too."""
    route = [
        kipy_track("a", "SIG", (0, 0), (1, 3), width=WIDTH),
        kipy_track("b", "SIG", (1, 3), THROUGH, width=WIDTH),
        kipy_track("c", "SIG", THROUGH, (10, 0), width=WIDTH),
        *([down] if down else []),
    ]
    via = kipy_via("v", "SIG", *THROUGH)
    return CommitBoard(
        selection=[*route, via],
        tracks=[*route, *([unselected] if unselected else [])],
        vias=[via],
    )


SWAP = ((4.0, 4.0), (5.1, 4.0), (6.2, 4.0))
"""Three 1 mm PWR vias 1.1 mm apart where `layer_swap_board`'s 1.5 mm
track changes layers: each via's ring is within reach of the ends on its
neighbours' centres."""
SWAP_DRILL = 0.5
SWAP_APART = SWAP_DRILL + HOLE_TO_HOLE - INSIDE_TOLERANCE - NM_ROUNDING
"""mm the centres of two vias of `SWAP` keep at least once committed: a
drill plus the run's hole-to-hole, less the depth the optimizer's guard
ignores and KiCad's rounding."""
SWAP_ENDS = {"v0": (2, 1), "v1": (2, 2), "v2": (1, 2)}
"""By via of `layer_swap_board`, how many of its tracks end on the via's
centre on F.Cu and on B.Cu."""


def layer_swap_board(
    unselected: Sequence[kbt.Track] = (), locked: Collection[str] = ()
) -> CommitBoard:
    """PWR from (0, 0) on F.Cu through the selected vias at `SWAP` and back
    up to (10, 0) on B.Cu, both layers running between the vias with a vertex
    on each centre, every track selected and `unselected` on the board too,
    the vias whose ids are in `locked` locked.
    Pulled straight, the route draws the vias up toward y = 0."""
    vias = [
        kipy_via(
            f"v{k}",
            "PWR",
            *at,
            diameter=1.0,
            drill=SWAP_DRILL,
            locked=f"v{k}" in locked,
        )
        for k, at in enumerate(SWAP)
    ]
    route = [
        kipy_track(f"{prefix}{k}", "PWR", a, b, width=1.5, layer=layer)
        for prefix, layer, points in (
            ("f", BL.BL_F_Cu, [(0.0, 0.0), *SWAP]),
            ("b", BL.BL_B_Cu, [*SWAP, (10.0, 0.0)]),
        )
        for k, (a, b) in enumerate(itertools.pairwise(points))
    ]
    return CommitBoard(
        selection=[*route, *vias], tracks=[*route, *unselected], vias=vias
    )


def ends_at(
    board: CommitBoard, centres: Iterable[tuple[int, int]]
) -> dict[tuple[int, int], tuple[int, int]]:
    """By centre among `centres`, how many committed track ends lie on it on
    F.Cu and on B.Cu."""
    on = {
        layer: [(p.x, p.y) for t in created_on(board, layer) for p in (t.start, t.end)]
        for layer in (BL.BL_F_Cu, BL.BL_B_Cu)
    }
    return {c: (on[BL.BL_F_Cu].count(c), on[BL.BL_B_Cu].count(c)) for c in centres}


def board_ids(board: CommitBoard) -> set[str]:
    """The ids of the tracks and vias on `board`."""
    return {i.id.value for i in [*board.tracks, *board.vias]}


@pytest.mark.usefixtures("coarse_optimizer")
class TestMovingVias:
    def test_moves_the_via_with_its_chains_in_one_commit(
        self, connect: Connector
    ) -> None:
        board = connect.to(moving_via_board())

        run()

        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == ["a", "b", "e", "f", "v"]
        (via,) = created_vias(board)
        moved = (via.position.x, via.position.y)
        assert moved[1] < nm(1)
        assert moved in ends(created_on(board, BL.BL_F_Cu))
        assert moved in ends(created_on(board, BL.BL_B_Cu))

    def test_hole_to_hole_reaches_the_via_s_field_stops_and_neighbours(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Each takes the default when not given one, so a dropped argument
        # would pass unnoticed.
        apart = HOLE_TO_HOLE + 0.35
        connect.to(moving_via_board())
        seen: dict[str, list[object]] = {"field": [], "stops": [], "moving": []}
        real_split = cast(Callable[..., object], pipeline.split_via_obstacles)
        real_stops = cast(Callable[..., object], pipeline.own_net_stops)

        def split_spy(*a: object, **kwargs: object) -> object:
            seen["field"].append(kwargs["hole_to_hole"])
            return real_split(*a, **kwargs)

        def stops_spy(*a: object, **kwargs: object) -> object:
            seen["stops"].append(kwargs["hole_to_hole"])
            return real_stops(*a, **kwargs)

        class MovingSpy(MovingVias):
            def __init__(
                self,
                chains: Sequence[ChainInput],
                vias: Sequence[ViaInput],
                hole_clearance: float,
                hole_to_hole: float,
                *,
                pair_gaps: Mapping[str, float],
            ) -> None:
                seen["moving"].append(hole_to_hole)
                super().__init__(
                    chains, vias, hole_clearance, hole_to_hole, pair_gaps=pair_gaps
                )

        monkeypatch.setattr(pipeline, "split_via_obstacles", split_spy)
        monkeypatch.setattr(pipeline, "own_net_stops", stops_spy)
        monkeypatch.setattr(pipeline, "MovingVias", MovingSpy)

        run(f"--hole-to-hole={apart}")

        assert seen == {"field": [apart], "stops": [apart], "moving": [apart]}

    def test_the_pair_gaps_the_board_sets_reach_the_optimizer(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A via of a pair's net never moves, so no run's outcome shows the
        # optimizer's gaps; a dropped argument would pass unnoticed.
        minus, plus = "/USB/MHL-", "/USB/MHL+"
        route = [
            kipy_track("a", minus, (0, 0), (4, 0), width=WIDTH),
            kipy_track("b", plus, (0, 1), (4, 1), width=WIDTH),
        ]
        diff = netclass("Diff", CLEARANCE, DIFF_PAIR_GAP)
        connect.to(
            CommitBoard(
                selection=[*route],
                tracks=[*route],
                netclasses={minus: diff, plus: diff},
            )
        )
        seen: list[object] = []
        real = cast(Callable[..., object], pipeline.optimize_chains)

        def spy(*a: object, **kwargs: object) -> object:
            seen.append(kwargs["pair_gaps"])
            return real(*a, **kwargs)

        monkeypatch.setattr(pipeline, "optimize_chains", spy)

        run()

        assert seen == [{minus: DIFF_PAIR_GAP, plus: DIFF_PAIR_GAP}]

    def test_a_via_a_group_track_ends_at_stays_and_the_run_commits(
        self, connect: Connector, log: list[str]
    ) -> None:
        # Moved, the via would drag the group's track, which the commit's
        # re-read then finds changed.
        route = [*l_chain(), *detour_back()]
        via = kipy_via("v", "SIG", *VIA)
        group = kipy_group("Tuning Pattern", route[:2])
        board = connect.to(
            CommitBoard(
                selection=[group, *route[2:], via],
                tracks=list(route),
                vias=[via],
                groups=[group],
            )
        )

        run("--verbose")

        assert board.calls == COMMIT_CALLS
        assert not created_vias(board)
        assert not {"a", "b", "v"} & {*board.deleted}
        assert any("a track of a group ends at it" in line for line in log)

    @pytest.mark.parametrize(
        ("locked", "reason"),
        [(False, "track u on F.Cu connects to it"), (True, "it is locked")],
        ids=["held-by-a-track", "locked"],
    )
    def test_an_end_a_staying_neighbour_owns_stays_on_it_as_the_via_moves(
        self, connect: Connector, log: list[str], locked: bool, reason: str
    ) -> None:
        # The 1 mm track from f to m ends on f within the reach of m's 1 mm
        # ring. The end is f's, which stays, locked or held by the
        # unselected track u, so m moves without it. Were the end m's, u,
        # which touches it, would hold m.
        f = kipy_via("f", "SIG", *VIA, locked=locked)
        m = kipy_via("m", "SIG", *NEIGHBOUR, diameter=1.0, drill=0.5)
        route = [
            kipy_track("c", "SIG", VIA, NEIGHBOUR, width=1.0),
            kipy_track("e", "SIG", NEIGHBOUR, (9, 4), width=WIDTH, layer=BL.BL_B_Cu),
            kipy_track("g", "SIG", (9, 4), (9, 0), width=WIDTH, layer=BL.BL_B_Cu),
        ]
        holder = kipy_track("u", "SIG", VIA, (4, 8), width=WIDTH)
        board = connect.to(
            CommitBoard(selection=[*route, f, m], tracks=[*route, holder], vias=[f, m])
        )

        run("--verbose")

        assert sorted(board.deleted) == ["c", "e", "g", "m"]
        (moved,) = created_vias(board)
        at = (moved.position.x, moved.position.y)
        assert math.dist(at, (nm(NEIGHBOUR[0]), nm(NEIGHBOUR[1]))) > nm(0.1)
        on_front = ends(created_on(board, BL.BL_F_Cu))
        assert VIA_NM in on_front and at in on_front
        (stays,) = [line for line in log if "stays fixed" in line]
        assert "Via f " in stays and reason in stays

    def test_each_via_of_a_layer_swap_moves_carrying_its_ends(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(layer_swap_board())

        run()

        assert "stays fixed" not in "".join(log)
        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == sorted(board_ids(board))
        centres = [(v.position.x, v.position.y) for v in created_vias(board)]
        # Pulled up to the line of the route's far ends, each carrying its
        # ends on both layers to its new centre.
        assert all(y < nm(1) for _, y in centres)
        assert sorted(ends_at(board, centres).values()) == sorted(SWAP_ENDS.values())
        pitches = [
            math.dist(a, b) / NM_PER_MM for a, b in itertools.combinations(centres, 2)
        ]
        assert min(pitches) >= SWAP_APART
        # Drawn together, so that hole-to-hole is what holds them apart.
        assert min(pitches) < math.dist(SWAP[0], SWAP[1])

    def test_an_unselected_track_at_a_layer_swap_holds_only_its_via(
        self, connect: Connector, log: list[str]
    ) -> None:
        # Narrower than 0.7 mm, the track's copper at v0 reaches neither v1's
        # ring nor the discs of the ends v1 carries.
        holder = kipy_track("u", "PWR", SWAP[0], (4, 9), width=0.5, layer=BL.BL_B_Cu)
        board = connect.to(layer_swap_board([holder]))

        run()

        (stays,) = [line for line in log if "stays fixed" in line]
        assert "Via v0 " in stays and "track u on B.Cu" in stays
        # Not cut at v0, which stays, f0 and f1 are one chain, replaced whole.
        assert sorted(board.deleted) == sorted(board_ids(board) - {"u", "v0"})
        held = (nm(SWAP[0][0]), nm(SWAP[0][1]))
        assert ends_at(board, [held]) == {held: SWAP_ENDS["v0"]}
        centres = [(v.position.x, v.position.y) for v in created_vias(board)]
        moved = {counts: c for c, counts in ends_at(board, centres).items()}
        assert moved.keys() == {SWAP_ENDS["v1"], SWAP_ENDS["v2"]}
        for via_id, (x, y) in (("v1", SWAP[1]), ("v2", SWAP[2])):
            assert math.dist(moved[SWAP_ENDS[via_id]], (nm(x), nm(y))) > nm(0.1)
        assert all(
            math.dist(a, b) / NM_PER_MM >= SWAP_APART
            for a, b in itertools.combinations([held, *centres], 2)
        )

    @pytest.mark.parametrize("locked", ["v0", "v1"])
    def test_a_locked_via_of_a_layer_swap_holds_only_itself(
        self, connect: Connector, log: list[str], locked: str
    ) -> None:
        # The chains run through the locked via's centre, pinned there, so
        # its neighbours keep every connection as they move.
        board = connect.to(layer_swap_board(locked=[locked]))

        run("--verbose")

        (stays,) = [line for line in log if "stays fixed" in line]
        assert f"Via {locked} " in stays and "it is locked" in stays
        assert sorted(board.deleted) == sorted(board_ids(board) - {locked})
        k = int(locked[1:])
        held = (nm(SWAP[k][0]), nm(SWAP[k][1]))
        assert ends_at(board, [held]) == {held: SWAP_ENDS[locked]}
        centres = [(v.position.x, v.position.y) for v in created_vias(board)]
        moved = {counts: c for c, counts in ends_at(board, centres).items()}
        others = [v for v in SWAP_ENDS if v != locked]
        assert sorted(moved) == sorted(SWAP_ENDS[v] for v in others)
        for via_id in others:
            x, y = SWAP[int(via_id[1:])]
            assert math.dist(moved[SWAP_ENDS[via_id]], (nm(x), nm(y))) > nm(0.1)

    def test_a_neighbour_a_locked_via_frees_inside_its_hole_to_hole_is_refused(
        self, connect: Connector, log: list[str]
    ) -> None:
        # The holes of `SWAP` lie 0.6 mm apart. Freed by the chains through
        # v1, v0 and v2 start inside the rule against it: a refused run is
        # an accepted outcome.
        board = connect.to(layer_swap_board(locked=["v1"]))

        message = exit_message(log, "--hole-to-hole=0.7")

        assert "starts inside" in message
        assert all(
            f"via {v} is 0.100 mm inside its clearance of via v1" in message
            for v in ("v0", "v2")
        )
        assert board.deleted == []
        assert not created_vias(board)

    def test_a_via_at_a_width_change_carries_both_ends(
        self, connect: Connector
    ) -> None:
        tracks = width_change()
        via = kipy_via("v", "SIG", *WIDTH_CHANGE)
        board = connect.to(
            CommitBoard(selection=[*tracks, via], tracks=list(tracks), vias=[via])
        )

        # Weighed by width, the via would slide to the wide route's end and
        # carry no wide track.
        run("--equal-weight")

        assert sorted(board.deleted) == ["n", "v", "w1", "w2"]
        (moved,) = created_vias(board)
        at = (moved.position.x, moved.position.y)
        assert math.dist(at, (nm(WIDTH_CHANGE[0]), nm(WIDTH_CHANGE[1]))) > nm(1)
        created = created_on(board, BL.BL_F_Cu)
        for width in (WIDE, NARROW):
            assert at in ends([t for t in created if t.width == nm(width)])

    @pytest.mark.parametrize(
        "via_type", [ViaType.VT_BLIND, ViaType.VT_MICRO], ids=["blind", "micro"]
    )
    def test_a_blind_or_micro_via_moves_keeping_its_type_and_span(
        self, connect: Connector, log: list[str], via_type: ViaType.ValueType
    ) -> None:
        # Across its way on B.Cu, which it does not reach, lies a GND track
        # that would hold a through via 2 mm short of where it goes.
        inner = [
            kipy_track("e", "SIG", VIA, (8, 4), width=WIDTH, layer=BL.BL_In1_Cu),
            kipy_track("f", "SIG", (8, 4), (8, 0), width=WIDTH, layer=BL.BL_In1_Cu),
        ]
        across = kipy_track("g", "GND", (0, 2), (8, 2), width=WIDTH, layer=BL.BL_B_Cu)
        span = (BL.BL_F_Cu, BL.BL_In1_Cu)
        via = kipy_via("v", "SIG", *VIA, via_type=via_type, span=span)
        route = [*l_chain(), *inner]
        board = CommitBoard(
            selection=[*route, via], tracks=[*route, across], vias=[via]
        )
        board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
        connect.to(board)

        run()

        assert "stays fixed" not in "".join(log)
        assert sorted(board.deleted) == ["a", "b", "e", "f", "v"]
        (moved,) = created_vias(board)
        assert moved.type == via_type
        drill = moved.padstack.drill
        assert (drill.start_layer, drill.end_layer) == span
        at = (moved.position.x, moved.position.y)
        assert at[1] < nm(1)
        assert at in ends(created_on(board, BL.BL_F_Cu))
        assert at in ends(created_on(board, BL.BL_In1_Cu))

    def test_a_via_a_chain_runs_through_moves_carrying_both_sides(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(through_via_board())

        run()

        assert not any("stays fixed" in line for line in log)
        assert sorted(board.deleted) == ["a", "b", "c", "v"]
        (moved,) = created_vias(board)
        at = (moved.position.x, moved.position.y)
        # Straightened, the route pulls the via down to its far ends' line.
        assert at[1] < nm(1)
        on_front = created_on(board, BL.BL_F_Cu)
        assert [(p.x, p.y) for t in on_front for p in (t.start, t.end)].count(at) == 2

    def test_a_stub_ending_in_a_moving_via_does_not_kink_the_track_beside(
        self, connect: Connector
    ) -> None:
        # The stub's dead end, inside the via's ring, reaches the copper of
        # "c": the via joins both through its centre, so the end is loose,
        # pins nothing and shrinks into the via, leaving no track.
        stub = kipy_track("s", "SIG", THROUGH, STUB_END, width=WIDTH)
        board = connect.to(through_via_board(down=stub))

        run()

        assert all(
            math.dist((t.start.x, t.start.y), (t.end.x, t.end.y))
            >= JUNCTION_TOLERANCE_NM
            for t in created_on(board, BL.BL_F_Cu)
        )
        (moved,) = created_vias(board)
        at = (moved.position.x, moved.position.y)
        assert math.dist(at, (nm(THROUGH[0]), nm(THROUGH[1]))) > nm(1)
        straight = [
            t
            for t in created_on(board, BL.BL_F_Cu)
            if {(t.start.x, t.start.y), (t.end.x, t.end.y)} == {at, (nm(10), nm(0))}
        ]
        assert len(straight) == 1

    def test_a_via_a_chain_runs_through_carries_a_track_of_another_layer(
        self, connect: Connector
    ) -> None:
        down = kipy_track("d", "SIG", THROUGH, (5, 12), width=WIDTH, layer=BL.BL_B_Cu)
        board = connect.to(through_via_board(down))

        run()

        assert sorted(board.deleted) == ["a", "b", "c", "d", "v"]
        (moved,) = created_vias(board)
        at = (moved.position.x, moved.position.y)
        assert math.dist(at, (nm(THROUGH[0]), nm(THROUGH[1]))) > nm(1)
        on_front = created_on(board, BL.BL_F_Cu)
        assert [(p.x, p.y) for t in on_front for p in (t.start, t.end)].count(at) == 2
        assert at in ends(created_on(board, BL.BL_B_Cu))

    def test_a_via_a_chain_runs_through_stays_with_another_track_on_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        stub = kipy_track("s", "SIG", THROUGH, (5, 12), width=WIDTH)
        board = connect.to(through_via_board(unselected=stub))

        run()

        assert created_vias(board) == []
        # Not cut at the via that stays, the route is one chain, replaced
        # whole, and keeps a vertex on the via.
        assert sorted(board.deleted) == ["a", "b", "c"]
        assert (nm(THROUGH[0]), nm(THROUGH[1])) in ends(created_on(board, BL.BL_F_Cu))
        (stays,) = [line for line in log if "Via v" in line and "stays fixed" in line]
        assert stays.startswith("DEBUG") and "track s on F.Cu" in stays

    def test_a_stitching_via_the_chain_crowds_moves_in_the_same_commit(
        self, connect: Connector, log: list[str]
    ) -> None:
        # Inside the L, where the chain cutting its corner presses on it.
        start = (3.0, 1.0)
        stitching = kipy_via("s", "GND", *start)
        plane = kipy_rect(-2, -3, 10, 10)
        board = connect.to(
            CommitBoard(
                selection=[*l_chain(), stitching],
                tracks=[*l_chain()],
                vias=[stitching],
                zones=[
                    kipy_copper_zone("plane", "GND", plane, [BL.BL_F_Cu, BL.BL_B_Cu])
                ],
            )
        )

        run()

        assert "stays fixed" not in "".join(log)
        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == ["a", "b", "s"]
        (via,) = created_vias(board)
        assert via.net.name == "GND"
        moved = (via.position.x / 1e6, via.position.y / 1e6)
        assert math.dist(moved, start) > 0.05

    def test_a_stitching_via_moves_though_no_chain_changes(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(pushed_stitching_board())

        run()

        assert "stays fixed" not in "".join(log)
        assert "Nothing to do" not in "".join(log)
        assert board.calls == COMMIT_CALLS
        assert board.deleted == ["s"]
        (via,) = board.created
        assert isinstance(via, kbt.Via)
        assert via.position.y / 1e6 < PUSHED_STITCHING[1] - 0.05

    @pytest.mark.parametrize("still", ["unselected", "locked"])
    @pytest.mark.parametrize(
        ("args", "pushed"), [(("--attraction=0",), False), ((), True)]
    )
    def test_a_ground_via_of_its_net_that_stands_still_pushes_it_with_attraction(
        self,
        connect: Connector,
        log: list[str],
        still: str,
        args: tuple[str, ...],
        pushed: bool,
    ) -> None:
        # Within range of the stitching via, beyond their touching distance;
        # nothing else is in range. Without attraction, vias of one net only
        # keep hole-to-hole; with it, ground vias of one net also repel.
        start = (2.0, 3.0)
        straight = [kipy_track("a", "SIG", (0, 0), (4, 0), width=WIDTH)]
        stitching = kipy_via("s", "GND", *start)
        other = kipy_via(
            "u", "GND", start[0] + 1.27, start[1], locked=still == "locked"
        )
        plane = kipy_rect(-2, -3, 10, 10)
        board = connect.to(
            CommitBoard(
                selection=[
                    *straight,
                    stitching,
                    *([other] if still == "locked" else []),
                ],
                tracks=[*straight],
                vias=[stitching, other],
                zones=[
                    kipy_copper_zone("plane", "GND", plane, [BL.BL_F_Cu, BL.BL_B_Cu])
                ],
            )
        )

        run(*args)

        if not pushed:
            assert board.calls == []
            assert "Nothing to do" in "".join(log)
            return
        assert board.calls == COMMIT_CALLS
        (via,) = board.created
        assert isinstance(via, kbt.Via)
        assert via.position.x / 1e6 < start[0] - 0.1

    def test_a_dry_run_moving_only_a_stitching_via_commits_nothing(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(pushed_stitching_board())

        run("--dry-run")

        assert board.calls == []
        assert "Dry run: nothing committed" in "".join(log)
        assert "Nothing to do" not in "".join(log)

    def test_a_routing_via_and_a_stitching_via_both_move(
        self, connect: Connector, log: list[str]
    ) -> None:
        # Beside the route, an unselected PWR track within range above the
        # stitching via pushes it down.
        board = moving_via_board()
        stitching = kipy_via("s", "GND", 12.0, 3.0)
        board.vias.append(stitching)
        board.selection.append(stitching)
        board.tracks.append(kipy_track("p", "PWR", (10, 3.8), (14, 3.8), width=WIDTH))
        plane = kipy_rect(-2, -3, 16, 10)
        board.zones = [
            kipy_copper_zone("plane", "GND", plane, [BL.BL_F_Cu, BL.BL_B_Cu])
        ]
        connect.to(board)

        run()

        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == ["a", "b", "e", "f", "s", "v"]
        created = {v.net.name: v for v in created_vias(board)}
        assert sorted(created) == ["GND", "SIG"]
        assert created["SIG"].position.y < nm(1)
        assert "stays fixed" not in "".join(log)

    @pytest.mark.parametrize(
        ("unfilled", "by"),
        [("pwr pour", "board"), ("pour keepout", "board"), ("pwr pour", "footprint")],
        ids=["pwr pour", "pour keepout", "footprint plane"],
    )
    def test_a_via_in_a_zone_of_its_net_moves_within_its_region_and_commits(
        self, connect: Connector, log: list[str], unfilled: str, by: str
    ) -> None:
        # Without the zone, the via ends below y = 1, in the part of the
        # outline that the higher-priority PWR zone or the keepout leaves
        # unfilled. The plane is the board's or a footprint's.
        board = moving_via_board()
        area = kipy_rect(-2, -3, 10, 2.5)
        plane = kipy_copper_zone(
            "plane", "SIG", kipy_rect(-2, -3, 10, 10), [BL.BL_In1_Cu]
        )
        plane.clearance = nm(0.2)
        if unfilled == "pwr pour":
            other = kipy_copper_zone("pwr", "PWR", area, [BL.BL_In1_Cu])
            other.priority = 1
            other.clearance = nm(0.3)
            refill_top = 2.5 + 0.3
        else:
            other = kipy_zone(area, [BL.BL_In1_Cu], keepout_tracks=False)
            other.proto.rule_area_settings.keepout_copper = True
            refill_top = 2.5
        board.zones = [other]
        connect.to(holding(board, by, plane))

        run()

        assert "stays fixed" not in "".join(log)
        assert board.calls == COMMIT_CALLS
        (via,) = created_vias(board)
        y = via.position.y / 1e6
        assert refill_top + KICAD_MAX_ERROR - NM_ROUNDING <= y < VIA[1]

    def test_the_via_keeps_the_zone_clearance_from_other_copper_in_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        # The OTHER track across the via's way up crosses the plane, whose
        # refill keeps 0.5 mm from it, more than the netclass clearance.
        # Without repulsion only the hinge stops the via, at that distance;
        # the repulsion's margin would clear the netclass distance by more.
        board = moving_via_board()
        other = kipy_track("o", "OTHER", (0, 1), (10, 1), layer=BL.BL_In1_Cu)
        board.tracks = [*board.tracks, other]
        plane = kipy_copper_zone(
            "plane", "SIG", kipy_rect(0, 0, 10, 10), [BL.BL_In1_Cu], min_width=0.25
        )
        plane.clearance = nm(0.5)
        board.zones = [plane]
        board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
        connect.to(board)

        run("--repulsion", "0")

        assert "stays fixed" not in "".join(log)
        (via,) = created_vias(board)
        y = via.position.y / 1e6
        kept = 1 + 0.25 / 2 + 0.5 + 0.25 / 2 + KICAD_MAX_ERROR
        assert kept - INSIDE_TOLERANCE - NM_ROUNDING <= y < kept + 0.1

    def test_the_via_keeps_the_zone_clearance_from_a_route_moving_with_it(
        self, connect: Connector, log: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The selected OTHER route on the plane's layer bows toward the via
        # and straightens across its way up; the refill keeps 0.5 mm from
        # it wherever it ends. The shapes then wander by tens of µm a burst,
        # which the settled change lets end.
        monkeypatch.setattr(
            pipeline, "optimize_chains", at(replace(COARSE, settled_change=0.05))
        )
        board = moving_via_board()
        route = [
            kipy_track("o1", "OTHER", (0, 1.5), (4, 2.2), layer=BL.BL_In1_Cu),
            kipy_track("o2", "OTHER", (4, 2.2), (8, 1.5), layer=BL.BL_In1_Cu),
        ]
        board.selection = [*board.selection, *route]
        board.tracks = [*board.tracks, *route]
        plane = kipy_copper_zone(
            "plane", "SIG", kipy_rect(0, 0, 10, 10), [BL.BL_In1_Cu], min_width=0.25
        )
        plane.clearance = nm(0.5)
        board.zones = [plane]
        board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
        connect.to(board)

        run("--repulsion", "0")

        assert "stays fixed" not in "".join(log)
        (via,) = created_vias(board)
        centre = Point(via.position.x / 1e6, via.position.y / 1e6)
        (other,) = {t.net.name for t in created_on(board, BL.BL_In1_Cu)}
        assert other == "OTHER"
        gap = unary_union(
            [segment(t) for t in created_on(board, BL.BL_In1_Cu)]
        ).distance(centre)
        kept = 0.25 / 2 + 0.5 + 0.25 / 2 + KICAD_MAX_ERROR
        assert kept > 0.25 / 2 + 0.2 + 0.3  # the netclass spacing
        assert kept - INSIDE_TOLERANCE - NM_ROUNDING <= gap < kept + 0.1

    def test_a_via_starting_inside_the_zone_clearance_moves_out_of_it(
        self, connect: Connector
    ) -> None:
        # The selected OTHER route bends 0.625 mm from the via, at the
        # netclass spacing and inside the plane's 0.5 mm zone clearance plus
        # margin, which only the optimizer keeps: the run starts, and the
        # bursts move the via out to the zone's clearance and margin.
        board = moving_via_board()
        bend = (VIA[0], VIA[1] + 0.3 + 0.2 + 0.25 / 2)
        route = [
            kipy_track("o1", "OTHER", (1, bend[1]), bend, layer=BL.BL_In1_Cu),
            kipy_track("o2", "OTHER", bend, (7, 5.5), layer=BL.BL_In1_Cu),
        ]
        board.selection = [*board.selection, *route]
        board.tracks = [*board.tracks, *route]
        plane = kipy_copper_zone(
            "plane", "SIG", kipy_rect(0, 0, 10, 10), [BL.BL_In1_Cu], min_width=0.25
        )
        plane.clearance = nm(0.5)
        board.zones = [plane]
        board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
        connect.to(board)

        run()

        assert board.calls == COMMIT_CALLS
        assert {"v", "o1", "o2"} <= set(board.deleted)
        (via,) = created_vias(board)
        centre = Point(via.position.x / 1e6, via.position.y / 1e6)
        gap = unary_union(
            [segment(t) for t in created_on(board, BL.BL_In1_Cu)]
        ).distance(centre)
        kept = 0.25 / 2 + 0.5 + 0.25 / 2 + KICAD_MAX_ERROR
        assert gap >= kept - INSIDE_TOLERANCE - NM_ROUNDING

    def test_a_via_at_the_edge_of_a_zone_stays_naming_the_zone(
        self, connect: Connector, log: list[str]
    ) -> None:
        # The edge zone ends 0.1 mm below the via's centre, short of the
        # 0.13 mm that half its minimum width and the arc error ask for: the
        # via may be connected now, and moving could lose that. The plane
        # holds it deep inside.
        board = moving_via_board()
        board.zones = [
            kipy_copper_zone("plane", "SIG", kipy_rect(0, 0, 10, 10), [BL.BL_In2_Cu]),
            kipy_copper_zone(
                "edge",
                "SIG",
                kipy_rect(0, 3.9, 10, 10),
                [BL.BL_In1_Cu],
                min_width=0.25,
            ),
        ]
        connect.to(board)

        run()

        assert "push_commit" in board.calls
        assert created_vias(board) == [] and "v" not in board.deleted
        (warning,) = [line for line in log if "stays fixed" in line]
        assert warning.rstrip().endswith(
            "Via v at (4.000, 4.000) stays fixed: "
            "it sits at the edge of zone edge on In1.Cu"
        )

    def test_copper_touching_only_a_carried_end_holds_the_via_and_the_end(
        self, connect: Connector, log: list[str]
    ) -> None:
        # The wide end's copper reaches y = 4.5 and the pad's edge 4.4; the
        # via's ring reaches only 4.3.
        wide = [
            kipy_track("a", "SIG", (0, 0), (4, 0), width=1.0),
            kipy_track("b", "SIG", (4, 0), VIA, width=1.0),
        ]
        board = moving_via_board()
        board.tracks = [*wide, *detour_back()]
        board.selection = [*board.tracks, *board.vias]
        board.pads = [kipy_pad("p", "SIG", 4.0, 4.65, layers=(BL.BL_F_Cu,))]
        connect.to(board)

        run()

        assert "push_commit" in board.calls
        assert created_vias(board) == [] and "v" not in board.deleted
        (warning,) = [line for line in log if "stays fixed" in line]
        assert "pad p" in warning
        assert VIA_NM in ends(created_on(board, BL.BL_F_Cu))

    @pytest.mark.parametrize(
        "holder", ["via w", "pad p", "track t on F.Cu", "copper shape s on F.Cu"]
    )
    def test_copper_reaching_a_carried_end_that_reaches_a_track_holds_both(
        self, connect: Connector, log: list[str], holder: str
    ) -> None:
        # The wide end on v's centre reaches 0.5 mm from it: the thin track
        # r, 0.55 mm away, which the end would join but for `holder`, whose
        # copper the end reaches 0.4 to 0.46 mm from v's centre, beyond v's
        # 0.3 mm ring. The end stays on v's centre, where it is r's only
        # connection, and holds v.
        wide = [
            kipy_track("a", "SIG", (0, 0), (4, 0), width=1.0),
            kipy_track("b", "SIG", (4, 0), VIA, width=1.0),
            kipy_track("r", "SIG", (1, 4.55), (7, 4.55), width=0.2),
        ]
        board = moving_via_board()
        board.tracks = [*wide, *detour_back()]
        board.selection = [*board.tracks, *board.vias]
        match holder:
            case "via w":
                board.vias.append(kipy_via("w", "SIG", 3.3, 4.0))
            case "pad p":
                board.pads = [kipy_pad("p", "SIG", 3.6 - PAD_HALF_SIZE, 4.0)]
            case "copper shape s on F.Cu":
                disc = kipy_circle((3.3, 4.0), 0.3, filled=True, shape_id="s")
                disc.net = kbt.Net(name="SIG")
                board.shapes = [disc]
            case _:
                board.tracks.append(
                    kipy_track("t", "SIG", (3.45, 3.9), (2, 3.9), width=0.2)
                )
        connect.to(board)

        run()

        assert "push_commit" in board.calls
        assert created_vias(board) == [] and "v" not in board.deleted
        (warning,) = [line for line in log if "stays fixed" in line]
        assert holder in warning
        assert VIA_NM in ends(created_on(board, BL.BL_F_Cu))
        assert "r" not in board.deleted

    def test_copper_reaching_only_a_carried_end_holds_the_via_naming_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        # The wide end on v's centre reaches the thin track r, 0.55 mm away,
        # beyond v's 0.3 mm ring. v owns the end, so moving v would take
        # r's only connection with it: r holds v.
        board = connect.to(carried_end_board())

        run()

        assert "push_commit" in board.calls
        assert created_vias(board) == [] and "v" not in board.deleted
        (warning,) = [line for line in log if "stays fixed" in line]
        assert warning.rstrip().endswith(
            "Via v at (4.000, 4.000) stays fixed: track r on F.Cu connects to it"
        )
        assert VIA_NM in ends(created_on(board, BL.BL_F_Cu))
        assert "r" not in board.deleted

    def test_a_carried_end_reaching_a_track_joined_to_the_via_lets_it_move(
        self, connect: Connector, log: list[str]
    ) -> None:
        # r, which the wide end on v's centre reaches, runs on through r2 to
        # w, where the B.Cu route from v ends: v keeps its own end and moves
        # with it, and r stays joined to v through w. The pad holds a's far
        # end, which v would otherwise shrink the wide track into.
        board = carried_end_board()
        board.tracks.append(kipy_track("r2", "SIG", (7, 4.55), (8, 0), width=0.2))
        board.vias.append(kipy_via("w", "SIG", 8.0, 0.0))
        board.selection = [*board.tracks, *board.vias]
        board.pads = [kipy_pad("p", "SIG", 0, 0, layers=(BL.BL_F_Cu,))]
        connect.to(board)

        run()

        assert "push_commit" in board.calls
        assert not [line for line in log if "stays fixed" in line]
        assert "v" in board.deleted
        placed = {(i.position.x, i.position.y) for i in created_vias(board)}
        assert len(placed) == len({"v", "w"} & set(board.deleted))
        assert VIA_NM not in placed
        assert placed <= ends(created_on(board, BL.BL_F_Cu))
        assert placed <= ends(created_on(board, BL.BL_B_Cu))

    def test_a_carried_end_stays_on_a_via_a_zone_keeps_on_its_layer(
        self, connect: Connector, log: list[str]
    ) -> None:
        # a-b joins v through w and the B.Cu route, and the zone keeps v on
        # F.Cu, so v could move if b's end left it for r. The end is v's
        # own, and r's only connection: v stays, held by r.
        board = carried_end_board()
        board.tracks[0] = kipy_track("a", "SIG", (8, 0), (4, 0), width=1.0)
        board.vias.append(kipy_via("w", "SIG", 8.0, 0.0))
        board.selection = [*board.tracks, *board.vias]
        board.zones = [
            kipy_copper_zone("plane", "SIG", kipy_rect(2, 2, 6, 4.3), [BL.BL_F_Cu])
        ]
        connect.to(board)

        run()

        assert "push_commit" in board.calls
        assert "v" not in board.deleted
        (warning,) = [line for line in log if "Via v " in line and "stays" in line]
        assert warning.rstrip().endswith("track r on F.Cu connects to it")
        assert VIA_NM in ends(created_on(board, BL.BL_F_Cu))
        assert "r" not in board.deleted

    def test_a_track_through_a_stub_end_on_a_locked_via_s_ring_reaches_it(
        self, connect: Connector
    ) -> None:
        # s ends 0.25 mm from the locked via's centre, inside its ring, and
        # the thin r passes 0.1 mm from that end, through its copper and
        # the ring: s's end stays where the ring holds it, and r reaches the
        # via's centre through a stub of its own, as v moves elsewhere.
        locked_at = (10.0, 4.0)
        board = moving_via_board()
        board.tracks += [
            kipy_track("s", "SIG", (10, 2), (10, 3.75), width=0.25),
            kipy_track("r", "SIG", (8, 3.85), (12, 3.85), width=0.1),
        ]
        board.vias.append(kipy_via("l", "SIG", *locked_at, locked=True))
        board.selection = [*board.tracks, *board.vias]
        connect.to(board)

        run()

        assert "push_commit" in board.calls
        assert len(created_vias(board)) == 1
        assert {"l", "s"}.isdisjoint(board.deleted)
        thin = [t for t in created_on(board, BL.BL_F_Cu) if t.width == nm(0.1)]
        assert sorted(p for t in thin for p in ends([t])) == [
            (nm(8), nm(3.85)),
            (nm(10), nm(4)),
            (nm(10), nm(4)),
            (nm(12), nm(3.85)),
        ]

    @pytest.mark.parametrize(
        ("off", "stub"),
        [(0.85, False), (0.6, True)],
        ids=["past-the-carried-end", "across-the-ring"],
    )
    def test_copper_on_another_layer_than_a_carried_end_does_not_hold_the_via(
        self, connect: Connector, off: float, stub: bool
    ) -> None:
        # v carries the end of the 1.5 mm B.Cu track, whose copper reaches
        # 0.75 mm from its centre on B.Cu alone. The 0.3 mm F.Cu track from
        # w passes `off` from v's centre: at 0.85 its copper misses v's
        # 0.5 mm ring and reaches only where the B.Cu end lies, on another
        # layer; at 0.6 it crosses the ring and reaches the centre through a
        # stub, which v carries.
        v = kipy_via("v", "SIG", *VIA, diameter=1.0, drill=0.5)
        w_at = (8.0, VIA[1] + off)
        w = kipy_via("w", "SIG", *w_at, diameter=1.0, drill=0.5)
        route = [
            kipy_track("b", "SIG", VIA, w_at, width=1.5, layer=BL.BL_B_Cu),
            kipy_track("f", "SIG", w_at, (0, w_at[1]), width=0.3),
        ]
        board = connect.to(
            CommitBoard(selection=[*route, v, w], tracks=list(route), vias=[v, w])
        )

        run()

        assert sorted(board.deleted) == ["b", "f", "v", "w"]
        placed = {(i.position.x, i.position.y) for i in created_vias(board)}
        assert len(placed) == 2 and VIA_NM not in placed
        assert placed <= ends(created_on(board, BL.BL_B_Cu))
        front = ends(created_on(board, BL.BL_F_Cu))
        assert (nm(0), nm(w_at[1])) in front
        # w's centre ends the F.Cu track, and v's the stub when it has one.
        assert len(placed & front) == (2 if stub else 1)

    @pytest.mark.parametrize("in_pad", [False, True])
    def test_same_net_pad_on_its_path_stops_the_via_unless_allowed(
        self, connect: Connector, in_pad: bool
    ) -> None:
        # The pad sits where the via ends up without it.
        free = connect.to(moving_via_board())
        run()
        (landed,) = created_vias(free)
        x, y = landed.position.x / 1e6, landed.position.y / 1e6
        board = moving_via_board()
        board.pads = [kipy_pad("p", "SIG", x, y, layers=(BL.BL_F_Cu,))]
        connect.to(board)

        run(*(["--allow-via-in-pad"] if in_pad else []))

        (via,) = created_vias(board)
        h = PAD_HALF_SIZE
        pad = box(x - h, y - h, x + h, y + h)
        centre = Point(via.position.x / 1e6, via.position.y / 1e6)
        if in_pad:
            assert pad.contains(centre)
        else:
            assert pad.distance(centre) >= via.diameter / 2e6 - NM_ROUNDING

    @pytest.mark.parametrize(
        ("in_pad", "spacing"),
        [
            (False, COARSE.spacing),
            (True, DEFAULT_SETTINGS.spacing),
            (True, COARSE.spacing),
        ],
    )
    def test_a_fan_out_via_moves_to_its_pad_and_stops_there_unless_allowed(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        in_pad: bool,
        spacing: float,
    ) -> None:
        # One track from a pad of its net down to the via, and a plane of
        # its net on the inner layer.
        stub = l_chain()
        via = kipy_via("v", "SIG", *VIA)
        board = CommitBoard(
            selection=[*stub, via],
            tracks=list(stub),
            vias=[via],
            pads=[kipy_pad("p", "SIG", 0, 0, layers=(BL.BL_F_Cu,))],
            enabled_layers=[BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu],
            zones=[
                kipy_copper_zone(
                    "plane", "SIG", kipy_rect(-3, -3, 10, 10), [BL.BL_In1_Cu]
                )
            ],
        )
        connect.to(board)
        monkeypatch.setattr(
            pipeline, "optimize_chains", at(replace(COARSE, spacing=spacing))
        )

        run(*(["--allow-via-in-pad"] if in_pad else []))

        assert sorted(board.deleted) == ["a", "b", "v"]
        (moved,) = created_vias(board)
        centre = Point(moved.position.x / 1e6, moved.position.y / 1e6)
        tracks = [segment(t) for t in created_on(board, BL.BL_F_Cu)]
        length = sum(t.length for t in tracks)
        assert length < centre.distance(Point(0, 0)) + STRAIGHT_TOLERANCE
        # Shrunk from 8 mm, even to the pad's anchor, it commits straight as
        # one track, which KiCad's footprint drag stretches to the via.
        assert len(tracks) == 1
        h = PAD_HALF_SIZE
        pad = box(-h, -h, h, h)
        if in_pad:
            assert pad.contains(centre)
            # One end on the pad's anchor, which the drag carries, and the
            # via off it on the side it came from, drawn at VIA.
            (track,) = created_on(board, BL.BL_F_Cu)
            ends = {(track.start.x, track.start.y), (track.end.x, track.end.y)}
            assert (0, 0) in ends
            assert moved.position.x > 0
            assert moved.position.y > 0
        else:
            assert pad.distance(centre) >= moved.diameter / 2e6 - NM_ROUNDING
            assert pad.distance(centre) < moved.diameter / 2e6 + AGAINST_PAD

    def test_chains_meeting_at_a_moved_via_on_one_layer_both_commit_straight(
        self, connect: Connector
    ) -> None:
        # Two widths, so that the two sides are two chains of one layer.
        wide = WIDTH + 0.05
        route = [
            *l_chain(),
            kipy_track("e", "SIG", VIA, (8, 4), width=wide),
            kipy_track("f", "SIG", (8, 4), (8, 0), width=wide),
        ]
        via = kipy_via("v", "SIG", *VIA)
        connect.to(CommitBoard(selection=[*route, via], tracks=list(route), vias=[via]))
        options = cli.smooth_options(cli.parse_args(["smooth", "-n"]))

        report = pipeline.run_smooth(options)

        assert report.vias[0].end[1] < 1.0
        for chain in report.chains:
            assert chain.after.segment_count == 1

    def test_a_via_starting_inside_its_clearance_is_refused_naming_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        # The pad's edge is 0.1 mm from the via's ring, inside its clearance,
        # and clear of both chains.
        board = off_grid(moving_via_board())
        board.pads = [kipy_pad("p", "GND", *INSIDE_PAD, layers=(BL.BL_F_Cu,))]
        connect.to(board)

        message = exit_message(log)

        assert board.calls == []
        x, y, h = *INSIDE_PAD, PAD_HALF_SIZE
        ring = box(x - h, y - h, x + h, y + h).distance(Point(VIA)) - VIA_DIAMETER / 2
        where = UserFrame(GRID_ORIGIN).point(VIA)
        assert (
            f"at {where} mm: via v is {ring:.3f} mm from pad p, "
            f"{CLEARANCE:.3f} mm required"
        ) in message

    def test_a_via_inside_hole_to_hole_of_a_still_via_of_its_net_is_refused(
        self, connect: Connector, log: list[str]
    ) -> None:
        # An unselected via of SIG beside the moving one, their holes closer
        # than hole-to-hole; their copper, of one net, may touch.
        board = moving_via_board()
        x, y = VIA
        still = kipy_via("u", "SIG", x, y + STILL_APART, diameter=STILL_DIAMETER)
        board.vias = [*board.vias, still]
        connect.to(board)

        message = exit_message(log)

        assert board.calls == []
        assert "via v is 0.030 mm inside its clearance of via u" in message

    def test_reads_each_board_wide_kind_once(self, connect: Connector) -> None:
        board = connect.to(moving_via_board())

        run()

        assert {kind: board.reads[kind] for kind in BOARD_WIDE_READS} == dict.fromkeys(
            BOARD_WIDE_READS, 1
        )
        assert board.reads["get_enabled_layers"] == 1
        assert board.reads["get_items_by_id"] == 1

    def test_reads_every_copper_layer_for_the_via(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = moving_via_board()
        board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu, BL.BL_F_SilkS]
        connect.to(board)

        run("--dry-run")

        read = [line.split()[3].rstrip(":") for line in log if "Snapshot of" in line]
        assert read == ["B.Cu", "F.Cu", "In1.Cu"]
        assert "INFO Optimizing 2 chains and 1 moving via\n" in log

    def test_reports_the_move(self, connect: Connector) -> None:
        board = connect.to(moving_via_board())
        options = cli.smooth_options(cli.parse_args(["smooth", "-n"]))

        report = pipeline.run_smooth(options)

        (via,) = report.vias
        assert (via.id, via.start, via.moved) == ("v", VIA, True)
        assert via.end[1] < 1.0
        assert board.calls == []

    def test_a_refused_via_create_drops_the_whole_commit(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(moving_via_board(refuse_create_vias=True))

        error = exit_message(log)

        assert re.search(r"KiCad created 2 of 3 items", error)
        assert board.calls == ["begin_commit", "delete", "create", "drop_commit"]

    def test_a_via_changed_in_kicad_refuses_the_commit(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        board = connect.to(moving_via_board())
        optimize: Callable[..., RunResult] = pipeline.optimize_chains

        def edited_meanwhile(*args: object, **kwargs: object) -> RunResult:
            board.vias = [kipy_via("v", "SIG", 4.0, 4.5)]
            return optimize(*args, **kwargs)

        monkeypatch.setattr(pipeline, "optimize_chains", edited_meanwhile)

        error = exit_message(log)

        assert "changed in KiCad" in error and "v" in error
        assert board.calls == []

    def test_merged_tracks_keep_clear_of_where_a_via_moved_to(
        self, connect: Connector
    ) -> None:
        # The via presses an inner-layer chain of another net down into a
        # bow, which a chord this loose would straighten through the via.
        board = moving_via_board()
        board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
        inner = kipy_track(
            "i", "SIG2", (0, 1.5), (10, 1.5), width=WIDTH, layer=BL.BL_In1_Cu
        )
        board.tracks.append(inner)
        board.selection.append(inner)
        connect.to(board)

        run("--chord-tolerance=2")

        (via,) = created_vias(board)
        centre = Point(via.position.x / 1e6, via.position.y / 1e6)
        bowed = created_on(board, BL.BL_In1_Cu)
        keep = via.diameter / 2e6 + CLEARANCE + WIDTH / 2
        assert all(segment(t).distance(centre) >= keep - NM_ROUNDING for t in bowed)
        assert len(bowed) > 1

    def test_other_chains_may_take_the_place_the_via_left(
        self, connect: Connector
    ) -> None:
        # Straight, the inner chain would run through the via's start.
        board = moving_via_board()
        board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
        inner = [
            kipy_track("i", "SIG2", (2, 2), (2, 6), width=WIDTH, layer=BL.BL_In1_Cu),
            kipy_track("j", "SIG2", (2, 6), (6, 6), width=WIDTH, layer=BL.BL_In1_Cu),
        ]
        board.tracks += inner
        board.selection += inner
        connect.to(board)

        run()

        (via,) = created_vias(board)
        assert via.position.y < nm(1)
        start = Point(VIA)
        keep = via.diameter / 2e6 + CLEARANCE + WIDTH / 2
        inner_tracks = created_on(board, BL.BL_In1_Cu)
        assert min(segment(t).distance(start) for t in inner_tracks) < keep

    def test_plot_marks_where_the_via_was_and_is(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from kibends import plot

        connect.to(moving_via_board())
        drawn: list[plot.Panel] = []
        real = plot.render

        def spy(path: Path, panels: Sequence[plot.Panel]) -> None:
            drawn.extend(panels)
            real(path, panels)

        monkeypatch.setattr(plot, "render", spy)
        figure = tmp_path / "vias.png"

        run("--dry-run", f"--plot={figure}")

        assert len(drawn) == 2
        for panel in drawn:
            ((start, end),) = panel.vias
            assert start == VIA and end[1] < 1.0
        assert figure.stat().st_size > 0

    def test_plot_marks_the_via_only_on_the_chains_it_joins(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from kibends import plot

        board = moving_via_board()
        board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
        inner = kipy_track(
            "i", "SIG2", (0, 8), (10, 8), width=WIDTH, layer=BL.BL_In1_Cu
        )
        board.tracks.append(inner)
        board.selection.append(inner)
        connect.to(board)
        marks: dict[str, int] = {}

        def spy(path: Path, panels: Sequence[plot.Panel]) -> None:
            marks.update((p.title.split(":")[0], len(p.vias)) for p in panels)

        monkeypatch.setattr(plot, "render", spy)

        run("--dry-run", f"--plot={tmp_path / 'vias.png'}")

        assert marks == {"SIG on B.Cu": 1, "SIG on F.Cu": 1, "SIG2 on In1.Cu": 0}


RAIL = 1.5
"""The width of the +5V rail a via was dragged onto, mm."""


def rail(track_id: str, start: Point2, end: Point2) -> kbt.Track:
    """A +5V rail track on F.Cu."""
    return kipy_track(track_id, "+5V", start, end, width=RAIL)


def dragged_via() -> kbt.Via:
    """A +5V via at `VIA`, as KiCad leaves one dragged onto a rail: on its
    centreline, the rail not split there."""
    return kipy_via("v", "+5V", *VIA, VIA_DIAMETER)


def stub(off: float) -> list[kbt.Track]:
    """+5V on F.Cu from `off` mm below `VIA`, inside the copper of a rail
    along y = 4, down to (4, 8) and right to (8, 8)."""
    return [
        kipy_track("s", "+5V", (VIA[0], VIA[1] + off), (4, 8), width=WIDTH),
        kipy_track("r", "+5V", (4, 8), (8, 8), width=WIDTH),
    ]


def cross() -> list[kbt.Track]:
    """+5V on F.Cu along y = 4, and crossing it at `VIA` from (4, 0) down
    to (4, 8) and right to (8, 8), with no vertex at the crossing."""
    return [
        kipy_track("h", "+5V", (0, 4), (8, 4), width=WIDTH),
        kipy_track("w", "+5V", (4, 0), (4, 8), width=WIDTH),
        kipy_track("x", "+5V", (4, 8), (8, 8), width=WIDTH),
    ]


SLANTED_VIA = (5.5, 6.5)
"""On the centreline of `slanted`'s track as drawn."""
SLANTED_VIA_NM = (nm(SLANTED_VIA[0]), nm(SLANTED_VIA[1]))


def slanted() -> list[kbt.Track]:
    """+5V on F.Cu: a rail along y = 4, and a track slanting down through
    `SLANTED_VIA` from inside the rail's copper, 0.5 mm off its centreline,
    so that joining the rail swings the track off the via."""
    return [
        rail("w", (0, 4), (12, 4)),
        kipy_track("t", "+5V", (3.5, 4.5), (7.5, 8.5), width=WIDTH),
    ]


ANGLED_VIA = (3.000006, 1.732055)
"""0.59 nm off the centreline of a 30° rail from (0, 0) to (7, 4.041452),
where KiCad's rounding leaves a via dragged onto it: the point of the
centreline nearest it rounds to a nanometre beside it."""
ANGLED_VIA_NM = (nm(ANGLED_VIA[0]), nm(ANGLED_VIA[1]))


@pytest.mark.usefixtures("coarse_optimizer")
class TestViaOnATrack:
    @pytest.mark.parametrize(
        "stray",
        [[], [kipy_track("z", "+5V", (12, 12), (12, 12), width=WIDTH)]],
        ids=["alone", "beside-a-left-out-track"],
    )
    def test_a_via_dragged_onto_a_rail_moves_carrying_both_pieces(
        self, connect: Connector, log: list[str], stray: list[kbt.Track]
    ) -> None:
        # A stray zero-length track forms no chain, so the run extracts the
        # chains again without it, splitting the rail there too.
        down = [
            kipy_track("e", "+5V", VIA, (8, 4), width=RAIL, layer=BL.BL_B_Cu),
            kipy_track("f", "+5V", (8, 4), (8, 0), width=RAIL, layer=BL.BL_B_Cu),
        ]
        through = rail("t", (4, 0), (4, 8))
        via = dragged_via()
        board = connect.to(
            CommitBoard(
                selection=[through, *down, *stray, via],
                tracks=[through, *down, *stray],
                vias=[via],
            )
        )

        run()

        assert "stays fixed" not in "".join(log)
        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == ["e", "f", "t", "v"]
        (moved,) = created_vias(board)
        at = (moved.position.x, moved.position.y)
        assert math.dist(at, VIA_NM) > nm(0.1)
        assert ends_at(board, [at]) == {at: (2, 1)}

    @pytest.mark.parametrize("via_selected", [True, False], ids=["held", "unselected"])
    def test_a_rail_keeps_its_vertex_on_the_centre_of_a_via_that_stays(
        self, connect: Connector, log: list[str], via_selected: bool
    ) -> None:
        # Cutting the corner at (4, 8) pulls the rail right, off the via.
        bent = [rail("t", (4, 0), (4, 8)), rail("u", (4, 8), (8, 8))]
        via = dragged_via()
        holder = kipy_track("h", "+5V", VIA, (0, 4), width=WIDTH, layer=BL.BL_B_Cu)
        board = connect.to(
            CommitBoard(
                selection=[*bent, *([via] if via_selected else [])],
                tracks=[*bent, *([holder] if via_selected else [])],
                vias=[via],
            )
        )

        run()

        assert created_vias(board) == []
        assert sorted(board.deleted) == ["t", "u"]
        assert ends_at(board, [VIA_NM]) == {VIA_NM: (2, 0)}
        stays = [line for line in log if "stays fixed" in line]
        assert [line.split("stays fixed: ")[1].rstrip() for line in stays] == (
            ["track h on B.Cu connects to it"] if via_selected else []
        )

    @pytest.mark.parametrize(
        "via_selected", [True, False], ids=["selected", "unselected"]
    )
    def test_a_straight_rail_through_a_via_s_centre_commits_nothing(
        self, connect: Connector, log: list[str], via_selected: bool
    ) -> None:
        straight = rail("t", (0, 4), (8, 4))
        via = dragged_via()
        board = connect.to(
            CommitBoard(
                selection=[straight, *([via] if via_selected else [])],
                tracks=[straight],
                vias=[via],
            )
        )

        run()

        assert board.calls == []
        assert any("Nothing to do" in line for line in log)

    def test_the_rail_is_replaced_with_both_pieces_when_one_changes(
        self, connect: Connector, log: list[str]
    ) -> None:
        # The pieces pull the via both ways along the rail, so it stays; past
        # the unselected track that pins the rail at (8, 4), the corner at
        # (8, 8) is cut, which changes only the piece from the via on.
        straight = rail("t", (0, 4), (8, 4))
        bend = [rail("u", (8, 4), (8, 8)), rail("w", (8, 8), (12, 8))]
        pin = rail("p", (8, 0), (8, 4))
        via = dragged_via()
        board = connect.to(
            CommitBoard(
                selection=[straight, *bend, via],
                tracks=[straight, *bend, pin],
                vias=[via],
            )
        )

        run()

        assert "stays fixed" not in "".join(log)
        assert created_vias(board) == []
        assert sorted(board.deleted) == ["t", "u", "w"]
        assert ends_at(board, [VIA_NM]) == {VIA_NM: (2, 0)}
        unchanged = [
            t
            for t in created_on(board, BL.BL_F_Cu)
            if {(t.start.x, t.start.y), (t.end.x, t.end.y)} == {(0, nm(4)), VIA_NM}
        ]
        assert len(unchanged) == 1

    @pytest.mark.parametrize("off", [0.6, 0.2], ids=["beyond-its-ring", "on-its-ring"])
    def test_a_stub_ending_on_the_rail_beside_the_via_joins_on_its_centre(
        self, connect: Connector, log: list[str], off: float
    ) -> None:
        # The point of the rail's centreline nearest the stub's end is the
        # via's centre, so the stub joins the rail there, and the via carries
        # all three ends on its centre.
        straight = rail("t", (0, 4), (8, 4))
        via = dragged_via()
        board = connect.to(
            CommitBoard(
                selection=[straight, *stub(off), via],
                tracks=[straight, *stub(off)],
                vias=[via],
            )
        )

        run()

        assert "stays fixed" not in "".join(log)
        assert sorted(board.deleted) == ["r", "s", "t", "v"]
        (moved,) = created_vias(board)
        at = (moved.position.x, moved.position.y)
        assert math.dist(at, VIA_NM) > nm(0.1)
        assert ends_at(board, [at]) == {at: (3, 0)}

    def test_a_stub_ending_on_the_rail_beside_an_unselected_via_joins_on_its_centre(
        self, connect: Connector
    ) -> None:
        straight = rail("t", (0, 4), (8, 4))
        board = connect.to(
            CommitBoard(
                selection=[straight, *stub(0.6)],
                tracks=[straight, *stub(0.6)],
                vias=[dragged_via()],
            )
        )

        run()

        # Only the stub changes: the rail's pieces are straight and pinned at
        # both ends.
        assert sorted(board.deleted) == ["r", "s"]
        assert ends_at(board, [VIA_NM]) == {VIA_NM: (1, 0)}

    def test_a_grouped_rail_through_the_via_s_centre_holds_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        # The group's rail is split at the via's centre too, so its held
        # pieces end at the via, which stays; only the route on B.Cu, its
        # corner cut, is committed.
        straight = rail("t", (0, 4), (8, 4))
        group = kipy_group("Tuning Pattern", [straight])
        down = [
            kipy_track("e", "+5V", VIA, (4, 8), width=WIDTH, layer=BL.BL_B_Cu),
            kipy_track("f", "+5V", (4, 8), (8, 8), width=WIDTH, layer=BL.BL_B_Cu),
        ]
        via = dragged_via()
        board = connect.to(
            CommitBoard(
                selection=[group, *down, via],
                tracks=[straight, *down],
                vias=[via],
                groups=[group],
            )
        )

        run()

        assert board.calls == COMMIT_CALLS
        assert created_vias(board) == []
        assert sorted(board.deleted) == ["e", "f"]
        assert ends_at(board, [VIA_NM]) == {VIA_NM: (0, 1)}
        assert any("a track of a group ends at it" in line for line in log)

    def test_tracks_crossing_at_the_via_s_centre_move_with_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        # Both are split at the centre, where four chains meet; the corner at
        # (4, 8) pulls the junction, which the via carries.
        via = dragged_via()
        board = connect.to(
            CommitBoard(selection=[*cross(), via], tracks=[*cross()], vias=[via])
        )

        run()

        assert "stays fixed" not in "".join(log)
        assert sorted(board.deleted) == ["h", "v", "w", "x"]
        (moved,) = created_vias(board)
        at = (moved.position.x, moved.position.y)
        assert math.dist(at, VIA_NM) > nm(0.1)
        assert ends_at(board, [at]) == {at: (4, 0)}

    def test_tracks_crossing_at_an_unselected_via_s_centre_meet_on_it(
        self, connect: Connector
    ) -> None:
        board = connect.to(
            CommitBoard(selection=[*cross()], tracks=[*cross()], vias=[dragged_via()])
        )

        run()

        # The track that turns is replaced whole, both its pieces ending on
        # the centre; the straight one is unchanged and stays through it.
        assert created_vias(board) == []
        assert sorted(board.deleted) == ["w", "x"]
        assert ends_at(board, [VIA_NM]) == {VIA_NM: (2, 0)}

    def test_a_track_whose_end_joins_off_its_line_moves_with_the_via(
        self, connect: Connector, log: list[str]
    ) -> None:
        via = kipy_via("v", "+5V", *SLANTED_VIA, VIA_DIAMETER)
        down = [
            kipy_track(
                "e", "+5V", SLANTED_VIA, (10, 6.5), width=WIDTH, layer=BL.BL_B_Cu
            ),
            kipy_track("f", "+5V", (10, 6.5), (10, 2), width=WIDTH, layer=BL.BL_B_Cu),
        ]
        board = connect.to(
            CommitBoard(
                selection=[*slanted(), *down, via],
                tracks=[*slanted(), *down],
                vias=[via],
            )
        )

        run()

        assert "stays fixed" not in "".join(log)
        (moved,) = created_vias(board)
        at = (moved.position.x, moved.position.y)
        assert math.dist(at, SLANTED_VIA_NM) > nm(0.1)
        # The via settles on the rail: the track's piece from the rail to it
        # shrinks to nothing and merges away, so the rail's pieces end on
        # the via's centre too.
        assert ends_at(board, [at]) == {at: (3, 1)}

    def test_a_track_whose_end_joins_off_its_line_meets_an_unselected_via_s_centre(
        self, connect: Connector
    ) -> None:
        via = kipy_via("v", "+5V", *SLANTED_VIA, VIA_DIAMETER)
        board = connect.to(
            CommitBoard(selection=[*slanted()], tracks=[*slanted()], vias=[via])
        )

        run()

        assert ends_at(board, [SLANTED_VIA_NM]) == {SLANTED_VIA_NM: (2, 0)}

    def test_a_track_from_a_via_just_off_an_angled_rail_moves_with_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        # The track joins the rail on the via's centre, not a nanometre
        # beside it, so that every end the via carries stays on its centre.
        corner = (ANGLED_VIA[0], 4.732055)
        via = kipy_via("v", "+5V", *ANGLED_VIA, VIA_DIAMETER)
        tracks = [
            rail("t", (0, 0), (7, 4.041452)),
            kipy_track("s", "+5V", ANGLED_VIA, corner, width=WIDTH),
            kipy_track("r", "+5V", corner, (7, corner[1]), width=WIDTH),
            kipy_track("e", "+5V", ANGLED_VIA, (0, 1), width=WIDTH, layer=BL.BL_B_Cu),
            kipy_track("f", "+5V", (0, 1), (0, -2), width=WIDTH, layer=BL.BL_B_Cu),
        ]
        board = connect.to(
            CommitBoard(selection=[*tracks, via], tracks=[*tracks], vias=[via])
        )

        run()

        assert "stays fixed" not in "".join(log)
        (moved,) = created_vias(board)
        at = (moved.position.x, moved.position.y)
        assert math.dist(at, ANGLED_VIA_NM) > nm(0.1)
        assert ends_at(board, [at]) == {at: (3, 1)}

    def test_same_net_copper_beside_a_dragged_via_holds_it_as_if_drawn_there(
        self, connect: Connector, log: list[str]
    ) -> None:
        # The unselected track touches the rail inside the disc of the rail
        # end the via owns, outside the via's ring. The via must own the same
        # ends from the first extraction on as when the rail is drawn in two
        # tracks meeting at its centre.
        def outcome(
            rail_tracks: list[kbt.Track],
        ) -> tuple[list[str], list[tuple[int, int]], list[str]]:
            via = dragged_via()
            down = [
                kipy_track("e", "+5V", VIA, (4, 8), width=WIDTH, layer=BL.BL_B_Cu),
                kipy_track("f", "+5V", (4, 8), (8, 8), width=WIDTH, layer=BL.BL_B_Cu),
            ]
            touching = kipy_track("u", "+5V", (4.5, 4), (4.5, 0), width=WIDTH)
            board = connect.to(
                CommitBoard(
                    selection=[*rail_tracks, *down, via],
                    tracks=[*rail_tracks, *down, touching],
                    vias=[via],
                )
            )
            log.clear()

            run()

            deleted = sorted(
                i for d in board.deleted for i in (["t1", "t2"] if d == "t" else [d])
            )
            vias = [(v.position.x, v.position.y) for v in created_vias(board)]
            return deleted, vias, [line for line in log if "Via v " in line]

        dragged = outcome([rail("t", (0, 4), (8, 4))])
        drawn = outcome([rail("t1", (0, 4), VIA), rail("t2", VIA, (8, 4))])

        assert dragged == drawn


FIVE_VOLT_VIA = (228.28, 69.85)
"""A 0.6 mm +5V via 0.400 mm off the centreline of `five_volt`'s F.Cu rail,
as a real board has it."""
FIVE_VOLT_VIA_NM = (nm(FIVE_VOLT_VIA[0]), nm(FIVE_VOLT_VIA[1]))


def five_volt() -> list[kbt.Track]:
    """A 1.5 mm +5V rail on F.Cu passing `FIVE_VOLT_VIA` 0.4 mm off its
    centre, and a 1.5 mm track on B.Cu ending on the via's centre."""
    return [
        rail("t1", (228.68, 100.85), (228.68, 64.12)),
        rail("t2", (228.68, 64.12), (227.15, 62.59)),
        kipy_track(
            "b", "+5V", (226.06, 69.85), FIVE_VOLT_VIA, width=RAIL, layer=BL.BL_B_Cu
        ),
    ]


def widths_ending_at(
    board: CommitBoard, layer: BL.ValueType, at: tuple[int, int]
) -> list[int]:
    """The widths of the tracks committed on `layer` with an end on `at`."""
    return [t.width for t in created_on(board, layer) if at in ends([t])]


SWAP_CENTRES = [(4.0, 4.0), (5.1, 4.0), (6.2, 4.0)]
SWAP_RAIL_END = (10.0, 6.41322)
"""Where `beside_swap_board`'s B.Cu rail ends: from the second via's
centre it passes the third's 0.486 mm off."""


def beside_swap_board() -> CommitBoard:
    """Three selected 1 mm +12V vias 1.1 mm apart at `SWAP_CENTRES`; 1.5 mm
    F.Cu through the first two ends on the third, and the B.Cu rail from the
    first two passes over the third's ring 0.486 mm off its centre."""
    vias = [
        kipy_via(f"v{k}", "+12V", *at, diameter=1.0, drill=SWAP_DRILL)
        for k, at in enumerate(SWAP_CENTRES)
    ]
    route = [
        kipy_track(f"{prefix}{k}", "+12V", a, b, width=RAIL, layer=layer)
        for prefix, layer, points in (
            ("f", BL.BL_F_Cu, [(0.0, 0.0), *SWAP_CENTRES]),
            ("b", BL.BL_B_Cu, [*SWAP_CENTRES[:2], SWAP_RAIL_END]),
        )
        for k, (a, b) in enumerate(itertools.pairwise(points))
    ]
    return CommitBoard(selection=[*route, *vias], tracks=[*route], vias=vias)


BESIDE = (4.0, 4.2)
"""On the centreline of `beside_via`, 0.2 mm from `VIA`'s centre."""
BESIDE_NM = (nm(BESIDE[0]), nm(BESIDE[1]))


def beside_via() -> kbt.Track:
    """+5V on F.Cu along y = 4.2, its copper over the ring of a via at
    `VIA`."""
    return kipy_track("t", "+5V", (0, BESIDE[1]), (8, BESIDE[1]), width=WIDTH)


@pytest.mark.usefixtures("coarse_optimizer")
class TestStubsToViaCentres:
    def test_a_via_beside_a_rail_moves_and_the_rail_ends_on_its_centre(
        self, connect: Connector, log: list[str]
    ) -> None:
        tracks = five_volt()
        via = kipy_via("v", "+5V", *FIVE_VOLT_VIA, VIA_DIAMETER)
        board = connect.to(
            CommitBoard(selection=[*tracks, via], tracks=[*tracks], vias=[via])
        )

        run()

        assert "stays fixed" not in "".join(log)
        assert board.calls == COMMIT_CALLS
        (moved,) = created_vias(board)
        at = (moved.position.x, moved.position.y)
        assert at != FIVE_VOLT_VIA_NM
        # The via and the rail meet: the stub's junction reaches the via's
        # centre, where the rail's two pieces then end.
        assert ends_at(board, [at]) == {at: (2, 1)}
        assert widths_ending_at(board, BL.BL_F_Cu, at) == [nm(RAIL)] * 2

    @pytest.mark.parametrize(
        "via_selected", [False, True], ids=["left-out", "selected"]
    )
    def test_a_route_passing_nm_off_a_staying_via_connects_at_one_point(
        self, connect: Connector, via_selected: bool
    ) -> None:
        # 5 nm off its centre no stub fits: the route connects to the via at
        # its point nearest the centre, and goes straight on each side. A
        # selected via may move in the first extraction; the route touching
        # it keeps it, and the second extraction gives the point.
        route = [(0, 0), (1, 1), (3, 1), (4, 0)]
        tracks = [
            kipy_track(f"t{k}", "SIG", a, b, width=WIDTH)
            for k, (a, b) in enumerate(itertools.pairwise(route))
        ]
        via = kipy_via("v", "SIG", 2, 1.000005)
        board = connect.to(
            CommitBoard(
                selection=[*tracks, via] if via_selected else [*tracks],
                tracks=list(tracks),
                vias=[via],
            )
        )

        run()

        connection = (nm(2), nm(1))
        assert ends_at(board, [connection]) == {connection: (2, 0)}
        corners = {(nm(x), nm(y)) for x, y in route[1:-1]}
        assert not corners & ends(created_on(board, BL.BL_F_Cu))
        assert created_vias(board) == []
        assert "v" not in board.deleted

    def test_a_layer_swap_via_beside_the_rail_moves_keeping_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(beside_swap_board())

        run()

        assert "stays fixed" not in "".join(log)
        third = [v for v in created_vias(board) if v.id.value not in board_ids(board)]
        moved = {(v.position.x, v.position.y) for v in third} - {
            (nm(x), nm(y)) for x, y in SWAP_CENTRES
        }
        assert "v2" in board.deleted
        (at,) = [
            p
            for p in moved
            if math.dist(p, (nm(SWAP_CENTRES[2][0]), nm(SWAP_CENTRES[2][1]))) < nm(0.5)
        ]
        # The rail's pieces end on the moved via's centre, where the stub's
        # junction met it.
        assert widths_ending_at(board, BL.BL_B_Cu, at) == [nm(RAIL)] * 2
        assert ends_at(board, [at]) == {at: (1, 2)}

    def test_a_stub_weighs_as_its_track_so_one_width_runs_as_equal_weight(
        self, connect: Connector
    ) -> None:
        # The stubs to the third via's centre are narrower than the rail
        # they hang off, which is the board's one width.
        def committed(*args: str) -> list[tuple[int, ...]]:
            board = connect.to(beside_swap_board())
            run(*args)
            vias = [(v.position.x, v.position.y) for v in created_vias(board)]
            tracks = [
                (t.layer, t.start.x, t.start.y, t.end.x, t.end.y, t.width)
                for layer in (BL.BL_F_Cu, BL.BL_B_Cu)
                for t in created_on(board, layer)
            ]
            return [*vias, *tracks]

        assert committed() == committed("--equal-weight")

    @pytest.mark.parametrize("via_selected", [True, False], ids=["held", "unselected"])
    def test_a_stub_to_a_via_that_stays_ends_on_its_centre_and_its_junction_moves(
        self, connect: Connector, log: list[str], via_selected: bool
    ) -> None:
        # The stub pulls the junction toward the via's centre, which the
        # track then passes.
        via = dragged_via()
        holder = kipy_track("h", "+5V", VIA, (0, 0), width=WIDTH, layer=BL.BL_B_Cu)
        board = connect.to(
            CommitBoard(
                selection=[beside_via(), *([via] if via_selected else [])],
                tracks=[beside_via(), holder],
                vias=[via],
            )
        )

        run()

        assert created_vias(board) == []
        assert board.deleted == ["t"]
        front = created_on(board, BL.BL_F_Cu)
        assert ends_at(board, [VIA_NM])[VIA_NM][0] >= 1
        assert BESIDE_NM not in ends(front)

    def test_a_branch_joining_a_rail_over_a_staying_via_meets_it_on_its_centre(
        self, connect: Connector
    ) -> None:
        # The branch ends on the rail's centreline over the via's ring; the
        # two share one stub, whose junction the run draws into the centre,
        # so the rail's two pieces end there and the stub merges away.
        tracks = [
            kipy_track("t1", "+5V", (0, BESIDE[1]), (8, BESIDE[1]), width=WIDTH),
            kipy_track("t2", "+5V", (4.25, 8), (4.25, BESIDE[1]), width=WIDTH),
        ]
        via = dragged_via()
        holder = kipy_track("h", "+5V", VIA, (0, 0), width=WIDTH, layer=BL.BL_B_Cu)
        board = connect.to(
            CommitBoard(selection=[*tracks, via], tracks=[*tracks, holder], vias=[via])
        )

        run()

        front = created_on(board, BL.BL_F_Cu)
        assert all(
            math.dist((t.start.x, t.start.y), (t.end.x, t.end.y))
            >= commit.JUNCTION_TOLERANCE_NM
            for t in front
        )
        assert ends_at(board, [VIA_NM])[VIA_NM][0] == 2

    def test_a_stub_whose_junction_is_pinned_commits_nothing(
        self, connect: Connector, log: list[str]
    ) -> None:
        # An unselected track ends on the junction, so nothing can move.
        pin = kipy_track("p", "+5V", BESIDE, (4, 8), width=WIDTH)
        board = connect.to(
            CommitBoard(
                selection=[beside_via()],
                tracks=[beside_via(), pin],
                vias=[dragged_via()],
            )
        )

        run()

        assert board.calls == []
        assert any("Nothing to do" in line for line in log)

    def test_a_track_pulled_over_a_via_it_did_not_touch_is_not_bound_to_it(
        self, connect: Connector
    ) -> None:
        # The bend clears the via's ring as drawn; pulled straight, the track
        # passes its centre, and gets no stub or vertex there.
        bent = [
            kipy_track("a", "+5V", (0, 4), (4, 5.5), width=WIDTH),
            kipy_track("b", "+5V", (4, 5.5), (8, 4), width=WIDTH),
        ]
        board = connect.to(
            CommitBoard(selection=[*bent], tracks=[*bent], vias=[dragged_via()])
        )

        run()

        assert created_vias(board) == []
        (straight,) = created_on(board, BL.BL_F_Cu)
        assert ends([straight]) == {(0, nm(4)), (nm(8), nm(4))}

    def test_a_stub_inside_the_rail_s_copper_starts_beside_other_net_copper(
        self, connect: Connector, log: list[str]
    ) -> None:
        # GND runs along the via's side of the rail a micrometre outside the
        # clearance from the rail's copper, whose edge the stub's end
        # reaches.
        tracks = five_volt()
        rail_edge = 228.68 - RAIL / 2
        x = rail_edge - CLEARANCE - 0.001 - WIDTH / 2
        gnd = kipy_track("g", "GND", (x, 66), (x, 75), width=WIDTH)
        via = kipy_via("v", "+5V", *FIVE_VOLT_VIA, VIA_DIAMETER)
        connect.to(
            CommitBoard(selection=[*tracks, via], tracks=[*tracks, gnd], vias=[via])
        )

        run()

        assert not any(line.startswith("ERROR") for line in log)


ZONE_MIN_WIDTH = 0.2
"""The SIG plane's minimum fill width in `plane_board`, mm."""
ZONE_MARGIN = ZONE_MIN_WIDTH / 2 + KICAD_MAX_ERROR
"""How far inside its region the SIG zone keeps a via's centre, mm."""
ZONE_REGION_TOP = 8 + 0.2
"""The top of the SIG zone's region: its outline less the higher-priority
OTHER zone over y < 8, grown by the zones' 0.2 mm clearance."""


INNER_PLANES = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_In2_Cu, BL.BL_B_Cu]


def ground_lines(log: Sequence[str]) -> list[str]:
    """The lines about ground nets, but the settings' sources, which name
    every setting."""
    return [
        line.rstrip()
        for line in log
        if "round net" in line and not line.startswith("DEBUG Settings: ")
    ]


class TestGroundNets:
    def test_names_those_with_zones_on_two_inner_layers(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = moving_via_board()
        board.enabled_layers = INNER_PLANES
        planes = [BL.BL_In1_Cu, BL.BL_In2_Cu]
        board.zones = [kipy_copper_zone("p", "RET", kipy_rect(20, 20, 30, 30), planes)]
        connect.to(board)

        run("--dry-run")

        assert ground_lines(log) == [
            "INFO Ground net RET: zones on at least two inner layers"
        ]

    def test_falls_back_on_gnd_with_copper(
        self, connect: Connector, log: list[str]
    ) -> None:
        connect.to(pushed_stitching_board())

        run("--dry-run")

        assert ground_lines(log) == [
            "INFO Ground net GND: no net has zones on at least two inner layers"
        ]

    def test_with_none_says_so_and_the_run_goes_on(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(moving_via_board())

        run()

        assert ground_lines(log) == [
            "INFO No ground nets: no net has zones on at least two inner layers and "
            "GND has no zones, vias or pads"
        ]
        assert board.calls == COMMIT_CALLS

    def test_given_ones_override_and_one_without_copper_warns(
        self, connect: Connector, log: list[str]
    ) -> None:
        connect.to(pushed_stitching_board())

        run("--dry-run", "--ground-nets", "PGND", "GND")

        assert ground_lines(log) == [
            "WARNING Ground net PGND has no zones, vias or pads on the board; "
            "check --ground-nets",
            "INFO Ground nets GND and PGND, as given",
        ]

    def test_are_not_named_without_a_via_that_may_move(
        self, connect: Connector, log: list[str]
    ) -> None:
        connect.to(straight_board())

        run("--dry-run", "--ground-nets", "PGND")

        assert ground_lines(log) == []

    @pytest.mark.parametrize(
        ("args", "expected"), [((), ()), (("--ground-nets", "A", "B"), ("A", "B"))]
    )
    def test_the_option_reaches_the_run(
        self, args: tuple[str, ...], expected: tuple[str, ...]
    ) -> None:
        options = cli.smooth_options(cli.parse_args(["smooth", *args]))

        assert options.ground_nets == expected


@dataclass
class Optimized:
    """What `run_smooth` gave `optimize_chains` on its last call."""

    vias: Sequence[ViaInput] = ()
    static_vias: Sequence[StaticVia] = ()
    static_pads: Sequence[StaticPad] = ()


@pytest.fixture
def optimized(monkeypatch: pytest.MonkeyPatch) -> Optimized:
    seen = Optimized()
    real = at(COARSE)

    def spy(*args: object, **kwargs: object) -> RunResult:
        seen.vias = cast(Sequence[ViaInput], kwargs["vias"])
        seen.static_vias = cast(Sequence[StaticVia], kwargs["static_vias"])
        seen.static_pads = cast(Sequence[StaticPad], kwargs["static_pads"])
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline, "optimize_chains", spy)
    return seen


def classes(vias: Sequence[ViaInput | StaticVia]) -> dict[str, bool]:
    return {v.via.id: v.ground for v in vias}


def spreading(vias: Sequence[ViaInput]) -> dict[str, bool]:
    return {v.via.id: v.spreads for v in vias}


def plane_far_off(net: str) -> kbt.Zone:
    """A copper zone of `net` on In1.Cu, out of reach of
    `moving_via_board`'s via."""
    return kipy_copper_zone("far", net, kipy_rect(20, 20, 24, 24), [BL.BL_In1_Cu])


def pad_classes(pads: Sequence[StaticPad]) -> dict[Point2, bool]:
    return {p.position: p.ground for p in pads}


def pth(pad_id: str, net: str, at: tuple[float, float]) -> kbt.Pad:
    """A plated through-hole pad with copper on F.Cu and B.Cu."""
    return kipy_pad(
        pad_id,
        net,
        *at,
        layers=(BL.BL_F_Cu, BL.BL_B_Cu),
        pad_type=PadType.PT_PTH,
        drill=0.3,
    )


def onto(
    track_id: str, net: str, at: tuple[float, float], layer: BL.ValueType
) -> kbt.Track:
    """A track of `net` on `layer` from 2 mm above `at` down onto it."""
    return kipy_track(track_id, net, (at[0], at[1] + 2), at, layer=layer)


@pytest.fixture
def pad_reads(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Whether each board read asked for the layers PTH pads connect on."""
    asked: list[bool] = []
    real = BoardSnapshot.read

    def spy(
        board: kipy.board.Board,
        layers: Iterable[str],
        selected_vias: Sequence[Via] = (),
        *,
        board_vias: Sequence[Via] | None = None,
        every_copper_layer: bool = False,
        with_pad_connections: bool = False,
        selected_footprints: Sequence[FootprintProto] = (),
    ) -> BoardSnapshot:
        asked.append(with_pad_connections)
        return real(
            board,
            layers,
            selected_vias,
            board_vias=board_vias,
            every_copper_layer=every_copper_layer,
            with_pad_connections=with_pad_connections,
            selected_footprints=selected_footprints,
        )

    monkeypatch.setattr(BoardSnapshot, "read", spy)
    return asked


def on_net(tracks: Sequence[kbt.Track], net: str) -> list[kbt.Track]:
    for t in tracks:
        t.net = kbt.Net(name=net)
    return list(tracks)


class TestViaClasses:
    def test_board_vias_that_stand_still_are_static_with_their_class(
        self, connect: Connector, optimized: Optimized
    ) -> None:
        board = moving_via_board()
        board.vias += [kipy_via("g", "GND", 6, 6), kipy_via("w", "PWR", 1, 6)]
        connect.to(board)

        run("--dry-run")

        assert classes(optimized.vias) == {"v": False}
        assert classes(optimized.static_vias) == {"g": True, "w": False}
        (given,) = optimized.vias
        assert "g" not in via_ids(given.field)
        assert "w" in via_ids(given.field)
        assert via_ids(given.static_vias) == {"g"}

    def test_a_selected_via_starting_inside_its_clearance_is_no_static_via(
        self, connect: Connector, optimized: Optimized, log: list[str]
    ) -> None:
        # As in `test_a_via_starting_inside_its_clearance_moves_out_of_it`,
        # with the route and its via of GND.
        route = on_net([*l_chain(), *detour_back()], "GND")
        via = kipy_via("v", "GND", *VIA)
        board = CommitBoard(
            selection=[*route, via],
            tracks=list(route),
            vias=[via, kipy_via("u", "GND", 6, 6)],
            pads=[kipy_pad("p", "P", *INSIDE_PAD, layers=(BL.BL_F_Cu,))],
        )
        connect.to(board)

        # The optimizer refuses to start; the classes are what it was given.
        assert "via v" in exit_message(log, "--dry-run")
        assert classes(optimized.vias) == {"v": True}
        assert classes(optimized.static_vias) == {"u": True}

    def test_given_ground_nets_set_the_classes(
        self, connect: Connector, optimized: Optimized
    ) -> None:
        board = moving_via_board()
        board.vias += [kipy_via("g", "GND", 6, 6), kipy_via("r", "RET", 1, 6)]
        connect.to(board)

        run("--dry-run", "--ground-nets", "SIG", "RET")

        assert classes(optimized.vias) == {"v": True}
        assert spreading(optimized.vias) == {"v": True}
        assert classes(optimized.static_vias) == {"g": False, "r": True}

    @pytest.mark.parametrize(("zoned", "spreads"), [("SIG", True), ("PWR", False)])
    def test_a_regular_via_spreads_when_its_net_has_a_zone(
        self, connect: Connector, optimized: Optimized, zoned: str, spreads: bool
    ) -> None:
        # GND, with copper and no zone on two inner layers, is the ground
        # net; a zone on one inner layer makes no ground net.
        board = moving_via_board()
        board.vias.append(kipy_via("g", "GND", 6, 6))
        board.zones.append(plane_far_off(zoned))
        board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
        connect.to(board)

        run("--dry-run")

        assert classes(optimized.vias) == {"v": False}
        assert spreading(optimized.vias) == {"v": spreads}

    def test_without_ground_nets_a_via_with_a_zone_does_not_spread(
        self, connect: Connector, optimized: Optimized
    ) -> None:
        board = moving_via_board()
        board.zones.append(plane_far_off("SIG"))
        board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
        connect.to(board)

        run("--dry-run")

        assert spreading(optimized.vias) == {"v": False}

    def test_without_ground_nets_nothing_is_static_or_split(
        self, connect: Connector, optimized: Optimized
    ) -> None:
        board = moving_via_board()
        board.vias.append(kipy_via("w", "PWR", 1, 6))
        connect.to(board)

        run("--dry-run")

        assert optimized.static_vias == ()
        (given,) = optimized.vias
        assert (given.ground, given.static_vias) == (False, None)

    def test_without_attraction_ground_nets_are_neither_found_nor_used(
        self, connect: Connector, optimized: Optimized, log: list[str]
    ) -> None:
        board = moving_via_board()
        board.vias += [kipy_via("g", "GND", 6, 6), kipy_via("w", "PWR", 1, 6)]
        connect.to(board)

        run("--dry-run", "--attraction=0", "--ground-nets", "SIG")

        assert ground_lines(log) == []
        assert optimized.static_vias == ()
        (given,) = optimized.vias
        assert (given.ground, given.spreads, given.static_vias) == (False, False, None)

    def test_plated_through_hole_pads_with_a_net_are_static_with_their_class(
        self, connect: Connector, optimized: Optimized, pad_reads: list[bool]
    ) -> None:
        # Above the route, each with its own x. A signal pad counts only
        # connected on two layers.
        board = moving_via_board()
        board.pads += [
            pth("ground", "GND", (1, 8)),
            pth("two", "PWR", (3, 8)),
            pth("one", "VCC", (5, 8)),
            pth("bare", "", (7, 8)),
            kipy_pad("smd", "GND", 9, 8),
            kipy_pad(
                "npth",
                "GND",
                11,
                8,
                layers=(BL.BL_F_Cu, BL.BL_B_Cu),
                pad_type=PadType.PT_NPTH,
            ),
        ]
        board.tracks += [
            onto("two-f", "PWR", (3, 8), BL.BL_F_Cu),
            onto("two-b", "PWR", (3, 8), BL.BL_B_Cu),
            onto("one-f", "VCC", (5, 8), BL.BL_F_Cu),
        ]
        connect.to(board)

        run("--dry-run")

        assert pad_reads == [True]
        assert pad_classes(optimized.static_pads) == {
            (1.0, 8.0): True,
            (3.0, 8.0): False,
        }
        ground, two = sorted(optimized.static_pads)
        assert (ground.net, ground.drill, ground.clearance) == ("GND", 0.3, CLEARANCE)
        assert two.net == "PWR"

    def test_a_slotted_pad_is_static_with_its_slot(
        self, connect: Connector, optimized: Optimized
    ) -> None:
        board = moving_via_board()
        slot = pth("slot", "GND", (1, 8))
        slot.padstack.drill.diameter = vec(0.6, 1.7)
        slot.padstack.drill.shape = DrillShape.DS_OBLONG
        board.pads.append(slot)
        connect.to(board)

        run("--dry-run")

        (pad,) = optimized.static_pads
        assert pad.drill == pytest.approx(0.6)
        assert pad.slot == pytest.approx((0.0, 0.55))

    def test_without_attraction_no_pad_is_static_nor_read_for(
        self, connect: Connector, optimized: Optimized, pad_reads: list[bool]
    ) -> None:
        board = moving_via_board()
        board.pads.append(pth("ground", "GND", (1, 8)))
        connect.to(board)

        run("--dry-run", "--attraction=0")

        assert pad_reads == [False]
        assert optimized.static_pads == ()

    def test_without_a_via_no_pad_is_static_nor_read_for(
        self, connect: Connector, optimized: Optimized, pad_reads: list[bool]
    ) -> None:
        board = l_board()
        board.pads.append(pth("ground", "GND", (1, 8)))
        connect.to(board)

        run("--dry-run")

        assert pad_reads == [False]
        assert optimized.static_pads == ()

    @pytest.mark.parametrize(
        ("layers", "drawn"),
        [((BL.BL_F_Cu, BL.BL_B_Cu), True), ((BL.BL_F_Cu,), False)],
        ids=["two layers", "one layer"],
    )
    def test_a_signal_pad_draws_a_stitching_via_when_it_changes_layers(
        self,
        connect: Connector,
        coarse_optimizer: None,
        reports: list[pipeline.RunReport],
        layers: tuple[BL.ValueType, ...],
        drawn: bool,
    ) -> None:
        # The GND stitching via 2.5 mm above a SIG pad its tracks reach on
        # `layers`, in a GND plane on the inner layers.
        start = (5.0, 2.5)
        ends: list[Point2] = []
        for args in ((), ("--attraction=0",)):
            board = return_via_board(start, stitching=True)
            pad = kipy_pad(
                "p",
                "SIG",
                *RETURN_SIGNAL_VIA,
                layers=board.enabled_layers,
                pad_type=PadType.PT_PTH,
                drill=0.3,
            )
            tracks: list[kbt.Track | kbt.ArcTrack] = [
                kipy_track(f"t{k}", "SIG", (0, 0), RETURN_SIGNAL_VIA, layer=layer)
                for k, layer in enumerate(layers)
            ]
            (ground,) = [v for v in board.vias if v.id.value == "g"]
            board.pads, board.tracks = [pad], tracks
            board.vias, board.selection = [ground], [ground]
            connect.to(board)

            run("--dry-run", *args)

            (via,) = reports[-1].vias
            ends.append(via.end)

        pulled, alone = ends
        if drawn:
            assert (
                math.dist(pulled, RETURN_SIGNAL_VIA)
                < math.dist(alone, RETURN_SIGNAL_VIA) - RETURN_SETTLED
            )
        else:
            assert pulled == alone

    def test_a_run_commits_a_via_drawn_toward_a_ground_pad_clear_of_it(
        self,
        connect: Connector,
        coarse_optimizer: None,
        reports: list[pipeline.RunReport],
    ) -> None:
        # `return_via_board`'s GND via swapped for a GND PTH pad.
        pad_at = (5.0, 1.5)
        ends: list[Point2] = []
        for args in (("--dry-run", "--attraction=0"), ()):
            board = return_via_board(pad_at, stitching=False)
            board.vias = [v for v in board.vias if v.id.value == "v"]
            board.pads = [
                kipy_pad(
                    "p",
                    "GND",
                    *pad_at,
                    layers=board.enabled_layers,
                    pad_type=PadType.PT_PTH,
                    drill=0.3,
                )
            ]
            connect.to(board)

            run(*args)

            (via,) = reports[-1].vias
            ends.append(via.end)

        alone, pulled = ends
        assert reports[-1].committed
        (committed,) = created_vias(board)
        position = committed.position
        assert (
            math.dist((position.x / NM_PER_MM, position.y / NM_PER_MM), pulled)
            <= NM_ROUNDING
        )
        assert math.dist(pulled, pad_at) < math.dist(alone, pad_at) - RETURN_SETTLED
        h = PAD_HALF_SIZE
        copper = box(pad_at[0] - h, pad_at[1] - h, pad_at[0] + h, pad_at[1] + h)
        ring = 0.3
        assert copper.distance(Point(pulled)) >= ring + CLEARANCE - NM_ROUNDING

    def test_attraction_is_on_by_default(self) -> None:
        params = cli.smooth_options(cli.parse_args(["smooth"])).params

        assert params.attraction > 0.0
        assert params.attraction_range > 0.0

    @pytest.mark.parametrize(
        ("ground", "stitching"),
        [((5.0, 1.5), False), ((6.15, 1.15), False), ((5.0, 2.5), True)],
        ids=["across", "diagonal", "stitching"],
    )
    def test_a_return_via_settles_at_the_neutral_distance_and_nearer_by_default(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        reports: list[pipeline.RunReport],
        ground: tuple[float, float],
        stitching: bool,
    ) -> None:
        # An unselected GND via 1.5 mm across the route from the via or
        # diagonally beside it, or a stitching via 2.5 mm across it, which
        # moves too. The default pulls the vias nearer than the balance; in
        # the stitching case that costs the route some length. At one
        # spacing, where they settle as with coarse levels.
        monkeypatch.setattr(
            pipeline, "optimize_chains", at(replace(COARSE, coarse_spacings=()))
        )
        lengths: list[float] = []
        distances: list[float] = []
        for args in ((BALANCED,), ("--attraction=0",), ()):
            connect.to(return_via_board(ground, stitching=stitching))
            run("--dry-run", *args)
            lengths.append(sum(c.after.length for c in reports[-1].chains))
            ends = {v.id: v.end for v in reports[-1].vias}
            distances.append(math.dist(ends["v"], ends.get("g", ground)))

        pulled, alone, defaulted = lengths
        # The balanced pull costs the route no length that the report shows.
        assert pulled <= alone + REPORTED
        assert defaulted <= alone + RETURN_TRADED
        params = cli.smooth_options(cli.parse_args(["smooth", BALANCED])).params
        neutral = neutral_distance(params, RETURN_VIAS_APART)
        balanced, _, by_default = distances
        assert balanced == pytest.approx(neutral, abs=RETURN_SETTLED)
        assert RETURN_VIAS_APART - NM_ROUNDING <= by_default < neutral - RETURN_SETTLED

    @pytest.mark.parametrize("locked", [False, True], ids=["alone", "locked tracks"])
    def test_a_stitching_via_selected_without_tracks_moves(
        self,
        connect: Connector,
        coarse_optimizer: None,
        reports: list[pipeline.RunReport],
        locked: bool,
    ) -> None:
        # The stitching via 2.5 mm across the route from the SIG via, which
        # stays with its unselected tracks; with them selected but locked,
        # they hold it as well.
        board = return_via_board((5.0, 2.5), stitching=True)
        route = [t for t in board.tracks if t.net.name == "SIG"]
        for track in route:
            track.locked = locked
        stitching = [v for v in board.vias if v.id.value == "g"]
        board.selection = [*(route if locked else []), *stitching]
        connect.to(board)

        run("--dry-run")

        (via,) = reports[-1].vias
        assert via.moved
        assert math.dist(via.end, RETURN_SIGNAL_VIA) < math.dist(
            via.start, RETURN_SIGNAL_VIA
        )
        assert reports[-1].chains == ()

    def test_a_selection_without_tracks_draws_no_plot(
        self,
        connect: Connector,
        coarse_optimizer: None,
        reports: list[pipeline.RunReport],
        tmp_path: Path,
    ) -> None:
        board = return_via_board((5.0, 2.5), stitching=True)
        board.selection = [v for v in board.vias if v.id.value == "g"]
        connect.to(board)
        figure = tmp_path / "vias.png"

        run("--dry-run", f"--plot={figure}")

        (via,) = reports[-1].vias
        assert via.moved
        assert not figure.exists()

    @pytest.mark.parametrize(
        "args", [("--attraction=-0.1",), ("--attraction-range=0",)]
    )
    def test_a_negative_weight_or_an_empty_range_is_refused(
        self, args: tuple[str, ...]
    ) -> None:
        with pytest.raises(SystemExit):
            cli.parse_args(["smooth", *args])


def plane_board() -> CommitBoard:
    """A SIG route bending at the via at (10, 10) in the SIG plane on
    In2.Cu, which pulls the via toward (6, 6), into the higher-priority
    OTHER zone over y < 8. An OTHER track on In2.Cu ends at the zone's
    clearance from the via's ring. A second SIG via, at (12, 13), reaches
    the route only through the plane. The route and the via at (10, 10)
    are selected."""
    route = [
        kipy_track("11", "SIG", (2, 10), (10, 10)),
        kipy_track("12", "SIG", (10, 10), (10, 2), layer=BL.BL_B_Cu),
    ]
    via = kipy_via("e1", "SIG", 10, 10)
    plane = kipy_copper_zone(
        "d1",
        "SIG",
        kipy_rect(6, 6, 14, 14),
        [BL.BL_In2_Cu],
        min_width=ZONE_MIN_WIDTH,
    )
    plane.clearance = nm(0.2)
    other = kipy_zone(
        kipy_rect(6, 6, 14, 8),
        [BL.BL_In2_Cu],
        rule_area=False,
        zone_id="d2",
        net="OTHER",
    )
    other.priority = 1
    other.clearance = nm(0.2)
    return CommitBoard(
        selection=[*route, via],
        tracks=[
            *route,
            kipy_track("13", "SIG", (12, 13), (16, 16)),
            kipy_track("14", "OTHER", (10.625, 10), (18, 10), layer=BL.BL_In2_Cu),
        ],
        vias=[via, kipy_via("e2", "SIG", 12, 13)],
        zones=[plane, other],
        enabled_layers=[BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_In2_Cu, BL.BL_B_Cu],
        default_clearance=0.127,
    )


PLANE_BURSTS = 25
"""Outer iterations at each level for `plane_board`, a cap that keeps its
run short: once the via reaches its region's top it only creeps along it
(https://github.com/mairas/kibends/issues/21)."""


def test_a_via_in_a_plane_moves_within_its_region_and_commits(
    connect: Connector, log: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pipeline,
        "optimize_chains",
        at(replace(COARSE, max_iterations=PLANE_BURSTS)),
    )
    board = connect.to(plane_board())

    run()

    assert "stays fixed" not in "".join(log)
    assert board.calls == COMMIT_CALLS
    (via,) = created_vias(board)
    y = via.position.y / 1e6
    assert ZONE_REGION_TOP + ZONE_MARGIN - NM_ROUNDING <= y < 9.5


def test_outcome_counts_the_vias_rejected_edge_moves() -> None:
    stats = PolylineStats(1.0, 1, math.inf)
    chain = pipeline.ChainReport("SIG", "F.Cu", WIDTH, "SIG", 1, stats, stats, 2, True)
    via = pipeline.ViaReport("v", VIA, (4.0, 1.0), rejected_edges=3)
    report = pipeline.OptimizerReport(
        (chain,), (via,), (), Termination.CONVERGED, 7, False, 3.42, (), BOARD_FRAME
    )

    outcome = cli.format_outcome(report)

    assert outcome == (
        "Optimizer: converged after 7 iterations in 3.4 s, 5 rejected edge moves"
    )


def test_outcome_counts_a_pair_s_rejected_moves_and_warns_of_nothing() -> None:
    problem = "the chains and vias on F.Cu and B.Cu"
    stats = PolylineStats(1.0, 1, math.inf)
    chain = pipeline.ChainReport(
        "USB_D+", "F.Cu", WIDTH, "USB_D+", 1, stats, stats, 1, True
    )
    pair = pipeline.PairReport(
        nets=("USB_D+", "USB_D-"),
        layer="F.Cu",
        gap=0.15,
        skew_before=0.0,
        skew_after=0.1,
        sections=1,
        held=0,
        rejected_edges=3,
    )
    report = pipeline.OptimizerReport(
        (chain,),
        (),
        (pair,),
        Termination.CONVERGED,
        7,
        False,
        0.04,
        ((problem, 2),),
        UserFrame((0.5, 3.0)),
    )

    outcome = cli.format_outcome(report)

    assert outcome == (
        "Optimizer: converged after 7 iterations in 0.0 s, 4 rejected edge moves"
    )
    # Abnormal bursts are logged at debug only.
    assert cli.report_warnings(report, 200) == []


@pytest.mark.parametrize(
    ("before_final_spacing", "warnings"),
    [
        (
            True,
            ["Stopped before reaching the final spacing; using the best result found"],
        ),
        (False, []),
    ],
    ids=["at a coarse level", "at the final level"],
)
def test_a_stop_says_only_when_it_came_before_the_final_spacing(
    before_final_spacing: bool, warnings: list[str]
) -> None:
    report = pipeline.OptimizerReport(
        (),
        (),
        (),
        Termination.STOPPED,
        3,
        before_final_spacing,
        0.5,
        (),
        UserFrame((0.0, 0.0)),
    )

    assert cli.report_warnings(report, 200) == warnings


def test_the_cap_warning_names_the_cap_per_level_not_the_runs_total() -> None:
    report = pipeline.OptimizerReport(
        (),
        (),
        (),
        Termination.ITERATION_CAP,
        437,
        False,
        0.5,
        (),
        UserFrame((0.0, 0.0)),
    )

    assert cli.report_warnings(report, 200) == [
        "The optimizer stopped at the final spacing without converging, at its "
        "cap of 200 outer iterations per spacing level; using the best result "
        "found"
    ]


def test_says_what_it_optimizes(connect: Connector, log: list[str]) -> None:
    connect.to(straight_board())

    run("--dry-run")

    assert "INFO Optimizing 1 chain\n" in log


def test_says_when_setup_and_optimization_start(
    connect: Connector, log: list[str]
) -> None:
    connect.to(straight_board())

    run("--dry-run")

    infos = [line for line in log if line.startswith("INFO ")]
    setting_up = infos.index("INFO Setting up the optimizer\n")
    starting = next(
        k for k, line in enumerate(infos) if line.startswith("INFO Optimizer set up")
    )
    assert setting_up < starting
    assert re.search(
        r"set up in \d+\.\d s: length \d+\.\d{3} mm, energy \d+\.\d{3}",
        infos[starting],
    )


FREE_AT = (5.0, 2.5)
"""Where `free_via_board`'s GND via sits: 2.5 mm across the route from its
SIG via, within the default attraction range."""
ADD = "--add-free-vias"


def free_via_board(
    ground: tuple[float, float] = FREE_AT, *, signal_selected: bool = True
) -> CommitBoard:
    """`return_via_board` with its GND via at `ground` in the plane, free
    and not selected; the route is selected, and its SIG via unless not
    `signal_selected`."""
    board = return_via_board(ground, stitching=True)
    signal = [v for v in board.vias if v.id.value == "v"]
    board.selection = [*board.tracks, *(signal if signal_selected else [])]
    return board


def ground_via(board: CommitBoard) -> kbt.Via:
    (via,) = [v for v in board.vias if v.id.value == "g"]
    return via


NotFree = Literal[
    "track",
    "pad",
    "via",
    "no zone",
    "locked",
    "group",
    "pattern",
    "nested group",
    "diff pair",
    "diff pair, tracks only",
]


def group_reads(board: CommitBoard) -> int:
    return board.reads["get_groups"] + board.reads["get_as_string"]


@pytest.mark.usefixtures("coarse_optimizer")
class TestFreeVias:
    def test_a_free_via_near_a_selected_via_is_added_and_moves_and_commits(
        self, connect: Connector, reports: list[pipeline.RunReport], log: list[str]
    ) -> None:
        board = connect.to(off_grid(free_via_board()))

        run(ADD, "--verbose")

        (report,) = reports
        assert report.scope.added_vias == 1
        assert report.scope.vias == 1
        vias = {v.id: v for v in report.vias}
        assert vias["g"].moved
        assert math.dist(vias["g"].end, RETURN_SIGNAL_VIA) < math.dist(
            FREE_AT, RETURN_SIGNAL_VIA
        )
        assert report.committed
        assert "g" in board.deleted
        x, y = FREE_AT
        origin_x, origin_y = GRID_ORIGIN
        assert (
            f"DEBUG Added free via g at ({x - origin_x:.3f}, {y - origin_y:.3f})\n"
            in log
        )

    def test_a_via_of_no_net_in_a_pour_of_no_net_is_not_added(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        # KiCad's fill of a zone with no net connects nothing.
        board = free_via_board()
        ground_via(board).net = kbt.Net(name="")
        (plane,) = board.zones
        plane.proto.copper_settings.net.name = ""
        connect.to(board)

        run("--dry-run", ADD)

        (report,) = reports
        assert report.scope.added_vias == 0
        assert "g" not in {v.id for v in report.vias}

    def test_a_free_via_beyond_the_range_is_not_added(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        # 4 mm from the SIG via, over 3.6 mm from the route's copper.
        board = connect.to(free_via_board((5.0, 4.0)))

        run("--dry-run", ADD)

        (report,) = reports
        assert report.scope.added_vias == 0
        assert "g" not in {v.id for v in report.vias}
        assert group_reads(board) == 0

    def test_a_smaller_range_leaves_a_near_via_out(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        connect.to(free_via_board())

        run("--dry-run", ADD, "--attraction-range=2")

        (report,) = reports
        assert report.scope.added_vias == 0

    @pytest.mark.parametrize(
        ("beyond", "added"), [(-0.01, True), (0.01, False)], ids=["in", "out"]
    )
    def test_a_track_s_range_counts_from_its_copper_edge(
        self,
        connect: Connector,
        reports: list[pipeline.RunReport],
        beyond: float,
        added: bool,
    ) -> None:
        # A lone straight GND-free SIG track, selected without a via; the
        # GND via sits the range plus the track's half width from its
        # centreline, give or take `beyond`.
        width = 0.5
        track = kipy_track("t", "SIG", (0, 0), (10, 0), width=width)
        at = (5.0, 3.0 + width / 2 + beyond)
        via = kipy_via("g", "GND", *at)
        plane = kipy_copper_zone(
            "plane", "GND", kipy_rect(-2, -6, 12, 6), [BL.BL_In1_Cu, BL.BL_In2_Cu]
        )
        connect.to(
            CommitBoard(
                selection=[track],
                tracks=[track],
                vias=[via],
                zones=[plane],
                enabled_layers=[BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_In2_Cu, BL.BL_B_Cu],
            )
        )

        run("--dry-run", ADD)

        (report,) = reports
        assert report.scope.added_vias == (1 if added else 0)

    def test_a_free_via_near_selected_tracks_alone_is_added(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        # The SIG via, unselected, is in range too, but its tracks touch it.
        connect.to(free_via_board(signal_selected=False))

        run("--dry-run", ADD)

        (report,) = reports
        assert report.scope.added_vias == 1
        assert [v.id for v in report.vias] == ["g"]

    @pytest.mark.parametrize("change", get_args(NotFree))
    def test_a_via_that_is_not_free_or_may_not_move_is_not_added(
        self, connect: Connector, reports: list[pipeline.RunReport], change: NotFree
    ) -> None:
        # Without a selected via the run reads the board's nets to tell a
        # diff pair.
        board = free_via_board(signal_selected=change != "diff pair, tracks only")
        ground = ground_via(board)
        match change:
            case "track":
                board.tracks.append(kipy_track("gt", "GND", FREE_AT, (5.0, 5.0)))
            case "pad":
                board.pads.append(kipy_pad("gp", "GND", *FREE_AT))
            case "via":
                board.vias.append(kipy_via("g2", "GND", FREE_AT[0], FREE_AT[1] + 0.5))
            case "no zone":
                board.zones = []
            case "locked":
                ground.locked = True
            case "group":
                board.groups = [kipy_group("Stitching", [ground])]
            case "pattern":
                board.patterns = [kipy_group("Tuning Pattern", [ground])]
            case "nested group":
                inner = kipy_group("Inner", [ground])
                board.groups = [inner]
                board.top_groups = [kipy_group("Outer", [inner])]
            case "diff pair" | "diff pair, tracks only":
                ground.net = kbt.Net(name="USB_P")
                board.zones = [
                    kipy_copper_zone(
                        "plane",
                        "USB_P",
                        kipy_rect(-2, -6, 12, 6),
                        [BL.BL_In1_Cu, BL.BL_In2_Cu],
                    )
                ]
                board.vias.append(kipy_via("n", "USB_N", 30, 30))
            case _:
                assert_never(change)
        connect.to(board)

        run("--dry-run", ADD)

        (report,) = reports
        assert report.scope.added_vias == 0
        assert {v.id for v in report.vias} <= {"v"}

    def test_a_selected_free_via_is_not_added_again(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        connect.to(return_via_board(FREE_AT, stitching=True))

        run("--dry-run", ADD)

        (report,) = reports
        assert report.scope.added_vias == 0
        assert report.scope.vias == 2
        assert sorted(v.id for v in report.vias) == ["g", "v"]

    @pytest.mark.parametrize(
        "args",
        [(), (ADD, "--attraction=0")],
        ids=["option off", "attraction 0"],
    )
    def test_nothing_is_added_and_no_group_is_read_without_the_option_or_attraction(
        self,
        connect: Connector,
        reports: list[pipeline.RunReport],
        args: tuple[str, ...],
    ) -> None:
        board = connect.to(free_via_board())

        run("--dry-run", *args)

        (report,) = reports
        assert report.scope.added_vias == 0
        assert "g" not in {v.id for v in report.vias}
        assert group_reads(board) == 0

    def test_an_added_via_inside_a_clearance_fails_the_run_named_as_added(
        self, connect: Connector, log: list[str]
    ) -> None:
        # An unselected track of another net passes within the GND via's
        # clearance, which the run without the option never judges.
        board = free_via_board()
        board.tracks.append(kipy_track("o", "OTHER", (4.0, 2.95), (6.0, 2.95)))
        connect.to(board)

        run("--dry-run")
        message = exit_message(log, "--dry-run", ADD)

        assert "starts inside the clearance" in message
        assert f"via g (added by {ADD})" in message

    def test_an_added_via_inside_a_clearance_names_the_file_that_added_it(
        self, connect: Connector, log: list[str], tmp_path: Path
    ) -> None:
        board = free_via_board()
        board.tracks.append(kipy_track("o", "OTHER", (4.0, 2.95), (6.0, 2.95)))
        board.project_path = str(tmp_path)
        (tmp_path / SETTINGS_FILE).write_text("add_free_vias = true\n")
        connect.to(board)

        message = exit_message(log, "--dry-run")

        assert f"via g (added by {SETTINGS_FILE}'s add_free_vias)" in message

    def test_added_vias_are_left_out_of_the_selection_after_the_commit(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = connect.to(free_via_board())

        run(ADD)

        (report,) = reports
        assert {v.id for v in report.vias if v.moved} == {"g", "v"}
        (added,) = (
            v.id.value
            for v in board.created
            if isinstance(v, kbt.Via) and v.net.name == "GND"
        )
        assert sorted(board.selected_ids()) == sorted(
            i for i in board.assigned_ids if i != added
        )

    def test_a_whole_board_run_adds_nothing_and_reads_the_groups_once(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = connect.to(free_via_board())

        run("--dry-run", "--all", ADD)

        (report,) = reports
        assert report.scope.added_vias == 0
        assert board.reads["get_groups"] == 1
        assert board.reads["get_as_string"] == 1


PAIR_WIDTH = 0.2
PAIR_GAP = 0.15
PAIR_CLEARANCE = 0.1
"""Below the gap, so that only coupling keeps the tracks at their gap."""
PAIR_HALF_PITCH = (PAIR_GAP + PAIR_WIDTH) / 2
PAIR_FAN = (-1.0, 1.0 + PAIR_HALF_PITCH)
"""Where track P starts, fanned out at 45° from the coupled section; N
starts mirrored in y."""
SECOND_PAIR = 5.0
"""How far, mm, a second pair runs below the first."""
FAR = 100.0
"""mm, beyond any track of a test board."""
COUPLED_FROM = 0.5
"""x beyond which the pair's tracks run coupled, clear of the fan-out."""
TOO_TIGHT_RADIUS = 0.01
ABANDONED = "a chain whose bursts all ended abnormally"
PAIR_IDS = ("n1", "n2", "n3", "n4", "p1", "p2", "p3", "p4")
PADS_AT = 10.5
"""x of the same-net pads beside the pair's last straight, mm."""
PAD_OVERLAP = 0.05
"""How far, mm, each pad reaches past its track's centreline."""
ROUNDED_OFF = 0.05
"""mm: how far a rounded corner's track passes from where its corner was,
at least."""
GAP_SLACK = GAP_TOLERANCE * PAIR_GAP
"""How far, mm, a pair's gap may stray and still count as coupled."""
JOG_NM = 100
"""A sideways jog in a track, nm."""
JOG_AT_NM = 200_000
"""nm along a pair's coupled start where its tracks jog."""
STUB_NEAR_CORNER = 0.02
"""mm before a corner of the pair's inner track where a stub leaves it."""
STUBS_APART = 0.05
"""mm between two stubs leaving one track, less than the default spacing."""
NO_OUTLINE = "Edge.Cuts has no closed outline"
"""The warning of every test board, which has no board edge."""


USB = ("USB_D+", "USB_D-")


def unexpected_warnings(log: Sequence[str]) -> list[str]:
    """The errors and warnings in `log` but the test boards' `NO_OUTLINE`."""
    return [
        line
        for line in log
        if line.startswith(("ERROR", "WARNING")) and NO_OUTLINE not in line
    ]


def pair_tracks(
    nets: tuple[str, str] = USB, at: float = 0.0, prefixes: tuple[str, str] = ("p", "n")
) -> list[kbt.Track]:
    """Pair USB_D+/USB_D-, or `nets`, fanned out at its start, coupled along
    the centreline (0, 0) → (5, 0) → (8, 3) → (13, 3) with 45° corners,
    moved down by `at`."""
    h = PAIR_HALF_PITCH
    mitre = math.tan(math.pi / 8) * h
    tracks: list[kbt.Track] = []
    for net, side, prefix in zip(nets, (1.0, -1.0), prefixes, strict=True):
        points = [
            (PAIR_FAN[0], at + side * PAIR_FAN[1]),
            (0.0, at + side * h),
            (5.0 - side * mitre, at + side * h),
            (8.0 - side * mitre, at + 3.0 + side * h),
            (13.0, at + 3.0 + side * h),
        ]
        tracks += [
            kipy_track(f"{prefix}{k + 1}", net, start, end, width=PAIR_WIDTH)
            for k, (start, end) in enumerate(itertools.pairwise(points))
        ]
    return tracks


def pair_board(*, extra: Sequence[kbt.Track] = ()) -> CommitBoard:
    tracks = pair_tracks()
    usb = netclass("USB", PAIR_CLEARANCE)
    return CommitBoard(
        selection=list(tracks),
        tracks=[*tracks, *extra],
        netclasses={"USB_D+": usb, "USB_D-": usb},
    )


def pair_beside_moving_via() -> CommitBoard:
    """`pair_board` with a selected SIG route down the moving via `v`, and
    an unselected GND via `w` beside the pair."""
    top = kipy_track("top", "SIG", (2.0, -3.0), (8.0, -3.0), width=PAIR_WIDTH)
    down = kipy_track(
        "down",
        "SIG",
        (8.0, -3.0),
        (12.0, -3.0),
        width=PAIR_WIDTH,
        layer=BL.BL_B_Cu,
    )
    moving, still = kipy_via("v", "SIG", 8.0, -3.0), kipy_via("w", "GND", 4.0, -5.0)
    board = pair_board()
    board.selection = [*board.selection, top, down, moving]
    board.tracks = [*board.tracks, top, down]
    board.vias = [moving, still]
    return board


STUB_AT = 2.5
"""x where a stub leaves a pair's first straight, mm."""
N_STUB_AT = 2.0
"""x where `cut_partner_board`'s stub leaves USB_D-, mm."""
MEANDER_DEPTH = 0.8
"""How far, mm, `cut_partner_board`'s meander bulges away from USB_D+."""
MEANDER = [
    (9.5, 3.0 - PAIR_HALF_PITCH),
    (9.5, 3.0 - PAIR_HALF_PITCH - MEANDER_DEPTH),
    (11.0, 3.0 - PAIR_HALF_PITCH - MEANDER_DEPTH),
    (11.0, 3.0 - PAIR_HALF_PITCH),
]
"""An unselected meander on USB_D-'s last straight, copper the selection
leaves out."""


def cut_partner_board() -> CommitBoard:
    """`pair_board` with USB_D- cut by a selected stub on its first straight
    and by `MEANDER` on its last, USB_D+ running past both."""
    h = PAIR_HALF_PITCH
    mitre = math.tan(math.pi / 8) * h
    p = [t for t in pair_tracks() if t.net.name == USB[0]]
    n_points = [
        (PAIR_FAN[0], -PAIR_FAN[1]),
        (0.0, -h),
        (N_STUB_AT, -h),
        (5.0 + mitre, -h),
        (8.0 + mitre, 3.0 - h),
        MEANDER[0],
    ]
    n = [
        kipy_track(f"n{k}", USB[1], start, end, width=PAIR_WIDTH)
        for k, (start, end) in enumerate(itertools.pairwise(n_points))
    ]
    end = (13.0, 3.0 - h)
    n.append(kipy_track("n_end", USB[1], MEANDER[-1], end, width=PAIR_WIDTH))
    stub = kipy_track(
        "n_stub", USB[1], (N_STUB_AT, -h), (N_STUB_AT, -2.0), width=PAIR_WIDTH
    )
    meander = [
        kipy_track(f"m{k}", USB[1], start, end, width=PAIR_WIDTH)
        for k, (start, end) in enumerate(itertools.pairwise(MEANDER))
    ]
    usb = netclass("USB", PAIR_CLEARANCE)
    selected = [*p, *n, stub]
    return CommitBoard(
        selection=list(selected),
        tracks=[*selected, *meander],
        netclasses={net: usb for net in USB},
    )


PATTERN_END = 17.0
"""x where `pattern_board`'s diff pair ends, mm, long enough for the
pattern's straights to run coupled."""
PATTERN_X = (8.3, 10.5, 12.0, 14.2)
"""x of `pattern_board`'s pattern's start, its bump's two sides, and its
end, mm."""


def pattern_board(
    nesting: int, pattern_x: tuple[float, float, float, float] = PATTERN_X
) -> CommitBoard:
    """`pair_board` run on to x `PATTERN_END`, USB_D- through a selected
    length-tuning pattern group, inside `nesting` more groups: two coupled
    straights and a bump between them, away from USB_D+, of two tracks and
    an arc, at the x of `pattern_x` as `PATTERN_X` gives them."""
    h = PAIR_HALF_PITCH
    y = 3.0 - h
    deep = y - MEANDER_DEPTH
    tracks = pair_tracks()
    for t in tracks:
        if t.end.x == nm(13.0):
            t.end = vec(PATTERN_END, t.end.y / 1e6)
    n_end = next(t for t in tracks if t.id.value == "n4")
    n_end.end = vec(PATTERN_X[0], y)
    start, left, right, end = ((x, y) for x in pattern_x)
    pattern_items: list[kbt.BoardItem] = [
        kipy_track("pt_left", USB[1], start, left, width=PAIR_WIDTH),
        kipy_track("pt_down", USB[1], left, (left[0], deep), width=PAIR_WIDTH),
        kipy_arc(
            "pt_bump",
            USB[1],
            (left[0], deep),
            ((left[0] + right[0]) / 2, deep - MEANDER_DEPTH / 2),
            (right[0], deep),
            width=PAIR_WIDTH,
        ),
        kipy_track("pt_up", USB[1], (right[0], deep), right, width=PAIR_WIDTH),
        kipy_track("pt_right", USB[1], right, end, width=PAIR_WIDTH),
    ]
    after = kipy_track("n5", USB[1], end, (PATTERN_END, y), width=PAIR_WIDTH)
    groups = [kipy_group("Tuning Pattern", pattern_items)]
    for k in range(nesting):
        groups.append(kipy_group(f"outer{k}", [groups[-1]]))
    usb = netclass("USB", PAIR_CLEARANCE)
    return CommitBoard(
        selection=[*tracks, after, groups[-1]],
        tracks=[
            *tracks,
            after,
            *cast(list[kbt.Track | kbt.ArcTrack], pattern_items),
        ],
        groups=groups,
        netclasses={net: usb for net in USB},
    )


PATTERN_IDS = {"pt_left", "pt_down", "pt_bump", "pt_up", "pt_right"}
SHORT_PATTERN_X = (8.3, 9.0, 10.5, 11.2)
"""`PATTERN_X` with straights of two pitches."""


def corner_stub_board(at: float) -> CommitBoard:
    """`pair_board` with a selected USB_D- stub leaving the outer track at x
    `at`, near its first 45° corner at x 5 + mitre."""
    h = PAIR_HALF_PITCH
    corner = 5.0 + math.tan(math.pi / 8) * h
    foot = (at, -h + max(at - corner, 0.0))
    stub = kipy_track("n_stub", USB[1], foot, (at, -2.0), width=PAIR_WIDTH)
    board = pair_board(extra=[stub])
    board.selection = [*board.selection, stub]
    return board


PAIR_SECOND_TRACK = 5.0
"""How far, mm, track USB_D- moves away to not pair."""
PAIR_WIDER = 0.25


PAIR_FAN_N = (PAIR_FAN[0], -PAIR_FAN[1])
"""Where track N starts."""
PAIR_END = (13.0, 3.0 + PAIR_HALF_PITCH)
"""Where track P ends, at the end of the pair's coupled section."""
ONWARD = 3.0
"""How far, mm, the track on B.Cu at a via runs on along x."""


def with_via(
    board: CommitBoard,
    net: str = USB[0],
    at: Point2 = PAIR_FAN,
    onward: float = -ONWARD,
    via_id: str = "v",
) -> CommitBoard:
    """`board` with a via of `net` at `at`, joining the pair's track there to
    a selected track on B.Cu that runs on by `onward` along x."""
    down = kipy_track(
        f"down_{via_id}",
        net,
        at,
        (at[0] + onward, at[1]),
        width=PAIR_WIDTH,
        layer=BL.BL_B_Cu,
    )
    via = kipy_via(via_id, net, *at)
    board.selection = [*board.selection, down, via]
    board.tracks = [*board.tracks, down]
    board.vias = [*board.vias, via]
    return board


def by_net(
    board: CommitBoard, nets: tuple[str, str] = USB
) -> dict[str, list[LineString]]:
    created = cast(list[kbt.Track], board.created)
    return {net: [segment(t) for t in created if t.net.name == net] for net in nets}


def coupled_gaps(p: list[LineString], n: list[LineString]) -> tuple[float, float]:
    """The smallest and largest gap between two tracks of a pair made of
    `p` and `n`, beyond the fan-out where they run coupled."""
    beyond = box(COUPLED_FROM, -FAR, FAR, FAR)
    a, b = (np.array(linemerge(lines).intersection(beyond).coords) for lines in (p, n))
    return gap_range(a, b, PAIR_WIDTH)


def assert_stubs_kept(board: CommitBoard, feet: Sequence[float]) -> None:
    """USB_D+ of `pair_board`, as committed or else as routed, still passes
    through the foot of each stub at x of `feet` on its first straight."""
    routed = [segment(t) for t in pair_tracks() if t.net.name == USB[0]]
    p = linemerge(by_net(board)[USB[0]] or routed)
    for x in feet:
        assert p.distance(Point(x, PAIR_HALF_PITCH)) <= NM_ROUNDING


TVS_WIDTH = 0.261
TVS_GAP = 0.203
"""The track width and gap, mm, of the USB pair on the board that
`tvs_board` follows."""
TVS_CENTRELINE = ((0.0, 3.1), (0.0, 0.0), (0.7, -0.7), (1.5, -0.7))
"""`tvs_board`'s centreline: up from the connector's pins, then right by
90° through a 45° chamfer."""
TVS_PADS_Y = 0.6
"""y of the TVS part's pads, each passed through by a track of its net."""
TVS_PAD_SHIFT = 0.2
"""How far, mm, each pad's centre lies outward of its track, so that the
two nets' pads keep apart."""
TVS_VIA_DIAMETER = 0.4
TVS_VIA_DRILL = 0.2
TVS_N_RUNS_ON = 0.5
"""How far, mm, USB_D- runs on past the pair's end to its via, so that
the two vias keep apart."""


def tvs_tracks() -> tuple[FloatArray, FloatArray]:
    """`tvs_board`'s tracks USB_D+ and USB_D-, mitred about its centreline."""
    n, p = offset_pair(np.array(TVS_CENTRELINE), TVS_GAP, TVS_WIDTH)
    n = np.concatenate([n, [n[-1] + (TVS_N_RUNS_ON, 0.0)]])
    return p, n


def tvs_board() -> CommitBoard:
    """A pair leaving a connector's pins straight up through the pads of a
    TVS part, one pad of its own net on each track, then turning 90° to two
    vias through a 45° chamfer."""
    tracks: list[kbt.Track] = []
    pads: list[kbt.Pad] = []
    vias: list[kbt.Via] = []
    for net, track, side in zip(USB, tvs_tracks(), (-1.0, 1.0), strict=True):
        route = [(float(x), float(y)) for x, y in track]
        tracks += [
            kipy_track(f"{net}{k}", net, start, end, width=TVS_WIDTH)
            for k, (start, end) in enumerate(itertools.pairwise(route))
        ]
        (x, y), end = route[0], route[-1]
        pads += [
            kipy_pad(f"pin{net}", net, x + side * TVS_PAD_SHIFT, y),
            kipy_pad(f"tvs{net}", net, x + side * TVS_PAD_SHIFT, TVS_PADS_Y),
        ]
        vias.append(kipy_via(f"via{net}", net, *end, TVS_VIA_DIAMETER, TVS_VIA_DRILL))
    usb = netclass("USB", PAIR_CLEARANCE)
    return CommitBoard(
        selection=list(tracks),
        tracks=list(tracks),
        pads=pads,
        vias=vias,
        netclasses={net: usb for net in USB},
    )


@pytest.mark.usefixtures("coarse_optimizer")
class TestPairs:
    def test_commits_both_tracks_in_one_commit_at_their_gap(
        self, connect: Connector
    ) -> None:
        board = connect.to(pair_board())

        run()

        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == list(PAIR_IDS)
        gaps = coupled_gaps(*by_net(board).values())
        assert gaps == pytest.approx((PAIR_GAP, PAIR_GAP), abs=NM_ROUNDING)

    def test_a_nanometre_track_at_a_corner_is_smoothed_away(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = pair_board()
        corner = next(t for t in board.tracks if t.id.value == "p3")
        # As KiCad leaves one at a 45° corner: across it, 1 nm each way.
        dot = kipy_track("dot", USB[0], (0, 0), (0, 0), width=PAIR_WIDTH)
        dot.start = Vector2.from_xy(corner.start.x, corner.start.y)
        dot.end = Vector2.from_xy(corner.start.x + 1, corner.start.y - 1)
        corner.start = dot.end
        board.selection = [*board.selection, dot]
        board.tracks = [*board.tracks, dot]
        connect.to(board)

        run()

        ((pair,),) = (r.pairs for r in reports)
        assert pair.held == 0
        assert sorted(board.deleted) == sorted([*PAIR_IDS, "dot"])

    def test_a_sideways_jog_in_both_tracks_is_smoothed_away(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = pair_board()
        jogs: list[kbt.Track] = []
        for prefix, net in zip(("p", "n"), USB, strict=True):
            (straight,) = (t for t in board.tracks if t.id.value == f"{prefix}2")
            beyond_ids = {f"{prefix}3", f"{prefix}4"}
            later = [t for t in board.tracks if t.id.value in beyond_ids]
            # As KiCad leaves one where a track was nudged: the rest of it
            # moved aside, toward N, so near the section's start that the
            # centreline's offset turns there within 0.03 mm of it.
            at = Vector2.from_xy(straight.start.x + JOG_AT_NM, straight.start.y)
            aside = Vector2.from_xy(at.x, at.y - JOG_NM)
            step = kipy_track(f"{prefix}jog", net, (0, 0), (0, 0), width=PAIR_WIDTH)
            step.start, step.end = at, aside
            beyond = kipy_track(f"{prefix}on", net, (0, 0), (0, 0), width=PAIR_WIDTH)
            beyond.start = aside
            beyond.end = Vector2.from_xy(straight.end.x, straight.end.y - JOG_NM)
            straight.end = at
            for track in later:
                track.start = Vector2.from_xy(track.start.x, track.start.y - JOG_NM)
                track.end = Vector2.from_xy(track.end.x, track.end.y - JOG_NM)
            jogs += [step, beyond]
        board.selection = [*board.selection, *jogs]
        board.tracks = [*board.tracks, *jogs]
        connect.to(board)

        run()

        ((pair,),) = (r.pairs for r in reports)
        assert pair.held == 0
        assert sorted(board.deleted) == sorted(
            [*PAIR_IDS, "pjog", "pon", "njog", "non"]
        )
        gaps = coupled_gaps(*by_net(board).values())
        assert gaps == pytest.approx((PAIR_GAP, PAIR_GAP), abs=NM_ROUNDING)

    def test_two_pairs_commit_each_joined_and_at_its_gap(
        self, connect: Connector, log: list[str]
    ) -> None:
        eth = ("ETH_P", "ETH_N")
        tracks = [
            *pair_tracks(),
            *pair_tracks(eth, at=SECOND_PAIR, prefixes=("q", "m")),
        ]
        pairs = netclass("DP", PAIR_CLEARANCE)
        board = connect.to(
            CommitBoard(
                selection=list(tracks),
                tracks=list(tracks),
                netclasses={net: pairs for net in (*USB, *eth)},
            )
        )

        run()

        assert "INFO Optimizing 4 chains, 2 differential pairs among them\n" in log
        assert board.calls == COMMIT_CALLS
        for nets, at in ((USB, 0.0), (eth, SECOND_PAIR)):
            lines = by_net(board, nets)
            for net, side in zip(nets, (1.0, -1.0), strict=True):
                joined = linemerge(lines[net])
                assert isinstance(joined, LineString)
                assert {joined.coords[0], joined.coords[-1]} == {
                    (PAIR_FAN[0], at + side * PAIR_FAN[1]),
                    (13.0, at + 3.0 + side * PAIR_HALF_PITCH),
                }
            gaps = coupled_gaps(*lines.values())
            assert gaps == pytest.approx((PAIR_GAP, PAIR_GAP), abs=NM_ROUNDING)

    def test_reports_the_pair_its_gap_and_skew(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        connect.to(pair_board())

        run("--dry-run")

        ((pair,),) = (r.pairs for r in reports)
        assert (pair.nets, pair.layer) == (USB, "F.Cu")
        assert pair.gap == pytest.approx(PAIR_GAP, abs=REPORTED)
        # The two corners turn opposite ways, so the tracks start equally long.
        assert pair.skew_before == pytest.approx(0.0, abs=REPORTED)

    def test_reports_the_skew_of_the_committed_tracks(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        p, n = offset_pair(np.array(BENT_PAIR), PAIR_GAP, PAIR_WIDTH)
        lines = {"USB_D+": vertices(p), "USB_D-": vertices(n)}
        tracks = [
            kipy_track(f"{net}{k}", net, start, end, width=PAIR_WIDTH)
            for net, points in lines.items()
            for k, (start, end) in enumerate(itertools.pairwise(points))
        ]
        usb = netclass("USB", PAIR_CLEARANCE)
        board = connect.to(
            CommitBoard(
                selection=list(tracks),
                tracks=list(tracks),
                netclasses={"USB_D+": usb, "USB_D-": usb},
            )
        )

        run()

        ((pair,),) = (r.pairs for r in reports)
        given = (LineString(points).length for points in lines.values())
        skew = abs(next(given) - next(given))
        assert pair.skew_before == pytest.approx(skew, abs=REPORTED)
        p_now, n_now = (unary_union(c).length for c in by_net(board).values())
        assert pair.skew_after == pytest.approx(abs(p_now - n_now), abs=REPORTED)

    def test_section_fields_leave_out_moving_vias(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        seen: list[set[str]] = []
        real = cast(Callable[..., Obstacles], pipeline.build_pair_obstacles)

        def spy(*a: object, **kwargs: object) -> Obstacles:
            field = real(*a, **kwargs)
            seen.append({o.description for o in field.items if "via" in o.description})
            return field

        monkeypatch.setattr(pipeline, "build_pair_obstacles", spy)
        connect.to(pair_beside_moving_via())

        run("--dry-run")

        assert any("1 moving via" in line for line in log)
        assert seen == [{"via w", "hole of via w"}]

    def test_each_layer_is_read_once(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        read: list[object] = []
        real = cast(Callable[..., object], _core.BoardLayer)

        def spy(*a: object) -> object:
            read.append(a[0])
            return real(*a)

        monkeypatch.setattr(_core, "BoardLayer", spy)
        connect.to(pair_beside_moving_via())

        run("--dry-run")

        assert any("1 moving via" in line for line in log)
        assert sorted(map(str, read)) == ["B.Cu", "F.Cu"]

    def test_a_run_s_fields_share_one_board(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        built: list[object] = []
        real = cast(Callable[..., object], _core.BoardItems)

        def spy(*a: object) -> object:
            built.append(a)
            return real(*a)

        monkeypatch.setattr(_core, "BoardItems", spy)
        connect.to(pair_beside_moving_via())

        run("--dry-run")

        assert any("1 moving via" in line for line in log)
        assert len(built) == 1

    def test_a_section_with_copper_between_its_ends_moves_whole(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        stub = kipy_track(
            "stub", "USB_D+", (2.5, PAIR_HALF_PITCH), (2.5, 2.0), width=PAIR_WIDTH
        )
        connect.to(pair_board(extra=[stub]))

        run("--dry-run")

        ((pair,),) = (r.pairs for r in reports)
        assert (pair.sections, pair.held) == (1, 0)

    @pytest.mark.usefixtures("unrefused")
    def test_pads_beside_a_pair_join_it_by_stubs_and_let_its_turn_round(
        self, connect: Connector, log: list[str], reports: list[pipeline.RunReport]
    ) -> None:
        # Each track passes its pads off their anchors: a stub joins each
        # anchor, and the junction at the TVS pad splits the pair in two.
        board = connect.to(tvs_board())

        run()

        assert board.calls == COMMIT_CALLS
        assert not unexpected_warnings(log)
        assert [(p.sections, p.held) for r in reports for p in r.pairs] == [
            (1, 0),
            (1, 0),
        ]
        lines = by_net(board)
        coupled = box(-FAR, -FAR, TVS_CENTRELINE[-1][0], TVS_CENTRELINE[0][1])
        tracks: list[FloatArray] = []
        for net, routed, side in zip(USB, tvs_tracks(), (-1.0, 1.0), strict=True):
            x = float(routed[0][0]) + side * TVS_PAD_SHIFT
            anchors = {(x, float(routed[0][1])), (x, TVS_PADS_Y)}
            stubs = [
                s
                for s in lines[net]
                if any(s.boundary.distance(Point(a)) <= NM_ROUNDING for a in anchors)
            ]
            assert len(stubs) == len(anchors)
            joined = linemerge([s for s in lines[net] if s not in stubs])
            assert isinstance(joined, LineString)
            assert joined.distance(Point(routed[0][0], TVS_PADS_Y)) <= NM_ROUNDING
            for corner in routed[1:3]:
                assert joined.distance(Point(corner)) >= ROUNDED_OFF
            tracks.append(np.array(joined.intersection(coupled).coords))
        low, high = gap_range(tracks[0], tracks[1], TVS_WIDTH)
        slack = GAP_TOLERANCE * TVS_GAP
        assert TVS_GAP - slack <= low <= high <= TVS_GAP + slack

    def test_pair_past_same_net_pads_reaches_them_by_stubs(
        self, connect: Connector
    ) -> None:
        # As on the board of https://github.com/mairas/kibends/issues/42:
        # each track runs over the edge of a pad of its own net beyond the
        # pair's corners. A stub joins each pad's anchor to the point of its
        # track nearest it.
        inside = PAD_HALF_SIZE - PAD_OVERLAP
        pads = [
            kipy_pad(f"pad{net}", net, PADS_AT, 3.0 + side * (PAIR_HALF_PITCH + inside))
            for net, side in zip(USB, (1.0, -1.0), strict=True)
        ]
        board = connect.to(pair_board())
        board.pads = pads

        run()

        assert board.calls == COMMIT_CALLS
        routes: list[list[LineString]] = []
        for net, side in zip(USB, (1.0, -1.0), strict=True):
            lines = by_net(board)[net]
            y = 3.0 + side * PAIR_HALF_PITCH
            anchor = Point(PADS_AT, y + side * inside)
            (stub,) = [s for s in lines if s.distance(anchor) <= NM_ROUNDING]
            assert stub.equals(LineString([(PADS_AT, y), anchor]))
            routes.append([s for s in lines if s is not stub])
            joined = linemerge(routes[-1])
            assert isinstance(joined, LineString)
            assert (PADS_AT, y) in joined.coords
            # Both corners ahead of the pads are rounded off.
            mitre = math.tan(math.pi / 8) * PAIR_HALF_PITCH
            for corner in ((5.0, y - 3.0), (8.0, y)):
                at = Point(corner[0] - side * mitre, corner[1])
                assert joined.distance(at) >= ROUNDED_OFF
        low, high = coupled_gaps(*routes)
        assert PAIR_GAP - GAP_SLACK <= low <= high <= PAIR_GAP + GAP_SLACK

    @pytest.mark.parametrize(
        ("before", "held"),
        # The stub holds the routing beside it. At the corner, direction
        # pins a coarse spacing along both edges keep the corner within the
        # bend-radius limit; just before it, the corner is the direction
        # pin, too close to bend within it, so the section is held.
        [(0.0, 0), (STUB_NEAR_CORNER, 1)],
    )
    def test_a_stub_at_or_near_a_corner_stays_on_its_track_without_a_warning(
        self,
        connect: Connector,
        log: list[str],
        reports: list[pipeline.RunReport],
        before: float,
        held: int,
    ) -> None:
        corner = 5.0 - math.tan(math.pi / 8) * PAIR_HALF_PITCH
        x = nm(corner - before) / NM_PER_MM
        stub = kipy_track(
            "stub", "USB_D+", (x, PAIR_HALF_PITCH), (x, 2.0), width=PAIR_WIDTH
        )
        board = connect.to(pair_board(extra=[stub]))

        run()

        ((pair,),) = (r.pairs for r in reports)
        assert (pair.sections, pair.held) == (1, held)
        assert not unexpected_warnings(log)
        assert_stubs_kept(board, [x])

    def test_two_stubs_close_together_let_their_section_move(
        self,
        connect: Connector,
        log: list[str],
        reports: list[pipeline.RunReport],
    ) -> None:
        feet = (2.5, 2.5 + STUBS_APART)
        stubs = [
            kipy_track(
                f"stub{k}", "USB_D+", (x, PAIR_HALF_PITCH), (x, 2.0), width=PAIR_WIDTH
            )
            for k, x in enumerate(feet)
        ]
        board = connect.to(pair_board(extra=stubs))

        run()

        ((pair,),) = (r.pairs for r in reports)
        assert (pair.sections, pair.held) == (1, 0)
        assert board.calls == COMMIT_CALLS
        assert not unexpected_warnings(log)
        assert_stubs_kept(board, feet)

    def test_a_selected_stub_on_one_track_keeps_both_sides_coupled(
        self,
        connect: Connector,
        log: list[str],
        reports: list[pipeline.RunReport],
    ) -> None:
        # The stub cuts USB_D+ into two chains at its foot; USB_D- is cut
        # opposite it, and each part pairs with the one beside it.
        foot = (STUB_AT, PAIR_HALF_PITCH)
        stub = kipy_track("stub", USB[0], foot, (STUB_AT, 2.0), width=PAIR_WIDTH)
        board = pair_board(extra=[stub])
        board.selection = [*board.selection, stub]
        connect.to(board)

        run()

        assert board.calls == COMMIT_CALLS
        (pairs,) = (r.pairs for r in reports)
        assert [(p.sections, p.held) for p in pairs] == [(1, 0), (1, 0)]
        assert not [w for w in log if "on its own" in w or "do not run coupled" in w]
        lines = by_net(board)
        p = [line for line in lines[USB[0]] if {x for x, _ in line.coords} != {STUB_AT}]
        gaps = coupled_gaps(p, lines[USB[1]])
        assert gaps == pytest.approx((PAIR_GAP, PAIR_GAP), abs=NM_ROUNDING)
        n_tracks = [t for t in created_on(board, BL.BL_F_Cu) if t.net.name == USB[1]]
        assert (nm(STUB_AT), nm(-PAIR_HALF_PITCH)) in ends(n_tracks)

    def test_a_track_cut_by_a_stub_and_a_meander_pairs_part_by_part(
        self,
        connect: Connector,
        log: list[str],
        reports: list[pipeline.RunReport],
    ) -> None:
        # USB_D- is cut by a selected stub and by an unselected meander;
        # USB_D+ runs past both.
        board = connect.to(cut_partner_board())

        run()

        assert board.calls == COMMIT_CALLS
        (pairs,) = (r.pairs for r in reports)
        assert [(p.sections, p.held) for p in pairs] == [(1, 0)] * 3
        assert not unexpected_warnings(log)
        assert not {f"m{k}" for k in range(len(MEANDER) - 1)} & set(board.deleted)
        # USB_D+ is cut opposite the stub and both ends of the meander.
        p = [t for t in created_on(board, BL.BL_F_Cu) if t.net.name == USB[0]]
        h = PAIR_HALF_PITCH
        cuts = [(N_STUB_AT, h), (MEANDER[0][0], 3.0 + h), (MEANDER[-1][0], 3.0 + h)]
        assert {(nm(x), nm(y)) for x, y in cuts} <= ends(p)

    @pytest.mark.parametrize("at", [4.9, 5.0])
    def test_a_stub_near_a_corner_keeps_the_gap(
        self, connect: Connector, log: list[str], at: float
    ) -> None:
        # Within a pitch before the outer track's corner, a section ends
        # short of the stub's foot on one track or the other.
        board = connect.to(corner_stub_board(at))

        run()

        assert board.calls == COMMIT_CALLS
        assert not unexpected_warnings(log)
        lines = by_net(board)
        n = [line for line in lines[USB[1]] if {x for x, _ in line.coords} != {at}]
        gaps = coupled_gaps(lines[USB[0]], n)
        assert gaps == pytest.approx((PAIR_GAP, PAIR_GAP), abs=NM_ROUNDING)

    def test_a_stub_on_a_corner_holds_the_section(
        self,
        connect: Connector,
        log: list[str],
        reports: list[pipeline.RunReport],
    ) -> None:
        # A stub on the corner's diagonal pins the outer track where it does
        # not run straight, so the section stays as drawn.
        board = connect.to(corner_stub_board(5.1))

        run()

        assert board.calls == []
        assert not unexpected_warnings(log)
        (pairs,) = (r.pairs for r in reports)
        assert [(p.sections, p.held) for p in pairs] == [(1, 1)]

    @pytest.mark.parametrize("nesting", [0, 2])
    def test_a_selected_tuning_pattern_stays_and_pairs(
        self,
        connect: Connector,
        log: list[str],
        reports: list[pipeline.RunReport],
        nesting: int,
    ) -> None:
        board = connect.to(pattern_board(nesting))

        run()

        assert board.calls == COMMIT_CALLS
        assert not unexpected_warnings(log)
        assert not [line for line in log if "do not run coupled" in line]
        assert not PATTERN_IDS & set(board.deleted)
        # The pattern's straights pair with USB_D+, which stays at its
        # routed gap beside them.
        (pairs,) = (r.pairs for r in reports)
        assert (2, 2) in [(p.sections, p.held) for p in pairs]
        p = linemerge(by_net(board)[USB[0]])
        beside = p.intersection(box(PATTERN_X[0], -FAR, PATTERN_X[-1], FAR))
        y = 3.0 + PAIR_HALF_PITCH
        assert [y for _, y in beside.coords] == pytest.approx(
            [y] * len(beside.coords), abs=NM_ROUNDING
        )

    @pytest.mark.usefixtures("unrefused")
    def test_a_pattern_s_short_straights_pair_against_a_push(
        self,
        connect: Connector,
        log: list[str],
        reports: list[pipeline.RunReport],
    ) -> None:
        # A via beside USB_D+, opposite the pattern's first straight, would
        # push it toward the pattern if it smoothed on its own.
        board = pattern_board(0, SHORT_PATTERN_X)
        y = 3.0 + PAIR_HALF_PITCH
        x = (SHORT_PATTERN_X[0] + SHORT_PATTERN_X[1]) / 2
        board.vias = [kipy_via("gnd", "GND", x, y + PAIR_HALF_PITCH + 0.3)]
        connect.to(board)

        run()

        assert not unexpected_warnings(log)
        (pairs,) = (r.pairs for r in reports)
        assert (2, 2) in [(p.sections, p.held) for p in pairs]
        p = linemerge(by_net(board)[USB[0]])
        for start, end in itertools.batched(SHORT_PATTERN_X, 2, strict=True):
            beside = p.intersection(box(start, -FAR, end, FAR))
            assert [y for _, y in beside.coords] == pytest.approx(
                [y] * len(beside.coords), abs=NM_ROUNDING
            )

    def test_a_diff_pair_cut_by_a_stub_counts_once(
        self, connect: Connector, log: list[str]
    ) -> None:
        foot = (STUB_AT, PAIR_HALF_PITCH)
        stub = kipy_track("stub", USB[0], foot, (STUB_AT, 2.0), width=PAIR_WIDTH)
        board = pair_board(extra=[stub])
        board.selection = [*board.selection, stub]
        connect.to(board)

        run("--dry-run")

        assert "INFO Optimizing 4 chains, 1 differential pair among them\n" in log

    def test_via_where_a_coupled_section_ends_stays_fixed(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(off_grid(with_via(pair_board(), at=PAIR_END, onward=ONWARD)))

        run()

        assert created_vias(board) == []
        assert "v" not in board.deleted
        (line,) = [w for w in log if "Via v" in w]
        x, y = PAIR_END[0] - GRID_ORIGIN[0], PAIR_END[1] - GRID_ORIGIN[1]
        assert f"Via v at ({x:.3f}, {y:.3f}) stays fixed" in line
        assert "it is on USB_D+, a net of a diff pair" in line
        assert all(by_net(board).values())

    def test_vias_at_the_fan_outs_stay_and_hold_their_ends(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = with_via(pair_board())
        connect.to(with_via(board, USB[1], PAIR_FAN_N, via_id="w"))

        run()

        assert created_vias(board) == []
        assert not {"v", "w"} & set(board.deleted)
        for via in ("v", "w"):
            (line,) = [w for w in log if f"Via {via} " in w]
            assert "a net of a diff pair" in line
        front = {
            net: [t for t in created_on(board, BL.BL_F_Cu) if t.net.name == net]
            for net in USB
        }
        for net, at in zip(USB, (PAIR_FAN, PAIR_FAN_N), strict=True):
            assert (nm(at[0]), nm(at[1])) in ends(front[net])
        gaps = coupled_gaps(*([segment(t) for t in front[net]] for net in USB))
        assert gaps == pytest.approx((PAIR_GAP, PAIR_GAP), abs=NM_ROUNDING)

    def test_a_via_a_diff_pair_track_runs_through_stays_on_it(
        self, connect: Connector, log: list[str]
    ) -> None:
        h = PAIR_HALF_PITCH
        m = math.tan(math.pi / 8) * h
        mid = (PAIR_FAN[0] / 2, (PAIR_FAN[1] + h) / 2)
        tracks: list[kbt.Track] = []
        for net, side, prefix in zip(USB, (1.0, -1.0), ("p", "n"), strict=True):
            points = [
                (PAIR_FAN[0], side * PAIR_FAN[1]),
                *([mid] if side > 0 else []),
                (0.0, side * h),
                (5.0 - side * m, side * h),
                (8.0 - side * m, 3.0 + side * h),
                (13.0, 3.0 + side * h),
            ]
            tracks += [
                kipy_track(f"{prefix}{k}", net, a, b, width=PAIR_WIDTH)
                for k, (a, b) in enumerate(itertools.pairwise(points))
            ]
        via = kipy_via("v", USB[0], *mid, diameter=0.3, drill=0.15)
        usb = netclass("USB", PAIR_CLEARANCE)
        board = connect.to(
            CommitBoard(
                selection=[*tracks, via],
                tracks=list(tracks),
                vias=[via],
                netclasses={USB[0]: usb, USB[1]: usb},
            )
        )

        run()

        assert created_vias(board) == []
        assert "v" not in board.deleted
        (line,) = [w for w in log if "Via v" in w]
        assert "a net of a diff pair" in line
        plus = [t for t in created_on(board, BL.BL_F_Cu) if t.net.name == USB[0]]
        assert (nm(mid[0]), nm(mid[1])) in ends(plus)

    @pytest.mark.parametrize("unpaired", ["far", "wide"])
    def test_via_on_a_diff_pair_chain_that_does_not_pair_stays(
        self, connect: Connector, log: list[str], unpaired: str
    ) -> None:
        board = pair_board()
        apart = PAIR_SECOND_TRACK if unpaired == "far" else 0.0
        width = PAIR_WIDTH if unpaired == "far" else PAIR_WIDER
        board.tracks = [
            t
            if t.net.name == "USB_D+"
            else kipy_track(
                t.id.value,
                "USB_D-",
                (t.start.x / 1e6, t.start.y / 1e6 - apart),
                (t.end.x / 1e6, t.end.y / 1e6 - apart),
                width=width,
            )
            for t in board.tracks
        ]
        board.selection = list(board.tracks)
        connect.to(with_via(board))

        run("--dry-run")

        (line,) = [w for w in log if "Via v" in w]
        assert "a net of a diff pair" in line
        assert not any("moving via" in line for line in log)

    def too_tight_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> list[list[Hold | None]]:
        """Make every section the run moved end too tight, so that the run
        holds it and goes on; each time the run asks, its sections' holds."""
        real = pipeline._bent_too_tightly  # pyright: ignore[reportPrivateUsage]
        asked: list[list[Hold | None]] = []

        def too_tight(results: Sequence[PairResult]) -> list[int]:
            asked.append([r.block.hold for r in results])
            return real(
                [
                    r
                    if r.block.held
                    else replace(r, bend=BendCheck(TOO_TIGHT_RADIUS, too_tight=True))
                    for r in results
                ]
            )

        monkeypatch.setattr(pipeline, "_bent_too_tightly", too_tight)
        return asked

    def test_section_left_bent_too_tightly_is_held_and_the_run_goes_on(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
    ) -> None:
        self.too_tight_once(monkeypatch)
        board = connect.to(pair_board())

        run()

        assert not unexpected_warnings(log)
        (holding,) = [line for line in log if "Holding" in line]
        assert holding.startswith("INFO Holding 1 coupled section of ")
        # Whether a net's chain is committed depends on how far repulsion
        # bends its fan-out, some 25 µm, against the chord tolerance; either
        # way the held section, all pins, stays as routed, however its
        # tracks are split.
        copper = {
            net: unary_union(lines).buffer(NM_ROUNDING)
            for net, lines in by_net(board).items()
        }
        for t in pair_tracks():
            if not t.id.value.endswith("1"):
                assert t.id.value not in board.deleted or copper[t.net.name].covers(
                    segment(t)
                )
        (line,) = [w for w in log if "too tight" in w]
        assert line.startswith("DEBUG")
        assert Hold.CROWDING.value in line and "going on" in line

    def test_a_hold_at_the_time_limit_ends_the_run(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        asked = self.too_tight_once(monkeypatch)
        clock = BurstClock(monkeypatch)
        too_tight = pipeline._bent_too_tightly  # pyright: ignore[reportPrivateUsage]
        asked_after: list[int] = []

        def counted(results: Sequence[PairResult]) -> list[int]:
            asked_after.append(clock.bursts)
            return too_tight(results)

        monkeypatch.setattr(pipeline, "_bent_too_tightly", counted)
        # At one spacing: with coarse levels the run converges in the final
        # level's first burst, before its time is up.
        real = at(replace(COARSE, coarse_spacings=()))
        runs: list[RunResult] = []

        def spy(*args: object, **kwargs: object) -> RunResult:
            result = real(*args, **kwargs)
            runs.append(result)
            return result

        monkeypatch.setattr(pipeline, "optimize_chains", spy)
        monkeypatch.setattr(pipeline, "monotonic", clock)
        connect.to(pair_board())

        run("--dry-run", f"--time-limit={LEVEL_BURSTS - 0.5}")

        (result,) = runs
        # Asked again once held, past the limit, it names nothing more.
        assert asked == [[None], [Hold.CROWDING]]
        assert result.termination is Termination.TIME_LIMIT
        # The section was held when the limit had passed at the final
        # spacing, and no burst ran after it.
        assert not result.before_final_spacing
        assert asked_after == [clock.bursts, clock.bursts]
        assert result.pairs[0].block.hold is Hold.CROWDING
        out = capsys.readouterr().out
        assert f"after {result.iterations} iterations" in out

    def test_a_problem_given_up_on_is_logged_at_debug(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        real: Callable[..., RunResult] = pipeline.optimize_chains

        def gives_up(*args: object, **kwargs: object) -> RunResult:
            abandoned = (ABANDONED, MAX_ABNORMAL_BURSTS)
            return replace(real(*args, **kwargs), gave_up=(abandoned,))

        monkeypatch.setattr(pipeline, "optimize_chains", gives_up)
        connect.to(pair_board())

        run("--dry-run")

        (line,) = [w for w in log if "Gave up" in w]
        assert line.startswith("DEBUG") and ABANDONED in line

    def test_dry_run_plot_shows_both_tracks_of_the_pair(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        drawn: list[str] = []

        def render(path: Path, panels: Sequence[plot.Panel]) -> None:
            drawn.extend(p.title for p in panels)

        monkeypatch.setattr(plot, "render", render)
        board = connect.to(pair_board())

        run("--dry-run", f"--plot={tmp_path / 'pair.png'}")

        assert len(drawn) == 2
        assert all("pair with" in title for title in drawn)
        assert board.calls == []


LEVEL_BURSTS = 2
"""The bursts of `pair_board`'s one problem at each level that a time limit
allows, which counts it again at each."""


FOLDED = [("USB_D+", 2.3), ("USB_D-", 2.7), ("USB_D+", 3.4)]
"""Net and x, mm, of a same-net pad over one track of the pair's first
straight that once folded a section 180° in a trial step of the first burst:
https://github.com/mairas/kibends/issues/50. The fold needs the settings it
was found at, `FOLDING`, not the defaults."""

FOLDING = OptimizerSettings(burst_maxiter=100, lbfgs_ftol=1e-15, max_iterations=1)
"""The defaults when the fold was found, for one outer iteration at each
level, as the fold came in the first burst."""


@pytest.mark.parametrize(("net", "x"), FOLDED)
def test_a_pair_pinned_on_a_straight_commits_without_holding_a_section(
    connect: Connector,
    monkeypatch: pytest.MonkeyPatch,
    reports: list[pipeline.RunReport],
    net: str,
    x: float,
) -> None:
    monkeypatch.setattr(pipeline, "optimize_chains", at(FOLDING))
    # Without its fan-out, the pair is coupled from its start.
    tracks = [t for t in pair_tracks() if t.id.value not in ("p1", "n1")]
    side = 1.0 if net == USB[0] else -1.0
    usb = netclass("USB", PAIR_CLEARANCE)
    board = connect.to(
        CommitBoard(
            selection=list(tracks),
            tracks=list(tracks),
            pads=[kipy_pad("pad", net, x + PAD_HALF_SIZE, side * PAIR_HALF_PITCH)],
            netclasses={n: usb for n in USB},
        )
    )

    run()

    # A folded section would leave no finite copper to commit, or be held
    # as bent too tightly.
    assert board.calls == COMMIT_CALLS
    (report,) = reports
    assert report.pairs
    assert all(pair.held == 0 for pair in report.pairs)


ROUND_OFF = 1e-12
"""rad of float round-off in a direction computed from positions."""


def pair_tracks_at(connect: Connector, clearance: float) -> dict[str, list[LineString]]:
    """The tracks committed for `pair_board` with netclass `clearance`."""
    board = pair_board()
    usb = netclass("USB", clearance)
    board.netclasses = {"USB_D+": usb, "USB_D-": usb}
    connect.to(board)
    run()
    return by_net(board)


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param(DEFAULT_SETTINGS, id="default"),
        pytest.param(COARSE, id="coarse"),
    ],
)
def test_pair_keeps_a_netclass_clearance_equal_to_its_gap(
    connect: Connector, monkeypatch: pytest.MonkeyPatch, settings: OptimizerSettings
) -> None:
    monkeypatch.setattr(pipeline, "optimize_chains", at(settings))

    p, n = pair_tracks_at(connect, PAIR_GAP).values()

    gap = unary_union(p).distance(unary_union(n)) - PAIR_WIDTH
    assert gap >= PAIR_GAP - NM_ROUNDING
    gaps = coupled_gaps(p, n)
    assert gaps == pytest.approx((PAIR_GAP, PAIR_GAP), abs=NM_ROUNDING)


@pytest.mark.usefixtures("coarse_optimizer")
def test_a_clearance_equal_to_the_gap_costs_a_pair_no_tracks(
    connect: Connector,
) -> None:
    below = pair_tracks_at(connect, PAIR_CLEARANCE)
    equal = pair_tracks_at(connect, PAIR_GAP)

    for at_gap, below_gap in zip(equal.values(), below.values(), strict=True):
        assert len(at_gap) <= len(below_gap)


@dataclass
class Simplified:
    """One call of `simplify_chains`: its run, sections, tolerance and result."""

    run: RunResult
    sections: Mapping[int, PairBlock]
    tolerance: float
    result: list[FloatArray]

    def tracks(self, i: int) -> tuple[FloatArray, FloatArray]:
        """Section i's tracks as simplified."""
        return self.sections[i].offset(self.result[i])


def spy_simplify(monkeypatch: pytest.MonkeyPatch) -> list[Simplified]:
    calls: list[Simplified] = []
    real = pipeline.simplify_chains

    def spy(
        chains: Sequence[ChainInput],
        run: RunResult,
        tolerance: float,
        *,
        sections: Mapping[int, PairBlock],
    ) -> list[FloatArray]:
        result = real(chains, run, tolerance, sections=sections)
        calls.append(Simplified(run, sections, tolerance, result))
        return result

    monkeypatch.setattr(pipeline, "simplify_chains", spy)
    return calls


def unit(step: FloatArray) -> FloatArray:
    return step / float(np.linalg.norm(step))


@pytest.mark.usefixtures("coarse_optimizer")
def test_simplified_sections_meet_their_fan_outs_where_and_about_as_they_did(
    connect: Connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = spy_simplify(monkeypatch)
    connect.to(pair_board())

    run("--dry-run")

    (call,) = calls
    ((i, block),) = call.sections.items()
    # A merged edge passes through the direction pin, a spacing in from the
    # end along the end's direction, to within float round-off.
    turn = math.asin(INSIDE_TOLERANCE / COARSE.spacing) + ROUND_OFF
    for given, simplified in zip(
        (block.given.a.points, block.given.b.points), call.tracks(i), strict=True
    ):
        np.testing.assert_array_equal(simplified[[0, -1]], given[[0, -1]])
        for line, before in ((simplified, given), (simplified[::-1], given[::-1])):
            cosine = float(unit(line[1] - line[0]) @ unit(before[1] - before[0]))
            assert math.acos(min(cosine, 1.0)) <= turn


SPLIT_SECTIONS = ((0.0, 4.0), (6.0, 11.0))
"""x ranges of the two straight coupled sections of `split_pair_board`."""
SPLIT_DETOUR = 1.2


def split_pair_board() -> CommitBoard:
    """Pair USB_D+/USB_D- fanned out at both ends, coupled along y = 0 in
    two straight sections, split by a detour of each track outward around a
    pad of another net."""
    h = PAIR_HALF_PITCH
    (start, split), (rejoin, end) = SPLIT_SECTIONS
    tracks: list[kbt.Track] = []
    for net, side, prefix in (("USB_D+", 1.0, "p"), ("USB_D-", -1.0, "n")):
        points = [
            (start - 1.0, side * (1.0 + h)),
            (start, side * h),
            (split, side * h),
            (split + 0.5, side * SPLIT_DETOUR),
            (rejoin - 0.5, side * SPLIT_DETOUR),
            (rejoin, side * h),
            (end, side * h),
            (end + 1.0, side * (1.0 + h)),
        ]
        tracks += [
            kipy_track(f"{prefix}{k + 1}", net, a, b, width=PAIR_WIDTH)
            for k, (a, b) in enumerate(itertools.pairwise(points))
        ]
    usb = netclass("USB", PAIR_CLEARANCE)
    return CommitBoard(
        selection=list(tracks),
        tracks=list(tracks),
        pads=[kipy_pad("pad", "GND", (split + rejoin) / 2, 0.0)],
        netclasses={"USB_D+": usb, "USB_D-": usb},
    )


@pytest.mark.usefixtures("coarse_optimizer")
def test_straight_coupled_sections_commit_straight_along_their_length(
    connect: Connector,
) -> None:
    board = connect.to(split_pair_board())

    run()

    for net, lines in by_net(board).items():
        y = PAIR_HALF_PITCH if net == "USB_D+" else -PAIR_HALF_PITCH
        pieces = sorted(
            tuple(round(x, 6) for x, _ in line.coords)
            for line in lines
            if all(abs(ys - y) < NM_ROUNDING for _, ys in line.coords)
        )
        coupled: list[tuple[float, float]] = []
        for start, end in pieces:
            if coupled and coupled[-1][1] == start:
                coupled[-1] = (coupled[-1][0], end)
            else:
                coupled.append((start, end))
        assert coupled == list(SPLIT_SECTIONS)


BENT_PAIR = ((0.0, 0.0), (5.0, 0.0), (10.0, 5.0))
"""Centreline of a pair turning once, so that its tracks differ in length."""


def vertices(points: FloatArray) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in points]


BUS_CENTRE = ((0.0, 0.0), (5.0, 0.0), (8.0, 3.0), (13.0, 3.0))
BUS_NETS = (("USB_D+", "USB_D-"), ("ETH_P", "ETH_N"))
BUS_MARGIN = 1e-4
"""mm beyond clearance between the two pairs of `bus_board`."""


def bus_board(margin: float = BUS_MARGIN) -> CommitBoard:
    """Two pairs side by side along `BUS_CENTRE`, without fan-outs, `margin`
    beyond a netclass clearance equal to their gap."""
    apart = 2 * PAIR_WIDTH + PAIR_GAP + PAIR_GAP + margin
    first = np.array(BUS_CENTRE)
    second, _ = offset_pair(first, 2 * apart, 0.0)
    tracks: list[kbt.Track] = []
    for centre, nets in zip((first, second), BUS_NETS, strict=True):
        pair = offset_pair(centre, PAIR_GAP, PAIR_WIDTH)
        for net, track in zip(nets, pair, strict=True):
            tracks += [
                kipy_track(f"{net}{k}", net, start, end, width=PAIR_WIDTH)
                for k, (start, end) in enumerate(itertools.pairwise(vertices(track)))
            ]
    bus = netclass("BUS", PAIR_GAP)
    return CommitBoard(
        selection=list(tracks),
        tracks=list(tracks),
        netclasses={net: bus for nets in BUS_NETS for net in nets},
    )


@pytest.mark.usefixtures("coarse_optimizer")
@pytest.mark.parametrize("margin", [BUS_MARGIN, 0.02], ids=["at", "beyond"])
def test_two_pairs_at_clearance_both_smooth_and_simplify(
    connect: Connector, log: list[str], margin: float
) -> None:
    board = connect.to(bus_board(margin))

    run()

    lines = {net: by_net(board, nets)[net] for nets in BUS_NETS for net in nets}
    straight = len(BUS_CENTRE) - 1
    assert all(len(tracks) > straight for tracks in lines.values())
    for a, b in BUS_NETS:
        assert len(lines[a]) == len(lines[b])
    assert not any("unsimplified" in line or "inside" in line for line in log)
    usb = unary_union([*lines["USB_D+"], *lines["USB_D-"]])
    eth = unary_union([*lines["ETH_P"], *lines["ETH_N"]])
    assert usb.distance(eth) - PAIR_WIDTH >= PAIR_GAP - NM_ROUNDING


def routed_too_tightly_board() -> CommitBoard:
    """Pair USB_D+/USB_D- turning 90° in a chamfer so short that its
    centreline bends tighter than the inner track allows."""
    turn = (5.0, 0.0)
    centre = np.array(
        [
            (0.0, 0.0),
            turn,
            (turn[0] + SHORT_CHAMFER, SHORT_CHAMFER),
            (turn[0] + SHORT_CHAMFER, 5.0),
        ]
    )
    tracks = [
        kipy_track(f"{net}{k}", net, start, end, width=PAIR_WIDTH)
        for net, track in zip(
            USB, offset_pair(centre, PAIR_GAP, PAIR_WIDTH), strict=True
        )
        for k, (start, end) in enumerate(itertools.pairwise(vertices(track)))
    ]
    usb = netclass("USB", PAIR_CLEARANCE)
    return CommitBoard(
        selection=list(tracks),
        tracks=list(tracks),
        netclasses={"USB_D+": usb, "USB_D-": usb},
    )


SHORT_CHAMFER = 0.14
"""mm along each axis: a bend radius of about 0.24 mm, below the 0.275 mm
limit, with the inner track's chamfer still of positive length."""


@pytest.mark.usefixtures("coarse_optimizer")
def test_a_section_routed_too_tightly_is_held(
    connect: Connector, log: list[str], reports: list[pipeline.RunReport]
) -> None:
    connect.to(routed_too_tightly_board())

    run("--dry-run")

    ((pair,),) = (r.pairs for r in reports)
    assert pair.held == 1
    (line,) = [w for w in log if Hold.ROUTING.value in w]
    assert line.startswith("DEBUG") and "radius of" in line


@pytest.mark.usefixtures("coarse_optimizer")
def test_a_chain_beside_a_pair_at_clearance_lets_both_smooth(
    connect: Connector,
) -> None:
    first = np.array(BUS_CENTRE)
    apart = PAIR_WIDTH + PAIR_GAP / 2 + CLEARANCE + PAIR_WIDTH / 2 + BUS_MARGIN
    side, _ = offset_pair(first, 2 * apart, 0.0)
    tracks = [
        kipy_track(f"{net}{k}", net, start, end, width=PAIR_WIDTH)
        for net, points in (
            *zip(USB, offset_pair(first, PAIR_GAP, PAIR_WIDTH), strict=True),
            ("SIG", side),
        )
        for k, (start, end) in enumerate(itertools.pairwise(vertices(points)))
    ]
    usb = netclass("USB", PAIR_GAP)
    board = connect.to(
        CommitBoard(
            selection=list(tracks),
            tracks=list(tracks),
            netclasses={"USB_D+": usb, "USB_D-": usb},
        )
    )

    run()

    assert all(len(lines) > len(BUS_CENTRE) - 1 for lines in by_net(board).values())


STUB_GAP = 0.138
"""The gap of a pair's 1 mm end stubs, unlike the 0.150 mm between them."""
STUB = 1.0
STUBBED_LENGTH = 10.0
STUB_JOG = 0.1
"""How long, along the pair, each track takes to step between the gaps."""
END_REACH = 2.0
END_SAMPLES = 50
"""mm from each end within which the gap may still follow the stubs':
the stub, the jog and the end edge that takes up the step."""


def stubbed_pair_board() -> CommitBoard:
    """Pair USB_D+/USB_D- along y = 0, at `STUB_GAP` over `STUB` at each end
    and at `PAIR_GAP` between."""
    end, middle = (STUB_GAP + PAIR_WIDTH) / 2, PAIR_HALF_PITCH
    far = STUBBED_LENGTH
    tracks: list[kbt.Track] = []
    for net, side in zip(USB, (1.0, -1.0), strict=True):
        points = [
            (0.0, side * end),
            (STUB, side * end),
            (STUB + STUB_JOG, side * middle),
            (far - STUB - STUB_JOG, side * middle),
            (far - STUB, side * end),
            (far, side * end),
        ]
        tracks += [
            kipy_track(f"{net}{k}", net, a, b, width=PAIR_WIDTH)
            for k, (a, b) in enumerate(itertools.pairwise(points))
        ]
    usb = netclass("USB", PAIR_GAP)
    return CommitBoard(
        selection=list(tracks),
        tracks=list(tracks),
        netclasses={"USB_D+": usb, "USB_D-": usb},
    )


def test_end_gaps_give_way_to_the_pair_s_gap_at_the_ends(
    connect: Connector,
) -> None:
    board = connect.to(stubbed_pair_board())

    run()

    p, n = (unary_union(lines) for lines in by_net(board).values())
    middle = box(END_REACH, -FAR, STUBBED_LENGTH - END_REACH, FAR)
    inner = p.intersection(middle)
    assert not inner.is_empty
    gaps = [
        n.distance(inner.interpolate(d)) - PAIR_WIDTH
        for d in np.linspace(0.0, inner.length, END_SAMPLES)
    ]
    assert gaps == pytest.approx([PAIR_GAP] * len(gaps), abs=NM_ROUNDING)


PARALLEL = 1e-6
"""rad: the most a segment of one track may turn from the other's."""


def corner_board(*centre: tuple[float, float]) -> CommitBoard:
    """Pair USB_D+/USB_D- along `centre`, at clearance below its gap."""
    tracks = [
        kipy_track(f"{net}{k}", net, start, end, width=PAIR_WIDTH)
        for net, track in zip(
            USB, offset_pair(np.array(centre), PAIR_GAP, PAIR_WIDTH), strict=True
        )
        for k, (start, end) in enumerate(itertools.pairwise(vertices(track)))
    ]
    usb = netclass("USB", PAIR_CLEARANCE)
    return CommitBoard(
        selection=list(tracks),
        tracks=list(tracks),
        netclasses={"USB_D+": usb, "USB_D-": usb},
    )


PAIRED_BOARDS: dict[str, Callable[[], CommitBoard]] = {
    "bus": bus_board,
    "pair_board": pair_board,
    "90": partial(corner_board, (0.0, 0.0), (5.0, 0.0), (5.0, 5.0)),
    "135": partial(corner_board, (0.0, 0.0), (5.0, 0.0), (1.5, 3.5)),
}


@pytest.mark.parametrize(
    ("layout", "settings"),
    [
        *(pytest.param(name, COARSE, id=f"{name}-coarse") for name in PAIRED_BOARDS),
        # The bus at the default settings takes about 12 s; the coarse bus
        # and the other layouts at the default settings cover it. Those take
        # 0.6 to 3 s each, slow too.
        *(
            pytest.param(
                name, DEFAULT_SETTINGS, id=f"{name}-default", marks=pytest.mark.slow
            )
            for name in PAIRED_BOARDS
            if name != "bus"
        ),
    ],
)
def test_coupled_tracks_commit_segment_for_segment_in_parallel(
    connect: Connector,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    settings: OptimizerSettings,
) -> None:
    # As KiCad's router expects of a pair: otherwise a later edit of it in
    # KiCad no longer treats it as coupled.
    monkeypatch.setattr(pipeline, "optimize_chains", at(settings))
    calls = spy_simplify(monkeypatch)
    board = connect.to(PAIRED_BOARDS[layout]())

    run()

    (call,) = calls
    created = cast(list[kbt.Track], board.created)
    for i, block in call.sections.items():
        a, b = call.tracks(i)
        assert len(a) == len(b)
        line = call.result[i]
        # An uneven end's edge takes up the difference of its own gap.
        first, last = (
            int(np.hypot(*(block.uneven - pin).T).min(initial=np.inf) <= NM_ROUNDING)
            for pin in (line[1], line[-2])
        )
        for k in range(first, len(a) - 1 - last):
            turn = unit(a[k + 1] - a[k]) @ unit(b[k + 1] - b[k])
            assert math.acos(min(float(turn), 1.0)) <= PARALLEL
        for track, net in ((a, block.given.a.net), (b, block.given.b.net)):
            on_track = [
                t
                for t in created
                if t.net.name == net
                and all(
                    np.hypot(*(track - point).T).min() <= NM_ROUNDING
                    for point in segment(t).coords
                )
            ]
            assert len(on_track) == len(track) - 1


FOLD_KEEPERS = (
    kipy_track("g1", "GND", (3.5, 0.8), (4.5, 0.8)),
    kipy_track("g2", "GND", (8.5, 2.2), (9.5, 2.2)),
)
"""GND tracks between the pair's route and its straight shortcut, which keep
it bent: along a straight centreline no order of its vertices crosses."""


@pytest.mark.usefixtures("coarse_optimizer")
def test_a_pair_whose_tracks_cross_is_committed_for_the_drc_to_report(
    connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    real = pipeline.simplify_chains

    def folded(
        chains: Sequence[ChainInput],
        run: RunResult,
        tolerance: float,
        *,
        sections: Mapping[int, PairBlock],
    ) -> list[FloatArray]:
        result = real(chains, run, tolerance, sections=sections)
        for i, block in sections.items():
            optimised = run.chains[i].polyline
            last = len(optimised) - 1
            # Some order of a few of its vertices where its tracks cross.
            result[i] = next(
                kept
                for j, k in itertools.permutations(range(1, last), 2)
                if LineString(
                    (tracks := block.offset(kept := optimised[[0, j, k, last]]))[0]
                ).intersects(LineString(tracks[1]))
            )
        return result

    monkeypatch.setattr(pipeline, "simplify_chains", folded)
    board = connect.to(pair_board(extra=FOLD_KEEPERS))

    run()

    assert board.calls == COMMIT_CALLS
    assert not any(line.startswith("ERROR") for line in log)


V_REPULSION = "0.5"


def v_board(turn: float) -> CommitBoard:
    """Pair USB_D+/USB_D- turning back by `turn` degrees, with a GND pad
    inside the V (`scenarios.turning_back`)."""
    centre, pad = scenarios.turning_back(turn)
    tracks = [
        kipy_track(f"{net}{k}", net, start, end, width=PAIR_WIDTH)
        for net, track in zip(
            USB, offset_pair(centre, PAIR_GAP, PAIR_WIDTH), strict=True
        )
        for k, (start, end) in enumerate(itertools.pairwise(vertices(track)))
    ]
    usb = netclass("USB", PAIR_GAP)
    return CommitBoard(
        selection=list(tracks),
        tracks=list(tracks),
        pads=[kipy_pad("pad", "GND", *pad)],
        netclasses={"USB_D+": usb, "USB_D-": usb},
    )


def test_a_pair_turning_back_around_a_pad_keeps_clear_of_itself(
    connect: Connector,
    monkeypatch: pytest.MonkeyPatch,
    reports: list[pipeline.RunReport],
) -> None:
    # Simplification on a pair whose legs face each other, end to end, at
    # coarse settings; test_optimize_pairs covers the optimizer on the same
    # scenario.
    monkeypatch.setattr(pipeline, "optimize_chains", at(COARSE))
    board = connect.to(v_board(150.0))

    run(f"--repulsion={V_REPULSION}")

    ((_,),) = (r.pairs for r in reports)
    p, n = (unary_union(lines) for lines in by_net(board).values())
    assert p.distance(n) - PAIR_WIDTH >= PAIR_GAP - NM_ROUNDING


@pytest.mark.parametrize(
    ("turn", "width", "gap", "clearance"),
    [(150.0, 0.2, 0.1, 0.2), (135.0, 0.1, 0.1, 0.3), (150.0, 0.1, 0.1, 0.3)],
)
def test_a_sharp_pair_held_as_routed_commits_nothing(
    connect: Connector,
    log: list[str],
    reports: list[pipeline.RunReport],
    turn: float,
    width: float,
    gap: float,
    clearance: float,
) -> None:
    centre, _ = scenarios.turning_back(turn)
    p, n = offset_pair(centre, gap, width)
    tracks = [
        kipy_track(f"{net}{k}", net, start, end, width=width)
        for net, track in zip(USB, (p, n), strict=True)
        for k, (start, end) in enumerate(itertools.pairwise(vertices(track)))
    ]
    # Same-net copper on P's apex, whose outline crosses P closer to the
    # turn than two pitches, holds the section as routed.
    held_by = kipy_pad("pad", USB[0], float(p[1, 0]), float(p[1, 1]))
    usb = netclass("USB", clearance)
    board = connect.to(
        CommitBoard(
            selection=list(tracks),
            tracks=list(tracks),
            pads=[held_by],
            netclasses={"USB_D+": usb, "USB_D-": usb},
        )
    )

    run()

    ((pair,),) = (r.pairs for r in reports)
    assert (pair.sections, pair.held) == (1, 1)
    assert not any(line.startswith("ERROR") for line in log)
    assert board.calls == []


def committed_route(board: CommitBoard) -> LineString:
    """The created tracks, joined into one route."""
    joined = linemerge([segment(t) for t in cast(list[kbt.Track], board.created)])
    assert isinstance(joined, LineString)
    return joined


@pytest.mark.usefixtures("coarse_optimizer")
class TestPads:
    def test_a_tap_ending_in_a_pad_on_the_trunk_stays_on_the_trunk(
        self, connect: Connector
    ) -> None:
        # The tap's end lies in a pad and its copper on the trunk's: the pad
        # keeps it from joining the trunk, and it is their one connection,
        # so it stays where it is.
        route = [
            kipy_track("trunk", "SIG", (0, 0), (10, 0), width=WIDTH),
            kipy_track("tap", "SIG", (5, 0.2), (5, 3), width=WIDTH),
        ]
        pads = [
            kipy_pad(f"p{k}", "SIG", *at)
            for k, at in enumerate([(0.1, 0), (9.9, 0), (5, 0.4), (5, 2.9)])
        ]
        board = connect.to(
            CommitBoard(selection=list(route), tracks=list(route), pads=pads)
        )

        run()

        merged = linemerge([segment(t) for t in cast(list[kbt.Track], board.created)])
        assert isinstance(merged, MultiLineString)
        tap_end = Point(5, 0.2)
        # The tap still ends where it did, and its copper reaches the trunk's.
        ending = [
            tap_end.equals(Point(line.coords[0]))
            or tap_end.equals(Point(line.coords[-1]))
            for line in merged.geoms
        ]
        assert sorted(ending) == [False, True]
        trunk = merged.geoms[ending.index(False)]
        assert trunk.distance(tap_end) <= WIDTH

    def test_a_route_ending_in_a_pad_off_its_anchor_ends_on_the_anchor(
        self, connect: Connector
    ) -> None:
        # The route's end lies in the pad 50 um off its anchor, and its
        # second corner on the pad's edge: a stub carries it on to the
        # anchor, and the rest is free.
        pad = (-0.05, 0.0)
        edge = pad[0] + PAD_HALF_SIZE
        route = [
            kipy_track("in", "SIG", (0, 0), (edge, 0), width=WIDTH),
            kipy_track("out", "SIG", (edge, 0), (3, 3), width=WIDTH),
        ]
        board = connect.to(
            CommitBoard(
                selection=list(route),
                tracks=list(route),
                pads=[kipy_pad("r1", "SIG", *pad)],
            )
        )

        run()

        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == ["in", "out"]
        joined = committed_route(board)
        assert {joined.coords[0], joined.coords[-1]} == {pad, (3, 3)}
        assert joined.length < math.dist(pad, (edge, 0)) + math.dist((edge, 0), (3, 3))

    @pytest.mark.parametrize("kind", ["pad", "via"])
    def test_a_route_passing_over_an_anchor_straightens_onto_it(
        self, connect: Connector, kind: str
    ) -> None:
        # The corner lies in the pad or the via, off its anchor; the route
        # reaches the anchor by a stub, whose end there holds neither track,
        # so the route straightens as far as staying on the anchor allows.
        anchor = (5.0, 0.9)
        route = [
            kipy_track("a", "SIG", (0, 0), (5, 1), width=WIDTH),
            kipy_track("b", "SIG", (5, 1), (10, 0), width=WIDTH),
        ]
        board = connect.to(anchored_board(route, kind, anchor))

        run()

        assert board.calls == COMMIT_CALLS
        created = created_on(board, BL.BL_F_Cu)
        assert (nm(anchor[0]), nm(anchor[1])) in ends(created)
        copper = unary_union([segment(t) for t in created])
        assert isinstance(copper.buffer(NM_ROUNDING), shapely.Polygon)
        assert all(copper.distance(Point(p)) <= NM_ROUNDING for p in ((0, 0), (10, 0)))
        shortest = math.dist((0, 0), anchor) + math.dist(anchor, (10, 0))
        assert sum(segment(t).length for t in created) <= shortest + REPORTED

    @pytest.mark.parametrize("kind", ["pad", "via"])
    def test_a_track_ending_on_an_anchor_leaves_a_route_over_it_free(
        self, connect: Connector, kind: str
    ) -> None:
        # c ends on the anchor and its copper there overlaps the route's;
        # the route still straightens onto the anchor.
        anchor = (5.0, 0.9)
        route = [
            kipy_track("a", "SIG", (0, 0), (5, 1), width=WIDTH),
            kipy_track("b", "SIG", (5, 1), (10, 0), width=WIDTH),
            kipy_track("c", "SIG", anchor, (5, -3), width=WIDTH),
        ]
        board = connect.to(anchored_board(route, kind, anchor))

        run()

        assert board.calls == COMMIT_CALLS
        created = created_on(board, BL.BL_F_Cu)
        assert (nm(anchor[0]), nm(anchor[1])) in ends(created)
        shortest = (
            math.dist((0, 0), anchor)
            + math.dist(anchor, (10, 0))
            + math.dist(anchor, (5, -3))
        )
        assert sum(segment(t).length for t in created) <= shortest + REPORTED

    def test_a_track_ending_in_its_pad_in_line_with_the_anchor_commits_nothing(
        self, connect: Connector
    ) -> None:
        # The stub goes straight on from the track's end to the anchor, so
        # the route starts clear and straight, and nothing changes.
        track = kipy_track("a", "SIG", (0, 3), (0, 0.15), width=WIDTH)
        board = connect.to(
            CommitBoard(
                selection=[track], tracks=[track], pads=[kipy_pad("p", "SIG", 0, 0)]
            )
        )

        run()

        assert board.calls == []

    @pytest.mark.parametrize("kind", ["pad", "via"])
    def test_an_end_on_an_anchor_commits_exactly_there(
        self, connect: Connector, kind: str
    ) -> None:
        # KiCad drags only the track ends at a pad's anchor or a via's
        # centre along with it; this one lies off the millimetre grid.
        anchor = (4.000_123_457, 3.999_876_543)
        route = [
            kipy_track("a", "SIG", (0, 0), (4, 0), width=WIDTH),
            kipy_track("b", "SIG", (4, 0), anchor, width=WIDTH),
        ]
        board = connect.to(anchored_board(route, kind, anchor))

        run()

        assert board.calls == COMMIT_CALLS
        assert (nm(anchor[0]), nm(anchor[1])) in ends(created_on(board, BL.BL_F_Cu))

    @pytest.mark.parametrize("kind", ["pad", "via"])
    def test_a_route_through_an_anchor_keeps_its_vertex_there(
        self, connect: Connector, kind: str
    ) -> None:
        # The corner before the anchor is smoothed; the anchor stays.
        anchor = (5.000_123_457, 1.000_987_654)
        route = [
            kipy_track("a", "SIG", (0, 0), (3, 0), width=WIDTH),
            kipy_track("b", "SIG", (3, 0), anchor, width=WIDTH),
            kipy_track("c", "SIG", anchor, (10, 0), width=WIDTH),
        ]
        board = connect.to(anchored_board(route, kind, anchor))

        run()

        assert board.calls == COMMIT_CALLS
        assert (nm(anchor[0]), nm(anchor[1])) in ends(created_on(board, BL.BL_F_Cu))
        drawn = 3 + math.dist((3, 0), anchor) + math.dist(anchor, (10, 0))
        assert committed_route(board).length < drawn

    def test_a_junction_at_a_via_s_centre_keeps_every_branch_there(
        self, connect: Connector
    ) -> None:
        centre = (5.000_123_457, 5.000_987_654)
        route = [
            kipy_track("a1", "SIG", (0, 0), (0, 5), width=WIDTH),
            kipy_track("a2", "SIG", (0, 5), centre, width=WIDTH),
            kipy_track("b1", "SIG", (10, 0), (10, 5), width=WIDTH),
            kipy_track("b2", "SIG", (10, 5), centre, width=WIDTH),
            kipy_track("c1", "SIG", (2, 10), (5, 10), width=WIDTH),
            kipy_track("c2", "SIG", (5, 10), centre, width=WIDTH),
        ]
        board = connect.to(anchored_board(route, "via", centre))

        run()

        assert board.calls == COMMIT_CALLS
        at = (nm(centre[0]), nm(centre[1]))
        reaching = [
            t
            for t in created_on(board, BL.BL_F_Cu)
            if at in {(t.start.x, t.start.y), (t.end.x, t.end.y)}
        ]
        assert len(reaching) == 3

    def test_a_collinear_vertex_on_an_anchor_survives_simplification(
        self, connect: Connector
    ) -> None:
        # Merging the straight run would drop the vertex on the pad's anchor.
        anchor = (5.000_123_457, 0.0)
        route = [
            kipy_track("a", "SIG", (0, 0), anchor, width=WIDTH),
            kipy_track("b", "SIG", anchor, (10, 0), width=WIDTH),
            kipy_track("c", "SIG", (10, 0), (10, 5), width=WIDTH),
        ]
        board = connect.to(anchored_board(route, "pad", anchor))

        run()

        assert board.calls == COMMIT_CALLS
        assert (nm(anchor[0]), nm(anchor[1])) in ends(created_on(board, BL.BL_F_Cu))

    def test_a_pair_keeps_its_vertex_on_a_pad_anchor_in_a_straight(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A pad no wider than the track, so that it keeps clear of the other.
        monkeypatch.setattr(conftest, "PAD_HALF_SIZE", PAIR_WIDTH / 2)
        y = 3.0 + PAIR_HALF_PITCH
        anchor = (PADS_AT, y)
        board = pair_board()
        (last,) = [t for t in board.tracks if t.id.value == "p4"]
        start = (last.start.x / NM_PER_MM, last.start.y / NM_PER_MM)
        split = [
            kipy_track("p4", "USB_D+", start, anchor, width=PAIR_WIDTH),
            kipy_track("p5", "USB_D+", anchor, (13.0, y), width=PAIR_WIDTH),
        ]
        board.tracks = [*(t for t in board.tracks if t is not last), *split]
        board.selection = [*(t for t in board.selection if t is not last), *split]
        board.pads = [kipy_pad("pad", "USB_D+", *anchor)]
        connect.to(board)

        run()

        assert board.calls == COMMIT_CALLS
        plus = [t for t in created_on(board, BL.BL_F_Cu) if t.net.name == "USB_D+"]
        assert (nm(anchor[0]), nm(anchor[1])) in ends(plus)
        low, high = coupled_gaps(*by_net(board).values())
        assert PAIR_GAP - GAP_SLACK <= low <= high <= PAIR_GAP + GAP_SLACK


def anchored_board(
    route: Sequence[kbt.Track], kind: str, at: tuple[float, float]
) -> CommitBoard:
    """`route`, selected, with a SIG pad or via anchored `at`."""
    pads = [kipy_pad("p", "SIG", *at)] if kind == "pad" else []
    vias = [kipy_via("v", "SIG", *at)] if kind == "via" else []
    return CommitBoard(selection=list(route), tracks=list(route), pads=pads, vias=vias)


def test_a_rounded_track_hugging_a_via_at_its_clearance_runs(
    connect: Connector, log: list[str]
) -> None:
    # A selected arc round an unselected GND via at exactly their clearance:
    # its chords sit inside the arc, nearer the via by their sagitta, which
    # the run excuses as the arc's (`inside.arc_chords`).
    x, y = VIA
    reach = VIA_DIAMETER / 2 + CLEARANCE + WIDTH / 2
    diagonal = reach / math.sqrt(2)
    arc = kipy_arc(
        "arc",
        "SIG",
        (x + reach, y),
        (x + diagonal, y + diagonal),
        (x, y + reach),
        width=WIDTH,
    )
    board = CommitBoard(
        selection=[arc], tracks=[arc], vias=[kipy_via("g", "GND", x, y)]
    )
    connect.to(board)

    run("--dry-run")

    assert not [line for line in log if line.startswith("ERROR")]


def test_a_via_inside_only_a_zone_s_margin_of_static_copper_moves_out(
    connect: Connector, reports: list[pipeline.RunReport]
) -> None:
    # An unselected OTHER pad on In1 at the netclass spacing from the via's
    # ring, inside the SIG plane's 0.5 mm zone clearance plus margin, which
    # only the optimizer keeps: the run starts, and the via moves away.
    board = moving_via_board()
    x, y = VIA
    pad_y = y + VIA_DIAMETER / 2 + CLEARANCE + PAD_HALF_SIZE
    board.pads = [kipy_pad("p", "OTHER", x, pad_y, layers=(BL.BL_In1_Cu,))]
    plane = kipy_copper_zone(
        "plane", "SIG", kipy_rect(0, 0, 10, 10), [BL.BL_In1_Cu], min_width=0.25
    )
    plane.clearance = nm(0.5)
    board.zones = [plane]
    board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
    connect.to(board)

    run("--dry-run")

    (report,) = reports
    (via,) = report.vias
    h = PAD_HALF_SIZE
    pad = box(x - h, pad_y - h, x + h, pad_y + h)
    assert pad.distance(Point(via.end)) > pad.distance(Point(VIA))


@pytest.mark.parametrize(("spacing", "built"), [(CLEARANCE, 1), (2.0, 0)])
def test_a_zoned_via_s_field_without_zones_is_built_only_when_it_starts_inside(
    connect: Connector, monkeypatch: pytest.MonkeyPatch, spacing: float, built: int
) -> None:
    # The start check judges a via inside its zoned field by the field
    # without zones; one starting clear of it never needs that field.
    board = moving_via_board()
    x, y = VIA
    pad_y = y + VIA_DIAMETER / 2 + spacing + PAD_HALF_SIZE
    board.pads = [kipy_pad("p", "OTHER", x, pad_y, layers=(BL.BL_In1_Cu,))]
    plane = kipy_copper_zone(
        "plane", "SIG", kipy_rect(0, 0, 10, 10), [BL.BL_In1_Cu], min_width=0.25
    )
    plane.clearance = nm(0.5)
    board.zones = [plane]
    board.enabled_layers = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu]
    connect.to(board)
    without_zones: list[object] = []
    real_split = cast(Callable[..., object], pipeline.split_via_obstacles)

    def split_spy(*a: object, **kwargs: object) -> object:
        if not kwargs["zones"]:
            without_zones.append(a)
        return real_split(*a, **kwargs)

    monkeypatch.setattr(pipeline, "split_via_obstacles", split_spy)

    run("--dry-run")

    assert len(without_zones) == built


class TestPanel:
    def test_opens_the_panel(self, monkeypatch: pytest.MonkeyPatch) -> None:
        opened: list[bool] = []

        class Window(types.ModuleType):
            @staticmethod
            def main() -> None:
                opened.append(True)

        monkeypatch.setitem(sys.modules, "kibends.panel.window", Window("window"))

        cli.panel_main([])

        assert opened == [True]

    def test_without_the_gui_extra_says_how_to_install_it(
        self, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        def without_pyside(
            name: str,
            globals: Mapping[str, object] | None = None,
            locals: Mapping[str, object] | None = None,
            fromlist: Sequence[str] = (),
            level: int = 0,
        ) -> types.ModuleType:
            if name == "kibends.panel.window":
                raise ModuleNotFoundError("No module named 'PySide6'", name="PySide6")
            return real_import(name, globals, locals, fromlist, level)

        real_import = builtins.__import__
        monkeypatch.delitem(sys.modules, "kibends.panel.window", raising=False)
        monkeypatch.setattr(builtins, "__import__", without_pyside)

        with pytest.raises(SystemExit) as raised:
            cli.panel_main([])

        # Distinct from a failure (1) and a usage error (2), so that the
        # KiCad plugin's launcher can offer to add the extra.
        assert raised.value.code == cli.GUI_EXTRA_EXIT == 3
        assert [line.rstrip() for line in log if line.startswith("ERROR")] == [
            f"ERROR {cli.GUI_EXTRA_MESSAGE} (No module named 'PySide6')"
        ]

    def test_a_panel_that_fails_to_load_is_a_plain_failure(
        self, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        def broken(
            name: str,
            globals: Mapping[str, object] | None = None,
            locals: Mapping[str, object] | None = None,
            fromlist: Sequence[str] = (),
            level: int = 0,
        ) -> types.ModuleType:
            if name == "kibends.panel.window":
                raise ImportError("libEGL.so.1: cannot open shared object file")
            return real_import(name, globals, locals, fromlist, level)

        real_import = builtins.__import__
        monkeypatch.delitem(sys.modules, "kibends.panel.window", raising=False)
        monkeypatch.setattr(builtins, "__import__", broken)

        with pytest.raises(SystemExit) as raised:
            cli.panel_main([])

        # Reinstalling cannot help, so the launcher must not offer it.
        assert raised.value.code == 1
        assert [line.rstrip() for line in log if line.startswith("ERROR")] == [
            "ERROR The panel could not start: libEGL.so.1: cannot open shared "
            "object file"
        ]

    def test_smooth_never_loads_the_panel(self) -> None:
        code = (
            "import sys, kibends.cli; "
            "sys.exit(any(m.startswith(('PySide6', 'kibends.panel')) "
            "for m in sys.modules))"
        )
        assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0

    def test_takes_verbose(self) -> None:
        assert cli.parse_panel_args(["-v"]).verbose


class TestVersion:
    def test_kibends_prints_its_version(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as raised:
            cli.main(["--version"])

        assert raised.value.code == 0
        assert (
            capsys.readouterr().out
            == f"kibends {importlib.metadata.version('kibends')}\n"
        )

    def test_the_panel_prints_it_without_pyside6(self) -> None:
        code = (
            "import sys\n"
            "sys.modules['PySide6'] = None\n"
            "import kibends.cli\n"
            "try:\n"
            "    kibends.cli.panel_main(['--version'])\n"
            "finally:\n"
            "    loaded = [m for m, v in sys.modules.items() if v is not None]\n"
            "    print(any(m.startswith(('PySide6', 'kibends.panel')) "
            "for m in loaded), file=sys.stderr)\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )

        assert (done.returncode, done.stdout, done.stderr) == (
            0,
            f"kibends {importlib.metadata.version('kibends')}\n",
            "False\n",
        )


def unhop_board(*hops: Hop, tracks: Sequence[kbt.Track] = ()) -> CommitBoard:
    """A board of `hops` and `tracks`, nothing selected, its grid origin at
    GRID_ORIGIN."""
    return off_grid(
        CommitBoard(
            tracks=[*(t for h in hops for t in h.tracks), *tracks],
            vias=[v for h in hops for v in h.vias],
        )
    )


def unhopping(y: float = 5.0) -> Hop:
    """A hop from (5, y) to (10, y) on B.Cu, back to F.Cu."""
    return hop("h", [(5, y), (7, y + 1), (10, y)])


UNHOP_BLOCKER = kipy_track("blocker", "OTHER", (7.5, 3), (7.5, 7))
"""An other-net F.Cu track across where `unhopping()`'s path would land."""


def run_unhop(*args: str) -> None:
    cli.main(["unhop", *args])


def unhop_exit_message(log: list[str], *args: str) -> str:
    """The one error a failing unhop run logs."""
    with pytest.raises(SystemExit) as raised:
        run_unhop(*args)
    assert raised.value.code == 1
    errors = [line for line in log if line.startswith("ERROR")]
    assert len(errors) == 1
    return errors[0]


class TestUnhop:
    def test_removes_a_detour(
        self, connect: Connector, capsys: pytest.CaptureFixture[str], log: list[str]
    ) -> None:
        board = connect.to(unhop_board(unhopping()))

        run_unhop()

        assert capsys.readouterr().out == "Removed 1 detour (2 vias) on 1 net\n"
        assert board.calls.count("push_commit") == 1
        reading, pushing = connect.connections
        assert pushing["timeout_ms"] == pipeline.PUSH_TIMEOUT_MS
        assert reading["client_name"] == pushing["client_name"]
        assert (
            "INFO SIG: moved 2 tracks from B.Cu to F.Cu and deleted the vias at "
            "(4.000, 3.000) and (9.000, 3.000)\n"
        ) in log

    def test_no_detours(
        self, connect: Connector, capsys: pytest.CaptureFixture[str]
    ) -> None:
        board = connect.to(unhop_board(tracks=[UNHOP_BLOCKER]))

        run_unhop()

        assert capsys.readouterr().out == "No detours found\n"
        assert board.calls == []

    def test_a_detour_left_is_counted_and_logged_only_at_debug(
        self, connect: Connector, capsys: pytest.CaptureFixture[str], log: list[str]
    ) -> None:
        board = connect.to(unhop_board(unhopping(), tracks=[UNHOP_BLOCKER]))

        run_unhop()

        assert capsys.readouterr().out == (
            "No detours removed; 1 left (`kibends unhop -v` gives reasons)\n"
        )
        assert board.calls == []
        (line,) = [line for line in log if "SIG" in line]
        assert line.startswith("DEBUG")
        assert "(4.000, 3.000)" in line and "(9.000, 3.000)" in line
        assert line.rstrip().endswith(": clearance")

    def test_a_run_that_removes_one_and_leaves_one_gives_no_hint(
        self, connect: Connector, capsys: pytest.CaptureFixture[str]
    ) -> None:
        clear = hop("g", [(5, 20), (7, 21), (10, 20)])
        board = connect.to(unhop_board(unhopping(), clear, tracks=[UNHOP_BLOCKER]))

        run_unhop()

        assert capsys.readouterr().out == "Removed 1 detour (2 vias) on 1 net\n"
        assert board.calls.count("push_commit") == 1
        reading, pushing = connect.connections
        assert pushing["timeout_ms"] == pipeline.PUSH_TIMEOUT_MS
        assert reading["client_name"] == pushing["client_name"]

    def test_verbose_logs_at_debug(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connect.to(unhop_board())
        levels: list[bool] = []

        def configure_logging(*, verbose: bool) -> None:
            levels.append(verbose)

        monkeypatch.setattr(cli, "configure_logging", configure_logging)

        run_unhop("-v")
        run_unhop()

        assert levels == [True, False]

    def test_takes_no_other_options(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as raised:
            run_unhop("--all")

        assert raised.value.code == 2
        assert "unrecognized arguments: --all" in capsys.readouterr().err

    def test_busy_kicad(self, connect: Connector, log: list[str]) -> None:
        connect.failing(ApiError("busy", code=ApiStatusCode.AS_BUSY))

        assert "KiCad is busy" in unhop_exit_message(log)

    def test_no_board_open(self, connect: Connector, log: list[str]) -> None:
        connect.failing(ApiError("Expected to be able to retrieve at least one board"))

        assert "No board" in unhop_exit_message(log)

    def test_a_selection_without_tracks_or_vias(
        self, connect: Connector, log: list[str]
    ) -> None:
        pad = kipy_pad("pad", "SIG", 0, 0)
        board = connect.to(unhop_board(unhopping()))
        board.pads, board.selection = [pad], [pad]

        message = unhop_exit_message(log)

        assert message.startswith("ERROR Nothing to unhop: ")
        assert board.calls == []

    def test_a_track_changed_before_the_commit(
        self, connect: Connector, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        board = connect.to(unhop_board(unhopping()))
        board.get_items_by_id = lambda ids: []

        message = unhop_exit_message(log)

        assert "changed in KiCad since they were read" in message
        assert "Selected" not in message
        assert board.calls == []

    @pytest.mark.usefixtures("sigint_handler")
    def test_an_interrupt_before_the_commit_ends_it_with_nothing_committed(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        log: list[str],
    ) -> None:
        board = connect.to(unhop_board(unhopping()))
        monkeypatch.setattr(unhop_module, "find", interrupting(1, unhop_module.find))

        assert unhop_exit_message(log) == "ERROR Interrupted: nothing committed\n"
        assert board.calls == []
        assert capfd.readouterr().err == ""

    def test_an_interrupt_during_the_push_may_have_landed(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(unhop_board(unhopping()))
        board.push_error = KeyboardInterrupt()

        message = unhop_exit_message(log)

        assert "Interrupted" in message and "may have landed" in message
        assert "drop_commit" not in board.calls


def run_files(directory: Path) -> list[Path]:
    return sorted(directory.iterdir())


class TestRunLog:
    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_smooth_logs_at_debug_to_its_file_whatever_the_console(
        self, connect: Connector, run_logs: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        connect.to(l_board())
        console = logger.add(sys.stderr, level=cli.log_level(verbose=False))
        try:
            run("--dry-run")
        finally:
            logger.remove(console)

        (path,) = run_files(run_logs)
        assert path.name.endswith("-smooth.log")
        text = path.read_text()
        assert " | DEBUG    | kibends.optimize:_burst_done:" in text
        assert "Dry run: nothing committed" in text
        err = capsys.readouterr().err
        assert "Dry run: nothing committed" in err
        assert "DEBUG" not in err and str(path) not in err

    def test_an_unhop_gets_a_file_of_its_own(
        self, connect: Connector, run_logs: Path
    ) -> None:
        connect.to(unhop_board(unhopping()))

        run_unhop()
        run_unhop()

        paths = run_files(run_logs)
        assert len(paths) == 2
        assert all(p.name.endswith("-unhop.log") for p in paths)
        assert "moved 2 tracks from B.Cu to F.Cu" in paths[0].read_text()

    def test_an_error_names_the_file(
        self,
        connect: Connector,
        run_logs: Path,
        log: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        connect.failing(KiCadConnectionError("Failed to connect"))

        message = exit_message(log)

        (path,) = run_files(run_logs)
        text = path.read_text()
        assert "Traceback (most recent call last)" in text
        assert text.rstrip().endswith("ConnectionError: Failed to connect")
        assert message.startswith("ERROR ")
        assert capsys.readouterr().err == f"{RUN_LOG_MESSAGE.format(path=path)}\n"

    @pytest.mark.parametrize(
        "error",
        [
            ApiError("busy", code=ApiStatusCode.AS_BUSY),
            SelectionError("selection has no tracks or vias"),
        ],
        ids=lambda e: type(e).__name__,
    )
    def test_guidance_names_no_file(
        self,
        error: Exception,
        connect: Connector,
        run_logs: Path,
        log: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        connect.failing(error)

        exit_message(log)

        assert len(run_files(run_logs)) == 1
        assert capsys.readouterr().err == ""

    @pytest.mark.usefixtures("sigint_handler")
    def test_an_interrupt_names_no_file(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        run_logs: Path,
        log: list[str],
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        connect.to(unhop_board(unhopping()))
        monkeypatch.setattr(unhop_module, "find", interrupting(2, unhop_module.find))

        unhop_exit_message(log)

        assert len(run_files(run_logs)) == 1
        assert capfd.readouterr().err == ""

    def test_an_unexpected_failure_names_the_file_after_its_traceback(
        self,
        connect: Connector,
        run_logs: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        connect.failing(RuntimeError("odd board"))

        with pytest.raises(SystemExit) as raised:
            run_unhop()

        assert raised.value.code == 1
        (path,) = run_files(run_logs)
        assert path.read_text().rstrip().endswith("RuntimeError: odd board")
        traceback, named = capsys.readouterr().err.rstrip("\n").rsplit("\n", 1)
        assert traceback.startswith("Traceback (most recent call last)")
        assert traceback.endswith("RuntimeError: odd board")
        assert named == RUN_LOG_MESSAGE.format(path=path)

    def test_an_interrupt_while_opening_the_log_commits_nothing(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        run_logs: Path,
        log: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        board = connect.to(l_board())

        def interrupted(_directory: Path) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(run_log, "_prune", interrupted)

        assert exit_message(log) == "ERROR Interrupted: nothing committed\n"
        assert "push_commit" not in board.calls
        assert not run_logs.exists() or not run_files(run_logs)
        assert capsys.readouterr().err == ""

    def test_a_log_that_cannot_be_written_warns_and_the_run_goes_on(
        self,
        connect: Connector,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        log: list[str],
    ) -> None:
        connect.to(unhop_board(unhopping()))
        blocker = tmp_path / "file"
        blocker.write_text("")
        monkeypatch.setattr(run_log, "log_directory", lambda: blocker / "logs")

        run_unhop()

        assert capsys.readouterr().out == "Removed 1 detour (2 vias) on 1 net\n"
        about_the_log = [line for line in log if "run's log" in line]
        assert len(about_the_log) == 1
        assert about_the_log[0].startswith("WARNING Cannot write the run's log")


def part_board(
    *,
    locked: bool = False,
    angle: float = 0.0,
    end: Point2 = (10.0, 0.0),
    bent: bool = False,
    drilled: bool = False,
    rotate: str | None = None,
    push_error: BaseException | None = None,
) -> CommitBoard:
    """A part, its pads of nets A and B 1 mm below a straight route from
    (0, 0) to `end` that runs through them, or `bent` through BEND on its
    way to the part, selected with its tracks. A `drilled` part's pads are
    plated through-hole pads of DRILL, and the track of B runs on B.Cu.
    With `rotate`, the part has a `Kibends.Rotate` field giving it."""
    fp = kipy_footprint(
        "R1",
        "R1",
        items=[
            *(
                kipy_pad(
                    f"R1-{n}",
                    net,
                    x,
                    1.0,
                    number=str(n),
                    angle=angle,
                    layers=(BL.BL_F_Cu, BL.BL_B_Cu) if drilled else (BL.BL_F_Cu,),
                    pad_type=PadType.PT_PTH if drilled else PadType.PT_SMD,
                    drill=DRILL if drilled else 0.0,
                )
                for n, (net, x) in enumerate((("A", 4.2), ("B", 5.8)), start=1)
            ),
            *([] if rotate is None else [rotate_field(rotate)]),
        ],
        position=(5.0, 1.0),
        angle=angle,
        locked=locked,
    )
    a = [(0.0, 0.0), *([BEND] if bent else []), (4.2, 1.0)]
    tracks = [
        *(
            kipy_track(f"a{i}", "A", start, to, width=WIDTH)
            for i, (start, to) in enumerate(itertools.pairwise(a))
        ),
        kipy_track(
            "b",
            "B",
            (5.8, 1.0),
            end,
            width=WIDTH,
            layer=BL.BL_B_Cu if drilled else BL.BL_F_Cu,
        ),
    ]
    return CommitBoard(
        selection=[*tracks, fp],
        tracks=list(tracks),
        footprints=[fp],
        push_error=push_error,
    )


DRILL = 0.3
"""mm, the drill of a drilled `part_board`'s pads."""
SLANTED = (10.0, -3.0)
"""An end of `part_board`'s route that rotates the part."""
BEND = (2.0, 2.5)
"""Where a bent `part_board` route bends."""


def lone_part() -> kbt.FootprintInstance:
    """R2, a part of one pad of net C, far from `part_board`'s copper."""
    return kipy_footprint(
        "R2", "R2", items=[kipy_pad("R2-1", "C", 5.0, 20.0)], position=(5.0, 20.0)
    )


def pads_of(footprint: FootprintProto) -> dict[str, kbt.Pad]:
    """`footprint`'s pads by id."""
    return {
        p.id.value: p for p in kbt.FootprintInstance(proto=footprint).definition.pads
    }


def track_ends(board: CommitBoard) -> list[tuple[int, int]]:
    """The ends of every track `board` created."""
    return [
        (v.x, v.y)
        for t in cast(list[kbt.Track], board.created)
        for v in (t.start, t.end)
    ]


def at_origin(footprint: FootprintProto) -> None:
    footprint.position.x_nm = 0


def committed(board: CommitBoard) -> CommitBoard:
    """A board holding what `board`'s run committed, its new tracks and
    moved footprints selected, as a rerun reads it."""
    tracks = cast(list[kbt.Track | kbt.ArcTrack], board.created)
    return CommitBoard(
        selection=[*tracks, *board.footprints],
        tracks=list(tracks),
        footprints=list(board.footprints),
    )


def yarded_part(ref: str, nets: tuple[str, str], y: float) -> kbt.FootprintInstance:
    """A part like `part_board`'s, its pads at height `y`, with a courtyard
    0.25 mm beyond them."""
    h = PAD_HALF_SIZE + 0.25
    return kipy_footprint(
        ref,
        ref,
        items=[
            kipy_pad(f"{ref}-1", nets[0], 4.2, y, number="1"),
            kipy_pad(f"{ref}-2", nets[1], 5.8, y, number="2"),
            kipy_rectangle(
                (4.2 - h, y - h), (5.8 + h, y + h), layer=BL.BL_F_CrtYd, shape_id=ref
            ),
        ],
        position=(5.0, y),
    )


YARDS_APART = 0.9
"""mm between the routes of `courtyard_board`: the parts' pads lined up on
them keep their clearance, and their courtyards overlap."""


def courtyard_board() -> CommitBoard:
    """Two parts with courtyards, each 1 mm off its straight route, R1's at
    y = 0 below it and R2's at y = YARDS_APART above it, selected with
    their tracks."""
    first = yarded_part("R1", ("A", "B"), -1.0)
    second = yarded_part("R2", ("C", "D"), YARDS_APART + 1.0)
    tracks = [
        kipy_track("a", "A", (0.0, 0.0), (4.2, -1.0), width=WIDTH),
        kipy_track("b", "B", (5.8, -1.0), (10.0, 0.0), width=WIDTH),
        kipy_track("c", "C", (0.0, YARDS_APART), (4.2, YARDS_APART + 1), width=WIDTH),
        kipy_track("d", "D", (5.8, YARDS_APART + 1), (10.0, YARDS_APART), width=WIDTH),
    ]
    return CommitBoard(
        selection=[*tracks, first, second],
        tracks=list(tracks),
        footprints=[first, second],
    )


FOOTPRINT_LINE = re.compile(
    r"INFO Footprint R1 moved by \((-?\d+\.\d{3}), (-?\d+\.\d{3})\) mm to "
    r"\((-?\d+\.\d{3}), (-?\d+\.\d{3})\), at (-?[\d.]+)°"
)


ONE_FIXED = "INFO 1 footprint stays fixed (-v names it and why)\n"
R1_LOCKED = "DEBUG Footprint R1 stays fixed: it is locked\n"


class TestMoveFootprints:
    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_dry_run_reports_the_moved_part_and_commits_nothing(
        self, connect: Connector, reports: list[pipeline.RunReport], log: list[str]
    ) -> None:
        board = connect.to(off_grid(part_board()))

        run("--dry-run", "--move-footprints")

        assert board.calls == []
        (report,) = reports
        (moved,) = report.footprints
        (line,) = [m for line in log if (m := FOOTPRINT_LINE.match(line))]
        dx, dy, x, y, angle = (float(v) for v in line.groups())
        assert (dx, dy) == pytest.approx(
            (moved.end[0] - 5.0, moved.end[1] - 1.0), abs=REPORTED
        )
        assert (x, y) == pytest.approx(
            (moved.end[0] - GRID_ORIGIN[0], moved.end[1] - GRID_ORIGIN[1]),
            abs=REPORTED,
        )
        assert dy < -0.3
        assert angle == pytest.approx(moved.angle, abs=REPORTED)
        assert "INFO Dry run: nothing committed" in "".join(log)

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_held_from_rotating_the_part_keeps_its_angle(
        self, connect: Connector, reports: list[pipeline.RunReport], log: list[str]
    ) -> None:
        connect.to(part_board(angle=90.0))

        run("--dry-run", "--move-footprints", "--no-rotate-footprints")

        (report,) = reports
        (moved,) = report.footprints
        assert (moved.rotation, moved.angle) == (0.0, 90.0)
        (line,) = [m for line in log if (m := FOOTPRINT_LINE.match(line))]
        assert line.group(5) == "90"
        assert line.string.endswith("°, without rotating\n")

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_part_its_field_holds_moves_without_rotating(
        self, connect: Connector, reports: list[pipeline.RunReport], log: list[str]
    ) -> None:
        connect.to(part_board(angle=90.0, end=SLANTED, rotate="false"))

        run("--dry-run", "--move-footprints")

        (moved,) = reports[0].footprints
        assert moved.moved
        assert (moved.rotation, moved.angle) == (0.0, 90.0)
        (line,) = [m for line in log if (m := FOOTPRINT_LINE.match(line))]
        assert line.string.endswith(", at 90°, without rotating\n")

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_field_of_another_value_rotates_the_part_and_is_named_once(
        self, connect: Connector, reports: list[pipeline.RunReport], log: list[str]
    ) -> None:
        connect.to(part_board(end=SLANTED, rotate="no"))

        run("--dry-run", "--move-footprints")

        (moved,) = reports[0].footprints
        assert moved.rotation != 0
        assert [m for m in log if "Kibends.Rotate" in m] == [
            "WARNING Footprint R1 gives Kibends.Rotate as 'no', which is not "
            "true or false; it is ignored\n"
        ]
        (line,) = [m for line in log if (m := FOOTPRINT_LINE.match(line))]
        assert "without rotating" not in line.string

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_field_of_true_cannot_rotate_a_part_the_switch_holds(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        connect.to(part_board(angle=90.0, end=SLANTED, rotate="true"))

        run("--dry-run", "--move-footprints", "--no-rotate-footprints")

        (moved,) = reports[0].footprints
        assert moved.moved
        assert (moved.rotation, moved.angle) == (0.0, 90.0)

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_the_settings_file_moves_the_part_and_holds_its_angle_without_flags(
        self, connect: Connector, tmp_path: Path, reports: list[pipeline.RunReport]
    ) -> None:
        board = connect.to(part_board(angle=90.0))
        board.project_path = str(tmp_path)
        (tmp_path / SETTINGS_FILE).write_text(
            "move_footprints = true\nrotate_footprints = false\n"
        )

        run("--dry-run")

        (report,) = reports
        (moved,) = report.footprints
        assert moved.moved
        assert (moved.rotation, moved.angle) == (0.0, 90.0)

    def test_the_old_turn_switch_is_refused(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit):
            cli.parse_args(["smooth", "--move-footprints", "--no-turn-footprints"])

        assert "unrecognized arguments: --no-turn-footprints" in capsys.readouterr().err

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_locked_part_is_counted_and_its_reason_logged_at_debug(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(part_board(locked=True))

        run("--dry-run", "--move-footprints")

        assert board.calls == []
        assert ONE_FIXED in log
        assert R1_LOCKED in log
        assert not any(line.startswith("INFO Footprint R1") for line in log)
        assert not any(FOOTPRINT_LINE.match(line) for line in log)

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_two_fixed_parts_get_one_count_line_and_a_debug_line_each(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = part_board(locked=True)
        second = kipy_footprint(
            "R2",
            "R2",
            items=[kipy_pad("R2-1", "C", 5.0, 20.0)],
            position=(5.0, 20.0),
            locked=True,
        )
        board.footprints.append(second)
        board.selection.append(second)
        connect.to(board)

        run("--dry-run", "--move-footprints")

        assert [line for line in log if "fixed" in line] == [
            R1_LOCKED,
            "DEBUG Footprint R2 stays fixed: it is locked\n",
            "INFO 2 footprints stay fixed (-v names each and why)\n",
        ]

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_no_count_line_when_every_part_may_move(
        self, connect: Connector, reports: list[pipeline.RunReport], log: list[str]
    ) -> None:
        connect.to(part_board())

        run("--dry-run", "--move-footprints")

        (report,) = reports
        assert report.fixed_footprints == ()
        assert not [line for line in log if "fixed" in line]
        assert any(FOOTPRINT_LINE.match(line) for line in log)

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_run_commits_the_moved_and_rotated_part_with_its_tracks(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = connect.to(part_board(end=SLANTED))

        run("--move-footprints")

        assert board.calls == [
            "begin_commit",
            "delete",
            "create",
            "update",
            "push_commit",
            "select",
        ]
        (moved,) = reports[0].footprints
        assert moved.rotation != 0
        (sent,) = board.updated
        assert sent.id.value == "R1"
        assert sent.orientation.value_degrees == moved.angle
        pads = pads_of(sent)
        assert list(pads) == ["R1-1", "R1-2"]
        ends = track_ends(board)
        for pad in pads.values():
            assert (pad.position.x, pad.position.y) in ends
            assert pad.padstack.angle.degrees == moved.rotation

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_run_commits_a_moved_through_hole_part_with_its_holes(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = connect.to(part_board(end=SLANTED, drilled=True))

        run("--move-footprints")

        (moved,) = reports[0].footprints
        assert moved.moved
        (sent,) = board.updated
        pads = pads_of(sent)
        assert {p.padstack.drill.diameter.x for p in pads.values()} == {nm(DRILL)}
        ends = track_ends(board)
        for pad in pads.values():
            assert (pad.position.x, pad.position.y) in ends
        b_tracks = [
            t for t in cast(list[kbt.Track], board.created) if t.layer == BL.BL_B_Cu
        ]
        assert b_tracks
        assert {t.net.name for t in b_tracks} == {"B"}

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_held_from_rotating_the_part_commits_it_translated(
        self, connect: Connector
    ) -> None:
        board = connect.to(part_board(angle=90.0, end=SLANTED))

        run("--move-footprints", "--no-rotate-footprints")

        (sent,) = board.updated
        assert sent.orientation.value_degrees == 90.0
        pads = pads_of(sent)
        assert {p.padstack.angle.degrees for p in pads.values()} == {90.0}
        dx = pads["R1-2"].position.x - pads["R1-1"].position.x
        dy = pads["R1-2"].position.y - pads["R1-1"].position.y
        assert (dx, dy) == (nm(1.6), 0)
        assert (sent.position.x_nm, sent.position.y_nm) != (nm(5.0), nm(1.0))

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_locked_part_stays_out_of_the_commit(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(part_board(locked=True, bent=True))

        run("--move-footprints")

        assert ONE_FIXED in log
        assert R1_LOCKED in log
        assert "push_commit" in board.calls
        assert board.updated == []
        assert (nm(4.2), nm(1.0)) in track_ends(board)

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_part_that_does_not_move_stays_out_of_the_commit(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = part_board()
        lone = lone_part()
        board.selection.append(lone)
        board.footprints.append(lone)
        connect.to(board)

        run("--move-footprints")

        assert [(f.reference, f.moved) for f in reports[0].footprints] == [
            ("R1", True),
            ("R2", False),
        ]
        assert [f.id.value for f in board.updated] == ["R1"]

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_selects_the_moved_part_with_the_new_tracks(
        self, connect: Connector
    ) -> None:
        board = connect.to(part_board())

        run("--move-footprints")

        assert board.selected_ids() == [*board.assigned_ids, "R1"]

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_rerun_on_the_result_moves_nothing_and_refuses_nothing(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        first = connect.to(part_board(end=SLANTED))
        run("--move-footprints")
        connect.to(committed(first))

        run("--move-footprints")

        _, again = reports
        (moved,) = again.footprints
        assert moved.end == pytest.approx(moved.start, abs=REPORTED)
        assert abs(moved.rotation) <= 0.1
        assert [c.after.length for c in again.chains] == pytest.approx(
            [c.before.length for c in again.chains], abs=REPORTED
        )

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_without_the_switch_the_commit_is_as_without_the_part(
        self, connect: Connector
    ) -> None:
        with_part = connect.to(part_board(bent=True))
        run()
        without = part_board(bent=True)
        without.selection = without.selection[:-1]
        connect.to(without)

        run()

        assert with_part.calls == without.calls == COMMIT_CALLS
        assert with_part.updated == []
        assert [t.proto for t in with_part.created] == [
            t.proto for t in without.created
        ]

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_lost_push_may_have_landed(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(part_board(push_error=KiCadConnectionError("timed out")))

        message = exit_message(log, "--move-footprints")

        assert "may have landed" in message
        assert "update" in board.calls
        assert "drop_commit" not in board.calls

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_part_kicad_places_otherwise_drops_the_commit(
        self, connect: Connector, log: list[str]
    ) -> None:
        board = connect.to(part_board())
        board.answer_update_with = at_origin

        message = exit_message(log, "--move-footprints")

        assert "KiCad placed R1 other than sent" in message
        assert board.calls[-1] == "drop_commit"

    @pytest.mark.usefixtures("coarse_optimizer", "sigint_handler")
    def test_an_interrupt_while_optimizing_commits_the_part_where_it_got(
        self,
        connect: Connector,
        monkeypatch: pytest.MonkeyPatch,
        reports: list[pipeline.RunReport],
    ) -> None:
        board = connect.to(part_board(end=SLANTED))
        answers = signal_in_a_burst(monkeypatch)

        run("--move-footprints")

        assert answers[SIGNAL_AT - 1 : SIGNAL_AT + 1] == [False, True]
        (report,) = reports
        assert report.termination is Termination.STOPPED
        assert report.committed
        (moved,) = report.footprints
        assert moved.moved
        (sent,) = board.updated
        assert (sent.position.x_nm, sent.position.y_nm) == (
            nm(moved.end[0]),
            nm(moved.end[1]),
        )

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_two_parts_pulled_together_commit_with_courtyards_apart(
        self, connect: Connector
    ) -> None:
        board = connect.to(courtyard_board())

        # Without repulsion only the courtyards hold the parts off their
        # routes.
        run("--move-footprints", "--repulsion", "0")

        assert sorted(f.id.value for f in board.updated) == ["R1", "R2"]
        after = committed(board)
        first, second = BoardSnapshot.read(
            cast(kipy.board.Board, after), ["F.Cu"], selected_footprints=board.updated
        ).courtyards
        assert not first.outline.intersects(second.outline)
        # Lined up on their routes they would overlap: they rest pressed.
        assert first.outline.distance(second.outline) < COURTYARD_GAP + PRESSED

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_whole_board_run_moves_every_part(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = courtyard_board()
        board.selection = []
        connect.to(board)

        run("--all", "--move-footprints")

        (report,) = reports
        assert report.scope.kind is pipeline.ScopeKind.BOARD
        assert [(f.reference, f.moved) for f in report.footprints] == [
            ("R1", True),
            ("R2", True),
        ]
        assert sorted(f.id.value for f in board.updated) == ["R1", "R2"]
        assert "select" not in board.calls

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_whole_board_run_without_the_switch_moves_no_part(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = courtyard_board()
        board.selection = []
        connect.to(board)

        run("--all")

        (report,) = reports
        assert (report.footprints, report.fixed_footprints) == ((), ())
        assert "push_commit" in board.calls
        assert board.updated == []

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_locked_part_stays_fixed_in_a_whole_board_run(
        self,
        connect: Connector,
        reports: list[pipeline.RunReport],
        log: list[str],
    ) -> None:
        board = part_board(locked=True, bent=True)
        board.footprints.append(lone_part())
        board.selection = []
        connect.to(board)

        run("--all", "--move-footprints")

        (report,) = reports
        assert [f.reference for f in report.footprints] == ["R2"]
        assert report.fixed_footprints == (
            pipeline.FixedFootprintReport("R1", "it is locked"),
        )
        assert ONE_FIXED in log
        assert R1_LOCKED in log
        assert board.updated == []
        assert (nm(4.2), nm(1.0)) in track_ends(board)

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_part_holding_a_child_kipy_cannot_read_stays_fixed_in_a_whole_board_run(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = part_board(bent=True)
        board.unreadable_children = {"R1": [UNKNOWN_TYPE]}
        board.selection = []
        connect.to(board)

        run("--all", "--move-footprints")

        (report,) = reports
        assert report.fixed_footprints == (
            pipeline.FixedFootprintReport(
                "R1", "it holds a child of type Unknown, which kibends cannot move"
            ),
        )
        assert board.updated == []

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_grouped_part_stays_fixed_in_a_whole_board_run(
        self, connect: Connector, reports: list[pipeline.RunReport]
    ) -> None:
        board = part_board(bent=True)
        (fp,) = board.footprints
        board.groups = [kipy_group("g", [fp])]
        board.selection = []
        connect.to(board)

        run("--all", "--move-footprints")

        (report,) = reports
        assert report.footprints == ()
        assert report.fixed_footprints == (
            pipeline.FixedFootprintReport("R1", "it is in a group"),
        )
        assert board.updated == []

    @pytest.mark.usefixtures("coarse_optimizer")
    def test_a_part_a_grouped_track_ends_on_stays_fixed_in_a_whole_board_run(
        self,
        connect: Connector,
        reports: list[pipeline.RunReport],
        log: list[str],
    ) -> None:
        board = part_board(bent=True)
        (b,) = [t for t in board.tracks if t.id.value == "b"]
        board.groups = [kipy_group("g", [b])]
        board.selection = []
        connect.to(board)

        run("--all", "--move-footprints")

        (report,) = reports
        reason = "a track of a group ends on pad R1:2"
        assert report.fixed_footprints == (pipeline.FixedFootprintReport("R1", reason),)
        assert any(f"Footprint R1 stays fixed: {reason}\n" in line for line in log)
        assert board.updated == []

    def test_help_marks_both_switches_experimental(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit):
            run("--help")

        text = " ".join(capsys.readouterr().out.split())
        for flag in ("--no-move-footprints", "--no-rotate-footprints"):
            (after,) = re.findall(rf"{flag}\s+(.*?)(?= --|$)", text)
            assert after.startswith("Experimental:")
        assert "keeping its courtyard apart" in text
