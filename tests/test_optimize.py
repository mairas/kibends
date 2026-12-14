"""Single chains through `optimize.optimize`: shapes, clearance, the
refusal of copper that starts inside it and stop rules, on the scenarios
of `tests/scenarios.py`."""

import json
import math
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple, NoReturn, cast

import numpy as np
import pytest
import scenarios
import shapely
from conftest import (
    REPORTED,
    STRAIGHT_TOLERANCE,
    SUM_ORDER_ROUNDING,
    BurstClock,
    clearances,
    off_straight,
    refused,
    total_energy,
    violations,
)
from distance_fields import (
    Box,
    Disc,
    FloatArray,
    FreeSpace,
    MisleadingWalls,
    ReachIgnored,
    Union,
)
from loguru import logger
from scenarios import PARAMS, Scenario, chain, path
from shapely import wkt

import kibends.optimize as optimize_module
from kibends.bursts import (
    DEFAULT_CHORD_TOLERANCE,
    INSIDE_TOLERANCE,
    Burst,
    Check,
    Objective,
    OptimizerSettings,
    Stop,
)
from kibends.energy import ObstacleField
from kibends.neighbours import ChainInput
from kibends.obstacles import ChainCentreline, Obstacle, Obstacles
from kibends.optimize import Progress, StoppedInSetupError, optimize, optimize_chains
from kibends.polylines import measure, resample
from kibends.results import OptimizeResult, RunResult, Termination
from kibends.via_moves import MovingVias

SETTINGS = OptimizerSettings()
# For long runs: about 20x faster than the defaults and, on the detour and
# stall scenarios, still converging within 1 µm of the default result's length.
COARSE = replace(SETTINGS, spacing=0.3, settled_change=0.003, burst_maxiter=30)


def run(scenario: Scenario, settings: OptimizerSettings = SETTINGS) -> OptimizeResult:
    return optimize(
        scenario.polyline, scenario.fixed, scenario.field, scenario.params, settings
    )


def all_edges_clear(points: FloatArray, field: ObstacleField) -> bool:
    return bool(field.segments_clear(points[:-1], points[1:]).all())


def y_at(points: FloatArray, x: float) -> float:
    """y where the polyline crosses the vertical line at x (x increasing)."""
    return float(np.interp(x, points[:, 0], points[:, 1]))


# Faster than the defaults, for a result that need only be straight.
L_PATH_SETTINGS = replace(
    SETTINGS, spacing=0.2, settled_change=0.002, burst_maxiter=100
)


def test_l_path_in_free_space_becomes_straight() -> None:
    polyline, fixed = chain((0.0, 0.0), (10.0, 0.0), (10.0, 10.0))

    result = optimize(polyline, fixed, FreeSpace(), PARAMS, L_PATH_SETTINGS)

    assert result.termination is Termination.CONVERGED
    assert np.array_equal(result.polyline[[0, -1]], polyline[[0, -1]])
    assert off_straight(result.polyline) < STRAIGHT_TOLERANCE
    assert result.after.length == pytest.approx(np.hypot(10.0, 10.0), abs=REPORTED)
    assert result.before.length == pytest.approx(20.0)


# Resolves the 0.35 mm corner radius to within 5%, several times faster than
# the defaults.
WRAP_SETTINGS = replace(SETTINGS, spacing=0.2, settled_change=0.0025, burst_maxiter=100)
BEND_RESOLUTION = 0.05
"""Relative error within which WRAP_SETTINGS resolve the corner's radius."""
COLLAPSED = 1e-3
"""mm below which an edge of a result joins two free vertices that met, a
direction of round-off that reads as a sharp bend."""


def without_collapsed(polyline: FloatArray) -> FloatArray:
    """`polyline` without the second vertex of each edge shorter than
    COLLAPSED."""
    edges = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    return polyline[np.concatenate(([True], edges >= COLLAPSED))]


RERUN_DRIFT = DEFAULT_CHORD_TOLERANCE
"""mm a rerun on converged output may move it: no more than simplification
may move the committed tracks anyway."""
RERUN_LENGTH_SLACK = DEFAULT_CHORD_TOLERANCE / 10
"""mm a rerun may lengthen converged output by: far below what shows."""


@pytest.fixture(scope="module")
def wrapped() -> OptimizeResult:
    return run(scenarios.wrap(), WRAP_SETTINGS)


class TestWrap:
    def test_converges(self, wrapped: OptimizeResult) -> None:
        assert wrapped.termination is Termination.CONVERGED

    def test_every_edge_stays_outside_the_inflated_box(
        self, wrapped: OptimizeResult
    ) -> None:
        assert all_edges_clear(wrapped.polyline, scenarios.WRAP_BOX)
        assert clearances(wrapped.polyline, scenarios.WRAP_BOX).min() >= 0.0

    def test_wraps_the_box_and_is_shorter(self, wrapped: OptimizeResult) -> None:
        corner = np.array([8.5, 1.5])
        distance, _ = scenarios.WRAP_BOX.signed_distance(wrapped.polyline)
        # Sampled along the edges: at this spacing no vertex need sit in the
        # corner, but the track between them still hugs it.
        assert clearances(wrapped.polyline, scenarios.WRAP_BOX).min() < PARAMS.standoff
        nearest = wrapped.polyline[np.argmin(distance)]
        assert np.linalg.norm(nearest - corner) < 1.0
        assert wrapped.after.length < wrapped.before.length

    def test_bends_at_the_corner_s_radius(self, wrapped: OptimizeResult) -> None:
        bends = measure(without_collapsed(wrapped.polyline), WRAP_SETTINGS.spacing)
        assert bends.tightest_bend_radius == pytest.approx(
            scenarios.ENVELOPE, rel=BEND_RESOLUTION
        )

    def test_rerun_on_own_output_is_near_no_op(self) -> None:
        wrapped = run(scenarios.wrap(), SETTINGS)
        again = optimize(
            wrapped.polyline,
            wrapped.fixed,
            scenarios.WRAP_BOX,
            scenarios.wrap().params,
            SETTINGS,
        )

        assert again.termination is Termination.CONVERGED
        moved = shapely.LineString(again.polyline).hausdorff_distance(
            shapely.LineString(wrapped.polyline)
        )
        assert moved < RERUN_DRIFT
        assert again.after.length <= wrapped.after.length + RERUN_LENGTH_SLACK


CENTRED = 0.05
"""mm off the channel's midline within which a track is centred: a seventh
of the clearance envelope."""


class TestChannel:
    def test_repulsion_centres_the_track(self) -> None:
        scenario = scenarios.channel(repulsion=1.0)

        result = run(scenario, COARSE)

        assert result.termination is Termination.CONVERGED
        middle = result.polyline[
            (result.polyline[:, 0] > 7.0) & (result.polyline[:, 0] < 13.0)
        ]
        assert np.abs(middle[:, 1]).max() < CENTRED
        assert (
            clearances(result.polyline, scenario.field).mean()
            > clearances(scenario.polyline, scenario.field).mean()
        )

    def test_without_repulsion_length_keeps_it_straight(self) -> None:
        scenario = scenarios.channel(repulsion=0.0)

        result = run(scenario)

        assert result.termination is Termination.NOTHING_TO_DO
        assert np.array_equal(result.polyline, scenario.polyline)


def test_path_left_of_disc_stays_left() -> None:
    result = run(scenarios.topology(), COARSE)

    assert result.termination is Termination.CONVERGED
    assert all_edges_clear(result.polyline, scenarios.TOPOLOGY_DISC)
    assert y_at(result.polyline, 0.0) > scenarios.TOPOLOGY_DISC.radius
    assert result.after.length < result.before.length


MOVED_OFF = 0.05
"""mm off its drawn line beyond which a track has moved: five times the
chord tolerance."""


def test_repulsion_moves_a_path_at_exact_clearance_off_it() -> None:
    scenario = scenarios.pad_row()

    result = run(scenario, COARSE)

    assert result.termination is Termination.CONVERGED
    assert y_at(result.polyline, 5.0) < -MOVED_OFF
    assert all_edges_clear(result.polyline, scenario.field)


# The free vertices beside the run stuck inside the disc stand off at the
# clearance, so the track jogs out of the run at both its ends. That costs up
# to 44 µm over the 10.002 mm wrap, unevenly with the spacing: 10.022, 10.007,
# 10.041, 10.005 and 10.044 mm at 0.1, 0.15, 0.2, 0.25 and 0.3 mm.
JOG_ALLOWANCE = 0.05


def test_an_edge_cutting_into_an_obstacle_is_refused_at_its_deepest() -> None:
    # The edge from (4, -0.9) to (6, -0.9) cuts 100 µm into the disc; split
    # at the spacing, its vertices between are a run inside.
    field = Disc(5.0, 0.0, 1.0)
    polyline, fixed = chain(
        (0.0, -0.9), (2.5, -3.0), (4.0, -0.9), (6.0, -0.9), (10.0, -0.9)
    )

    (violation,) = refused(lambda: optimize(polyline, fixed, field, PARAMS, COARSE))

    assert violation.subject == "chain"
    assert violation.obstacle == "static copper"
    # The deepest vertex the split leaves, within a spacing of the deepest
    # point.
    x, y = violation.at
    assert y == -0.9
    assert abs(x - 5.0) <= COARSE.spacing
    assert violation.depth == pytest.approx(1.0 - math.hypot(x - 5.0, 0.9))


def test_a_vertex_deep_inside_an_obstacle_is_refused_where_it_lies() -> None:
    scenario = scenarios.starts_inside()

    (violation,) = refused(lambda: run(scenario, COARSE))

    assert violation.at == scenarios.INSIDE_VERTEX
    assert violation.depth == pytest.approx(0.5)


PAD_DEPTH = 0.02
"""How far the vertex starts inside the pad's clearance, mm."""


def test_a_vertex_just_inside_a_pad_s_clearance_is_refused_with_its_depth() -> None:
    pad = Box(5.0, 1.0, 1.0, 1.0, corner_radius=scenarios.ENVELOPE)
    polyline, fixed = chain((0.0, -1.0), (5.0, PAD_DEPTH), (10.0, -1.0))

    (violation,) = refused(lambda: optimize(polyline, fixed, pad, PARAMS, COARSE))

    assert violation.at == (5.0, PAD_DEPTH)
    assert violation.depth == pytest.approx(PAD_DEPTH)


@pytest.mark.usefixtures("unrefused")
def test_a_pinned_end_inside_a_clearance_stays() -> None:
    polyline, fixed = chain((0.0, 0.0), (5.0, 2.0), (10.0, 0.0))

    result = optimize(polyline, fixed, Disc(0.0, 0.0, 0.5), PARAMS, COARSE)

    np.testing.assert_array_equal(result.polyline[[0, -1]], polyline[[0, -1]])


WEAK_CLEARANCE_WEIGHT = 1.0
"""Too weak to hold the taut wrap off the box's corner."""


def test_a_wrap_too_taut_for_its_clearance_weight_still_keeps_clearance() -> None:
    scenario = scenarios.wrap()
    params = replace(scenario.params, clearance_weight=WEAK_CLEARANCE_WEIGHT)

    result = run(replace(scenario, params=params), COARSE)

    assert result.termination is Termination.CONVERGED
    # The line search takes no step cutting the corner.
    assert result.rejected_edges == 0
    assert all_edges_clear(result.polyline, scenario.field)


# Resampling lays chords across the pocket's corners after 8 and 10 bursts;
# after 13 to 20 the lowest-energy burst so far has vertices up to 31 µm
# inside the clearance and, after 17 and 20, an edge 52 µm inside. A sweep
# of 1 to 30 bursts takes about 6 s, so these stand in for it. A stop ends
# the run after a count of bursts over its levels, as the iteration cap once
# did.
@pytest.mark.parametrize("bursts", [8, 10, 13, 15, 17, 20])
def test_result_stopped_after_some_bursts_adds_no_crossing(
    monkeypatch: pytest.MonkeyPatch, bursts: int
) -> None:
    scenario = scenarios.detour()
    alone = ChainInput(
        ChainCentreline("chain", "", 0.0, 0.0, scenario.polyline),
        "",
        scenario.fixed,
        scenario.field,
    )
    clock = BurstClock(monkeypatch)

    result = optimize_chains(
        [alone],
        scenario.params,
        COARSE,
        stop=lambda: clock.bursts >= bursts,
        pair_gaps={},
    )

    (chain,) = result.chains
    assert all_edges_clear(chain.polyline, scenario.field)


DISC_CLIP = 0.12
"""Radius of two discs either side of the detour's pocket, which its legs
cut into by 20 µm, mm."""
CLIP_HEIGHT = 1.2
"""Where the discs sit along the legs, mm."""


DETOUR_BURST = 3
"""L-BFGS iterations of a burst short enough that the detour's final level
takes several bursts: at COARSE's 30 its first burst there settles it."""


def capped_detour(cap: int) -> OptimizerSettings:
    """COARSE with bursts of DETOUR_BURST iterations, capped at `cap`."""
    return replace(COARSE, max_iterations=cap, burst_maxiter=DETOUR_BURST)


# A run stopped at its cap can trade the input's violation for one at another
# obstacle (https://github.com/mairas/kibends/issues/14). The legs are pinned
# where they cut into the discs, a start the refusal lets through since those
# vertices cannot move. Its bursts are short enough that every cap here stops
# it unsettled.
@pytest.mark.usefixtures("unrefused")
@pytest.mark.parametrize("cap", [1, 2, 3, 4])
def test_a_clipped_detour_stopped_at_the_cap_adds_no_violation(cap: int) -> None:
    detour = scenarios.detour()
    assert isinstance(detour.field, Union)
    x, leg = scenarios.DETOUR_POCKET_X, scenarios.DETOUR_LEG_OFFSET
    field = Union(
        [
            *detour.field.shapes,
            Disc(x - 0.25, CLIP_HEIGHT, DISC_CLIP),
            Disc(x + 0.25, CLIP_HEIGHT, DISC_CLIP),
        ]
    )
    points = detour.polyline.tolist()
    pinned = detour.fixed.tolist()
    points[2:2] = [[x - leg, CLIP_HEIGHT]]
    points[5:5] = [[x + leg, CLIP_HEIGHT]]
    pinned[2:2], pinned[5:5] = [True], [True]
    polyline, fixed = np.array(points), np.array(pinned)
    assert clearances(polyline, field).min() < -INSIDE_TOLERANCE

    result = optimize(polyline, fixed, field, detour.params, capped_detour(cap))

    assert result.termination is Termination.ITERATION_CAP
    assert violations(result.polyline, result.fixed, field) <= violations(
        polyline, fixed, field
    )


# Its final level settles in 10 iterations at these settings, so every cap
# here stops it unsettled.
@pytest.mark.parametrize("cap", [1, 2, 3, 4])
def test_a_detour_stopped_at_the_cap_ends_with_nothing_inside_clearance(
    cap: int,
) -> None:
    detour = scenarios.detour()
    assert violations(detour.polyline, detour.fixed, detour.field) == 0

    result = optimize(
        detour.polyline,
        detour.fixed,
        detour.field,
        detour.params,
        capped_detour(cap),
    )

    assert result.termination is Termination.ITERATION_CAP
    assert violations(result.polyline, result.fixed, detour.field) == 0


GUARDED_DISC = Disc(5.0, -1.0, 0.5)
"""Clear of the chain the guard test starts with."""


@pytest.mark.parametrize(("inside", "taken"), [(False, True), (True, False)])
def test_the_guard_takes_no_more_violations_than_the_start(
    inside: bool, taken: bool
) -> None:
    polyline, fixed = chain((0.0, 0.0), (5.0, 2.0), (10.0, 0.0))
    alone = ChainInput(
        ChainCentreline("chain", "", 0.0, 0.0, polyline), "", fixed, GUARDED_DISC
    )
    placed = optimize_module._problem_of(  # pyright: ignore[reportPrivateUsage]
        [alone], [], MovingVias([alone], [], 0.0, 0.0, pair_gaps={}), PARAMS, COARSE
    )
    problem = placed
    moved = problem.points[0].copy()
    if inside:
        # One free vertex in the disc: a run of one inside, no anchor in it.
        free = np.flatnonzero(~problem.masks[0])
        moved[free[len(free) // 2]] = (GUARDED_DISC.cx, GUARDED_DISC.cy)

    assert problem.allowed == [0]
    seen = problem.seeing([moved])
    assert problem.guard([moved], problem.masks, problem.positions, seen) is taken


NARROW = 0.05
"""How far each wall of the slot reaches past the middle, mm: no line
through it is clear."""


def test_a_chain_through_a_slot_narrower_than_its_clearance_is_refused() -> None:
    # The walls reach far beyond the ends, so the chain cannot go around.
    field = Union(
        [
            Box(5.0, 50.0 - NARROW, 1.0, 50.0),
            Box(5.0, NARROW - 50.0, 1.0, 50.0),
        ]
    )
    polyline, fixed = chain((0.0, 0.0), (5.0, 0.5), (10.0, 0.0))

    assert refused(lambda: optimize(polyline, fixed, field, PARAMS, COARSE))


SHALLOW_DEPTH = 0.001
"""mm the box reaches over the pinned chain."""


@pytest.mark.usefixtures("unrefused")
def test_free_vertices_inside_an_obstacle_between_pins_move_out() -> None:
    # Pins at both ends and one between them, all inside the box.
    pinned_at = (6.0, 0.0)
    field = Box(5.0, SHALLOW_DEPTH - 5.0, 6.0, 5.0)
    polyline = path((0.0, 0.0), pinned_at, (10.0, 0.0))

    result = optimize(polyline, np.ones(3, dtype=bool), field, PARAMS, COARSE)

    assert np.all(result.polyline == pinned_at, axis=1).sum() == 1
    assert y_at(result.polyline, 3.0) > SHALLOW_DEPTH
    assert y_at(result.polyline, 8.0) > SHALLOW_DEPTH


# A pad off the origin, so its clearance boundary is not binary-exact and a
# track routed along it resamples to vertices a few 1e-15 mm inside.
PAD_TOP = 45.35
PAD_INFLATION = 0.327
EXACT_PAD = Obstacles(
    [Obstacle("pad", shapely.box(11.9, PAD_TOP, 12.7, 45.85), PAD_INFLATION)]
)
EXACT_PAD_CAP = 2


def test_track_at_exact_clearance_starts_with_no_violation() -> None:
    at_clearance = PAD_TOP - PAD_INFLATION
    polyline, fixed = chain(
        (10.3, 45.6), (11.3, at_clearance), (13.3, at_clearance), (14.3, 45.6)
    )
    # At one spacing, so that the capped bursts move it there: stopped at a
    # coarse level, a run may end at its inputs, as close as drawn.
    settings = replace(SETTINGS, max_iterations=EXACT_PAD_CAP, coarse_spacings=())
    resampled, mask = resample(polyline, fixed, settings.spacing)

    result = optimize(polyline, fixed, EXACT_PAD, PARAMS, settings)

    assert violations(resampled, mask, EXACT_PAD) == 0
    distance, _ = EXACT_PAD.signed_distance(result.polyline)
    assert distance.min() >= -INSIDE_TOLERANCE
    assert all_edges_clear(result.polyline, EXACT_PAD)


def test_detour_in_narrow_channel_is_pulled_tight() -> None:
    scenario = scenarios.detour()

    result = run(scenario, COARSE)

    assert result.termination is Termination.CONVERGED
    assert all_edges_clear(result.polyline, scenario.field)
    assert result.before.length == pytest.approx(scenarios.DETOUR_LENGTH + 5.0)
    assert np.array_equal(result.polyline[[0, -1]], scenario.polyline[[0, -1]])
    assert off_straight(result.polyline) < STRAIGHT_TOLERANCE


class TestNothingToDo:
    def test_free_vertices_already_straight_between_pins(self) -> None:
        polyline = path((0.0, 0.0), (2.0, 0.0), (5.0, 0.0), (7.0, 0.0), (10.0, 0.0))
        fixed = np.array([True, False, True, False, True])

        result = optimize(polyline, fixed, FreeSpace(), PARAMS, SETTINGS)

        assert result.termination is Termination.NOTHING_TO_DO
        assert np.array_equal(result.polyline, polyline)
        assert result.after == result.before

    def test_chain_shorter_than_the_spacing(self) -> None:
        polyline, fixed = chain((0.0, 0.0), (0.03, 0.04))

        result = optimize(polyline, fixed, FreeSpace(), PARAMS, SETTINGS)

        assert result.termination is Termination.NOTHING_TO_DO
        assert result.iterations == 0
        assert np.array_equal(result.polyline, polyline)


def test_narrow_gap_is_threaded_not_jumped() -> None:
    scenario = scenarios.narrow_gap()

    result = run(scenario)

    assert result.termination is Termination.CONVERGED
    assert all_edges_clear(result.polyline, scenario.field)
    upper, lower = scenarios.GAP_DISCS
    through = y_at(result.polyline, upper.cx)
    assert lower.cy + lower.radius < through < upper.cy - upper.radius


def test_endpoints_must_be_fixed() -> None:
    polyline = path((0.0, 0.0), (1.0, 0.0))
    with pytest.raises(ValueError, match="endpoints"):
        optimize(polyline, np.array([True, False]), FreeSpace(), PARAMS)


ARC_POINTS = 200
MEASURED_RADIUS = 1e-2
"""Relative error of the tightest bend radius `measure` finds on an arc of
ARC_POINTS points at its 0.05 mm spacing."""
MEASURED_LENGTH = 1e-4
"""Relative error of the length `measure` finds on that arc: its chords
fall short of the arc by about 1e-5."""


def test_measure_reports_bend_and_length() -> None:
    angles = np.linspace(0.0, np.pi, ARC_POINTS)
    radius = 1.5
    arc = radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)

    stats = measure(arc, spacing=0.05)

    assert stats.tightest_bend_radius == pytest.approx(radius, rel=MEASURED_RADIUS)
    assert stats.length == pytest.approx(np.pi * radius, rel=MEASURED_LENGTH)


def test_measure_gives_a_sharp_corner_a_small_radius() -> None:
    polyline = path((0.0, 0.0), (10.0, 0.0), (10.0, 10.0))

    stats = measure(polyline, spacing=0.1)

    assert stats.tightest_bend_radius < 0.1


def test_settings_reject_nonpositive_spacing() -> None:
    with pytest.raises(ValueError, match="spacing"):
        replace(SETTINGS, spacing=0.0)


def test_iteration_cap_is_reported_with_a_valid_polyline() -> None:
    scenario = scenarios.wrap()

    # The first two bursts, at 1.6 mm, cut the corner into the box and have
    # it moved back, longer than drawn. Each finer level runs two too, too
    # few to settle the final one.
    cap = 2
    result = run(scenario, replace(SETTINGS, max_iterations=cap))

    assert result.termination is Termination.ITERATION_CAP
    assert result.iterations == cap * (len(SETTINGS.coarse_spacings) + 1)
    assert all_edges_clear(result.polyline, scenario.field)
    assert result.after.length < result.before.length


BURST_LINE = re.compile(
    r"^DEBUG Burst of the chains on [^:]*: (\d+) L-BFGS iterations, "
    r"(\d+) evaluations, (\d+\.\d{3}) s in evaluations, "
    r'(\d+\.\d{3}) s in the rest of the step, ended with "([^"]+)"'
    r"(?:, at (\d+(?:\.\d+)?) mm spacing)?$"
)


class LoggedBurst(NamedTuple):
    ending: str
    coarse: float | None
    """The spacing of the coarse level it ran at, mm; None at the final
    spacing."""


def logged_bursts(log: list[str]) -> list[LoggedBurst]:
    """Each burst's ending and level, from the cost line it logged."""
    lines = [line.strip() for line in log if "evaluations" in line]
    matches = [BURST_LINE.match(line) for line in lines]
    assert all(matches), lines
    return [
        LoggedBurst(m[5], None if m[6] is None else float(m[6])) for m in matches if m
    ]


def test_every_burst_logs_what_it_cost_at_debug_and_nothing_at_info(
    log: list[str],
) -> None:
    # One burst at each level.
    settings = replace(COARSE, max_iterations=1)

    result = run(scenarios.wrap(), settings)

    levels = len(COARSE.coarse_spacings) + 1
    assert len(logged_bursts(log)) == result.iterations == levels
    info = [line for line in log if line.startswith("INFO")]
    assert info and not any("Burst" in line for line in info)


COARSE_LEVELS = (1.2, 0.6)
"""Coarse spacings above COARSE's final 0.3 mm."""
BOWED = ((0.0, 0.0), (5.0, 3.0), (10.0, 0.0))
"""A chain that takes more than one burst at the coarsest level."""


def stage_lines(log: list[str]) -> list[str]:
    """The lines that say a problem enters a level."""
    return [line.strip() for line in log if "coarsely" in line or "Refining" in line]


def on_two_layers(*vertices: tuple[float, float]) -> list[ChainInput]:
    """A chain on F.Cu and a copy on B.Cu, one problem."""
    return [
        scenarios.selected(layer, layer, FreeSpace(), *vertices, layer=layer)
        for layer in ("F.Cu", "B.Cu")
    ]


def test_a_run_logs_each_level_it_enters_once_at_info(log: list[str]) -> None:
    settings = replace(COARSE, coarse_spacings=COARSE_LEVELS)

    result = optimize_chains(on_two_layers(*BOWED), PARAMS, settings, pair_gaps={})

    assert result.termination is Termination.CONVERGED
    assert stage_lines(log) == [
        "INFO Optimizing the chains on F.Cu and B.Cu coarsely, at 1.2 mm spacing",
        "INFO Optimizing the chains on F.Cu and B.Cu coarsely, at 0.6 mm spacing",
        "INFO Refining the chains on F.Cu and B.Cu at 0.3 mm spacing",
    ]


def test_a_run_at_one_spacing_logs_no_stage(log: list[str]) -> None:
    optimize_chains(
        on_two_layers(*BOWED), PARAMS, replace(COARSE, coarse_spacings=()), pair_gaps={}
    )

    assert stage_lines(log) == []


def test_a_burst_at_a_coarse_level_logs_its_spacing(log: list[str]) -> None:
    polyline, fixed = chain(*BOWED)
    settings = replace(COARSE, coarse_spacings=COARSE_LEVELS)

    optimize(polyline, fixed, FreeSpace(), PARAMS, settings)

    levels = [burst.coarse for burst in logged_bursts(log)]
    # Each level in turn, the coarsest first, then the final spacing.
    assert levels[0] == COARSE_LEVELS[0]
    assert levels[-1] is None
    assert [c for c in dict.fromkeys(levels) if c is not None] == list(COARSE_LEVELS)


def refined_all(log: list[str]) -> bool:
    """Whether the run logged entering the final spacing."""
    return any("Refining the chains " in line for line in stage_lines(log))


def test_a_cap_each_level_runs_within_ends_none_of_them(log: list[str]) -> None:
    chain_on_front = on_two_layers(*BOWED)[:1]
    settings = replace(COARSE, coarse_spacings=COARSE_LEVELS)
    optimize_chains(chain_on_front, PARAMS, settings, pair_gaps={})
    levels = levels_of(log, "F.Cu")
    per_level = [levels.count(level) for level in [*COARSE_LEVELS, None]]
    log.clear()
    # The level that runs longest settles in the iteration that reaches the
    # cap; a cap counted over the run would end it well before the final
    # level settles.
    capped = replace(settings, max_iterations=max(per_level))

    result = optimize_chains(chain_on_front, PARAMS, capped, pair_gaps={})

    assert result.termination is Termination.CONVERGED
    assert levels_of(log, "F.Cu") == levels
    assert result.iterations == sum(per_level)
    assert cap_lines(log) == []


def test_a_stopped_run_starts_no_further_burst_and_says_where_it_stopped(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    settings = replace(COARSE, coarse_spacings=COARSE_LEVELS)
    clock = BurstClock(monkeypatch)
    chains = on_two_layers(*BOWED)

    def stopped_after(bursts: int) -> RunResult:
        clock.bursts = 0
        return optimize_chains(
            chains, PARAMS, settings, stop=lambda: clock.bursts >= bursts, pair_gaps={}
        )

    said: set[bool] = set()
    for iterations in range(1, settings.max_iterations):
        log.clear()
        bursts = iterations

        result = stopped_after(bursts)

        if result.termination is not Termination.STOPPED:
            break
        assert result.iterations == iterations
        assert clock.bursts == bursts
        assert result.before_final_spacing is not refined_all(log)
        said.add(result.before_final_spacing)
    assert said == {True, False}


def test_progress_at_one_spacing_is_at_its_only_level() -> None:
    records: list[Progress] = []
    settings = replace(COARSE, coarse_spacings=())

    optimize_chains(
        on_two_layers(*BOWED),
        PARAMS,
        settings,
        on_progress=records.append,
        pair_gaps={},
    )

    assert records
    assert {(r.level, r.levels) for r in records} == {(0, 1)}


LOGGED_LENGTH = re.compile(r"length (\d+\.\d{3}) mm, energy (-?\d+\.\d{3})")


def test_progress_starts_at_iteration_0_with_the_starting_length_and_energy(
    log: list[str],
) -> None:
    records: list[Progress] = []
    settings = replace(COARSE, coarse_spacings=COARSE_LEVELS)

    optimize_chains(
        on_two_layers(*BOWED),
        PARAMS,
        settings,
        on_progress=records.append,
        pair_gaps={},
    )

    start = next(LOGGED_LENGTH.search(line) for line in log if "set up in" in line)
    assert start is not None
    first = records[0]
    assert (first.iteration, first.level, first.levels) == (
        0,
        0,
        len(COARSE_LEVELS) + 1,
    )
    assert (f"{first.length:.3f}", f"{first.energy:.3f}") == (start[1], start[2])
    assert [r.iteration for r in records[1:]] == list(range(1, len(records)))


def test_progress_carries_every_problems_length_summed(log: list[str]) -> None:
    records: list[Progress] = []

    optimize_chains(
        on_two_layers(*BOWED), PARAMS, COARSE, on_progress=records.append, pair_gaps={}
    )

    logged = [LOGGED_LENGTH.search(line) for line in log if " Iteration " in line]
    assert [f"{r.length:.3f}" for r in records[1:]] == [m[1] for m in logged if m]
    assert len(logged) == len(records) - 1
    # The bowed chains straighten.
    assert records[-1].length < records[0].length


def test_a_problem_stopped_before_its_first_step_is_before_the_final_spacing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The straight chain's first burst settles its one coarse level and
    # takes it to the final one; the stop comes before the bowed chain's.
    chains = [
        scenarios.selected("F.Cu", "F.Cu", FreeSpace(), (0, 0), (5, 0), (10, 0)),
        scenarios.selected("B.Cu", "B.Cu", FreeSpace(), *BOWED, layer="B.Cu"),
    ]
    settings = replace(COARSE, coarse_spacings=COARSE_LEVELS[:1])
    clock = BurstClock(monkeypatch)

    result = optimize_chains(
        chains, PARAMS, settings, stop=lambda: clock.bursts >= 1, pair_gaps={}
    )

    assert result.termination is Termination.STOPPED
    assert clock.bursts == 1
    assert result.before_final_spacing


ONE_BURST = 0.5
"""A time limit in bursts of `BurstClock`: each level it covers runs out of
it after its first burst."""
UNFINISHED_BURST = 1
"""L-BFGS iterations of a burst too short to straighten `BOWED` at any
level, so that no level settles in its first burst."""


def limit_lines(log: list[str]) -> list[str]:
    """The lines that say the time limit ended a coarse level."""
    return [line.strip() for line in log if line.startswith("INFO Time limit")]


def levels_of(log: list[str], layer: str) -> list[float | None]:
    """The level each burst of the problem on `layer` ran at, as
    `LoggedBurst.coarse` gives it."""
    return [b.coarse for b in logged_bursts([x for x in log if f" {layer}: " in x])]


def test_a_time_limit_ends_each_coarse_level_and_the_run_only_at_the_final_one(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    chain_on_front = on_two_layers(*BOWED)[:1]
    settings = replace(
        COARSE,
        coarse_spacings=COARSE_LEVELS,
        time_limit=ONE_BURST,
        burst_maxiter=UNFINISHED_BURST,
    )
    clock = BurstClock(monkeypatch)

    result = optimize_chains(
        chain_on_front, PARAMS, settings, clock=clock, pair_gaps={}
    )

    assert result.termination is Termination.TIME_LIMIT
    assert not result.before_final_spacing
    # One burst at each level: the limit, counted again at each.
    assert levels_of(log, "F.Cu") == [*COARSE_LEVELS, None]
    assert limit_lines(log) == [
        "INFO Time limit reached at 1.2 mm spacing; going on at 0.6 mm spacing "
        "with the chains on F.Cu",
        "INFO Time limit reached at 0.6 mm spacing; going on at 0.3 mm spacing "
        "with the chains on F.Cu",
    ]
    (chain,) = result.chains
    assert measure(chain.polyline, COARSE.spacing).length < chain.before.length


def test_progress_follows_the_levels_the_time_limit_hands_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = replace(
        COARSE,
        coarse_spacings=COARSE_LEVELS,
        time_limit=ONE_BURST,
        burst_maxiter=UNFINISHED_BURST,
    )
    records: list[Progress] = []

    optimize_chains(
        on_two_layers(*BOWED)[:1],
        PARAMS,
        settings,
        clock=BurstClock(monkeypatch),
        on_progress=records.append,
        pair_gaps={},
    )

    # The start, then one burst at each level, each ended by the limit.
    assert [r.level for r in records] == [0, 0, 1, 2]


def test_a_level_entered_as_the_time_limit_runs_out_still_runs_a_burst(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    # The limit runs out in each coarse level's first burst, too short to
    # settle it; the final level's burst runs past it.
    settings = replace(
        COARSE,
        coarse_spacings=COARSE_LEVELS,
        time_limit=ONE_BURST,
        burst_maxiter=UNFINISHED_BURST,
    )

    result = optimize_chains(
        on_two_layers(*BOWED)[:1],
        PARAMS,
        settings,
        clock=BurstClock(monkeypatch),
        pair_gaps={},
    )

    assert not result.before_final_spacing
    assert levels_of(log, "F.Cu") == [*COARSE_LEVELS, None]
    assert limit_lines(log) == [
        "INFO Time limit reached at 1.2 mm spacing; going on at 0.6 mm spacing "
        "with the chains on F.Cu",
        "INFO Time limit reached at 0.6 mm spacing; going on at 0.3 mm spacing "
        "with the chains on F.Cu",
    ]


def test_a_stop_once_the_problem_is_built_ends_before_any_burst(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[object] = []
    real = cast(
        Callable[..., object],
        optimize_module._problem_of,  # pyright: ignore[reportPrivateUsage]
    )

    def building(*args: object, **kwargs: object) -> object:
        built.append(real(*args, **kwargs))
        return built[-1]

    def bursting(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("a burst ran after a stop in setup")

    monkeypatch.setattr(optimize_module, "_problem_of", building)
    monkeypatch.setattr(optimize_module, "run_burst", bursting)

    with pytest.raises(StoppedInSetupError):
        optimize_chains(
            on_two_layers(*BOWED),
            PARAMS,
            COARSE,
            stop=lambda: bool(built),
            pair_gaps={},
        )

    assert len(built) == 1


def test_a_stop_during_a_burst_owed_past_the_limit_cuts_it(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    # The limit runs out after the 1.2 mm burst and hands over; the first
    # 0.6 mm burst, the second, is then owed past it. The stop answers true
    # from that burst's first question on, before its first line-search
    # trial, and stays true.
    settings = replace(
        COARSE,
        coarse_spacings=COARSE_LEVELS,
        time_limit=ONE_BURST,
        burst_maxiter=UNFINISHED_BURST,
    )
    clock = BurstClock(monkeypatch)
    owed_from = 1
    bursts: list[Burst] = []
    running = False

    def stop() -> bool:
        return len(bursts) > owed_from or (running and len(bursts) == owed_from)

    counted = optimize_module.run_burst

    def recording(
        objective: Objective,
        start: FloatArray,
        revert: Check,
        settings: OptimizerSettings,
        stop: Stop | None = None,
    ) -> Burst:
        nonlocal running
        running = True
        burst = counted(objective, start, revert, settings, stop)
        running = False
        bursts.append(burst)
        return burst

    monkeypatch.setattr(optimize_module, "run_burst", recording)

    result = optimize_chains(
        on_two_layers(*BOWED), PARAMS, settings, clock=clock, stop=stop, pair_gaps={}
    )

    assert result.termination is Termination.STOPPED
    assert result.before_final_spacing
    assert levels_of(log, "B.Cu") == list(COARSE_LEVELS[:2])
    assert len(bursts) == owed_from + 1
    owed = bursts[-1]
    assert owed.cut
    assert (owed.iterations, owed.evaluations) == (0, 1)


SLIGHT_BOW = ((0.0, 0.0), (5.0, 0.3), (10.0, 0.0))
"""A chain that takes more than one burst at the coarsest level and settles
the next in its first."""


def test_a_level_settled_into_as_the_time_limit_runs_out_runs_before_the_next(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    chain_on_front = on_two_layers(*SLIGHT_BOW)[:1]
    settings = replace(COARSE, coarse_spacings=COARSE_LEVELS)
    optimize_chains(chain_on_front, PARAMS, settings, pair_gaps={})
    coarsest = levels_of(log, "F.Cu").count(COARSE_LEVELS[0])
    assert coarsest > 1
    log.clear()
    # The limit runs out in the burst that settles the coarsest level.
    limited = replace(settings, time_limit=coarsest - ONE_BURST)

    optimize_chains(
        chain_on_front, PARAMS, limited, clock=BurstClock(monkeypatch), pair_gaps={}
    )

    levels = levels_of(log, "F.Cu")
    assert levels[: coarsest + 1] == [*[COARSE_LEVELS[0]] * coarsest, COARSE_LEVELS[1]]
    assert levels[-1] is None


def test_a_time_limit_in_the_iteration_that_reaches_the_cap_hands_over_once(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    settings = replace(
        COARSE,
        coarse_spacings=COARSE_LEVELS,
        time_limit=ONE_BURST,
        burst_maxiter=UNFINISHED_BURST,
        max_iterations=1,
    )

    result = optimize_chains(
        on_two_layers(*BOWED)[:1],
        PARAMS,
        settings,
        clock=BurstClock(monkeypatch),
        pair_gaps={},
    )

    # The limit counts first, at the final level too.
    assert result.termination is Termination.TIME_LIMIT
    assert not result.before_final_spacing
    assert levels_of(log, "F.Cu") == [*COARSE_LEVELS, None]
    assert len(limit_lines(log)) == len(COARSE_LEVELS)
    assert cap_lines(log) == []


def test_a_stop_at_a_coarse_level_ends_the_run_there_within_the_time_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = replace(COARSE, coarse_spacings=COARSE_LEVELS, time_limit=ONE_BURST)
    clock = BurstClock(monkeypatch)

    result = optimize_chains(
        on_two_layers(*BOWED)[:1],
        PARAMS,
        settings,
        clock=clock,
        stop=lambda: clock.bursts >= 1,
        pair_gaps={},
    )

    assert result.termination is Termination.STOPPED
    assert clock.bursts == 1
    assert result.before_final_spacing


def test_a_stop_after_the_time_limit_ended_a_level_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    settings = replace(
        COARSE,
        coarse_spacings=COARSE_LEVELS,
        time_limit=ONE_BURST,
        burst_maxiter=UNFINISHED_BURST,
    )
    clock = BurstClock(monkeypatch)
    stopped_at = 2

    result = optimize_chains(
        on_two_layers(*BOWED)[:1],
        PARAMS,
        settings,
        clock=clock,
        stop=lambda: clock.bursts >= stopped_at,
        pair_gaps={},
    )

    assert result.termination is Termination.STOPPED
    assert clock.bursts == stopped_at
    assert result.before_final_spacing
    assert limit_lines(log) == [
        "INFO Time limit reached at 1.2 mm spacing; going on at 0.6 mm spacing "
        "with the chains on F.Cu",
    ]


def test_a_time_limit_at_one_spacing_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    two_bursts = 1.5
    settings = replace(COARSE, coarse_spacings=(), time_limit=two_bursts)
    clock = BurstClock(monkeypatch)

    result = optimize_chains(
        on_two_layers(*BOWED)[:1], PARAMS, settings, clock=clock, pair_gaps={}
    )

    assert result.termination is Termination.TIME_LIMIT
    assert clock.bursts == 2
    assert not result.before_final_spacing
    assert limit_lines(log) == []


class Presses:
    """A `skip` that answers true once as the bursts `clock` counts reach
    each of `at`, as a press of the panel's Next level is read once."""

    def __init__(self, clock: BurstClock, *at: int) -> None:
        self.clock = clock
        self.pending = list(at)

    def __call__(self, _level: int) -> bool:
        if self.pending and self.clock.bursts >= self.pending[0]:
            self.pending.pop(0)
            return True
        return False


def skip_lines(log: list[str]) -> list[str]:
    """The lines that say a skip ended a coarse level."""
    return [line.strip() for line in log if line.startswith("INFO Next level")]


UNFINISHED = replace(
    COARSE, coarse_spacings=COARSE_LEVELS, burst_maxiter=UNFINISHED_BURST
)
"""Three levels, none of which settles in its first burst."""
OWN_ENDS = (Termination.CONVERGED, Termination.ITERATION_CAP)
"""How a run with no time limit and no stop ends by its own rules; one of
`UNFINISHED`'s short bursts may not converge before the cap."""


def test_a_skip_at_a_coarse_level_hands_over_and_the_run_goes_on(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    clock = BurstClock(monkeypatch)

    result = optimize_chains(
        on_two_layers(*BOWED)[:1],
        PARAMS,
        UNFINISHED,
        skip=Presses(clock, 1),
        pair_gaps={},
    )

    assert result.termination in OWN_ENDS
    assert not result.before_final_spacing
    levels = levels_of(log, "F.Cu")
    assert levels[:2] == list(COARSE_LEVELS)
    assert levels[-1] is None
    assert skip_lines(log) == [
        "INFO Next level asked for at 1.2 mm spacing; going on at 0.6 mm spacing "
        "with the chains on F.Cu",
    ]
    assert limit_lines(log) == []


def test_two_skips_from_the_coarsest_level_hand_over_as_the_time_limit_does(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    chain_on_front = on_two_layers(*BOWED)[:1]
    limited: list[Progress] = []
    optimize_chains(
        chain_on_front,
        PARAMS,
        replace(UNFINISHED, time_limit=ONE_BURST),
        clock=BurstClock(monkeypatch),
        on_progress=limited.append,
        pair_gaps={},
    )
    log.clear()
    clock = BurstClock(monkeypatch)
    skipped: list[Progress] = []

    result = optimize_chains(
        chain_on_front,
        PARAMS,
        UNFINISHED,
        skip=Presses(clock, 1, 2),
        on_progress=skipped.append,
        pair_gaps={},
    )

    # The start and the one burst at each level match, and the skipped run
    # then refines at the final spacing until it ends by its own rules.
    assert result.termination in OWN_ENDS
    assert levels_of(log, "F.Cu")[:3] == [*COARSE_LEVELS, None]
    assert len(skip_lines(log)) == len(COARSE_LEVELS)
    shared = len(limited)
    assert [(r.level, r.length, r.energy) for r in skipped[:shared]] == [
        (r.level, r.length, r.energy) for r in limited
    ]
    assert len(skipped) > shared


def test_a_skip_asked_throughout_waits_for_each_owed_burst_and_spares_the_final(
    log: list[str],
) -> None:
    bursts: list[Burst] = []
    counted = optimize_module.run_burst

    def recording(
        objective: Objective,
        start: FloatArray,
        revert: Check,
        settings: OptimizerSettings,
        stop: Stop | None = None,
    ) -> Burst:
        burst = counted(objective, start, revert, settings, stop)
        bursts.append(burst)
        return burst

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(optimize_module, "run_burst", recording)
        # Bursts long enough to be cut, not ended by their own cap.
        result = optimize_chains(
            on_two_layers(*BOWED)[:1],
            PARAMS,
            replace(COARSE, coarse_spacings=COARSE_LEVELS),
            skip=lambda _level: True,
            pair_gaps={},
        )

    # Level 0, not yet entered, is left with no burst; level 1 owes one,
    # which is cut at its first accepted iteration; the final level runs on.
    assert result.termination in OWN_ENDS
    assert not result.before_final_spacing
    levels = levels_of(log, "F.Cu")
    assert levels[0] == COARSE_LEVELS[1]
    assert set(levels[1:]) == {None}
    owed = bursts[0]
    assert owed.cut
    assert owed.iterations == 1
    assert len(skip_lines(log)) == len(COARSE_LEVELS)


def test_a_skip_at_the_final_level_changes_nothing() -> None:
    settings = replace(COARSE, coarse_spacings=())
    chains = on_two_layers(*BOWED)

    plain = optimize_chains(chains, PARAMS, settings, pair_gaps={})
    skipped = optimize_chains(
        chains, PARAMS, settings, skip=lambda _level: True, pair_gaps={}
    )

    assert skipped.termination is plain.termination is Termination.CONVERGED
    assert skipped.iterations == plain.iterations
    for a, b in zip(skipped.chains, plain.chains, strict=True):
        np.testing.assert_array_equal(a.polyline, b.polyline)


class Press:
    """A press of the panel's Next level, tagged with the level its progress
    showed when it was made, which `skip` reads once: true only when asked
    at that level."""

    def __init__(self, level: int | None = None) -> None:
        self.level = level

    def __call__(self, level: int) -> bool:
        pressed, self.level = self.level, None
        return pressed == level


SETTLING = replace(COARSE, coarse_spacings=COARSE_LEVELS)
"""Three levels, each coarse one settling by itself."""


def pressed_when_logged(line: str, level: int) -> RunResult:
    """`BOWED` on F.Cu optimized at `SETTLING`, with a press made at `level`
    as the run logs a line holding `line`, between the run's reads of
    `skip`, and read by the run."""
    press = Press()
    made: list[bool] = []

    def sink(message: str) -> None:
        if line in message and not made:
            made.append(True)
            press.level = level

    sink_id = logger.add(sink, format="{message}", level="INFO")
    try:
        result = optimize_chains(
            on_two_layers(*BOWED)[:1], PARAMS, SETTLING, skip=press, pair_gaps={}
        )
    finally:
        logger.remove(sink_id)
    assert made
    assert press.level is None
    return result


def assert_same_run(a: RunResult, b: RunResult) -> None:
    assert a.termination is b.termination
    assert a.iterations == b.iterations
    for x, y in zip(a.chains, b.chains, strict=True):
        np.testing.assert_array_equal(x.polyline, y.polyline)


def test_a_press_from_a_level_the_run_left_by_itself_is_dropped(
    log: list[str],
) -> None:
    plain = optimize_chains(on_two_layers(*BOWED)[:1], PARAMS, SETTLING, pair_gaps={})
    assert stage_lines(log)[1:2] == [
        "INFO Optimizing the chains on F.Cu coarsely, "
        f"at {COARSE_LEVELS[1]:g} mm spacing"
    ]
    log.clear()

    # Made at level 0 as level 0 settles, read at level 1.
    pressed = pressed_when_logged(f"coarsely, at {COARSE_LEVELS[1]:g} mm", 0)

    assert_same_run(pressed, plain)
    assert skip_lines(log) == []


@pytest.mark.parametrize(
    "level",
    [len(COARSE_LEVELS) - 1, len(COARSE_LEVELS)],
    ids=["at the last coarse level", "at the final level"],
)
def test_a_press_after_the_run_reaches_the_final_level_by_itself_changes_nothing(
    level: int, log: list[str]
) -> None:
    plain = optimize_chains(on_two_layers(*BOWED)[:1], PARAMS, SETTLING, pair_gaps={})
    log.clear()

    pressed = pressed_when_logged("Refining", level)

    assert_same_run(pressed, plain)
    assert skip_lines(log) == []


def test_a_press_at_the_start_leaves_the_coarsest_level_with_no_burst(
    log: list[str],
) -> None:
    # The start's progress shows level 0, which the first step enters.
    result = optimize_chains(
        on_two_layers(*BOWED)[:1], PARAMS, SETTLING, skip=Press(0), pair_gaps={}
    )

    assert result.termination in OWN_ENDS
    assert levels_of(log, "F.Cu")[0] == COARSE_LEVELS[1]
    assert skip_lines(log) == [
        f"INFO Next level asked for at {COARSE_LEVELS[0]:g} mm spacing; going on "
        f"at {COARSE_LEVELS[1]:g} mm spacing with the chains on F.Cu",
    ]


def test_a_stop_after_a_skip_still_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    clock = BurstClock(monkeypatch)
    stopped_at = 3

    result = optimize_chains(
        on_two_layers(*BOWED)[:1],
        PARAMS,
        UNFINISHED,
        skip=Presses(clock, 1),
        stop=lambda: clock.bursts >= stopped_at,
        pair_gaps={},
    )

    assert result.termination is Termination.STOPPED
    assert clock.bursts == stopped_at
    assert levels_of(log, "F.Cu") == [COARSE_LEVELS[0], *[COARSE_LEVELS[1]] * 2]
    assert len(skip_lines(log)) == 1


def test_a_skip_as_the_time_limit_runs_out_hands_over_once(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    clock = BurstClock(monkeypatch)

    result = optimize_chains(
        on_two_layers(*BOWED)[:1],
        PARAMS,
        replace(UNFINISHED, time_limit=ONE_BURST),
        clock=clock,
        skip=Presses(clock, 1),
        pair_gaps={},
    )

    assert result.termination is Termination.TIME_LIMIT
    assert levels_of(log, "F.Cu") == [*COARSE_LEVELS, None]
    assert len(limit_lines(log)) == len(COARSE_LEVELS)
    assert skip_lines(log) == []


def test_a_skip_in_the_iteration_that_reaches_the_cap_hands_over_once(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    clock = BurstClock(monkeypatch)

    result = optimize_chains(
        on_two_layers(*BOWED)[:1],
        PARAMS,
        replace(UNFINISHED, max_iterations=1),
        skip=Presses(clock, 1),
        pair_gaps={},
    )

    assert result.termination is Termination.ITERATION_CAP
    assert not result.before_final_spacing
    assert levels_of(log, "F.Cu") == [*COARSE_LEVELS, None]
    assert skip_lines(log) == [
        "INFO Next level asked for at 1.2 mm spacing; going on at 0.6 mm spacing "
        "with the chains on F.Cu",
    ]
    assert cap_lines(log) == [
        "INFO Iteration cap reached at 0.6 mm spacing; going on at 0.3 mm spacing "
        "with the chains on F.Cu",
    ]


CAP_PER_LEVEL = 2
"""A cap that ends each of `UNFINISHED`'s levels before it settles."""
CAPPED_LEVELS = [
    level for level in (*COARSE_LEVELS, None) for _ in range(CAP_PER_LEVEL)
]
"""The level of each burst of `UNFINISHED` capped at CAP_PER_LEVEL, as
`levels_of` gives them: a full cap at each."""


def cap_lines(log: list[str]) -> list[str]:
    """The lines that say the iteration cap ended a coarse level."""
    return [line.strip() for line in log if line.startswith("INFO Iteration cap")]


def test_the_cap_ends_each_coarse_level_and_the_run_only_at_the_final_one(
    log: list[str],
) -> None:
    settings = replace(UNFINISHED, max_iterations=CAP_PER_LEVEL)

    result = optimize_chains(on_two_layers(*BOWED)[:1], PARAMS, settings, pair_gaps={})

    assert result.termination is Termination.ITERATION_CAP
    assert not result.before_final_spacing
    # The result counts the run's iterations.
    assert levels_of(log, "F.Cu") == CAPPED_LEVELS
    assert result.iterations == len(CAPPED_LEVELS)
    assert cap_lines(log) == [
        "INFO Iteration cap reached at 1.2 mm spacing; going on at 0.6 mm spacing "
        "with the chains on F.Cu",
        "INFO Iteration cap reached at 0.6 mm spacing; going on at 0.3 mm spacing "
        "with the chains on F.Cu",
    ]


def test_the_cap_ending_a_coarse_level_counts_the_time_limit_again(
    monkeypatch: pytest.MonkeyPatch, log: list[str]
) -> None:
    # Within the limit at each level, past it over two levels.
    settings = replace(
        UNFINISHED, max_iterations=CAP_PER_LEVEL, time_limit=CAP_PER_LEVEL + ONE_BURST
    )

    result = optimize_chains(
        on_two_layers(*BOWED)[:1],
        PARAMS,
        settings,
        clock=BurstClock(monkeypatch),
        pair_gaps={},
    )

    assert result.termination is Termination.ITERATION_CAP
    assert levels_of(log, "F.Cu") == CAPPED_LEVELS
    assert len(cap_lines(log)) == len(COARSE_LEVELS)
    assert limit_lines(log) == []


def test_a_cap_of_zero_with_coarse_levels_returns_the_inputs(log: list[str]) -> None:
    chain_on_front = on_two_layers(*BOWED)[:1]
    unstarted = optimize_chains(
        chain_on_front,
        PARAMS,
        replace(UNFINISHED, coarse_spacings=(), max_iterations=0),
        pair_gaps={},
    )
    log.clear()

    result = optimize_chains(
        chain_on_front, PARAMS, replace(UNFINISHED, max_iterations=0), pair_gaps={}
    )

    assert result.termination is Termination.ITERATION_CAP
    assert result.iterations == 0
    assert not result.before_final_spacing
    assert logged_bursts(log) == []
    assert len(cap_lines(log)) == len(COARSE_LEVELS)
    np.testing.assert_array_equal(
        result.chains[0].polyline, unstarted.chains[0].polyline
    )


def test_bursts_that_all_fail_without_progress_give_up() -> None:
    # Straight and off the walls' midline, the chain is as short as it can
    # be, so every step the misleading gradient takes, towards the nearer
    # wall, raises the energy, however a burst scales its variables.
    polyline, fixed = chain((0.0, 0.3), (5.0, 0.3), (10.0, 0.3))
    params = replace(PARAMS, repulsion=5.0)

    result = optimize(polyline, fixed, MisleadingWalls(1.0), params)

    assert result.termination is Termination.GAVE_UP
    assert np.array_equal(result.polyline[[0, -1]], polyline[[0, -1]])


def test_bursts_that_all_fail_after_progress_end_the_run_given_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = optimize_module.run_burst

    def failing(
        objective: Objective,
        start: FloatArray,
        revert: Check,
        settings: OptimizerSettings,
        stop: Stop | None = None,
    ) -> Burst:
        return replace(real(objective, start, revert, settings, stop), abnormal=True)

    monkeypatch.setattr(optimize_module, "run_burst", failing)
    polyline, fixed = chain((0.0, 0.0), (5.0, 0.8), (10.0, 0.0))

    result = optimize(polyline, fixed, FreeSpace(), PARAMS, COARSE)

    assert result.termination is Termination.GAVE_UP
    # The bursts before the streak ended were kept: the best state is shorter.
    assert result.after.length < result.before.length
    assert np.array_equal(result.polyline[[0, -1]], polyline[[0, -1]])


def test_a_burst_that_ends_abnormally_logs_its_ending(
    log: list[str],
) -> None:
    # Near the upper wall its misleading gradient outweighs the length's, so
    # every trial of a burst's first line search raises the energy: each
    # burst fails there, from the same start, whatever the last bits.
    polyline, fixed = chain((0.0, 0.0), (5.0, 0.8), (10.0, 0.0))
    params = replace(PARAMS, repulsion=5.0)

    optimize(polyline, fixed, MisleadingWalls(1.0), params)

    endings = [burst.ending for burst in logged_bursts(log)]
    assert endings
    assert all(ending.startswith("ABNORMAL") for ending in endings)


# Starts at which two neighbouring vertices can collapse onto each other in
# a burst, where the gradient across the vanishing edge fails L-BFGS's line
# search. Starts 1 µm away do not, so the shifts matter.
@pytest.mark.parametrize("y", [0.8 + 1e-6, 0.5 + 2e-6, 0.7])
def test_channel_starts_prone_to_collapsing_vertices_converge(y: float) -> None:
    channel = scenarios.channel(1.0)
    polyline, fixed = chain((0.0, y), (20.0, y))

    result = optimize(polyline, fixed, channel.field, channel.params)

    assert result.termination is Termination.CONVERGED


STALL_FIXTURE = Path(__file__).parent / "fixtures" / "stall" / "vin_sense_chain.json"
STALL_ITERATION_LIMIT = 30


def test_flat_energy_on_a_real_board_stops_when_it_stalls() -> None:
    # A real chain whose free stretch sits at the fringe of the repulsion
    # range: the shape keeps wandering by tens of µm while the energy no
    # longer improves, so only an energy-based stop ends it.
    data = json.loads(STALL_FIXTURE.read_text())
    field = Obstacles(
        [
            Obstacle("fixture", wkt.loads(o["geometry"]), o["inflation"])
            for o in data["obstacles"]
        ]
    )
    params = replace(PARAMS, repulsion=0.5, falloff_range=1.0)

    result = optimize(
        np.array(data["points"]),
        np.array(data["pinned"]),
        field,
        params,
        # With the stall stop disabled these settings run into the limit.
        replace(COARSE, max_iterations=STALL_ITERATION_LIMIT),
    )

    assert result.termination is Termination.CONVERGED
    assert clearances(result.polyline, field).min() >= 0.0


class TestStalled:
    # Binary-exact values, so the boundary comparison is not a rounding test.
    SETTINGS = OptimizerSettings(stall_tolerance=0.5, stall_window=3)
    STILL = (3.0, 3.0, 3.0, 3.0)
    """Track lengths that do not change."""

    def stalled(
        self, lowest: list[float], lengths: tuple[float, ...], members: int, vias: int
    ) -> bool:
        return optimize_module.stalled(lowest, lengths, self.SETTINGS, members, vias)

    def test_needs_a_full_window_of_history(self) -> None:
        assert not self.stalled([5.0, 5.0, 5.0], self.STILL[:3], 1, 0)

    def test_improvement_of_exactly_the_tolerance_is_a_stall(self) -> None:
        assert self.stalled([5.0, 4.75, 4.625, 4.5], self.STILL, 1, 0)

    def test_larger_improvement_over_the_window_keeps_going(self) -> None:
        assert not self.stalled([5.0, 4.75, 4.625, 4.25], self.STILL, 1, 0)

    def test_each_member_adds_a_tolerance(self) -> None:
        # 1.0 over the window: two tolerances.
        lowest = [5.0, 4.5, 4.25, 4.0]
        assert not self.stalled(lowest, self.STILL, 1, 0)
        assert self.stalled(lowest, self.STILL, 2, 0)

    def test_each_moving_via_adds_a_tolerance(self) -> None:
        lowest = [5.0, 4.5, 4.25, 4.0]
        assert self.stalled(lowest, self.STILL, 1, 1)

    def test_tracks_shortening_by_more_than_a_tolerance_keep_going(self) -> None:
        lowest = [5.0, 4.5, 4.25, 4.0]
        # 0.75 over the window: more than one tolerance, however many members.
        shortening = (3.0, 2.75, 2.5, 2.25)
        assert not self.stalled(lowest, shortening, 1, 1)
        assert not self.stalled(lowest, shortening, 4, 0)

    @pytest.mark.parametrize(
        "lowest",
        [[5.0, 4.75, 4.625, 4.5], [5.0, 4.75, 4.625, 4.25], [5.0, 4.5, 4.25, 4.0]],
    )
    def test_two_far_apart_copies_stall_on_energy_as_one_does(
        self, lowest: list[float]
    ) -> None:
        # Far apart, two copies sum to twice one's energy.
        doubled = [2 * e for e in lowest]
        assert self.stalled(doubled, self.STILL, 2, 2) == self.stalled(
            lowest, self.STILL, 1, 1
        )

    @pytest.mark.parametrize(
        "lengths",
        [(3.0, 3.0, 3.0, 3.0), (3.0, 3.0, 2.75, 2.5), (3.0, 2.75, 2.5, 2.25)],
    )
    def test_two_far_apart_copies_never_stall_sooner_than_one(
        self, lengths: tuple[float, ...]
    ) -> None:
        lowest = [5.0, 4.5, 4.25, 4.0]
        doubled = [2 * e for e in lowest]
        twice = tuple(2 * length for length in lengths)
        one = self.stalled(lowest, lengths, 1, 1)
        assert one or not self.stalled(doubled, twice, 2, 2)

    def test_two_copies_run_on_while_their_summed_length_still_falls(self) -> None:
        lowest = [5.0, 4.5, 4.25, 4.0]
        # One tolerance of shortening for one copy, two for both.
        lengths = (3.0, 3.0, 2.75, 2.5)
        twice = tuple(2 * length for length in lengths)
        assert self.stalled(lowest, lengths, 1, 1)
        assert not self.stalled([2 * e for e in lowest], twice, 2, 2)


def test_energy_with_a_reach_limited_field_is_unchanged() -> None:
    data = json.loads(STALL_FIXTURE.read_text())
    field = Obstacles(
        [
            Obstacle("fixture", wkt.loads(o["geometry"]), o["inflation"])
            for o in data["obstacles"]
        ]
    )
    params = replace(PARAMS, repulsion=0.5, falloff_range=1.0)
    points = np.array(data["points"])
    fixed = np.array(data["pinned"])

    value, gradient = total_energy(points, fixed, field, params)
    exact_value, exact_gradient = total_energy(
        points, fixed, ReachIgnored(field.core), params
    )

    assert value == pytest.approx(exact_value, rel=SUM_ORDER_ROUNDING)
    assert gradient == pytest.approx(exact_gradient, abs=SUM_ORDER_ROUNDING)


def test_a_settled_change_beyond_the_first_burst_still_keeps_it() -> None:
    scenario = scenarios.channel(repulsion=1.0)
    # Over twice what the first burst moves.
    lax = replace(COARSE, settled_change=2.0)

    result = optimize(
        scenario.polyline, scenario.fixed, scenario.field, scenario.params, lax
    )

    assert result.termination is Termination.CONVERGED
    # Each level settles on its first burst.
    levels = len(lax.coarse_spacings) + 1
    assert result.iterations == levels
    assert (
        clearances(result.polyline, scenario.field).mean()
        > clearances(scenario.polyline, scenario.field).mean()
    )
