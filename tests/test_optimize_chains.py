"""Problems of several chains and junctions through
`optimize.optimize_chains`.

The problem's joint energy and gradient are checked against a reference
built chain by chain (`fields`), and the shared junction's gradient against
finite differences."""

import itertools
import math
import re
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest
import scenarios
from conftest import (
    BOARD_FRAME,
    CENTRAL_ATOL,
    CENTRAL_RTOL,
    CENTRAL_STEP,
    POSITION_ROUND_OFF,
    REPORTED,
    STRAIGHT_TOLERANCE,
    SUM_ORDER_ROUNDING,
    BurstClock,
    Ticking,
    all_abnormal_bursts,
    clearances,
    extract_chains,
    layer_energy,
    off_straight,
    refused,
    total_energy,
)
from distance_fields import Box, Disc, FloatArray, FreeSpace
from reference_fields import chain_field, neighbour_field
from scenarios import ChainsScenario, selected
from shapely.geometry import LineString

import kibends.optimize as optimize_module
from kibends import _core
from kibends.bursts import (
    Burst,
    Check,
    Objective,
    OptimizerSettings,
    Stop,
)
from kibends.chain import NM_PER_MM, Segment
from kibends.commit import snapped_points
from kibends.energy import EnergyParams, ObstacleField
from kibends.members import seen_parts
from kibends.neighbours import ChainInput
from kibends.obstacles import ChainCentreline
from kibends.optimize import (
    INSIDE_TOLERANCE,
    MAX_ABNORMAL_BURSTS,
    PROGRESS_INTERVAL,
    Progress,
    StoppedInSetupError,
    optimize_chains,
)
from kibends.results import RunResult, Termination
from kibends.simplify import simplify_chains

COARSE = OptimizerSettings(spacing=0.3, settled_change=0.003, burst_maxiter=30)
ONE_SPACING = replace(COARSE, coarse_spacings=())
"""COARSE at its final spacing alone, for a premise that counts the bursts of
one abnormal streak or of one time limit: a coarse level hands its streak
over, and the time limit counts again at each level."""


EQUAL_PITCH = 0.6
"""How far apart the tracks of an equally spaced bus lie, mm, as in issue
106's reproduction."""


def run(scenario: ChainsScenario, settings: OptimizerSettings = COARSE) -> RunResult:
    return optimize_chains(scenario.chains, scenario.params, settings, pair_gaps={})


def gap(a: FloatArray, b: FloatArray) -> float:
    """Smallest distance between two polylines' edges, mm."""
    return float(LineString(a).distance(LineString(b)))


def length(points: FloatArray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def y_at(points: FloatArray, x: float) -> float:
    return float(np.interp(x, points[:, 0], points[:, 1]))


def fields(
    chains: Sequence[ChainInput], polylines: Sequence[FloatArray]
) -> list[ObstacleField]:
    """Each chain's field with the others on its layer at `polylines`, built
    chain by chain as a reference for the problem's energy."""
    return [
        chain_field(
            chain.field,
            neighbour_field(
                chain,
                [
                    (other, polylines[j])
                    for j, other in enumerate(chains)
                    if j != i and other.layer == chain.layer
                ],
            ),
        )
        for i, chain in enumerate(chains)
    ]


def committed_energy(
    chains: Sequence[ChainInput],
    result: RunResult,
    params: EnergyParams,
) -> float:
    """The run energy of the returned shapes, each chain's in its field with
    the others."""
    polylines = [c.polyline for c in result.chains]
    return sum(
        total_energy(c.polyline, c.fixed, field, params)[0]
        for c, field in zip(result.chains, fields(chains, polylines), strict=True)
    )


def min_clearances(
    chains: Sequence[ChainInput], result: RunResult, params: EnergyParams
) -> list[float]:
    """Each chain's smallest clearance margin, with the other chains at their
    returned shapes."""
    polylines = [c.polyline for c in result.chains]
    return [
        float(clearances(p, field).min())
        for p, field in zip(polylines, fields(chains, polylines), strict=True)
    ]


def bumps() -> ChainsScenario:
    """Two chains side by side, each bumped away from the other."""
    free = FreeSpace()
    return ChainsScenario(
        "bumps",
        (
            selected("upper", "A", free, (0.0, 0.25), (5.0, 1.5), (10.0, 0.25)),
            selected("lower", "B", free, (0.0, -0.25), (5.0, -1.5), (10.0, -0.25)),
        ),
    )


class TestEnergy:
    def chains(self) -> tuple[ChainInput, ...]:
        free = FreeSpace()
        return (
            selected("A", "A", free, (0.0, 0.0), (1.0, 0.45), (2.0, 0.6), (3.0, 0.0)),
            selected("B", "B", free, (0.0, 1.0), (1.2, 0.8), (2.0, 1.0), (3.0, 1.0)),
        )

    def params(self) -> EnergyParams:
        return replace(scenarios.PARAMS, repulsion=1.0, falloff_range=0.5)

    def test_is_the_sum_of_each_chains_energy_against_the_others(self) -> None:
        chains = self.chains()
        polylines = [c.centreline.points for c in chains]
        masks = [c.fixed for c in chains]

        value, _ = layer_energy(chains, polylines, masks, self.params())

        expected = sum(
            total_energy(p, m, f, self.params())[0]
            for p, m, f in zip(polylines, masks, fields(chains, polylines), strict=True)
        )
        assert value == pytest.approx(expected, rel=SUM_ORDER_ROUNDING)

    def test_gradient_reaches_the_other_chains_vertices(self) -> None:
        chains = self.chains()
        polylines = [c.centreline.points.copy() for c in chains]
        masks = [c.fixed for c in chains]
        params = self.params()
        _, gradients = layer_energy(chains, polylines, masks, params)
        step = CENTRAL_STEP

        for i, j in ((0, 1), (0, 2), (1, 1), (1, 2)):
            for axis in (0, 1):
                shifted = [p.copy() for p in polylines]
                shifted[i][j, axis] += step
                up = layer_energy(chains, shifted, masks, params)[0]
                shifted[i][j, axis] -= 2 * step
                down = layer_energy(chains, shifted, masks, params)[0]
                numeric = (up - down) / (2 * step)
                assert gradients[i][j, axis] == pytest.approx(numeric, rel=CENTRAL_RTOL)
        # The chains are near enough for their repulsion to count.
        apart = [
            layer_energy([c], [p], [m], params)
            for c, p, m in zip(chains, polylines, masks, strict=True)
        ]
        for (_, gradient), together in zip(apart, gradients, strict=True):
            assert not np.allclose(gradient, together)

    def mixed(self) -> tuple[ChainInput, ...]:
        """`chains` with a chain of A's net crossing A twice and reaching
        into B's clearance, so that it sees B and not A."""
        crossing = selected(
            "A2", "A", FreeSpace(), (0.5, -0.5), (1.5, 0.7), (2.5, -0.5)
        )
        return (*self.chains(), crossing)

    def test_chains_of_one_net_add_nothing_to_each_other(self) -> None:
        a, _, crossing = self.mixed()
        chains = (a, crossing)
        polylines = [c.centreline.points for c in chains]
        masks = [c.fixed for c in chains]

        value, gradients = layer_energy(chains, polylines, masks, self.params())

        for chain, points, mask, gradient in zip(
            chains, polylines, masks, gradients, strict=True
        ):
            alone, alone_gradient = layer_energy(
                [chain], [points], [mask], self.params()
            )
            value -= alone
            np.testing.assert_allclose(
                gradient, alone_gradient[0], atol=SUM_ORDER_ROUNDING
            )
        assert value == pytest.approx(0.0, abs=SUM_ORDER_ROUNDING)

    def test_gradient_of_a_chain_midway_between_two_matches_finite_differences(
        self,
    ) -> None:
        """Three chains exactly EQUAL_PITCH apart: the middle one's points
        are as near to either neighbour, where the nearest alone would give
        the gradient of one side."""
        free = FreeSpace()
        xs = (0.0, 0.5, 1.0, 1.5, 2.0)
        chains = tuple(
            selected(net, net, free, *((x, k * EQUAL_PITCH) for x in xs))
            for k, net in enumerate("ABC")
        )
        polylines = [c.centreline.points.copy() for c in chains]
        masks = [c.fixed for c in chains]
        params = self.params()
        seen = seen_parts(chains, polylines)
        _, gradients = layer_energy(chains, polylines, masks, params, seen)
        step = CENTRAL_STEP

        for i in range(len(polylines)):
            for j in np.flatnonzero(~masks[i]):
                for axis in (0, 1):
                    shifted = [p.copy() for p in polylines]
                    shifted[i][j, axis] += step
                    up = layer_energy(chains, shifted, masks, params, seen)[0]
                    shifted[i][j, axis] -= 2 * step
                    down = layer_energy(chains, shifted, masks, params, seen)[0]
                    numeric = (up - down) / (2 * step)
                    assert gradients[i][j, axis] == pytest.approx(
                        numeric, rel=CENTRAL_RTOL, abs=CENTRAL_ATOL
                    )

    def test_gradient_with_chains_of_one_net_and_another(self) -> None:
        chains = self.mixed()
        polylines = [c.centreline.points.copy() for c in chains]
        masks = [c.fixed for c in chains]
        params = self.params()
        seen = seen_parts(chains, polylines)
        value, gradients = layer_energy(chains, polylines, masks, params, seen)
        alone = sum(
            layer_energy([c], [p], [m], params)[0]
            for c, p, m in zip(chains, polylines, masks, strict=True)
        )
        # B repels both chains of net A.
        assert value > alone
        step = CENTRAL_STEP

        for i in range(len(polylines)):
            for j in np.flatnonzero(~masks[i]):
                for axis in (0, 1):
                    shifted = [p.copy() for p in polylines]
                    shifted[i][j, axis] += step
                    up = layer_energy(chains, shifted, masks, params, seen)[0]
                    shifted[i][j, axis] -= 2 * step
                    down = layer_energy(chains, shifted, masks, params, seen)[0]
                    numeric = (up - down) / (2 * step)
                    assert gradients[i][j, axis] == pytest.approx(
                        numeric, rel=CENTRAL_RTOL, abs=CENTRAL_ATOL
                    )


def test_two_bumped_chains_go_straight_and_stay_apart() -> None:
    # Straight, they lie farther apart than their clearance asks.
    scenario = bumps()

    result = run(scenario)

    upper, lower = (c.polyline for c in result.chains)
    assert result.termination is Termination.CONVERGED
    for chain in result.chains:
        assert off_straight(chain.polyline) < STRAIGHT_TOLERANCE
    assert gap(upper, lower) >= scenarios.PAIR_INFLATION - INSIDE_TOLERANCE
    assert all(
        c >= -INSIDE_TOLERANCE
        for c in min_clearances(scenario.chains, result, scenario.params)
    )


@pytest.mark.parametrize(
    "scenario",
    [scenarios.squeeze(), scenarios.hooks(), scenarios.drape(), scenarios.tent()],
    ids=lambda s: s.name,
)
def test_chains_pulled_into_each_others_space_never_cross(
    scenario: ChainsScenario,
) -> None:
    result = run(scenario)

    a, b = (c.polyline for c in result.chains)
    assert result.termination is Termination.CONVERGED
    assert not LineString(a).intersects(LineString(b))
    assert gap(a, b) >= scenarios.PAIR_INFLATION - INSIDE_TOLERANCE
    assert sum(length(c.polyline) for c in result.chains) < sum(
        c.before.length for c in result.chains
    )


@pytest.mark.parametrize("apex", [4.0, 10.0])
def test_chains_racing_toward_each_other_head_on_stop_at_their_clearance(
    apex: float,
) -> None:
    # The arch's apex comes down onto the V hanging inside it while the V
    # flattens up toward it, the higher apex from farther and faster.
    free = FreeSpace()
    arch = selected("arch", "A", free, (0.0, 0.0), (5.0, apex), (10.0, 0.0))
    v = selected("V", "B", free, (4.0, 2.5), (5.0, 0.5), (6.0, 2.5))

    result = optimize_chains([arch, v], scenarios.PARAMS, COARSE, pair_gaps={})

    a, b = (c.polyline for c in result.chains)
    assert not LineString(a).intersects(LineString(b))
    assert gap(a, b) >= scenarios.PAIR_INFLATION - INSIDE_TOLERANCE
    assert y_at(a, 5.0) > y_at(b, 5.0)


@pytest.mark.parametrize("wrapped", [False, True], ids=["as run", "check wrapped"])
def test_bursts_stop_short_of_another_chain_s_clearance(
    monkeypatch: pytest.MonkeyPatch, wrapped: bool
) -> None:
    # The hinge is too weak to hold the chains apart: only the line search
    # rejecting every trial that enters the other chain's clearance does,
    # so the check after a burst has nothing to move back. A wrapper giving
    # the burst a check of its own, as the benchmark's timing does, leaves
    # the line search its check.
    if wrapped:
        real = optimize_module.run_burst

        def timed(
            objective: Objective,
            start: FloatArray,
            revert: Check,
            settings: OptimizerSettings,
            stop: Stop | None = None,
        ) -> Burst:
            return real(objective, start, lambda x: revert(x), settings, stop)

        monkeypatch.setattr(optimize_module, "run_burst", timed)
    scenario = scenarios.squeeze()
    params = replace(scenario.params, clearance_weight=0.1)

    result = optimize_chains(scenario.chains, params, ONE_SPACING, pair_gaps={})

    a, b = (c.polyline for c in result.chains)
    assert gap(a, b) >= scenarios.PAIR_INFLATION - INSIDE_TOLERANCE
    assert all(chain.rejected_edges == 0 for chain in result.chains)


PRESSED_SETTINGS = replace(COARSE, spacing=0.1, max_iterations=4, coarse_spacings=())
"""Fine enough that the arches' vertices near their pins lie deep inside
each other's clearance, at one spacing for the same reason: a coarse level
lays the drawn arches out with no vertex near enough to a pin to stay
inside."""


PRESSED_APART = 0.2
"""How far apart the arches' pins lie, mm: half their inflation."""


@pytest.mark.usefixtures("unrefused")
def test_arches_pinned_inside_each_others_clearance_go_no_deeper() -> None:
    # Near the pins the arches stay inside each other's clearance however
    # their middles move apart; they must not cut deeper than the pins.
    free = FreeSpace()
    pins = [((0.0, 0.0), (10.0, 0.0)), ((0.0, PRESSED_APART), (10.0, PRESSED_APART))]
    chains = [
        selected(net, net, free, first, (5.0, first[1] + 1.0), last)
        for net, (first, last) in zip("AB", pins, strict=True)
    ]

    result = optimize_chains(chains, scenarios.PARAMS, PRESSED_SETTINGS, pair_gaps={})

    for c in min_clearances(chains, result, scenarios.PARAMS):
        assert c >= PRESSED_APART - scenarios.PAIR_INFLATION - INSIDE_TOLERANCE


def test_a_chain_wrapped_around_an_obstacle_stays_on_its_side() -> None:
    topology = scenarios.topology()
    chain = selected("t", "N", topology.field, (-5.0, 0.0), (0.0, 2.0), (5.0, 0.0))

    (result,) = optimize_chains([chain], topology.params, COARSE, pair_gaps={}).chains

    assert y_at(result.polyline, 0.0) > 0.0
    assert clearances(result.polyline, topology.field).min() >= -INSIDE_TOLERANCE
    assert length(result.polyline) < length(chain.centreline.points)


PIN = (5.0, 1.0)


def test_pins_and_ends_stay_where_they_are() -> None:
    free = FreeSpace()
    points = np.array([(0.0, 0.0), (2.5, 2.0), PIN, (7.5, 2.0), (10.0, 0.0)])
    pinned = ChainInput(
        ChainCentreline(
            "pinned", "A", scenarios.PAIR_WIDTH, scenarios.PAIR_CLEARANCE, points
        ),
        "F.Cu",
        np.array([True, False, True, False, True]),
        free,
    )
    other = selected("other", "B", free, (0.0, -1.0), (5.0, -2.0), (10.0, -1.0))

    result = optimize_chains([pinned, other], scenarios.PARAMS, COARSE, pair_gaps={})

    for chain, given in zip(result.chains, (pinned, other), strict=True):
        kept = given.centreline.points[given.fixed]
        np.testing.assert_array_equal(chain.polyline[chain.fixed], kept)
        np.testing.assert_array_equal(chain.polyline[[0, -1]], kept[[0, -1]])
    assert np.all(result.chains[0].polyline == PIN, axis=1).sum() == 1


def kept_vertices(polyline: FloatArray, vertices: FloatArray) -> int:
    """How many of `vertices` `polyline` still has exactly."""
    return sum(bool(np.all(polyline == v, axis=1).any()) for v in vertices)


def test_a_dip_pressed_against_a_neighbour_s_clearance_ends_clear() -> None:
    scenario = scenarios.crowded()

    result = run(scenario)

    # B's dip pulls straight away from A; A, straight, may keep its vertex.
    _, b = result.chains
    assert (
        kept_vertices(b.polyline, np.array([scenarios.CROWDED_NEIGHBOUR_VERTEX])) == 0
    )
    for c in min_clearances(scenario.chains, result, scenario.params):
        assert c >= -INSIDE_TOLERANCE


CROSSED_DIP = 0.1
"""How far from A's centreline B's dip reaches, mm: inside their clearance."""


def test_chains_starting_inside_each_other_s_clearance_are_refused() -> None:
    a, b = scenarios.crowded().chains
    dipped = replace(
        b.centreline,
        points=np.array([(0.0, 1.0), (5.0, CROSSED_DIP), (10.0, 1.0)]),
    )

    found = refused(
        lambda: optimize_chains(
            [a, replace(b, centreline=dipped)], scenarios.PARAMS, COARSE, pair_gaps={}
        )
    )

    assert {(v.subject, v.obstacle) for v in found} == {("A", "B"), ("B", "A")}
    for v in found:
        assert v.required == pytest.approx(scenarios.PAIR_CLEARANCE)
        assert v.distance == pytest.approx(CROSSED_DIP - scenarios.PAIR_WIDTH)


TIGHT_WIDTH = 0.25
TIGHT_CLEARANCE = 0.2
TIGHT_PITCH = 0.43
"""0.02 mm closer than the tracks' width and clearance ask, mm."""
FAN_PITCH = 0.8
"""How far apart the tracks' pinned ends lie, clear of each other, mm."""


def tight_bus() -> list[ChainInput]:
    """Four tracks of as many nets, in free space, fanning in from their ends
    to run 5 mm side by side TIGHT_PITCH apart."""
    return [
        ChainInput(
            ChainCentreline(
                f"S{i}",
                f"S{i}",
                TIGHT_WIDTH,
                TIGHT_CLEARANCE,
                scenarios.path(
                    (0.0, FAN_PITCH * i),
                    (3.0, TIGHT_PITCH * i),
                    (8.0, TIGHT_PITCH * i),
                    (11.0, FAN_PITCH * i),
                ),
            ),
            "F.Cu",
            scenarios.endpoints_fixed(np.zeros(4)),
            FreeSpace(),
        )
        for i in range(4)
    ]


def test_a_bus_tighter_than_its_clearance_is_refused_between_neighbours() -> None:
    chains = tight_bus()

    found = refused(
        lambda: optimize_chains(chains, scenarios.PARAMS, COARSE, pair_gaps={})
    )

    neighbours = {(f"S{i}", f"S{i + 1}") for i in range(3)}
    assert {tuple(sorted((v.subject, v.obstacle))) for v in found} == neighbours
    for v in found:
        assert v.required == pytest.approx(TIGHT_CLEARANCE)
        # The deepest place is where the bus fans in, no farther apart than
        # its pitch.
        assert v.distance is not None
        assert v.distance <= TIGHT_PITCH - TIGHT_WIDTH + INSIDE_TOLERANCE


def on_layer(chain: ChainInput, layer: str) -> ChainInput:
    return replace(chain, layer=layer)


def test_time_limit_stops_in_the_burst_that_passes_it() -> None:
    scenario = bumps()
    back = on_layer(
        selected("back", "C", FreeSpace(), (0.0, 0.0), (5.0, 3.0), (10.0, 0.0)), "B.Cu"
    )
    chains = (*scenario.chains, back)
    limited = replace(ONE_SPACING, time_limit=0.5)

    result = optimize_chains(
        chains, scenario.params, limited, clock=Ticking(), pair_gaps={}
    )

    assert result.termination is Termination.TIME_LIMIT
    assert result.iterations == 1
    front = result.chains[:2]
    for chain in front:
        assert length(chain.polyline) < chain.before.length
    # Only the front layer had its burst; the back one keeps its drawn shape.
    drawn = LineString(back.centreline.points)
    kept = LineString(result.chains[2].polyline)
    assert kept.hausdorff_distance(drawn) < POSITION_ROUND_OFF


def recorded_bursts(monkeypatch: pytest.MonkeyPatch) -> list[Burst]:
    """The bursts the optimizer runs, as `run_burst` returns them."""
    bursts: list[Burst] = []
    real = optimize_module.run_burst

    def recording(
        objective: Objective,
        start: FloatArray,
        revert: Check,
        settings: OptimizerSettings,
        stop: Stop | None = None,
    ) -> Burst:
        burst = real(objective, start, revert, settings, stop)
        bursts.append(burst)
        return burst

    monkeypatch.setattr(optimize_module, "run_burst", recording)
    return bursts


STOPPED_AFTER = 25
"""Energy evaluations of `scenarios.drape` at one spacing after which a stop
turns true: inside a line search of its first burst, past its first
iterations, where the search would take four more trials."""


TIMED_QUESTIONS = 2
"""The questions the run asks of the time limit before a clock that ticks a
second a reading, from 0, passes a limit half a second short of them: the
run reads it when setup begins and ends, from when the limit counts, then at
each question."""


def test_a_time_limit_in_a_line_search_ends_the_burst_before_its_next_trial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = scenarios.drape()
    bursts = recorded_bursts(monkeypatch)
    start = _core.statistics().evaluations

    def evaluated() -> float:
        """A clock that moves only as the energy is evaluated."""
        return float(_core.statistics().evaluations - start)

    limited = replace(ONE_SPACING, time_limit=float(STOPPED_AFTER))

    result = optimize_chains(
        scenario.chains,
        scenario.params,
        limited,
        clock=evaluated,
        started=0.0,
        pair_gaps={},
    )

    assert evaluated() == STOPPED_AFTER
    (burst,) = bursts
    assert burst.cut
    assert result.termination is Termination.TIME_LIMIT
    # The cut burst's state passed the guard and is the best.
    for chain in result.chains:
        assert length(chain.polyline) < chain.before.length


SLOW_SETUP = 100.0
"""Seconds a setup takes, far past a limit of STOPPED_AFTER seconds."""


def test_a_burst_owed_past_the_limit_ends_after_its_first_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = scenarios.drape()
    bursts = recorded_bursts(monkeypatch)
    start = _core.statistics().evaluations

    def evaluated() -> float:
        """A clock that moves only as the energy is evaluated."""
        return float(_core.statistics().evaluations - start)

    # A limit of one evaluation runs out at the first trial of each level's
    # first burst: the coarsest's is cut there, and each later level's,
    # owed, runs past it.
    limited = replace(COARSE, time_limit=1.0)

    result = optimize_chains(
        scenario.chains,
        scenario.params,
        limited,
        clock=evaluated,
        started=0.0,
        pair_gaps={},
    )

    assert result.termination is Termination.TIME_LIMIT
    first, *owed = bursts
    assert (first.cut, first.iterations) == (True, 0)
    assert len(owed) == len(COARSE.coarse_spacings)
    for burst in owed:
        assert burst.cut
        assert burst.iterations == 1
        assert not burst.abnormal
    assert result.abnormal == ()
    # The owed bursts descended: the run ends at what they reached, not at
    # its inputs.
    for chain in result.chains:
        assert length(chain.polyline) < chain.before.length


def test_a_burst_owed_past_the_limit_that_ends_unmoved_owes_no_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every burst ends abnormally where it started, before any iteration;
    # the clock reads one second for each burst run.
    ran: list[Burst] = []

    def unmoved(
        objective: Objective,
        start: FloatArray,
        revert: Check,
        settings: OptimizerSettings,
        stop: Stop | None = None,
    ) -> Burst:
        ran.append(Burst(start.copy(), abnormal=True))
        return ran[-1]

    monkeypatch.setattr(optimize_module, "run_burst", unmoved)
    scenario = bumps()
    limited = replace(COARSE, time_limit=0.5)

    result = optimize_chains(
        scenario.chains,
        scenario.params,
        limited,
        clock=lambda: float(len(ran)),
        started=0.0,
        pair_gaps={},
    )

    # The limit runs out after each level's one burst: an owed burst that
    # took no step still counts as run, and the run hands over, then ends.
    assert result.termination is Termination.TIME_LIMIT
    assert not result.before_final_spacing
    assert len(ran) == len(COARSE.coarse_spacings) + 1


def test_time_limit_counts_from_when_optimizing_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = scenarios.drape()
    bursts = recorded_bursts(monkeypatch)
    start = _core.statistics().evaluations
    read: list[float] = []

    def slow_setup() -> float:
        """A clock that reads 0 when setup begins, SLOW_SETUP when it has
        ended, and then moves only as the energy is evaluated."""
        evaluated = _core.statistics().evaluations - start
        read.append(0.0 if not read else SLOW_SETUP + evaluated)
        return read[-1]

    limited = replace(ONE_SPACING, time_limit=float(STOPPED_AFTER))

    result = optimize_chains(
        scenario.chains,
        scenario.params,
        limited,
        clock=slow_setup,
        started=0.0,
        pair_gaps={},
    )

    assert result.termination is Termination.TIME_LIMIT
    (burst,) = bursts
    assert burst.cut
    assert burst.evaluations == STOPPED_AFTER


SET_UP = 2
"""The questions a stop is asked in the setup of `bumps`, before the run
asks the time limit too: after building its one problem, and after checking
where its copper starts."""


class Countdown:
    """A stop that answers true from its `calls`-th question on."""

    def __init__(self, calls: int) -> None:
        self.calls = calls
        self.asked = 0

    def __call__(self) -> bool:
        self.asked += 1
        return self.asked >= self.calls


def test_a_stop_keeps_the_best_state_and_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = bumps()
    clock = BurstClock(monkeypatch)

    result = optimize_chains(
        scenario.chains,
        scenario.params,
        COARSE,
        clock=clock,
        stop=lambda: clock.bursts >= 2,
        pair_gaps={},
    )

    assert result.termination is Termination.STOPPED
    assert result.iterations == clock.bursts == 2
    for chain in result.chains:
        assert length(chain.polyline) < chain.before.length


def test_a_stop_in_a_line_search_ends_the_burst_before_its_next_trial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = scenarios.drape()
    bursts = recorded_bursts(monkeypatch)
    start = _core.statistics().evaluations

    def evaluated() -> int:
        return _core.statistics().evaluations - start

    result = optimize_chains(
        scenario.chains,
        scenario.params,
        ONE_SPACING,
        stop=lambda: evaluated() >= STOPPED_AFTER,
        pair_gaps={},
    )

    assert evaluated() == STOPPED_AFTER
    (burst,) = bursts
    assert burst.cut
    assert result.termination is Termination.STOPPED
    # The burst's last accepted point passed the guard and is the best.
    for chain in result.chains:
        assert length(chain.polyline) < chain.before.length


def test_a_stop_after_the_last_problem_is_built_ends_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = bumps()
    bursts = recorded_bursts(monkeypatch)

    with pytest.raises(StoppedInSetupError):
        optimize_chains(
            scenario.chains,
            scenario.params,
            COARSE,
            stop=Countdown(SET_UP),
            pair_gaps={},
        )

    assert bursts == []


def test_a_stop_before_a_step_s_burst_runs_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = bumps()
    bursts = recorded_bursts(monkeypatch)

    # Its first SET_UP questions come in setup, the next as the first
    # step begins.
    result = optimize_chains(
        scenario.chains,
        scenario.params,
        COARSE,
        stop=Countdown(SET_UP + 1),
        pair_gaps={},
    )

    assert bursts == []
    assert result.termination is Termination.STOPPED


@pytest.mark.parametrize(
    ("stop_at", "first"),
    [
        # The clock passes the limit at the second question, after the stop
        # has said no twice; it says yes at the next.
        (SET_UP + 3, Termination.TIME_LIMIT),
        # The stop says yes at the second question, before the clock has
        # passed the limit; the clock passes it when the run reports.
        (SET_UP + 2, Termination.STOPPED),
    ],
)
def test_of_a_stop_and_a_time_limit_the_first_to_fire_is_reported(
    stop_at: int, first: Termination
) -> None:
    scenario = bumps()
    limited = replace(ONE_SPACING, time_limit=TIMED_QUESTIONS - 0.5)
    clock = Ticking()

    result = optimize_chains(
        scenario.chains,
        scenario.params,
        limited,
        clock=clock,
        started=0.0,
        stop=Countdown(stop_at),
        pair_gaps={},
    )

    assert result.termination is first
    assert clock.now > TIMED_QUESTIONS - 0.5


STALL_APART = 0.5
"""mm between `test_far_apart_copies_of_a_problem_take_as_long_as_it`'s
pinned chains: inside each other's falloff, so that they push apart."""
FAR_APART = 100.0
"""mm between copies of a problem: beyond any falloff, so that no copy sees
another."""
COPIES = 8


def far_copy(chain: ChainInput, k: int) -> ChainInput:
    """`chain` moved `k` times FAR_APART up, on a net of its own."""
    centreline = replace(
        chain.centreline,
        points=chain.centreline.points + np.array([0.0, k * FAR_APART]),
        net=f"{chain.centreline.net}{k}",
    )
    return replace(chain, centreline=centreline)


def test_far_apart_copies_of_a_problem_take_as_long_as_it() -> None:
    """Selecting unrelated chains with a problem does not keep it running:
    far-apart copies settle within one stall window of the problem alone.
    The chains push apart while their length barely changes, so the energy
    side of the stall rule settles them, and only the stall rule: nothing
    counts as unchanged."""
    params = replace(scenarios.PARAMS, repulsion=1.0, falloff_range=1.0)
    chains = tuple(
        selected(net, net, FreeSpace(), (0.0, y), (5.0, y), (10.0, y))
        for net, y in (("A", 0.0), ("B", STALL_APART))
    )
    settings = replace(ONE_SPACING, settled_change=0.0)
    copies = [*chains, *(far_copy(c, k) for k in range(1, COPIES) for c in chains)]

    alone = optimize_chains(chains, params, settings, pair_gaps={})
    together = optimize_chains(copies, params, settings, pair_gaps={})

    assert alone.termination is Termination.CONVERGED
    assert together.termination is Termination.CONVERGED
    assert together.iterations <= alone.iterations + settings.stall_window


def test_iteration_cap_ends_a_run_at_one_spacing() -> None:
    result = run(scenarios.hooks(), replace(ONE_SPACING, max_iterations=1))

    assert result.termination is Termination.ITERATION_CAP
    assert result.iterations == 1


@pytest.mark.parametrize(
    "scenario", [scenarios.tent(), scenarios.squeeze()], ids=lambda s: s.name
)
def test_capped_runs_return_one_state_that_never_gets_worse(
    scenario: ChainsScenario,
) -> None:
    # At one spacing, so that every cap's energy is measured on samples
    # alike: across levels, a finer one resolves the repulsion better and
    # may lengthen the route and raise the energy its samples give.
    energies: list[float] = []
    for cap in range(1, 5):
        result = run(scenario, replace(ONE_SPACING, max_iterations=cap))
        a, b = (c.polyline for c in result.chains)

        assert gap(a, b) >= scenarios.PAIR_INFLATION - INSIDE_TOLERANCE
        energies.append(committed_energy(scenario.chains, result, scenario.params))
    assert energies == sorted(energies, reverse=True)
    assert energies[-1] < energies[0]


COARSE_LEVELS = (1.2, 0.6)
"""Coarse spacings above COARSE's final 0.3 mm."""
LEVELS = (1.6, 0.4)
"""Coarse spacings above the default final 0.1 mm."""


@pytest.mark.parametrize("coarse", [(), COARSE_LEVELS], ids=["one spacing", "levels"])
def test_straight_chains_have_nothing_to_do(coarse: tuple[float, ...]) -> None:
    free = FreeSpace()
    chains = (
        selected("A", "A", free, (0.0, 0.0), (10.0, 0.0)),
        selected("B", "B", free, (0.0, 1.0), (10.0, 1.0)),
    )

    result = optimize_chains(
        chains, scenarios.PARAMS, replace(COARSE, coarse_spacings=coarse), pair_gaps={}
    )

    assert result.termination is Termination.NOTHING_TO_DO
    for chain, given in zip(result.chains, chains, strict=True):
        np.testing.assert_array_equal(chain.polyline, given.centreline.points)


def test_a_rerun_through_the_levels_commits_no_more_energy_than_its_input() -> None:
    # A rerun on converged output runs the coarse levels again, which must
    # not leave it worse. The drape's rerun still lowers its energy, so
    # that the levels have something to leave worse.
    scenario = scenarios.drape()
    settings = replace(COARSE, coarse_spacings=COARSE_LEVELS)
    first = run(scenario, settings)
    again = tuple(
        replace(
            given,
            centreline=replace(given.centreline, points=chain.polyline),
            fixed=chain.fixed,
        )
        for given, chain in zip(scenario.chains, first.chains, strict=True)
    )

    second = optimize_chains(again, scenario.params, settings, pair_gaps={})
    unchanged = optimize_chains(
        again, scenario.params, replace(settings, max_iterations=0), pair_gaps={}
    )

    def energy(of: RunResult) -> float:
        return committed_energy(again, of, scenario.params)

    assert second.termination is Termination.CONVERGED
    assert energy(second) < energy(unchanged)


BURST_BUDGET = 3
"""Bursts within which `bowed_among_many`'s long track goes taut at the
default levels, as a run stopped early still should."""
TAUT = 1e-3
"""mm longer than its solo length that the long track may end taut;
measured below 1e-5."""
LAID_OUT = 1e-6
"""Relative amount an edge may exceed the spacing it was laid out at, the
resampling's slack."""


def excess(result: RunResult) -> float:
    """How much longer than its solo length the long track of
    `scenarios.bowed_among_many` ends, mm."""
    return length(result.chains[0].polyline) - scenarios.BOWED_LENGTH


def stopped_after(
    monkeypatch: pytest.MonkeyPatch,
    scenario: ChainsScenario,
    settings: OptimizerSettings,
    bursts: int,
) -> RunResult:
    """A run of `scenario` that `stop` ends once it has run `bursts`."""
    clock = BurstClock(monkeypatch)
    return optimize_chains(
        scenario.chains,
        scenario.params,
        settings,
        stop=lambda: clock.bursts >= bursts,
        pair_gaps={},
    )


def test_a_long_track_among_many_goes_taut_within_a_few_bursts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # At the defaults: a run without --spacing goes through the levels.
    scenario = scenarios.bowed_among_many()

    result = stopped_after(monkeypatch, scenario, OptimizerSettings(), BURST_BUDGET)

    assert result.termination is Termination.STOPPED
    assert excess(result) < TAUT


def test_a_run_stopped_at_a_coarse_level_ends_at_the_final_spacing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Stopped after two bursts at 1.6 mm, the second handing over to 0.4 mm.
    scenario = scenarios.bowed_among_many()
    settings = OptimizerSettings(coarse_spacings=LEVELS)

    result = stopped_after(monkeypatch, scenario, settings, 2)

    assert result.termination is Termination.STOPPED
    assert result.before_final_spacing
    for chain in result.chains:
        edges = np.linalg.norm(np.diff(chain.polyline, axis=0), axis=1)
        assert edges.max() <= settings.spacing * (1 + LAID_OUT)
    unchanged = run(scenario, replace(settings, max_iterations=0))

    def energy(of: RunResult) -> float:
        return committed_energy(scenario.chains, of, scenario.params)

    assert energy(result) < energy(unchanged)


def test_a_free_track_beside_a_pressed_bus_goes_taut_with_coarse_levels() -> None:
    # A coarse burst's long steps may leave the bus's corner in the next
    # track's clearance, and the guard then puts the bus back; the free
    # track keeps its progress all the same.
    scenario = scenarios.bowed_beside_bus()

    result = run(scenario, OptimizerSettings(coarse_spacings=LEVELS))

    assert result.termination is Termination.CONVERGED
    assert excess(result) < TAUT
    bus = [c.polyline for c in result.chains[1:]]
    for a, b in itertools.pairwise(bus):
        assert gap(a, b) >= scenarios.PAIR_INFLATION - INSIDE_TOLERANCE


REPEAT_DRIFT = 0.06
"""How far a rerun on a converged result may move it, mm: well under a
track's width, so that it does not show on the board."""


def test_an_optimised_layout_converges_again_almost_unchanged() -> None:
    scenario = scenarios.squeeze()
    first = run(scenario)
    again = tuple(
        replace(
            given,
            centreline=replace(given.centreline, points=chain.polyline),
            fixed=chain.fixed,
        )
        for given, chain in zip(scenario.chains, first.chains, strict=True)
    )

    second = optimize_chains(again, scenario.params, COARSE, pair_gaps={})

    assert second.termination in (Termination.CONVERGED, Termination.NOTHING_TO_DO)
    for before, chain in zip(first.chains, second.chains, strict=True):
        assert (
            LineString(chain.polyline).hausdorff_distance(LineString(before.polyline))
            < REPEAT_DRIFT
        )


def test_chains_of_one_net_closer_than_their_range_do_not_push_apart() -> None:
    # Both wrap the disc as each would alone, so they overlap over its top.
    scenario = scenarios.same_net_wrap()

    result = run(scenario)

    assert result.termination is Termination.CONVERGED
    for chain, given in zip(result.chains, scenario.chains, strict=True):
        (alone,) = optimize_chains(
            [given], scenario.params, COARSE, pair_gaps={}
        ).chains
        assert (
            LineString(chain.polyline).hausdorff_distance(LineString(alone.polyline))
            < 10 * COARSE.settled_change
        )
    inner, outer = (c.polyline for c in result.chains)
    assert gap(inner, outer) < scenarios.PAIR_WIDTH / 2


def test_a_chain_passes_through_a_chain_of_its_net() -> None:
    # Of another net, the arch would drape over the bar.
    free = FreeSpace()
    arch = selected("arch", "N", free, (0.0, 0.0), (5.0, 3.0), (10.0, 0.0))
    bar = selected("bar", "N", free, (3.0, 1.0), (7.0, 1.0))

    result = optimize_chains([arch, bar], scenarios.PARAMS, COARSE, pair_gaps={})

    assert result.termination is Termination.CONVERGED
    assert off_straight(result.chains[0].polyline) < STRAIGHT_TOLERANCE


SIDE_BY_SIDE = scenarios.PAIR_INFLATION - 0.1
"""mm between the centrelines of two straight tracks drawn side by side,
inside the clearance two tracks of different nets keep."""


def side_by_side(net: str, other_net: str) -> RunResult:
    """A straight track of `net` and a shorter one of `other_net` beside its
    middle, `SIDE_BY_SIDE` apart."""
    free = FreeSpace()
    chains = [
        selected("track", net, free, (0.0, 0.0), (5.0, 0.0), (10.0, 0.0)),
        selected("bar", other_net, free, (4.0, SIDE_BY_SIDE), (6.0, SIDE_BY_SIDE)),
    ]
    return optimize_chains(chains, scenarios.PARAMS, COARSE, pair_gaps={})


def test_tracks_of_a_diff_pair_s_two_nets_are_not_pushed_apart() -> None:
    result = side_by_side("USB_D+", "USB_D-")

    first = result.chains[0].polyline
    assert abs(y_at(first, 5.0)) < COARSE.settled_change


def test_a_diff_pair_s_track_keeps_clear_of_a_third_net() -> None:
    found = refused(lambda: side_by_side("USB_D+", "GND"))

    assert ("track", "bar") in {(v.subject, v.obstacle) for v in found}


def re_extracted(scenario: ChainsScenario, result: RunResult) -> list[ChainInput]:
    """The chains of `result`, simplified and committed as straight tracks
    and extracted again, as a second run takes them, each with its
    scenario's field."""
    simplified = simplify_chains(scenario.chains, result)
    segments = [
        Segment(
            f"{k}.{i}",
            (round(a[0] * NM_PER_MM), round(a[1] * NM_PER_MM)),
            (round(b[0] * NM_PER_MM), round(b[1] * NM_PER_MM)),
            round(given.centreline.width * NM_PER_MM),
            given.layer,
            given.centreline.net,
        )
        for k, (given, polyline) in enumerate(
            zip(scenario.chains, simplified, strict=True)
        )
        for i, (a, b) in enumerate(itertools.pairwise(snapped_points(polyline)))
    ]
    extracted = sorted(
        extract_chains(segments, frame=BOARD_FRAME),
        key=lambda c: int(c.segment_ids[0].split(".")[0]),
    )
    return [
        ChainInput(
            replace(given.centreline, points=np.array(c.points)),
            given.layer,
            np.array(c.pinned),
            given.field,
        )
        for given, c in zip(scenario.chains, extracted, strict=True)
    ]


SNAPPED = 1e-6
"""A nanometre, mm: snapping to KiCad's integer nanometres moves a point by
less."""


def test_chains_of_one_net_left_overlapping_are_extracted_without_pins() -> None:
    scenario = scenarios.same_net_wrap()
    result = run(scenario)

    again = re_extracted(scenario, result)

    inner, outer = (c.centreline.points for c in again)
    assert gap(inner, outer) < scenarios.PAIR_WIDTH / 2
    for chain in again:
        assert chain.fixed[0] and chain.fixed[-1]
        assert not chain.fixed[1:-1].any()


def test_a_crossing_a_run_makes_neither_pins_nor_joins_on_extraction() -> None:
    # The arch comes down through the bar's middle, far from its ends.
    free = FreeSpace()
    scenario = ChainsScenario(
        "arch-through-bar",
        (
            selected("arch", "N", free, (0.0, 0.0), (5.0, 3.0), (10.0, 0.0)),
            selected("bar", "N", free, (5.0, -0.5), (5.0, 1.5)),
        ),
    )
    result = run(scenario)
    arch, bar = (c.polyline for c in result.chains)
    assert LineString(arch).crosses(LineString(bar))

    again = re_extracted(scenario, result)

    assert len(again) == 2
    for chain, given in zip(again, result.chains, strict=True):
        np.testing.assert_allclose(
            chain.centreline.points[[0, -1]], given.polyline[[0, -1]], atol=SNAPPED
        )
        assert chain.fixed[0] and chain.fixed[-1]
        assert not chain.fixed[1:-1].any()


def test_a_second_run_moves_chains_of_one_net_left_overlapping_apart() -> None:
    # Without the disc each straightens to its own ends, 0.4 mm apart.
    scenario = scenarios.same_net_wrap()
    again = [
        replace(c, field=FreeSpace()) for c in re_extracted(scenario, run(scenario))
    ]

    result = optimize_chains(again, scenario.params, COARSE, pair_gaps={})

    for chain in result.chains:
        assert off_straight(chain.polyline) < STRAIGHT_TOLERANCE


def test_chains_of_one_net_on_different_layers_are_taken() -> None:
    inner, outer = scenarios.same_net_wrap().chains

    result = optimize_chains(
        [inner, on_layer(outer, "B.Cu")], scenarios.PARAMS, COARSE, pair_gaps={}
    )

    assert result.termination is Termination.CONVERGED


def test_chains_on_different_layers_do_not_interact() -> None:
    free = FreeSpace()
    across = selected("A", "A", free, (0.0, 0.0), (5.0, 2.0), (10.0, 0.0))
    along = on_layer(
        selected("B", "B", free, (5.0, -2.0), (7.0, 1.0), (5.0, 4.0)), "B.Cu"
    )

    result = optimize_chains([across, along], scenarios.PARAMS, COARSE, pair_gaps={})

    # Crossing in plan, each would bend away from the other if it saw it.
    for chain in result.chains:
        assert off_straight(chain.polyline) < STRAIGHT_TOLERANCE


def test_endpoints_must_be_fixed() -> None:
    chain = selected("A", "A", FreeSpace(), (0.0, 0.0), (5.0, 1.0), (10.0, 0.0))
    loose = replace(chain, fixed=np.array([True, False, False]))

    with pytest.raises(ValueError, match="endpoints"):
        optimize_chains([loose], scenarios.PARAMS, COARSE, pair_gaps={})


def test_an_end_free_on_its_own_shrinks_onto_the_fixed_one() -> None:
    # A chain end inside a via's ring may be loose with no other chain
    # there (`chain.Chain.loose_inside`).
    chain = selected("A", "A", FreeSpace(), (0.0, 0.0), (5.0, 1.0), (10.0, 0.0))
    free = replace(chain, fixed=np.array([False, False, True]), free_ends=((0.0, 0.0),))

    result = optimize_chains([free], scenarios.PARAMS, COARSE, pair_gaps={})

    (shrunk,) = result.chains
    assert np.allclose(shrunk.polyline, (10.0, 0.0))


def test_a_problem_whose_bursts_all_fail_gives_up_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = optimize_module.run_burst
    bursts: list[Burst] = []

    def failing(
        objective: Objective,
        start: FloatArray,
        revert: Check,
        settings: OptimizerSettings,
        stop: Stop | None = None,
    ) -> Burst:
        burst = real(objective, start, revert, settings, stop)
        bursts.append(burst)
        return replace(burst, abnormal=True)

    monkeypatch.setattr(optimize_module, "run_burst", failing)
    scenario = bumps()

    result = run(scenario)

    every = all_abnormal_bursts(COARSE)
    assert result.iterations == len(bursts) == every
    assert result.gave_up == (("the chains on F.Cu", MAX_ABNORMAL_BURSTS),)
    assert result.abnormal == (("the chains on F.Cu", every),)
    # The bursts were taken: the run lowered the energy, but did not converge.
    assert result.termination is Termination.GAVE_UP
    for chain in result.chains:
        assert length(chain.polyline) < chain.before.length


LAID_OUT_SPACING = 0.25
"""A spacing that divides 5 mm."""


def test_a_problem_whose_bursts_all_fail_without_moving_gives_up_at_its_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(
        objective: Objective,
        start: FloatArray,
        revert: Check,
        settings: OptimizerSettings,
        stop: Stop | None = None,
    ) -> Burst:
        return Burst(start.copy(), abnormal=True)

    monkeypatch.setattr(optimize_module, "run_burst", failing)
    # Legs of 5 mm, which LAID_OUT_SPACING splits evenly; every level keeps
    # the apex.
    chain = selected("V", "A", FreeSpace(), (0.0, 0.0), (4.0, 3.0), (8.0, 0.0))
    settings = replace(COARSE, spacing=LAID_OUT_SPACING)

    result = optimize_chains([chain], scenarios.PARAMS, settings, pair_gaps={})

    # No burst descended at a coarse level, so the run ends at its inputs.
    assert result.iterations == all_abnormal_bursts(settings)
    assert result.termination is Termination.GAVE_UP


def test_a_normal_burst_ends_an_abnormal_streak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = optimize_module.run_burst
    bursts: list[Burst] = []

    def second_normal(
        objective: Objective,
        start: FloatArray,
        revert: Check,
        settings: OptimizerSettings,
        stop: Stop | None = None,
    ) -> Burst:
        burst = real(objective, start, revert, settings, stop)
        bursts.append(burst)
        return replace(burst, abnormal=len(bursts) != 2)

    monkeypatch.setattr(optimize_module, "run_burst", second_normal)

    # The normal burst does not settle the problem at this settled change.
    result = run(bumps(), replace(ONE_SPACING, settled_change=3e-4))

    # One abnormal burst, a normal one, then a full streak.
    assert result.iterations == len(bursts) == MAX_ABNORMAL_BURSTS + 2
    assert result.gave_up == (("the chains on F.Cu", MAX_ABNORMAL_BURSTS),)


def test_an_abnormal_burst_s_last_check_is_not_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found: list[int] = []

    def through_the_disc(
        objective: Objective,
        start: FloatArray,
        revert: Check,
        settings: OptimizerSettings,
        stop: Stop | None = None,
    ) -> Burst:
        candidate = start.copy()
        candidate[1::2] += 1.0
        found.append(revert(candidate))
        return Burst(candidate, abnormal=True)

    monkeypatch.setattr(optimize_module, "run_burst", through_the_disc)
    chain = selected("a", "A", Disc(5.0, 1.0, 0.5), (0.0, 0.0), (5.0, 0.0), (10.0, 0.0))

    result = optimize_chains([chain], scenarios.PARAMS, COARSE, pair_gaps={})

    assert found and all(crossings > 0 for crossings in found)
    assert result.chains[0].rejected_edges == 0


PROGRESS_LINE = re.compile(
    r"^(DEBUG|INFO) Iteration (\d+), (\d+\.\d) s: length \d+\.\d{3} mm, "
    r"energy -?\d+\.\d{3}, largest change \d\.\d{2}e[-+]\d+ mm$"
)


def progress(log: list[str]) -> list[tuple[str, int, float]]:
    lines = [line.strip() for line in log if " Iteration " in line]
    matches = [PROGRESS_LINE.match(line) for line in lines]
    assert all(matches), lines
    return [(m[1], int(m[2]), float(m[3])) for m in matches if m]


def test_progress_is_logged_after_every_iteration(log: list[str]) -> None:
    result = optimize_chains(
        bumps().chains, scenarios.PARAMS, COARSE, clock=Ticking(step=0.0), pair_gaps={}
    )

    lines = progress(log)
    assert [iteration for _, iteration, _ in lines] == list(
        range(1, result.iterations + 1)
    )
    assert {level for level, _, _ in lines} == {"DEBUG"}


def test_progress_at_info_comes_at_most_once_per_interval(log: list[str]) -> None:
    clock = Ticking(step=PROGRESS_INTERVAL / 2)

    optimize_chains(
        scenarios.squeeze().chains, scenarios.PARAMS, COARSE, clock=clock, pair_gaps={}
    )

    levels = [level for level, _, _ in progress(log)]
    assert "INFO" in levels
    assert all(not (a == "INFO" and b == "INFO") for a, b in itertools.pairwise(levels))


LOGGED_ENERGY = re.compile(r"energy (-?\d+\.\d{3})")


def test_progress_is_handed_over_after_every_iteration(
    log: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    records: list[Progress] = []

    result = optimize_chains(
        bumps().chains,
        scenarios.PARAMS,
        COARSE,
        # A second a burst, and one problem: a second an iteration.
        clock=BurstClock(monkeypatch),
        on_progress=records.append,
        pair_gaps={},
    )

    assert [r.iteration for r in records] == list(range(result.iterations + 1))
    assert [r.elapsed for r in records] == [float(r.iteration) for r in records]
    logged = [line for line in log if " Iteration " in line]
    for record, line in zip(records[1:], logged, strict=True):
        energy = LOGGED_ENERGY.search(line)
        assert energy is not None
        assert f"{record.energy:.3f}" == energy[1]


@pytest.mark.parametrize(
    "scenario",
    [scenarios.channel_pair(), scenarios.tent(), scenarios.squeeze()],
    ids=lambda s: s.name,
)
def test_chains_end_clear_of_each_other_and_their_obstacles(
    scenario: ChainsScenario,
) -> None:
    result = run(scenario)

    assert all(
        c >= -INSIDE_TOLERANCE
        for c in min_clearances(scenario.chains, result, scenario.params)
    )


EQUAL_MARGINS = 0.05
"""How much the margins to the walls and between the chains may differ, mm:
a quarter of a track's width, too little to see as one side favoured."""


@pytest.fixture(scope="module")
def channel_pair() -> RunResult:
    return run(scenarios.channel_pair())


class TestChannelPair:
    def test_converges(self, channel_pair: RunResult) -> None:
        assert channel_pair.termination is Termination.CONVERGED

    def test_chains_share_the_channel_with_equal_margins(
        self, channel_pair: RunResult
    ) -> None:
        upper, lower = (c.polyline for c in channel_pair.chains)
        for x in (8.0, 10.0, 12.0):
            a, b = y_at(upper, x), y_at(lower, x)
            to_wall = scenarios.CHANNEL_HALF_GAP - a, scenarios.CHANNEL_HALF_GAP + b
            between = a - b - scenarios.PAIR_INFLATION
            assert to_wall[0] == pytest.approx(between, abs=EQUAL_MARGINS)
            assert to_wall[1] == pytest.approx(between, abs=EQUAL_MARGINS)


CORNER_PARAMS = replace(scenarios.PARAMS, repulsion=0.5)
SQUEEZED_WIDTH = 0.2
SQUEEZED_OFF = 0.6
"""How far outside the pad's corner the pressed track is drawn, mm."""
PRESSING_GAP = 0.4
"""How far past their clearance the pressing track is drawn outside it, mm."""


def around_the_corner(name: str, width: float, off: float) -> ChainInput:
    """A track `width` wide, pinned at both ends, drawn around the top right
    corner of a 2 mm pad at (1, 0), `off` mm outside it."""
    inflation = scenarios.PAIR_CLEARANCE + width / 2
    pad = Box(0.0, -1.0, 1.0 + inflation, 1.0 + inflation, corner_radius=inflation)
    corner = (1.0 + off, off)
    return selected(
        name, name, pad, (-3.0, off), corner, (corner[0], -4.0), width=width
    )


def corner_gap(*pressing: float) -> float:
    """The least gap past its clearance between the pad and a track around
    its corner, pressed by a track of each width in `pressing` outside it."""
    squeezed = around_the_corner("A", SQUEEZED_WIDTH, SQUEEZED_OFF)
    others = [
        around_the_corner(
            "B",
            width,
            SQUEEZED_OFF
            + (SQUEEZED_WIDTH + width) / 2
            + scenarios.PAIR_CLEARANCE
            + PRESSING_GAP,
        )
        for width in pressing
    ]

    result = optimize_chains(
        (squeezed, *others), CORNER_PARAMS, COARSE, (), pair_gaps={}
    )

    assert result.termination is Termination.CONVERGED
    gap = float(clearances(result.chains[0].polyline, squeezed.field).min())
    assert gap >= -INSIDE_TOLERANCE
    return gap


def test_a_track_around_a_pad_corner_keeps_margin_alone_and_lightly_pressed() -> None:
    alone = corner_gap()
    pressed = corner_gap(SQUEEZED_WIDTH)

    assert alone > pressed > CORNER_PARAMS.standoff


def test_a_track_around_a_pad_corner_gives_way_to_heavier_tracks_to_clearance() -> None:
    # Each wider pressing track weighs more by its width.
    gaps = [corner_gap(width) for width in (SQUEEZED_WIDTH, 1.0, 3.0)]

    assert gaps == sorted(gaps, reverse=True)
    assert gaps[-1] <= CORNER_PARAMS.standoff


WIDTH_CHANGE_LENGTH = math.dist((0.0, 0.0), scenarios.WIDTH_CHANGE_END)


def test_a_width_change_moves_its_junction_onto_the_straight_line() -> None:
    scenario = scenarios.width_change()

    result = run(scenario)

    assert result.termination is Termination.CONVERGED
    wide, narrow = result.chains
    np.testing.assert_array_equal(wide.polyline[-1], narrow.polyline[0])
    assert not wide.fixed[-1] and not narrow.fixed[0]
    assert (
        off_straight(np.vstack([wide.polyline, narrow.polyline])) < STRAIGHT_TOLERANCE
    )
    total = sum(length(c.polyline) for c in result.chains)
    assert total == pytest.approx(WIDTH_CHANGE_LENGTH, abs=REPORTED)


def test_without_a_time_limit_the_clock_changes_nothing() -> None:
    scenario = scenarios.uneven_channel_pair()

    timed = optimize_chains(
        scenario.chains, scenario.params, COARSE, clock=Ticking(), pair_gaps={}
    )
    plain = run(scenario)

    assert timed.termination is plain.termination is Termination.CONVERGED
    assert timed.iterations == plain.iterations
    for a, b in zip(timed.chains, plain.chains, strict=True):
        np.testing.assert_array_equal(a.polyline, b.polyline)


def test_a_run_that_settles_on_the_burst_past_the_limit_has_converged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = scenarios.uneven_channel_pair()
    clock = BurstClock(monkeypatch)
    plain = optimize_chains(
        scenario.chains, scenario.params, COARSE, clock=clock, pair_gaps={}
    )
    bursts = clock.bursts
    clock.bursts = 0
    # The limit passes during the last burst, after which the problem settles.
    limited = replace(COARSE, time_limit=bursts - 0.5)

    result = optimize_chains(
        scenario.chains,
        scenario.params,
        limited,
        clock=clock,
        started=0.0,
        pair_gaps={},
    )

    assert plain.termination is result.termination is Termination.CONVERGED
    assert result.iterations == plain.iterations


JUNCTION_SETTINGS = OptimizerSettings(
    spacing=0.3, settled_change=0.002, burst_maxiter=60
)
PAD = (10.0, 0.0)
LEG = 10.0
BOW = 0.5
DEPARTURE = 1.0
"""Degrees a branch may leave a pad off its own straight line: too little
to see on the board."""
JUNCTION_PLACE = 0.05
"""mm a junction may lie from where its branches meet at equal angles: a
quarter of a track's width."""
JUNCTION_ANGLE = 2.0
"""Degrees the angles between branches at a junction may differ from
equal: too little to see on the board."""


def heading(points: FloatArray, at: int, toward: int) -> float:
    """The direction from vertex `at` to vertex `toward`, degrees."""
    dx, dy = points[toward] - points[at]
    return math.degrees(math.atan2(dy, dx))


@pytest.mark.parametrize("angle", [30.0, 10.0])
def test_chains_of_one_net_meeting_at_a_pad_depart_at_their_own_angles(
    angle: float,
) -> None:
    # Near the pad each leaves the other out as far as it lies within their
    # half widths plus the reach; farther at a sharper angle.
    turn = math.radians(angle)
    far = (PAD[0] - LEG * math.cos(turn), LEG * math.sin(turn))
    bow = (
        (PAD[0] + far[0]) / 2 + BOW * math.sin(turn),
        far[1] / 2 + BOW * math.cos(turn),
    )
    a = selected("A", "N", FreeSpace(), (0.0, 0.0), (5.0, -BOW), PAD)
    b = selected("B", "N", FreeSpace(), PAD, bow, far)

    result = optimize_chains([a, b], scenarios.PARAMS, JUNCTION_SETTINGS, pair_gaps={})

    assert result.termination is Termination.CONVERGED
    for chain, clearance in zip(
        result.chains, min_clearances([a, b], result, scenarios.PARAMS), strict=True
    ):
        assert clearance >= -INSIDE_TOLERANCE
        assert length(chain.polyline) < chain.before.length
    first, second = (c.polyline for c in result.chains)
    np.testing.assert_array_equal(first[-1], PAD)
    np.testing.assert_array_equal(second[0], PAD)
    assert heading(first, -1, 0) == pytest.approx(180.0, abs=DEPARTURE)
    assert heading(second, 0, -1) == pytest.approx(180.0 - angle, abs=DEPARTURE)


TOUCH = (5.0, 0.0)
STUB_TIP = (5.0, -0.1)


def test_chains_of_one_net_touching_mid_chain_do_not_repel() -> None:
    # The stub's end lies in the bar's copper at its pinned vertex TOUCH, and
    # each starts with vertices next to the touch, inside the other's copper.
    bar_points = np.array(
        [
            (0.0, 0.0),
            (2.5, 0.5),
            (4.95, 0.0),
            TOUCH,
            (5.05, 0.0),
            (7.5, 0.5),
            (10.0, 0.0),
        ]
    )
    bar = ChainInput(
        ChainCentreline(
            "bar", "N", scenarios.PAIR_WIDTH, scenarios.PAIR_CLEARANCE, bar_points
        ),
        "F.Cu",
        np.array([True, False, False, True, False, False, True]),
        FreeSpace(),
    )
    stub = selected(
        "stub", "N", FreeSpace(), (5.0, -3.0), (5.5, -1.5), (5.0, -0.15), STUB_TIP
    )

    result = optimize_chains([bar, stub], scenarios.PARAMS, COARSE, pair_gaps={})

    assert result.termination is Termination.CONVERGED
    for chain, clearance in zip(
        result.chains,
        min_clearances([bar, stub], result, scenarios.PARAMS),
        strict=True,
    ):
        assert clearance >= -INSIDE_TOLERANCE
        assert length(chain.polyline) < chain.before.length
    assert np.all(result.chains[0].polyline == TOUCH, axis=1).sum() == 1


def branch(
    description: str,
    junction: tuple[float, float],
    *vertices: tuple[float, float],
    width: float = scenarios.PAIR_WIDTH,
    field: ObstacleField | None = None,
) -> ChainInput:
    """A chain of net N from a loose end at `junction` through `vertices`."""
    chain = selected(
        description, "N", FreeSpace() if field is None else field, junction, *vertices
    )
    fixed = chain.fixed.copy()
    fixed[0] = False
    return replace(
        chain, centreline=replace(chain.centreline, width=width), fixed=fixed
    )


def junction_of(result: RunResult) -> FloatArray:
    """The point every chain of `result` starts at, asserting they all do."""
    starts = [c.polyline[0] for c in result.chains]
    for start in starts:
        np.testing.assert_array_equal(start, starts[0])
    assert not any(c.fixed[0] for c in result.chains)
    return starts[0]


def angles_at_junction(result: RunResult) -> list[float]:
    """The angles between neighbouring branches where they leave the
    junction, degrees, sorted."""
    headings = sorted(heading(c.polyline, 0, 1) % 360.0 for c in result.chains)
    return sorted(
        (b - a) % 360.0 for a, b in itertools.pairwise([*headings, headings[0]])
    )


def fermat_tee(
    widths: Sequence[float] = (scenarios.PAIR_WIDTH,) * 3,
) -> list[ChainInput]:
    """Three bowed branches from scenarios.FERMAT_START to the corners of
    scenarios.FERMAT_ENDS."""
    start = scenarios.FERMAT_START
    first, second, third = scenarios.FERMAT_ENDS
    return [
        branch("A", start, (0.5, -0.5), first, width=widths[0]),
        branch("B", start, (5.0, -1.0), second, width=widths[1]),
        branch("C", start, (2.0, 4.0), third, width=widths[2]),
    ]


MIXED = (0.2, 0.4, 0.3)
"""Branch widths, mm, whose weights by width, 1, 2 and 1.5, each fall
short of the other two's sum, so that their junction stays inside the
tee."""


@pytest.mark.parametrize(
    ("widths", "weight_by_width"),
    [((0.2, 0.2, 0.2), True), (MIXED, False)],
    ids=["even", "mixed-equal-weight"],
)
def test_a_tee_moves_its_junction_to_where_the_branches_meet_at_120_degrees(
    widths: tuple[float, float, float], weight_by_width: bool
) -> None:
    chains = fermat_tee(widths)
    settings = replace(JUNCTION_SETTINGS, weight_by_width=weight_by_width)

    result = optimize_chains(chains, scenarios.PARAMS, settings, pair_gaps={})

    assert result.termination is Termination.CONVERGED
    np.testing.assert_allclose(
        junction_of(result), scenarios.FERMAT_POINT, atol=JUNCTION_PLACE
    )
    assert angles_at_junction(result) == pytest.approx([120.0] * 3, abs=JUNCTION_ANGLE)
    assert all(
        c >= -INSIDE_TOLERANCE for c in min_clearances(chains, result, scenarios.PARAMS)
    )
    for chain, given in zip(result.chains, chains, strict=True):
        np.testing.assert_array_equal(chain.polyline[-1], given.centreline.points[-1])


def test_weighed_by_width_a_tee_s_branches_pull_its_junction_in_balance() -> None:
    chains = fermat_tee(MIXED)

    result = optimize_chains(chains, scenarios.PARAMS, JUNCTION_SETTINGS, pair_gaps={})

    assert result.termination is Termination.CONVERGED
    junction = junction_of(result)
    weights = [w / min(MIXED) for w in MIXED]
    pulls: list[FloatArray] = [
        w * (c.polyline[1] - junction) / np.linalg.norm(c.polyline[1] - junction)
        for w, c in zip(weights, result.chains, strict=True)
    ]
    # Each branch pulls the junction as hard as it weighs; turned by
    # JUNCTION_ANGLE, the heaviest would leave this much unbalanced.
    assert np.linalg.norm(np.sum(pulls, axis=0)) < max(weights) * math.radians(
        JUNCTION_ANGLE
    )
    # Not where equal weights meet.
    assert np.linalg.norm(junction - scenarios.FERMAT_POINT) > JUNCTION_PLACE


def test_a_star_of_four_branches_meets_in_the_middle() -> None:
    corners = ((-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0))
    start = (1.0, 0.5)
    chains = [
        branch(f"arm {k}", start, (x / 2 + y / 4, y / 2 - x / 4), (x, y))
        for k, (x, y) in enumerate(corners)
    ]

    result = optimize_chains(chains, scenarios.PARAMS, JUNCTION_SETTINGS, pair_gaps={})

    assert result.termination is Termination.CONVERGED
    np.testing.assert_allclose(junction_of(result), (0.0, 0.0), atol=JUNCTION_PLACE)
    assert angles_at_junction(result) == pytest.approx([90.0] * 4, abs=JUNCTION_ANGLE)


def test_a_junction_on_a_pad_stays_where_it_is() -> None:
    # Extraction pins a junction that a pad covers: the branches arrive with
    # that end fixed and meet at a pinned touch.
    chains = [
        replace(c, fixed=c.fixed | (np.arange(len(c.fixed)) == 0)) for c in fermat_tee()
    ]

    result = optimize_chains(chains, scenarios.PARAMS, JUNCTION_SETTINGS, pair_gaps={})

    assert result.termination is Termination.CONVERGED
    for chain, clearance in zip(
        result.chains, min_clearances(chains, result, scenarios.PARAMS), strict=True
    ):
        np.testing.assert_array_equal(chain.polyline[0], scenarios.FERMAT_START)
        assert chain.fixed[0]
        assert clearance >= -INSIDE_TOLERANCE
        assert length(chain.polyline) < chain.before.length


def test_simplified_and_snapped_branches_still_share_the_junction() -> None:
    chains = fermat_tee((0.2, 0.4, 0.3))
    result = optimize_chains(chains, scenarios.PARAMS, JUNCTION_SETTINGS, pair_gaps={})

    simplified = simplify_chains(chains, result)

    junction = junction_of(result)
    for polyline in simplified:
        np.testing.assert_array_equal(polyline[0], junction)
    assert len({snapped_points(p)[0] for p in simplified}) == 1


class TestJunctionEnergy:
    def params(self) -> EnergyParams:
        return replace(scenarios.PARAMS, repulsion=1.0, falloff_range=0.5)

    def test_straight_branches_pull_the_junction_along_themselves(self) -> None:
        # Straight branches meeting at right angles: only their lengths
        # count, and each pulls the junction straight along itself.
        chains = [
            branch("left", (0.0, 0.0), (-2.0, 0.0), (-4.0, 0.0)),
            branch("right", (0.0, 0.0), (2.0, 0.0), (4.0, 0.0)),
            branch("up", (0.0, 0.0), (0.0, 2.0), (0.0, 4.0)),
        ]
        polylines = [c.centreline.points for c in chains]
        masks = [np.array([False, False, True])] * 3

        value, gradients = layer_energy(chains, polylines, masks, self.params())

        assert value == pytest.approx(12.0, rel=SUM_ORDER_ROUNDING)
        for g, pull in zip(
            gradients, [(1.0, 0.0), (-1.0, 0.0), (0.0, -1.0)], strict=True
        ):
            np.testing.assert_allclose(g[0], pull, atol=SUM_ORDER_ROUNDING)

    def test_gradient_of_the_shared_junction_matches_finite_differences(
        self,
    ) -> None:
        # The middle branch swings back toward the first, which it does not
        # see, and passes a chain of another net, which it does.
        branches = [
            branch("A", (0.0, 0.0), (3.0, 0.0), (6.0, 0.0)),
            branch("B", (0.0, 0.0), (1.5, 1.5), (3.0, 0.55), (4.5, 1.5)),
            branch("C", (0.0, 0.0), (0.0, -3.0), (0.0, -6.0)),
        ]
        other = selected("D", "M", FreeSpace(), (1.5, 2.2), (3.0, 1.2), (4.5, 2.2))
        chains = [*branches, other]
        polylines = [c.centreline.points.copy() for c in chains]
        masks = [np.arange(len(p)) == len(p) - 1 for p in polylines[:3]]
        masks.append(other.fixed)
        params = self.params()
        seen = seen_parts(chains, polylines)
        value, gradients = layer_energy(chains, polylines, masks, params, seen)

        def apart(members: Sequence[ChainInput]) -> float:
            """The members, the first of `chains`, each alone."""
            n = len(members)
            return sum(
                layer_energy([c], [p], [m], params)[0]
                for c, p, m in zip(members, polylines[:n], masks[:n], strict=True)
            )

        assert layer_energy(branches, polylines[:3], masks[:3], params)[
            0
        ] == pytest.approx(apart(branches), rel=SUM_ORDER_ROUNDING)
        assert value > apart(chains)
        step = CENTRAL_STEP

        def moved(axis: int, by: float) -> float:
            shifted = [p.copy() for p in polylines]
            for p in shifted[:3]:
                p[0, axis] += by
            return layer_energy(chains, shifted, masks, params, seen)[0]

        for axis in (0, 1):
            numeric = (moved(axis, step) - moved(axis, -step)) / (2 * step)
            analytic = sum(g[0, axis] for g in gradients)
            assert analytic == pytest.approx(numeric, rel=CENTRAL_RTOL)


BUS_TRACKS = 10
BUS_STRAIGHT = 305.941
"""The summed length of straight lines between the bus's ends, mm."""
BUS_SHORTENED = 316.0
"""A summed length the bus falls below once it moves, mm: from 324.853 mm,
where the nearest neighbour alone left it, about a third of the way to
straight."""
BUS_SETTINGS = OptimizerSettings(
    spacing=1.6, coarse_spacings=(), burst_maxiter=30, max_iterations=4
)
"""Coarse settings: vertices as far apart as issue 106's faster experiment,
at that spacing alone, which is no finer than the default coarse levels."""


def test_an_equally_spaced_bus_moves() -> None:
    """Issue 106's bus: ten Z-shaped tracks of as many nets, EQUAL_PITCH
    apart, each as near to one neighbour as to the other. No burst ends
    abnormally and the bus shortens."""
    chains = [
        selected(
            f"S{i}",
            f"S{i}",
            FreeSpace(),
            (0.0, y),
            (10.0 - y, y),
            (16.0 - y, y + 6.0),
            (30.0, y + 6.0),
        )
        for i, y in ((i, i * EQUAL_PITCH) for i in range(BUS_TRACKS))
    ]

    result = optimize_chains(
        chains, replace(scenarios.PARAMS, repulsion=0.5), BUS_SETTINGS, pair_gaps={}
    )

    assert result.abnormal == ()
    length = sum(
        float(np.linalg.norm(np.diff(c.polyline, axis=0), axis=1).sum())
        for c in result.chains
    )
    assert BUS_STRAIGHT < length < BUS_SHORTENED
