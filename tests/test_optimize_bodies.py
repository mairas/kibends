"""Moving footprints as rigid bodies of their copper (`optimize.BodyInput`):
their poses, the clearance their copper keeps, the chain ends they carry,
and the checks at the boundary."""

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
import scenarios
from conftest import NM_ROUNDING, POSITION_ROUND_OFF, STRAIGHT_TOLERANCE, off_straight
from scenarios import BodiesScenario, BodyBoard, ChainEnd
from shapely import affinity
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry

from kibends.bursts import OptimizerSettings
from kibends.chain import NM_PER_MM
from kibends.energy import EnergyParams
from kibends.optimize import (
    MIN_TRACK_LENGTH,
    BodyInput,
    Progress,
    optimize_chains,
)
from kibends.present import SmoothValues, smooth_options
from kibends.results import BodyResult, RunResult, Termination
from kibends.snapshot import Pad, Via
from kibends.vias import ViaInput

COARSE = OptimizerSettings(spacing=0.3, settled_change=0.003, burst_maxiter=30)
DEFAULTS = smooth_options(SmoothValues())
"""The run's default energy parameters and settings."""

ANGLE_TOLERANCE = math.radians(0.05)
"""How far from where its chains turn it a part that nothing else holds
ends, radians: half the 0.1° step KiCad's footprint angle is snapped to."""
PRESSED = 0.05
"""How far beyond their clearance copper of a part and copper pressed
against it end, at most, mm."""
TRACK_KEEPS = scenarios.PAIR_CLEARANCE + scenarios.PAIR_WIDTH / 2
"""How far a pad keeps from the centreline of a track of another net, mm."""
GAP_KEEPS = scenarios.DP_GAPS["D_P"] + scenarios.PAIR_WIDTH / 2
"""How far a pad keeps from the centreline of a track of the other net of
its diff pair, mm."""


def run(
    scenario: BodiesScenario,
    settings: OptimizerSettings = COARSE,
    *,
    bodies: tuple[BodyInput, ...] | None = None,
    on_progress: list[Progress] | None = None,
) -> RunResult:
    return optimize_chains(
        scenario.chains,
        scenario.params,
        settings,
        scenario.vias,
        bodies=scenario.bodies if bodies is None else bodies,
        pair_gaps=scenario.pair_gaps,
        on_progress=None if on_progress is None else on_progress.append,
    )


def moved(pose: BodyResult, geometry: BaseGeometry) -> BaseGeometry:
    """`geometry` moved by `pose`."""
    c, s = math.cos(pose.angle), math.sin(pose.angle)
    return affinity.affine_transform(geometry, [c, -s, s, c, *pose.translation])


def copper(pad: Pad) -> BaseGeometry:
    """A pad's copper on the scenarios' layer, which every pad has."""
    assert pad.shape is not None
    return pad.shape


def image(pose: BodyResult, point: tuple[float, float]) -> np.ndarray:
    return pose.apply(np.array([point]))[0]


def length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def route_length(result: RunResult) -> float:
    """The summed length of the first two chains, a part's route."""
    return sum(length(c.polyline) for c in result.chains[:2])


def orientation(pose: BodyResult, start: float = scenarios.PART_TURN) -> float:
    """The angle a part drawn turned `start` degrees ends at, radians, in
    (-π, π]."""
    turned = math.radians(start) + pose.angle
    return math.atan2(math.sin(turned), math.cos(turned))


def settled_energy(progress: list[Progress]) -> float:
    """The lowest energy a run reported at its final level."""
    return min(p.energy for p in progress if p.level == p.levels - 1)


def lone_part() -> BodyInput:
    """A part with no chain, far from all else, that nothing moves."""
    pads = scenarios.part_0603("R9", ("E", "F"), (5.0, -2.8), 10.0)
    board = BodyBoard.of(scenarios.body_board(pads), [p.id for p in pads])
    return board.body("R9", pads)


@pytest.fixture(scope="module")
def in_route() -> RunResult:
    return run(scenarios.part_in_route())


class TestPartInRoute:
    def test_it_lines_up_centred_on_a_straight_route(self, in_route: RunResult) -> None:
        (pose,) = in_route.bodies
        pads = scenarios.part_in_route().drawn[0]

        assert in_route.termination is Termination.CONVERGED
        assert orientation(pose) == pytest.approx(0.0, abs=ANGLE_TOLERANCE)
        for pad in pads:
            assert image(pose, pad.position)[1] == pytest.approx(
                0.0, abs=STRAIGHT_TOLERANCE
            )
        route = np.vstack([c.polyline for c in in_route.chains])
        assert off_straight(route) < STRAIGHT_TOLERANCE

    def test_each_end_lies_on_its_connection_point_s_image(
        self, in_route: RunResult
    ) -> None:
        (pose,) = in_route.bodies
        first, second = scenarios.part_in_route().drawn[0]
        into, out = (c.polyline for c in in_route.chains)

        assert np.linalg.norm(into[-1] - image(pose, first.position)) < NM_ROUNDING
        assert np.linalg.norm(out[0] - image(pose, second.position)) < NM_ROUNDING
        assert tuple(into[0]) == (0.0, 0.0)
        assert tuple(out[-1]) == (10.0, 0.0)

    def test_the_same_inputs_give_the_same_bits(self, in_route: RunResult) -> None:
        again = run(scenarios.part_in_route())

        assert again.bodies == in_route.bodies
        for a, b in zip(again.chains, in_route.chains, strict=True):
            assert np.array_equal(a.polyline, b.polyline)

    def test_the_reported_length_is_the_chains_alone(self) -> None:
        scenario = scenarios.part_in_route()
        progress: list[Progress] = []

        run(scenario, on_progress=progress)

        drawn = sum(length(c.centreline.points) for c in scenario.chains)
        assert progress[0].iteration == 0
        assert progress[0].length == pytest.approx(drawn, abs=POSITION_ROUND_OFF)


def test_a_part_shortens_its_route_at_the_default_settings_among_other_copper(
    record_property: Callable[[str, object], None],
) -> None:
    # R1: a track of net C and a pad of net D lie within the default
    # repulsion's range; the route the moving part leaves is no longer than
    # the one it leaves fixed.
    moving = run(
        scenarios.part_in_route(others=True, params=DEFAULTS.params),
        DEFAULTS.settings,
    )
    fixed = run(
        scenarios.part_in_route(others=True, fixed=True, params=DEFAULTS.params),
        DEFAULTS.settings,
    )

    (pose,) = moving.bodies
    angle = math.degrees(orientation(pose))
    record_property("angle", angle)
    print(f"the part ends turned {angle:.4f} degrees")
    assert moving.termination is Termination.CONVERGED
    assert route_length(moving) <= route_length(fixed)


def test_a_part_between_two_discs_settles_no_higher_than_held_from_turning() -> None:
    # From DISC_TURN the held part stays between the discs as the turning
    # one does; from 20 degrees on, the held one slides out from under them
    # to a lower minimum that the turning one, lined up first, never visits.
    energies: list[float] = []
    for turns in (True, False):
        progress: list[Progress] = []
        scenario = scenarios.part_between_discs(
            turns=turns, params=DEFAULTS.params, turn=scenarios.DISC_TURN
        )
        result = run(scenario, DEFAULTS.settings, on_progress=progress)
        assert result.termination is Termination.CONVERGED
        energies.append(settled_energy(progress))

    turning, held = energies
    assert turning <= held


def test_a_held_turn_is_exactly_none_and_the_part_only_translates() -> None:
    scenario = scenarios.part_in_route(turns=False)

    result = run(scenario)

    (pose,) = result.bodies
    first, second = scenario.drawn[0]
    shift = np.array(pose.translation)
    assert pose.angle == 0.0
    assert np.linalg.norm(shift) > 1.0
    into, out = (c.polyline for c in result.chains)
    assert np.linalg.norm(into[-1] - (first.position + shift)) < NM_ROUNDING
    assert np.linalg.norm(out[0] - (second.position + shift)) < NM_ROUNDING


def test_a_part_nothing_moves_reports_exactly_the_identity() -> None:
    scenario = scenarios.part_in_route()

    result = run(scenario, bodies=(*scenario.bodies, lone_part()))

    assert result.bodies[1] == BodyResult(0.0, (0.0, 0.0))


def test_a_track_of_another_net_ends_no_nearer_a_moving_pad_than_its_clearance() -> (
    None
):
    scenario = scenarios.part_beside_track()

    result = run(scenario)

    (pose,) = result.bodies
    track = LineString(result.chains[2].polyline)
    distances = [moved(pose, copper(p)).distance(track) for p in scenario.drawn[0]]
    assert min(distances) >= TRACK_KEEPS - NM_ROUNDING
    assert min(distances) < TRACK_KEEPS + PRESSED


def test_a_pad_keeps_the_pair_gap_from_a_chain_of_its_pair_s_other_net() -> None:
    # Pad 2 of D_N is pressed toward a chain of D_P: it stops at the pair's
    # gap, nearer than the netclass clearance it keeps from other nets.
    scenario = scenarios.pair_part(both=False)

    result = run(scenario)

    (pose,) = result.bodies
    _, pad = scenario.drawn[0]
    d_p = LineString(result.chains[2].polyline)
    distance = moved(pose, copper(pad)).distance(d_p)
    assert GAP_KEEPS - NM_ROUNDING <= distance < TRACK_KEEPS


def test_a_pad_keeps_its_clearance_from_its_pair_s_other_net_without_a_gap() -> None:
    # With no narrower gap the pair keeps the netclass clearance: a pad is
    # no track, so it sees the tracks of its pair's other net.
    scenario = scenarios.pair_part(both=False, pair_gaps={})

    result = run(scenario)

    (pose,) = result.bodies
    _, pad = scenario.drawn[0]
    d_p = LineString(result.chains[2].polyline)
    distance = moved(pose, copper(pad)).distance(d_p)
    assert TRACK_KEEPS - NM_ROUNDING <= distance < TRACK_KEEPS + PRESSED


def test_pads_of_both_nets_of_a_pair_each_keep_the_gap_from_the_other_net() -> None:
    scenario = scenarios.pair_part(both=True)

    result = run(scenario)

    (pose,) = result.bodies
    d_p_pad, d_n_pad = scenario.drawn[0]
    d_p, d_n = (LineString(c.polyline) for c in result.chains[2:])
    near = [
        moved(pose, copper(d_n_pad)).distance(d_p),
        moved(pose, copper(d_p_pad)).distance(d_n),
    ]
    assert min(near) >= GAP_KEEPS - NM_ROUNDING
    assert max(near) < TRACK_KEEPS


def test_two_parts_copper_texts_keep_their_clearance_from_each_other() -> None:
    scenario = scenarios.two_parts_with_text()

    result = run(scenario)

    texts = [
        moved(pose, outline.geometry)
        for pose, body in zip(result.bodies, scenario.bodies, strict=True)
        for outline in body.outlines
        if outline.description.startswith("copper text")
    ]
    distance = texts[0].distance(texts[1])
    assert result.termination is Termination.CONVERGED
    assert distance >= scenarios.PAIR_CLEARANCE - NM_ROUNDING
    assert distance < scenarios.PAIR_CLEARANCE + PRESSED


def test_an_l_shaped_pad_s_chain_end_turns_with_it_off_its_anchor() -> None:
    scenario = scenarios.l_pad_part()
    connection = scenarios.turned(
        scenarios.PART_AT, scenarios.PART_TURN, scenarios.L_CONNECTION
    )
    l_pad, _ = scenario.drawn[0]
    # The anchor, and the centroid, lie outside the L's copper.
    assert not copper(l_pad).contains(Point(l_pad.position))
    assert not copper(l_pad).contains(copper(l_pad).centroid)

    result = run(scenario)

    (pose,) = result.bodies
    into = result.chains[0].polyline
    assert abs(pose.angle) > math.radians(scenarios.PART_TURN / 2)
    assert np.linalg.norm(into[-1] - image(pose, connection)) < NM_ROUNDING
    assert not moved(pose, copper(l_pad)).contains(Point(image(pose, l_pad.position)))


def test_a_pad_pulled_onto_a_static_via_leaves_its_chain_a_track() -> None:
    scenario = scenarios.pad_to_via()

    result = run(scenario)

    (pose,) = result.bodies
    (chain,) = result.chains
    first, _ = scenario.drawn[0]
    ends = np.round(chain.polyline[[0, -1]] * NM_PER_MM)
    assert tuple(chain.polyline[0]) == scenarios.VIA_BESIDE
    assert length(chain.polyline) == pytest.approx(MIN_TRACK_LENGTH, rel=1e-9)
    assert not np.array_equal(ends[0], ends[1])
    assert np.linalg.norm(chain.polyline[-1] - image(pose, first.position)) < (
        NM_ROUNDING
    )


def commits_as_a_track(polyline: np.ndarray) -> bool:
    """Whether a chain is long enough that rounding its ends to whole
    nanometres leaves them apart."""
    ends = np.round(polyline[[0, -1]] * NM_PER_MM)
    return length(polyline) >= MIN_TRACK_LENGTH - POSITION_ROUND_OFF and (
        not np.array_equal(ends[0], ends[1])
    )


def test_a_chain_two_parts_pull_together_leaves_a_track() -> None:
    result = run(scenarios.chained_parts())

    (link,) = result.chains
    assert length(link.polyline) < 2 * MIN_TRACK_LENGTH
    assert commits_as_a_track(link.polyline)


def test_a_fan_out_its_via_and_its_part_pull_together_leaves_a_track() -> None:
    scenario = scenarios.fan_out_to_part()

    result = run(scenario)

    (pose,) = result.bodies
    fan = result.chains[1].polyline
    first, _ = scenario.drawn[0]
    assert length(fan) < 2 * MIN_TRACK_LENGTH
    assert commits_as_a_track(fan)
    assert np.linalg.norm(fan[0] - result.vias[0].position) < NM_ROUNDING
    assert np.linalg.norm(fan[-1] - image(pose, first.position)) < NM_ROUNDING


def test_a_pad_ends_no_nearer_static_copper_of_another_net_than_its_clearance() -> None:
    scenario, track, floor = scenarios.part_over_static_copper()

    result = run(scenario)

    (pose,) = result.bodies
    pads = [moved(pose, copper(p)) for p in scenario.drawn[0]]
    to_track = min(pad.distance(track.centreline) for pad in pads)
    to_pad = min(pad.distance(copper(floor)) for pad in pads)
    assert TRACK_KEEPS - NM_ROUNDING <= to_track < TRACK_KEEPS + PRESSED
    assert to_pad >= scenarios.PAIR_CLEARANCE - NM_ROUNDING
    assert to_pad < scenarios.PAIR_CLEARANCE + PRESSED


def test_a_part_s_copper_shape_and_text_keep_their_clearance_from_a_track() -> None:
    scenario, shape, text = scenarios.part_with_shape_and_text()

    result = run(scenario)

    (pose,) = result.bodies
    track = LineString(result.chains[2].polyline)
    shape_gap = moved(pose, shape.geometry).distance(track)
    assert shape_gap >= TRACK_KEEPS - NM_ROUNDING
    assert shape_gap < TRACK_KEEPS + PRESSED
    assert moved(pose, text.geometry).distance(track) >= TRACK_KEEPS - NM_ROUNDING
    # The shape and the text are where the pads' pose puts them.
    first, _ = scenario.drawn[0]
    assert (
        np.linalg.norm(result.chains[0].polyline[-1] - image(pose, first.position))
        < NM_ROUNDING
    )


def test_a_chain_between_two_pads_of_one_part_moves_with_both() -> None:
    # A track joining two pins of one footprint: the body carries both its
    # ends, so it keeps their offset and straightens between them.
    pads = scenarios.part_0603("R1", ("A", "A"))
    board = BodyBoard.of(scenarios.body_board(pads), [p.id for p in pads])
    p, q = (pad.position for pad in pads)
    middle = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 - 1.0)
    chains = (
        board.chain("in", "A", (0.0, 0.0), p),
        board.chain("bridge", "A", p, middle, q),
    )
    body = board.body(
        "R1", pads, (ChainEnd(0, True), ChainEnd(1, False), ChainEnd(1, True))
    )

    result = optimize_chains(
        chains, scenarios.PARAMS, COARSE, bodies=(body,), pair_gaps={}
    )

    (pose,) = result.bodies
    bridge = result.chains[1].polyline
    assert np.linalg.norm(bridge[0] - image(pose, p)) < NM_ROUNDING
    assert np.linalg.norm(bridge[-1] - image(pose, q)) < NM_ROUNDING
    assert off_straight(bridge) < STRAIGHT_TOLERANCE


def test_a_part_leaves_weighting_by_width_on() -> None:
    # A rigid outline has no width; were it the narrowest, weighting would
    # be off and the loose width change would not slide to the wide end.
    scenario = scenarios.width_change()

    def junction(weighed: bool, bodies: tuple[BodyInput, ...]) -> np.ndarray:
        result = optimize_chains(
            scenario.chains,
            scenario.params,
            replace(COARSE, weight_by_width=weighed),
            bodies=bodies,
            pair_gaps={},
        )
        return result.chains[0].polyline[-1]

    with_part = junction(True, (lone_part(),))
    assert np.array_equal(with_part, junction(True, ()))
    assert not np.allclose(with_part, junction(False, ()))


class TestBoundary:
    def test_a_body_with_no_copper_outline_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no copper outline"):
            BodyInput("R1", ())

    @staticmethod
    def two_bodies(first: tuple[ChainEnd, ...], second: tuple[ChainEnd, ...]) -> None:
        scenario = scenarios.part_in_route()
        (body,) = scenario.bodies
        other = replace(lone_part(), ends=second)
        optimize_chains(
            scenario.chains,
            EnergyParams(0.0, 1.0, 50.0, 0.02, 3),
            COARSE,
            bodies=(replace(body, ends=first), other),
            pair_gaps={},
        )

    def test_an_end_two_bodies_carry_is_refused(self) -> None:
        with pytest.raises(ValueError, match="carried by both R1 and R9"):
            self.two_bodies((ChainEnd(0, True),), (ChainEnd(0, True),))

    def test_an_end_a_body_and_a_via_carry_is_refused(self) -> None:
        scenario = scenarios.part_in_route()
        p = scenario.chains[0].centreline.points[-1]
        via = ViaInput(
            Via("v", "A", (float(p[0]), float(p[1])), 0.6, 0.3, ("F.Cu", "B.Cu")),
            (ChainEnd(0, True),),
            scenario.chains[0].field,
            scenarios.PAIR_CLEARANCE,
            own_vias=(),
        )

        with pytest.raises(ValueError, match="carried by both via v and R1"):
            optimize_chains(
                scenario.chains,
                scenario.params,
                COARSE,
                [via],
                bodies=scenario.bodies,
                pair_gaps={},
            )

    def test_a_loose_end_is_refused(self) -> None:
        scenario = scenarios.part_in_route()
        loose = scenario.chains[0]
        fixed = loose.fixed.copy()
        fixed[-1] = False
        joined = scenario.chains[1]
        fixed_joined = joined.fixed.copy()
        fixed_joined[0] = False
        # The two chains' ends share no point, so make the first end where
        # the second starts: a junction the body would also carry.
        points = loose.centreline.points.copy()
        points[-1] = joined.centreline.points[0]
        chains = (
            replace(
                loose, centreline=replace(loose.centreline, points=points), fixed=fixed
            ),
            replace(
                joined,
                centreline=replace(joined.centreline, net="A"),
                fixed=fixed_joined,
            ),
        )

        with pytest.raises(ValueError, match="carries a loose end of in"):
            optimize_chains(
                chains,
                scenario.params,
                COARSE,
                bodies=scenario.bodies,
                pair_gaps={},
            )

    def test_an_end_of_a_held_chain_is_refused(self) -> None:
        # A held chain is a selected group's tracks, which never move.
        scenario = scenarios.part_in_route()
        into, out = scenario.chains

        with pytest.raises(ValueError, match="carries an end of in, which is held"):
            optimize_chains(
                (replace(into, held=True), out),
                scenario.params,
                COARSE,
                bodies=scenario.bodies,
                pair_gaps={},
            )

    def test_an_end_of_no_chain_is_refused(self) -> None:
        with pytest.raises(ValueError, match="end of no chain 5"):
            self.two_bodies((ChainEnd(5, True),), ())
