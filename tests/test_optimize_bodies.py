"""Moving footprints as rigid bodies of their copper (`optimize.BodyInput`):
their poses, the clearance their copper keeps, the chain ends they carry,
and the checks at the boundary."""

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
import scenarios
from conftest import (
    NM_ROUNDING,
    POSITION_ROUND_OFF,
    PRESSED,
    REPORTED,
    STRAIGHT_TOLERANCE,
    off_straight,
)
from scenarios import BodiesScenario, BodyBoard, ChainEnd
from shapely import affinity
from shapely.geometry import LinearRing, LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from kibends.bursts import OptimizerSettings
from kibends.chain import NM_PER_MM
from kibends.energy import EnergyParams
from kibends.inside import Violation
from kibends.obstacles import (
    COURTYARD_GAP,
    COURTYARD_RANGE,
    EDGE_CLEARANCE,
    HOLE_CLEARANCE,
    HOLE_TO_HOLE,
    build_pad_obstacles,
)
from kibends.optimize import (
    MIN_TRACK_LENGTH,
    BodyInput,
    Progress,
    optimize_chains,
    pad_outline,
    start_violations,
)
from kibends.present import SmoothValues, smooth_options
from kibends.results import BodyResult, RunResult, Termination
from kibends.snapshot import (
    COURTYARD_LAYERS,
    Courtyard,
    Pad,
    PadKind,
    Track,
    Via,
    ViaZone,
    is_pad_layer,
    zone_unions,
)
from kibends.vias import ViaInput

COARSE = OptimizerSettings(spacing=0.3, settled_change=0.003, burst_maxiter=30)
DEFAULTS = smooth_options(SmoothValues())
"""The run's default energy parameters and settings."""

ANGLE_TOLERANCE = math.radians(0.05)
"""How far from where its chains rotation it a part that nothing else holds
ends, radians: half the 0.1° step KiCad's footprint angle is snapped to."""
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
        allow_via_in_pad=scenario.allow_via_in_pad,
        hole_clearance=scenario.hole_clearance,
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


def orientation(pose: BodyResult, start: float = scenarios.PART_ROTATION) -> float:
    """The angle a part drawn rotated `start` degrees ends at, radians, in
    (-π, π]."""
    rotated = math.radians(start) + pose.angle
    return math.atan2(math.sin(rotated), math.cos(rotated))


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
    print(f"the part ends rotated {angle:.4f} degrees")
    assert moving.termination is Termination.CONVERGED
    assert route_length(moving) <= route_length(fixed)


def test_a_part_between_two_discs_settles_no_higher_than_held_from_rotating() -> None:
    # From DISC_ROTATION the held part stays between the discs as the rotating
    # one does; from 20 degrees on, the held one slides out from under them
    # to a lower minimum that the rotating one, lined up first, never visits.
    energies: list[float] = []
    for rotates in (True, False):
        progress: list[Progress] = []
        scenario = scenarios.part_between_discs(
            rotates=rotates, params=DEFAULTS.params, rotation=scenarios.DISC_ROTATION
        )
        result = run(scenario, DEFAULTS.settings, on_progress=progress)
        assert result.termination is Termination.CONVERGED
        energies.append(settled_energy(progress))

    rotating, held = energies
    assert rotating <= held


def test_a_held_rotation_is_exactly_none_and_the_part_only_translates() -> None:
    scenario = scenarios.part_in_route(rotates=False)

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


def test_an_l_shaped_pad_s_chain_end_rotates_with_it_off_its_anchor() -> None:
    scenario = scenarios.l_pad_part()
    connection = scenarios.rotated(
        scenarios.PART_AT, scenarios.PART_ROTATION, scenarios.L_CONNECTION
    )
    l_pad, _ = scenario.drawn[0]
    # The anchor, and the centroid, lie outside the L's copper.
    assert not copper(l_pad).contains(Point(l_pad.position))
    assert not copper(l_pad).contains(copper(l_pad).centroid)

    result = run(scenario)

    (pose,) = result.bodies
    into = result.chains[0].polyline
    assert abs(pose.angle) > math.radians(scenarios.PART_ROTATION / 2)
    assert np.linalg.norm(into[-1] - image(pose, connection)) < NM_ROUNDING
    assert not moved(pose, copper(l_pad)).contains(Point(image(pose, l_pad.position)))


def test_a_pad_pulled_onto_a_static_via_leaves_its_chain_a_track() -> None:
    scenario = scenarios.pad_to_via(allow_via_in_pad=True)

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
    scenario = scenarios.fan_out_to_part(allow_via_in_pad=True)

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


def hole_at_end(pose: BodyResult, pad: Pad) -> BaseGeometry:
    """`pad`'s hole, a capsule `drill` wide, moved by `pose`."""
    a, b = pad.hole_ends
    core = Point(a) if a == b else LineString([a, b])
    return moved(pose, core.buffer(pad.drill / 2, quad_segs=64))


class TestHoles:
    """A moving part's holes keep a via's hole's rules: the hole clearance
    from copper, but of their own net where plated, and hole-to-hole from
    other holes."""

    def test_a_plated_hole_keeps_the_hole_clearance_from_another_net_s_track(
        self,
    ) -> None:
        scenario, track = scenarios.tht_part_over_track()

        result = run(scenario)

        (pose,) = result.bodies
        copper_of_track = track.centreline.buffer(scenarios.PAIR_WIDTH / 2)
        holes = [hole_at_end(pose, p) for p in scenario.drawn[0]]
        gap = min(h.distance(copper_of_track) for h in holes)
        assert gap >= scenarios.HOLE_KEEPS - NM_ROUNDING
        assert gap < scenarios.HOLE_KEEPS + PRESSED

    @pytest.mark.parametrize("slot", [False, True])
    def test_an_unplated_hole_keeps_the_hole_clearance_from_its_part_s_net(
        self, slot: bool
    ) -> None:
        scenario = scenarios.part_with_mounting_hole("track", slot=slot)
        y = scenarios.UNDER_SLOT_Y if slot else scenarios.UNDER_MOUNT_Y
        track = LineString([(0.0, y), (10.0, y)]).buffer(scenarios.PAIR_WIDTH / 2)

        result = run(scenario)

        (pose,) = result.bodies
        gap = hole_at_end(pose, scenario.drawn[0][-1]).distance(track)
        assert gap >= scenarios.HOLE_KEEPS - NM_ROUNDING
        assert gap < scenarios.HOLE_KEEPS + PRESSED

    @pytest.mark.parametrize("under", ["still hole", "moving hole"])
    def test_a_hole_keeps_hole_to_hole_from_another_hole(self, under: str) -> None:
        # Nothing holds the part along its route, so the other hole pushes
        # it aside rather than pressing it.
        scenario = scenarios.part_with_mounting_hole(under)

        result = run(scenario)

        own = hole_at_end(result.bodies[0], scenario.drawn[0][-1])
        other = (
            hole_at_end(result.bodies[1], scenario.drawn[1][0])
            if under == "moving hole"
            else Point(scenarios.HOLE_UNDER).buffer(scenarios.MOUNT_DRILL / 2)
        )
        assert own.distance(other) >= HOLE_TO_HOLE - NM_ROUNDING

    def test_a_plated_hole_keeps_hole_to_hole_from_a_still_one_of_its_net(
        self,
    ) -> None:
        # Its route pulls the part, both pads of net A, up onto the line
        # through the still pad of net A midway between them, where its
        # holes would lie within hole-to-hole of the pad's.
        pads = scenarios.tht_part("J1", ("A", "A"), (5.0, 1.0), 0.0)
        still = scenarios.tht_pad("H2", "A", (5.0, 0.0), 0.0, (0.0, 0.0))
        board = BodyBoard.of(scenarios.body_board((*pads, still)), [p.id for p in pads])
        p, q = (pad.position for pad in pads)
        chains = (
            board.chain("in", "A", (0.0, 0.0), p),
            board.chain("out", "A", q, (10.0, 0.0)),
        )
        body = board.body("J1", pads, (ChainEnd(0, True), ChainEnd(1, False)))

        result = run(BodiesScenario("plated-holes", chains, (body,)))

        (pose,) = result.bodies
        other = hole_at_end(BodyResult(0.0, (0.0, 0.0)), still)
        gap = min(hole_at_end(pose, p).distance(other) for p in pads)
        assert HOLE_TO_HOLE - NM_ROUNDING <= gap < HOLE_TO_HOLE + PRESSED

    def test_a_via_of_its_net_keeps_hole_to_hole_alone_from_a_plated_hole(
        self,
    ) -> None:
        # The fan pulls its via onto pad 1's anchor, into the pad's copper,
        # which the via may cover, until its hole stops hole-to-hole from
        # the pad's.
        pads = scenarios.tht_part("J1", ("A", "B"), scenarios.FAN_PART_AT, 0.0)
        scenario = scenarios.fan_out_to_part(allow_via_in_pad=True, pads=pads)

        result = run(scenario)

        hole = hole_at_end(result.bodies[0], pads[0])
        (via,) = result.vias
        gap = hole.distance(Point(via.position)) - scenarios.VIA_DRILL / 2
        assert HOLE_TO_HOLE - NM_ROUNDING <= gap < HOLE_TO_HOLE + PRESSED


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


def start_of(scenario: BodiesScenario) -> list[Violation]:
    return start_violations(
        scenario.chains,
        scenario.params,
        COARSE,
        scenario.vias,
        bodies=scenario.bodies,
        pair_gaps=scenario.pair_gaps,
        hole_clearance=scenario.hole_clearance,
        allow_via_in_pad=scenario.allow_via_in_pad,
    )


def holes_over_track(gap: float) -> BodiesScenario:
    """A through-hole part, unrotated at (5, 0), carrying its route, over a
    track of net C whose copper lies `gap` mm from its holes, and beyond
    its pads' copper clearance where `gap` is HOLE_KEEPS."""
    pads = scenarios.tht_part("J1", ("A", "B"), (5.0, 0.0), 0.0)
    y = -(scenarios.THT_DRILL / 2 + gap + scenarios.PAIR_WIDTH / 2)
    track = Track("c", "C", scenarios.PAIR_WIDTH, LineString([(0.0, y), (10.0, y)]))
    board = BodyBoard.of(
        scenarios.body_board(pads, (track,)),
        [p.id for p in pads],
        hole_clearance=scenarios.HOLE_KEEPS,
    )
    p, q = (pad.position for pad in pads)
    chains = (
        board.chain("in", "A", (0.0, 0.0), p),
        board.chain("out", "B", q, (10.0, 0.0)),
    )
    body = board.body("J1", pads, (ChainEnd(0, True), ChainEnd(1, False)))
    return BodiesScenario(
        "holes-over-track",
        chains,
        (body,),
        drawn=(pads,),
        hole_clearance=scenarios.HOLE_KEEPS,
    )


def crowded_parts(apart: float) -> BodiesScenario:
    """`part_in_route`'s part, unrotated, carrying its route, and a part of
    nets C and D with no chain beside it, their pads' copper `apart` mm
    apart."""
    first = scenarios.part_0603("R1", ("A", "B"), angle=0.0)
    x, y = scenarios.PART_AT
    second = scenarios.part_0603(
        "R2", ("C", "D"), (x, y + scenarios.PAD_0603[1] + apart), 0.0
    )
    board = BodyBoard.of(
        scenarios.body_board([*first, *second]), [p.id for p in (*first, *second)]
    )
    p, q = (pad.position for pad in first)
    chains = (
        board.chain("in", "A", (0.0, 0.0), p),
        board.chain("out", "B", q, (10.0, 0.0)),
    )
    bodies = (
        board.body("R1", first, (ChainEnd(0, True), ChainEnd(1, False))),
        board.body("R2", second),
    )
    return BodiesScenario("crowded-parts", chains, bodies, drawn=(first, second))


class TestStartViolations:
    def test_two_parts_starting_too_close_name_both_bodies(self) -> None:
        found = start_of(crowded_parts(scenarios.PAIR_CLEARANCE / 2))

        assert found
        assert {v.bodies for v in found} == {frozenset({0, 1})}

    def test_parts_apart_start(self) -> None:
        assert start_of(crowded_parts(2 * scenarios.PAIR_CLEARANCE)) == []

    def test_a_chain_too_close_to_static_copper_names_no_body(self) -> None:
        scenario = scenarios.part_in_route()
        pads = scenario.drawn[0]
        crowding = scenarios.smd_pad(
            "U1-1", "E", (0.5, 0.15), 0.0, (0.0, 0.0), box(0.3, 0.12, 0.7, 0.5)
        )
        board = BodyBoard.of(
            scenarios.body_board([*pads, crowding]), [p.id for p in pads]
        )
        crowded = replace(
            scenario.chains[0], field=board.chain("in", "A", (0.0, 0.0)).field
        )

        (found,) = start_of(replace(scenario, chains=(crowded, *scenario.chains[1:])))

        assert found.obstacle == "pad U1-1"
        assert found.bodies == frozenset()

    @pytest.mark.parametrize("on_pad_layer", [False, True], ids=["copper", "pad-layer"])
    def test_a_part_s_own_pads_closer_than_their_clearance_start(
        self, on_pad_layer: bool
    ) -> None:
        # Its pads are 0.1 mm apart, half the netclass clearance; the part
        # moves them together, so the start check judges them not, on
        # their copper layer nor, `on_pad_layer`, on its pad layer, and
        # they hold it nowhere.
        centre = scenarios.PART_AT
        pads = tuple(
            replace(scenarios.smd_pad(pad_id, net, centre, 0.0, at, shape), owner="R1")
            for pad_id, net, at, shape in (
                ("R1-1", "A", (-0.5, 0.0), box(4.1, 1.1, 4.95, 1.9)),
                ("R1-2", "B", (0.5, 0.0), box(5.05, 1.1, 5.9, 1.9)),
            )
        )
        board = BodyBoard.of(scenarios.body_board(pads), [p.id for p in pads])
        p, q = (pad.position for pad in pads)
        chains = (
            board.chain("in", "A", (0.0, 0.0), p),
            board.chain("out", "B", q, (10.0, 0.0)),
        )
        body = board.body("R1", pads, (ChainEnd(0, True), ChainEnd(1, False)))
        if on_pad_layer:
            clearance = scenarios.PAIR_CLEARANCE
            field = build_pad_obstacles(board.snapshot, clearance, ["R1"])
            on_pads = [
                pad_outline(pad, "R1", scenarios.BODY_LAYER, clearance, field)
                for pad in pads
            ]
            body = replace(body, outlines=(*body.outlines, *on_pads))
        scenario = BodiesScenario("close-pads", chains, (body,))

        assert start_of(scenario) == []
        (pose,) = run(scenario).bodies
        assert pose != BodyResult(0.0, (0.0, 0.0))


class TestHoleStarts:
    """The start check judges a hole by the hole as drawn, not by the ring
    its wall is drawn as just outside it."""

    def test_a_hole_within_its_hole_clearance_of_a_track_is_a_place(self) -> None:
        gap = scenarios.HOLE_KEEPS - 0.05

        found = start_of(holes_over_track(gap))

        assert {v.subject for v in found} == {"hole of pad J1-1", "hole of pad J1-2"}
        for v in found:
            assert v.required == scenarios.HOLE_KEEPS
            assert v.distance == pytest.approx(gap, abs=REPORTED)
            assert v.bodies == frozenset({0})

    def test_a_hole_just_beyond_its_hole_clearance_starts(self) -> None:
        # Its wall's ring lies up to HOLE_ERROR outside the hole, so within
        # the clearance.
        assert start_of(holes_over_track(scenarios.HOLE_KEEPS + 0.002)) == []

    def test_two_parts_holes_within_hole_to_hole_name_both(self) -> None:
        apart = HOLE_TO_HOLE / 2
        first = scenarios.tht_pad(
            "R1-H", "", (5.0, 0.0), 0.0, (0.0, 0.0), kind=PadKind.NPTH
        )
        x = 5.0 + scenarios.THT_DRILL + apart
        second = scenarios.tht_pad(
            "R2-H", "", (x, 0.0), 0.0, (0.0, 0.0), kind=PadKind.NPTH
        )
        board = BodyBoard.of(scenarios.body_board((first, second)), ["R1-H", "R2-H"])
        bodies = (board.body("R1", (first,)), board.body("R2", (second,)))

        found = start_of(BodiesScenario("holes", (), bodies))

        assert {v.subject for v in found} == {"hole of pad R1-H", "hole of pad R2-H"}
        for v in found:
            assert v.bodies == frozenset({0, 1})
            assert v.required is None
            assert v.depth == pytest.approx(HOLE_TO_HOLE - apart, abs=REPORTED)

    def test_a_moving_via_within_the_hole_clearance_of_a_hole_is_a_place(
        self,
    ) -> None:
        x, y = scenarios.FAN_VIA
        gap = scenarios.HOLE_KEEPS / 2
        below = y - scenarios.VIA_DIAMETER / 2 - gap - scenarios.MOUNT_DRILL / 2
        hole = scenarios.tht_pad(
            "R1-H",
            "",
            scenarios.FAN_PART_AT,
            0.0,
            (x - scenarios.FAN_PART_AT[0], below),
            kind=PadKind.NPTH,
            drill=scenarios.MOUNT_DRILL,
        )
        part = scenarios.part_0603("R1", ("A", "B"), scenarios.FAN_PART_AT, 0.0)
        pads = (*part, hole)
        scenario = scenarios.fan_out_to_part(
            pads=pads, hole_clearance=scenarios.HOLE_KEEPS
        )

        found = [v for v in start_of(scenario) if v.subject == "via v"]

        (v,) = found
        assert v.obstacle == "hole of pad R1-H"
        assert v.required == scenarios.HOLE_KEEPS
        assert v.distance == pytest.approx(gap, abs=REPORTED)

    @pytest.mark.parametrize("held", [0, 1])
    @pytest.mark.parametrize("what", ["via", "track end"])
    def test_copper_wholly_inside_a_hole_of_its_net_s_two_is_named_in_it(
        self, what: str, held: int
    ) -> None:
        # Two plated holes of net A, wide enough to hold a via; copper of
        # net C lies OFF_CENTRE from the centre of one, wholly inside it.
        drill = 1.6
        pads = tuple(
            Pad(
                f"J1-{n}",
                f"J1-{n}",
                "A",
                PadKind.PTH,
                (x, 0.0),
                drill,
                Point(x, 0.0).buffer(1.0),
            )
            for n, x in ((1, 3.0), (2, 6.0))
        )
        x, y = pads[held].position
        at = (x + OFF_CENTRE, y)
        vias = (
            Via(
                "s",
                "C",
                at,
                scenarios.VIA_DIAMETER,
                scenarios.VIA_DRILL,
                ("F.Cu", "B.Cu"),
            ),
        )
        board = BodyBoard.of(
            scenarios.body_board(pads, vias=vias if what == "via" else ()),
            [p.id for p in pads],
        )
        chains = (
            (board.chain("c", "C", (at[0], 4.0), at, pinned=True),)
            if what == "track end"
            else ()
        )
        scenario = BodiesScenario("holes", chains, (board.body("J1", pads),))
        reach = (
            scenarios.VIA_DIAMETER / 2 if what == "via" else scenarios.PAIR_WIDTH / 2
        )

        found = start_of(scenario)

        (v,) = [v for v in found if v.at == at and "hole" in v.subject + v.obstacle]
        assert {v.subject, v.obstacle} == {
            f"hole of pad J1-{held + 1}",
            "via s" if what == "via" else "c",
        }
        assert v.required == pytest.approx(HOLE_CLEARANCE, abs=REPORTED)
        assert v.distance == pytest.approx(
            -(drill / 2 - OFF_CENTRE + reach), abs=REPORTED
        )


OFF_CENTRE = 0.2
"""mm, how far from a hole's centre the copper wholly inside it lies."""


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


VIA_KEEPS = scenarios.VIA_DIAMETER / 2 + scenarios.PAIR_CLEARANCE
"""How far a via's centre keeps from a pad of another net, mm."""


def pad_at_end(result: RunResult, scenario: BodiesScenario, b: int = 0) -> BaseGeometry:
    """Body b's first pad's copper where the run leaves it."""
    pad = scenario.drawn[b][0]
    return moved(result.bodies[b], copper(pad))


def static_via(at: tuple[float, float]) -> Via:
    """A blind via of net S on F.Cu and In1.Cu, which a B.Cu chain does not
    see."""
    return Via(
        "s", "S", at, scenarios.VIA_DIAMETER, scenarios.VIA_DRILL, ("F.Cu", "In1.Cu")
    )


def square(at: tuple[float, float], side: float) -> Polygon:
    return scenarios.rect(at, 0.0, (0.0, 0.0), (side, side))


HOLE_FROM = (6.0, 0.0)
"""Where `test_an_unplated_hole_slides_over_no_static_via`'s hole starts,
mm: from there a coarse burst slides it along x over IN_THE_WAY onto
SLIDE_TO, but for the via it may not hold there."""


class TestContainment:
    """No copper ends wholly inside a moving outline it started outside."""

    def test_a_via_a_burst_would_carry_inside_a_pad_ends_outside(self) -> None:
        scenario = scenarios.via_onto_pad()
        result = run(scenario)
        pad = pad_at_end(result, scenario)
        (via,) = result.vias

        assert pad.distance(Point(via.position)) >= VIA_KEEPS - NM_ROUNDING

    def test_a_pad_slides_over_no_static_via(self) -> None:
        scenario = scenarios.sliding_pad(vias=(static_via(scenarios.IN_THE_WAY),))
        result = run(scenario)
        pad = pad_at_end(result, scenario)

        assert pad.distance(Point(scenarios.IN_THE_WAY)) >= VIA_KEEPS - NM_ROUNDING

    @pytest.mark.parametrize(
        ("what", "at", "keeps"),
        [
            ("round hole", scenarios.IN_THE_WAY, HOLE_CLEARANCE + 0.25),
            ("slot", scenarios.SLIDE_TO, HOLE_CLEARANCE + 0.15),
            ("cutout", scenarios.IN_THE_WAY, EDGE_CLEARANCE),
        ],
    )
    def test_a_pad_slides_over_no_unplated_hole_nor_board_cutout(
        self, what: str, at: tuple[float, float], keeps: float
    ) -> None:
        x, y = at
        hole: BaseGeometry
        if what == "cutout":
            cutout = square(at, 0.4)
            scenario = scenarios.sliding_pad(cutouts=(cutout,))
            hole = cutout
        else:
            slot = (0.15, 0.0) if what == "slot" else (0.0, 0.0)
            drill = 0.3 if what == "slot" else 0.5
            npth = Pad("H1", "H1", "", PadKind.NPTH, (x, y), drill, None, slot=slot)
            scenario = scenarios.sliding_pad(pads=(npth,))
            ends = npth.hole_ends
            hole = Point(ends[0]) if what != "slot" else LineString(ends)
        result = run(scenario)
        pad = pad_at_end(result, scenario)

        assert pad.distance(hole) >= keeps - NM_ROUNDING

    def test_an_unplated_hole_slides_over_no_static_via(self) -> None:
        # The chain pulls the anchor at the hole's centre; the pad's copper
        # lies aside, so that the hole alone would hold the via.
        x, y = HOLE_FROM
        drill = 2.0
        aside = square((x, y - 2.5), 1.0)
        pad = scenarios.smd_pad("R1-1", "A", HOLE_FROM, 0.0, (0.0, 0.0), aside)
        npth = Pad("H1", "H1", "", PadKind.NPTH, HOLE_FROM, drill, None)
        via = static_via(scenarios.IN_THE_WAY)
        board = BodyBoard.of(
            scenarios.body_board((pad, npth), vias=(via,)), [pad.id, npth.id]
        )
        free = scenarios.FreeSpace()
        chain = scenarios.selected(
            "in", "A", free, scenarios.SLIDE_TO, HOLE_FROM, layer="B.Cu"
        )
        body = board.body("R1", (pad, npth), (ChainEnd(0, True),))

        result = run(BodiesScenario("sliding-hole", (chain,), (body,)))

        hole = moved(result.bodies[0], Point(HOLE_FROM).buffer(drill / 2))
        copper_of_via = Point(via.position).buffer(scenarios.VIA_DIAMETER / 2)
        gap = hole.distance(copper_of_via)
        assert HOLE_CLEARANCE - NM_ROUNDING <= gap < HOLE_CLEARANCE + PRESSED

    def test_a_small_pad_cannot_end_inside_a_large_pad_of_another_body(self) -> None:
        scenario = scenarios.small_pad_into_big()
        result = run(scenario)
        big = pad_at_end(result, scenario, 0)
        small = pad_at_end(result, scenario, 1)

        assert big.distance(small) >= scenarios.PAIR_CLEARANCE - NM_ROUNDING

    def test_a_via_inside_a_pad_s_interior_ring_stays_clear_of_its_edge(self) -> None:
        # Both rings turn the same way, as a polygon may give them.
        outer = square(scenarios.BIG_PAD_AT, 2.0)
        inner = square(scenarios.BIG_PAD_AT, 1.4)
        ring = Polygon(outer.exterior.coords, [inner.exterior.coords])
        pad = scenarios.smd_pad(
            "R1-1", "A", scenarios.BIG_PAD_AT, 0.0, (0.0, 0.0), ring
        )
        scenario = scenarios.via_onto_pad(pad, start=(5.0, 0.2))
        result = run(scenario)
        (via,) = result.vias

        assert moved(result.bodies[0], ring).distance(Point(via.position)) >= (
            VIA_KEEPS - NM_ROUNDING
        )

    def test_an_outline_s_rings_wind_once_around_its_copper(self) -> None:
        # Both rings turn the same way, as a polygon may give them.
        outer = square(scenarios.BIG_PAD_AT, 2.0)
        inner = square(scenarios.BIG_PAD_AT, 1.4)
        ring = Polygon(outer.exterior.coords, [inner.exterior.coords])
        pad = scenarios.smd_pad(
            "R1-1", "A", scenarios.BIG_PAD_AT, 0.0, (0.0, 0.0), ring
        )
        (outline,) = scenarios.via_onto_pad(pad).bodies[0].outlines

        turns = [LinearRing(r).is_ccw for r in outline.rings]

        assert turns == [True, False]

    def test_a_chain_s_own_end_inside_its_pad_starts(self) -> None:
        pad = scenarios.big_pad("R1-1", "A", scenarios.BIG_PAD_AT)
        board = BodyBoard.of(scenarios.body_board((pad,)), [pad.id])
        chain = board.chain("in", "A", (0.0, 0.0), (5.3, 0.2))
        scenario = BodiesScenario("own-end", (chain,), (board.body("R1", (pad,)),))

        # Refused, the run would raise; drawn straight, it has nothing to do.
        assert run(scenario).termination is Termination.NOTHING_TO_DO

    def test_a_pad_slides_over_another_net_s_pad_anchor_outside_its_copper(
        self,
    ) -> None:
        far = square((scenarios.IN_THE_WAY[0], -3.0), 0.5)
        anchored = Pad("U1-1", "1", "D", PadKind.SMD, scenarios.IN_THE_WAY, 0.0, far)
        scenario = scenarios.sliding_pad(pads=(anchored,))
        result = run(scenario)

        assert pad_at_end(result, scenario).contains(Point(scenarios.IN_THE_WAY))


ZONE_WIDTH = 0.25
"""mm, the zones' minimum fill width."""
ZONE_MARGIN = ViaZone("", {}, ZONE_WIDTH, 0.0).margin
"""mm inside its region a zone holds its copper's vertices."""


def plane(region: Polygon, clearance: float = scenarios.PAIR_CLEARANCE) -> ViaZone:
    """A zone of `region` on the body scenarios' layer."""
    return ViaZone("plane", {scenarios.BODY_LAYER: region}, ZONE_WIDTH, clearance)


def held(zone: ViaZone) -> BaseGeometry:
    """Where `zone` holds each vertex of copper it connects."""
    return zone_unions([zone])[scenarios.BODY_LAYER].centres


def depths(region: BaseGeometry, copper: BaseGeometry) -> list[float]:
    """How far inside `region` each corner of `copper` lies, negative
    outside."""
    assert isinstance(copper, Polygon)
    return [
        (1.0 if region.contains(Point(p)) else -1.0)
        * region.boundary.distance(Point(p))
        for p in copper.exterior.coords[:-1]
    ]


class TestZones:
    """Copper that zones of its net connect stays where they connect it,
    each vertex as a moving via's centre does."""

    def test_a_pad_its_route_pulls_toward_its_zone_s_edge_stops_inside(self) -> None:
        zone = plane(box(1.0, 0.2, 9.0, 4.0))
        scenario = scenarios.part_in_route(zones={"A": (zone,)})

        result = run(scenario)

        (pose,) = result.bodies
        first, _ = scenario.drawn[0]
        pad = moved(pose, copper(first))
        region = held(zone)
        assert region.buffer(NM_ROUNDING).contains(pad)
        # Its route would take it to the route's line, below the region.
        assert pad.bounds[1] < region.bounds[1] + PRESSED

    @pytest.mark.parametrize("shape", [False, True], ids=["pad", "copper shape"])
    def test_one_half_outside_its_zone_goes_no_further_out(self, shape: bool) -> None:
        # Where the zone holds its vertices is the pad's bottom half, y
        # pointing down, its top edge through the pad's middle: the chain
        # pulls the pad toward SLIDE_TO, its top corners further outside.
        # The hinge is too weak to hold them: only the check does.
        x, y = scenarios.SLIDE_FROM
        bottom = y + scenarios.BIG_PAD[1]
        zone = plane(box(-4.0, y - ZONE_MARGIN, 14.0, bottom + ZONE_MARGIN))
        scenario = scenarios.sliding_pad(zones=(zone,), shape=shape)
        params = replace(scenario.params, clearance_weight=0.1)
        scenario = replace(scenario, params=params)
        (pad,) = scenario.drawn[0]
        region = held(zone)
        start = depths(region, copper(pad))
        assert min(start) < -0.5
        goal = affinity.translate(
            copper(pad), scenarios.SLIDE_TO[0] - x, scenarios.SLIDE_TO[1] - y
        )
        assert min(depths(region, goal)) < min(start) - 1.0

        result = run(scenario)

        end = depths(region, pad_at_end(result, scenario))
        # Inside it stays inside; outside it goes no further out.
        for before, after in zip(start, end, strict=True):
            assert after >= min(before, 0.0) - NM_ROUNDING
        # Its chain slides it toward SLIDE_TO, pressing a top corner on the
        # depth it started at.
        assert image(result.bodies[0], scenarios.SLIDE_FROM)[0] < x - 1.0
        assert min(end) < min(start) + PRESSED

    def test_a_pad_in_its_zone_keeps_its_clearance_not_the_zone_s(self) -> None:
        # A track of net C at the pad's clearance above it, nearer than the
        # zone's clearance: the zone neither refuses the run nor pushes.
        top = scenarios.SLIDE_FROM[1] + scenarios.BIG_PAD[1] / 2
        y = top + TRACK_KEEPS
        near = Track("c", "C", scenarios.PAIR_WIDTH, LineString([(7.0, y), (9.0, y)]))
        zone = plane(box(-4.9, -4.9, 14.9, 4.9), clearance=2 * TRACK_KEEPS)

        held_by_zone = run(scenarios.sliding_pad(tracks=(near,), zones=(zone,)))
        free = run(scenarios.sliding_pad(tracks=(near,)))

        assert held_by_zone.bodies == free.bodies


VIA_RADIUS = scenarios.VIA_DIAMETER / 2
"""How far a via's centre keeps from a pad of its net, mm, with Allow via
in pad off: its ring may touch the pad, not overlap it."""


PARTLY_OFF = 1.2
"""mm from a BIG_PAD pad's centre to a via whose ring overlaps its edge
however the pad rotates: its centre at most 1.5 mm from the edge, half the
pad's diagonal, and at least 1 mm, half its side."""
MOVES = 0.5
"""mm a body pulled past a via of its net that it may not cover moves at
least, where nothing else holds it."""


class TestViaInPad:
    """With Allow via in pad off, a moving pad and a via of its net,
    standing still or moving, never overlap."""

    def test_a_pad_pulled_toward_a_static_via_of_its_net_stops_at_its_ring(
        self,
    ) -> None:
        scenario = scenarios.pad_to_via()
        first, _ = scenario.drawn[0]
        assert copper(first).distance(Point(scenarios.VIA_BESIDE)) > 1.0

        result = run(scenario)

        pad = moved(result.bodies[0], copper(first))
        distance = pad.distance(Point(scenarios.VIA_BESIDE))
        assert distance >= VIA_RADIUS - NM_ROUNDING
        assert distance < VIA_RADIUS + PRESSED

    def test_with_it_on_the_pad_covers_the_via(self) -> None:
        scenario = scenarios.pad_to_via(allow_via_in_pad=True)
        first, _ = scenario.drawn[0]

        result = run(scenario)

        pad = moved(result.bodies[0], copper(first))
        assert pad.contains(Point(scenarios.VIA_BESIDE).buffer(VIA_RADIUS))

    def test_a_pad_slides_over_no_static_via_of_its_net(self) -> None:
        via = scenarios.through_via("a", "A", scenarios.IN_THE_WAY)
        scenario = scenarios.sliding_pad(vias=(via,))

        result = run(scenario)

        pad = pad_at_end(result, scenario)
        assert pad.distance(Point(scenarios.IN_THE_WAY)) >= VIA_RADIUS - NM_ROUNDING

    def test_a_moving_fan_out_via_stops_with_its_ring_outside_its_pad(self) -> None:
        scenario = scenarios.fan_out_to_part()
        first, _ = scenario.drawn[0]

        result = run(scenario)

        pad = moved(result.bodies[0], copper(first))
        distance = pad.distance(Point(result.vias[0].position))
        assert distance >= VIA_RADIUS - NM_ROUNDING
        assert distance < VIA_RADIUS + PRESSED

    def test_a_moving_via_of_its_net_a_burst_would_carry_inside_ends_outside(
        self,
    ) -> None:
        scenario = scenarios.via_onto_pad(net="A")

        result = run(scenario)

        pad = pad_at_end(result, scenario)
        (via,) = result.vias
        assert pad.distance(Point(via.position)) >= VIA_RADIUS - NM_ROUNDING

    def test_a_via_of_its_net_its_pad_starts_over_is_no_refusal(self) -> None:
        # Its chain pulls the pad's anchor onto the via, deeper over it; the
        # via pushes the pad off, as a pad standing still pushes a via.
        scenario = scenarios.pad_to_via(scenarios.OVER_THE_VIA)
        first, _ = scenario.drawn[0]
        assert copper(first).contains(Point(scenarios.VIA_BESIDE))

        result = run(scenario)

        after = overlap(moved(result.bodies[0], copper(first)), scenarios.VIA_BESIDE)
        assert after >= -NM_ROUNDING

    def test_a_moving_via_of_its_net_its_pad_starts_over_is_pushed_out(
        self,
    ) -> None:
        # The via's chains pull it to the pad's middle, deeper inside it.
        x, y = scenarios.BIG_PAD_AT
        start = (x, y + VIA_RADIUS)
        scenario = scenarios.via_onto_pad(start=start, net="A")
        assert overlap(copper(scenario.drawn[0][0]), start) < 0.0

        result = run(scenario)

        (via,) = result.vias
        assert overlap(pad_at_end(result, scenario), via.position) >= -NM_ROUNDING

    def test_a_via_of_its_net_leaves_a_moving_pad_as_it_leaves_a_still_one(
        self,
    ) -> None:
        still = run(scenarios.via_in_pad(still=True))
        scenario = scenarios.via_in_pad()

        result = run(scenario)

        (left,) = still.vias
        (via,) = result.vias
        assert overlap(pad_at_end(result, scenario), via.position) >= -NM_ROUNDING
        assert via.position[1] <= left.position[1] + REPORTED

    def test_a_pad_starting_over_a_still_via_of_its_net_is_pushed_off_it(
        self,
    ) -> None:
        # The pad starts centred on the via, and its chain pulls its centre
        # to SLIDE_TO, where it still overlaps the via's ring, but less.
        assert scenarios.BIG_PAD[0] / 2 > PARTLY_OFF - VIA_RADIUS
        assert math.hypot(*scenarios.BIG_PAD) / 2 < PARTLY_OFF + VIA_RADIUS
        x, y = scenarios.SLIDE_TO
        at = (x + PARTLY_OFF, y)
        via = scenarios.through_via("a", "A", at)
        scenario = scenarios.sliding_pad(vias=(via,), start=at)

        result = run(scenario)

        assert overlap(pad_at_end(result, scenario), at) >= -NM_ROUNDING

    def test_a_moving_via_passes_over_a_moving_copper_shape_of_its_net(
        self,
    ) -> None:
        scenario = scenarios.via_onto_pad(net="A", shape=True)

        result = run(scenario)

        (via,) = result.vias
        shape = pad_at_end(result, scenario)
        assert shape.contains(Point(via.position).buffer(VIA_RADIUS))

    def test_a_moving_via_passes_over_a_copper_shape_beside_a_pad_of_its_net(
        self,
    ) -> None:
        # The body's pad of the via's net lies far from the via's path.
        far = scenarios.big_pad("R1-2", "A", (8.0, -3.0), scenarios.SMALL_PAD)
        scenario = scenarios.via_onto_pad(net="A", shape=True, also=(far,))

        result = run(scenario)

        (via,) = result.vias
        shape = pad_at_end(result, scenario)
        assert shape.contains(Point(via.position).buffer(VIA_RADIUS))

    def test_a_copper_shape_slides_over_a_static_via_of_its_net(self) -> None:
        via = scenarios.through_via("a", "A", scenarios.IN_THE_WAY)
        scenario = scenarios.sliding_pad(vias=(via,), shape=True)

        result = run(scenario)

        shape = pad_at_end(result, scenario)
        assert shape.contains(Point(scenarios.IN_THE_WAY).buffer(VIA_RADIUS))

    def test_a_copper_shape_beside_a_pad_of_its_net_slides_over_a_static_via(
        self,
    ) -> None:
        # The body's pad of the via's net ends 2.5 mm from the via.
        x, y = scenarios.SLIDE_FROM
        far = scenarios.big_pad("R1-2", "A", (x, y + 2.5), scenarios.SMALL_PAD)
        via = scenarios.through_via("a", "A", scenarios.IN_THE_WAY)
        scenario = scenarios.sliding_pad(vias=(via,), shape=True, also=(far,))

        result = run(scenario)

        shape = pad_at_end(result, scenario)
        assert shape.contains(Point(scenarios.IN_THE_WAY).buffer(VIA_RADIUS))

    def test_a_moving_via_starting_in_one_pad_enters_no_other_pad_of_its_net(
        self,
    ) -> None:
        # Two pads of its net 0.5 mm apart, narrower than the via: its
        # chains pull it out of the upper one toward y = 0, inside the lower.
        start = (5.0, 1.6)
        upper = scenarios.big_pad("R1-1", "A", (5.0, 2.0))
        lower = scenarios.big_pad("R1-2", "A", (5.0, -0.5))
        scenario = scenarios.via_onto_pad(upper, start, "A", also=(lower,))
        assert overlap(copper(upper), start) < 0.0
        assert overlap(copper(lower), start) > 0.0
        assert copper(lower).contains(Point(5.0, 0.0))

        result = run(scenario)

        (via,) = result.vias
        lower_at_end = moved(result.bodies[0], copper(lower))
        assert overlap(lower_at_end, via.position) >= -NM_ROUNDING

    def test_a_body_pulled_past_a_moving_via_of_its_net_moves(self) -> None:
        # The via's ring starts 0.1 mm right of the pad; the pull, +x, takes
        # the pad onto it.
        pad = scenarios.big_pad("R1-1", "A", (4.0, 2.0))
        scenario = scenarios.pulled_over_via((pad,), (5.4, 2.0))

        result = run(scenario)

        (pose,) = result.bodies
        (via,) = result.vias
        assert pose.translation[0] > MOVES
        assert overlap(moved(pose, copper(pad)), via.position) >= -NM_ROUNDING

    def test_a_body_pulled_past_a_still_via_of_its_net_slides(self) -> None:
        # The via's ring starts 0.1 mm right of the pad. The pull, mostly
        # +x, presses the pad onto it, and the pad slides down along it by
        # the pull's 0.8 mm.
        pad = scenarios.big_pad("R1-1", "A", (4.0, 2.0))
        at = (5.4, 2.0)
        scenario = scenarios.pulled_over_via(
            (pad,), at, still=True, pull_from=(9.0, 3.2)
        )

        result = run(scenario)

        (pose,) = result.bodies
        assert pose.translation[1] < -MOVES
        assert overlap(moved(pose, copper(pad)), at) >= -NM_ROUNDING

    def test_with_it_on_a_body_pulled_over_a_moving_via_moves_as_without_it(
        self,
    ) -> None:
        pad = scenarios.big_pad("R1-1", "A", (4.0, 2.0))
        allowed = scenarios.pulled_over_via((pad,), (4.8, 2.0), allow_via_in_pad=True)
        free = replace(allowed, chains=allowed.chains[:1], vias=())

        result = run(allowed)

        (pose,) = result.bodies
        (unhindered,) = run(free).bodies
        assert pose.translation[0] == pytest.approx(
            unhindered.translation[0], abs=REPORTED
        )

    @pytest.mark.parametrize("still", [False, True])
    def test_a_via_across_two_touching_pads_of_its_net_goes_deeper_into_neither(
        self, still: bool
    ) -> None:
        # The via's centre lies on the edge the pads share, its ring 0.3 mm
        # into each; the pull, +x, would take it deeper into the left one.
        left = scenarios.big_pad("R1-1", "A", (4.0, 2.0))
        right = scenarios.big_pad("R1-2", "A", (6.0, 2.0))
        at = (5.0, 2.0)

        result = run(scenarios.pulled_over_via((left, right), at, still=still))

        (pose,) = result.bodies
        via = at if still else result.vias[0].position
        for pad in (left, right):
            after = overlap(moved(pose, copper(pad)), via)
            assert after >= overlap(copper(pad), at) - NM_ROUNDING

    def test_a_pad_over_vias_of_its_net_wholly_inside_takes_none_deeper(
        self,
    ) -> None:
        # A grid of four vias, each 0.4 mm inside an edge; the pull, +x.
        pad = scenarios.big_pad("R1-1", "A", (4.0, 1.0), (2.4, 2.4))
        grid = ((3.2, 1.0), (4.8, 1.0), (4.0, 0.2), (4.0, 1.8))
        scenario = scenarios.pulled_over_via(
            (pad,), grid[0], still=True, also_still=grid[1:]
        )

        (pose,) = run(scenario).bodies

        for at in grid:
            after = overlap(moved(pose, copper(pad)), at)
            assert after >= overlap(copper(pad), at) - NM_ROUNDING

    @pytest.mark.parametrize("still", ["pad", "via"])
    def test_a_pad_and_a_via_of_its_net_pressed_together_end_touching(
        self, still: str
    ) -> None:
        # The via's ring starts 0.3 mm right of the pad: the via's chains
        # press it onto the still pad, or the pad's pull presses the pad
        # onto the still via.
        pad = scenarios.big_pad("R1-1", "A", (4.0, 2.0))
        at = (5.6, 2.0)
        if still == "pad":
            result = run(scenarios.via_to_still_pad(pad, at))
            (via,) = result.vias
            ends = copper(pad).distance(Point(via.position))
        else:
            result = run(scenarios.pulled_over_via((pad,), at, still=True))
            (pose,) = result.bodies
            ends = moved(pose, copper(pad)).distance(Point(at))

        assert ends >= VIA_RADIUS - NM_ROUNDING
        assert ends < VIA_RADIUS + PRESSED

    def test_a_moving_via_held_on_a_moving_pad_of_its_net_ends_touching(
        self,
    ) -> None:
        # The via's ring starts 0.1 mm right of the pad, its chains holding
        # it in x. The pull, mostly +x, presses the pad onto it, pushing it
        # against its chains, and the pad slides down along it by the
        # pull's 0.8 mm.
        pad = scenarios.big_pad("R1-1", "A", (4.0, 2.0))
        at = (5.4, 2.0)
        scenario = scenarios.pulled_over_via(
            (pad,), at, held_at=at, pull_from=(9.0, 3.2)
        )

        result = run(scenario)

        (pose,) = result.bodies
        (via,) = result.vias
        ends = moved(pose, copper(pad)).distance(Point(via.position))
        assert ends >= VIA_RADIUS - NM_ROUNDING
        assert ends < VIA_RADIUS + PRESSED
        assert pose.translation[1] < -MOVES

    def test_a_rerun_from_a_pad_pressed_on_a_moving_via_of_its_net_moves_nothing(
        self,
    ) -> None:
        # The pad's pull presses it onto the via, which its chains hold in
        # x. The rerun starts where the first run left them: the via, its
        # chains' far ends and the pull's moved back by the pad's
        # translation.
        pad = scenarios.big_pad("R1-1", "A", (4.0, 2.0))
        at = (5.4, 2.0)
        first = run(scenarios.pulled_over_via((pad,), at, held_at=at))
        (pose,) = first.bodies
        tx, ty = pose.translation
        vx, vy = first.vias[0].position
        x, y = scenarios.PULLED_FROM
        start = (vx - tx, vy - ty)
        again = scenarios.pulled_over_via(
            (pad,),
            start,
            held_at=(at[0] - tx, at[1] - ty),
            pull_from=(x - tx, y - ty),
        )

        result = run(again)

        (rerun,) = result.bodies
        assert math.hypot(*rerun.translation) < REPORTED
        assert math.dist(result.vias[0].position, start) < REPORTED

    def test_a_rerun_from_a_pad_pushed_off_a_via_of_its_net_moves_nothing(
        self,
    ) -> None:
        # The via's ring starts 0.5 mm into the pad past its right edge. The
        # rerun starts where the first run left the pad: the via and the
        # pull's far end moved back by the pad's translation.
        pad = scenarios.big_pad("R1-1", "A", (4.0, 2.0))
        at = (4.8, 2.0)
        (pose,) = run(scenarios.pulled_over_via((pad,), at, still=True)).bodies
        tx, ty = pose.translation
        x, y = scenarios.PULLED_FROM
        again = scenarios.pulled_over_via(
            (pad,), (at[0] - tx, at[1] - ty), still=True, pull_from=(x - tx, y - ty)
        )

        (rerun,) = run(again).bodies

        assert math.hypot(*rerun.translation) < REPORTED

    def test_a_pad_in_its_zone_slides_over_no_static_via_of_its_net(self) -> None:
        via = scenarios.through_via("a", "A", scenarios.IN_THE_WAY)
        zone = plane(box(-4.9, -4.9, 14.9, 4.9))
        scenario = scenarios.sliding_pad(vias=(via,), zones=(zone,))

        result = run(scenario)

        pad = pad_at_end(result, scenario)
        assert overlap(pad, scenarios.IN_THE_WAY) >= -NM_ROUNDING
        assert held(zone).buffer(NM_ROUNDING).contains(pad)


def overlap(pad: BaseGeometry, centre: tuple[float, float] | np.ndarray) -> float:
    """How far a via's ring at `centre` lies outside `pad`, negative where
    it overlaps the pad: its centre's signed distance from the pad,
    negative inside, less its radius."""
    at = Point(centre)
    distance = pad.boundary.distance(at)
    return (-distance if pad.contains(at) else distance) - VIA_RADIUS


def courtyards_at_end(
    result: RunResult, scenario: BodiesScenario
) -> list[BaseGeometry]:
    """Each body's courtyard where the run leaves it, in body order."""
    return [
        moved(pose, outline.geometry)
        for pose, body in zip(result.bodies, scenario.bodies, strict=True)
        for outline in body.outlines
        if outline.layer in COURTYARD_LAYERS
    ]


def tiny_part(
    board: BodyBoard,
    ref: str,
    net: str,
    at: tuple[float, float],
    yard: BaseGeometry,
    *,
    ends: tuple[ChainEnd, ...] = (),
    fixed: tuple[Courtyard, ...] = (),
) -> BodyInput:
    """A part of one SMALL_PAD pad of `net` at `at` and courtyard `yard`."""
    pad = scenarios.big_pad(f"{ref}-1", net, at, scenarios.SMALL_PAD)
    yards = Courtyard(ref, ref, "F.CrtYd", yard)
    return board.body(ref, (pad,), ends, courtyard=yards, fixed=fixed)


BIG_YARD = box(-1.0, -2.0, 4.0, 2.0)
"""A large part's courtyard, its one pad at its left end."""
SMALL_YARD = box(6.7, -0.3, 7.3, 0.3)
"""A small part's courtyard about its pad at (7, 0)."""
STOP = (-1.2, 0.0)
"""Where a pad of another net stands 0.4 mm left of the large part's pad."""


def small_part_into_big(*, fixed: bool) -> BodiesScenario:
    """A small part at (7, 0) whose chain of net B, from (2, 0) inside a
    large part's courtyard, pulls it in; the large part, of one pad of net
    A at (-0.5, 0), moves too unless `fixed`, only translating, a pad of
    net C at STOP stopping it from sliding away."""
    big = scenarios.big_pad("R1-1", "A", (-0.5, 0.0), scenarios.SMALL_PAD)
    small = scenarios.big_pad("R2-1", "B", (7.0, 0.0), scenarios.SMALL_PAD)
    stop = scenarios.big_pad("U1-1", "C", STOP, scenarios.SMALL_PAD)
    board = BodyBoard.of(
        scenarios.body_board((big, small, stop)),
        [small.id, *(() if fixed else (big.id,))],
    )
    chain = board.chain("in", "B", (2.0, 0.0), (7.0, 0.0))
    big_yard = Courtyard("R1", "R1", "F.CrtYd", BIG_YARD)
    still = (big_yard,) if fixed else ()
    small_body = tiny_part(
        board, "R2", "B", (7.0, 0.0), SMALL_YARD, ends=(ChainEnd(0, True),), fixed=still
    )
    big_body = board.body("R1", (big,), courtyard=big_yard, rotates=False)
    bodies = (small_body,) if fixed else (small_body, big_body)
    return BodiesScenario("small-part-into-big", (chain,), bodies, fixed=still)


def plus_sign(*, fixed: bool) -> BodiesScenario:
    """Two parts whose courtyards cross as a plus sign, no corner of either
    inside the other, R2 standing still if `fixed`."""
    across = box(-2.0, -0.2, 2.0, 0.2)
    down = box(-0.2, -2.0, 0.2, 2.0)
    first = scenarios.big_pad("R1-1", "A", (-1.5, 0.0), scenarios.SMALL_PAD)
    second = scenarios.big_pad("R2-1", "B", (0.0, 1.5), scenarios.SMALL_PAD)
    board = BodyBoard.of(
        scenarios.body_board((first, second)),
        [first.id, *(() if fixed else (second.id,))],
    )
    still = (Courtyard("R2", "R2", "F.CrtYd", down),) if fixed else ()
    bodies = [tiny_part(board, "R1", "A", (-1.5, 0.0), across, fixed=still)]
    if not fixed:
        bodies.append(tiny_part(board, "R2", "B", (0.0, 1.5), down))
    return BodiesScenario("plus-sign", (), tuple(bodies), fixed=still)


def side_by_side(gap: float) -> BodiesScenario:
    """Two parts of one SMALL_PAD pad of net A each, which nothing pulls,
    the second's SMALL_YARD courtyard `gap` right of the first's, at the
    default repulsion: only their courtyards see each other."""
    width = SMALL_YARD.bounds[2] - SMALL_YARD.bounds[0]
    at = (7.0, 0.0)
    beside = (at[0] + width + gap, at[1])
    first = scenarios.big_pad("R1-1", "A", at, scenarios.SMALL_PAD)
    second = scenarios.big_pad("R2-1", "A", beside, scenarios.SMALL_PAD)
    board = BodyBoard.of(scenarios.body_board((first, second)), [first.id, second.id])
    bodies = (
        tiny_part(board, "R1", "A", at, SMALL_YARD),
        tiny_part(
            board, "R2", "A", beside, affinity.translate(SMALL_YARD, width + gap)
        ),
    )
    params = replace(scenarios.PARAMS, repulsion=1.0)
    return BodiesScenario("side-by-side", (), bodies, params=params)


class TestCourtyards:
    def test_courtyards_beyond_their_range_push_no_part(self) -> None:
        result = run(side_by_side(COURTYARD_GAP + 1.2 * COURTYARD_RANGE))

        assert result.bodies == (BodyResult(0.0, (0.0, 0.0)),) * 2

    def test_courtyards_within_their_range_push_both_parts_apart(self) -> None:
        gap = COURTYARD_GAP + COURTYARD_RANGE / 2
        scenario = side_by_side(gap)

        result = run(scenario)

        first, second = courtyards_at_end(result, scenario)
        assert all(pose != BodyResult(0.0, (0.0, 0.0)) for pose in result.bodies)
        assert first.distance(second) > gap

    def test_two_parts_pulled_together_end_the_gap_apart(self) -> None:
        scenario = scenarios.courtyard_parts()

        result = run(scenario)

        first, second = courtyards_at_end(result, scenario)
        distance = first.distance(second)
        assert distance >= COURTYARD_GAP - NM_ROUNDING
        assert distance < COURTYARD_GAP + PRESSED

    def test_a_part_rotates_and_stops_at_a_fixed_part_s_courtyard(self) -> None:
        scenario = scenarios.courtyard_parts(fixed=True)

        result = run(scenario)

        (pose,) = result.bodies
        (yard,) = courtyards_at_end(result, scenario)
        (still,) = scenario.fixed
        distance = yard.distance(still.outline)
        assert abs(pose.angle) > math.radians(scenarios.PART_ROTATION / 2)
        assert distance >= COURTYARD_GAP - NM_ROUNDING
        assert distance < COURTYARD_GAP + PRESSED

    def test_a_front_and_a_back_courtyard_overlap_freely(self) -> None:
        scenario = scenarios.courtyard_parts(back=True)

        result = run(scenario)

        front, back = courtyards_at_end(result, scenario)
        assert front.intersection(back).area > 0.1

    @pytest.mark.parametrize("fixed", [True, False], ids=["fixed", "moving"])
    def test_a_small_part_is_not_left_inside_a_large_part_s_courtyard(
        self, fixed: bool
    ) -> None:
        scenario = small_part_into_big(fixed=fixed)

        result = run(scenario)

        small, *rest = courtyards_at_end(result, scenario)
        (big,) = rest or [scenario.fixed[0].outline]
        assert small.distance(big) >= COURTYARD_GAP - NM_ROUNDING
        assert not big.contains(small)

    def test_two_moving_courtyards_crossing_as_a_plus_start_too_close(
        self,
    ) -> None:
        found = start_of(plus_sign(fixed=False))

        assert found
        assert {v.bodies for v in found} == {frozenset({0, 1})}
        assert {(v.subject, v.obstacle) for v in found} <= {
            ("courtyard of R1", "courtyard of R2"),
            ("courtyard of R2", "courtyard of R1"),
        }

    def test_a_courtyard_crossing_a_fixed_one_as_a_plus_starts_too_close(
        self,
    ) -> None:
        found = start_of(plus_sign(fixed=True))

        assert found
        assert {(v.subject, v.obstacle, v.bodies) for v in found} == {
            ("courtyard of R1", "courtyard of R2", frozenset({0}))
        }

    @pytest.mark.parametrize("fixed", [True, False], ids=["fixed", "moving"])
    def test_a_courtyard_holding_another_whole_starts_too_close(
        self, fixed: bool
    ) -> None:
        big = scenarios.big_pad("R1-1", "A", (-0.5, 0.0), scenarios.SMALL_PAD)
        small = scenarios.big_pad("R2-1", "B", (2.0, 0.0), scenarios.SMALL_PAD)
        board = BodyBoard.of(
            scenarios.body_board((big, small)),
            [big.id, *(() if fixed else (small.id,))],
        )
        inner = Courtyard("R2", "R2", "F.CrtYd", box(1.7, -0.3, 2.3, 0.3))
        outer = Courtyard("R1", "R1", "F.CrtYd", BIG_YARD)
        bodies = [board.body("R1", (big,), courtyard=outer, fixed=(inner,) * fixed)]
        if not fixed:
            bodies.append(board.body("R2", (small,), courtyard=inner))

        found = start_of(BodiesScenario("held", (), tuple(bodies)))

        # Moving, the small courtyard's ring is held by the large one's;
        # fixed, the large ring holds the small courtyard of its field.
        expected = (
            ("courtyard of R1", "courtyard of R2", frozenset({0}))
            if fixed
            else ("courtyard of R2", "courtyard of R1", frozenset({0, 1}))
        )
        assert {(v.subject, v.obstacle, v.bodies) for v in found} == {expected}
        ids = (("R1",), ("R2",)) if fixed else (("R2",), ("R1",))
        assert {(v.subject_ids, v.obstacle_ids) for v in found} == {ids}


def pads_apart(gap: float, *, fixed: bool = False) -> BodiesScenario:
    """Two parts of one SMALL_PAD pad of net A each, R2's copper `gap` right
    of R1's, negative where they overlap, R2 standing still if `fixed`, at
    the default repulsion: only their pads on the pad layer see each
    other."""
    width = scenarios.SMALL_PAD[0]
    pads = [
        replace(scenarios.big_pad(f"{ref}-1", "A", at, scenarios.SMALL_PAD), owner=ref)
        for ref, at in (("R1", (5.0, 0.0)), ("R2", (5.0 + width + gap, 0.0)))
    ]
    moving = pads[:1] if fixed else pads
    board = BodyBoard.of(scenarios.body_board(pads), [p.id for p in moving])
    clearance = scenarios.PAIR_CLEARANCE
    owners = [p.owner for p in moving if p.owner is not None]
    field = build_pad_obstacles(board.snapshot, clearance, owners)
    bodies: list[BodyInput] = []
    for ref, pad in zip(owners, moving, strict=True):
        body = board.body(ref, (pad,))
        on_pads = pad_outline(pad, ref, scenarios.BODY_LAYER, clearance, field)
        bodies.append(replace(body, outlines=(*body.outlines, on_pads)))
    params = replace(scenarios.PARAMS, repulsion=1.0)
    return BodiesScenario("pads-apart", (), tuple(bodies), params=params)


def pads_at_end(result: RunResult, scenario: BodiesScenario) -> list[BaseGeometry]:
    """Each body's pads on their pad layer where the run leaves them, in
    body order."""
    return [
        moved(pose, outline.geometry)
        for pose, body in zip(result.bodies, scenario.bodies, strict=True)
        for outline in body.outlines
        if is_pad_layer(outline.layer)
    ]


class TestPadsOfOtherFootprints:
    @pytest.mark.parametrize("fixed", [True, False], ids=["fixed", "moving"])
    def test_pads_of_one_net_nearer_than_their_clearance_start(
        self, fixed: bool
    ) -> None:
        assert start_of(pads_apart(scenarios.PAIR_CLEARANCE / 4, fixed=fixed)) == []

    @pytest.mark.parametrize("fixed", [True, False], ids=["fixed", "moving"])
    def test_pads_of_one_net_overlapping_start_too_close(self, fixed: bool) -> None:
        found = start_of(pads_apart(-0.05, fixed=fixed))

        assert found
        assert {v.bodies for v in found} == {frozenset({0} if fixed else {0, 1})}
        assert {(v.subject, v.obstacle) for v in found} <= {
            ("pad R1-1", "pad R2-1"),
            ("pad R2-1", "pad R1-1"),
        }

    def test_pads_beyond_their_range_push_no_part(self) -> None:
        result = run(pads_apart(scenarios.PAIR_CLEARANCE + 1.2 * COURTYARD_RANGE))

        assert result.bodies == (BodyResult(0.0, (0.0, 0.0)),) * 2

    def test_pads_within_their_range_push_both_parts_apart(self) -> None:
        gap = scenarios.PAIR_CLEARANCE + COURTYARD_RANGE / 2
        scenario = pads_apart(gap)

        result = run(scenario)

        first, second = pads_at_end(result, scenario)
        assert all(pose != BodyResult(0.0, (0.0, 0.0)) for pose in result.bodies)
        assert first.distance(second) > gap
