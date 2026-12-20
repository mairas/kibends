"""A run's moving footprints, read from a board up to the optimizer's
result: the chains cut and carried at their pads, and the judges' fixed
point (`run`)."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import kipy.board_types as kbt
import numpy as np
import pytest
from conftest import (
    NM_ROUNDING,
    PAD_HALF_SIZE,
    FakeBoard,
    FakeKiCad,
    kipy_copper_zone,
    kipy_footprint,
    kipy_pad,
    kipy_polygon,
    kipy_rect,
    kipy_segment,
    kipy_track,
    kipy_via,
    kipy_zone,
)
from kipy.geometry import PolygonWithHoles
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.wrapper import Wrapper
from shapely import affinity
from shapely.geometry import LineString, box
from shapely.geometry.base import BaseGeometry

import kibends.run as pipeline
from kibends.bursts import INSIDE_TOLERANCE, OptimizerSettings
from kibends.chain import NM_PER_MM, Point2
from kibends.present import SmoothValues, smooth_options
from kibends.results import BodyResult, RunResult

FAST = OptimizerSettings(
    spacing=0.3, coarse_spacings=(), settled_change=0.003, burst_maxiter=30
)
"""A schedule short enough for the fast tier."""
OFF = 1.0
"""How far below the straight route `part`'s pads lie, mm."""
LEFT = (4.2, OFF)
RIGHT = (5.8, OFF)
"""Where `part`'s pads, of nets A and B, are anchored."""


def part(
    *items: Wrapper,
    fp_id: str = "R1",
    nets: tuple[str, str] = ("A", "B"),
    dx: float = 0.0,
    dy: float = 0.0,
) -> kbt.FootprintInstance:
    """A part of reference `fp_id` with pads of `nets` at `LEFT` and `RIGHT`
    shifted by (`dx`, `dy`), holding `items` too."""
    return kipy_footprint(
        fp_id,
        fp_id,
        items=[
            kipy_pad(f"{fp_id}-1", nets[0], LEFT[0] + dx, LEFT[1] + dy, number="1"),
            kipy_pad(f"{fp_id}-2", nets[1], RIGHT[0] + dx, RIGHT[1] + dy, number="2"),
            *items,
        ],
        position=(5 + dx, OFF + dy),
    )


def route() -> list[kbt.Track]:
    """A track from (0, 0) to `part`'s first pad, one from its second to
    (10, 0): the part pulled toward the straight route."""
    return [
        kipy_track("a", "A", (0, 0), LEFT),
        kipy_track("b", "B", RIGHT, (10, 0)),
    ]


def smooth(
    monkeypatch: pytest.MonkeyPatch,
    fake: FakeBoard,
    *,
    move: bool = True,
    turn: bool = True,
    repulsion: float | None = None,
) -> RunResult:
    """The optimizer's result of a dry run on `fake`, moving the selected
    footprints with `move`, turning them with `turn`, with the weight of
    `repulsion` where given."""
    results: list[RunResult] = []

    def kicad(**_options: object) -> FakeKiCad:
        return FakeKiCad(fake)

    monkeypatch.setattr(pipeline.kipy, "KiCad", kicad)
    monkeypatch.setattr(
        pipeline, "optimize_chains", spying(pipeline.optimize_chains, results)
    )
    options = replace(
        smooth_options(SmoothValues(dry_run=True)),
        settings=FAST,
        move_footprints=move,
        turn_footprints=turn,
    )
    if repulsion is not None:
        options = replace(options, params=replace(options.params, repulsion=repulsion))

    pipeline.run_smooth(options)

    (result,) = results
    return result


def spying[**P](
    real: Callable[P, RunResult], results: list[RunResult]
) -> Callable[P, RunResult]:
    """`real`, keeping each result in `results`."""

    def spy(*args: P.args, **kwargs: P.kwargs) -> RunResult:
        result = real(*args, **kwargs)
        results.append(result)
        return result

    return spy


def board(
    selection: Sequence[Wrapper],
    tracks: Sequence[kbt.Track],
    footprints: Sequence[kbt.FootprintInstance],
    *,
    vias: Sequence[kbt.Via] = (),
    zones: Sequence[kbt.Zone] = (),
    pad_shapes: Mapping[str, PolygonWithHoles] | None = None,
) -> FakeBoard:
    return FakeBoard(
        selection=list(selection),
        tracks=list[kbt.Track | kbt.ArcTrack](tracks),
        vias=list(vias),
        footprints=list(footprints),
        zones=list(zones),
        pad_shapes=dict(pad_shapes or {}),
    )


def ends(result: RunResult) -> list[tuple[Point2, Point2]]:
    """Each chain's first and last point as the optimizer leaves them."""
    return [(point(c.polyline[0]), point(c.polyline[-1])) for c in result.chains]


def point(p: np.ndarray) -> Point2:
    return float(p[0]), float(p[1])


def image(pose: BodyResult, p: Point2) -> Point2:
    return point(pose.apply(np.array([p]))[0])


def near(a: Point2, b: Point2) -> bool:
    return math.dist(a, b) <= NM_ROUNDING


def moved(pose: BodyResult, geometry: BaseGeometry) -> BaseGeometry:
    c, s = math.cos(pose.angle), math.sin(pose.angle)
    return affinity.affine_transform(geometry, [c, -s, s, c, *pose.translation])


def square(at: Point2) -> BaseGeometry:
    """A fake board's pad's copper anchored at `at`."""
    x, y = at
    h = PAD_HALF_SIZE
    return box(x - h, y - h, x + h, y + h)


def track_copper(track: kbt.Track) -> BaseGeometry:
    """`track`'s copper: its centreline grown by its half width."""
    ends = [(p.x / NM_PER_MM, p.y / NM_PER_MM) for p in (track.start, track.end)]
    return LineString(ends).buffer(track.width / NM_PER_MM / 2)


def fixed_lines(log: Sequence[str]) -> list[str]:
    return [line.strip() for line in log if "stays fixed" in line]


class TestPartInRoute:
    def test_its_two_chains_end_on_its_anchors_carried_as_it_moves(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fp = part()

        result = smooth(monkeypatch, board([*route(), fp], route(), [fp]))

        (pose,) = result.bodies
        # Pulled toward the straight route, up the board.
        assert image(pose, LEFT)[1] < OFF - 0.3
        (_, a_end), (b_start, _) = ends(result)
        assert near(a_end, image(pose, LEFT))
        assert near(b_start, image(pose, RIGHT))

    def test_held_from_turning_it_only_translates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fp = part()

        result = smooth(monkeypatch, board([*route(), fp], route(), [fp]), turn=False)

        (pose,) = result.bodies
        assert pose.angle == 0.0
        assert pose.translation[1] < -0.3

    def test_without_the_switch_it_gives_the_bits_of_its_route_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fp = part()

        with_part = smooth(
            monkeypatch, board([*route(), fp], route(), [fp]), move=False
        )
        alone = smooth(monkeypatch, board(route(), route(), [fp]), move=False)

        assert with_part.bodies == ()
        assert len(with_part.chains) == len(alone.chains)
        for a, b in zip(with_part.chains, alone.chains, strict=True):
            assert np.array_equal(a.polyline, b.polyline)
        # The part stays: its pads pin the chains' ends.
        (_, a_end), (b_start, _) = ends(with_part)
        assert (a_end, b_start) == (LEFT, RIGHT)

    def test_a_part_selected_alone_moves_as_other_copper_pushes_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # An unselected track of another net runs 0.5 mm above its pads.
        above = kipy_track("u", "C", (3, OFF - 0.9), (7, OFF - 0.9))
        fp = part()

        result = smooth(monkeypatch, board([fp], [above], [fp]))

        assert result.chains == ()
        (pose,) = result.bodies
        assert image(pose, LEFT)[1] > OFF + 0.01

    def test_a_part_not_selected_stays(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fp = part()

        result = smooth(monkeypatch, board(route(), route(), [fp]))

        assert result.bodies == ()


L_ANCHOR = (4.2, 1.8)
"""`l_pad`'s anchor, at the far end of its arm along y."""


def l_pad() -> kbt.FootprintInstance:
    """A part of one L-shaped pad of net A, its arms along x from (4, 0)
    and along y down to its anchor: a track crossing the x arm gets no stub
    to the anchor and connects at a point."""
    fp = kipy_footprint(
        "R1",
        "R1",
        items=[kipy_pad("R1-1", "A", *L_ANCHOR, number="1")],
        position=L_ANCHOR,
    )
    return fp


L_SHAPE = kipy_polygon([(4, 0), (6, 0), (6, 0.4), (4.4, 0.4), (4.4, 2), (4, 2)])


class TestCarriedEnds:
    def test_a_track_crossing_a_pad_off_its_anchor_is_carried_at_its_point(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The route bends toward the pad's x arm and crosses it at x = 5.8.
        tracks = [
            kipy_track("a1", "A", (3, -3), (5.8, -1)),
            kipy_track("a2", "A", (5.8, -1), (5.8, 3)),
        ]
        fp = l_pad()

        result = smooth(
            monkeypatch,
            board([*tracks, fp], tracks, [fp], pad_shapes={"R1-1": L_SHAPE}),
        )

        (pose,) = result.bodies
        assert pose != BodyResult(0.0, (0.0, 0.0))
        (_, into), (out_of, _) = ends(result)
        at = image(pose, (5.8, 0.2))
        assert near(into, at)
        assert near(out_of, at)

    def test_a_track_over_an_anchor_is_two_chains_carried_there(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Track a runs on past pad 1's anchor to (4.2, 3).
        tracks = [
            kipy_track("a", "A", (0, 0), LEFT),
            kipy_track("a2", "A", LEFT, (4.2, 3)),
            route()[1],
        ]
        fp = part()

        result = smooth(monkeypatch, board([*tracks, fp], tracks, [fp]))

        (pose,) = result.bodies
        at = image(pose, LEFT)
        on = [e for chain in ends(result) for e in chain if near(e, at)]
        assert len(on) == 2

    def test_a_junction_on_an_anchor_is_carried_whole(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Three tracks of net A meet on pad 1's anchor: the junction's ends
        # move with the part, all three, as a moving via's do.
        tracks = [
            kipy_track("a", "A", (0, 0), LEFT),
            kipy_track("a2", "A", LEFT, (4.2, 3)),
            kipy_track("a3", "A", LEFT, (2, 3)),
            route()[1],
        ]
        fp = part()

        result = smooth(monkeypatch, board([*tracks, fp], tracks, [fp]))

        (pose,) = result.bodies
        assert pose != BodyResult(0.0, (0.0, 0.0))
        at = image(pose, LEFT)
        on = [e for chain in ends(result) for e in chain if near(e, at)]
        assert len(on) == 3

    def test_a_track_between_two_pads_of_a_part_is_carried_at_both(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        third = kipy_pad("R1-3", "A", 4.2, OFF + 1, number="3")
        bridge = kipy_track("c", "A", LEFT, (4.2, OFF + 1))
        tracks = [*route(), bridge]
        fp = part(third)

        result = smooth(monkeypatch, board([*tracks, fp], tracks, [fp]))

        (pose,) = result.bodies
        assert pose != BodyResult(0.0, (0.0, 0.0))
        (bridged,) = [
            e for e in ends(result) if near(e[1], image(pose, (4.2, OFF + 1)))
        ]
        assert near(bridged[0], image(pose, LEFT))

    def test_a_short_track_between_two_parts_is_carried_by_both(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # R2's pads lie 2.4 mm right of R1's: its pad 1 of net B, which a
        # short track joins to R1's pad 2, and its pad 2 of net E, routed on.
        first, second = part(), part(fp_id="R2", nets=("B", "E"), dx=2.4)
        joined = (LEFT[0] + 2.4, OFF)
        tracks = [
            route()[0],
            kipy_track("s", "B", RIGHT, joined),
            kipy_track("e", "E", (RIGHT[0] + 2.4, OFF), (12, 0)),
        ]

        result = smooth(
            monkeypatch,
            board([*tracks, first, second], tracks, [first, second]),
        )

        one, two = result.bodies
        assert one != two
        (short,) = [e for e in ends(result) if near(e[0], image(one, RIGHT))]
        assert near(short[1], image(two, joined))

    def test_a_track_between_a_pad_and_a_moving_via_is_carried_by_both(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        via = kipy_via("v", "B", 7, OFF)
        tracks = [
            route()[0],
            kipy_track("b", "B", RIGHT, (7, OFF)),
            kipy_track("bb", "B", (7, OFF), (10, 0), layer=BL.BL_B_Cu),
        ]
        fp = part()

        result = smooth(
            monkeypatch, board([*tracks, via, fp], tracks, [fp], vias=[via])
        )

        (pose,) = result.bodies
        (moved_via,) = result.vias
        (fan,) = [e for e in ends(result) if near(e[0], image(pose, RIGHT))]
        assert near(fan[1], moved_via.position)


class TestFixedPoint:
    def test_a_via_the_pad_fixes_fixes_the_part_and_both_stay(
        self, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        # The via's ring reaches into pad 1's copper; a track of the route
        # ends at the via, which is all that would let it move.
        via = kipy_via("v", "A", 4.2, OFF - 0.5)
        tracks = [
            kipy_track("a", "A", (0, 0), (4.2, OFF - 0.5)),
            kipy_track("a2", "A", (4.2, OFF - 0.5), LEFT),
            route()[1],
        ]
        fp = part()

        result = smooth(
            monkeypatch, board([*tracks, via, fp], tracks, [fp], vias=[via])
        )

        assert (result.bodies, result.vias) == ((), ())
        lines = fixed_lines(log)
        assert "DEBUG Footprint R1 stays fixed: via v connects to it" in lines
        assert any(line.startswith("DEBUG Via v ") for line in lines)

    def test_two_parts_starting_too_close_both_stay_pinning_their_chains(
        self, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        # R2's pads lie 0.1 mm below R1's, of other nets: half the clearance.
        first = part()
        second = part(fp_id="R2", nets=("C", "D"), dy=2 * PAD_HALF_SIZE + 0.1)

        result = smooth(
            monkeypatch,
            board([*route(), first, second], route(), [first, second]),
        )

        assert result.bodies == ()
        (_, a_end), (b_start, _) = ends(result)
        assert (a_end, b_start) == (LEFT, RIGHT)
        reasons = fixed_lines(log)
        for reference in ("R1", "R2"):
            (line,) = [r for r in reasons if f"Footprint {reference} " in r]
            assert "its copper starts inside a clearance at" in line

    def test_a_part_whose_own_pads_crowd_each_other_moves(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Its two pads stand 0.1 mm apart, half the clearance; they move
        # together, so they stay as far apart.
        fp = kipy_footprint(
            "R1",
            "R1",
            items=[
                kipy_pad("R1-1", "A", 4.7, OFF, number="1"),
                kipy_pad("R1-2", "B", 5.3, OFF, number="2"),
            ],
            position=(5, OFF),
        )
        tracks = [
            kipy_track("a", "A", (0, 0), (4.7, OFF)),
            kipy_track("b", "B", (5.3, OFF), (10, 0)),
        ]

        result = smooth(monkeypatch, board([*tracks, fp], tracks, [fp]))

        (pose,) = result.bodies
        assert pose != BodyResult(0.0, (0.0, 0.0))


def test_a_moving_pad_keeps_out_of_a_rule_area_keeping_out_pads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The area, which keeps out pads only, lies across the straight route,
    # where the part's pads would go without it.
    area = box(3, -0.1, 7, 0.3)
    keepout = kipy_zone(
        kipy_rect(*area.bounds),
        [BL.BL_F_Cu],
        keepout_tracks=False,
        keepout_pads=True,
    )
    fp = part()

    def pads_in_area(zones: Sequence[kbt.Zone]) -> float:
        result = smooth(monkeypatch, board([*route(), fp], route(), [fp], zones=zones))
        (pose,) = result.bodies
        return sum(
            area.intersection(moved(pose, square(at))).area for at in (LEFT, RIGHT)
        )

    assert pads_in_area([]) > 0.01
    assert pads_in_area([keepout]) <= NM_ROUNDING


class TestPadRules:
    def test_a_moving_pad_stays_in_the_zone_connecting_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The zone of net A reaches pad 1's lower edge only: the straight
        # route would pull the pad up out of it.
        region = box(3.5, OFF + 0.1, 4.9, OFF + 1)
        zone = kipy_copper_zone("plane", "A", kipy_rect(*region.bounds), [BL.BL_F_Cu])
        fp = part()

        def pad_in_zone(zones: Sequence[kbt.Zone]) -> bool:
            result = smooth(
                monkeypatch, board([*route(), fp], route(), [fp], zones=zones)
            )
            (pose,) = result.bodies
            return region.intersection(moved(pose, square(LEFT))).area > 0

        assert not pad_in_zone([])
        assert pad_in_zone([zone])

    def test_a_moving_pad_keeps_its_own_clearance(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Pad 1's override, three times the netclass clearance, is all that
        # holds it below the track of net C that the route pulls it toward.
        # Without repulsion, which would hold it well away, the pull presses
        # it against the clearance it keeps.
        override = 0.6
        fp = kipy_footprint(
            "R1",
            "R1",
            items=[
                kipy_pad("R1-1", "A", *LEFT, override=override, number="1"),
                kipy_pad("R1-2", "B", *RIGHT, number="2"),
            ],
            position=(5, OFF),
        )
        above = kipy_track("u", "C", (3, -0.6), (5, -0.6))

        result = smooth(
            monkeypatch,
            board([*route(), fp], [*route(), above], [fp]),
            repulsion=0.0,
        )

        (pose,) = result.bodies
        assert image(pose, LEFT)[1] < OFF - 0.3
        gap = moved(pose, square(LEFT)).distance(track_copper(above))
        assert gap >= override - INSIDE_TOLERANCE


CLEARANCE = 0.2
"""The fake board's netclass clearance, mm."""
SHAPE_WIDTH = 0.1
"""The stroke of `TestCopperShape`'s copper shapes, mm."""


class TestCopperShape:
    def test_it_moves_with_its_part_pins_nothing_and_keeps_clear(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The part's shape of net B runs from pad 2 left to 0.15 mm short of
        # pad 1, and right to a bar up across track b, below a track of net
        # C. Without repulsion, which would hold the part well away, the
        # route pulls the part up past the track, which the bar must clear.
        top, foot = (6.6, 0.2), (6.6, OFF)
        shape = [
            kipy_segment((4.65, OFF), (6.6, OFF), width=SHAPE_WIDTH, net="B"),
            kipy_segment(top, foot, width=SHAPE_WIDTH, net="B", shape_id="bar"),
        ]
        above = kipy_track("u", "C", (6.2, -0.4), (7.0, -0.4))
        fp = part(*shape)

        result = smooth(
            monkeypatch,
            board([*route(), fp], [*route(), above], [fp]),
            repulsion=0.0,
        )

        (pose,) = result.bodies
        assert pose != BodyResult(0.0, (0.0, 0.0))
        # Track b, carried at pad 2, crossed the shape: only its ends are
        # pinned.
        _, b = result.chains
        assert near(point(b.polyline[0]), image(pose, RIGHT))
        assert np.flatnonzero(b.fixed).tolist() == [0, len(b.polyline) - 1]
        bar = LineString([top, foot]).buffer(SHAPE_WIDTH / 2)
        gap = moved(pose, bar).distance(track_copper(above))
        assert gap >= CLEARANCE - INSIDE_TOLERANCE
