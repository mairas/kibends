"""A run's moving footprints, read from a board up to the optimizer's
result: the chains cut and carried at their pads, and the judges' fixed
point (`run`)."""

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from typing import NamedTuple, cast

import kipy.board_types as kbt
import numpy as np
import pytest
from conftest import (
    NM_ROUNDING,
    PAD_HALF_SIZE,
    PRESSED,
    FakeBoard,
    FakeKiCad,
    kipy_copper_zone,
    kipy_footprint,
    kipy_pad,
    kipy_polygon,
    kipy_rect,
    kipy_rectangle,
    kipy_segment,
    kipy_text,
    kipy_track,
    kipy_via,
    kipy_zone,
    netclass,
    rotate_field,
)
from kipy.geometry import Angle, PolygonWithHoles, Vector2
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.proto.board.board_types_pb2 import PadType
from kipy.wrapper import Wrapper
from shapely import affinity, relate_pattern
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

import kibends.run as pipeline
from kibends.bursts import INSIDE_TOLERANCE, OptimizerSettings
from kibends.chain import NM_PER_MM, Point2
from kibends.energy import FloatArray
from kibends.inside import INSIDE_MESSAGE, InsideClearanceError
from kibends.members import RigidOutline
from kibends.neighbours import ChainInput
from kibends.obstacles import COURTYARD_GAP, COURTYARD_RANGE, HOLE_CLEARANCE, Obstacles
from kibends.optimize import BodyInput
from kibends.pair_blocks import PairBlock
from kibends.place import STEPS_PER_DEGREE
from kibends.present import SmoothValues, smooth_options
from kibends.results import BodyResult, ChainResult, RunResult
from kibends.simplify import simplify_chains
from kibends.snapshot import pad_layer
from kibends.vias import StaticPad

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
    rotate: bool = True,
    repulsion: float | None = None,
    bodies: list[Sequence[BodyInput]] | None = None,
    scope: pipeline.ScopeOption = pipeline.ScopeOption.SELECTION,
    hole_clearance: float | None = None,
    ground: tuple[str, ...] = (),
    pads: list[Sequence[StaticPad]] | None = None,
) -> RunResult:
    """The optimizer's result of a dry run on `fake` in `scope`, moving the
    footprints with `move`, rotating them with `rotate`, with the weight of
    `repulsion`, the `hole_clearance` and the `ground` nets where given;
    the bodies and the static pads the optimizer was given go into
    `bodies` and `pads` where given."""
    results: list[RunResult] = []

    def kicad(**_options: object) -> FakeKiCad:
        return FakeKiCad(fake)

    monkeypatch.setattr(pipeline.kipy, "KiCad", kicad)
    monkeypatch.setattr(
        pipeline,
        "optimize_chains",
        spying(
            pipeline.optimize_chains,
            results,
            [] if bodies is None else bodies,
            [] if pads is None else pads,
        ),
    )
    options = replace(
        smooth_options(SmoothValues(dry_run=True)),
        settings=FAST,
        move_footprints=move,
        rotate_footprints=rotate,
        scope=scope,
        hole_clearance=hole_clearance,
        ground_nets=ground,
    )
    if repulsion is not None:
        options = replace(options, params=replace(options.params, repulsion=repulsion))

    pipeline.run_smooth(options)

    (result,) = results
    return result


def spying[**P](
    real: Callable[P, RunResult],
    results: list[RunResult],
    bodies: list[Sequence[BodyInput]],
    pads: list[Sequence[StaticPad]],
) -> Callable[P, RunResult]:
    """`real`, keeping each result in `results`, the bodies it was given in
    `bodies` and the static pads in `pads`."""

    def spy(*args: P.args, **kwargs: P.kwargs) -> RunResult:
        result = real(*args, **kwargs)
        results.append(result)
        bodies.append(cast(Sequence[BodyInput], kwargs.get("bodies", ())))
        pads.append(cast(Sequence[StaticPad], kwargs.get("static_pads", ())))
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
    shapeless: Collection[str] = (),
    layers: Sequence[BL.ValueType] = (BL.BL_F_Cu, BL.BL_B_Cu),
) -> FakeBoard:
    return FakeBoard(
        selection=list(selection),
        tracks=list[kbt.Track | kbt.ArcTrack](tracks),
        vias=list(vias),
        footprints=list(footprints),
        zones=list(zones),
        pad_shapes=dict(pad_shapes or {}),
        shapeless=set(shapeless),
        enabled_layers=list(layers),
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


def slanted_route() -> list[kbt.Track]:
    """`route` with its second track ending 3 mm up the board: the part is
    pulled round as well as toward it."""
    return [
        kipy_track("a", "A", (0, 0), LEFT),
        kipy_track("b", "B", RIGHT, (10, -3)),
    ]


def rotating_run(
    monkeypatch: pytest.MonkeyPatch, value: str | None, *, rotate: bool = True
) -> tuple[BodyInput, BodyResult]:
    """The body `part` gives on `slanted_route` with its `Kibends.Rotate`
    field giving `value`, none for None, and where the run leaves it."""
    fp = part(*([] if value is None else [rotate_field(value)]))
    given: list[Sequence[BodyInput]] = []
    result = smooth(
        monkeypatch,
        board([*slanted_route(), fp], slanted_route(), [fp]),
        rotate=rotate,
        bodies=given,
    )
    ((body,),) = given
    (pose,) = result.bodies
    return body, pose


class TestRotateField:
    def test_false_keeps_the_part_s_orientation_as_it_translates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        body, pose = rotating_run(monkeypatch, "false")

        assert not body.rotates
        assert pose.angle == 0.0
        assert math.hypot(*pose.translation) > 0.3

    @pytest.mark.parametrize("value", [None, "true", "no"])
    def test_true_none_or_another_value_lets_it_rotate(
        self, monkeypatch: pytest.MonkeyPatch, value: str | None
    ) -> None:
        body, pose = rotating_run(monkeypatch, value)

        assert body.rotates
        assert pose.angle != 0.0

    def test_true_cannot_rotate_it_against_the_switch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        body, pose = rotating_run(monkeypatch, "true", rotate=False)

        assert not body.rotates
        assert pose.angle == 0.0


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

    def test_held_from_rotating_it_only_translates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fp = part()

        result = smooth(monkeypatch, board([*route(), fp], route(), [fp]), rotate=False)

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


def second_route() -> list[kbt.Track]:
    """`route` for a part of nets C and D, BELOW mm lower."""
    return [
        kipy_track("c", "C", (0, BELOW), (LEFT[0], LEFT[1] + BELOW)),
        kipy_track("d", "D", (RIGHT[0], RIGHT[1] + BELOW), (10, BELOW)),
    ]


BELOW = 5.0
"""How far `second_route` lies below `route`, mm."""


class TestNothingSelectedElseBoard:
    """The panel's run: with nothing selected, the whole board."""

    def test_every_part_is_a_candidate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        first, second = part(), part(fp_id="R2", nets=("C", "D"), dy=BELOW)
        tracks = [*route(), *second_route()]
        given: list[Sequence[BodyInput]] = []

        result = smooth(
            monkeypatch,
            board([], tracks, [first, second]),
            bodies=given,
            scope=pipeline.ScopeOption.SELECTION_ELSE_BOARD,
        )

        assert [b.description for b in given[0]] == ["R1", "R2"]
        for pose, dy in zip(result.bodies, (0.0, BELOW), strict=True):
            # Each pulled toward its straight route, up the board.
            assert image(pose, (LEFT[0], LEFT[1] + dy))[1] < OFF + dy - 0.3

    def test_without_the_switch_no_part_is(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fp = part()

        result = smooth(
            monkeypatch,
            board([], route(), [fp]),
            move=False,
            scope=pipeline.ScopeOption.SELECTION_ELSE_BOARD,
        )

        assert result.bodies == ()
        (_, a_end), (b_start, _) = ends(result)
        assert (a_end, b_start) == (LEFT, RIGHT)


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

    def test_a_selection_of_a_part_with_no_copper_stays_committing_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fp = kipy_footprint("L1", "L1", items=[], position=(5, 0))
        fake = board([fp], [], [fp])

        def kicad(**_options: object) -> FakeKiCad:
            return FakeKiCad(fake)

        monkeypatch.setattr(pipeline.kipy, "KiCad", kicad)
        options = replace(
            smooth_options(SmoothValues()), settings=FAST, move_footprints=True
        )

        report = pipeline.run_smooth(options)

        assert report.footprints == ()
        assert report.fixed_footprints == (
            pipeline.FixedFootprintReport("L1", "it holds no copper"),
        )
        assert not report.committed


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


THT_DRILL = 0.3
"""mm, the drill of `tht_part`'s pads, within the fake board's pads."""


def tht_part(*items: Wrapper, drill: float = THT_DRILL) -> kbt.FootprintInstance:
    """`part` with plated through-hole pads on F.Cu and B.Cu, of `drill`,
    holding `items` too."""
    return kipy_footprint(
        "R1",
        "R1",
        items=[
            *(
                kipy_pad(
                    f"R1-{n}",
                    net,
                    *at,
                    layers=(BL.BL_F_Cu, BL.BL_B_Cu),
                    pad_type=PadType.PT_PTH,
                    drill=drill,
                    number=str(n),
                )
                for n, (net, at) in enumerate((("A", LEFT), ("B", RIGHT)), start=1)
            ),
            *items,
        ],
        position=(5, OFF),
    )


def hole(pose: BodyResult, at: Point2, drill: float) -> BaseGeometry:
    """The round hole of `drill` at `at`, moved by `pose`."""
    return moved(pose, Point(at).buffer(drill / 2, quad_segs=64))


class TestThroughHoleParts:
    def test_its_tracks_follow_it_on_the_layer_each_is_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tracks = [
            kipy_track("a", "A", (0, 0), LEFT),
            kipy_track("b", "B", RIGHT, (10, 0), layer=BL.BL_B_Cu),
        ]
        fp = tht_part()

        result = smooth(monkeypatch, board([*tracks, fp], tracks, [fp]))

        (pose,) = result.bodies
        assert image(pose, LEFT)[1] < OFF - 0.3
        (_, a_end), (b_start, _) = ends(result)
        assert near(a_end, image(pose, LEFT))
        assert near(b_start, image(pose, RIGHT))

    def test_a_pad_s_outline_fills_its_drill(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # KiCad may give a plated pad's copper with its drill as a hole.
        x, y = LEFT
        drilled = kipy_rect(x - 0.4, y - 0.4, x + 0.4, y + 0.4)
        h = THT_DRILL / 2
        drilled.add_hole(kipy_rect(x - h, y - h, x + h, y + h).outline)
        fp = tht_part()
        given: list[Sequence[BodyInput]] = []

        smooth(
            monkeypatch,
            board([*route(), fp], route(), [fp], pad_shapes={"R1-1": drilled}),
            bodies=given,
        )

        outlines = [o for o in given[0][0].outlines if o.description == "pad R1:1"]
        copper = {"F.Cu", "B.Cu"}
        assert {o.layer for o in outlines} == {*copper, *map(pad_layer, copper)}
        for o in outlines:
            assert isinstance(o.geometry, Polygon)
            assert not o.geometry.interiors

    def test_its_holes_keep_their_clearance_on_a_layer_with_no_track_of_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A track of net C on In1.Cu, where the pads have no copper, runs
        # where the route would pull the holes.
        inner = kipy_track("c", "C", (3, 0), (7, 0), layer=BL.BL_In1_Cu)
        fp = tht_part()
        layers = (BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_B_Cu)

        result = smooth(
            monkeypatch, board([*route(), fp], [*route(), inner], [fp], layers=layers)
        )

        (pose,) = result.bodies
        gap = min(
            hole(pose, at, THT_DRILL).distance(track_copper(inner))
            for at in (LEFT, RIGHT)
        )
        assert gap >= HOLE_CLEARANCE - NM_ROUNDING

    def test_a_part_with_a_mounting_hole_moves_the_hole_keeping_its_clearance(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The unplated hole lies above the pads, below a track of pad 1's
        # net that the route would pull it across. Without repulsion, which
        # would hold it well away, the pull presses it against the hole
        # clearance.
        at = (5.0, OFF - 0.8)
        drill = 0.6
        mount = kipy_pad(
            "R1-3",
            "",
            *at,
            layers=(BL.BL_F_Cu, BL.BL_B_Cu),
            pad_type=PadType.PT_NPTH,
            drill=drill,
            number="",
        )
        above = kipy_track("u", "A", (4, -0.7), (6, -0.7))
        fp = part(mount)

        result = smooth(
            monkeypatch,
            board([*route(), fp], [*route(), above], [fp], shapeless={"R1-3"}),
            repulsion=0.0,
        )

        (pose,) = result.bodies
        assert pose.translation[1] < -0.1
        gap = hole(pose, at, drill).distance(track_copper(above))
        assert HOLE_CLEARANCE - NM_ROUNDING <= gap < HOLE_CLEARANCE + PRESSED

    def test_a_pad_in_a_zone_on_one_layer_is_held_there_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The zone of net A on F.Cu reaches pad 1's lower edge only: the
        # straight route would pull the pad up out of it.
        region = box(3.5, OFF + 0.1, 4.9, OFF + 1)
        zone = kipy_copper_zone("plane", "A", kipy_rect(*region.bounds), [BL.BL_F_Cu])
        fp = tht_part()
        given: list[Sequence[BodyInput]] = []

        result = smooth(
            monkeypatch,
            board([*route(), fp], route(), [fp], zones=[zone]),
            bodies=given,
        )

        (pose,) = result.bodies
        assert region.intersection(moved(pose, square(LEFT))).area > 0
        held = {
            o.layer: o.stops is not None
            for o in given[0][0].outlines
            if o.description == "pad R1:1"
        }
        assert held == {
            "F.Cu": True,
            "B.Cu": False,
            pad_layer("F.Cu"): False,
            pad_layer("B.Cu"): False,
        }

    def test_a_part_whose_hole_starts_inside_a_clearance_stays(
        self, monkeypatch: pytest.MonkeyPatch, log: list[str]
    ) -> None:
        # Pad 1's copper lies beyond its clearance of the track of net C,
        # its hole within the hole clearance of it.
        clearance = 0.6
        drill = 0.4
        reach = drill / 2 + clearance - 0.05 + 0.125
        assert reach > PAD_HALF_SIZE + 0.2 + 0.125
        above = kipy_track("u", "C", (3, OFF - reach), (5, OFF - reach))
        fp = tht_part(drill=drill)

        result = smooth(
            monkeypatch,
            board([*route(), fp], [*route(), above], [fp]),
            hole_clearance=clearance,
        )

        assert result.bodies == ()
        (line,) = [r for r in fixed_lines(log) if "Footprint R1 " in r]
        assert "its hole starts inside a clearance at" in line
        assert "hole of pad R1:1" in line

    def test_a_ground_via_pairs_with_its_ground_pad_where_its_hole_moves(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Pad 1 of the moving part and the pad of J1, which stays, are of
        # the ground net A, which the moving via is of.
        via = kipy_via("v", "A", 2, 0)
        still = kipy_footprint(
            "J1",
            "J1",
            items=[
                kipy_pad(
                    "J1-1",
                    "A",
                    8,
                    3,
                    layers=(BL.BL_F_Cu, BL.BL_B_Cu),
                    pad_type=PadType.PT_PTH,
                    drill=THT_DRILL,
                )
            ],
            position=(8, 3),
        )
        fp = tht_part()
        given: list[Sequence[BodyInput]] = []
        pads: list[Sequence[StaticPad]] = []

        smooth(
            monkeypatch,
            board([*route(), via, fp], route(), [fp, still], vias=[via]),
            ground=("A",),
            bodies=given,
            pads=pads,
        )

        assert [p.position for p in pads[0]] == [(8.0, 3.0)]
        paired = [
            o.wall.pair
            for o in given[0][0].outlines
            if o.wall is not None and o.description == "hole of pad R1:1"
        ]
        assert len(paired) == 2
        (pair,) = [p for p in paired if p is not None]
        assert pair.ground
        assert pair.position == LEFT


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


class Placed(NamedTuple):
    """A dry run's report, and the chains simplification gave, the moved
    footprints' outlines left out."""

    report: pipeline.RunReport
    simplified: list[FloatArray]


def placed(
    monkeypatch: pytest.MonkeyPatch,
    fake: FakeBoard,
    *,
    rotate: bool = True,
    repulsion: float | None = None,
    chord_tolerance: float | None = None,
    simplified_alone: bool = False,
) -> Placed:
    """A dry run on `fake` moving its selected footprints, as `smooth`
    makes it, with `chord_tolerance` where given; with
    `simplified_alone`, its chains are simplified seeing no moved
    footprint."""
    out: list[list[FloatArray]] = []

    def simplify(
        chains: Sequence[ChainInput],
        run: RunResult,
        tolerance: float,
        *,
        sections: Mapping[int, PairBlock] | None = None,
    ) -> list[FloatArray]:
        kept = [
            k
            for k, c in enumerate(chains)
            if not (simplified_alone and isinstance(c, RigidOutline))
        ]
        result = simplify_chains(
            [chains[k] for k in kept],
            replace(run, chains=tuple(run.chains[k] for k in kept)),
            tolerance,
            sections=sections,
        )
        out.append(
            [
                r
                for k, r in zip(kept, result, strict=True)
                if not isinstance(chains[k], RigidOutline)
            ]
        )
        return result

    def kicad(**_options: object) -> FakeKiCad:
        return FakeKiCad(fake)

    monkeypatch.setattr(pipeline.kipy, "KiCad", kicad)
    monkeypatch.setattr(pipeline, "simplify_chains", simplify)
    values = SmoothValues(dry_run=True)
    if chord_tolerance is not None:
        values = replace(values, chord_tolerance=chord_tolerance)
    options = replace(
        smooth_options(values),
        settings=FAST,
        move_footprints=True,
        rotate_footprints=rotate,
    )
    if repulsion is not None:
        options = replace(options, params=replace(options.params, repulsion=repulsion))

    report = pipeline.run_smooth(options)

    (simplified,) = out or [[]]
    return Placed(report, simplified)


def committed_anchor(fp: pipeline.FootprintReport, drawn: Point2) -> Point2:
    """Where the commit puts a pad of `fp` anchored at `drawn`: moved with
    the footprint's origin, then rotated about it, as kipy's setters do."""
    (sx, sy), (ex, ey) = (_nm(fp.start), _nm(fp.end))
    x, y = _nm(drawn)
    at = Vector2.from_xy(x - sx + ex, y - sy + ey).rotate(
        Angle.from_degrees(fp.rotation), Vector2.from_xy(ex, ey)
    )
    return at.x / NM_PER_MM, at.y / NM_PER_MM


def _nm(p: Point2) -> tuple[int, int]:
    return round(p[0] * NM_PER_MM), round(p[1] * NM_PER_MM)


def first_last(polyline: FloatArray) -> tuple[Point2, Point2]:
    return point(polyline[0]), point(polyline[-1])


class TestPlaced:
    def test_its_chains_end_on_its_committed_anchors_at_a_snapped_rotation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fp = part()

        report, simplified = placed(monkeypatch, board([*route(), fp], route(), [fp]))

        (moved_fp,) = report.footprints
        assert moved_fp.reference == "R1"
        assert moved_fp.moved
        assert moved_fp.rotation * 10 == round(moved_fp.rotation * 10)
        assert moved_fp.angle == moved_fp.rotation
        assert moved_fp.end[1] < OFF - 0.3
        (_, a_end), (b_start, _) = (first_last(c) for c in simplified)
        assert a_end == committed_anchor(moved_fp, LEFT)
        assert b_start == committed_anchor(moved_fp, RIGHT)
        assert report.changes

    def test_held_from_rotating_it_keeps_its_angle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fp = kipy_footprint(
            "R1",
            "R1",
            items=[
                kipy_pad("R1-1", "A", *LEFT, number="1"),
                kipy_pad("R1-2", "B", *RIGHT, number="2"),
            ],
            position=(5, OFF),
            angle=360 / 7,
        )

        report, _ = placed(
            monkeypatch, board([*route(), fp], route(), [fp]), rotate=False
        )

        (moved_fp,) = report.footprints
        assert (moved_fp.rotation, moved_fp.angle) == (0.0, 360 / 7)
        assert moved_fp.moved

    def test_a_pose_below_the_grid_leaves_it_and_its_chains_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The optimizer rotates the part 0.04° about its copper's centroid and
        # shifts it 0.4 nm, its chains otherwise as drawn.
        posed(monkeypatch, about_centroid(0.04, (5.0, OFF), (5.0000004, OFF)))
        fp = part()

        report, simplified = placed(monkeypatch, board([*route(), fp], route(), [fp]))

        (still,) = report.footprints
        assert not still.moved
        assert not report.changes
        assert not any(c.changed for c in report.chains)
        (_, a_end), (b_start, _) = (first_last(c) for c in simplified)
        assert (a_end, b_start) == (LEFT, RIGHT)

    def test_simplification_keeps_a_carried_chain_off_a_moved_pad_of_another_net(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Track a leaves pad 1 below pad 2, of net B, and goes on to the
        # right, where the straight line would cut through pad 2. The
        # optimizer leaves it as drawn and shifts the part 1 µm: a chord
        # tolerance of 1 mm would merge its bend around pad 2 into that line.
        posed(monkeypatch, BodyResult(0.0, (0.001, 0.0)))
        tracks = [
            kipy_track("a", "A", LEFT, (5.0, 1.9)),
            kipy_track("a2", "A", (5.0, 1.9), (6.6, 1.9)),
            kipy_track("a3", "A", (6.6, 1.9), (8.0, 1.3)),
        ]
        fp = part()
        fake = board([*tracks, fp], tracks, [fp])

        def through_pad_2(*, alone: bool) -> float:
            report, simplified = placed(
                monkeypatch, fake, chord_tolerance=1.0, simplified_alone=alone
            )
            (moved_fp,) = report.footprints
            pad = moved_by(moved_fp, square(RIGHT))
            a = LineString(simplified[0]).buffer(0.125)
            return pad.intersection(a).area

        assert through_pad_2(alone=True) > 0.001
        assert through_pad_2(alone=False) == 0.0

    def test_selected_alone_a_part_pushed_aside_is_a_change(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        above = kipy_track("u", "C", (3, OFF - 0.9), (7, OFF - 0.9))
        fp = part()

        report, _ = placed(monkeypatch, board([fp], [above], [fp]))

        (moved_fp,) = report.footprints
        assert moved_fp.moved
        assert report.changes
        assert report.chains == ()

    def test_a_part_that_stays_is_reported_with_its_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fp = kipy_footprint(
            "R1",
            "R1",
            items=[kipy_pad("R1-1", "A", *LEFT, number="1")],
            position=LEFT,
            locked=True,
        )

        report, _ = placed(monkeypatch, board([*route(), fp], route(), [fp]))

        assert report.footprints == ()
        (fixed,) = report.fixed_footprints
        assert (fixed.reference, fixed.reason) == ("R1", "it is locked")


def posed(monkeypatch: pytest.MonkeyPatch, pose: BodyResult) -> None:
    """Make the optimizer leave its one body at `pose` and its chains as
    drawn, but the ends the body carries, which it moves by `pose`."""
    monkeypatch.setattr(
        pipeline, "optimize_chains", posing(pipeline.optimize_chains, pose)
    )


def posing[**P](
    real: Callable[P, RunResult], pose: BodyResult
) -> Callable[P, RunResult]:
    """`real`, its result as `posed` says."""

    def optimize(*args: P.args, **kwargs: P.kwargs) -> RunResult:
        result = real(*args, **kwargs)
        chains = cast(Sequence[ChainInput], args[0])
        bodies = cast(Sequence[BodyInput], kwargs["bodies"])
        given = [c.centreline.points.copy() for c in chains]
        for end in bodies[0].ends:
            k = -1 if end.last else 0
            given[end.chain][k] = pose.apply(given[end.chain][[k]])[0]
        pinned = [np.zeros(len(p), dtype=bool) for p in given]
        for mask in pinned:
            mask[[0, -1]] = True
        return replace(
            result,
            chains=tuple(
                ChainResult(p, mask, 0, r.before)
                for p, mask, r in zip(given, pinned, result.chains, strict=True)
            ),
            bodies=(pose,),
        )

    return optimize


def about_centroid(degrees: float, centre: Point2, to: Point2) -> BodyResult:
    """The pose rotating `degrees` clockwise that takes `centre` to `to`."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    x, y = centre
    return BodyResult(
        math.radians(degrees), (to[0] - (c * x - s * y), to[1] - (s * x + c * y))
    )


def moved_by(fp: pipeline.FootprintReport, geometry: BaseGeometry) -> BaseGeometry:
    """`geometry` where `fp`'s placement takes it, mm."""
    a = math.radians(fp.rotation)
    c, s = math.cos(a), math.sin(a)
    (ox, oy), (px, py) = fp.start, fp.end
    return affinity.affine_transform(
        geometry, [c, s, -s, c, px - c * ox - s * oy, py + s * ox - c * oy]
    )


MARGIN = 0.25
"""mm `yarded`'s courtyard reaches beyond its part's pads."""


def yard_corners(dy: float = 0.0) -> tuple[Point2, Point2]:
    """The corners of `yarded`'s courtyard, shifted down by `dy`."""
    h = PAD_HALF_SIZE + MARGIN
    return (LEFT[0] - h, LEFT[1] + dy - h), (RIGHT[0] + h, RIGHT[1] + dy + h)


def yarded(
    fp_id: str = "R1", nets: tuple[str, str] = ("A", "B"), dy: float = 0.0
) -> kbt.FootprintInstance:
    """`part` with a courtyard MARGIN beyond its pads."""
    yard = kipy_rectangle(
        *yard_corners(dy), layer=BL.BL_F_CrtYd, shape_id=f"{fp_id}-crtyd"
    )
    return part(yard, fp_id=fp_id, nets=nets, dy=dy)


def below(gap: float) -> float:
    """How far below `yarded`'s pads a neighbour's lie, mm, for their
    courtyards to lie `gap` apart, negative where they overlap."""
    return 2 * (PAD_HALF_SIZE + MARGIN) + gap


CROWDING = below(-0.1)
"""How far below `part`'s pads a neighbour's lie, mm: their copper 0.4 mm
apart, clear of the clearance, their courtyards overlapping by 0.1 mm."""

OVERLAPS = [CROWDING, below(-0.001)]
"""A neighbour's courtyards overlapping `yarded`'s by 0.1 mm and by 1 µm."""
OVERLAP_IDS = ["0.1 mm", "1 um"]

APART = [below(0.0), below(0.005)]
"""A neighbour's courtyard touching `yarded`'s and 5 µm from it."""
APART_IDS = ["touching", "5 um"]


def yard_box(dy: float) -> BaseGeometry:
    """`yarded`'s courtyard shifted down by `dy`, as a polygon."""
    (x0, y0), (x1, y1) = yard_corners(dy)
    return box(x0, y0, x1, y1)


def courtyards(
    bodies: Sequence[BodyInput], poses: Sequence[BodyResult] | None = None
) -> list[BaseGeometry]:
    """The courtyard of each of `bodies` at its pose of `poses`, else as
    drawn."""
    yards = [[o.geometry for o in b.outlines if o.layer == "F.CrtYd"] for b in bodies]
    if poses is None:
        return [y for ys in yards for y in ys]
    return [moved(pose, y) for pose, ys in zip(poses, yards, strict=True) for y in ys]


OVERLAPPING = "its courtyard starts overlapping another's at"

UNMOVED = BodyResult(0.0, (0.0, 0.0))
"""The pose of a body the optimizer leaves as drawn."""


def overlapping(a: BaseGeometry, b: BaseGeometry) -> bool:
    """Whether the interiors of `a` and `b` meet, as KiCad's courtyard DRC
    judges two courtyards."""
    return bool(relate_pattern(a, b, "T********"))


class TestCourtyards:
    @pytest.mark.parametrize("dy", OVERLAPS, ids=OVERLAP_IDS)
    def test_two_parts_whose_courtyards_start_overlapping_both_stay(
        self, monkeypatch: pytest.MonkeyPatch, log: list[str], dy: float
    ) -> None:
        first, second = yarded(), yarded("R2", ("C", "D"), dy)

        result = smooth(
            monkeypatch, board([*route(), first, second], route(), [first, second])
        )

        assert result.bodies == ()
        reasons = fixed_lines(log)
        for reference in ("R1", "R2"):
            (line,) = [r for r in reasons if f"Footprint {reference} " in r]
            assert OVERLAPPING in line
            assert "courtyard of R1" in line and "courtyard of R2" in line

    @pytest.mark.parametrize("dy", OVERLAPS, ids=OVERLAP_IDS)
    def test_a_part_whose_courtyard_starts_overlapping_a_fixed_one_stays(
        self, monkeypatch: pytest.MonkeyPatch, log: list[str], dy: float
    ) -> None:
        first, still = yarded(), yarded("R2", ("C", "D"), dy)

        result = smooth(monkeypatch, board([*route(), first], route(), [first, still]))

        assert result.bodies == ()
        (line,) = fixed_lines(log)
        assert line.startswith(f"DEBUG Footprint R1 stays fixed: {OVERLAPPING}")
        assert "courtyard of R2" in line

    @pytest.mark.parametrize("dy", APART, ids=APART_IDS)
    def test_two_parts_whose_courtyards_start_touching_both_move(
        self, monkeypatch: pytest.MonkeyPatch, dy: float
    ) -> None:
        first, second = yarded(), yarded("R2", ("C", "D"), dy)
        given: list[Sequence[BodyInput]] = []

        result = smooth(
            monkeypatch,
            board([*route(), first, second], route(), [first, second]),
            bodies=given,
        )

        (bodies,) = given
        assert [b.description for b in bodies] == ["R1", "R2"]
        assert all(pose != UNMOVED for pose in result.bodies)
        drawn, ended = courtyards(bodies), courtyards(bodies, result.bodies)
        assert drawn[0].distance(drawn[1]) == pytest.approx(dy - below(0.0))
        assert ended[0].distance(ended[1]) >= drawn[0].distance(drawn[1]) - NM_ROUNDING
        assert not overlapping(*ended)

    def test_two_parts_pulled_together_from_touching_courtyards_end_apart(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # R2's pads are of R1's nets, joined to them by straight tracks
        # across the courtyards, which only the parts drawing nearer would
        # shorten.
        dy = below(0.0)
        first, second = yarded(), yarded("R2", ("A", "B"), dy)
        tracks = [
            kipy_track("a", "A", LEFT, (LEFT[0], LEFT[1] + dy)),
            kipy_track("b", "B", RIGHT, (RIGHT[0], RIGHT[1] + dy)),
        ]
        given: list[Sequence[BodyInput]] = []

        result = smooth(
            monkeypatch,
            board([*tracks, first, second], tracks, [first, second]),
            bodies=given,
        )

        (bodies,) = given
        assert [b.description for b in bodies] == ["R1", "R2"]
        assert all(pose != UNMOVED for pose in result.bodies)
        ended = courtyards(bodies, result.bodies)
        assert ended[0].distance(ended[1]) >= COURTYARD_GAP - NM_ROUNDING
        assert not overlapping(*ended)

    @pytest.mark.parametrize("dy", APART, ids=APART_IDS)
    def test_a_part_whose_courtyard_starts_touching_a_fixed_one_moves(
        self, monkeypatch: pytest.MonkeyPatch, dy: float
    ) -> None:
        first, still = yarded(), yarded("R2", ("C", "D"), dy)
        given: list[Sequence[BodyInput]] = []

        result = smooth(
            monkeypatch,
            board([*route(), first], route(), [first, still]),
            bodies=given,
        )

        (bodies,) = given
        assert [b.description for b in bodies] == ["R1"]
        other = yard_box(dy)
        (drawn,), (ended,) = courtyards(bodies), courtyards(bodies, result.bodies)
        (pose,) = result.bodies
        assert pose != UNMOVED
        assert drawn.distance(other) == pytest.approx(dy - below(0.0))
        assert ended.distance(other) >= drawn.distance(other) - NM_ROUNDING
        assert not overlapping(ended, other)

    def test_a_part_fixed_for_its_courtyard_stands_in_the_others_field(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # R1 starts overlapping the courtyard of R2, which is not selected;
        # R3, selected alone well above, moves and sees both standing still.
        first, still = yarded(), yarded("R2", ("C", "D"), CROWDING)
        third = yarded("R3", ("E", "F"), -4.0)
        given: list[Sequence[BodyInput]] = []

        smooth(
            monkeypatch,
            board([*route(), first, third], route(), [first, still, third]),
            bodies=given,
        )

        (bodies,) = given
        (body,) = bodies
        (yard,) = [o for o in body.outlines if o.layer == "F.CrtYd"]
        assert body.description == "R3"
        assert isinstance(yard.field, Obstacles)
        assert sorted(i.description for i in yard.field.items) == [
            "courtyard of R1",
            "courtyard of R2",
        ]

    def test_a_courtyard_leaves_the_rotation_snapped_about_the_copper_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # As `TestPlaced`'s pose below the grid, with a courtyard reaching
        # far to one side: the snap still rotates about the copper's centroid.
        posed(monkeypatch, about_centroid(0.04, (5.0, OFF), (5.0000004, OFF)))
        yard = kipy_rectangle((3.7, 0.5), (20.0, 1.5), layer=BL.BL_F_CrtYd)
        fp = part(yard)

        report, _ = placed(monkeypatch, board([*route(), fp], route(), [fp]))

        (still,) = report.footprints
        assert not still.moved


J11_PADS = ((4.2, -1.0), (7.4, -1.0))
"""Where `connector`'s through-hole pads, of nets A and C, are anchored."""
BACK = BL.BL_B_Cu


def connector(
    *, locked: bool = True, override: float | None = None
) -> kbt.FootprintInstance:
    """A through-hole connector J11, `locked`, of plated pads of nets A and
    C at J11_PADS on F.Cu and B.Cu, its pad 1 of the clearance `override`
    where given, its courtyard on F.CrtYd alone."""
    pads = [
        kipy_pad(
            f"J11-{n}",
            net,
            *at,
            layers=(BL.BL_F_Cu, BACK),
            override=override if n == 1 else None,
            pad_type=PadType.PT_PTH,
            drill=THT_DRILL,
            number=str(n),
        )
        for n, (net, at) in enumerate(zip(("A", "C"), J11_PADS, strict=True), start=1)
    ]
    yard = kipy_rectangle(
        (3.6, -1.6), (8.0, -0.4), layer=BL.BL_F_CrtYd, shape_id="J11-crtyd"
    )
    return kipy_footprint(
        "J11", "J11", items=[*pads, yard], position=(5.8, -1.0), locked=locked
    )


def back_part(
    fp_id: str = "R37",
    nets: tuple[str, str] = ("A", "B"),
    dx: float = 0.0,
    dy: float = 0.0,
    override: float | None = None,
) -> kbt.FootprintInstance:
    """`part` on the back: its pads of `nets` at LEFT and RIGHT, shifted by
    (`dx`, `dy`), on B.Cu, its pad 1 of the clearance `override` where
    given, its courtyard MARGIN beyond them on B.CrtYd."""
    (x0, y0), (x1, y1) = yard_corners(dy)
    yard = kipy_rectangle(
        (x0 + dx, y0), (x1 + dx, y1), layer=BL.BL_B_CrtYd, shape_id=f"{fp_id}-crtyd"
    )
    pads = [
        kipy_pad(
            f"{fp_id}-{n}",
            net,
            *shifted(at, dx, dy),
            layers=(BACK,),
            override=override if n == 1 else None,
            number=str(n),
        )
        for n, (net, at) in enumerate(zip(nets, (LEFT, RIGHT), strict=True), start=1)
    ]
    return kipy_footprint(
        fp_id, fp_id, items=[*pads, yard], position=(5 + dx, OFF + dy), layer=BACK
    )


def shifted(at: Point2, dx: float = 0.0, dy: float = 0.0) -> Point2:
    return at[0] + dx, at[1] + dy


TAIL = (RIGHT[0], J11_PADS[0][1])
"""Where the track from `back_part`'s pad 2 ends, as far right of J11's pad
1 as its pad 2 lies from its pad 1: both its tracks would shrink to nothing
with its pad 1 on J11's."""


def fanned_out(
    *, dy: float = 0.0, joined: bool = True, nets: tuple[str, str] = ("A", "B")
) -> list[kbt.Track]:
    """On the back, a track from `back_part` R37's pad 2, shifted down by
    `dy`, to TAIL, and with `joined` one from J11's pad 1 to its pad 1, of
    `nets`."""
    tail = kipy_track("b", nets[1], shifted(RIGHT, dy=dy), TAIL, layer=BACK)
    if not joined:
        return [tail]
    joining = kipy_track("a", nets[0], J11_PADS[0], shifted(LEFT, dy=dy), layer=BACK)
    return [joining, tail]


def poses_of(
    given: list[Sequence[BodyInput]], result: RunResult
) -> dict[str, BodyResult]:
    """Each moving footprint's pose, by its reference."""
    (bodies,) = given
    return {b.description: pose for b, pose in zip(bodies, result.bodies, strict=True)}


TOUCHING_J11 = J11_PADS[0][1] + 2 * PAD_HALF_SIZE - OFF
"""How far down `back_part` is shifted for its pad 1's copper to touch the
bottom of J11's pad 1, mm, negative for up."""

SNAPPED = 1.1 * math.radians(0.5 / STEPS_PER_DEGREE)
"""mm a committed pad of `back_part` may lie from where the optimizer left
it: its rotation snapped by up to half a step about its copper's centroid,
from which its copper reaches under 1.1 mm."""


class TestPadsOfOtherFootprints:
    def test_a_back_part_pulled_to_a_connector_pad_of_its_net_keeps_clear(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Shortening track a to nothing would put R37's pad 1 on J11's pad 1
        # of its net. J11's courtyard is on F.CrtYd, R37's on B.CrtYd, so no
        # courtyard holds R37.
        j11, r37 = connector(), back_part()
        tracks = fanned_out()

        result = smooth(monkeypatch, board([*tracks, j11, r37], tracks, [j11, r37]))

        (pose,) = result.bodies
        gap = moved(pose, square(LEFT)).distance(square(J11_PADS[0]))
        assert CLEARANCE - NM_ROUNDING <= gap < CLEARANCE + COURTYARD_RANGE
        (joined,) = [e for e in ends(result) if near(e[0], J11_PADS[0])]
        assert near(joined[1], image(pose, LEFT))

    @pytest.mark.parametrize("locked", [True, False], ids=["fixed", "moving"])
    @pytest.mark.parametrize("owner", ["J11", "R37"])
    def test_a_pad_s_larger_clearance_override_keeps_the_pads_apart(
        self, monkeypatch: pytest.MonkeyPatch, owner: str, locked: bool
    ) -> None:
        # As above, with the pad 1 of `owner` alone of a clearance three
        # times the netclass's: the pair keeps the larger of the two.
        override = 3 * CLEARANCE
        j11 = connector(locked=locked, override=override if owner == "J11" else None)
        r37 = back_part(override=override if owner == "R37" else None)
        tracks = fanned_out()
        given: list[Sequence[BodyInput]] = []

        result = smooth(
            monkeypatch,
            board([*tracks, j11, r37], tracks, [j11, r37]),
            bodies=given,
        )

        poses = poses_of(given, result)
        assert sorted(poses) == (["R37"] if locked else ["J11", "R37"])
        gap = moved(poses["R37"], square(LEFT)).distance(
            moved(poses.get("J11", UNMOVED), square(J11_PADS[0]))
        )
        assert override - NM_ROUNDING <= gap < override + COURTYARD_RANGE

    def test_a_part_pulled_to_a_fixed_pad_of_another_net_keeps_clear(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Track a of net E, R37's pad 1's, ends 0.35 mm below J11's pad 1 of
        # net A, track b as far right of it as R37's pad 2 lies from its pad 1.
        j11, r37 = connector(), back_part(nets=("E", "B"))
        end = (LEFT[0], -0.4)
        tracks = [
            kipy_track("a", "E", end, LEFT, layer=BACK),
            kipy_track("b", "B", RIGHT, shifted(end, RIGHT[0] - LEFT[0]), layer=BACK),
        ]

        result = smooth(monkeypatch, board([*tracks, j11, r37], tracks, [j11, r37]))

        (pose,) = result.bodies
        assert pose != UNMOVED
        gap = moved(pose, square(LEFT)).distance(square(J11_PADS[0]))
        assert gap >= CLEARANCE - NM_ROUNDING

    def test_two_parts_a_track_joins_by_pads_of_its_net_end_clear(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Track s alone joins R1's pad 2 to R2's pad 1, both of net B, their
        # copper 1.1 mm apart: only the parts drawing together shorten it.
        dx = 3.2
        first, second = part(), part(fp_id="R2", nets=("B", "E"), dx=dx)
        track = kipy_track("s", "B", RIGHT, shifted(LEFT, dx))
        given: list[Sequence[BodyInput]] = []

        result = smooth(
            monkeypatch,
            board([track, first, second], [track], [first, second]),
            bodies=given,
        )

        poses = poses_of(given, result)
        assert all(pose != UNMOVED for pose in poses.values())
        gap = moved(poses["R1"], square(RIGHT)).distance(
            moved(poses["R2"], square(shifted(LEFT, dx)))
        )
        assert CLEARANCE - NM_ROUNDING <= gap < CLEARANCE + COURTYARD_RANGE

    @pytest.mark.parametrize("locked", [True, False], ids=["fixed", "moving"])
    def test_a_pair_drawn_within_the_clearance_moves_and_gets_no_nearer(
        self, monkeypatch: pytest.MonkeyPatch, locked: bool
    ) -> None:
        # R37's pad 1 starts a quarter of the clearance below J11's pad 1 of
        # its net.
        drawn = CLEARANCE / 4
        dy = TOUCHING_J11 + drawn
        j11, r37 = connector(locked=locked), back_part(dy=dy)
        tracks = fanned_out(dy=dy)
        given: list[Sequence[BodyInput]] = []

        result = smooth(
            monkeypatch,
            board([*tracks, j11, r37], tracks, [j11, r37]),
            bodies=given,
        )

        poses = poses_of(given, result)
        assert sorted(poses) == (["R37"] if locked else ["J11", "R37"])
        assert poses["R37"] != UNMOVED
        still = poses.get("J11", UNMOVED)
        gap = moved(poses["R37"], square(shifted(LEFT, dy=dy))).distance(
            moved(still, square(J11_PADS[0]))
        )
        assert gap >= drawn - NM_ROUNDING

    @pytest.mark.parametrize("locked", [True, False], ids=["fixed", "moving"])
    @pytest.mark.parametrize("overlap", [0.1, 0.0], ids=["overlapping", "touching"])
    def test_a_pair_drawn_overlapping_fixes_the_part_naming_the_pad(
        self,
        monkeypatch: pytest.MonkeyPatch,
        log: list[str],
        overlap: float,
        locked: bool,
    ) -> None:
        # R37's pad 1 starts overlapping J11's pad 1 of its net by `overlap`:
        # touching, KiCad connects the two.
        dy = TOUCHING_J11 - overlap
        j11, r37 = connector(locked=locked), back_part(dy=dy)
        tracks = fanned_out(dy=dy, joined=False)

        result = smooth(monkeypatch, board([*tracks, j11, r37], tracks, [j11, r37]))

        assert result.bodies == ()
        (line,) = [r for r in fixed_lines(log) if "Footprint R37 " in r]
        assert "pad J11:1" in line

    def test_a_run_commits_no_two_footprints_pads_within_the_clearance(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # As on a board whose parts on the back fan out from a connector:
        # R37's pad 1 and F3's are joined to J11's pads of their nets, their
        # pad 2's to tails beside those pads.
        dx = 3.2
        j11 = connector()
        r37, f3 = back_part(), back_part("F3", ("C", "D"), dx=dx)
        tracks = [
            *fanned_out(),
            kipy_track("c", "C", J11_PADS[1], shifted(LEFT, dx), layer=BACK),
            kipy_track("d", "D", shifted(RIGHT, dx), shifted(TAIL, dx), layer=BACK),
        ]

        report, _ = placed(
            monkeypatch, board([*tracks, j11, r37, f3], tracks, [j11, r37, f3])
        )

        parts = {fp.reference: fp for fp in report.footprints}
        assert sorted(parts) == ["F3", "R37"]
        assert all(fp.moved for fp in parts.values())
        pads = [
            *(("J11", square(at)) for at in J11_PADS),
            *(
                (ref, moved_by(parts[ref], square(shifted(at, offset))))
                for ref, offset in (("R37", 0.0), ("F3", dx))
                for at in (LEFT, RIGHT)
            ),
        ]
        for k, (owner, copper) in enumerate(pads):
            for other, against in pads[k + 1 :]:
                if owner != other:
                    assert copper.distance(against) >= CLEARANCE - SNAPPED


BENT = [
    kipy_track("a", "SIG", (0, 0), (5, 0)),
    kipy_track("b", "SIG", (5, 0), (10, 5)),
    kipy_track("c", "SIG", (10, 5), (15, 5)),
]
"""A chain of three tracks."""


def beside_a_pad() -> FakeBoard:
    return FakeBoard(
        selection=list(BENT),
        tracks=list(BENT),
        pads=[kipy_pad("q", "GND", 12.5, 5.5)],
    )


def stub_in_a_keepout() -> FakeBoard:
    """Track a ends 0.2 mm short of its pad's anchor, and the stub to it
    alone reaches into the rule area."""
    tracks = [
        kipy_track("b", "SIG", (0, -5), (0, 0)),
        kipy_track("a", "SIG", (0, 0), (5, 0)),
    ]
    return FakeBoard(
        selection=list(tracks),
        tracks=list(tracks),
        pads=[kipy_pad("p", "SIG", 5.2, 0)],
        zones=[kipy_zone(kipy_rect(5.25, -1, 6, 1), [BL.BL_F_Cu], zone_id="area")],
    )


def beside_a_fixed_via() -> FakeBoard:
    tracks = [
        kipy_track("a", "SIG", (0, 0), (5, 1)),
        kipy_track("b", "SIG", (5, 1), (10, 0), layer=BL.BL_B_Cu),
    ]
    moving = kipy_via("v", "SIG", 5, 1)
    return FakeBoard(
        selection=[*tracks, moving],
        tracks=list(tracks),
        vias=[moving, kipy_via("w", "GND", 5, 1.7)],
    )


def via_beside_a_chain() -> FakeBoard:
    """A moving via of SIG nearest track e of a chain of GND."""
    tracks = [
        kipy_track("a", "SIG", (0, 0), (5, 1)),
        kipy_track("b", "SIG", (5, 1), (10, 0), layer=BL.BL_B_Cu),
        kipy_track("d", "GND", (-2, 5), (3, 1.5)),
        kipy_track("e", "GND", (3, 1.5), (10, 1.5)),
    ]
    via = kipy_via("v", "SIG", 5, 1)
    return FakeBoard(selection=[*tracks, via], tracks=list(tracks), vias=[via])


def two_moving_vias() -> FakeBoard:
    tracks = [
        kipy_track("a", "SIG", (0, 0), (5, 1)),
        kipy_track("b", "SIG", (5, 1), (10, 0), layer=BL.BL_B_Cu),
        kipy_track("d", "GND", (0, 3), (5, 1.7)),
        kipy_track("e", "GND", (5, 1.7), (10, 3), layer=BL.BL_B_Cu),
    ]
    vias = [kipy_via("v", "SIG", 5, 1), kipy_via("w", "GND", 5, 1.7)]
    return FakeBoard(selection=[*tracks, *vias], tracks=list(tracks), vias=vias)


def beside_the_edge() -> FakeBoard:
    tracks = [
        kipy_track("a", "SIG", (0, 0.8), (5, 0.8)),
        kipy_track("b", "SIG", (5, 0.8), (10, 5)),
    ]
    edge = kipy_rectangle(
        (-5, 0.5), (20, 20), layer=BL.BL_Edge_Cuts, width=0.05, shape_id="edge"
    )
    return FakeBoard(selection=list(tracks), tracks=list(tracks), shapes=[edge])


def two_chains() -> FakeBoard:
    """Track e of one chain ends 0.3 mm from the inside of track b of
    another."""
    tracks = [
        kipy_track("a", "SIG", (0, 0), (5, 0)),
        kipy_track("b", "SIG", (5, 0), (10, 0)),
        kipy_track("d", "GND", (0, 4), (7, 4)),
        kipy_track("e", "GND", (7, 4), (7, 0.3)),
    ]
    return FakeBoard(selection=list(tracks), tracks=list(tracks))


def pair_beside_a_pad() -> FakeBoard:
    """A pair whose tracks p2 and n2 run past a pad of GND."""
    tracks = [
        kipy_track("p1", "D_P", (0, 0), (5, 0)),
        kipy_track("p2", "D_P", (5, 0), (10, 0)),
        kipy_track("p3", "D_P", (10, 0), (13, -3)),
        kipy_track("n1", "D_N", (0, 0.45), (4, 0.45)),
        kipy_track("n2", "D_N", (4, 0.45), (10, 0.45)),
        kipy_track("n3", "D_N", (10, 0.45), (13, 3.45)),
    ]
    return FakeBoard(
        selection=list(tracks),
        tracks=list(tracks),
        netclasses={net: netclass("dp", 0.2, 0.2) for net in ("D_P", "D_N")},
        pads=[kipy_pad("q", "GND", 7.0, 0.95)],
    )


def beside_a_locked_track() -> FakeBoard:
    tracks = [
        kipy_track("a", "SIG", (0, 0), (10, 0)),
        kipy_track("l", "GND", (3, 0.4), (7, 0.4), locked=True),
    ]
    return FakeBoard(selection=list(tracks), tracks=list(tracks))


def across_text() -> FakeBoard:
    track = kipy_track("a", "SIG", (0, 0), (10, 0))
    return FakeBoard(selection=[track], tracks=[track], texts=[kipy_text("LOGO", 5, 0)])


Named = tuple[str, tuple[str, ...], tuple[str, ...]]
"""A place's line, its subject's ids and its obstacle's."""


@pytest.mark.parametrize(
    ("fake", "places"),
    [
        pytest.param(
            beside_a_pad,
            [
                (
                    "at (12.250, 5.000) mm: SIG on F.Cu from (0.000, 0.000) is "
                    "0.125 mm from pad q, 0.200 mm required",
                    ("c",),
                    ("q",),
                )
            ],
            id="the nearest track and a pad",
        ),
        pytest.param(
            stub_in_a_keepout,
            [
                (
                    "at (5.200, 0.000) mm: SIG on F.Cu from (0.000, -5.000) is "
                    "0.075 mm inside its clearance of track keepout",
                    ("a",),
                    ("area",),
                )
            ],
            id="a stub's track and a rule area",
        ),
        pytest.param(
            beside_a_fixed_via,
            [
                (
                    "at (5.000, 1.000) mm: via v is 0.100 mm from via w, "
                    "0.200 mm required",
                    ("v",),
                    ("w",),
                )
            ],
            id="a moving via and a fixed one",
        ),
        pytest.param(
            via_beside_a_chain,
            [
                (
                    "at (5.000, 1.000) mm: via v is 0.075 mm from GND on F.Cu "
                    "from (-2.000, 5.000), 0.200 mm required",
                    ("v",),
                    ("e",),
                )
            ],
            id="a moving via and the nearest track of a chain",
        ),
        pytest.param(
            two_moving_vias,
            [
                (
                    "at (5.000, 1.000) mm: via v is 0.100 mm from via w, "
                    "0.200 mm required",
                    ("v",),
                    ("w",),
                )
            ],
            id="two moving vias",
        ),
        pytest.param(
            beside_the_edge,
            [
                (
                    "at (0.000, 0.800) mm: SIG on F.Cu from (0.000, 0.800) is "
                    "0.125 mm inside its clearance of the board edge",
                    ("a",),
                    (),
                )
            ],
            id="a track alone at the board edge",
        ),
        pytest.param(
            two_chains,
            [
                (
                    "at (7.000, 0.300) mm: GND on F.Cu from (0.000, 4.000) is "
                    "0.050 mm from SIG on F.Cu from (0.000, 0.000), "
                    "0.200 mm required",
                    ("e",),
                    ("b",),
                ),
                (
                    "at (7.000, 0.000) mm: SIG on F.Cu from (0.000, 0.000) is "
                    "0.050 mm from GND on F.Cu from (0.000, 4.000), "
                    "0.200 mm required",
                    ("b",),
                    ("e",),
                ),
            ],
            id="the nearest track of each of two chains",
        ),
        pytest.param(
            pair_beside_a_pad,
            [
                (
                    "at (6.775, 0.450) mm: the section of D_N on F.Cu from "
                    "(0.000, 0.450) and D_P on F.Cu from (0.000, 0.000) is "
                    "0.125 mm from pad q, 0.200 mm required",
                    ("n2", "p2"),
                    ("q",),
                )
            ],
            id="the nearest track of each net of a pair",
        ),
        pytest.param(
            beside_a_locked_track,
            [
                (
                    "at (3.275, 0.000) mm: SIG on F.Cu from (0.000, 0.000) is "
                    "0.150 mm from track l, 0.200 mm required",
                    ("a",),
                    ("l",),
                )
            ],
            id="a selected locked track",
        ),
        pytest.param(
            across_text,
            [
                (
                    "at (4.650, 0.000) mm: SIG on F.Cu from (0.000, 0.000) "
                    "overlaps copper text 'LOGO' by 0.625 mm, 0.200 mm required",
                    ("a",),
                    ("text-LOGO",),
                )
            ],
            id="copper text",
        ),
    ],
)
def test_a_refusal_carries_the_ids_of_what_each_place_names(
    monkeypatch: pytest.MonkeyPatch, fake: Callable[[], FakeBoard], places: list[Named]
) -> None:
    def kicad(**_options: object) -> FakeKiCad:
        return FakeKiCad(fake())

    monkeypatch.setattr(pipeline.kipy, "KiCad", kicad)

    with pytest.raises(InsideClearanceError) as raised:
        pipeline.run_smooth(smooth_options(SmoothValues(dry_run=True)))

    assert str(raised.value).splitlines() == [
        INSIDE_MESSAGE,
        *(f"  {line}" for line, _, _ in places),
    ]
    assert [(v.subject_ids, v.obstacle_ids) for v in raised.value.violations] == [
        (subject, obstacle) for _, subject, obstacle in places
    ]
