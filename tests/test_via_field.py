import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from typing import cast

import kipy.board
import kipy.board_types as kbt
import numpy as np
import pytest
from conftest import (
    NM_TOLERANCE,
    PAD_HALF_SIZE,
    TEXT_HALF_WIDTH,
    FakeBoard,
    build_via_obstacles,
    contained,
    judged_obstacles,
    kipy_pad,
    kipy_rect,
    kipy_segment,
    kipy_text,
    kipy_track,
    kipy_via,
    kipy_zone,
    netclass,
    via_ids,
)
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.proto.board.board_types_pb2 import PadType, ViaType
from reference_fields import chain_obstacles_for_via, via_obstacles_for_via
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from kibends.energy import EnergyParams, FloatArray, ObstacleField
from kibends.obstacles import (
    EDGE_CLEARANCE,
    HOLE_CLEARANCE,
    HOLE_TO_HOLE,
    ChainCentreline,
    Obstacles,
    build_obstacles,
    core_via,
    moving_via_obstacles,
    own_net_stops,
    split_via_obstacles,
    via_chain_inflation,
    via_via_inflation,
)
from kibends.snapshot import (
    BoardSnapshot,
    LayerSnapshot,
    Via,
    ViaZone,
    via_from_kipy,
)
from kibends.via_pairs import ViaPairs
from kibends.vias import StaticPad, StaticVia, ViaInput, pairs_with

NET = "SIG"
VIA_ID = "moving"
DIAMETER = 0.6
DRILL = 0.3
RADIUS = DIAMETER / 2
HOLE_RADIUS = DRILL / 2
DEFAULT_CLEARANCE = 0.2
# A via's copper keeps the copper clearance with its ring, and the hole
# clearance with its hole; with the defaults the ring is the farther reach.
COPPER = max(DEFAULT_CLEARANCE + RADIUS, HOLE_CLEARANCE + HOLE_RADIUS)
BOTH = ("F.Cu", "B.Cu")
BOTH_LAYERS = (BL.BL_F_Cu, BL.BL_B_Cu)


def points(*xy: tuple[float, float]) -> FloatArray:
    return np.array(xy, dtype=float)


def moving_via(x: float = 0.0, y: float = 0.0) -> kbt.Via:
    return kipy_via(VIA_ID, NET, x, y, diameter=DIAMETER, drill=DRILL)


def slices(
    fake: FakeBoard,
    layers: Sequence[str] = BOTH,
    replaced: Collection[str] = frozenset(),
) -> list[LayerSnapshot]:
    board = BoardSnapshot.read(cast(kipy.board.Board, fake), layers)
    return [board.slice(layer, replaced) for layer in layers]


def via_of(layers: Sequence[LayerSnapshot], via_id: str = VIA_ID) -> Via:
    return next(v for v in layers[0].vias if v.id == via_id)


def field_of(
    fake: FakeBoard,
    layers: Sequence[str] = BOTH,
    *,
    hole_clearance: float = HOLE_CLEARANCE,
    hole_to_hole: float = HOLE_TO_HOLE,
) -> ObstacleField:
    snaps = slices(fake, layers)
    return build_via_obstacles(
        snaps, via_of(snaps), hole_clearance=hole_clearance, hole_to_hole=hole_to_hole
    )


def own_net_of(
    fake: FakeBoard, layers: Sequence[str] = BOTH, *, allow_via_in_pad: bool = False
) -> ObstacleField:
    snaps = slices(fake, layers)
    field = own_net_stops(snaps, via_of(snaps), allow_via_in_pad=allow_via_in_pad)
    assert field is not None
    return field


def edge_segments(corners: list[tuple[float, float]]) -> list[kbt.BoardShape]:
    path = [*corners, corners[0]]
    return [kipy_segment(a, b, layer=BL.BL_Edge_Cuts) for a, b in pairwise(path)]


PAD_ON_TOP = kipy_pad("top", "GND", 5, 0, layers=(BL.BL_F_Cu,))
TRACK_BELOW = kipy_track("below", "GND", (0, 3), (10, 3), layer=BL.BL_B_Cu)
TRACK_HALF = 0.25 / 2


class TestViaField:
    def test_copper_of_one_net_on_two_layers_is_two_pieces(self) -> None:
        # Crossing in plan, the tracks are not connected copper: a via inside
        # one's clearance entering the other's enters new copper's.
        fake = FakeBoard(
            tracks=[
                kipy_track("top", "GND", (0, 2), (10, 2), layer=BL.BL_F_Cu),
                kipy_track("bottom", "GND", (5, -3), (5, 7), layer=BL.BL_B_Cu),
                kipy_track("top-branch", "GND", (3, 2), (3, 5), layer=BL.BL_F_Cu),
            ],
            vias=[moving_via()],
        )
        field = field_of(fake)
        assert isinstance(field, Obstacles)

        assert judged_obstacles(field, points((3, 2))) == 1
        assert judged_obstacles(field, points((5, 2))) == 2

    def test_the_nearer_of_a_pad_on_top_and_a_track_below_limits_it(self) -> None:
        fake = FakeBoard(pads=[PAD_ON_TOP], tracks=[TRACK_BELOW], vias=[moving_via()])

        distance, gradient = field_of(fake).signed_distance(points((2, 0), (5, 1.8)))

        to_pad = (5 - PAD_HALF_SIZE) - 2 - COPPER
        to_track = 3 - 1.8 - TRACK_HALF - COPPER
        assert to_track < (1.8 - PAD_HALF_SIZE) - COPPER < 3 - TRACK_HALF - COPPER
        assert distance == pytest.approx([to_pad, to_track], abs=NM_TOLERANCE)
        assert gradient == pytest.approx(np.array([(-1, 0), (0, -1)]))

    def test_a_layer_with_no_copper_nearby_contributes_nothing(self) -> None:
        fake = FakeBoard(pads=[PAD_ON_TOP], vias=[moving_via()])
        probes = points((2, 0), (4, 1), (8, -3))

        both, _ = field_of(fake).signed_distance(probes)
        top_only, _ = field_of(fake, ("F.Cu",)).signed_distance(probes)

        assert both == pytest.approx(top_only)

    def test_the_hole_clearance_reaches_farther_when_it_is_larger(self) -> None:
        fake = FakeBoard(pads=[PAD_ON_TOP], vias=[moving_via()])

        distance, _ = field_of(fake, hole_clearance=0.6).signed_distance(points((2, 0)))

        expected = (5 - PAD_HALF_SIZE) - 2 - (HOLE_RADIUS + 0.6)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_larger_netclass_clearance_of_either_net_wins(self) -> None:
        fake = FakeBoard(
            pads=[PAD_ON_TOP],
            vias=[moving_via()],
            netclasses={"GND": netclass("Power", 0.5)},
        )

        distance, _ = field_of(fake).signed_distance(points((2, 0)))

        expected = (5 - PAD_HALF_SIZE) - 2 - (0.5 + RADIUS)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_with_via_in_pad_its_own_nets_pads_do_not_stop_it(self) -> None:
        fake = FakeBoard(
            pads=[kipy_pad("mine", NET, 1, 0, layers=(BL.BL_F_Cu,))],
            vias=[moving_via()],
        )
        snaps = slices(fake)

        stops = own_net_stops(snaps, via_of(snaps), allow_via_in_pad=True)

        assert stops is None

    def test_with_via_in_pad_a_pads_hole_still_counts(self) -> None:
        pth = kipy_pad(
            "pth", NET, 0, 0, layers=BOTH_LAYERS, pad_type=PadType.PT_PTH, drill=1.0
        )
        fake = FakeBoard(pads=[pth], vias=[moving_via(5, 0)])

        distance, _ = own_net_of(fake, allow_via_in_pad=True).signed_distance(
            points((2, 0))
        )

        expected = 2 - (0.5 + HOLE_TO_HOLE + HOLE_RADIUS)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_same_net_copper_is_left_out_of_its_field(self) -> None:
        fake = FakeBoard(
            pads=[kipy_pad("mine", NET, 1, 0, layers=(BL.BL_F_Cu,))],
            tracks=[kipy_track("stub", NET, (0, 1), (5, 1), layer=BL.BL_B_Cu)],
            vias=[moving_via()],
        )

        distance, _ = field_of(fake).signed_distance(points((0, 0), (3, 1)))

        assert np.isinf(distance).all()

    def test_same_net_pads_stop_its_ring_at_touching_and_tracks_do_not(
        self,
    ) -> None:
        fake = FakeBoard(
            pads=[kipy_pad("mine", NET, 1, 0, layers=(BL.BL_F_Cu,))],
            tracks=[kipy_track("stub", NET, (0, 3), (5, 3), layer=BL.BL_B_Cu)],
            vias=[moving_via()],
        )

        distance, _ = own_net_of(fake).signed_distance(points((0, 0), (3, 3)))

        pad_edge = 1 - PAD_HALF_SIZE
        assert distance[0] == pytest.approx(pad_edge - RADIUS, abs=NM_TOLERANCE)
        to_pad = math.hypot(3 - (1 + PAD_HALF_SIZE), 3 - PAD_HALF_SIZE) - RADIUS
        assert distance[1] == pytest.approx(to_pad, abs=NM_TOLERANCE)

    def test_copper_text_limits_a_via_of_no_net(self) -> None:
        fake = FakeBoard(
            texts=[kipy_text("LOGO", 5, 0)],
            vias=[kipy_via(VIA_ID, "", 0, 0, diameter=DIAMETER, drill=DRILL)],
        )

        distance, _ = field_of(fake).signed_distance(points((2, 0)))

        text_edge = 5 - TEXT_HALF_WIDTH
        expected = text_edge - 2 - (DEFAULT_CLEARANCE + RADIUS)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_the_via_is_no_obstacle_to_itself(self) -> None:
        distance, _ = field_of(FakeBoard(vias=[moving_via()])).signed_distance(
            points((0, 0))
        )

        assert np.isinf(distance[0])

    def test_other_moving_vias_are_left_to_the_dynamic_fields(self) -> None:
        fake = FakeBoard(vias=[moving_via(), kipy_via("also", "GND", 2, 0)])
        snaps = slices(fake)

        field = build_via_obstacles(snaps, via_of(snaps), moving={"also"})
        distance, _ = field.signed_distance(points((1, 0)))

        assert np.isinf(distance[0])

    def test_board_edge_keeps_its_clearance_from_the_ring(self) -> None:
        fake = FakeBoard(
            shapes=edge_segments([(0, 0), (20, 0), (20, 10), (0, 10)]),
            vias=[moving_via(5, 5)],
        )

        distance, gradient = field_of(fake).signed_distance(points((1, 5)))

        assert distance[0] == pytest.approx(
            1 - EDGE_CLEARANCE - RADIUS, abs=NM_TOLERANCE
        )
        assert gradient[0] == pytest.approx((1, 0))

    def test_segments_clear_checks_every_layer(self) -> None:
        fake = FakeBoard(tracks=[TRACK_BELOW], vias=[moving_via()])

        clear = field_of(fake).segments_clear(
            points((1, 0), (1, 0)), points((1, 2), (1, 2.5))
        )

        assert list(clear) == [True, False]


REGION = box(-2, -1, 2, 1)
"""A zone region 4 mm by 2 mm around the via at (0, 0)."""


def zone(
    regions: Mapping[str, BaseGeometry] | None = None, min_width: float = 0.0
) -> ViaZone:
    """A zone of the via's net with `REGION` on In1.Cu, or `regions` by
    layer."""
    return ViaZone("plane", regions or {"In1.Cu": REGION}, min_width, 0.0)


MARGIN = zone().margin
"""How far inside the region of a zone without a minimum width a via's
centre stays."""


def limits(
    snaps: list[LayerSnapshot], via: Via, *, zones: Sequence[ViaZone]
) -> ObstacleField:
    """Every limit on where `via` may go: its static field and its zones'
    regions."""
    return contained(build_via_obstacles(snaps, via, zones=zones), zones)


class TestZoneContainment:
    def test_the_static_field_leaves_the_zone_s_edge_out(self) -> None:
        snaps = slices(FakeBoard(vias=[moving_via()]))

        field = build_via_obstacles(snaps, via_of(snaps), zones=[zone()])
        distance, _ = field.signed_distance(points((0, 1.2)))

        assert distance[0] == math.inf

    def test_keeps_the_centre_inside_the_region_by_the_margin(self) -> None:
        snaps = slices(FakeBoard(vias=[moving_via()]))

        field = limits(snaps, via_of(snaps), zones=[zone()])
        distance, gradient = field.signed_distance(points((0, 0.5), (0, 1.2)))

        assert distance == pytest.approx([0.5 - MARGIN, -0.2 - MARGIN])
        assert gradient == pytest.approx(np.array([(0, -1), (0, -1)]))

    def test_a_wider_minimum_width_keeps_it_deeper(self) -> None:
        snaps = slices(FakeBoard(vias=[moving_via()]))

        field = limits(snaps, via_of(snaps), zones=[zone(min_width=1.0)])
        distance, _ = field.signed_distance(points((0, 0.5)))

        assert distance[0] == pytest.approx(0.5 - zone(min_width=1.0).margin)

    def test_keeps_the_centre_out_of_a_cut_out_of_the_region(self) -> None:
        snaps = slices(FakeBoard(vias=[moving_via()]))
        holed = REGION.difference(box(1, -0.5, 1.5, 0.5))

        field = limits(snaps, via_of(snaps), zones=[zone({"In1.Cu": holed})])
        distance, gradient = field.signed_distance(points((0.5, 0), (1.2, 0)))

        assert distance == pytest.approx([0.5 - MARGIN, -0.2 - MARGIN])
        assert gradient == pytest.approx(np.array([(-1, 0), (-1, 0)]))

    def test_keeps_the_centre_inside_the_region_on_each_layer(self) -> None:
        snaps = slices(FakeBoard(vias=[moving_via()]))
        narrower = box(-2, -1, 2, 0.6)

        field = limits(
            snaps,
            via_of(snaps),
            zones=[zone({"In1.Cu": REGION, "In2.Cu": narrower})],
        )
        distance, _ = field.signed_distance(points((0, 0.5), (1.5, 0)))

        assert distance == pytest.approx([0.1 - MARGIN, 0.5 - MARGIN])

    def test_keeps_the_centre_inside_the_region_of_each_zone(self) -> None:
        snaps = slices(FakeBoard(vias=[moving_via()]))
        across = ViaZone("strip", {"B.Cu": box(-0.5, -3, 0.5, 3)}, 0.0, 0.0)

        field = limits(snaps, via_of(snaps), zones=[zone(), across])
        distance, _ = field.signed_distance(points((0, 0.5), (0.4, 0)))

        assert distance == pytest.approx([0.5 - MARGIN, 0.1 - MARGIN])

    def test_keeps_the_centre_inside_the_union_of_overlapping_regions(
        self,
    ) -> None:
        snaps = slices(FakeBoard(vias=[moving_via()]))
        small = ViaZone("small", {"In1.Cu": box(-2, -1, 0.1, 1)}, 0.0, 0.0)

        field = limits(snaps, via_of(snaps), zones=[zone(), small])
        distance, _ = field.signed_distance(points((0, 0), (0.5, 0.5)))

        # Past the edge of `small`, deep inside the other.
        assert distance == pytest.approx([1 - MARGIN, 0.5 - MARGIN])

    def test_lets_the_centre_cross_the_seam_of_regions_meeting_edge_to_edge(
        self,
    ) -> None:
        snaps = slices(FakeBoard(vias=[moving_via()]))
        left = ViaZone("left", {"In1.Cu": box(-2, -1, 0, 1)}, 0.0, 0.0)
        right = ViaZone("right", {"In1.Cu": box(0, -1, 2, 1)}, 0.0, 0.0)

        field = limits(snaps, via_of(snaps), zones=[left, right])
        distance, _ = field.signed_distance(points((0, 0), (0, 1.2)))
        clear = field.segments_clear(points((-1, 0)), points((1, 0)))

        assert distance == pytest.approx([1 - MARGIN, -0.2 - MARGIN])
        assert list(clear) == [True]

    @pytest.mark.parametrize("swapped", [False, True])
    def test_across_a_seam_the_union_keeps_the_largest_margin_of_its_zones(
        self, swapped: bool
    ) -> None:
        # (0.3, 0) lies too close to the seam for either zone alone.
        snaps = slices(FakeBoard(vias=[moving_via()]))
        left = ViaZone("left", {"In1.Cu": box(-2, -1, 0, 1)}, 0.0, 0.0)
        wide = ViaZone("wide", {"In1.Cu": box(0, -1, 2, 1)}, 1.0, 0.0)
        zones = [wide, left] if swapped else [left, wide]

        field = limits(snaps, via_of(snaps), zones=zones)
        distance, _ = field.signed_distance(points((0.3, 0)))

        assert distance[0] == pytest.approx(1 - wide.margin)

    @pytest.mark.parametrize("swapped", [False, True])
    def test_keeps_the_centre_deep_enough_in_one_zone_by_its_own_margin(
        self, swapped: bool
    ) -> None:
        # `zone()` forms the union's edge, `wide` lies inside it.
        snaps = slices(FakeBoard(vias=[moving_via()]))
        wide = ViaZone("wide", {"In1.Cu": box(-1, -0.5, 1, 0.5)}, 1.0, 0.0)
        zones = [wide, zone()] if swapped else [zone(), wide]

        field = limits(snaps, via_of(snaps), zones=zones)
        distance, _ = field.signed_distance(points((0, 0.7)))

        assert distance[0] == pytest.approx(0.3 - MARGIN)

    def test_keeps_the_centre_inside_one_of_disjoint_pieces(self) -> None:
        snaps = slices(FakeBoard(vias=[moving_via()]))
        pieces = box(-2, -1, -0.2, 1).union(box(0.2, -1, 2, 1))

        field = limits(snaps, via_of(snaps), zones=[zone({"In1.Cu": pieces})])
        distance, _ = field.signed_distance(points((-1, 0), (1, 0), (0, 0)))
        clear = field.segments_clear(points((-1, 0)), points((1, 0)))

        assert distance == pytest.approx([0.8 - MARGIN, 0.8 - MARGIN, -0.2 - MARGIN])
        assert list(clear) == [False]

    def test_keeps_the_centre_inside_the_union_on_each_layer_apart(self) -> None:
        # `zone()` covers (1.5, 0) on In1.Cu, but on In2.Cu only `narrow`
        # holds it.
        snaps = slices(FakeBoard(vias=[moving_via()]))
        narrow = ViaZone(
            "narrow",
            {"In1.Cu": box(-2, -1, 1, 1), "In2.Cu": box(-2, -1, 1, 1)},
            0.0,
            0.0,
        )

        field = limits(snaps, via_of(snaps), zones=[zone(), narrow])
        distance, _ = field.signed_distance(points((1.5, 0)))

        assert distance[0] == pytest.approx(-0.5 - MARGIN)

    def test_a_move_out_of_the_region_is_not_clear(self) -> None:
        snaps = slices(FakeBoard(vias=[moving_via()]))

        field = limits(snaps, via_of(snaps), zones=[zone()])
        clear = field.segments_clear(points((0, 0), (0, 0)), points((0, 0.9), (0, 1.2)))

        assert list(clear) == [True, False]


ZONE_CLEARANCE = 0.5
"""More than the default netclass clearance, so that it is the rule."""
PLANE = ViaZone("plane", {"In1.Cu": box(-10, -10, 10, 10)}, 0.25, ZONE_CLEARANCE)
"""A zone of the via's net on In1.Cu, its region far from the via."""
THREE_LAYERS = ("F.Cu", "In1.Cu", "B.Cu")


def track_at_y2(net: str, layer: BL.ValueType) -> kbt.Track:
    return kipy_track("t", net, (-5, 2), (5, 2), layer=layer)


class TestZoneClearance:
    """Inside a zone, the refill keeps the zone's clearance from other nets'
    copper, and the via's centre stays the margin inside the fill."""

    def test_other_net_copper_on_the_zone_s_layer_keeps_it(self) -> None:
        fake = FakeBoard(tracks=[track_at_y2("GND", BL.BL_In1_Cu)], vias=[moving_via()])
        snaps = slices(fake, THREE_LAYERS)

        field = build_via_obstacles(snaps, via_of(snaps), zones=[PLANE])
        distance, _ = field.signed_distance(points((0, 0)))

        inflation = TRACK_HALF + ZONE_CLEARANCE + PLANE.margin
        assert inflation > TRACK_HALF + DEFAULT_CLEARANCE + RADIUS
        assert distance[0] == pytest.approx(2 - inflation, abs=NM_TOLERANCE)

    def test_copper_on_another_layer_keeps_the_netclass_clearance(self) -> None:
        fake = FakeBoard(tracks=[track_at_y2("GND", BL.BL_F_Cu)], vias=[moving_via()])
        snaps = slices(fake, THREE_LAYERS)

        field = build_via_obstacles(snaps, via_of(snaps), zones=[PLANE])
        distance, _ = field.signed_distance(points((0, 0)))

        expected = 2 - (TRACK_HALF + DEFAULT_CLEARANCE + RADIUS)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_a_via_of_another_net_through_the_zone_keeps_it(self) -> None:
        fake = FakeBoard(vias=[moving_via(), GND_VIA])
        snaps = slices(fake, THREE_LAYERS)

        field = build_via_obstacles(snaps, via_of(snaps), zones=[PLANE])
        distance, _ = field.signed_distance(points((0, 0)))

        expected = 3 - (0.4 + ZONE_CLEARANCE + PLANE.margin)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    @pytest.mark.parametrize(
        ("span", "in_zone"),
        [((BL.BL_F_Cu, BL.BL_In1_Cu), True), ((BL.BL_In2_Cu, BL.BL_B_Cu), False)],
        ids=["reaching the zone", "below it"],
    )
    def test_a_blind_via_keeps_it_only_where_it_reaches_the_zone(
        self, span: tuple[BL.ValueType, BL.ValueType], in_zone: bool
    ) -> None:
        blind = kipy_via(
            "gnd", "GND", 3, 0, diameter=0.8, via_type=ViaType.VT_BLIND, span=span
        )
        fake = FakeBoard(vias=[moving_via(), blind])
        snaps = slices(fake, THREE_LAYERS)

        field = build_via_obstacles(snaps, via_of(snaps), zones=[PLANE])
        distance, _ = field.signed_distance(points((0, 0)))

        zone = 0.4 + ZONE_CLEARANCE + PLANE.margin
        netclass = 0.4 + DEFAULT_CLEARANCE + RADIUS
        expected = 3 - (zone if in_zone else netclass)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_a_smaller_zone_clearance_leaves_the_netclass_rule(self) -> None:
        fake = FakeBoard(tracks=[track_at_y2("GND", BL.BL_In1_Cu)], vias=[moving_via()])
        snaps = slices(fake, THREE_LAYERS)
        tight = replace(PLANE, clearance=0.1)

        field = build_via_obstacles(snaps, via_of(snaps), zones=[tight])
        distance, _ = field.signed_distance(points((0, 0)))

        expected = 2 - (TRACK_HALF + DEFAULT_CLEARANCE + RADIUS)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_copper_of_its_own_net_is_still_no_obstacle(self) -> None:
        fake = FakeBoard(tracks=[track_at_y2(NET, BL.BL_In1_Cu)], vias=[moving_via()])
        snaps = slices(fake, THREE_LAYERS)

        field = build_via_obstacles(snaps, via_of(snaps), zones=[PLANE])
        distance, _ = field.signed_distance(points((0, 0)))

        assert np.isinf(distance[0])

    def test_a_moving_chain_on_the_zone_s_layer_keeps_it(self) -> None:
        via = board_via(FakeBoard(vias=[moving_via()]), VIA_ID)

        field = chain_obstacles_for_via(
            via, [gnd_chain()], lambda _: DEFAULT_CLEARANCE, zones=[PLANE]
        )
        distance, _ = field.signed_distance(points((0, 0)))

        assert distance[0] == pytest.approx(2 - (0.15 + ZONE_CLEARANCE + PLANE.margin))

    def test_a_moving_via_of_another_net_keeps_it(self) -> None:
        fake = FakeBoard(vias=[moving_via(), GND_VIA])
        via, other = board_via(fake, VIA_ID), board_via(fake, "gnd")

        field = via_obstacles_for_via(
            via, [other], lambda _: DEFAULT_CLEARANCE, zones=[PLANE]
        )

        assert field is not None
        distance, _ = field.signed_distance(points((0, 0)))
        assert distance[0] == pytest.approx(3 - (0.4 + ZONE_CLEARANCE + PLANE.margin))

    def test_a_chain_sees_the_moving_via_as_the_via_sees_it(self) -> None:
        via = board_via(FakeBoard(vias=[moving_via()]), VIA_ID)
        chain = gnd_chain()

        field = moving_via_obstacles(
            "In1.Cu",
            chain.net,
            chain.width,
            chain.clearance,
            [via],
            lambda _: DEFAULT_CLEARANCE,
            zones={VIA_ID: [PLANE]},
            pair_gaps={},
        )

        assert field is not None
        distance, _ = field.signed_distance(points((0, 2)))
        ring = via_chain_inflation(
            via, chain, lambda _: DEFAULT_CLEARANCE, zones=[PLANE], pair_gaps={}
        )
        assert ring is not None
        assert ring == pytest.approx(0.15 + ZONE_CLEARANCE + PLANE.margin)
        assert distance[0] == pytest.approx(2 - ring)

    def test_a_chain_on_a_layer_outside_the_zone_sees_the_ring(self) -> None:
        via = board_via(FakeBoard(vias=[moving_via()]), VIA_ID)
        chain = gnd_chain()

        field = moving_via_obstacles(
            "F.Cu",
            chain.net,
            chain.width,
            chain.clearance,
            [via],
            lambda _: DEFAULT_CLEARANCE,
            zones={VIA_ID: [PLANE]},
            pair_gaps={},
        )

        assert field is not None
        distance, _ = field.signed_distance(points((0, 2)))
        assert distance[0] == pytest.approx(2 - (0.15 + 0.3 + RADIUS))


def via_keepout(layer: BL.ValueType, keepout_tracks: bool = False) -> kbt.Zone:
    """A rule area keeping out vias on `layer` from x = 2 to 4 about y = 0."""
    return kipy_zone(
        kipy_rect(2, -1, 4, 1),
        [layer],
        keepout_tracks=keepout_tracks,
        keepout_vias=True,
    )


class TestViaKeepouts:
    @pytest.mark.parametrize("layer", BOTH_LAYERS, ids=BOTH)
    def test_keeps_the_ring_out_on_any_layer_it_spans(
        self, layer: BL.ValueType
    ) -> None:
        fake = FakeBoard(zones=[via_keepout(layer)], vias=[moving_via()])

        distance, gradient = field_of(fake).signed_distance(points((1, 0), (2.5, 0)))

        assert distance == pytest.approx([1 - RADIUS, -0.5 - RADIUS])
        assert gradient[0] == pytest.approx((-1, 0))

    def test_a_keepout_on_a_layer_the_via_does_not_span_is_ignored(self) -> None:
        blind = kipy_via(
            VIA_ID,
            NET,
            0,
            0,
            via_type=ViaType.VT_BLIND,
            span=(BL.BL_F_Cu, BL.BL_In1_Cu),
        )
        fake = FakeBoard(zones=[via_keepout(BL.BL_B_Cu)], vias=[blind])

        distance, _ = field_of(fake).signed_distance(points((2.5, 0)))

        assert np.isinf(distance[0])

    def test_one_keeping_out_tracks_too_keeps_the_ring_out_at_its_radius(self) -> None:
        fake = FakeBoard(
            zones=[via_keepout(BL.BL_F_Cu, keepout_tracks=True)],
            vias=[moving_via()],
        )

        distance, _ = field_of(fake).signed_distance(points((1, 0)))

        assert distance[0] == pytest.approx(1 - RADIUS)

    def test_one_keeping_out_tracks_only_is_no_obstacle(self) -> None:
        tracks_only = kipy_zone(
            kipy_rect(2, -1, 4, 1),
            [BL.BL_F_Cu],
            keepout_tracks=True,
            keepout_vias=False,
        )
        fake = FakeBoard(zones=[tracks_only], vias=[moving_via()])

        distance, _ = field_of(fake).signed_distance(points((2.5, 0)))

        assert np.isinf(distance[0])


class TestViaDrill:
    def test_another_net_hole_keeps_the_hole_clearance_from_the_ring(self) -> None:
        mounting_hole = kipy_pad(
            "mh", "", 0, 0, layers=(), pad_type=PadType.PT_NPTH, drill=1.0
        )
        fake = FakeBoard(pads=[mounting_hole], vias=[moving_via(5, 0)])

        distance, _ = field_of(fake).signed_distance(points((2, 0)))

        expected = 2 - max(
            0.5 + HOLE_CLEARANCE + RADIUS, 0.5 + HOLE_TO_HOLE + HOLE_RADIUS
        )
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_hole_to_hole_limits_it_with_no_copper_on_any_layer(self) -> None:
        mounting_hole = kipy_pad(
            "mh", "", 0, 0, layers=(), pad_type=PadType.PT_NPTH, drill=1.0
        )
        fake = FakeBoard(pads=[mounting_hole], vias=[moving_via(5, 0)])

        distance, _ = field_of(fake, hole_to_hole=1.0).signed_distance(points((2, 0)))

        expected = 2 - (0.5 + 1.0 + HOLE_RADIUS)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_a_same_net_pad_hole_counts_only_hole_to_hole(self) -> None:
        tht = kipy_pad(
            "tht",
            NET,
            0,
            0,
            layers=(BL.BL_F_Cu, BL.BL_B_Cu),
            pad_type=PadType.PT_PTH,
            drill=1.0,
        )
        fake = FakeBoard(pads=[tht], vias=[moving_via(5, 0)])

        distance, _ = field_of(fake).signed_distance(points((2, 0)))
        stop, _ = own_net_of(fake, allow_via_in_pad=True).signed_distance(
            points((2, 0))
        )

        assert np.isinf(distance[0])
        expected = 2 - (0.5 + HOLE_TO_HOLE + HOLE_RADIUS)
        assert stop[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_a_same_net_via_hole_counts_only_hole_to_hole(self) -> None:
        # A ring this narrow touches the via's ring nearer than hole-to-hole.
        stitch = kipy_via("stitch", NET, 0, 0, diameter=0.45, drill=0.4)
        fake = FakeBoard(vias=[stitch, moving_via(5, 0)])

        distance, _ = own_net_of(fake).signed_distance(points((2, 0)))

        assert 0.225 + RADIUS < 0.2 + HOLE_TO_HOLE + HOLE_RADIUS
        expected = 2 - (0.2 + HOLE_TO_HOLE + HOLE_RADIUS)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_an_unplated_hole_of_its_own_net_keeps_the_hole_clearance(
        self,
    ) -> None:
        npth = kipy_pad(
            "npth", NET, 0, 0, layers=(), pad_type=PadType.PT_NPTH, drill=1.0
        )
        fake = FakeBoard(pads=[npth], vias=[moving_via(5, 0)])

        distance, _ = field_of(fake).signed_distance(points((2, 0)))

        ring = 0.5 + HOLE_CLEARANCE + RADIUS
        assert ring > 0.5 + HOLE_TO_HOLE + HOLE_RADIUS
        assert distance[0] == pytest.approx(2 - ring, abs=NM_TOLERANCE)

    def test_holes_come_from_every_layer_read(self) -> None:
        # Of the via's own net, so only its hole can make the distance finite.
        blind = kipy_via(
            "blind",
            NET,
            0,
            0,
            via_type=ViaType.VT_BLIND,
            span=(BL.BL_In1_Cu, BL.BL_B_Cu),
        )
        fake = FakeBoard(vias=[blind, moving_via(5, 0)])

        snaps = slices(fake, ("F.Cu",))
        both, _ = own_net_of(fake).signed_distance(points((2, 0)))

        assert own_net_stops(snaps, via_of(snaps)) is None
        assert np.isfinite(both[0])

    def test_vias_of_its_net_only_stop_it_and_are_left_out_of_its_field(
        self,
    ) -> None:
        fake = FakeBoard(vias=[kipy_via("stitch", NET, 0, 0), moving_via(5, 0)])

        distance, _ = field_of(fake).signed_distance(points((2, 0)))
        stop, _ = own_net_of(fake).signed_distance(points((2, 0)))

        assert np.isinf(distance[0])
        expected = 2 - (0.15 + HOLE_TO_HOLE + HOLE_RADIUS)
        assert stop[0] == pytest.approx(expected, abs=NM_TOLERANCE)


CHAIN_WIDTH = 0.25
GND_VIA = kipy_via("gnd", "GND", 3, 0, diameter=0.8, drill=0.4)


def board_via(fake: FakeBoard, via_id: str) -> Via:
    return via_of(slices(fake, ("F.Cu",)), via_id)


class TestViaAsObstacleToChains:
    def test_matches_the_same_via_fixed_on_the_board(self) -> None:
        fake = FakeBoard(vias=[GND_VIA], netclasses={"GND": netclass("Power", 0.3)})
        snap = slices(fake, ("F.Cu",))[0]
        probes = np.random.default_rng(1).uniform(-2, 8, (200, 2))

        fixed = build_obstacles(snap, NET, CHAIN_WIDTH)
        moving = moving_via_obstacles(
            "F.Cu",
            NET,
            CHAIN_WIDTH,
            snap.clearance(NET),
            snap.vias,
            snap.clearance,
            pair_gaps={},
        )

        assert moving is not None
        expected, expected_gradient = fixed.signed_distance(probes)
        distance, gradient = moving.signed_distance(probes)
        assert distance == pytest.approx(expected, abs=NM_TOLERANCE)
        assert gradient == pytest.approx(expected_gradient, abs=NM_TOLERANCE)

    def test_a_disc_of_the_via_diameter_with_copper_clearance(self) -> None:
        via = board_via(FakeBoard(vias=[GND_VIA]), "gnd")

        field = moving_via_obstacles(
            "F.Cu",
            NET,
            CHAIN_WIDTH,
            DEFAULT_CLEARANCE,
            [via],
            lambda _: 0.3,
            pair_gaps={},
        )

        assert field is not None
        distance, _ = field.signed_distance(points((5, 0)))
        expected = 2 - (0.4 + 0.3 + CHAIN_WIDTH / 2)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_follows_the_via_to_its_current_position(self) -> None:
        via = replace(board_via(FakeBoard(vias=[GND_VIA]), "gnd"), position=(0.0, 0.0))

        field = moving_via_obstacles(
            "F.Cu",
            NET,
            CHAIN_WIDTH,
            DEFAULT_CLEARANCE,
            [via],
            lambda _: 0.2,
            pair_gaps={},
        )

        assert field is not None
        distance, _ = field.signed_distance(points((2, 0)))
        expected = 2 - (0.4 + 0.2 + CHAIN_WIDTH / 2)
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)

    def test_a_same_net_via_is_no_obstacle(self) -> None:
        via = board_via(FakeBoard(vias=[moving_via()]), VIA_ID)

        field = moving_via_obstacles(
            "F.Cu",
            NET,
            CHAIN_WIDTH,
            DEFAULT_CLEARANCE,
            [via],
            lambda _: 0.2,
            pair_gaps={},
        )

        assert field is None

    def test_nothing_on_a_layer_the_via_does_not_span(self) -> None:
        blind = kipy_via(
            "blind",
            "GND",
            0,
            0,
            via_type=ViaType.VT_BLIND,
            span=(BL.BL_F_Cu, BL.BL_In1_Cu),
        )
        via = board_via(FakeBoard(vias=[blind]), "blind")

        field = moving_via_obstacles(
            "B.Cu",
            NET,
            CHAIN_WIDTH,
            DEFAULT_CLEARANCE,
            [via],
            lambda _: 0.2,
            pair_gaps={},
        )

        assert field is None


PROBES = np.random.default_rng(2).uniform(-3, 5, (200, 2))
GND_TRACK = kipy_track("gnd", "GND", (-5, 2), (5, 2), width=0.3)
POWER = {"GND": netclass("Power", 0.3)}


def gnd_chain() -> ChainCentreline:
    return ChainCentreline("chain GND", "GND", 0.3, 0.3, points((-5, 2), (5, 2)))


class TestChainsAsObstaclesToAVia:
    def test_the_ring_keeps_the_copper_clearance(self) -> None:
        via = board_via(FakeBoard(vias=[moving_via()]), VIA_ID)

        field = chain_obstacles_for_via(via, [gnd_chain()], lambda _: DEFAULT_CLEARANCE)
        distance, _ = field.signed_distance(points((0, 0)))

        assert distance[0] == pytest.approx(2 - (0.15 + 0.3 + RADIUS))

    def test_the_hole_keeps_the_hole_clearance_where_it_reaches_farther(
        self,
    ) -> None:
        via = board_via(FakeBoard(vias=[moving_via()]), VIA_ID)

        field = chain_obstacles_for_via(
            via, [gnd_chain()], lambda _: DEFAULT_CLEARANCE, hole_clearance=0.6
        )
        distance, _ = field.signed_distance(points((0, 0)))

        assert 0.6 + HOLE_RADIUS > 0.3 + RADIUS
        assert distance[0] == pytest.approx(2 - (0.15 + 0.6 + HOLE_RADIUS))

    def test_matches_the_same_track_fixed_on_the_board(self) -> None:
        fake = FakeBoard(tracks=[GND_TRACK], vias=[moving_via()], netclasses=POWER)
        snaps = slices(fake, ("F.Cu",))
        via = via_of(snaps)

        fixed = build_via_obstacles(snaps, via, hole_clearance=0.6)
        moving = chain_obstacles_for_via(
            via, [gnd_chain()], lambda _: DEFAULT_CLEARANCE, hole_clearance=0.6
        )

        expected, expected_gradient = fixed.signed_distance(PROBES)
        distance, gradient = moving.signed_distance(PROBES)
        assert distance == pytest.approx(expected, abs=NM_TOLERANCE)
        assert gradient == pytest.approx(expected_gradient, abs=NM_TOLERANCE)

    def test_a_same_net_chain_is_no_obstacle(self) -> None:
        via = board_via(FakeBoard(vias=[moving_via()]), VIA_ID)
        mine = ChainCentreline("chain SIG", NET, 0.25, 0.2, points((-5, 1), (5, 1)))

        field = chain_obstacles_for_via(via, [mine], lambda _: DEFAULT_CLEARANCE)
        distance, _ = field.signed_distance(points((0, 0)))

        assert np.isinf(distance[0])
        assert (
            via_chain_inflation(via, mine, lambda _: DEFAULT_CLEARANCE, pair_gaps={})
            is None
        )


def blind_via(
    via_id: str,
    net: str,
    at: tuple[float, float],
    span: tuple[BL.ValueType, BL.ValueType] = (BL.BL_F_Cu, BL.BL_In1_Cu),
) -> Via:
    """A via of the test's diameter and drill spanning `span`."""
    kipy = kipy_via(
        via_id, net, *at, DIAMETER, DRILL, via_type=ViaType.VT_BLIND, span=span
    )
    return via_from_kipy(kipy)


class TestMovingViasAsObstaclesToAVia:
    def test_another_net_via_keeps_the_larger_of_every_rule(self) -> None:
        fake = FakeBoard(vias=[moving_via(), GND_VIA])
        via, other = board_via(fake, VIA_ID), board_via(fake, "gnd")

        field = via_obstacles_for_via(via, [other], lambda _: DEFAULT_CLEARANCE)

        assert field is not None
        distance, _ = field.signed_distance(points((0, 0)))
        ring = 0.4 + DEFAULT_CLEARANCE + RADIUS
        assert ring > 0.4 + HOLE_CLEARANCE + HOLE_RADIUS
        assert distance[0] == pytest.approx(3 - ring)

    def test_hole_to_hole_wins_when_it_reaches_farther(self) -> None:
        fake = FakeBoard(vias=[moving_via(), GND_VIA])
        via, other = board_via(fake, VIA_ID), board_via(fake, "gnd")

        field = via_obstacles_for_via(
            via, [other], lambda _: DEFAULT_CLEARANCE, hole_to_hole=1.0
        )

        assert field is not None
        distance, _ = field.signed_distance(points((0, 0)))
        assert distance[0] == pytest.approx(3 - (0.2 + 1.0 + HOLE_RADIUS))

    def test_a_same_net_via_counts_only_hole_to_hole(self) -> None:
        stitch = kipy_via("stitch", NET, 3, 0, diameter=0.8, drill=0.4)
        fake = FakeBoard(vias=[moving_via(), stitch])
        via, other = board_via(fake, VIA_ID), board_via(fake, "stitch")

        field = via_obstacles_for_via(via, [other], lambda _: DEFAULT_CLEARANCE)

        assert field is not None
        distance, _ = field.signed_distance(points((0, 0)))
        assert distance[0] == pytest.approx(3 - (0.2 + HOLE_TO_HOLE + HOLE_RADIUS))

    def test_matches_the_same_via_fixed_on_the_board(self) -> None:
        fake = FakeBoard(vias=[moving_via(), GND_VIA], netclasses=POWER)
        snaps = slices(fake)
        via, other = via_of(snaps), via_of(snaps, "gnd")

        fixed = build_via_obstacles(snaps, via, hole_clearance=0.6)
        moving = via_obstacles_for_via(
            via, [other], snaps[0].clearance, hole_clearance=0.6
        )

        assert moving is not None
        expected, expected_gradient = fixed.signed_distance(PROBES)
        distance, gradient = moving.signed_distance(PROBES)
        assert distance == pytest.approx(expected, abs=NM_TOLERANCE)
        assert gradient == pytest.approx(expected_gradient, abs=NM_TOLERANCE)

    def test_the_via_is_no_obstacle_to_itself(self) -> None:
        via = board_via(FakeBoard(vias=[moving_via()]), VIA_ID)

        assert via_obstacles_for_via(via, [via], lambda _: DEFAULT_CLEARANCE) is None

    @pytest.mark.parametrize("net", ["GND", NET])
    @pytest.mark.parametrize(
        ("span", "shared"),
        [((BL.BL_In2_Cu, BL.BL_B_Cu), False), ((BL.BL_In1_Cu, BL.BL_B_Cu), True)],
    )
    def test_a_blind_via_keeps_its_distance_only_where_the_spans_overlap(
        self, net: str, span: tuple[BL.ValueType, BL.ValueType], shared: bool
    ) -> None:
        blind = blind_via(VIA_ID, NET, (0, 0))
        other = blind_via("other", net, (3, 0), span)

        inflation = via_via_inflation(
            blind, other, lambda _: DEFAULT_CLEARANCE, hole_to_hole=1.0, pair_gaps={}
        )

        if not shared:
            assert inflation is None
        elif net == NET:
            assert inflation == pytest.approx(HOLE_RADIUS + 1.0 + HOLE_RADIUS)
        else:
            assert inflation == pytest.approx(
                max(RADIUS + DEFAULT_CLEARANCE + RADIUS, 2 * HOLE_RADIUS + 1.0)
            )

    @pytest.mark.parametrize("own", [True, False])
    def test_a_zone_counts_only_on_a_layer_both_vias_span(self, own: bool) -> None:
        # The through via's zone on In2.Cu, which the blind one does not
        # reach, as the zone of the via asked or of the other.
        through = board_via(FakeBoard(vias=[moving_via()]), VIA_ID)
        blind = blind_via("gnd", "GND", (3, 0))
        zone = ViaZone("plane", {"In2.Cu": box(-5, -5, 5, 5)}, 0.2, 1.0)

        def clearance(_: str) -> float:
            return DEFAULT_CLEARANCE

        inflation = (
            via_via_inflation(through, blind, clearance, zones=(zone,), pair_gaps={})
            if own
            else via_via_inflation(
                blind, through, clearance, other_zones=(zone,), pair_gaps={}
            )
        )

        assert inflation == pytest.approx(RADIUS + DEFAULT_CLEARANCE + RADIUS)


SPLIT_GROUND = frozenset({"GND", "AGND"})
PAIR_PARAMS = EnergyParams(0.5, 1.0, 50.0, 0.02, 3, attraction=0.25)


def split_board(net: str) -> FakeBoard:
    """The moving via of `net` amid a GND via, an AGND via, a via of
    another signal net, a via of its own net and a GND track, all within
    range, and a board edge."""
    return FakeBoard(
        vias=[
            kipy_via(VIA_ID, net, 0, 0, diameter=DIAMETER, drill=DRILL),
            kipy_via("gnd", "GND", 1.2, 0.1),
            kipy_via("agnd", "AGND", -1.1, 0.4, diameter=0.8, drill=0.4),
            kipy_via("other", "OTHER", 0.2, 1.3),
            kipy_via("own", net, -0.3, -1.2),
        ],
        tracks=[kipy_track("t", "GND", (-3, -2), (3, -2), layer=BL.BL_B_Cu)],
        shapes=edge_segments([(-4, -4), (4, -4), (4, 4), (-4, 4)]),
    )


def standing(snaps: Sequence[LayerSnapshot], via: Via) -> StaticVia:
    """`via` standing still, classed by `SPLIT_GROUND`."""
    return StaticVia(via, via.net in SPLIT_GROUND, snaps[0].clearance(via.net))


def split_inputs(net: str) -> tuple[ViaInput, ViaInput]:
    """The moving via of `split_board` as an input with its field whole, and
    with the vias it pairs with split out, both in an In1.Cu zone."""
    snaps = slices(split_board(net), ("F.Cu", "In1.Cu", "B.Cu"))
    via = via_of(snaps)
    zones = (zone({"In1.Cu": box(-3, -3, 3, 3)}, min_width=0.25),)

    split = {
        other.id
        for other in snaps[0].vias
        if pairs_with(via, via.net in SPLIT_GROUND, standing(snaps, other))
    }
    own = own_net_stops(snaps, via)
    field, static_vias = split_via_obstacles(snaps, via, split, zones=zones)
    whole = ViaInput(
        via,
        (),
        build_via_obstacles(snaps, via, zones=zones),
        DEFAULT_CLEARANCE,
        zones,
        own,
        own_vias=(),
    )
    apart = ViaInput(
        via,
        (),
        field,
        DEFAULT_CLEARANCE,
        zones,
        own,
        ground=via.net in SPLIT_GROUND,
        spreads=via.net in SPLIT_GROUND,
        static_vias=static_vias,
        own_vias=(),
    )
    return whole, apart


def around() -> FloatArray:
    """Points over the board and past its edge, near each via."""
    xs = np.linspace(-4.5, 4.5, 61)
    grid = np.array([(x, y) for x in xs for y in xs])
    return np.concatenate([grid, grid[::7] + 0.013])


class TestStaticViasSplit:
    @pytest.mark.parametrize(
        ("net", "others", "split"),
        [
            ("SIG", {"gnd", "agnd", "other"}, {"gnd", "agnd"}),
            ("GND", {"agnd", "other"}, {"agnd", "other"}),
        ],
    )
    def test_the_vias_it_pairs_with_leave_its_field(
        self, net: str, others: set[str], split: set[str]
    ) -> None:
        whole, apart = split_inputs(net)

        assert via_ids(whole.field) == others
        assert via_ids(apart.field) == others - split
        assert via_ids(apart.static_vias) == split

    @pytest.mark.parametrize("net", ["SIG", "GND"])
    def test_its_copper_is_the_unsplit_field(self, net: str) -> None:
        whole, apart = split_inputs(net)
        at = around()

        distance, gradient = apart.copper.signed_distance(at)
        expected, expected_gradient = whole.field.signed_distance(at)

        np.testing.assert_array_equal(distance, expected)
        np.testing.assert_array_equal(gradient, expected_gradient)
        starts, ends = at[:-1], at[1:]
        np.testing.assert_array_equal(
            apart.copper.segments_clear(starts, ends),
            whole.field.segments_clear(starts, ends),
        )

    @pytest.mark.parametrize("net", ["SIG", "GND"])
    def test_the_pair_term_keeps_the_split_field_s_distances(self, net: str) -> None:
        snaps = slices(split_board(net), ("F.Cu", "In1.Cu", "B.Cu"))
        _, apart = split_inputs(net)
        via = apart.via
        others = {v.id: v for s in snaps for v in s.vias}.values()
        classed = [standing(snaps, v) for v in others]
        static = [s for s in classed if pairs_with(via, apart.ground, s)]
        pairs = ViaPairs(
            [apart],
            [{}],
            static,
            PAIR_PARAMS,
            hole_clearance=HOLE_CLEARANCE,
            hole_to_hole=HOLE_TO_HOLE,
        )
        at = np.array([via.position], dtype=float)
        assert static

        for s in static:
            _, alone = split_via_obstacles(snaps, via, {s.via.id}, zones=apart.zones)
            assert alone is not None
            distance, _ = alone.signed_distance(at)
            kept = math.dist(via.position, s.via.position) - float(distance[0])
            kept_by_pairs = pairs.core.kept(0, core_via(s.via), s.clearance)
            assert kept_by_pairs == pytest.approx(kept, abs=NM_TOLERANCE)

    def test_without_a_pair_nothing_is_split(self) -> None:
        snaps = slices(split_board("SIG"))
        via = via_of(snaps)

        assert split_via_obstacles(snaps, via, ())[1] is None


PAD_DRILL = 1.0
SLOT_WIDTH = 0.6
SLOT_LENGTH = 1.7
"""mm, the axes of a plated slot, as a USB-C shield tab's."""


def static_pad(net: str, x: float, drill: float = PAD_DRILL) -> StaticPad:
    """A pad of `net` standing still with its centre at (x, 0), classed by
    `SPLIT_GROUND`."""
    return StaticPad((x, 0.0), drill, net, net in SPLIT_GROUND, DEFAULT_CLEARANCE)


def pad_pairs(
    net: str, pads: Sequence[StaticPad], params: EnergyParams = PAIR_PARAMS
) -> ViaPairs:
    """The pair term of `split_board`'s moving via of `net` with `pads`."""
    _, moving = split_inputs(net)
    return ViaPairs(
        [moving],
        [{}],
        (),
        params,
        hole_clearance=HOLE_CLEARANCE,
        hole_to_hole=HOLE_TO_HOLE,
        pads=pads,
    )


def at_origin(pairs: ViaPairs) -> tuple[float, FloatArray]:
    """The term's value and its gradient with the moving via at the origin."""
    value, gradient = pairs.energy([np.zeros(2)])
    return value, gradient[0]


BESIDE = 1.5 + PAD_DRILL / 2
"""A pad centre 1.5 mm from its barrel to the origin."""


class TestStaticPads:
    @pytest.mark.parametrize(("net", "pad_net"), [("SIG", "GND"), ("GND", "SIG")])
    def test_a_ground_side_and_a_regular_one_draw_together(
        self, net: str, pad_net: str
    ) -> None:
        value, gradient = at_origin(pad_pairs(net, [static_pad(pad_net, BESIDE)]))

        assert value < 0
        assert gradient[0] < 0
        assert gradient[1] == 0

    def test_a_ground_pad_of_its_net_pushes_a_ground_via_away(self) -> None:
        pad = static_pad("GND", 1.0 + PAD_DRILL / 2)

        value, gradient = at_origin(pad_pairs("GND", [pad]))
        unattracted = replace(PAIR_PARAMS, attraction=0)
        repelled = at_origin(pad_pairs("GND", [pad], unattracted))

        assert value > 0
        assert gradient[0] > 0
        assert value == repelled[0]
        np.testing.assert_array_equal(gradient, repelled[1])

    @pytest.mark.parametrize(("net", "pad_net"), [("GND", "AGND"), ("SIG", "OTHER")])
    def test_other_ground_nets_and_two_regular_nets_give_nothing(
        self, net: str, pad_net: str
    ) -> None:
        pairs = pad_pairs(net, [static_pad(pad_net, BESIDE)])

        assert pairs.empty
        value, gradient = at_origin(pairs)
        assert value == 0
        np.testing.assert_array_equal(gradient, [0, 0])

    def test_the_range_runs_from_the_barrel(self) -> None:
        reach = PAIR_PARAMS.attraction_range
        beyond = pad_pairs("SIG", [static_pad("GND", reach + PAD_DRILL / 2 + 1e-3)])
        inside = pad_pairs("SIG", [static_pad("GND", reach + 0.1)])

        assert at_origin(beyond)[0] == 0
        assert at_origin(inside)[0] < 0

    def test_a_wider_drill_pulls_harder(self) -> None:
        narrow = at_origin(pad_pairs("SIG", [static_pad("GND", 2.0, drill=0.6)]))
        wide = at_origin(pad_pairs("SIG", [static_pad("GND", 2.0, drill=1.2)]))

        assert wide[0] < narrow[0]
        assert wide[1][0] < narrow[1][0]

    def test_a_slot_is_measured_from_its_barrel(self) -> None:
        # A 0.6 x 1.7 mm ground slot 1.4 mm across from the via: 1.1 mm from
        # its barrel beside its narrow side, as a round 0.6 mm hole there,
        # and as far off its end.
        half = (SLOT_LENGTH - SLOT_WIDTH) / 2
        round_hole = static_pad("GND", 1.4, drill=SLOT_WIDTH)
        beside = round_hole._replace(slot=(0.0, half))
        off_end = static_pad("GND", 1.4 + half, drill=SLOT_WIDTH)._replace(
            slot=(half, 0.0)
        )

        want = at_origin(pad_pairs("SIG", [round_hole]))
        for slot in (beside, off_end):
            value, gradient = at_origin(pad_pairs("SIG", [slot]))
            assert value == pytest.approx(want[0], abs=1e-12)
            np.testing.assert_allclose(gradient, want[1], atol=1e-12)

    def test_a_pad_out_of_reach_leaves_the_bits(self) -> None:
        _, moving = split_inputs("SIG")
        snaps = slices(split_board("SIG"), ("F.Cu", "In1.Cu", "B.Cu"))
        others = {v.id: v for s in snaps for v in s.vias}.values()
        static = [
            s for v in others if pairs_with(moving.via, False, s := standing(snaps, v))
        ]

        def term(pads: Sequence[StaticPad]) -> ViaPairs:
            return ViaPairs(
                [moving],
                [{}],
                static,
                PAIR_PARAMS,
                hole_clearance=HOLE_CLEARANCE,
                hole_to_hole=HOLE_TO_HOLE,
                pads=pads,
            )

        at = [np.array([0.1, -0.2])]
        value, gradient = term(()).energy(at)
        far_value, far_gradient = term([static_pad("GND", 40.0)]).energy(at)

        assert static
        assert far_value == value
        np.testing.assert_array_equal(far_gradient, gradient)
