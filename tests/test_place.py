"""Where a moved footprint goes (`place`): its pose snapped to 0.1° about
its copper's centroid, its carried chain ends on it, and the shortest
chain between two carriers."""

import math
from collections.abc import Sequence

import numpy as np
from conftest import NM_ROUNDING
from kipy.geometry import Angle, Vector2
from kipy.proto.board.board_types_pb2 import FootprintInstance as FootprintProto
from shapely.geometry import MultiPolygon, Point, box
from shapely.geometry.base import BaseGeometry

from kibends.chain import NM_PER_MM, NmPoint, Point2
from kibends.energy import FloatArray
from kibends.optimize import MIN_TRACK_LENGTH
from kibends.place import Body, Placement, place
from kibends.results import BodyResult
from kibends.snapshot import Footprint
from kibends.vias import ChainEnd

HALF = 0.25
"""Half a test pad's side, mm."""


def footprint(position: Point2, angle: float = 0.0, reference: str = "R1") -> Footprint:
    return Footprint(
        id=reference,
        reference=reference,
        position=nm(position),
        angle=angle,
        layer="F.Cu",
        locked=False,
        grouped=False,
        own_group=False,
        pad_ids=(),
        shape_layers={},
        children=(),
        copper_texts=(),
        copper_layers=frozenset({"F.Cu"}),
        drilled=False,
        rotation_held=False,
        message=FootprintProto(),
    )


def nm(p: Point2) -> NmPoint:
    return round(p[0] * NM_PER_MM), round(p[1] * NM_PER_MM)


def mm(p: NmPoint) -> Point2:
    return p[0] / NM_PER_MM, p[1] / NM_PER_MM


def pads(*anchors: Point2) -> BaseGeometry:
    return MultiPolygon(
        [box(x - HALF, y - HALF, x + HALF, y + HALF) for x, y in anchors]
    )


def clockwise(degrees: float, translation: Point2 = (0.0, 0.0)) -> BodyResult:
    return BodyResult(math.radians(degrees), translation)


def about(degrees: float, centre: Point2, to: Point2) -> BodyResult:
    """The pose rotating `degrees` clockwise that takes `centre` to `to`."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    x, y = centre
    return BodyResult(
        math.radians(degrees), (to[0] - (c * x - s * y), to[1] - (s * x + c * y))
    )


def apply(pose: BodyResult, p: Point2) -> Point2:
    (x, y), *_ = pose.apply(np.array([p]))
    return float(x), float(y)


def chain(*points: Point2) -> FloatArray:
    return np.array(points, dtype=float)


def body(
    fp: Footprint,
    anchors: Sequence[Point2],
    pose: BodyResult,
    ends: Sequence[ChainEnd] = (),
    copper: BaseGeometry | None = None,
) -> Body:
    return Body(
        fp,
        pads(*anchors) if copper is None else copper,
        frozenset(nm(a) for a in anchors),
        tuple(ends),
        pose,
    )


def kipy_rotated(placement: Placement, drawn: NmPoint) -> NmPoint:
    """Where kipy's position and orientation setters put a child at `drawn`
    of the footprint `placement` moves, rotated by its rotation."""
    fp = placement.footprint
    moved = Vector2.from_xy(
        drawn[0] + placement.position[0] - fp.position[0],
        drawn[1] + placement.position[1] - fp.position[1],
    )
    centre = Vector2.from_xy(*placement.position)
    rotated = moved.rotate(Angle.from_degrees(placement.rotation), centre)
    return rotated.x, rotated.y


LEFT = (4.2, 1.0)
RIGHT = (5.8, 1.0)


class TestPose:
    def test_a_rotation_of_12_34_degrees_clockwise_gives_minus_12_3(self) -> None:
        fp = footprint((5.0, 1.0))
        centroid = (5.0, 1.0)
        pose = about(12.34, centroid, (5.3, 0.4))
        ends = [ChainEnd(0, True), ChainEnd(1, False)]
        polylines = [
            chain((0, 0), apply(pose, LEFT)),
            chain(apply(pose, RIGHT), (10, 0)),
        ]
        drawn = [chain((0, 0), LEFT), chain(RIGHT, (10, 0))]

        (placed,), (a, b) = place(
            [body(fp, [LEFT, RIGHT], pose, ends)], polylines, drawn
        )

        assert placed.rotation == -12.3
        assert placed.angle == -12.3
        assert math.dist(placed.image(centroid), (5.3, 0.4)) <= NM_ROUNDING
        for end, anchor in ((a[-1], LEFT), (b[0], RIGHT)):
            committed = mm(placed.point(nm(anchor)))
            assert (float(end[0]), float(end[1])) == committed
            assert placed.point(nm(anchor)) == kipy_rotated(placed, nm(anchor))

    def test_copper_far_from_the_origin_moves_by_the_snap_at_its_own_radius(
        self,
    ) -> None:
        # The origin lies 40 mm from the copper: snapping about it would
        # move the copper by about 40 mm times the snap, 28 µm.
        fp = footprint((45.0, 1.0))
        centroid = (5.0, 1.0)
        pose = about(12.34, centroid, (5.3, 0.4))

        (placed,), _ = place([body(fp, [LEFT, RIGHT], pose)], [], [])

        snap = math.radians(12.34 - 12.3)
        for x in (LEFT, RIGHT, (LEFT[0] - HALF, LEFT[1] - HALF)):
            radius = math.dist(x, centroid)
            off = math.dist(placed.image(x), apply(pose, x))
            assert off <= snap * radius + NM_ROUNDING

    def test_geometry_takes_the_copper_where_image_takes_its_points(self) -> None:
        fp = footprint((45.0, 1.0), angle=30.0)
        pose = about(12.34, (5.0, 1.0), (5.3, 0.4))

        (placed,), _ = place([body(fp, [LEFT, RIGHT], pose)], [], [])

        assert placed.rotation != 0
        for q in (LEFT, RIGHT, (LEFT[0] - HALF, LEFT[1] - HALF)):
            moved = placed.geometry(Point(q))
            assert isinstance(moved, Point)
            assert math.dist((moved.x, moved.y), placed.image(q)) <= NM_ROUNDING

    def test_an_end_off_the_anchor_lands_on_the_image_of_its_point(self) -> None:
        fp = footprint((5.0, 1.0))
        point = (LEFT[0] + 0.1000004, LEFT[1] - 0.05)
        pose = about(7.77, (5.0, 1.0), (5.2, 0.7))
        drawn = [chain((0, 0), point)]
        polylines = [chain((0, 0), apply(pose, point))]

        (placed,), (moved,) = place(
            [body(fp, [LEFT, RIGHT], pose, [ChainEnd(0, True)])], polylines, drawn
        )

        end = (float(moved[-1][0]), float(moved[-1][1]))
        assert math.dist(end, placed.image(point)) <= NM_ROUNDING / 2
        assert end == mm(nm(end))

    def test_a_rotation_and_shift_below_the_grid_leave_the_footprint_unmoved(
        self,
    ) -> None:
        fp = footprint((5.0, 1.0))
        point = (RIGHT[0] - 0.1000004, RIGHT[1])
        pose = about(0.04, (5.0, 1.0), (5.0000004, 1.0))
        drawn = [chain((0, 0), LEFT), chain(point, (10, 0))]
        polylines = [
            chain((0, 0), apply(pose, LEFT)),
            chain(apply(pose, point), (10, 0)),
        ]
        ends = [ChainEnd(0, True), ChainEnd(1, False)]

        (placed,), (a, b) = place(
            [body(fp, [LEFT, RIGHT], pose, ends)], polylines, drawn
        )

        assert not placed.moved
        assert placed.position == fp.position
        assert placed.rotation == 0
        assert placed.angle == fp.angle
        np.testing.assert_array_equal(a, drawn[0])
        np.testing.assert_array_equal(b, drawn[1])

    def test_an_angle_past_180_degrees_is_normalised_as_kipy_does(self) -> None:
        fp = footprint((5.0, 1.0), angle=175.0)

        (placed,), _ = place(
            [body(fp, [LEFT, RIGHT], about(-12.34, (5.0, 1.0), (5.0, 1.0)))], [], []
        )

        assert placed.rotation == 12.3
        assert placed.angle == Angle.from_degrees(175.0 + 12.3).normalize180().degrees
        assert -180 < placed.angle < 0

    def test_an_angle_off_the_grid_keeps_its_offset(self) -> None:
        drawn = 360 / 7
        fp = footprint((5.0, 1.0), angle=drawn)

        (rotated,), _ = place(
            [body(fp, [LEFT, RIGHT], about(12.34, (5.0, 1.0), (5.0, 1.0)))], [], []
        )
        (held,), _ = place(
            [body(fp, [LEFT, RIGHT], BodyResult(0.0, (0.3, 0.0)))], [], []
        )

        assert rotated.angle == drawn - 12.3
        assert held.angle == drawn
        assert held.rotation == 0
        assert held.position == nm((5.3, 1.0))
        assert held.moved


class TestShortestChain:
    def test_a_chain_between_two_bodies_the_snap_would_shorten_keeps_its_length(
        self,
    ) -> None:
        # The first body translates; the second rotates by 0.03° about its
        # copper's centroid, 1 mm from the chain's end, which the snap to 0°
        # carries 0.5 µm onto the first body's end.
        first = footprint((1.0, 0.0), reference="R1")
        second = footprint((2.0, 1.0), reference="R2")
        a, b = (1.0, 0.0), (1.1, 0.0)
        a_placed = (1.001, 0.0)
        centroid = (b[0], b[1] + 1.0)
        pose = about(0.03, centroid, (a_placed[0], a_placed[1] + 1.0))
        drawn = [chain(a, b)]
        polylines = [chain(a_placed, apply(pose, b))]
        assert math.dist(*polylines[0]) > MIN_TRACK_LENGTH

        placements, (placed,) = place(
            [
                body(first, [a], BodyResult(0.0, (0.001, 0.0)), [ChainEnd(0, False)]),
                body(second, [b, (b[0], b[1] + 2.0)], pose, [ChainEnd(0, True)]),
            ],
            polylines,
            drawn,
        )

        start, end = (mm(nm((float(p[0]), float(p[1])))) for p in placed)
        assert math.dist(start, end) >= MIN_TRACK_LENGTH
        assert start == mm(placements[0].point(nm(a)))
        assert end == mm(placements[1].point(nm(b)))
        assert placements[1].rotation == 0

    def test_a_chain_both_of_whose_ends_one_body_carries_is_left_as_carried(
        self,
    ) -> None:
        fp = footprint((5.0, 1.0))
        pose = about(12.34, (5.0, 1.0), (5.3, 0.4))
        drawn = [chain(LEFT, (5.0, 0.0), RIGHT)]
        polylines = [chain(apply(pose, LEFT), (5.0, 0.0), apply(pose, RIGHT))]
        ends = [ChainEnd(0, False), ChainEnd(0, True)]

        (placed,), (moved,) = place(
            [body(fp, [LEFT, RIGHT], pose, ends)], polylines, drawn
        )

        assert (float(moved[0][0]), float(moved[0][1])) == mm(placed.point(nm(LEFT)))
        assert (float(moved[-1][0]), float(moved[-1][1])) == mm(placed.point(nm(RIGHT)))
