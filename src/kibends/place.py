"""Where each moved footprint goes: the pose a run commits for it
(`Placement`), from the optimizer's (`results.BodyResult`), and the chain
ends it carries on that pose (`place`). It makes no KiCad call.

The optimizer rotates a body by any angle; the committed rotation is that angle
snapped to `STEPS_PER_DEGREE`. The rotation is snapped, not the angle KiCad
gives, so a footprint drawn on the 0.1° grid stays on it, one drawn off it
keeps its offset, and a held rotation, exactly 0, leaves its angle as drawn.
The snapped rotation is taken about the centroid of the body's copper, and the
translation chosen so that the centroid lands where the optimizer put it:
the snap then moves each point of the copper by no more than the snapped
angle at that point's distance from the centroid, however far the
footprint's origin lies from its copper. The committed position is the
origin's image, on KiCad's 1 nm grid.

Every child of the footprint rotates about that position as kipy rotates a
footprint's children (`Placement.point`: `kipy.geometry.Vector2.rotate`,
which truncates toward zero), so a chain end on a pad's anchor takes the
anchor as the commit writes it; an end at a connection point off the
anchor takes the point's image rounded to the grid.

Then a chain between two carriers is kept a track's length, as the
optimizer keeps it (`optimize._Problem.carrier_shift`): the later carrier,
a body after every via, moves its end of a chain shorter than
MIN_TRACK_LENGTH away from the other end, toward where it was drawn,
through the body's translation. The snapped ends lie on the grid and the
other end may not, so the end goes to twice MIN_TRACK_LENGTH from the
other, which leaves MIN_TRACK_LENGTH once both are on the grid. Only then
is the pose judged: one that is the drawn pose, to the nanometre and the
step, leaves the footprint unmoved and its carried ends on their drawn
points exactly.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from kipy.geometry import Angle, Vector2, normalize_angle_radians
from shapely import affinity
from shapely.geometry.base import BaseGeometry

from kibends.chain import NM_PER_MM, NmPoint, Point2
from kibends.energy import FloatArray
from kibends.optimize import MIN_TRACK_LENGTH
from kibends.results import BodyResult
from kibends.snapshot import Footprint
from kibends.vias import ChainEnd

STEPS_PER_DEGREE = 10
"""The committed rotation is a whole number of these steps: 0.1°."""


@dataclass(frozen=True)
class Placement:
    """Where a run leaves a moving footprint: its origin and its rotation."""

    footprint: Footprint
    position: NmPoint
    """Its origin, nm."""
    rotation: float
    """Degrees, counterclockwise as KiCad gives angles, a multiple of
    1 / STEPS_PER_DEGREE; 0 where it keeps its angle."""

    @property
    def moved(self) -> bool:
        return self.position != self.footprint.position or self.rotation != 0

    @property
    def angle(self) -> float:
        """Its orientation, degrees as KiCad gives it, in (-180, 180] as
        kipy's setter normalises it."""
        return (
            Angle.from_degrees(self.footprint.angle + self.rotation)
            .normalize180()
            .degrees
        )

    def point(self, drawn: NmPoint) -> NmPoint:
        """Where a child of the footprint at `drawn` goes, nm: moved with
        its origin, then rotated about it, as kipy's position and
        orientation setters move it."""
        (x, y), (ox, oy) = drawn, self.footprint.position
        px, py = self.position
        rotated = Vector2.from_xy(x - ox + px, y - oy + py).rotate(
            Angle.from_degrees(self.rotation), Vector2.from_xy(px, py)
        )
        return rotated.x, rotated.y

    def image(self, drawn: Point2) -> Point2:
        """Where a point at `drawn` goes, mm, unrounded."""
        ox, oy = _mm(self.footprint.position)
        px, py = _mm(self.position)
        dx, dy = _rotated(drawn[0] - ox, drawn[1] - oy, self.rotation)
        return px + dx, py + dy

    def geometry(self, drawn: BaseGeometry) -> BaseGeometry:
        """`drawn`, mm, where the footprint takes it (`image`)."""
        a = normalize_angle_radians(math.radians(self.rotation))
        c, s = math.cos(a), math.sin(a)
        ox, oy = _mm(self.footprint.position)
        px, py = _mm(self.position)
        return affinity.affine_transform(
            drawn, [c, s, -s, c, px - c * ox - s * oy, py + s * ox - c * oy]
        )


class Body(NamedTuple):
    """A moving footprint as placing takes it."""

    footprint: Footprint
    copper: BaseGeometry
    """Its copper, whose centroid the snapped rotation is about, mm."""
    anchors: frozenset[NmPoint]
    """Its pads' anchors, nm."""
    ends: tuple[ChainEnd, ...]
    """The chain ends it carries, of the chains given to `place`."""
    pose: BodyResult
    """The optimizer's."""


def place(
    bodies: Sequence[Body],
    polylines: Sequence[FloatArray],
    drawn: Sequence[FloatArray],
) -> tuple[list[Placement], list[FloatArray]]:
    """Each of `bodies` placed, and `polylines`, the chains as the optimizer
    leaves them, with the ends each carries on its placement, the
    shortest kept a track's length; `drawn` are the chains as drawn. The
    bodies are placed in order, each after every via and every body before
    it, as the optimizer orders its carriers."""
    placed = [np.array(p, dtype=float) for p in polylines]
    carriers = {
        (e.chain, e.last): b for b, body in enumerate(bodies) for e in body.ends
    }
    placements: list[Placement] = []
    for b, body in enumerate(bodies):
        placement = _snapped(body)
        _carry(placement, body, placed, drawn)
        shift = _lengthening(b, body, placed, drawn, carriers)
        if shift is not None:
            x, y = placement.position
            placement = replace(placement, position=(x + shift[0], y + shift[1]))
        _carry(placement, body, placed, drawn)
        placements.append(placement)
    return placements, placed


def _snapped(body: Body) -> Placement:
    """`body`'s placement with its rotation snapped about its copper's
    centroid, before any chain is lengthened."""
    fp = body.footprint
    clockwise = math.degrees(body.pose.angle)
    # Adding 0.0 turns the -0.0 of a rotation that snaps to none into 0.0.
    rotation = -round(clockwise * STEPS_PER_DEGREE) / STEPS_PER_DEGREE + 0.0
    centroid = body.copper.centroid
    (cx, cy), *_ = body.pose.apply(np.array([[centroid.x, centroid.y]]))
    ox, oy = _mm(fp.position)
    dx, dy = _rotated(ox - centroid.x, oy - centroid.y, rotation)
    return Placement(fp, _nm((float(cx) + dx, float(cy) + dy)), rotation)


def _carry(
    placement: Placement,
    body: Body,
    placed: Sequence[FloatArray],
    drawn: Sequence[FloatArray],
) -> None:
    """Put each end `body` carries where `placement` takes it in `placed`:
    on its drawn point where the footprint does not move, else on the
    committed anchor where it was drawn on one, else on the image of its
    drawn point on the grid."""
    for end in body.ends:
        k = -1 if end.last else 0
        x, y = (float(v) for v in drawn[end.chain][k])
        if not placement.moved:
            placed[end.chain][k] = (x, y)
            continue
        at = _nm((x, y))
        if at in body.anchors:
            placed[end.chain][k] = _mm(placement.point(at))
        else:
            placed[end.chain][k] = _mm(_nm(placement.image((x, y))))


def _lengthening(
    b: int,
    body: Body,
    placed: Sequence[FloatArray],
    drawn: Sequence[FloatArray],
    carriers: Mapping[tuple[int, bool], int],
) -> NmPoint | None:
    """How far body b's translation moves, nm, so that the first chain it
    carries that is shorter than MIN_TRACK_LENGTH in `placed` is not,
    toward where its end was drawn (`optimize._Problem.carrier_shift`);
    None where none is, or the other end's carrier comes later or is b."""
    for end in body.ends:
        other_carrier = carriers.get((end.chain, not end.last))
        if other_carrier is not None and other_carrier >= b:
            continue
        points = placed[end.chain]
        if float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) >= (
            MIN_TRACK_LENGTH
        ):
            continue
        k, other = (-1, points[0]) if end.last else (0, points[-1])
        toward: FloatArray = drawn[end.chain][k] - other
        if not toward.any():
            toward = points[k] - other
        if not toward.any():
            continue
        unit = toward / float(np.linalg.norm(toward))
        target = other + 2 * MIN_TRACK_LENGTH * unit
        return _nm((float(target[0] - points[k][0]), float(target[1] - points[k][1])))
    return None


def _rotated(dx: float, dy: float, rotation: float) -> Point2:
    """(dx, dy) rotated by `rotation` degrees counterclockwise as KiCad shows the
    board, by kipy's formula (`kipy.geometry.Vector2.rotate`), unrounded."""
    a = normalize_angle_radians(math.radians(rotation))
    s, c = math.sin(a), math.cos(a)
    return dy * s + dx * c, dy * c - dx * s


def _nm(p: Point2) -> NmPoint:
    return round(p[0] * NM_PER_MM), round(p[1] * NM_PER_MM)


def _mm(p: NmPoint) -> Point2:
    return p[0] / NM_PER_MM, p[1] / NM_PER_MM
