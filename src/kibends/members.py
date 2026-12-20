"""The members of a problem as the Rust energy takes them; what they see of
each other and their summed energy are Rust's (`kibends._core.Members`;
their design is in `kibends_core::members` and `kibends_core::seen`).

A `Member` is a chain, a coupled section as its centreline, or a rigid
outline of a moving footprint's copper or courtyard (`RigidOutline`),
a courtyard's on its courtyard layer (`optimize.courtyard_outline`), a
pad's on its pad layer too (`optimize.pad_outline`), or of one of its
holes, the hole's wall on a copper layer (`Wall`). The
others see a chain as itself and a section as its two tracks (`shown`),
laid one after another, then each via's centre twice. `core_members`
reads the members once into the Rust `Members`, which gives what each
member sees of the others (`seen_parts`) and their summed energy
(`members_energy`).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from shapely.geometry.base import BaseGeometry

from kibends import _core
from kibends.chain import Point2
from kibends.energy import BoolArray, EnergyParams, FloatArray, ObstacleField
from kibends.neighbours import ChainInput
from kibends.obstacles import core_field
from kibends.pair_blocks import PairBlock
from kibends.pairs import diff_pair_nets
from kibends.seen import Seen
from kibends.vias import StaticPad


@dataclass(frozen=True, eq=False)
class Wall:
    """What makes a rigid outline the wall of a hole its body carries on
    one copper layer, a ring of no width around the hole
    (`kibends_core::members::Wall`), which keeps a via's hole's rules alone
    (`obstacles.build_wall_obstacles`): the hole clearance, its outline's
    clearance, from copper of every net but its own where it is `plated`,
    and hole-to-hole from every other hole on the one layer that counts
    them."""

    plated: bool
    ends: tuple[Point2, Point2]
    """The ends of the segment its hole is `drill` wide around
    (`snapshot.Pad.hole_ends`), by which the start check measures it."""
    drill: float
    hole_to_hole: float | None
    """On the one layer where its hole counts the other holes; None on the
    others."""
    stops: ObstacleField | None = None
    """What only stops it, there: its net's plated holes standing still
    (`obstacles.build_wall_stops`)."""
    pair: StaticPad | None = None
    """Where its pad takes part in the pairwise via term
    (`via_pairs.ViaPairs`), on the one layer that counts holes, the pad as
    the term takes it, as drawn: the wall carries it there."""


@dataclass(frozen=True, eq=False)
class RigidOutline(ChainInput):
    """One ring of a footprint's copper that a body carries whole
    (`kibends_core::members::Rigid`): a closed polyline of no width, every
    vertex pinned but moved by its body's pose. It is no track, so it
    ignores only its own net's copper, and keeps `pair`'s gap from the
    other net of its diff pair instead (`viewer_of`)."""

    body: int = 0
    """The body that carries it, by its index among the run's bodies."""
    pair: tuple[str, float] | None = None
    """The other net of its diff pair and the gap it keeps from that net's
    copper; None where it keeps the netclass clearance."""
    copper: BaseGeometry | None = None
    """The polygons of its outline, which its rings bound with the others
    of its body's copper of its net on its layer: what the start check
    measures a point the outline holds against (`inside`)."""
    stops: ObstacleField | None = None
    """What only stops it, without repelling it (`optimize.Outline.stops`)."""
    own_net: ObstacleField | None = None
    """The rings of its net's vias standing still that its pad may not
    newly cover, nor cover deeper, a stop hinge holding it apart
    (`optimize.Outline.own_net`); None with Allow via in pad, or for no
    pad's."""
    pad: int | None = None
    """The pad whose copper it rings, by a number its pad's other rings
    share and no other pad's, which a via of its net may not overlap
    (`optimize.Outline.pad`); None for a copper shape's or text's."""
    falloff_range: float | None = None
    """The range its repulsion falls off over, mm, None for the run's
    (`optimize.Outline.falloff_range`)."""
    wall: Wall | None = None
    """For the wall of a hole, its rule; None for copper or a courtyard."""
    hole: int | None = None
    """For the wall of a hole, the hole's number among the run's, which its
    walls on the other layers share (`optimize.rigid_outlines`)."""


Member = ChainInput | PairBlock
"""What a problem optimises: a chain, a coupled section as its
centreline, or a rigid outline (`RigidOutline`), a chain of its own
kind."""


def shown(member: Member, points: FloatArray) -> list[tuple[ChainInput, FloatArray]]:
    """What the others see of a member at `points`: a chain itself, a
    section its two tracks."""
    if isinstance(member, PairBlock):
        return list(zip(member.tracks, member.offset(points), strict=True))
    return [(member, points)]


def body_of(member: Member) -> ChainInput:
    """The chain a member's own energy and pins are those of."""
    return member.chain if isinstance(member, PairBlock) else member


def viewer_of(member: Member) -> tuple[ChainInput, frozenset[str]]:
    """The chain a member keeps clear of the others as, and the nets whose
    tracks it ignores, as `kibends_core::members` takes them: a
    chain's own and the other net of its diff pair, a section's two, a
    rigid outline's own only."""
    if isinstance(member, PairBlock):
        return member.facing, member.nets
    if isinstance(member, RigidOutline):
        return member, frozenset({member.centreline.net})
    return member, diff_pair_nets(member.centreline.net)


def _trace(chain: ChainInput) -> tuple[str, float, float]:
    line = chain.centreline
    return line.net, line.width, line.clearance


def core_member(member: Member, *, hinged: bool = True) -> _core.Member:
    """`member` as the Rust energy takes it: what it keeps clear of the
    others as and the nets it ignores (`viewer_of`), the tracks it shows
    (`shown`), its body's field and width (`body_of`), and a
    section's offset, its bend-radius limit and spacing, which set its fold
    length, and, `hinged`, its bend-radius hinge; the width it weighs as
    (`ChainCentreline.weighs_as`); a rigid outline's body and pair gap,
    what only stops it, its net's vias it may not cover, its repulsion's
    range and, for a hole's wall, its rule."""
    own, ignored = viewer_of(member)
    body = body_of(member)
    section: _core.PairOffset | None = None
    limit: float | None = None
    spacing: float | None = None
    tracks = [body]
    if isinstance(member, PairBlock):
        section = member.core
        limit = member.limit
        spacing = member.spacing
        tracks = list(member.tracks)
    return _core.Member(
        own.layer,
        _trace(own),
        sorted(ignored),
        [_trace(track) for track in tracks],
        core_field(body.field),
        body.centreline.width,
        section,
        limit,
        spacing,
        hinged,
        body.centreline.weighs_as,
        member.body if isinstance(member, RigidOutline) else None,
        member.pair if isinstance(member, RigidOutline) else None,
        _core_of(member.stops if isinstance(member, RigidOutline) else None),
        _core_of(member.own_net if isinstance(member, RigidOutline) else None),
        member.pad if isinstance(member, RigidOutline) else None,
        member.falloff_range if isinstance(member, RigidOutline) else None,
        _wall_of(member),
    )


def _wall_of(member: Member) -> tuple[bool, float | None] | None:
    """A wall's rule as the Rust energy takes it, else None."""
    if not isinstance(member, RigidOutline) or member.wall is None:
        return None
    return member.wall.plated, member.wall.hole_to_hole


def _core_of(field: ObstacleField | None) -> _core.Field | None:
    """A rigid outline's field as the Rust energy takes it, else None."""
    return None if field is None else core_field(field)


def core_members(members: Sequence[Member]) -> _core.Members:
    """`members` as the Rust energy takes them (`core_member`)."""
    return _core.Members([core_member(member) for member in members])


def _points(polylines: Sequence[FloatArray]) -> list[FloatArray]:
    return [np.asarray(points, dtype=float).reshape(-1, 2) for points in polylines]


def positions_array(positions: Sequence[FloatArray]) -> FloatArray:
    """The vias' centres as one (n, 2) array."""
    return np.array(positions, dtype=float).reshape(-1, 2)


def seen_parts(
    chains: Sequence[Member],
    polylines: Sequence[FloatArray],
    rings: Sequence[Mapping[int, float]] = (),
) -> Seen:
    """For each chain or section at its polyline, the others on its layer at
    theirs as `kibends_core::members` shows them to it. A section sees
    as its centreline of the diff pair's outer extent, and is seen as its two
    tracks. Each via of `rings` is seen by the members it names, inflated
    by the distance it gives."""
    return core_members(chains).seen(_points(polylines), [dict(r) for r in rings])


def members_energy(
    members: Sequence[Member],
    polylines: Sequence[FloatArray],
    masks: Sequence[BoolArray],
    params: EnergyParams,
    seen: Seen,
    positions: Sequence[FloatArray],
) -> tuple[float, list[FloatArray], FloatArray]:
    """The summed energy of chains and sections on any layers, each in its
    static field plus what it sees of the others on its own layer at
    `polylines` as `seen` shows them, with vias at `positions` among them,
    a section with its bend-radius hinge; its gradient at every vertex of
    every chain and centreline, with the rows of `masks` zeroed; and the
    gradient at each via's centre. A section's short-edge barrier starts at
    its fold length; a chain has none. Raises ValueError if it is not finite
    (`kibends_core::members::Members::energy`)."""
    return core_members(members).energy(
        _points(polylines),
        [np.asarray(mask, dtype=bool) for mask in masks],
        params,
        seen,
        positions_array(positions),
    )
