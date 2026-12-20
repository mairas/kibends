"""Order a selection of track segments into chains with pinned vertices.

A chain is one connected piece of one layer, net and width
(`split_chains`). Same-net copper holds it where it touches: unselected
tracks and copper shapes pin it, and a pad or a via that stays pins only
a vertex on its anchor, the pad's position or the via's centre, or on a
point where selected copper connects to it off the anchor
(`AnchoredCopper`). Where three or more selected tracks of one net end, or
tracks of more than one width (`_width_change`), the selection splits into
chains that end there, loose unless copper pins them; an end that reaches
into another selected track may join it there (`_join_mid_track_ends`,
`_may_join`). An end stays where copper that pins reaches it
(`_join_point`), and on the centre of a via that may move, which carries
it (`Cuts.carried`), so an end on a via's centre stays there whether the
via moves or stays. The copper that pins can still change where chains
end: it keeps other ends from joining, and a closed loop is cut where it
pins (`_cut_loop`), so the chain ends a via carries are known only from
an extraction given all of it (`run._read`).

A closed loop is cut where its net touches it, into a chain whose two ends
share the cut: at the junction it hangs off, else at a point other copper
pins, else at its first vertex, which is then pinned (`_cut_loop`).
Zero-length tracks that touch no selected track of their width form no
chain; the run leaves them on the board as unselected copper. A track
shorter than `JUNCTION_TOLERANCE_NM` counts as zero-length, its ends
merged into one point (`_short_tracks_merged`), so it adds no vertex to a
chain, which still replaces it.

Where selected chains of one net overlap or cross away from their ends,
nothing pins either: copper of one net does not interact, so a run may move
them apart even where that overlap was their only connection. A stub drawn
past the track it crosses, its end beyond that track's copper, is not
joined and may come off it without a warning; docs/selection.md tells users to
end stubs on the track or check the ratsnest.

A route through a via is one chain per layer. A selected track whose
centreline passes the anchor of a via or a pad of its net, as KiCad leaves
a via dragged onto it, is split there into tracks that end on the anchor
(`_anchor_cuts`), so that its chain has a vertex there. Selected copper
that overlaps a via's ring or a pad off its anchor reaches the anchor
through a stub (`_stubs`): a straight track to the anchor, as wide as the
copper there allows, so that the copper does not change. Its foot is the
one that gives the widest stub of those tried on the tracks (`_feet`):
the point nearest the anchor and, for a pad, the middle of each stretch
of a centreline inside it and each track end inside it. Against a via's
ring the width has a closed form (`stub_width`); against a pad, of any
shape, it is measured on the pad's copper (`widest_stub`). Weighed by
width, a stub weighs as the track it hangs off (`Chain.weighs_as`), whose
current it carries. A stub foot inside a track splits it, and becomes a
junction. Where none of the feet gives a stub, as where a custom pad's
anchor lies outside its copper, an L-shaped pad turns away from the track
or the stub would have no width, the copper connects to the pad or the
via that stays at one point instead, its connection point: the foot
nearest the anchor whose copper reaches the item's (`_connection`). The
track is split there, and its chains end there, pinned. Copper that other
selected copper, held tracks and stubs to any pad or via included,
already joins to the anchor or to a connection point gets none
(`_parts_reaching`). A via that may move gets none, since it owns only
the chain ends on its centre (`vias`); a track that touches it so keeps
it from moving, unless the selection joins the track to it otherwise,
and the extraction that holds it fixed gives the point. A vertex on a
pad's anchor outside its copper, whose copper there misses the pad, connects
nothing, so it is neither split there nor pinned. Anchors, stub feet,
connection points and the points where stubs of the selection join a
track are all found on the tracks as drawn, and each track is split once
at all of them; a point within `JUNCTION_TOLERANCE_NM` of an earlier one
on the same track is that one.
Selected copper so connects to every via or pad it touches through a
chain vertex on its anchor, which KiCad's drag of the via or the footprint
carries, or a chain end on a connection point.

A selected via that may move cuts the chains with a vertex on its centre
into chains that end there, pinned, and an end on its centre joins no
track. Neither its copper nor the chain ends it carries (`Cuts.carried`)
pin, so that they do not tether the chains it carries. A pad that moves
with its footprint (`Cuts.pads`) is a stub and connection-point target,
and keeps the ends its copper reaches from joining a track, as a pad
that stays does, so that its stubs and connection points are those of a
pad that stays; it cuts the chains with a vertex on its anchor or a
connection point, whose copper there reaches its copper, into chains that
end there, pinned, and its footprint carries those ends
(`Chain.pad_ends`). Like a moving via's, neither its copper nor those
ends pin. A pad or a via
that stays pins a vertex on its anchor or a connection point, where the
vertex's copper reaches the item's, and holds no chain whose selected
copper, stubs included, reaches one of them otherwise: they are connected
to it through that copper. A chain end on an anchor or a connection point
whose copper reaches the pad's or the via's, a stub's end included, is
part of that copper: it holds no chain of the selected copper it ends,
and pins any other where it touches (`_CopperIndex`). A chain end off
them inside a via's ring or a pad whose anchor or connection point its
own selected copper reaches, and whose copper nothing else but pads and
vias reaches, is loose, like a junction's end (`_inside_reached_copper`,
`Chain.loose_inside`): it pins no other chain, and is pinned only by other
copper, so that a dead end there shrinks into the via or the pad. `vias`
decides which ends each via owns, those on its centre, and which vias
move, and `run` extracts the chains again with the fixed ones whole.

Units: segment endpoints and widths are integer nanometres, as KiCad stores
them, so that endpoint matching and deduplication are exact. Same-net copper
is shapely geometry in millimetres. The resulting chain is in millimetre
floats. Every coordinate is in KiCad's board frame, with y pointing down.
"""

import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from itertools import accumulate, combinations, pairwise
from typing import TYPE_CHECKING, NamedTuple

import shapely
from loguru import logger
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from kibends.coords import UserFrame

if TYPE_CHECKING:
    # snapshot imports this module.
    from kibends.snapshot import Disc, Via

Point2 = tuple[float, float]
NmPoint = tuple[int, int]

NM_PER_MM = 1_000_000
# Below KiCad's 1 nm resolution, so two distinct chain vertices never merge.
PIN_MERGE_TOLERANCE_MM = 0.5 / NM_PER_MM
# Far below any real geometry, yet above the rounding of a point placed on a
# diagonal segment, or of a corner KiCad rounds into a track of its own.
JUNCTION_TOLERANCE_NM = 10
MAX_CHAIN_DEGREE = 2
# Widens the float candidate search so a point exactly at the tolerance still
# reaches the exact integer test.
CANDIDATE_MARGIN_NM = 1
CANDIDATE_MARGIN_MM = CANDIDATE_MARGIN_NM / NM_PER_MM
# Marks copper that belongs to no selected piece.
NO_PIECE = -1


class ChainError(ValueError):
    """The selection holds no track that can be modified."""


@dataclass(frozen=True)
class Segment:
    """One selected straight track segment, in integer nanometres."""

    id: str
    start: NmPoint
    end: NmPoint
    width: int
    layer: str
    net: str
    locked: bool = False
    held: bool = False
    """It came from a selected group, and stays as drawn (`Chain.held`)."""
    weighs_as: int | None = None
    """A stub's width to weigh by: that of the track it hangs off, nm
    (`_stubs`). None for its own."""


Adjacency = dict[NmPoint, list[Segment]]


class SameNetTrack(NamedTuple):
    """A same-net track that is not part of the chain, or the end of a
    selected one, a point; `width` in mm."""

    centreline: LineString | Point
    width: float


@dataclass(frozen=True, eq=False)
class AnchoredCopper:
    """A pad, or a via that stays, of copper `shape`, anchored at `anchor`,
    mm: a pad's position, a via's centre.

    Selected copper connects to it at its anchor or, where no stub reaches
    the anchor, at a connection point (`_stubs`). A chain with a vertex on
    either, whose copper there reaches the item's, is pinned there, since
    KiCad's drag of the footprint or the via carries only the track ends
    on the anchor, and kibends keeps the connection point. A chain whose
    selected copper reaches one of them through other selected tracks, a
    stub included (`split_chains`), is connected to it through them, so
    it does not hold the chain, nor does a chain end of that selected
    copper on the point, which is part of the item. Any other chain it
    touches it pins where it touches, as other copper does. `anchor` is
    converted from integer nanometres as the chain's vertices are, so
    float equality is nanometre equality."""

    shape: BaseGeometry
    anchor: Point2
    pad: bool = False
    """It is a pad, which selected copper overlapping it off its anchor
    reaches through a stub or connects to at a connection point (`_stubs`).
    A via's stubs and points come from `split_chains`'s `vias`, among which
    are the vias that move."""


SameNetCopper = BaseGeometry | SameNetTrack | AnchoredCopper


class Cuts(NamedTuple):
    """The items that move and cut the chains of one layer and net
    (`split_chains`): vias, and pads moving with their footprints."""

    rings: Collection[Disc]
    """The vias' copper, mm: a chain with a vertex on one's centre ends
    there."""
    carried: Callable[[Point2], bool]
    """Whether one of the vias carries the chain end at a point, mm: such an
    end pins no other chain."""
    pads: Collection[AnchoredCopper] = ()
    """The pads' copper and anchors, which `same_net_copper` leaves out: a
    stub and connection-point target as a pad that stays is, which pins
    nothing. A chain with a vertex on one's anchor or on one of its
    connection points, whose copper there reaches the pad's, ends there,
    and its footprint carries that end (`Chain.pad_ends`), which pins no
    other chain."""


def _carries_none(_end: Point2) -> bool:
    return False


TrackSplits = dict[frozenset[NmPoint], set[NmPoint]]
"""By track, given by its two ends, the points inside it that split it."""

EMPTY: BaseGeometry = Polygon()
# Segments per quarter circle of a track's end cap when a stub's width is
# measured against the track's copper (`widest_stub`): the drawn cap lies
# inside the true one by under a quarter nanometre on tracks up to 6.8 mm
# wide, so the stub, rounded to the nanometre, is as wide as the copper
# allows, and never wider.
CAP_QUAD_SEGS = 2048


@dataclass(frozen=True)
class _Target:
    """Copper of one layer and net anchored at `anchor`, nm, that selected
    copper overlapping it off the anchor reaches through a stub (`_stubs`):
    the widest ring of the vias centred there, of `radius`, 0 for none, and
    the copper of the pads anchored there, `pads`, empty for none."""

    anchor: NmPoint
    radius: float = 0.0
    pads: BaseGeometry = EMPTY

    @cached_property
    def reach(self) -> float:
        """How far from the anchor its copper reaches, nm."""
        if self.pads.is_empty:
            return self.radius
        return max(self.radius, Point(self.anchor).hausdorff_distance(self.pads))

    def reached_by(self, s: Segment) -> bool:
        """Whether `s`'s copper overlaps its copper."""
        centreline = LineString([s.start, s.end])
        return (
            self.radius > 0
            and centreline.distance(Point(self.anchor)) <= s.width / 2 + self.radius
        ) or (not self.pads.is_empty and centreline.distance(self.pads) <= s.width / 2)

    def holds(self, p: NmPoint) -> bool:
        """Whether `p` lies inside its copper."""
        return math.dist(p, self.anchor) <= self.radius or self.pads.covers(Point(p))

    def joins(self, p: NmPoint, half_width: float) -> bool:
        """Whether copper of `half_width`, nm, on `p` reaches its copper,
        which on the anchor of a pad anchored outside it may not."""
        return (
            self.radius > 0 and math.dist(p, self.anchor) <= self.radius + half_width
        ) or (not self.pads.is_empty and self.pads.distance(Point(p)) <= half_width)


Targets = dict[NmPoint, _Target]
"""The stub targets of one layer and net, by anchor (`_targets`)."""


NO_CUTS = Cuts((), _carries_none)


@dataclass(frozen=True)
class Chain:
    """An ordered polyline in mm that replaces the segments in `segment_ids`.

    `pinned[i]` tells whether `points[i]` must stay where it is: the two
    endpoints and every point where same-net copper touches the chain; a
    cut loop's two ends are one point.
    `segment_ids` includes duplicate and zero-length segments, which the
    chain also replaces. A track split where another ends inside it, or at
    a via's centre or a pad's anchor (`_anchor_cuts`), or at a connection
    point (`_stubs`), is in the `segment_ids` of every chain that has a
    part of it (`shared_track_groups`).
    """

    points: tuple[Point2, ...]
    pinned: tuple[bool, ...]
    width: float
    layer: str
    net: str
    segment_ids: tuple[str, ...]
    held: bool = False
    """Its segments are held (`Segment.held`): it stays as drawn, every
    vertex pinned."""
    loose_inside: tuple[Point2, ...] = ()
    """Its ends that are loose inside a via's ring or a pad
    (`_inside_reached_copper`): each may move on its own, though no other
    chain shares it."""
    weighs_as: float | None = None
    """The width in mm it weighs as when tracks are weighed by width, where
    that is not `width`: a stub's to a via's centre or a pad's anchor is as
    wide as the copper allows, but carries the current of the track it
    hangs off, so it weighs as the widest such track among its segments.
    None for `width`."""
    pad_ends: tuple[Point2, ...] = ()
    """Its ends on the anchor or a connection point of a pad that moves
    (`Cuts.pads`), whose copper its copper there reaches: the pad's
    footprint carries them."""


def split_locked(
    segments: Sequence[Segment],
) -> tuple[list[Segment], list[Segment]]:
    """Unlocked and locked segments, warning about the locked ones."""
    locked = [s for s in segments if s.locked]
    if locked:
        logger.warning(
            "Leaving locked segments untouched: {}",
            ", ".join(dict.fromkeys(s.id for s in locked)),
        )
    return [s for s in segments if not s.locked], locked


def _targets(
    vias: Iterable[Via], layer: str, copper: Iterable[SameNetCopper]
) -> Targets:
    """The stub targets on `layer` of `vias` and of the pads among `copper`,
    of one net, by anchor: of vias stacked on one centre the widest ring,
    and the pads anchored on one point together."""
    rings: dict[NmPoint, float] = {}
    for v in vias:
        if v.reaches(layer):
            centre = _nm(v.position)
            rings[centre] = max(rings.get(centre, 0.0), v.diameter / 2 * NM_PER_MM)
    pads: dict[NmPoint, list[BaseGeometry]] = defaultdict(list)
    for item in copper:
        if isinstance(item, AnchoredCopper) and item.pad:
            pads[_nm(item.anchor)].append(
                shapely.transform(item.shape, lambda c: c * NM_PER_MM)
            )
    return {
        anchor: _Target(
            anchor,
            rings.get(anchor, 0.0),
            shapely.union_all(pads[anchor]) if anchor in pads else EMPTY,
        )
        for anchor in sorted(rings.keys() | pads.keys())
    }


def _anchor_cuts(
    segments: Sequence[Segment], targets: Targets, *, reach: float
) -> TrackSplits:
    """By track of `segments`, of one layer and net, its two ends, the
    anchors of `targets`, the vias and pads of its net there, that its
    centreline as drawn passes within `reach`, nm, where its copper
    overlaps theirs, there too: a pad anchored outside its copper splits no
    track whose copper on the anchor misses the pad.

    KiCad snaps a via dragged onto a track to the track's centreline, on
    its nanometre grid, but leaves the track whole, so the track only
    passes the via; a track may pass a pad's anchor so too. Split there,
    its chain has a vertex on the anchor: a via that moves cuts the chain
    there and carries both ends (`Cuts`), and a via that stays or a pad
    pins the vertex (`AnchoredCopper`). The pieces end on the anchor in
    nanometres, so the copper moves by no more than `reach`. An anchor
    within `JUNCTION_TOLERANCE_NM` of an end cuts nothing, since the piece
    there would count as zero-length (`_short_tracks_merged`). An STR tree
    narrows the candidates; the distances are exact.
    """
    edges, _ = _unique_edges(segments)
    anchors = list(targets)
    cuts: TrackSplits = defaultdict(set)
    if not edges or not anchors:
        return cuts
    anchor_index, edge_index = shapely.STRtree(
        [LineString([s.start, s.end]) for s in edges]
    ).query(
        shapely.points(anchors),
        predicate="dwithin",
        distance=reach + CANDIDATE_MARGIN_NM,
    )
    limit = Fraction(reach) ** 2
    for i, j in zip(map(int, anchor_index), map(int, edge_index), strict=True):
        s, anchor = edges[j], anchors[i]
        target = targets[anchor]
        if (
            _passes(s, anchor, limit)
            and target.reached_by(s)
            and target.joins(anchor, s.width / 2)
        ):
            cuts[frozenset((s.start, s.end))].add(anchor)
    return cuts


def _passes(s: Segment, p: NmPoint, limit: Fraction) -> bool:
    """Whether `s`'s centreline passes `p` within the square root of
    `limit`, nm², between its ends and at least `JUNCTION_TOLERANCE_NM`
    from each."""
    distance_sq, at = _nearest_on(s, p)
    return (
        at is not None
        and distance_sq <= limit
        and all(_apart(p, q) for q in (s.start, s.end))
    )


def _apart(a: NmPoint, b: NmPoint) -> bool:
    """Whether `a` and `b` are at least `JUNCTION_TOLERANCE_NM` apart, so
    that a track between them has length (`_short_tracks_merged`)."""
    return _distance_sq(a, b) >= JUNCTION_TOLERANCE_NM**2


def _distance_sq(a: NmPoint, b: NmPoint) -> int:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def stub_width(
    track_width: float, via_diameter: float, offset: float, *, at_end: bool = False
) -> float:
    """The width of the widest stub from a track to a via's centre whose
    copper stays within the track's and the via's, in the unit given.

    The stub leaves the track's centreline where it is nearest the centre,
    `offset` away: beside the centre on a track that passes the via, or,
    `at_end`, at the track's end, past which the centre lies. With h the
    track's half width and r the via's radius: beside the centre, the
    track's copper there is a strip of half width h, so a stub of half
    width w keeps inside it up to h from the centreline and inside the ring
    beyond, which gives w = min(h, max(r, h - offset)) for a centre inside
    the strip and w = min(h, √(r² - (offset - h)²)) for one outside it. At
    an end, the track's copper there is a disc of radius h, and the stub
    is narrowest where that disc's circle crosses the ring's, at x from the
    end along the stub: w = √(h² - x²) there if the crossing lies between
    the end and the centre. Where the copper overlaps by a sliver, the stub
    is that thin.
    """
    h, r = track_width / 2, via_diameter / 2
    if not at_end:
        if offset <= h:
            return 2 * min(h, max(r, h - offset))
        return 2 * min(h, math.sqrt(max(r * r - (offset - h) ** 2, 0.0)))
    half = min(h, max(r, h - offset))
    if offset > 0:
        x = (offset * offset + h * h - r * r) / (2 * offset)
        if 0 <= x <= offset:
            half = min(half, math.sqrt(max(h * h - x * x, 0.0)))
    return 2 * half


def widest_stub(
    copper: BaseGeometry, foot: Point2, anchor: Point2, limit: float
) -> float:
    """The width of the widest stub from `foot` to `anchor` whose copper
    stays within `copper`, at most `limit`, in the unit given: 0 where its
    centreline leaves `copper`.

    A stub of half width w stays within `copper` when every point of its
    centreline lies at least w inside it, so its width is twice the
    distance from its centreline to the outline of `copper`. This holds for
    any shape of pad, round, rectangular, rounded, trapezoidal or custom,
    against its real outline."""
    centreline = LineString([foot, anchor])
    if not copper.covers(centreline):
        return 0.0
    return min(limit, 2 * centreline.distance(copper.boundary))


class _Stub(NamedTuple):
    """A stub to add, nm: from `foot` on `track`, as drawn, to the `anchor`
    of a via or a pad, `width` wide."""

    track: Segment
    foot: NmPoint
    anchor: NmPoint
    width: int


class _Foot(NamedTuple):
    """Where a stub to an anchor `distance_sq` away, nm², may leave
    `track`: `at`, inside the track if `beside`, else at an end; the point
    of the track nearest the anchor if `nearest`."""

    distance_sq: Fraction
    at: NmPoint
    track: Segment
    beside: bool
    nearest: bool = True


Connections = dict[NmPoint, set[NmPoint]]
"""By anchor of a target, the points off it where a group of selected
copper that no stub joins to it connects to it (`_stubs`)."""


def _stubs(
    segments: Sequence[Segment],
    targets: Targets,
    *,
    cuts: TrackSplits,
    joins: Mapping[NmPoint, _Reach],
    movable: Collection[NmPoint],
) -> tuple[list[_Stub], TrackSplits, Connections]:
    """The stubs from `segments`, of one layer and net and as drawn, to the
    anchors of `targets`, the vias and pads of their net there, and the
    connection points off the anchors, with `cuts`, the anchors on each
    track (`_anchor_cuts`), and the stubs' feet and the connection points
    inside a track added.

    The segments that are not held form groups: pieces connected end to
    end, together with the pieces whose ends move to join their tracks
    (`joins`, `_join_point`); an end that stays where it is, since fixed
    copper reaches it, connects its piece to no other group. A group whose
    copper overlaps a target's connects to it at one point, unless its
    part, held tracks and every stub included, reaches the anchor or a
    connection point of the target already (`_parts_reaching`). That is its
    vertex on the anchor where it has one whose copper reaches the
    target's, its tracks passing the anchor on their centreline included
    (`cuts`). Else it is the anchor, which a stub joins the group to: the
    widest of those from the feet `_feet` gives, then the one from the
    foot nearest the anchor, by the smaller point, then the wider track,
    then the smaller id, so that the order of `segments` does not matter.
    The stub is as wide as the copper allows (`_stub_width`): it adds no
    copper, so no clearance changes. It hangs off the track it leaves and
    shares its id. A stub of no width, shorter than
    `JUNCTION_TOLERANCE_NM` or whose copper on the anchor misses the
    target's is not made, nor is one where the group has a vertex on the
    anchor already. The connection point is then the foot whose copper
    reaches the target's nearest the anchor, then the smaller point
    (`_connection`), unless the anchor is the centre of a via that may
    move, `movable`, which owns only the chain ends on its centre. Since a
    stub may join parts, the connection points are found once every stub
    is, in the order of the anchors and groups. A foot
    within `JUNCTION_TOLERANCE_NM` of a cut on its track is that cut, so
    that each track is split once there.
    """
    edges, _ = _unique_edges([s for s in segments if not s.held])
    cut_at: TrackSplits = defaultdict(
        set, {track: set(at) for track, at in cuts.items()}
    )
    connections: Connections = defaultdict(set)
    if not edges or not targets:
        return [], cut_at, connections
    adjacency = _adjacency(edges, ())
    group_of = _groups(adjacency, joins)
    anchors = list(targets)
    anchor_index, edge_index = shapely.STRtree(
        [LineString([s.start, s.end]) for s in edges]
    ).query(
        shapely.points(anchors),
        predicate="dwithin",
        distance=max(s.width for s in edges) / 2
        + max(t.reach for t in targets.values())
        + CANDIDATE_MARGIN_NM,
    )
    near: dict[tuple[NmPoint, int], list[Segment]] = defaultdict(list)
    for i, j in zip(map(int, anchor_index), map(int, edge_index), strict=True):
        near[anchors[i], group_of[edges[j].start]].append(edges[j])
    stubs: list[_Stub] = []
    unjoined: list[tuple[NmPoint, list[Segment]]] = []
    for (anchor, _), tracks in sorted(near.items(), key=lambda item: item[0]):
        target = targets[anchor]
        on_anchor = [
            s
            for s in tracks
            if anchor in (s.start, s.end) or anchor in cut_at.get(_key(s), ())
        ]
        if any(target.joins(anchor, s.width / 2) for s in on_anchor):
            continue
        feet = [_snapped(f, cut_at) for s in tracks for f in _feet(s, target)]
        stub = None if on_anchor else _widest(feet, target, tracks, adjacency)
        if stub is not None:
            foot, width = stub
            if foot.beside:
                cut_at[_key(foot.track)].add(foot.at)
            stubs.append(_Stub(foot.track, foot.at, anchor, width))
        elif anchor not in movable:
            unjoined.append((anchor, tracks))
    part_of, reached = _parts_reaching(segments, targets, cut_at, joins, stubs)
    for anchor, tracks in unjoined:
        part = part_of[tracks[0].start]
        if part in reached[anchor]:
            continue
        target = targets[anchor]
        feet = [_snapped(f, cut_at) for s in tracks for f in _feet(s, target)]
        point = _connection(feet, target, tracks, cut_at)
        if point is None:
            continue
        if point.beside:
            cut_at[_key(point.track)].add(point.at)
        connections[anchor].add(point.at)
        reached[anchor].add(part)
    return stubs, cut_at, connections


def _parts_reaching(
    segments: Sequence[Segment],
    targets: Targets,
    cut_at: TrackSplits,
    joins: Mapping[NmPoint, _Reach],
    stubs: Iterable[_Stub],
) -> tuple[dict[NmPoint, int], dict[NmPoint, set[int]]]:
    """By point of `segments`, held ones included, its part: the pieces
    connected end to end, at the points that split their tracks, `cut_at`,
    by `joins` and by `stubs`, as `split_chains` connects them; and by
    anchor of `targets`, the parts that reach it, through a vertex on it
    whose copper reaches the target's or through a stub."""
    edges, _ = _unique_edges(segments)
    links = [
        *(replace(s, end=c) for s in edges for c in cut_at.get(_key(s), ())),
        *(replace(stub.track, end=stub.anchor) for stub in stubs),
    ]
    part_of = _groups(_adjacency([*edges, *links], ()), joins)
    reached: dict[NmPoint, set[int]] = defaultdict(set)
    for s in edges:
        for anchor in (s.start, s.end, *cut_at.get(_key(s), ())):
            if anchor in targets and targets[anchor].joins(anchor, s.width / 2):
                reached[anchor].add(part_of[s.start])
    for stub in stubs:
        reached[stub.anchor].add(part_of[stub.anchor])
    return part_of, reached


def _snapped(foot: _Foot, cut_at: TrackSplits) -> _Foot:
    """`foot`, moved onto a cut on its track within
    `JUNCTION_TOLERANCE_NM` of it if it lies inside the track, so that the
    track is split once there."""
    if not foot.beside:
        return foot
    return foot._replace(
        at=next(
            (
                c
                for c in sorted(cut_at.get(_key(foot.track), ()))
                if not _apart(c, foot.at)
            ),
            foot.at,
        )
    )


def _widest(
    feet: Sequence[_Foot],
    target: _Target,
    tracks: Sequence[Segment],
    adjacency: Adjacency,
) -> tuple[_Foot, int] | None:
    """The foot among `feet`, on `tracks`, of the widest stub to `target`'s
    anchor and that stub's width, nm, or None where none is made: no stub
    has width, every foot is within `JUNCTION_TOLERANCE_NM` of the anchor,
    or the stub's copper on the anchor misses the target's (`_stubs`)."""
    anchor = target.anchor
    copper = (
        None
        if target.pads.is_empty
        else shapely.union_all(
            [
                target.pads,
                *(
                    LineString([s.start, s.end]).buffer(
                        s.width / 2, quad_segs=CAP_QUAD_SEGS
                    )
                    for s in tracks
                ),
            ]
        )
    )
    widths = [
        (foot, round(_stub_width(foot, target, copper, adjacency)))
        for foot in feet
        if _apart(foot.at, anchor)
    ]
    if not widths:
        return None
    foot, width = min(
        widths,
        key=lambda fw: (
            -fw[1],
            fw[0].distance_sq,
            fw[0].at,
            -fw[0].track.width,
            fw[0].track.id,
        ),
    )
    if width < 1 or not target.joins(anchor, width / 2):
        return None
    return foot, width


def _connection(
    feet: Sequence[_Foot],
    target: _Target,
    tracks: Sequence[Segment],
    cut_at: TrackSplits,
) -> _Foot | None:
    """Where a group of `tracks` that no stub joins to `target` connects to
    it: of `feet`, the one whose copper reaches the target's nearest its
    anchor, then the smaller point; or, where none reaches, as where a
    track's copper only grazes a pad, of the points of the tracks'
    centrelines nearest the pads; None where none reaches either."""
    anchor = target.anchor
    reaching = [f for f in feet if target.joins(f.at, f.track.width / 2)]
    if not reaching and not target.pads.is_empty:
        grazing = [
            _snapped(_foot_at(s, _nearest_to(s, target.pads), anchor), cut_at)
            for s in tracks
            if target.reached_by(s)
        ]
        reaching = [f for f in grazing if target.joins(f.at, f.track.width / 2)]
    return min(reaching, key=lambda f: (f.distance_sq, f.at), default=None)


def _nearest_to(s: Segment, copper: BaseGeometry) -> NmPoint:
    """The point of `s`'s centreline nearest `copper`, on the nanometre
    grid."""
    at, _ = nearest_points(LineString([s.start, s.end]), copper)
    return round(at.x), round(at.y)


def _foot_at(s: Segment, q: NmPoint, anchor: NmPoint) -> _Foot:
    """A foot on `s` at `q`, or at the end of `s` within
    `JUNCTION_TOLERANCE_NM` of it, toward `anchor`."""
    end = next((e for e in (s.start, s.end) if not _apart(q, e)), None)
    at = q if end is None else end
    return _Foot(
        Fraction(_distance_sq(at, anchor)), at, s, beside=end is None, nearest=False
    )


def _stub_width(
    foot: _Foot,
    target: _Target,
    copper: BaseGeometry | None,
    adjacency: Adjacency,
) -> float:
    """The width, nm, of the widest stub from `foot` to `target`'s anchor
    whose copper stays within the copper there: the wider of what its via
    ring and its pads allow.

    Against a ring the width has a closed form (`stub_width`), from the
    point of the track nearest the centre. A foot beside the centre less
    than the track's half width from an end of its track that no track as
    wide goes straight on from is bounded by that end's cap too, since the
    copper there is no longer a strip. Against pads, of any shape, it is
    measured (`widest_stub`) on `copper`, the pads and the tracks of the
    group near them."""
    at, track, anchor = foot.at, foot.track, target.anchor
    width = 0.0
    if target.radius > 0 and foot.nearest:
        diameter = 2 * target.radius
        if foot.beside:
            width = stub_width(track.width, diameter, math.sqrt(foot.distance_sq))
            for end in (track.start, track.end):
                if math.dist(at, end) < track.width / 2 and not _goes_on(
                    track, end, adjacency
                ):
                    capped = stub_width(
                        track.width, diameter, math.dist(end, anchor), at_end=True
                    )
                    width = min(width, capped)
        else:
            width = stub_width(
                track.width, diameter, math.dist(at, anchor), at_end=True
            )
    if copper is not None:
        width = max(width, widest_stub(copper, at, anchor, track.width))
    return width


def _groups(
    adjacency: Adjacency, joins: Mapping[NmPoint, _Reach]
) -> dict[NmPoint, int]:
    """By point of `adjacency`, its group: the pieces connected end to end
    and by `joins`, an end joining a track of another piece."""
    pieces = _pieces(adjacency)
    piece_of = {p: k for k, piece in enumerate(pieces) for p in piece}
    group = list(range(len(pieces)))

    def root(k: int) -> int:
        while group[k] != k:
            k = group[k]
        return k

    for p, reach in joins.items():
        if p in piece_of and reach.track.start in piece_of:
            a, b = root(piece_of[p]), root(piece_of[reach.track.start])
            group[max(a, b)] = min(a, b)
    return {p: root(k) for p, k in piece_of.items()}


def _goes_on(s: Segment, end: NmPoint, adjacency: Adjacency) -> bool:
    """Whether a track at least as wide as `s` goes straight on from `s`'s
    `end`, so that `s`'s copper there is no end cap."""
    q = _other_end(s, end)
    ax, ay = q[0] - end[0], q[1] - end[1]
    for r in adjacency.get(end, ()):
        o = _other_end(r, end)
        bx, by = o[0] - end[0], o[1] - end[1]
        if r.width >= s.width and ax * by == ay * bx and ax * bx + ay * by < 0:
            return True
    return False


def _feet(s: Segment, target: _Target) -> list[_Foot]:
    """Where on `s`'s centreline a stub to `target`'s anchor may leave it,
    none if `s`'s copper does not overlap the target's: the point nearest
    the anchor, if it lies inside `s` at least `JUNCTION_TOLERANCE_NM` from
    each end, else the nearer end; and, for pads, the middle of each
    stretch of the centreline inside them and the ends of `s` inside them,
    since the line from the nearest point may leave a pad another stays
    in."""
    if not target.reached_by(s):
        return []
    anchor = target.anchor
    distance_sq, at = _nearest_on(s, anchor)
    if at is not None and _apart(at, s.start) and _apart(at, s.end):
        feet = [_Foot(distance_sq, at, s, beside=True)]
    else:
        end = min(s.start, s.end, key=lambda q: (_distance_sq(q, anchor), q))
        feet = [_Foot(Fraction(_distance_sq(end, anchor)), end, s, beside=False)]
    if target.pads.is_empty:
        return feet
    centreline = LineString([s.start, s.end])
    inside = [
        part.interpolate(0.5, normalized=True)
        for part in shapely.get_parts(centreline.intersection(target.pads))
        if isinstance(part, LineString) and part.length > 0
    ]
    points = [(round(q.x), round(q.y)) for q in inside]
    points += [q for q in (s.start, s.end) if target.pads.covers(Point(q))]
    for q in points:
        foot = _foot_at(s, q, anchor)
        if all(f.at != foot.at for f in feet):
            feet.append(foot)
    return feet


def _key(s: Segment) -> frozenset[NmPoint]:
    return frozenset((s.start, s.end))


def split_chains(
    kept: Sequence[Segment],
    locked: Sequence[Segment],
    same_net_copper: Callable[[str, str], Iterable[SameNetCopper]],
    *,
    frame: UserFrame,
    left_out: Callable[[str], None] = logger.debug,
    cuts: Callable[[str, str], Cuts] = lambda _layer, _net: NO_CUTS,
    vias: Iterable[Via] = (),
    via_tolerance: float = 0.0,
) -> list[Chain]:
    """Split the unlocked segments `kept` into chains, one per connected
    piece, or raise when none is left or has length; `split_locked` splits
    the selection into `kept` and `locked`.

    Selected segments are grouped by layer, net and width, and each group is
    split into connected pieces. A closed loop is cut where its net touches
    it, or else at its first vertex; zero-length segments that touch no
    other of their width form no chain, each given a line to `left_out`. A
    segment shorter than `JUNCTION_TOLERANCE_NM` is zero-length, its ends
    merged into one point (`_short_tracks_merged`). Two widths that overlap
    along a span stay a chain each, held where the end of one reaches the
    other. A point where three or more selected tracks of
    one net on one layer end, or tracks of more than one width that do not
    leave it the same way, is a junction: the
    pieces are split there into chains that end at it, loose, unless other
    copper pins any of them there, which pins them all. A stub whose end
    reaches the copper of another track inside it meets it at a junction:
    the other is split at the point of its centreline nearest the end, and
    the end moves there (`_join_mid_track_ends`), unless a via of `cuts`
    carries the end, which then stays on its centre. Each track is also
    split at the anchor of each of `vias` of its net that reaches its
    layer, and of each pad among the copper, that its centreline passes
    within `via_tolerance`, mm, so that its chain has a vertex there
    (`_anchor_cuts`), and each connected piece of the tracks that are not
    held gets a stub to the anchor of each of them whose copper its copper
    overlaps off the anchor, or, where none fits, is split at its
    connection point to the pad or to the via unless that may move, where
    its chains end (`_stubs`). The anchors, the stub feet, the connection
    points and the join points are measured on the tracks as drawn and applied together,
    each track split once at all of its cuts; a point within
    `JUNCTION_TOLERANCE_NM` of an earlier cut on its track is that cut.
    `same_net_copper(layer, net)` returns the copper of `net` on `layer`
    that pins its chains: copper shape outlines (polygons) and unselected
    tracks, a track touching a chain where its copper reaches the chain's
    copper, and pads and vias that stay as `AnchoredCopper`; zones must not
    be given, since they reflow after the edit and never pin. A via joining
    chains on two layers pins both, and a net's chain on one layer pins
    another where its end's copper reaches the other's, unless a via of
    `cuts` carries that end, the end is loose inside a via's ring or a
    pad (`_inside_reached_copper`), or the end lies on the anchor or a
    connection point of a target whose copper it reaches and the other's
    selected copper joins it to that point (`_CopperIndex`). Where they overlap or
    cross away from their ends, nothing pins either: copper of one net does
    not interact, and the run may move them apart. `cuts(layer, net)` gives
    the vias that may move or that move, and the pads that move (`Cuts`):
    the pieces are also split at each centre of the vias' copper that is a
    vertex, and at each anchor or connection point of the pads that is a
    vertex whose copper reaches the pad's, into chains that end there,
    pinned, as at any chain end, unless it is a junction, and the chain
    ends they carry pin no other chain. The pads are targets of stubs and
    connection points as the pads among the copper are, and keep the ends
    their copper reaches from joining a track, but pin nothing. Held segments
    (`Segment.held`) and the others are split apart in the same way, and a
    chain of held ones is held whole (`Chain.held`). The `locked` segments
    pin the chains they touch on their layer.

    Chains are ordered by net, then by layer, then by first point, then by
    width, then by their points; each starts at its end with the smaller
    (x, y). Messages give positions in `frame`.
    """
    if not kept:
        raise ChainError("selection has no tracks that can be modified")
    kept = _short_tracks_merged(kept)
    if all(s.start == s.end for s in kept):
        raise ChainError("selection has no tracks of non-zero length")

    vias_of = _group(vias, lambda v: v.net)
    via_reach = via_tolerance * NM_PER_MM
    chains: list[Chain] = []
    for (layer, net), given in _group(kept, lambda s: (s.layer, s.net)).items():
        fixed = _fixed_copper(same_net_copper(layer, net), locked, layer, net)
        cut = cuts(layer, net)
        # A moving pad keeps an end its copper reaches from joining a track,
        # as a pad that stays does, so that the stubs and connection points
        # are those of a pad that stays; it pins nothing.
        holding = [*fixed, *cut.pads]
        targets = _targets(vias_of.get(net, []), layer, holding)
        at_anchors = _anchor_cuts(given, targets, reach=via_reach)
        # An end a moving via carries is its connection to the via: it stays
        # on the centre, as fixed copper keeps one on a via that stays
        # (`_join_point`).
        joins = {
            p: best
            for p, best in _join_candidates(given).items()
            if not cut.carried(_mm(p))
        }
        widths = _end_widths(given)
        moving = {
            p: best
            for p, best in joins.items()
            if _join_point(p, best, holding, widths[p], at_anchors) is not None
        }
        stubs, cut_at, off_anchor = _stubs(
            given,
            targets,
            cuts=at_anchors,
            joins=moving,
            movable={_nm(ring.centre) for ring in cut.rings},
        )
        # Where selected copper connects to each target: its anchor, and the
        # points off it where no stub joins a group to it.
        connections = {a: {a, *off_anchor.get(a, ())} for a in targets}
        of_net, moved = _join_mid_track_ends(given, holding, joins, cut_at)
        of_net += [
            replace(
                stub.track,
                start=moved.get(stub.foot, stub.foot),
                end=stub.anchor,
                width=stub.width,
                weighs_as=stub.track.width,
            )
            for stub in stubs
        ]
        moved_from: dict[Point2, list[Point2]] = defaultdict(list)
        for end, at in moved.items():
            moved_from[_mm(at)].append(_mm(end))
        by_width = {
            width: (of_width, *_unique_edges(of_width))
            for width, of_width in _group(of_net, lambda s: s.width).items()
        }
        all_edges = [e for _, edges, _ in by_width.values() for e in edges]
        adjacency = _adjacency(all_edges, ())
        parts = _pieces(adjacency)
        part_of = {p: k for k, part in enumerate(parts) for p in part}
        junctions = {
            p
            for p, segs in adjacency.items()
            if len(segs) > MAX_CHAIN_DEGREE or _width_change(p, segs)
        }
        half_widths = {
            p: max(s.width for s in segs) / 2 for p, segs in adjacency.items()
        }
        # Exact float equality is nanometre equality: see
        # `AnchoredCopper.anchor`.
        cut_mm = {ring.centre for ring in cut.rings}
        off_anchors = {p for at in off_anchor.values() for p in at}
        on_moving_pads = {
            c
            for a in dict.fromkeys(_nm(pad.anchor) for pad in cut.pads)
            for c in connections[a]
            if c in half_widths and targets[a].joins(c, half_widths[c])
        }
        cut_vertices = {
            p
            for p, segs in adjacency.items()
            if _mm(p) in cut_mm
            or len({s.held for s in segs}) > 1
            or p in off_anchors
            or p in on_moving_pads
        } - junctions
        pieces: list[tuple[int, Adjacency, list[str]]] = []
        for width, (of_width, edges, dots) in by_width.items():
            of_width_pieces = _split(_adjacency(edges, dots), junctions | cut_vertices)
            by_edge = {
                frozenset((s.start, s.end)): k
                for k, piece in enumerate(of_width_pieces)
                for s in _edges_of(piece)
            }
            by_point: dict[NmPoint, int] = {}
            for k, piece in enumerate(of_width_pieces):
                for p in piece:
                    by_point.setdefault(p, k)
            ids: list[list[str]] = [[] for _ in of_width_pieces]
            for s in of_width:
                k = (
                    by_point[s.start]
                    if s.start == s.end
                    else by_edge[frozenset((s.start, s.end))]
                )
                ids[k].append(s.id)
            pieces += [
                (width, piece, list(dict.fromkeys(piece_ids)))
                for piece, piece_ids in zip(of_width_pieces, ids, strict=True)
            ]
        # Copper of one net does not interact, so selected chains pin each
        # other only where one ends in the other's copper: there the end's
        # copper pins like unselected copper, unless a cut's via carries the
        # end. Where they overlap or cross away from their ends, nothing pins
        # either.
        # A zero-length piece touches no edge, so it is a part of its own.
        piece_parts = [
            parts[part_of[p]] if (p := min(piece)) in part_of else {p}
            for _, piece, _ in pieces
        ]
        tracks = [
            (k, _same_net_track(s))
            for k, (_, adjacency, _) in enumerate(pieces)
            for s in dict.fromkeys(_edges_of(adjacency))
        ]
        loose_inside = {
            p
            for k, (width, adjacency, _) in enumerate(pieces)
            if not all(s.held for s in _edges_of(adjacency))
            for p, at in adjacency.items()
            if len(at) == 1
            and _inside_reached_copper(
                p, targets, connections, piece_parts[k], half_widths
            )
            and not _reaches(
                [
                    *(c for c in fixed if not isinstance(c, AnchoredCopper)),
                    *(t for j, t in tracks if piece_parts[j] is not piece_parts[k]),
                ],
                _mm(p),
                width / NM_PER_MM / 2,
            )
        }
        part_ids = [part_of.get(min(piece)) for _, piece, _ in pieces]
        joined = {
            c
            for a, at in connections.items()
            for c in at
            if c in half_widths and targets[a].joins(c, half_widths[c])
        }
        ends = [
            (
                k,
                SameNetTrack(Point(_mm(p)), width / NM_PER_MM),
                part_ids[k] if p in joined else None,
            )
            for k, (width, adjacency, _) in enumerate(pieces)
            for p, at in adjacency.items()
            if len(at) == 1
            and not cut.carried(_mm(p))
            and p not in loose_inside
            and p not in on_moving_pads
        ]
        copper = _CopperIndex(
            [*fixed, *(t for _, t, _ in ends)],
            [*(NO_PIECE for _ in fixed), *(k for k, _, _ in ends)],
            [*(None for _ in fixed), *(part for _, _, part in ends)],
        )
        net_chains = [
            _held(chain) if all(s.held for s in _edges_of(adjacency)) else chain
            for k, (width, adjacency, piece_ids) in enumerate(pieces)
            if (
                chain := _chain(
                    adjacency,
                    copper,
                    piece=k,
                    width=width,
                    layer=layer,
                    net=net,
                    segment_ids=piece_ids,
                    frame=frame,
                    junctions=junctions,
                    cut_vertices=cut_vertices,
                    moved_from=moved_from,
                    left_out=left_out,
                    part=piece_parts[k],
                    part_id=part_ids[k],
                    loose_inside=loose_inside,
                    half_widths=half_widths,
                    connections=connections,
                    on_moving_pads=on_moving_pads,
                )
            )
            is not None
        ]
        chains += _pin_junctions_whole(net_chains, {_mm(p) for p in junctions})
    return sorted(
        chains, key=lambda c: (c.net, c.layer, c.points[0], c.width, c.points)
    )


def _held(chain: Chain) -> Chain:
    """`chain` held as drawn."""
    return replace(chain, pinned=(True,) * len(chain.points), held=True)


def shared_track_groups(segment_ids: Sequence[Collection[str]]) -> list[int]:
    """For each chain, given by its `segment_ids`, the smallest index of the
    chains it shares a track with, directly or through others.

    A track split at a junction or at a via's centre belongs to every chain
    that has a part of it, so those chains are replaced together and count
    as one.
    """
    group = list(range(len(segment_ids)))
    first_with: dict[str, int] = {}
    for k, ids in enumerate(segment_ids):
        for i in ids:
            other = group[first_with.setdefault(i, k)]
            if other != group[k]:
                low, high = sorted((other, group[k]))
                group = [low if g == high else g for g in group]
    return group


def _pin_junctions_whole(
    chains: Sequence[Chain], junctions: Collection[Point2]
) -> list[Chain]:
    """Pin every branch end at a junction where copper pins any of them.

    Copper that reaches the widest branch's end alone still connects every
    branch there, so the junction must stay put for all of them.
    """
    pinned_at = {
        c.points[i]
        for c in chains
        for i in (0, -1)
        if c.pinned[i] and c.points[i] in junctions
    }
    return [
        replace(
            c,
            pinned=tuple(
                pin or (i in (0, len(c.points) - 1) and c.points[i] in pinned_at)
                for i, pin in enumerate(c.pinned)
            ),
        )
        for c in chains
    ]


def _width_change(p: NmPoint, segs: Sequence[Segment]) -> bool:
    """Whether tracks of more than one width end at `p`, no two of
    different widths leaving it the same way.

    Two that leave it the same way overlap along a span, so they stay held
    there instead.
    """
    if len({s.width for s in segs}) < 2:
        return False
    return not any(
        s.width != r.width and _same_way(p, _other_end(s, p), _other_end(r, p))
        for s, r in combinations(segs, 2)
    )


def _same_way(p: NmPoint, a: NmPoint, b: NmPoint) -> bool:
    """Whether `a` and `b` lie in the same direction from `p`, exactly."""
    ax, ay = a[0] - p[0], a[1] - p[1]
    bx, by = b[0] - p[0], b[1] - p[1]
    return ax * by == ay * bx and ax * bx + ay * by > 0


def _same_net_track(s: Segment) -> SameNetTrack:
    return SameNetTrack(LineString([_mm(s.start), _mm(s.end)]), s.width / NM_PER_MM)


def _edges_of(adjacency: Adjacency) -> list[Segment]:
    return [s for segs in adjacency.values() for s in segs]


def _fixed_copper(
    copper: Iterable[SameNetCopper], locked: Iterable[Segment], layer: str, net: str
) -> list[SameNetCopper]:
    """The copper that pins `net`'s chains on `layer`: `copper` and the
    locked tracks there."""
    return [*copper, *map(_same_net_track, _locked_on(locked, layer, net))]


def _locked_on(locked: Iterable[Segment], layer: str, net: str) -> list[Segment]:
    """The distinct locked edges of `net` on `layer`, which pin like copper."""
    edges, _ = _unique_edges([s for s in locked if s.layer == layer and s.net == net])
    return edges


class _CopperIndex:
    """One net's pinning copper, searchable by distance from a chain.

    `pieces[i]` names the selected piece that `items[i]` belongs to, or is
    `NO_PIECE`, so that a piece's search can skip its own tracks.
    `anchored[i]` is the part of the selected copper whose chain end on
    an anchor or a connection point `items[i]` is, where that end's copper
    reaches the pad's or the via's, else None: like the pad or the via
    (`_anchored_holds`), such an end holds no piece of its own part.
    """

    def __init__(
        self,
        items: Sequence[SameNetCopper],
        pieces: Sequence[int],
        anchored: Sequence[int | None],
    ) -> None:
        self._items = items
        self._pieces = pieces
        self._anchored = anchored
        self._tree = shapely.STRtree([_outline(i) for i in items])
        self._track_reach = max(
            (i.width / 2 for i in items if isinstance(i, SameNetTrack)), default=0.0
        )

    def near(
        self, line: BaseGeometry, half_width: float, piece: int, part: int | None
    ) -> list[tuple[SameNetCopper, bool]]:
        """Every item but `piece`'s own and those anchored for `part` that
        can touch `line`, in the order given, each with whether it is a
        selected track."""
        reach = half_width + self._track_reach + CANDIDATE_MARGIN_MM
        indices = self._tree.query(line, predicate="dwithin", distance=reach)
        return [
            (self._items[i], self._pieces[i] != NO_PIECE)
            for i in sorted(map(int, indices))
            if self._pieces[i] != piece
            and (self._anchored[i] is None or self._anchored[i] != part)
        ]


def _chain(
    adjacency: Adjacency,
    copper: _CopperIndex,
    *,
    piece: int,
    width: int,
    layer: str,
    net: str,
    segment_ids: Sequence[str],
    frame: UserFrame,
    junctions: Collection[NmPoint],
    cut_vertices: Collection[NmPoint],
    moved_from: Mapping[Point2, Sequence[Point2]],
    left_out: Callable[[str], None],
    part: Collection[NmPoint],
    part_id: int | None,
    loose_inside: Collection[NmPoint],
    half_widths: Mapping[NmPoint, float],
    connections: Mapping[NmPoint, Collection[NmPoint]],
    on_moving_pads: Collection[NmPoint],
) -> Chain | None:
    """The chain of one piece, or None, said to `left_out`, for a piece the
    run leaves out. The piece ends at its `cut_vertices` as at any other
    end; an end among `on_moving_pads` is one a moving pad carries. `part`
    is every point of the selected copper of its net and layer connected
    to it, stubs included, which a pad or a via there holds
    through it (`AnchoredCopper`) where the selected copper on its anchor
    or a connection point, which `connections` gives by anchor
    (`_anchored_holds`), of the half widths `half_widths`, nm, by point,
    reaches it. `part_id` indexes the part, None for none: a chain end of
    the part on such a point holds the piece no more than the pad or the
    via does (`_CopperIndex`). An end among `loose_inside` is loose, as a
    junction's is (`_inside_reached_copper`)."""
    ids = ", ".join(segment_ids)
    if not any(adjacency.values()):
        left_out(
            f"Leaving out zero-length tracks {ids} at {_fmt(min(adjacency), frame)}: "
            "they touch no other selected track of their width"
        )
        return None
    half_width = width / NM_PER_MM / 2
    ends_at = {*junctions, *cut_vertices}
    walk = _walk(adjacency, ends_at)
    # A loop off a junction or through a cut is cut there; any other is cut
    # where its net touches it, once that is known.
    closed = walk[0] == walk[-1] and walk[0] not in ends_at
    walked = [_mm(p) for p in walk]
    loose_ends = [
        _mm(p) for p in (walk[0], walk[-1]) if p in junctions or p in loose_inside
    ]
    loose = {p: moved_from.get(p, ()) for p in loose_ends}
    reached = shapely.union_all(
        [LineString(walked), *(_reached_from(p, o) for p, o in loose.items())]
    )
    near, anchors = _anchored_holds(
        copper.near(reached, half_width, piece, part_id),
        walked,
        part,
        half_widths,
        connections,
    )
    points, pinned = _pin_touches(walked, near, half_width, loose, closed=closed)
    pinned = [pin or p in anchors for p, pin in zip(points, pinned, strict=True)]
    if closed:
        points, pinned = _cut_loop(points, pinned)
    stubs = [s.weighs_as for s in _edges_of(adjacency) if s.weighs_as is not None]
    return Chain(
        points=tuple(points),
        pinned=tuple(pinned),
        width=width / NM_PER_MM,
        layer=layer,
        net=net,
        segment_ids=tuple(segment_ids),
        loose_inside=tuple(
            _mm(p) for p in dict.fromkeys((walk[0], walk[-1])) if p in loose_inside
        ),
        weighs_as=max(stubs) / NM_PER_MM if stubs else None,
        pad_ends=tuple(
            _mm(p) for p in dict.fromkeys((walk[0], walk[-1])) if p in on_moving_pads
        ),
    )


def _inside_reached_copper(
    p: NmPoint,
    targets: Targets,
    connections: Mapping[NmPoint, Collection[NmPoint]],
    part: Collection[NmPoint],
    half_widths: Mapping[NmPoint, float],
) -> bool:
    """Whether the chain end `p` lies inside the copper of one of
    `targets`, a via's ring or a pad, off its connection points, its anchor
    and those `connections` gives by anchor, one of which `part`, the
    selected copper joined to the end, reaches, its copper there, of the
    half widths `half_widths`, nm, by point, reaching the target's.

    Such an end is loose, like a junction's, when no copper outside `part`
    but the pads and the vias, selected or not, reaches the end's copper
    (`split_chains`): neither pinned, unless other copper pins it, nor
    pinning another chain. Its copper then connects only what the target
    joins already, through that point, so it may move, and a chain that
    ends nowhere else shrinks into the via or the pad."""
    return any(
        p not in at
        and target.holds(p)
        and any(c in part and target.joins(c, half_widths[c]) for c in at)
        for anchor, target in targets.items()
        for at in (connections[anchor],)
    )


def _anchored_holds(
    near: Sequence[tuple[SameNetCopper, bool]],
    vertices: Collection[Point2],
    part: Collection[NmPoint],
    half_widths: Mapping[NmPoint, float],
    connections: Mapping[NmPoint, Collection[NmPoint]],
) -> tuple[list[tuple[SameNetCopper, bool]], set[Point2]]:
    """`near` without the pads and the vias that stay (`AnchoredCopper`),
    the copper of those added back that hold a chain of `vertices`, whose
    selected copper connects `part`, where it touches, and the connection
    points of those that pin the vertex there. An item's connection points
    are its anchor and those `connections` gives by anchor (`_stubs`); the
    part reaches one where its copper there, of the half widths
    `half_widths`, nm, by point, reaches the item's. The item pins each
    vertex on a connection point the part reaches, and holds the chain
    nowhere else; where the part reaches none, as only a run that finds no
    point for it gives, it pins as copper does."""
    held: list[tuple[SameNetCopper, bool]] = []
    pins: set[Point2] = set()
    for item, selected in near:
        if not isinstance(item, AnchoredCopper):
            held.append((item, selected))
            continue
        at = _nm(item.anchor)
        reached = [
            _mm(c)
            for c in connections.get(at, (at,))
            if c in part
            and item.shape.distance(Point(_mm(c)))
            <= half_widths.get(c, 0.0) / NM_PER_MM
        ]
        pins.update(p for p in reached if p in vertices)
        if not reached:
            held.append((item.shape, False))
    return held, pins


def _group[Item, Key](
    items: Iterable[Item], key: Callable[[Item], Key]
) -> dict[Key, list[Item]]:
    groups: dict[Key, list[Item]] = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return groups


def _mm(p: NmPoint) -> Point2:
    return p[0] / NM_PER_MM, p[1] / NM_PER_MM


def _nm(p: Point2) -> NmPoint:
    return round(p[0] * NM_PER_MM), round(p[1] * NM_PER_MM)


def _fmt(p: NmPoint, frame: UserFrame) -> str:
    return f"{frame.point(_mm(p))} mm"


def _short_tracks_merged(segments: Sequence[Segment]) -> list[Segment]:
    """`segments` with each one shorter than `JUNCTION_TOLERANCE_NM` made a
    zero-length dot: its two ends merge into the smaller, and every segment
    of its layer and net that ends at either ends there.

    KiCad leaves such tracks where it rounds a corner to the nanometre grid.
    As an edge, one would give a chain two vertices a nanometre apart, which
    every later stage reads as a sharp kink.
    """
    into: dict[tuple[str, str, NmPoint], NmPoint] = {}

    def merged(s: Segment, p: NmPoint) -> NmPoint:
        while (s.layer, s.net, p) in into:
            p = into[s.layer, s.net, p]
        return p

    for s in segments:
        dx, dy = s.end[0] - s.start[0], s.end[1] - s.start[1]
        if dx * dx + dy * dy >= JUNCTION_TOLERANCE_NM**2:
            continue
        low, high = sorted((merged(s, s.start), merged(s, s.end)))
        if low != high:
            into[s.layer, s.net, high] = low
    return [
        replace(s, start=merged(s, s.start), end=merged(s, s.end)) for s in segments
    ]


def _unique_edges(segments: Sequence[Segment]) -> tuple[list[Segment], set[NmPoint]]:
    """Split segments into edges without duplicates, and zero-length dots."""
    seen: set[frozenset[NmPoint]] = set()
    edges: list[Segment] = []
    dots: set[NmPoint] = set()
    for s in segments:
        if s.start == s.end:
            dots.add(s.start)
            continue
        key = frozenset((s.start, s.end))
        if key not in seen:
            seen.add(key)
            edges.append(s)
    return edges, dots


class _Reach(NamedTuple):
    """A track `track` whose copper an end reaches nearest `at` inside it."""

    distance_sq: Fraction
    at: NmPoint
    track: Segment


def _join_candidates(segments: Sequence[Segment]) -> dict[NmPoint, _Reach]:
    """The ends of `segments`, of one net and layer, as drawn, that join a
    track inside it, each with the track and the point of its centreline
    nearest the end.

    KiCad connects two tracks wherever their copper overlaps. An end `p`
    joins a track `r` that its copper reaches nearest a point inside `r`
    when every selected track ending at `p` may join `r` (`_may_join`); of
    several, the nearest, then the smaller point, so that the input order
    does not matter. Whether it moves there is `_join_mid_track_ends`'s to
    decide. An STR tree narrows the candidates; the distances are exact.
    """
    edges, _ = _unique_edges(segments)
    if not edges:
        return {}
    adjacency = _adjacency(edges, ())
    piece_of = {p: k for k, piece in enumerate(_pieces(adjacency)) for p in piece}
    ends = sorted(adjacency)
    tree = shapely.STRtree([LineString([s.start, s.end]) for s in edges])
    end_index, edge_index = tree.query(
        shapely.points(ends),
        predicate="dwithin",
        distance=max(s.width for s in edges) + CANDIDATE_MARGIN_NM,
    )
    near: dict[NmPoint, list[Segment]] = defaultdict(list)
    for i, j in zip(map(int, end_index), map(int, edge_index), strict=True):
        near[ends[i]].append(edges[j])
    joins: dict[NmPoint, _Reach] = {}
    for p, candidates in near.items():
        widest = max(s.width for s in adjacency[p])
        reaching = [
            _Reach(distance_sq, at, r)
            for r in candidates
            for distance_sq, at in [_nearest_on(r, p)]
            if at is not None
            and 4 * distance_sq <= (widest + r.width) ** 2
            and all(
                _may_join(s, p, r, connected=piece_of[r.start] == piece_of[p])
                for s in adjacency[p]
            )
        ]
        if reaching:
            joins[p] = min(reaching, key=lambda r: (r.distance_sq, r.at))
    return joins


def _join_mid_track_ends(
    segments: Sequence[Segment],
    fixed: Sequence[SameNetCopper],
    joins: Mapping[NmPoint, _Reach],
    cut_at: Mapping[frozenset[NmPoint], Collection[NmPoint]],
) -> tuple[list[Segment], dict[NmPoint, NmPoint]]:
    """`segments` of one net and layer, split where an end joins a track
    (`joins`: `_join_candidates` less the ends a moving via carries) and
    at the points `cut_at` gives by a track's two ends, the anchors on it
    (`_anchor_cuts`) and the feet of the stubs to vias and pads (`_stubs`),
    and where each moved end came from.

    A joining end `p` moves to the point of the track's centreline nearest
    it, rounded to the nanometre, or to a point of `cut_at` on the track
    closer to it than `JUNCTION_TOLERANCE_NM`, since the piece between the
    two would count as zero-length, and the track is split there, so the
    point joins them, unless `p` is off that point and `fixed` copper,
    which pins, reaches `p`'s copper, which the move would take away from
    it. Other ends stay where they are, and copper overlap pins them. Every
    point is found on the tracks as drawn, and each track is split once,
    at all of its points.
    """
    widths = _end_widths(segments)
    moved: dict[NmPoint, NmPoint] = {}
    cuts: TrackSplits = defaultdict(
        set, {track: set(points) for track, points in cut_at.items()}
    )
    for p, best in joins.items():
        at = _join_point(p, best, fixed, widths[p], cut_at)
        if at is not None:
            moved[p] = at
            cuts[_key(best.track)].add(at)
    joined: list[Segment] = []
    for s in segments:
        inside = sorted(cuts.get(_key(s), ()), key=lambda q: _along(s, q))
        path = [moved.get(s.start, s.start), *inside, moved.get(s.end, s.end)]
        joined += [replace(s, start=a, end=b) for a, b in pairwise(path)]
    return joined, moved


def _end_widths(segments: Iterable[Segment]) -> dict[NmPoint, int]:
    """By end of `segments`, the widest of them ending there, nm."""
    widths: dict[NmPoint, int] = defaultdict(int)
    for s in segments:
        for q in (s.start, s.end):
            widths[q] = max(widths[q], s.width)
    return widths


def _join_point(
    p: NmPoint,
    best: _Reach,
    fixed: Iterable[SameNetCopper],
    width: int,
    cut_at: Mapping[frozenset[NmPoint], Collection[NmPoint]],
) -> NmPoint | None:
    """Where the end `p`, of tracks at most `width` wide, nm, moves to join
    `best`'s track (`_join_mid_track_ends`), or None where it stays: the
    point of the centreline nearest it, or a point of `cut_at` on the track
    within `JUNCTION_TOLERANCE_NM` of that, unless `p` is off that point and
    `fixed` copper reaches `p`'s copper, which the move would take away. An
    end a moving via carries is no candidate (`split_chains`): it stays on
    the via's centre as fixed copper keeps one on a via that stays."""
    at = next(
        (c for c in sorted(cut_at.get(_key(best.track), ())) if not _apart(c, best.at)),
        best.at,
    )
    if at == p or not _reaches(fixed, _mm(p), width / NM_PER_MM / 2):
        return at
    return None


def _reaches(copper: Iterable[SameNetCopper], p: Point2, half_width: float) -> bool:
    """Whether any of `copper` reaches the disc of `half_width` around `p`."""
    return any(
        item.centreline.distance(Point(p)) <= half_width + item.width / 2
        if isinstance(item, SameNetTrack)
        else _outline(item).distance(Point(p)) <= half_width
        for item in copper
    )


def _outline(item: SameNetCopper) -> BaseGeometry:
    """A track's centreline, or the copper of anything else."""
    if isinstance(item, SameNetTrack):
        return item.centreline
    if isinstance(item, AnchoredCopper):
        return item.shape
    return item


def _may_join(s: Segment, p: NmPoint, r: Segment, *, connected: bool) -> bool:
    """Whether `s`'s end `p`, which reaches `r`, may join `r`.

    `s` must not cross `r`'s centreline by more than `r`'s half width,
    so that only copper inside `r` goes when `p` moves onto it. Then it
    joins where `s` lies on `r` and has its width, so that the two merge,
    or where it meets `r` as a stub: `connected`, whether the selection
    already connects `s` and `r`, is false, and `s` leaves `r`'s reach, its
    centreline widened by both half widths, through `r`'s side rather than
    running along `r` past its end.
    """
    q = _other_end(s, p)
    length_sq = _along(r, r.end)
    across_p, across_q = _across(r, p), _across(r, q)
    on_line = JUNCTION_TOLERANCE_NM**2 * length_sq
    if (
        across_p * across_q < 0
        and across_q**2 > on_line
        and 4 * across_p**2 > r.width**2 * length_sq
    ):
        return False
    on_r = (2 * JUNCTION_TOLERANCE_NM) ** 2
    if s.width == r.width and all(4 * _nearest_on(r, x)[0] <= on_r for x in (p, q)):
        return True
    if connected:
        return False
    side = 1 if across_q > 0 else -1
    from_p, from_q = side * across_p, side * across_q
    reach = (s.width + r.width) / 2 * math.sqrt(length_sq)
    if from_q <= reach:
        return False
    toward_q = (reach - from_p) / (from_q - from_p)
    exit_at = _along(r, p) + toward_q * (_along(r, q) - _along(r, p))
    return 0 < exit_at < length_sq


def _across(r: Segment, x: NmPoint) -> int:
    """`x`'s distance from `r`'s line, signed, times `r`'s length."""
    (ax, ay), (bx, by) = r.start, r.end
    return (bx - ax) * (x[1] - ay) - (by - ay) * (x[0] - ax)


def _along(r: Segment, x: NmPoint) -> int:
    """`x`'s position along `r` from its start, times `r`'s length."""
    (ax, ay), (bx, by) = r.start, r.end
    return (x[0] - ax) * (bx - ax) + (x[1] - ay) * (by - ay)


def _nearest_on(s: Segment, p: NmPoint) -> tuple[Fraction, NmPoint | None]:
    """The squared distance from `p` to `s`, and the nearest point if it is
    inside `s` on the nanometre grid, in exact arithmetic."""
    (ax, ay), (bx, by), (px, py) = s.start, s.end, p
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    along = (px - ax) * dx + (py - ay) * dy
    if along <= 0:
        return Fraction((px - ax) ** 2 + (py - ay) ** 2), None
    if along >= length_sq:
        return Fraction((px - bx) ** 2 + (py - by) ** 2), None
    cross = dx * (py - ay) - dy * (px - ax)
    at = (
        ax + round(Fraction(along * dx, length_sq)),
        ay + round(Fraction(along * dy, length_sq)),
    )
    inside = at not in (s.start, s.end)
    return Fraction(cross * cross, length_sq), at if inside else None


def _adjacency(edges: Sequence[Segment], dots: Iterable[NmPoint]) -> Adjacency:
    adjacency: Adjacency = {p: [] for p in dots}
    for s in edges:
        adjacency.setdefault(s.start, []).append(s)
        adjacency.setdefault(s.end, []).append(s)
    return adjacency


def _other_end(s: Segment, p: NmPoint) -> NmPoint:
    return s.end if p == s.start else s.start


def _pieces(adjacency: Adjacency) -> list[set[NmPoint]]:
    visited: set[NmPoint] = set()
    pieces: list[set[NmPoint]] = []
    for start in sorted(adjacency):
        if start in visited:
            continue
        piece = {start}
        stack = [start]
        while stack:
            p = stack.pop()
            for s in adjacency[p]:
                q = _other_end(s, p)
                if q not in piece:
                    piece.add(q)
                    stack.append(q)
        visited |= piece
        pieces.append(piece)
    return pieces


def _split(adjacency: Adjacency, junctions: Collection[NmPoint]) -> list[Adjacency]:
    """The connected pieces of `adjacency`, cut at `junctions`: each edge at
    a junction ends its piece there."""
    pieces: list[Adjacency] = []
    taken: set[Segment] = set()
    for start in sorted(adjacency):
        if not adjacency[start]:
            pieces.append({start: []})
        for first in adjacency[start]:
            if first in taken:
                continue
            taken.add(first)
            piece: Adjacency = {}
            stack = [first]
            while stack:
                s = stack.pop()
                for p in (s.start, s.end):
                    piece.setdefault(p, []).append(s)
                    if p in junctions:
                        continue
                    for onward in adjacency[p]:
                        if onward not in taken:
                            taken.add(onward)
                            stack.append(onward)
            pieces.append(piece)
    return pieces


def _walk(adjacency: Adjacency, junctions: Collection[NmPoint]) -> list[NmPoint]:
    """The piece's points in order from its smaller end. A loop, which has
    none, starts and ends at its junction or cut, or else at its smallest
    point, and goes first toward the smaller of that point's neighbours."""
    ends = [p for p, segs in adjacency.items() if len(segs) == 1]
    start = min(ends or adjacency.keys() & junctions or adjacency)
    current = start
    ordered = [current]
    came_by: Segment | None = None
    while onward := [s for s in adjacency[current] if s is not came_by]:
        came_by = min(onward, key=lambda s: _other_end(s, current))
        current = _other_end(came_by, current)
        ordered.append(current)
        if current == start:
            break
    return ordered


def _cut_loop(
    points: Sequence[Point2], pinned: Sequence[bool]
) -> tuple[list[Point2], list[bool]]:
    """A loop, whose first and last vertex are one, cut at its first pinned
    vertex, or else at its first vertex, which is then pinned.

    The cut loop starts and ends at the cut and goes first toward the
    smaller of its neighbours there."""
    count = len(points) - 1
    pins = [pinned[0] or pinned[-1], *pinned[1:count]]
    cut = next((i for i, pin in enumerate(pins) if pin), None)
    if cut is None:
        cut = 0
        pins[cut] = True
    order = [*range(cut, count), *range(cut + 1)]
    if points[order[1]] > points[order[-2]]:
        order.reverse()
    return [points[i] for i in order], [pins[i] for i in order]


class _Station(NamedTuple):
    along: float
    point: Point2
    pinned: bool
    original: bool


def _pin_touches(
    points: Sequence[Point2],
    pinning: Sequence[tuple[SameNetCopper, bool]],
    half_width: float,
    loose: Mapping[Point2, Collection[Point2]],
    *,
    closed: bool,
) -> tuple[list[Point2], list[bool]]:
    """Insert and pin a vertex wherever `pinning` copper touches the chain,
    each item flagged with whether it is a selected track.

    An end at a `loose` point, a junction, is pinned only by copper that
    is not a selected track, as those are the junction's branches, and
    reaches it or the line to any point the end moved from, its copper
    before the move. The ends of a `closed` loop, not yet cut, are pinned
    only by copper.
    """
    items = [
        (
            (item.centreline, half_width + item.width / 2)
            if isinstance(item, SameNetTrack)
            else (_outline(item), half_width),
            selected,
        )
        for item, selected in pinning
    ]
    still_loose = {
        p
        for p, origins in loose.items()
        if not any(
            not selected and geometry.distance(_reached_from(p, origins)) <= reach
            for (geometry, reach), selected in items
        )
    }
    line = LineString(points)
    last = len(points) - 1
    lengths = (math.dist(a, b) for a, b in pairwise(points))
    stations = [
        _Station(
            along,
            p,
            i in (0, last) and not closed and p not in still_loose,
            original=True,
        )
        for i, (along, p) in enumerate(
            zip(accumulate(lengths, initial=0.0), points, strict=True)
        )
    ]
    for (geometry, reach), selected in items:
        for touch in _touch_points(line, geometry, reach):
            if selected and any(
                math.dist(touch, p) <= PIN_MERGE_TOLERANCE_MM for p in loose
            ):
                continue
            along = line.project(Point(touch))
            on_line = line.interpolate(along)
            stations.append(
                _Station(along, (on_line.x, on_line.y), True, original=False)
            )
    stations.sort(key=lambda st: (st.along, not st.original))

    merged: list[_Station] = []
    for station in stations:
        prev = merged[-1] if merged else None
        if (
            prev is None
            or station.along - prev.along > PIN_MERGE_TOLERANCE_MM
            or (station.original and prev.original)
        ):
            merged.append(station)
            continue
        keep = prev if prev.original else station
        merged[-1] = keep._replace(pinned=prev.pinned or station.pinned)
    return [st.point for st in merged], [st.pinned for st in merged]


def _reached_from(p: Point2, origins: Collection[Point2]) -> BaseGeometry:
    """`p` and the lines from it to each of `origins`."""
    return shapely.union_all([Point(p), *(LineString([p, o]) for o in origins)])


def _touch_points(line: LineString, copper: BaseGeometry, reach: float) -> list[Point2]:
    """Where `copper` meets the chain: outline crossings, else the nearest point
    if `copper` is within `reach` of the centreline without crossing it."""
    outline = copper.boundary if isinstance(copper, Polygon | MultiPolygon) else copper
    crossings = _points_of(line.intersection(outline))
    if crossings:
        return crossings
    if not copper.intersects(line) and copper.distance(line) <= reach:
        nearest, _ = nearest_points(line, copper)
        return [(nearest.x, nearest.y)]
    return []


def _points_of(geometry: BaseGeometry) -> list[Point2]:
    points: list[Point2] = []
    for part in shapely.get_parts(geometry):
        if part.is_empty:
            continue
        if isinstance(part, Point):
            points.append((part.x, part.y))
        elif isinstance(part, LineString):
            (x0, y0), *_, (x1, y1) = part.coords
            points += [(x0, y0), (x1, y1)]
    return points
