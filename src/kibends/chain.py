"""Order a selection of track segments into chains with pinned vertices.

A chain is one connected piece of one layer, net and width
(`split_chains`). Same-net copper holds it where it touches: unselected
tracks and copper shapes pin it, and a pad is a region it keeps a vertex
inside (`Contact`), an end sliding within it where it may (`_slides`),
unless a vertex of the chain lies on its anchor, which pins that vertex
there. A via that stays pins only a vertex on its centre (`ViaCopper`).
Where three or more selected tracks of one net end, or
tracks of more than one width (`_width_change`), the selection splits into
chains that end there, loose unless copper pins them; an end that reaches
into another selected track may join it there (`_join_mid_track_ends`,
`_may_join`). Pins never change a chain's order or its ends.

A closed loop is cut where its net touches it, into a chain whose two ends
share the cut: at the junction it hangs off, else at a point other copper
pins, else at the vertex that keeps a pad it passes, else at its
first vertex, either of which is then pinned (`_cut_loop`). Zero-length
tracks that touch no selected track of their width form no chain; the run
leaves them on the board as unselected copper. A track shorter than
`JUNCTION_TOLERANCE_NM` counts as zero-length, its ends merged into one
point (`_short_tracks_merged`), so it adds no vertex to a chain, which
still replaces it.

Where selected chains of one net overlap or cross away from their ends,
nothing pins either: copper of one net does not interact, so a run may move
them apart even where that overlap was their only connection. A stub drawn
past the track it crosses, its end beyond that track's copper, is not
joined and may come off it without a warning; docs/selection.md tells users to
end stubs on the track or check the ratsnest.

A route through a via is one chain per layer. A selected track whose
centreline passes the centre of a via of its net, as KiCad leaves a via
dragged onto it, is split there into tracks that end on the centre
(`_via_cuts`), so that its chain has a vertex there. Selected copper that
overlaps a via's ring off its centre reaches the centre through a stub
(`_stubs`): a straight track from the point of the copper nearest the
centre, as wide as the copper there allows (`stub_width`), so that the
copper does not change. Weighed by width, a stub weighs as the track it
hangs off (`Chain.weighs_as`), whose current it carries. A stub foot
inside a track splits it, and becomes a junction. Via centres, stub feet
and the points where stubs of the selection join a track are all found
on the tracks as drawn, and each track is split once at all of them; a point within
`JUNCTION_TOLERANCE_NM` of an earlier one on the same track is that one.
Every connection between a selected track and a via so becomes a chain end
on the via's centre, which KiCad's drag of the via carries.

A selected via that may move cuts the chains with a vertex on its centre
into chains that end there, pinned. Neither its copper nor the chain ends
it carries (`Cuts.carried`) pin, so that they do not tether the chains it
carries. A via that stays pins a vertex on its centre, and holds no chain
whose selected copper, stubs included, reaches its centre otherwise: they
are connected to it through that copper. A chain end off the centre inside
the ring of a via whose centre its own selected copper reaches, and whose
copper nothing else but the via reaches, is loose, like a junction's end
(`_in_a_reached_ring`, `Chain.loose_in_ring`): it pins no other chain,
and is pinned only by other copper, so that a dead end there shrinks into
the via. `vias` decides which ends each via owns, those on its centre, and
which vias move, and `run` extracts the chains again with the fixed ones
whole.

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
class Contact:
    """A pad: a region a chain need only keep one vertex inside, anywhere,
    to stay connected to it.

    KiCad connects two items of one net when their copper overlaps on a
    layer they share (`CN_VISITOR` in its connectivity code), so a vertex
    inside the pad connects both tracks that end there. `margin`, mm, is
    how far inside its outline that vertex stays.

    `anchor` is the pad's position. KiCad's drag of a footprint carries
    only the track ends there, so a chain vertex on it stays on it. It is
    converted from integer nanometres as the chain's vertices are, so float
    equality is nanometre equality."""

    shape: BaseGeometry
    margin: float
    anchor: Point2

    @cached_property
    def inside(self) -> BaseGeometry:
        """Where a vertex that keeps the contact may lie, shrunk once, when
        a chain first touches it."""
        return self.shape.buffer(-self.margin)


@dataclass(frozen=True, eq=False)
class ViaCopper:
    """A via that stays, of copper `shape`, centred on `centre`, mm.

    A chain with a vertex on its centre is pinned there, since KiCad's drag
    of the via carries only the track ends there. A chain whose selected
    copper reaches the centre through other selected tracks, a stub
    included (`split_chains`), is connected to the via through them, so the
    via does not hold it. Any other chain it touches it pins where it
    touches, as other copper does. `centre` is converted from integer
    nanometres as the chain's vertices are, so float equality is nanometre
    equality."""

    shape: BaseGeometry
    centre: Point2


SameNetCopper = BaseGeometry | SameNetTrack | Contact | ViaCopper


class Cuts(NamedTuple):
    """The vias that cut the chains of one layer and net (`split_chains`)."""

    rings: Collection[Disc]
    """Their copper, mm: a chain with a vertex on one's centre ends there."""
    carried: Callable[[Point2], bool]
    """Whether one of them carries the chain end at a point, mm: such an end
    pins no other chain."""


def _carries_none(_end: Point2) -> bool:
    return False


TrackSplits = dict[frozenset[NmPoint], set[NmPoint]]
"""By track, given by its two ends, the points inside it that split it."""

Rings = dict[NmPoint, float]
"""The vias of one layer and net, by centre: the radius of the widest ring
there, nm (`_rings`)."""


NO_CUTS = Cuts((), _carries_none)


@dataclass(frozen=True)
class Chain:
    """An ordered polyline in mm that replaces the segments in `segment_ids`.

    `pinned[i]` tells whether `points[i]` must stay where it is: the two
    endpoints and every point where same-net copper touches the chain; a
    cut loop's two ends are one point. `slides` lists, by index, the
    vertices that keep a `Contact` instead: each may move anywhere inside
    its region, and is not pinned.
    `segment_ids` includes duplicate and zero-length segments, which the
    chain also replaces. A track split where another ends inside it, or at
    a via's centre (`_via_cuts`), is in the `segment_ids` of every
    chain that has a part of it (`shared_track_groups`).
    """

    points: tuple[Point2, ...]
    pinned: tuple[bool, ...]
    width: float
    layer: str
    net: str
    segment_ids: tuple[str, ...]
    slides: tuple[tuple[int, BaseGeometry], ...] = ()
    held: bool = False
    """Its segments are held (`Segment.held`): it stays as drawn, every
    vertex pinned."""
    loose_in_ring: tuple[Point2, ...] = ()
    """Its ends that are loose inside a via's ring (`_in_a_reached_ring`):
    each may move on its own, though no other chain shares it."""
    weighs_as: float | None = None
    """The width in mm it weighs as when tracks are weighed by width, where
    that is not `width`: a stub's to a via's centre is as wide as the
    copper allows, but carries the current of the track it hangs off, so
    it weighs as the widest such track among its segments. None for
    `width`."""

    def with_slides_pinned(self) -> Chain:
        """The chain with each sliding vertex pinned where it is."""
        sliding = {i for i, _ in self.slides}
        pinned = tuple(pin or i in sliding for i, pin in enumerate(self.pinned))
        return replace(self, pinned=pinned, slides=())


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


def _rings(vias: Iterable[Via], layer: str) -> Rings:
    """The rings of those of `vias` that reach `layer`, by centre, the
    widest of vias stacked on one centre."""
    rings: Rings = {}
    for v in vias:
        if v.reaches(layer):
            centre = _nm(v.position)
            rings[centre] = max(rings.get(centre, 0.0), v.diameter / 2 * NM_PER_MM)
    return rings


def _via_cuts(
    segments: Sequence[Segment], rings: Rings, *, reach: float
) -> TrackSplits:
    """By track of `segments`, of one layer and net, its two ends, the
    centres of `rings`, the vias of its net there, that its centreline as
    drawn passes within `reach`, nm.

    KiCad snaps a via dragged onto a track to the track's centreline, on
    its nanometre grid, but leaves the track whole, so the track only
    passes the via. Split there, its chain has a vertex on the via's
    centre: a via that moves cuts the chain there and carries both ends
    (`Cuts`), and one that stays pins the vertex (`Contact.anchor`). The
    pieces end on the centre in nanometres, so the copper moves by no more
    than `reach`. A centre within `JUNCTION_TOLERANCE_NM` of an end cuts
    nothing, since the piece there would count as zero-length
    (`_short_tracks_merged`). An STR tree narrows the candidates; the
    distances are exact.
    """
    edges, _ = _unique_edges(segments)
    centres = sorted(rings)
    cuts: TrackSplits = defaultdict(set)
    if not edges or not centres:
        return cuts
    centre_index, edge_index = shapely.STRtree(
        [LineString([s.start, s.end]) for s in edges]
    ).query(
        shapely.points(centres),
        predicate="dwithin",
        distance=reach + CANDIDATE_MARGIN_NM,
    )
    limit = Fraction(reach) ** 2
    for i, j in zip(map(int, centre_index), map(int, edge_index), strict=True):
        s = edges[j]
        if _passes(s, centres[i], limit):
            cuts[frozenset((s.start, s.end))].add(centres[i])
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


class _Stub(NamedTuple):
    """A stub to add, nm: from `foot` on `track`, as drawn, to a via's
    `centre`, `width` wide."""

    track: Segment
    foot: NmPoint
    centre: NmPoint
    width: int


class _Foot(NamedTuple):
    """Where a stub to a via's centre `distance_sq` away, nm², leaves
    `track`: `at`, beside the centre if `beside`, else at an end."""

    distance_sq: Fraction
    at: NmPoint
    track: Segment
    beside: bool


def _stubs(
    segments: Sequence[Segment],
    rings: Rings,
    *,
    cuts: TrackSplits,
    joins: Mapping[NmPoint, _Reach],
) -> tuple[list[_Stub], TrackSplits]:
    """The stubs from `segments`, of one layer and net and as drawn, to the
    centres of `rings`, the vias of their net there, and `cuts`, the via
    centres on each track (`_via_cuts`), with the stubs' feet inside a
    track added.

    The segments that are not held form groups: pieces connected end to
    end, together with the pieces whose ends join their tracks (`joins`,
    `_join_candidates`). A group gets one stub to each centre its copper
    overlaps the ring of, unless it has a vertex on the centre already or
    its tracks pass it on their centreline (`cuts`). The stub leaves the
    group where its copper overlapping the ring is nearest the centre
    (`_foot`), by the smaller point, then the wider track, then the smaller
    id, so that the order of `segments` does not matter. A foot within
    `JUNCTION_TOLERANCE_NM` of a cut on its track is that cut, so that each
    track is split once there. The stub is as wide as the copper allows
    (`stub_width`), to the nanometre: it adds no copper, so no clearance
    changes. A foot beside the centre less than the track's half width
    from an end of its track that no track as wide goes straight on from
    is bounded by that end's cap too, since the copper there is no longer
    a strip. The stub hangs off the track it leaves and shares its id. A
    stub of no width, or shorter than `JUNCTION_TOLERANCE_NM`, is not made.
    """
    edges, _ = _unique_edges([s for s in segments if not s.held])
    cut_at: TrackSplits = defaultdict(
        set, {track: set(at) for track, at in cuts.items()}
    )
    if not edges or not rings:
        return [], cut_at
    adjacency = _adjacency(edges, ())
    group_of = _groups(adjacency, joins)
    centres = sorted(rings)
    centre_index, edge_index = shapely.STRtree(
        [LineString([s.start, s.end]) for s in edges]
    ).query(
        shapely.points(centres),
        predicate="dwithin",
        distance=max(s.width for s in edges) / 2
        + max(rings.values())
        + CANDIDATE_MARGIN_NM,
    )
    near: dict[tuple[NmPoint, int], list[Segment]] = defaultdict(list)
    for i, j in zip(map(int, centre_index), map(int, edge_index), strict=True):
        near[centres[i], group_of[edges[j].start]].append(edges[j])
    stubs: list[_Stub] = []
    for (centre, _), tracks in sorted(near.items(), key=lambda item: item[0]):
        if any(
            centre in (s.start, s.end) or centre in cut_at.get(_key(s), ())
            for s in tracks
        ):
            continue
        radius = rings[centre]
        feet = [f for s in tracks if (f := _foot(s, centre, radius))]
        if not feet:
            continue
        foot = min(
            feet, key=lambda f: (f.distance_sq, f.at, -f.track.width, f.track.id)
        )
        at, track = foot.at, foot.track
        if foot.beside:
            at = next(
                (c for c in sorted(cut_at.get(_key(track), ())) if not _apart(c, at)),
                at,
            )
            width = stub_width(track.width, 2 * radius, math.sqrt(foot.distance_sq))
            for end in (track.start, track.end):
                if math.dist(at, end) < track.width / 2 and not _goes_on(
                    track, end, adjacency
                ):
                    capped = stub_width(
                        track.width, 2 * radius, math.dist(end, centre), at_end=True
                    )
                    width = min(width, capped)
        else:
            width = stub_width(
                track.width, 2 * radius, math.dist(at, centre), at_end=True
            )
        if round(width) < 1 or not _apart(at, centre):
            continue
        if foot.beside:
            cut_at[_key(track)].add(at)
        stubs.append(_Stub(track, at, centre, round(width)))
    return stubs, cut_at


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


def _foot(s: Segment, centre: NmPoint, radius: float) -> _Foot | None:
    """Where on `s`'s centreline a stub to `centre` leaves it: the point
    nearest the centre, if it lies inside `s` at least
    `JUNCTION_TOLERANCE_NM` from each end, else the nearer end; None if
    `s`'s copper does not reach the ring of `radius`, nm, around it."""
    distance_sq, at = _nearest_on(s, centre)
    if math.sqrt(distance_sq) > s.width / 2 + radius:
        return None
    if at is not None and _apart(at, s.start) and _apart(at, s.end):
        return _Foot(distance_sq, at, s, beside=True)
    end = min(s.start, s.end, key=lambda q: (_distance_sq(q, centre), q))
    return _Foot(Fraction(_distance_sq(end, centre)), end, s, beside=False)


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
    the end moves there (`_join_mid_track_ends`). Each track is also split
    at the centre of each of `vias` of its net that reaches its layer and
    that its centreline passes within `via_tolerance`, mm, so that its
    chain has a vertex there (`_via_cuts`), and each connected piece of
    the tracks that are not held gets a stub to the centre of each of
    `vias` whose ring its copper overlaps off the centre (`_stubs`). The
    via centres, the stub feet and the join points are measured on the
    tracks as drawn and applied together, each track split once at all of
    its cuts; a point within `JUNCTION_TOLERANCE_NM` of an earlier cut on
    its track is that cut. `same_net_copper(layer, net)` returns the copper
    of `net` on `layer` that pins its chains: copper shape outlines
    (polygons) and unselected tracks, a track touching a chain where its
    copper reaches the chain's copper, pads as `Contact`s holding it by one
    sliding vertex instead (`_slides`), and vias that stay as `ViaCopper`;
    zones must not be given, since they reflow after the edit and never
    pin. A via joining chains on two layers pins both, and a net's chain on
    one layer pins another where its end's copper reaches the other's,
    unless a via of `cuts` carries that end or the end is loose inside a
    via's ring (`_in_a_reached_ring`). Where they overlap or
    cross away from their ends, nothing pins either: copper of one net does
    not interact, and the run may move them apart. `cuts(layer, net)` gives
    the vias that may move or that move (`Cuts`): the pieces are also split
    at each centre of their copper that is a vertex, into chains that end
    there, pinned, as at any chain end, unless it is a junction, and the
    chain ends they carry pin no other chain. Held segments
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
        net_vias = vias_of.get(net, [])
        via_rings = _rings(net_vias, layer)
        at_vias = _via_cuts(given, via_rings, reach=via_reach)
        joins = _join_candidates(given)
        stubs, cut_at = _stubs(given, via_rings, cuts=at_vias, joins=joins)
        of_net, moved = _join_mid_track_ends(given, fixed, joins, cut_at)
        of_net += [
            replace(
                stub.track,
                start=moved.get(stub.foot, stub.foot),
                end=stub.centre,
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
        # Exact float equality is nanometre equality: see `Contact.anchor`.
        cut = cuts(layer, net)
        cut_mm = {ring.centre for ring in cut.rings}
        cut_vertices = {
            p
            for p, segs in adjacency.items()
            if _mm(p) in cut_mm or len({s.held for s in segs}) > 1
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
        in_rings = {
            p
            for k, (width, adjacency, _) in enumerate(pieces)
            if not all(s.held for s in _edges_of(adjacency))
            for p, at in adjacency.items()
            if len(at) == 1
            and _in_a_reached_ring(p, via_rings, piece_parts[k])
            and not _reaches(
                [
                    *(c for c in fixed if not isinstance(c, ViaCopper)),
                    *(t for j, t in tracks if piece_parts[j] is not piece_parts[k]),
                ],
                _mm(p),
                width / NM_PER_MM / 2,
            )
        }
        ends = [
            (k, SameNetTrack(Point(_mm(p)), width / NM_PER_MM))
            for k, (width, adjacency, _) in enumerate(pieces)
            for p, at in adjacency.items()
            if len(at) == 1 and not cut.carried(_mm(p)) and p not in in_rings
        ]
        copper = _CopperIndex(
            [*fixed, *(t for _, t in ends)],
            [*(NO_PIECE for _ in fixed), *(k for k, _ in ends)],
        )
        # An end on another piece's track holds it there, though it does not
        # pin it, so it must not slide off it.
        bodies = _CopperIndex([t for _, t in tracks], [k for k, _ in tracks])
        net_chains = [
            _held(chain) if all(s.held for s in _edges_of(adjacency)) else chain
            for k, (width, adjacency, piece_ids) in enumerate(pieces)
            if (
                chain := _chain(
                    adjacency,
                    copper,
                    bodies,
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
                    in_rings=in_rings,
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
    pinned = (True,) * len(chain.points)
    return replace(chain.with_slides_pinned(), pinned=pinned, held=True)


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
    """

    def __init__(self, items: Sequence[SameNetCopper], pieces: Sequence[int]) -> None:
        self._items = items
        self._pieces = pieces
        self._tree = shapely.STRtree([_outline(i) for i in items])
        self._track_reach = max(
            (i.width / 2 for i in items if isinstance(i, SameNetTrack)), default=0.0
        )

    def near(
        self, line: BaseGeometry, half_width: float, piece: int
    ) -> list[tuple[SameNetCopper, bool]]:
        """Every item but `piece`'s own that can touch `line`, in the order
        given, each with whether it is a selected track."""
        reach = half_width + self._track_reach + CANDIDATE_MARGIN_MM
        indices = self._tree.query(line, predicate="dwithin", distance=reach)
        return [
            (self._items[i], self._pieces[i] != NO_PIECE)
            for i in sorted(map(int, indices))
            if self._pieces[i] != piece
        ]


def _chain(
    adjacency: Adjacency,
    copper: _CopperIndex,
    bodies: _CopperIndex,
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
    in_rings: Collection[NmPoint],
) -> Chain | None:
    """The chain of one piece, or None, said to `left_out`, for a piece the
    run leaves out. The piece ends at its `cut_vertices` as at any other
    end. `part` is every point of the selected copper of its net and layer
    connected to it, stubs included, which a via there holds through it
    (`ViaCopper`). An end among `in_rings` is loose, as a junction's is
    (`_in_a_reached_ring`)."""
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
        _mm(p) for p in (walk[0], walk[-1]) if p in junctions or p in in_rings
    ]
    loose = {p: moved_from.get(p, ()) for p in loose_ends}
    reached = shapely.union_all(
        [LineString(walked), *(_reached_from(p, o) for p, o in loose.items())]
    )
    held = {
        p
        for p in (walked[0], walked[-1])
        if _reaches(
            [t for t, _ in bodies.near(Point(p), half_width, piece)], p, half_width
        )
    }
    near, centres = _via_holds(copper.near(reached, half_width, piece), walked, part)
    slides = _slides(walked, near, half_width, loose, {*loose, *held}, closed=closed)
    points, pinned, within = _pin_touches(
        walked, slides, half_width, loose, closed=closed
    )
    pinned = [pin or p in centres for p, pin in zip(points, pinned, strict=True)]
    if closed:
        points, pinned, within = _cut_loop(points, pinned, within)
    stubs = [s.weighs_as for s in _edges_of(adjacency) if s.weighs_as is not None]
    return Chain(
        points=tuple(points),
        pinned=tuple(pinned),
        width=width / NM_PER_MM,
        layer=layer,
        net=net,
        segment_ids=tuple(segment_ids),
        slides=tuple(
            (i, region) for i, region in enumerate(within) if region is not None
        ),
        loose_in_ring=tuple(
            _mm(p) for p in dict.fromkeys((walk[0], walk[-1])) if p in in_rings
        ),
        weighs_as=max(stubs) / NM_PER_MM if stubs else None,
    )


def _in_a_reached_ring(p: NmPoint, rings: Rings, part: Collection[NmPoint]) -> bool:
    """Whether the chain end `p` lies off the centre inside one of `rings`
    whose centre `part`, the selected copper joined to the end, reaches.

    Such an end is loose, like a junction's, when no copper outside `part`
    but the via, selected or not, reaches the end's copper
    (`split_chains`): neither pinned, unless other copper pins it, nor
    pinning another chain. Its copper then connects only what the via
    joins already, through its centre, so it may move, and a chain that
    ends nowhere else shrinks into the via."""
    return any(
        c != p and c in part and math.dist(p, c) <= radius
        for c, radius in rings.items()
    )


def _via_holds(
    near: Sequence[tuple[SameNetCopper, bool]],
    vertices: Collection[Point2],
    part: Collection[NmPoint],
) -> tuple[list[tuple[SameNetCopper, bool]], set[Point2]]:
    """`near` without the vias that stay (`ViaCopper`), the copper of those
    added back that hold a chain of `vertices`, whose selected copper
    connects `part`, where it touches, and the centres of those that pin
    the vertex there. A via pins the vertex on its centre; it does not hold
    the chain where the part reaches the centre otherwise; else it pins as
    copper does."""
    held: list[tuple[SameNetCopper, bool]] = []
    centres: set[Point2] = set()
    for item, selected in near:
        if not isinstance(item, ViaCopper):
            held.append((item, selected))
        elif item.centre in vertices:
            centres.add(item.centre)
        elif _nm(item.centre) not in part:
            held.append((item.shape, False))
    return held, centres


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
    (`joins`, `_join_candidates`) and at the points `cut_at` gives by a
    track's two ends, the via centres on it (`_via_cuts`) and the feet of
    the stubs to vias (`_stubs`), and where each moved end came from.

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
    widths: dict[NmPoint, int] = defaultdict(int)
    for s in segments:
        for q in (s.start, s.end):
            widths[q] = max(widths[q], s.width)
    moved: dict[NmPoint, NmPoint] = {}
    cuts: TrackSplits = defaultdict(
        set, {track: set(points) for track, points in cut_at.items()}
    )
    for p, best in joins.items():
        track = _key(best.track)
        at = next(
            (c for c in sorted(cut_at.get(track, ())) if not _apart(c, best.at)),
            best.at,
        )
        if at == p or not _reaches(fixed, _mm(p), widths[p] / NM_PER_MM / 2):
            moved[p] = at
            cuts[track].add(at)
    joined: list[Segment] = []
    for s in segments:
        inside = sorted(cuts.get(_key(s), ()), key=lambda q: _along(s, q))
        path = [moved.get(s.start, s.start), *inside, moved.get(s.end, s.end)]
        joined += [replace(s, start=a, end=b) for a, b in pairwise(path)]
    return joined, moved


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
    if isinstance(item, Contact | ViaCopper):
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
    points: Sequence[Point2],
    pinned: Sequence[bool],
    within: Sequence[BaseGeometry | None],
) -> tuple[list[Point2], list[bool], list[BaseGeometry | None]]:
    """A loop, whose first and last vertex are one, cut at its first pinned
    vertex, or else at its first sliding one, or else at its first vertex,
    which is then pinned.

    The cut loop starts and ends at the cut and goes first toward the
    smaller of its neighbours there."""
    count = len(points) - 1
    pins = [pinned[0] or pinned[-1], *pinned[1:count]]
    regions = [None if pins[0] else _within_both(within[0], within[-1])]
    regions += within[1:count]
    cut = next((i for i, pin in enumerate(pins) if pin), None)
    if cut is None:
        cut = next((i for i, region in enumerate(regions) if region is not None), 0)
        pins[cut], regions[cut] = True, None
    order = [*range(cut, count), *range(cut + 1)]
    if points[order[1]] > points[order[-2]]:
        order.reverse()
    return (
        [points[i] for i in order],
        [pins[i] for i in order],
        [regions[i] for i in order],
    )


class _Slides(NamedTuple):
    """How the copper near a chain holds it."""

    pinning: list[tuple[SameNetCopper, bool]]
    """Copper that pins wherever it touches, each item flagged with whether
    it is a selected track."""
    ends: dict[int, BaseGeometry]
    """The ends, 0 or -1, that slide, each within its region."""
    passing: list[tuple[Point2, BaseGeometry]]
    """A vertex to insert at each point, sliding within its region."""


def _slides(
    points: Sequence[Point2],
    near: Sequence[tuple[SameNetCopper, bool]],
    half_width: float,
    loose: Mapping[Point2, Collection[Point2]],
    held: Collection[Point2],
    *,
    closed: bool,
) -> _Slides:
    """Which vertex keeps each `Contact` in `near` that the chain touches.

    A vertex on a contact's anchor is pinned there. Every contact that
    reaches such a vertex is kept by it and gets no sliding vertex.
    Otherwise, an end that is not `held`, at a junction (`loose`) or on
    another selected track, and that no other copper reaches slides when it
    lies inside every contact that reaches it, within all of them. A contact
    that no sliding end keeps and that reaches no other end gets one vertex
    instead, at the middle of the longest stretch of the chain inside it.
    Any other contact pins as other copper does. A `closed` loop, not yet
    cut, has no ends.
    """
    chain_ends = () if closed else (0, -1)
    pinning: list[tuple[SameNetCopper, bool]] = [
        (item, sel) for item, sel in near if not isinstance(item, Contact)
    ]
    contacts = [item for item, _ in near if isinstance(item, Contact)]
    if not contacts:
        return _Slides(pinning, {}, [])
    vertices = set(points)
    # Exact float equality is nanometre equality: see `Contact.anchor`.
    anchored = {c.anchor for c in contacts if c.anchor in vertices}
    pinning += [(Point(a), False) for a in anchored]
    others = [item for item, _ in pinning]
    ends: dict[int, BaseGeometry] = {}
    kept = {
        k
        for k, c in enumerate(contacts)
        if any(_reaches([c], a, half_width) for a in anchored)
    }
    for end in chain_ends:
        p = points[end]
        reaching = [k for k, c in enumerate(contacts) if _reaches([c], p, half_width)]
        insides = [contacts[k].inside for k in reaching]
        if (
            p in held
            or not reaching
            or _reaches(others, p, half_width)
            or not all(inside.covers(Point(p)) for inside in insides)
        ):
            continue
        ends[end] = shapely.intersection_all(insides)
        kept |= set(reaching)
    still = [
        _reached_from(points[end], loose.get(points[end], ()))
        for end in chain_ends
        if end not in ends
    ]
    line = LineString(points)
    passing: list[tuple[Point2, BaseGeometry]] = []
    for k, c in enumerate(contacts):
        if k in kept:
            continue
        stretch = _longest_line(line.intersection(c.inside))
        if stretch is None or any(c.shape.distance(at) <= half_width for at in still):
            pinning.append((c.shape, False))
            continue
        middle = stretch.interpolate(0.5, normalized=True)
        passing.append(((middle.x, middle.y), c.inside))
    return _Slides(pinning, ends, passing)


def _longest_line(geometry: BaseGeometry) -> LineString | None:
    """The longest line of `geometry`, if it has one of some length."""
    lines = [
        part
        for part in shapely.get_parts(geometry)
        if isinstance(part, LineString) and part.length > 0.0
    ]
    return max(lines, key=lambda line: line.length, default=None)


class _Station(NamedTuple):
    along: float
    point: Point2
    pinned: bool
    original: bool
    within: BaseGeometry | None = None


def _pin_touches(
    points: Sequence[Point2],
    slides: _Slides,
    half_width: float,
    loose: Mapping[Point2, Collection[Point2]],
    *,
    closed: bool,
) -> tuple[list[Point2], list[bool], list[BaseGeometry | None]]:
    """Insert and pin a vertex wherever the pinning copper of `slides`
    touches the chain, and insert or free the vertices that slide, each
    with its region; a pin merged with a sliding vertex pins it.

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
        for item, selected in slides.pinning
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
    ends = {0 if end == 0 else last: region for end, region in slides.ends.items()}
    lengths = (math.dist(a, b) for a, b in pairwise(points))
    stations = [
        _Station(
            along,
            p,
            i in (0, last) and not closed and p not in still_loose and i not in ends,
            original=True,
            within=ends.get(i),
        )
        for i, (along, p) in enumerate(
            zip(accumulate(lengths, initial=0.0), points, strict=True)
        )
    ]
    for p, region in slides.passing:
        along = line.project(Point(p))
        stations.append(_Station(along, p, False, original=False, within=region))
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
        pinned = prev.pinned or station.pinned
        merged[-1] = keep._replace(
            pinned=pinned,
            within=None if pinned else _within_both(prev.within, station.within),
        )
    return (
        [st.point for st in merged],
        [st.pinned for st in merged],
        [st.within for st in merged],
    )


def _within_both(a: BaseGeometry | None, b: BaseGeometry | None) -> BaseGeometry | None:
    """Where a vertex keeping both regions may lie; None for neither."""
    if a is None:
        return b
    if b is None:
        return a
    return a.intersection(b)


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
