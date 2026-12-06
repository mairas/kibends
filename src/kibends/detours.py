"""Finding layer-change detours, and judging which of them may move.

A detour is a path of tracks on an outer layer B between two vias of its
net, where each via spans B and another layer A, and holds on its centre
the path's end on B and any number of track ends on A, at least one, and
nothing else; and each joint of the path is exactly two track ends of the
net on B. Unhop moves the path to A as drawn and deletes both vias, so the
path's ends meet the A tracks end to end at the former via centres.

`find` works before the board read, on every track, arc and via in
integer nanometres, so that ends match exactly; it does not go through
`chain.split_chains`, which cuts at vias and splits at width changes. The
walk starts from each via alone on its centre with track ends there on
more than one layer, in a selection run from those that are selected or
whose tracks are, and goes along each of their tracks on an outer layer to
the next via; the two vias qualify by the ends on their centres alone
(`find`'s `detour`), and no track on A may end on both. A detour found
from both of its vias is kept once. Detours that share a via, or where one's path is
another's A track, as two hops in a row give, are all left
("overlapping"): moving them would delete a via twice or leave a path end
on the wrong layer. A selection run counts only the detours it selects
whole, so a selected detour moves beside an unselected one it shares a via
with, which is left as partly selected.

`judge` works on the board as read for the found detours' layers and vias
(`Found.layers`, `Found.vias`, `Found.moved_tracks`). It first drops what
is not a detour after all (`_is_detour`): a via that same-net copper other
than the detour's own tracks and its partner via touches, or a path whose
copper touches same-net copper on B other than its own tracks and the two
vias, since moving it would drop that connection. Then it leaves, with a
reason, what may not move (`_reason`): a partly selected detour, a path
holding an arc, a grouped or locked item, a diff-pair net, a via a zone of
its net reaches or a path such a zone meets on B ("zone"). Last comes
clearance on A (`_MovedTo`): a path whose copper there would come inside a
clearance of the static field by more than the start check allows
(`inside.START_TOLERANCE`) is left, and so are both of two moved paths of
different nets on one layer that would come inside each other's clearance
("conflict"), so that the result does not depend on order.

One pass: each detour is judged against the board as read, so a nested
detour, or a path blocked by copper the same run removes, is found by a
second run.
"""

import enum
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from typing import NamedTuple

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry

from kibends.chain import NM_PER_MM, NmPoint, Point2, Segment
from kibends.energy import FloatArray
from kibends.inside import START_TOLERANCE
from kibends.obstacles import (
    Board,
    Obstacles,
    board_items,
    build_obstacles,
    track_inflation,
)
from kibends.pairs import in_diff_pair
from kibends.rules import Clearances
from kibends.snapshot import (
    OUTER_COPPER,
    Arc,
    BoardSnapshot,
    LayerSnapshot,
    Track,
    Via,
    touching_line,
)

Piece = Segment | Arc
"""A track as read, straight or an arc, in integer nanometres."""


class Reason(enum.Enum):
    """Why a detour is left as it is."""

    LOCKED = "locked"
    GROUPED = "grouped"
    ZONE = "zone"
    DIFF_PAIR = "diff pair"
    CLEARANCE = "clearance"
    CONFLICT = "conflict"
    OVERLAPPING = "overlapping"
    ARC = "arc"
    PARTLY_SELECTED = "partly selected"


@dataclass(frozen=True)
class Detour:
    """A path on `layer` between two vias of `net`, which may move to
    `to_layer`."""

    net: str
    vias: tuple[Via, Via]
    """The smaller id first."""
    path: tuple[Piece, ...]
    """The tracks on `layer` from `vias[0]` to `vias[1]`, in order, each as
    drawn."""
    joins: tuple[tuple[Piece, ...], tuple[Piece, ...]]
    """The tracks on `to_layer` with an end on each of `vias`' centres, in
    their order."""
    layer: str
    """B, an outer layer."""
    to_layer: str
    """A."""

    @cached_property
    def path_ids(self) -> frozenset[str]:
        return frozenset(p.id for p in self.path)

    @cached_property
    def track_ids(self) -> frozenset[str]:
        """The path's and every A track's."""
        return self.path_ids | {j.id for j in self.a_tracks}

    @property
    def a_tracks(self) -> tuple[Piece, ...]:
        """The A tracks at both vias."""
        return (*self.joins[0], *self.joins[1])

    @property
    def order(self) -> tuple[str, str]:
        """Its vias' ids, by which results are ordered."""
        return self.vias[0].id, self.vias[1].id


class Left(NamedTuple):
    detour: Detour
    reason: Reason


@dataclass(frozen=True)
class Found:
    """What `find` found, before the read."""

    detours: tuple[Detour, ...]
    """To judge, by `Detour.order`."""
    overlapping: tuple[Detour, ...]
    """Left, by `Detour.order`, once the read shows they are detours."""
    selected: frozenset[str] | None
    """The ids of the selected tracks, arcs and vias; None for the whole
    board."""

    @property
    def vias(self) -> list[Via]:
        """Every found detour's vias, for the read to give their contacts
        and zones (`BoardSnapshot.read`'s `selected_vias`)."""
        return [v for d in (*self.detours, *self.overlapping) for v in d.vias]

    @property
    def layers(self) -> list[str]:
        """The layers the read covers: each found detour's B and A."""
        every = (*self.detours, *self.overlapping)
        return sorted({layer for d in every for layer in (d.layer, d.to_layer)})

    @property
    def moved_tracks(self) -> list[str]:
        """The ids of each path track to judge, for the read's
        `moved_zones`."""
        return [p.id for d in self.detours for p in d.path]


class Judged(NamedTuple):
    moved: tuple[Detour, ...]
    """The detours that may move, by `Detour.order`."""
    left: tuple[Left, ...]
    """The detours left as they are, each with its reason, by
    `Detour.order`."""


def find(
    tracks: Sequence[Segment],
    arcs: Sequence[Arc],
    vias: Sequence[Via],
    selected: Collection[str] | None = None,
) -> Found:
    """The detours among the board's straight `tracks`, `arcs` and `vias`,
    walked from the vias among the ids `selected` or with a track among
    them, or from every via for None."""
    ends: dict[tuple[str, NmPoint], list[Piece]] = defaultdict(list)
    for p in (*tracks, *arcs):
        ends[p.net, p.start].append(p)
        ends[p.net, p.end].append(p)
    vias_at: dict[tuple[str, NmPoint], list[Via]] = defaultdict(list)
    for v in vias:
        vias_at[v.net, _nm(v.position)].append(v)

    def starts(via: Via) -> list[Piece]:
        """The tracks to walk from `via`: those on an outer layer it spans
        with an end on its centre, if it is the only via of its net there
        and ends there lie on more than one layer."""
        centre = _nm(via.position)
        on = ends[via.net, centre]
        if len(vias_at[via.net, centre]) != 1 or len({p.layer for p in on}) < 2:
            return []
        return [p for p in on if p.layer in OUTER_COPPER and via.reaches(p.layer)]

    def walk(v1: Via, start: Piece) -> tuple[Via, list[Piece]] | None:
        """The far via and the path from `v1` along `start`, on B: each
        joint exactly two track ends of the net on B, and no via."""
        path = [start]
        at = _far_end(start, _nm(v1.position))
        while not vias_at[v1.net, at]:
            onward = [p for p in ends[v1.net, at] if p.layer == start.layer]
            onward.remove(path[-1])
            if len(onward) != 1 or any(p is onward[0] for p in path):
                return None
            path.append(onward[0])
            at = _far_end(onward[0], at)
        here = vias_at[v1.net, at]
        if len(here) != 1 or here[0] is v1 or not here[0].reaches(start.layer):
            return None
        return here[0], path

    def detour(v1: Via, v2: Via, path: list[Piece]) -> Detour | None:
        """The detour of `path` between `v1` and `v2`, if each via holds an
        end on a layer A they both span, and nothing else but the path's
        end, and no track on A ends on both."""
        layer = path[0].layer
        rest = [
            [p for p in ends[v.net, _nm(v.position)] if p is not own]
            for v, own in ((v1, path[0]), (v2, path[-1]))
        ]
        first, second = ({p.layer for p in on} - {layer} for on in rest)
        common = [a for a in first & second if v1.reaches(a) and v2.reaches(a)]
        if len(common) != 1 or len(first | second) != 1:
            return None
        if any(p.layer == layer for on in rest for p in on):
            return None
        joins = (tuple(rest[0]), tuple(rest[1]))
        if {p.id for p in joins[0]} & {p.id for p in joins[1]}:
            return None
        if v2.id < v1.id:
            return Detour(
                v1.net,
                (v2, v1),
                tuple(reversed(path)),
                (joins[1], joins[0]),
                layer,
                common[0],
            )
        return Detour(v1.net, (v1, v2), tuple(path), joins, layer, common[0])

    chosen = None if selected is None else frozenset(selected)
    found: dict[tuple[str, str, str, frozenset[str]], Detour] = {}
    for via in vias:
        # A path selected without its vias is found too, so it is left as
        # partly selected rather than not found.
        if (
            chosen is not None
            and via.id not in chosen
            and not any(p.id in chosen for p in ends[via.net, _nm(via.position)])
        ):
            continue
        for start in starts(via):
            if (walked := walk(via, start)) and (d := detour(via, *walked)):
                found.setdefault((*d.order, d.layer, d.path_ids), d)
    detours = sorted(found.values(), key=lambda d: d.order)
    over = _overlapping(
        detours
        if chosen is None
        else [d for d in detours if {v.id for v in d.vias} | d.path_ids <= chosen]
    )
    return Found(
        tuple(d for d in detours if d not in over),
        tuple(d for d in detours if d in over),
        chosen,
    )


def _nm(position: Point2) -> NmPoint:
    """A via's centre in the integer nanometres it was read in."""
    return round(position[0] * NM_PER_MM), round(position[1] * NM_PER_MM)


def _far_end(piece: Piece, at: NmPoint) -> NmPoint:
    """The end of `piece` that is not `at`."""
    return piece.end if piece.start == at else piece.start


def _overlapping(detours: Sequence[Detour]) -> list[Detour]:
    """Those of `detours` that share a via with another, or whose path is
    another's A track, or one of whose A tracks is another's path."""
    by_via = Counter(v.id for d in detours for v in d.vias)
    joins = {j.id for d in detours for j in d.a_tracks}
    paths = {i for d in detours for i in d.path_ids}
    return [
        d
        for d in detours
        if any(by_via[v.id] > 1 for v in d.vias)
        or d.path_ids & joins
        or any(j.id in paths for j in d.a_tracks)
    ]


def judge(
    found: Found,
    snapshot: BoardSnapshot,
    *,
    nets: Collection[str],
    clearances: Clearances,
    grouped: Collection[str] = frozenset(),
) -> Judged:
    """Which of `found` may move, by `snapshot`, read for `found`'s layers,
    vias and moved tracks. `nets` are the board's net names, which tell its
    diff pairs, and `grouped` the ids of the members of its groups and
    tuning patterns, at any depth (`snapshot.grouped_ids`). A detour that
    is not one after all is in neither result."""
    left = [
        Left(d, Reason.OVERLAPPING)
        for d in found.overlapping
        if _is_detour(d, snapshot)
    ]
    candidates: list[Detour] = []
    for d in found.detours:
        if not _is_detour(d, snapshot):
            continue
        reason = _reason(d, snapshot, found.selected, nets, grouped)
        if reason is None:
            candidates.append(d)
        else:
            left.append(Left(d, reason))
    layers = _MovedTo(snapshot, clearances)
    clear = [d for d in candidates if layers.clear(d)]
    left += [Left(d, Reason.CLEARANCE) for d in candidates if d not in clear]
    conflicting = layers.conflicting(clear)
    left += [Left(d, Reason.CONFLICT) for d in conflicting]
    return Judged(
        tuple(d for d in clear if d not in conflicting),
        tuple(sorted(left, key=lambda k: k.detour.order)),
    )


def _is_detour(detour: Detour, snapshot: BoardSnapshot) -> bool:
    """Whether nothing else of its net needs either via or touches the
    path on B.

    A via's contacts count every same-net track whose copper reaches its
    ring, so every track of the detour and the partner via are exempt, and
    so is a track on A whose copper meets one of that via's A tracks, which
    keeps it connected once the via goes."""
    on_a = {t.id: t for t in snapshot.tracks[detour.to_layer]}
    for k, via in enumerate(detour.vias):
        partner = detour.vias[1 - k].id
        joins = [on_a[j.id] for j in detour.joins[k]]
        for contact in snapshot.via_contacts[via.id]:
            track = contact.track_id
            if contact.via_id == partner or (track in detour.track_ids):
                continue
            if track not in on_a or not any(_meet(on_a[track], j) for j in joins):
                return False
    return not _path_touched(detour, snapshot)


def _meet(a: Track, b: Track) -> bool:
    """Whether the copper of `a` and `b` meets."""
    gap = touching_line(a.centreline).distance(touching_line(b.centreline))
    return gap <= (a.width + b.width) / 2


def _path_touched(detour: Detour, snapshot: BoardSnapshot) -> bool:
    """Whether same-net copper on B other than the path's own tracks and
    the detour's vias touches a path track's copper: a track, a via, a pad
    or a copper shape. Moving the path would drop that connection."""
    layer = detour.layer
    own = {v.id for v in detour.vias}
    others: list[tuple[BaseGeometry, float]] = [
        *(
            (touching_line(t.centreline), t.width / 2)
            for t in snapshot.tracks[layer]
            if t.net == detour.net and t.id not in detour.path_ids
        ),
        *(
            (Point(v.position), v.diameter / 2)
            for v in snapshot.vias
            if v.net == detour.net and v.reaches(layer) and v.id not in own
        ),
        *(
            (p.shape, 0.0)
            for p in snapshot.pads[layer]
            if p.net == detour.net and p.shape is not None
        ),
        *((g.geometry, 0.0) for g in snapshot.graphics[layer] if g.net == detour.net),
    ]
    if not others:
        return False
    geometries = np.empty(len(others), dtype=object)
    geometries[:] = [g for g, _ in others]
    reach = np.array([r for _, r in others])
    for t in snapshot.tracks[layer]:
        if t.id not in detour.path_ids:
            continue
        line = touching_line(t.centreline)
        gaps: FloatArray = shapely.distance(line, geometries)  # pyright: ignore[reportUnknownMemberType]
        if bool((gaps <= reach + t.width / 2).any()):
            return True
    return False


def _reason(
    detour: Detour,
    snapshot: BoardSnapshot,
    selected: frozenset[str] | None,
    nets: Collection[str],
    grouped: Collection[str],
) -> Reason | None:
    """Why `detour` may not move, clearance aside, or None."""
    vias = {v.id for v in detour.vias}
    if selected is not None and not (vias | detour.path_ids) <= selected:
        return Reason.PARTLY_SELECTED
    if any(isinstance(p, Arc) for p in detour.path):
        return Reason.ARC
    if any(i in grouped for i in vias | detour.path_ids) or any(
        p.held for p in detour.path
    ):
        return Reason.GROUPED
    if any(v.locked for v in detour.vias) or any(p.locked for p in detour.path):
        return Reason.LOCKED
    if in_diff_pair(detour.net, nets):
        return Reason.DIFF_PAIR
    if any(snapshot.via_zones[v] for v in vias) or any(
        snapshot.moved_zones[p.id] for p in detour.path
    ):
        return Reason.ZONE
    return None


class _MovedTo:
    """The layers detours move to, for judging the moved paths' clearance:
    each layer sliced once, its items held once in Rust, and one static
    field per layer, net and width."""

    def __init__(self, snapshot: BoardSnapshot, clearances: Clearances) -> None:
        self.snapshot = snapshot
        self.clearances = clearances
        self._layers: dict[str, tuple[LayerSnapshot, Board]] = {}
        self._fields: dict[tuple[str, str, int], Obstacles] = {}

    def _layer(self, name: str) -> tuple[LayerSnapshot, Board]:
        if name not in self._layers:
            sliced = self.snapshot.slice(name, ())
            self._layers[name] = sliced, board_items([sliced], ())
        return self._layers[name]

    def _field(self, layer: str, net: str, width: int) -> Obstacles:
        key = layer, net, width
        if key not in self._fields:
            sliced, board = self._layer(layer)
            self._fields[key] = build_obstacles(
                sliced,
                net,
                width / NM_PER_MM,
                edge_clearance=self.clearances.edge,
                hole_clearance=self.clearances.hole,
                board=board,
            )
        return self._fields[key]

    def clear(self, detour: Detour) -> bool:
        """Whether every path track, moved to A, keeps clearance to the
        static field there, as the start check judges it."""
        by_width: dict[int, list[Segment]] = defaultdict(list)
        for p in _straight(detour):
            by_width[p.width].append(p)
        return all(
            bool(
                self._field(detour.to_layer, detour.net, width)
                .segments_clear(*_mm_ends(tracks), START_TOLERANCE)
                .all()
            )
            for width, tracks in by_width.items()
        )

    def conflicting(self, detours: Sequence[Detour]) -> list[Detour]:
        """Those of `detours` whose moved path comes inside the clearance of
        another's of a different net on the same layer, both half widths
        and the larger netclass clearance (`track_inflation`), by more than
        the start tolerance."""
        found: set[tuple[str, str]] = set()
        for a, b in combinations(detours, 2):
            if a.net == b.net or a.to_layer != b.to_layer:
                continue
            layer = self._layer(a.to_layer)[0]
            if any(
                _line(pa).distance(_line(pb))
                < track_inflation(
                    pa.width / NM_PER_MM,
                    layer.clearance(a.net),
                    pb.width / NM_PER_MM,
                    layer.clearance(b.net),
                )
                - START_TOLERANCE
                for pa in _straight(a)
                for pb in _straight(b)
            ):
                found |= {a.order, b.order}
        return [d for d in detours if d.order in found]


def _straight(detour: Detour) -> list[Segment]:
    """The path's tracks, all straight once a path holding an arc is
    left."""
    return [p for p in detour.path if isinstance(p, Segment)]


def _mm_ends(tracks: Iterable[Segment]) -> tuple[FloatArray, FloatArray]:
    """The starts and ends of `tracks`, mm."""
    listed = list(tracks)
    starts = np.array([t.start for t in listed], dtype=float) / NM_PER_MM
    ends = np.array([t.end for t in listed], dtype=float) / NM_PER_MM
    return starts, ends


def _line(track: Segment) -> LineString | Point:
    """`track`'s centreline, mm, a zero-length one as its point."""
    start, end = ((x / NM_PER_MM, y / NM_PER_MM) for x, y in (track.start, track.end))
    return touching_line(LineString([start, end]))
