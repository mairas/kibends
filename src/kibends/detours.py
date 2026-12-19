"""Finding layer-change detours, and judging which of them may move.

A detour is a path of tracks on an outer layer B between two vias of its
net, where each via spans B and another layer A, and holds on its centre
the path's end on B and at least one track end on A; and each joint of
the path is exactly two track ends of the net on B. Unhop moves the path
to A as drawn and deletes its vias, so the path's ends meet the A tracks
end to end at the former via centres; a via other copper of the net needs
stays, and the moved path's end meets it on A. At least one via goes.

`find` works before the board read, on every track, arc and via in
integer nanometres, so that ends match exactly; it does not go through
`chain.split_chains`, which cuts at vias and splits at width changes. The
walk (`_Walker`) starts from each via alone on its centre with track ends
there on more than one layer, in a selection run from those that are
selected or whose tracks are, and goes along each of their tracks on an
outer layer to the next via. The walked path is a hop when both vias hold
ends on one layer A they both span and no track on A ends on both
(`_Walker.hop`); a hop found from both of its vias is kept once. Every hop
is judged, whatever else its vias hold. `Found` keeps the walker, which
holds the whole board's copper, for `judge` to walk on.

`judge` works on the board as read for the found detours' layers and vias
(`Found.layers`, `Found.vias`, `Found.moved_tracks`). A via stays
(`_Needs`, `Detour.kept`) where same-net copper other than the detour's own
tracks and the partner via touches it, unless that copper, a track or a
pad, meets on A one of the via's A tracks or a moved path, and so stays
connected once the via goes. So a track end on B or on a third layer keeps
the via, and so does the path of another detour that leaves it on B,
unless that detour moves too, to the same A (`_alongside`). `judge` first
drops what is not a detour after all: one both of whose vias stay even
where every detour sharing them moves, and one whose path's copper
touches same-net copper on B other than its own tracks, since moving it
would drop that connection, but for copper that reaches either via's ring,
which is that via's contact and keeps it (`_path_touched`). Then it
leaves, with a reason, what may not move (`_reason`): a partly selected
detour, a path holding an arc, a grouped or locked item, a diff-pair net,
a via a zone of its net reaches or a path such a zone meets on B ("zone").
Then comes clearance on A (`_MovedTo`): a path whose copper there would
come inside a clearance of the static field by more than the start check
allows (`inside.START_TOLERANCE`) is left, and so are both of two moved
paths of different nets on one layer that would come inside each other's
clearance ("conflict"), so that the result does not depend on order.

The choice comes last, among the detours still to move (`_shorter_first`):
by path length, ties by `Detour.order`, each moves unless it shares a via
with one taken whose path is not alongside it there, and is then left
("beside a moved detour"). Hops in a row give those: their paths are on
each other's A layer at the via, so the path left meets the moved one end
to end, and of three in a row whose outer paths are the shorter, both
outer ones move. On four layers, two paths on B from one via may go to
different A layers; where the one moved keeps the via, the one left is
still a detour. Detours alongside at a via
may all move; the via goes when every path on B there moves and nothing
else needs it. While one is weighed, one alongside it not taken yet counts
as staying, and so keeps the via they share; so one left since both its
vias stay ("both vias stay"), or since both ends continue (below), is
weighed again against every one taken since, in the same order, round
after round. A round that takes none weighs those left in groups linked
through the vias they share alongside (`_together`): each with its whole
group moving, those that may not then leave the group until none does,
and the first group left that is not empty moves; the rounds go on. Each
round and group only adds to those taken, so it ends, and paths alongside
that may move together all move, whichever is shorter.

A detour moves only where an end of its moved path is open
(`_Walker.open`), so that the next run cannot move it back; else it is
left ("both ends continue"). The end at a kept via is open when the via
holds no track end on a layer other than A but the moved paths. The end at
a deleted via is open unless the tracks on A at its centre, the moved paths
aside, are exactly one, which walks on A, each joint two track ends, to a
via holding a track end on another layer, along a path that is no hop left
for a reason that lasts into the next run (`_LASTING`: clearance, a lock, a
group, an arc, a diff pair or a zone), nor one dropped since same-net
copper touches it (`_path_touched`). A hop needs a path between two
vias that both hold ends on another layer, so past an open end, a
junction, a dead end or a via with ends on A alone, no later run finds a
hop holding the moved tracks; past such a left or touched hop, the next
run finds the moved path and the left one as one path, which holds the
left one's tracks or meets that copper, and so stays too. A left hop's
clearance lasts but where the same run moves the other net's copper in its
way: the next run may then move the joined path and delete two more vias.
A hop left for another reason (partly selected, conflict, both vias
stay, both ends continue) or no hop at all closes the end. The walks see
the board as read, which is conservative: the run deletes vias only where
a walk would stop anyway. Which vias stay is found again against every
detour taken, in any round or group, which only lets more go, so an open
end stays open. Of an A
path from V4 to V2 and a B path from V2 to V1 where V1 holds another track
on B, the shorter B path would leave one A route from V4 to V1, a hop
again; its ends both continue, so it is left and the A path moves to B
instead. Each move deletes a via and unhop adds none, so repeated runs
end.

A detour left is listed unless a moved one deletes a via they share, or
keeps it and lands its path there on the left one's layer, and the via
then holds no track end on another layer but the moved paths, so that it
is no detour after the run (`_gone`).

One pass: each detour is judged against the board as read, so a nested
detour, a path blocked by copper the same run removes, or one whose ends
continue to vias the same run deletes, is found by a second run.
"""

import enum
import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, replace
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
    BOTH_ENDS_CONTINUE = "both ends continue"
    ARC = "arc"
    PARTLY_SELECTED = "partly selected"
    BESIDE_MOVED = "beside a moved detour"
    BOTH_VIAS_STAY = "both vias stay"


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
    kept: frozenset[str] = frozenset()
    """The ids of its vias that stay, since other copper of its net needs
    them (`judge`)."""

    @property
    def deleted(self) -> tuple[Via, ...]:
        """The vias the move deletes."""
        return tuple(v for v in self.vias if v.id not in self.kept)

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


_LASTING = frozenset(
    {
        Reason.CLEARANCE,
        Reason.LOCKED,
        Reason.GROUPED,
        Reason.ARC,
        Reason.DIFF_PAIR,
        Reason.ZONE,
    }
)
"""The reasons a detour left keeps on the next run, whatever else is
around its path, but for other copper the same run moves away."""


class Left(NamedTuple):
    detour: Detour
    reason: Reason


class _Walker:
    """The board's straight tracks, arcs and vias, their ends and vias by
    net and point, to walk along."""

    def __init__(
        self, tracks: Sequence[Segment], arcs: Sequence[Arc], vias: Sequence[Via]
    ) -> None:
        self.vias = tuple(vias)
        self._ends: dict[tuple[str, NmPoint], list[Piece]] = defaultdict(list)
        for p in (*tracks, *arcs):
            self._ends[p.net, p.start].append(p)
            self._ends[p.net, p.end].append(p)
        self._vias: dict[tuple[str, NmPoint], list[Via]] = defaultdict(list)
        for v in self.vias:
            self._vias[v.net, _nm(v.position)].append(v)

    def ends_at(self, via: Via) -> list[Piece]:
        """The tracks with an end on `via`'s centre."""
        return self._ends[via.net, _nm(via.position)]

    def starts(self, via: Via) -> list[Piece]:
        """The tracks to walk from `via`: those on an outer layer it spans
        with an end on its centre, if it is the only via of its net there
        and ends there lie on more than one layer."""
        on = self.ends_at(via)
        if (
            len(self._vias[via.net, _nm(via.position)]) != 1
            or len({p.layer for p in on}) < 2
        ):
            return []
        return [p for p in on if p.layer in OUTER_COPPER and via.reaches(p.layer)]

    def walk(self, v1: Via, start: Piece) -> tuple[Via, list[Piece]] | None:
        """The far via and the path from `v1` along `start`, on its layer:
        each joint exactly two track ends of the net there, and no via."""
        path = [start]
        at = _far_end(start, _nm(v1.position))
        while not self._vias[v1.net, at]:
            onward = [p for p in self._ends[v1.net, at] if p.layer == start.layer]
            onward.remove(path[-1])
            if len(onward) != 1 or any(p is onward[0] for p in path):
                return None
            path.append(onward[0])
            at = _far_end(onward[0], at)
        here = self._vias[v1.net, at]
        if len(here) != 1 or here[0] is v1 or not here[0].reaches(start.layer):
            return None
        return here[0], path

    def hop(self, v1: Via, v2: Via, path: list[Piece]) -> Detour | None:
        """The hop of `path` between `v1` and `v2`, if both vias hold an end
        on a layer A they both span, and no track on A ends on both."""
        layer = path[0].layer
        rest = [
            [p for p in self.ends_at(v) if p is not own]
            for v, own in ((v1, path[0]), (v2, path[-1]))
        ]
        first, second = ({p.layer for p in on} - {layer} for on in rest)
        common = sorted(a for a in first & second if v1.reaches(a) and v2.reaches(a))
        if not common:
            return None
        to_layer = common[0]
        joins = (
            tuple(p for p in rest[0] if p.layer == to_layer),
            tuple(p for p in rest[1] if p.layer == to_layer),
        )
        if {p.id for p in joins[0]} & {p.id for p in joins[1]}:
            return None
        if v2.id < v1.id:
            return Detour(
                v1.net,
                (v2, v1),
                tuple(reversed(path)),
                (joins[1], joins[0]),
                layer,
                to_layer,
            )
        return Detour(v1.net, (v1, v2), tuple(path), joins, layer, to_layer)

    def only_on(self, via: Via, layer: str, moving: Collection[str]) -> bool:
        """Whether `via` holds no track end on a layer other than `layer`
        but those of the tracks `moving`, which move to it."""
        return all(p.layer == layer or p.id in moving for p in self.ends_at(via))

    def open(
        self,
        detour: Detour,
        k: int,
        kept: bool,
        alongside: Sequence[Detour],
        blocked: Collection[frozenset[str]],
    ) -> bool:
        """Whether the moved path's end at `detour.vias[k]` is open, so that
        no later run finds a hop holding it that may move, when the via
        stays if `kept` and the detours `alongside` it there move too.
        `blocked` holds the path ids of the hops left for a `_LASTING`
        reason, and of those whose path same-net copper touches.

        A kept via is open when it holds no track end on a layer other than
        A but the paths moving. A deleted one is open unless the tracks on A
        at its centre, the moved paths aside, are exactly one, which walks
        on A (`walk`) to a via holding a track end on another layer, and
        that walked path is no hop in `blocked`: a junction, a dead end, or
        a via with ends on A alone ends the route there, and a later run
        sees the moved path and a blocked hop as one path, which holds the
        blocked tracks, or meets the copper touching them, and so cannot
        move either."""
        via = detour.vias[k]
        layer = detour.to_layer
        if kept:
            moving = detour.path_ids.union(*(d.path_ids for d in alongside))
            return self.only_on(via, layer, moving)
        joins = detour.joins[k]
        if len(joins) + len(alongside) != 1:
            return True
        far = self.walk(via, joins[0])
        return (
            far is None
            or all(p.layer == layer for p in self.ends_at(far[0]))
            or frozenset(p.id for p in far[1]) in blocked
        )


@dataclass(frozen=True)
class Found:
    """What `find` found, before the read."""

    detours: tuple[Detour, ...]
    """Every hop walked, to judge, by `Detour.order`."""
    selected: frozenset[str] | None
    """The ids of the selected tracks, arcs and vias; None for the whole
    board."""
    walker: _Walker
    """The whole board's copper, for `judge` to walk on from a moved
    path's ends."""

    @property
    def vias(self) -> list[Via]:
        """Every found detour's vias, for the read to give their contacts
        and zones (`BoardSnapshot.read`'s `selected_vias`)."""
        return [v for d in self.detours for v in d.vias]

    @property
    def layers(self) -> list[str]:
        """The layers the read covers: each found detour's B and A."""
        return sorted({layer for d in self.detours for layer in (d.layer, d.to_layer)})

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
    walker = _Walker(tracks, arcs, vias)
    chosen = None if selected is None else frozenset(selected)
    walked: dict[tuple[str, str, str, frozenset[str]], Detour] = {}
    for via in walker.vias:
        # A path selected without its vias is found too, so it is left as
        # partly selected rather than not found.
        if (
            chosen is not None
            and via.id not in chosen
            and not any(p.id in chosen for p in walker.ends_at(via))
        ):
            continue
        for start in walker.starts(via):
            if (far := walker.walk(via, start)) and (d := walker.hop(via, *far)):
                walked.setdefault((*d.order, d.layer, d.path_ids), d)
    hops = tuple(sorted(walked.values(), key=lambda d: d.order))
    return Found(hops, chosen, walker)


def _nm(position: Point2) -> NmPoint:
    """A via's centre in the integer nanometres it was read in."""
    return round(position[0] * NM_PER_MM), round(position[1] * NM_PER_MM)


def _far_end(piece: Piece, at: NmPoint) -> NmPoint:
    """The end of `piece` that is not `at`."""
    return piece.end if piece.start == at else piece.start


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
    is not one after all is in neither result; one whose path same-net
    copper touches blocks the ends of moved paths that walk to it, as one
    left for a `_LASTING` reason does."""
    needs = _Needs(snapshot, found.detours)
    left: list[Left] = []
    candidates: list[Detour] = []
    touched: set[frozenset[str]] = set()
    for d in found.detours:
        if _path_touched(d, snapshot):
            touched.add(d.path_ids)
            continue
        if needs.both(d):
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
    blocked = touched | {k.detour.path_ids for k in left if k.reason in _LASTING}
    moved, passed = _shorter_first(
        [d for d in clear if d not in conflicting], needs, found.walker, blocked
    )
    listed = [k for k in (*left, *passed) if not _gone(k.detour, moved, found.walker)]
    return Judged(moved, tuple(sorted(listed, key=lambda k: k.detour.order)))


def _shorter_first(
    detours: Sequence[Detour],
    needs: _Needs,
    walker: _Walker,
    blocked: Collection[frozenset[str]],
) -> tuple[tuple[Detour, ...], list[Left]]:
    """Those of `detours` that move, each with the vias it keeps, by
    `Detour.order`, and those left beside one moved
    (`Reason.BESIDE_MOVED`), since both their vias stay
    (`Reason.BOTH_VIAS_STAY`), or since both ends of the moved path would
    continue to a via (`Reason.BOTH_ENDS_CONTINUE`).

    Taken by path length, ties by `Detour.order`, each moves unless it
    shares a via with one taken whose path is not alongside it there
    (`_alongside`): their paths are then on each other's A layer, so the
    path left meets the moved one end to end, and it is left beside that
    one. Its vias stay against those taken and itself, one alongside not
    taken yet counting as staying; it is left where both of its vias stay
    then, or neither of its ends is open (`_Walker.open`, past the hops
    `blocked`). Those are weighed again, in the same order, against every
    one taken since, round after round. A round that takes none weighs
    them in groups alongside each other (`_together`), and takes the first
    group that may move together; once that takes none either, the rest
    are left. The vias that stay are found again against every one taken,
    which only lets more go, so an open end stays open."""
    taken: list[Detour] = []
    moving: set[frozenset[str]] = set()
    at: dict[str, list[Detour]] = defaultdict(list)

    def weigh(detour: Detour, group: Sequence[Detour]) -> Reason | None:
        """Why `detour` may not move when those taken and `group`, it
        among them, move, or None."""
        kept = needs.kept(moving | {g.path_ids for g in group}, detour)
        if len(kept) == len(detour.vias):
            return Reason.BOTH_VIAS_STAY
        if any(
            walker.open(
                detour,
                k,
                v.id in kept,
                [*at[v.id], *(g for g in group if g is not detour and v.id in g.order)],
                blocked,
            )
            for k, v in enumerate(detour.vias)
        ):
            return None
        return Reason.BOTH_ENDS_CONTINUE

    def take(group: Iterable[Detour]) -> None:
        for d in group:
            taken.append(d)
            moving.add(d.path_ids)
            for v in d.vias:
                at[v.id].append(d)

    pending = sorted(detours, key=lambda d: (_length(d), d.order))
    beside: list[Left] = []
    stayed: list[Left] = []
    while pending:
        before = len(taken)
        stayed = []
        for d in pending:
            if not all(_alongside(d, t) for v in d.vias for t in at[v.id]):
                beside.append(Left(d, Reason.BESIDE_MOVED))
            elif (reason := weigh(d, [d])) is None:
                take([d])
            else:
                stayed.append(Left(d, reason))
        if len(taken) == before:
            take(_together([k.detour for k in stayed], weigh))
            stayed = [k for k in stayed if k.detour.path_ids not in moving]
        pending = [k.detour for k in stayed] if len(taken) > before else []
    moved = (
        replace(d, kept=frozenset(needs.kept(moving, d)))
        for d in sorted(taken, key=lambda d: d.order)
    )
    return tuple(moved), [*beside, *stayed]


def _together(
    detours: Sequence[Detour],
    weigh: Callable[[Detour, Sequence[Detour]], Reason | None],
) -> list[Detour]:
    """The members of the first of the groups of `detours` alongside each
    other at the vias they share (`_linked`) that may move together: each
    is weighed with its group moving, and those that may not leave the
    group, until none does. One leaving can only keep more of the others'
    vias and close more of their ends, so those left are weighed again
    until each may move with the group as it ends. Empty where no group
    may move."""
    for group in _linked(detours):
        while group:
            staying = [d for d in group if weigh(d, group) is None]
            if len(staying) == len(group):
                return group
            group = staying
    return []


def _linked(detours: Sequence[Detour]) -> list[list[Detour]]:
    """The groups of two or more of `detours` linked through the vias they
    share with paths alongside each other (`_alongside`), in the order of
    their first members. One group's paths all leave their vias on one
    layer for one A layer."""
    at: dict[str, list[Detour]] = defaultdict(list)
    for d in detours:
        for v in d.vias:
            at[v.id].append(d)
    seen: set[frozenset[str]] = set()
    groups: list[list[Detour]] = []
    for d in detours:
        if d.path_ids in seen:
            continue
        seen.add(d.path_ids)
        group: list[Detour] = []
        todo = [d]
        while todo:
            e = todo.pop()
            group.append(e)
            for f in (f for v in e.vias for f in at[v.id]):
                if f.path_ids not in seen and _alongside(e, f):
                    seen.add(f.path_ids)
                    todo.append(f)
        if len(group) > 1:
            groups.append(group)
    return groups


def _gone(detour: Detour, moved: Sequence[Detour], walker: _Walker) -> bool:
    """Whether `detour`, left, is no detour after `moved` move: one of them
    deletes a via they share, or keeps it, lands its path there on
    `detour`'s layer, and the via then holds no track end on another layer
    (`_Walker.only_on`)."""
    moving = frozenset[str]().union(*(m.path_ids for m in moved))
    return any(
        v.id == u.id
        and (
            u.id not in m.kept
            or (m.to_layer == detour.layer and walker.only_on(u, m.to_layer, moving))
        )
        for m in moved
        for u in m.vias
        for v in detour.vias
    )


def _alongside(detour: Detour, other: Detour) -> bool:
    """Whether the paths of `detour` and `other`, which share a via, leave
    it on one layer for one A layer, so that moved together they meet
    there."""
    return (detour.layer, detour.to_layer) == (other.layer, other.to_layer)


def _length(detour: Detour) -> float:
    """The path's length, mm."""
    return sum(math.dist(p.start, p.end) for p in _straight(detour)) / NM_PER_MM


class _Needs:
    """Which vias of the detours `detours` other copper of their net
    needs, so that they stay while the paths move.

    A via's contacts count every same-net track and pad whose copper
    reaches its ring, so a detour's own tracks and the partner via are
    exempt, and so is a track or a pad whose copper on A meets one of that
    via's A tracks or a moved path there, which keeps it connected once the
    via goes: a pad on every layer it touches the via on. So are the paths
    of the detours alongside it there that move with it (`_alongside`),
    which meet it on A. Any other contact keeps the via, which joins it to
    the moved path's end on A: a track on B or on a third layer, or the
    path of a detour that does not move."""

    def __init__(self, snapshot: BoardSnapshot, detours: Iterable[Detour]) -> None:
        self.snapshot = snapshot
        self._at: dict[str, list[Detour]] = defaultdict(list)
        for d in detours:
            for v in d.vias:
                self._at[v.id].append(d)
        self._every = frozenset(d.path_ids for ds in self._at.values() for d in ds)
        self._tracks: dict[str, dict[str, Track]] = {}
        self._pads: dict[str, dict[str, BaseGeometry]] = {}
        self._moved: dict[frozenset[str], list[Track]] = {}

    def both(self, detour: Detour) -> bool:
        """Whether both of `detour`'s vias stay though every detour sharing
        them moves: then it is not a detour."""
        return all(self._needs(detour, k, self._every) for k in range(2))

    def kept(self, moving: Collection[frozenset[str]], detour: Detour) -> set[str]:
        """The ids of `detour`'s vias that stay when the detours whose path
        ids are among `moving`, it among them, move: every one of them with
        a via has to let it go."""
        return {
            v.id
            for v in detour.vias
            if any(
                self._needs(d, k, moving)
                for d in self._at[v.id]
                if d.path_ids in moving
                for k, u in enumerate(d.vias)
                if u.id == v.id
            )
        }

    def _needs(
        self, detour: Detour, k: int, moving: Collection[frozenset[str]]
    ) -> bool:
        """Whether copper needs `detour.vias[k]` when the detours whose path
        ids are among `moving` move."""
        via = detour.vias[k]
        partner = detour.vias[1 - k].id
        alongside = [
            e
            for e in self._at[via.id]
            if e.path_ids != detour.path_ids
            and e.path_ids in moving
            and _alongside(detour, e)
        ]
        exempt = detour.track_ids.union(*(e.path_ids for e in alongside))
        on_a = self._on(detour.to_layer)
        pads_on_a = self._pads_on(detour.to_layer)
        joins = [
            *(on_a[j.id] for j in detour.joins[k]),
            *(t for d in (detour, *alongside) for t in self._moved_path(d)),
        ]
        for contact in self.snapshot.via_contacts[via.id]:
            track, pad = contact.track_id, contact.pad_id
            if contact.via_id == partner or track in exempt:
                continue
            if track in on_a:
                copper = touching_line(on_a[track].centreline), on_a[track].width / 2
            elif pad in pads_on_a:
                copper = pads_on_a[pad], 0.0
            else:
                return True
            if not any(_meet(*copper, j) for j in joins):
                return True
        return False

    def _on(self, layer: str) -> dict[str, Track]:
        if layer not in self._tracks:
            self._tracks[layer] = {t.id: t for t in self.snapshot.tracks[layer]}
        return self._tracks[layer]

    def _pads_on(self, layer: str) -> dict[str, BaseGeometry]:
        if layer not in self._pads:
            self._pads[layer] = {
                p.id: p.shape for p in self.snapshot.pads[layer] if p.shape is not None
            }
        return self._pads[layer]

    def _moved_path(self, detour: Detour) -> list[Track]:
        """`detour`'s path tracks as copper on A."""
        if detour.path_ids not in self._moved:
            self._moved[detour.path_ids] = [
                Track(p.id, p.net, p.width / NM_PER_MM, LineString(_mm_points(p)))
                for p in _straight(detour)
            ]
        return self._moved[detour.path_ids]


def _meet(geometry: BaseGeometry, reach: float, track: Track) -> bool:
    """Whether copper reaching `reach` beyond `geometry` meets `track`'s."""
    gap = geometry.distance(touching_line(track.centreline))
    return gap <= reach + track.width / 2


def _path_touched(detour: Detour, snapshot: BoardSnapshot) -> bool:
    """Whether same-net copper on B other than the path's own tracks
    touches a path track's copper: a track, a via, a pad or a copper
    shape. Moving the path would drop that connection, but for copper that
    reaches either via's ring, which is that via's contact and keeps it
    (`_Needs`)."""
    layer = detour.layer
    rings = [v.ring for v in detour.vias]

    def apart(geometry: BaseGeometry, reach: float) -> bool:
        return all(geometry.distance(Point(r.centre)) > r.radius + reach for r in rings)

    candidates: list[tuple[BaseGeometry, float]] = [
        *(
            (touching_line(t.centreline), t.width / 2)
            for t in snapshot.tracks[layer]
            if t.net == detour.net and t.id not in detour.path_ids
        ),
        *(
            (Point(v.position), v.diameter / 2)
            for v in snapshot.vias
            if v.net == detour.net and v.reaches(layer)
        ),
        *(
            (p.shape, 0.0)
            for p in snapshot.pads[layer]
            if p.net == detour.net and p.shape is not None
        ),
        *((g.geometry, 0.0) for g in snapshot.graphics[layer] if g.net == detour.net),
    ]
    others = [(g, r) for g, r in candidates if apart(g, r)]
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


def _mm_points(track: Segment) -> list[Point2]:
    """`track`'s start and end, mm."""
    return [(x / NM_PER_MM, y / NM_PER_MM) for x, y in (track.start, track.end)]


def _line(track: Segment) -> LineString | Point:
    """`track`'s centreline, mm, a zero-length one as its point."""
    return touching_line(LineString(_mm_points(track)))
