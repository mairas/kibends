"""Decide which selected vias may move with the chains they join.

Each chain end belongs to at most one selected via: one of its net that
reaches its layer and on whose centre the end lies, the smaller id among
vias stacked there (`end_owner`, `owned_ends`). Selected copper that
overlaps a via's ring off its centre reaches the centre through a stub
(`chain.split_chains`), so every connection between a selected track and a
via that moves is an end on its centre: a track no stub fits touches the
via off its centre, which keeps the via fixed unless the selection joins
that track to it otherwise (below), and then connects to it at a point
there. Locked vias and those of a diff pair own ends
too. A via that moves carries the ends it owns;
one that stays pins them, and they pin other chains as copper standing
still does (`chain_cuts`); no other via carries them.

A selected via moves only when it is unlocked, not on a net of a diff pair
(`pairs.in_diff_pair`: KiCad's naming rule, with the other net on the
board, whether or not the selection pairs its tracks), every copper item
of its net, zones aside, that touches it on a layer it spans, its ring or
the copper of an end it owns on that layer, is joined to it, it keeps
every layer a selected track touches it on, and either it owns an end or
a zone of its net reaches it. Joined copper is a selected via, or a track
of a chain, that the graph of the chains and the selected vias connects to
it, an edge joining each chain to the owner of each of its ends, to each
selected via that may not move (`may_move`) of its net, reaching its
layer, on whose centre it has a vertex, and to each chain of its layer and
net that shares an end with it (`Joins`): each edge is a connection the
run keeps whatever moves, since a via that moves carries the ends it owns,
one that stays pins them, one that may not move cuts no chain and pins the
vertex on its centre, and ends that meet stay one point. Unselected and
locked tracks, pads, copper shapes and unselected vias are never joined.
It keeps a layer when it owns an end of a chain on it or a zone of its net
reaches it there; else it could slide
off a track that touches it and be left joining one layer. Only a track
that gets no stub, a selected group's, can touch it so: a selected track
that reaches its ring gets a stub to its centre, and one that reaches only
the copper of an end it owns does so on that end's layer, since an end on
its centre joins no track and stays there (`chain.split_chains`). A via
held so names that track and layer in its debug line, apart from the copper that
is not joined to it.
Vias of one net set close together, which touch each other and the tracks
ending at their neighbours, move so, each on its own; a track ending at
one whose copper reaches a neighbour's ring reaches its centre through a
stub. One end is enough:
a pad's fan-out via moves along its track toward the pad. One with no end
is a stitching via, which carries no chain and moves only where other
copper crowds it.
Through, blind, buried and micro vias move alike, each on the layers of its
span: copper on a layer it does not reach neither moves with it nor holds
it (`owned_ends`, `snapshot.Via.reaches`). A chain that runs through a
via that may move, with a vertex on its centre, is cut there into two
chains that end at it (`chain_cuts`), which it then owns; a selected
track whose centreline passes its centre has a vertex there
(`chain.split_chains`), and one whose copper passes it off its centre a
stub to the centre. A via that moves stays inside the zones of its net whose
region reaches its ring, taken together on each layer where one does
(`zone_unions`): its centre stays inside the region of one of them by that
zone's margin (`ViaZone.margin`), or inside the union of their regions by
the largest of their margins, so that the next refill reconnects it
through one of them.
One whose centre does not start so, and may be connected only now, stays
fixed, with a debug line naming the zones and layers. One that starts
closer to other nets' copper than the zone's clearance and the
margin is left to the optimizer, which moves it out as it moves any via
starting inside the clearances it keeps; it refuses only a start inside
the netclass, hole and edge rules (`inside`). Every other selected via
stays fixed,
with a debug line naming the reason, and holds the chains it touches like
an unselected via: a chain vertex on its centre stays there
(`chain.AnchoredCopper`).

Every via is a ground via, on one of the run's ground nets, or a regular
one, on any other net (`ViaInput.ground`, `StaticVia`). One rule,
`pair_kind`, says how two vias whose spans overlap interact in the
optimizer's pairwise term (`via_pairs`). A ground via and a regular one, or
two ground vias of different ground nets, are a pair of two nets
(`pairs_with`); the vias standing still that a moving via so pairs with
are held apart from its field (`ViaInput.static_vias`). Vias of one net
stay in its stops, which keep hole-to-hole, and when their net is a ground
net or has a copper zone (`ViaInput.spreads`) the pairwise term also has
them repel each other, so that a power plane's stitching vias spread as a
ground plane's do. A plated through-hole pad standing still is a ground pad
or a regular one by the same rule (`StaticPad`); the pairwise term takes it
for attraction and spread alone, and it stays in a moving via's field.
"""

import dataclasses
import enum
import math
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from loguru import logger
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from kibends import _core
from kibends.bursts import INSIDE_TOLERANCE
from kibends.chain import PIN_MERGE_TOLERANCE_MM, Chain, Cuts, Point2
from kibends.coords import UserFrame
from kibends.energy import ObstacleField
from kibends.obstacles import CompositeField, containment, core_via, plain_shapes
from kibends.pairs import in_diff_pair
from kibends.snapshot import (
    CarriedDisc,
    Disc,
    Via,
    ViaContact,
    ViaZone,
    ZoneUnion,
    zone_unions,
)


class ChainEnd(NamedTuple):
    chain: int
    """Index into the chains given to `movable_vias`."""
    last: bool
    """Whether it is the chain's last point rather than its first."""


@dataclass(frozen=True)
class MovableVia:
    via: Via
    ends: tuple[ChainEnd, ...]
    """The chain ends it owns among the selected vias (`owned_ends`), in
    chain order."""
    zones: tuple[ViaZone, ...]
    """The zones of its net whose region reaches its ring, which it stays
    inside taken together on each layer (`zone_unions`)."""


@dataclass(frozen=True, eq=False)
class ViaInput:
    """A moving via of a run, with the field of everything that stands still."""

    via: Via
    ends: tuple[ChainEnd, ...]
    """The chain ends that move with it, each on its centre."""
    field: ObstacleField
    """Obstacles for the via over every layer it spans, as
    `obstacles.split_via_obstacles` gives them: without the selected chains and the
    moving vias, which the optimizer adds at their current shapes."""
    clearance: float
    """Its net's netclass clearance, mm."""
    zones: tuple[ViaZone, ...] = ()
    """The zones of its net whose region reaches its ring, which it stays
    inside taken together on each layer (`containment`), and whose
    clearance it keeps from the chains and vias of other nets on their
    layers."""

    own_net: ObstacleField | None = None
    """What of its net stands still and only stops it, as `own_net_stops`
    gives it: the holes of its net's vias and plated pads, and its net's
    pads."""
    ground: bool = False
    """Whether it is on a ground net."""
    spreads: bool = False
    """Whether the pairwise term spreads it from the vias and pads of its
    net: its net is a ground net or has a copper zone."""
    static_vias: ObstacleField | None = None
    """The vias standing still that it pairs with (`pairs_with`), split out of
    `field` as `static_via_obstacles` gives them: they limit where it may
    go, and the optimizer's pairwise term (`via_pairs`) gives their
    energy."""
    own_vias: tuple[Via, ...] = dataclasses.field(kw_only=True)
    """The vias of its net that stand still, whose holes `own_net` keeps
    hole-to-hole from its own (`obstacles.own_net_vias`): the start check
    names them. Required, so that whoever builds the via says which."""
    build_rules_copper: Callable[[], ObstacleField] | None = None
    """What builds `rules_copper` for a via with zones; None for one
    without, whose `rules_copper` is `copper`."""

    @cached_property
    def rules_copper(self) -> ObstacleField:
        """`copper` built without `zones`, by the netclass, hole and edge
        rules alone: what the start check judges the via by (`inside`),
        since the zones' clearance and margin are the optimizer's, for the
        refill to reconnect the via, and no rule KiCad's DRC checks. Built
        when first read, since only a via starting inside its copper's
        clearance is judged so."""
        if self.build_rules_copper is None:
            return self.copper
        return self.build_rules_copper()

    @cached_property
    def stop_parts(self) -> tuple[ObstacleField | None, ObstacleField | None]:
        """`stops` in its two parts, each None where it has none: the
        outside of where its zones connect it, and `own_net`. The checks
        judge them apart, so that a via inside one is still kept out of the
        other."""
        return containment(self.zones), self.own_net

    @cached_property
    def stops(self) -> ObstacleField | None:
        """What stands still and only stops it, without repelling it: the
        outside of where its zones, taken together on each layer, connect it
        (`containment`) and `own_net`."""
        parts = [f for f in self.stop_parts if f is not None]
        return CompositeField(parts) if parts else None

    @cached_property
    def copper(self) -> ObstacleField:
        """What stands still that it keeps its clearance from: `field` and
        `static_vias`, as `field` unsplit; what only stops it is `stops`."""
        if self.static_vias is None:
            return self.field
        return CompositeField([self.field, self.static_vias])


class StaticVia(NamedTuple):
    """A via of the board that is none of a run's moving vias, standing
    still, and its class."""

    via: Via
    ground: bool
    """Whether it is on a ground net."""
    clearance: float
    """Its net's netclass clearance, mm."""


class StaticPad(NamedTuple):
    """A plated through-hole pad standing still, as the pairwise term takes
    it."""

    position: Point2
    """Its centre, mm."""
    drill: float
    """The diameter of its hole's round ends, mm (`snapshot.Pad.drill`)."""
    net: str
    ground: bool
    """Whether it is on a ground net."""
    clearance: float
    """Its net's netclass clearance, mm."""
    slot: Point2 = (0.0, 0.0)
    """Half its slot's segment, mm (`snapshot.Pad.slot`); none for a round
    drill."""


class PairKind(enum.IntEnum):
    """How two vias interact in the optimizer's pairwise term
    (`via_pairs`)."""

    RETURN = 0
    """A ground via and a regular one: attraction and the full obstacle
    term."""
    GROUNDS = 1
    """Ground vias of two ground nets: the full obstacle term."""
    SPREAD = 2
    """Vias of one net that spreads (`ViaInput.spreads`): the repulsion
    alone, beyond their rings and clearance."""


def pair_kind(
    via: Via, ground: bool, spreads: bool, other: Via, other_ground: bool
) -> PairKind | None:
    """How `via` and `other`, each a ground via or not, interact in the
    pairwise term, with `spreads` telling whether `via`'s net spreads
    (`ViaInput.spreads`); None if they do not
    (`kibends_core::vias::pairs::pair_kind`)."""
    kind = _core.pair_kind(
        core_via(via), ground, spreads, core_via(other), other_ground
    )
    return None if kind is None else PairKind(kind)


def pairs_with(via: Via, ground: bool, other: StaticVia) -> bool:
    """Whether `via`, a ground via or not, pairs with `other`, standing
    still, as two vias of other nets (`pair_kind`): the pairwise term then
    gives their whole obstacle term, so `other` leaves `via`'s field."""
    # Vias of one net never pair so, whether their net spreads or not.
    kind = pair_kind(via, ground, False, other.via, other.ground)
    return kind is not None and kind is not PairKind.SPREAD


def may_move(via: Via, nets: Collection[str]) -> bool:
    """Whether `via` may move: it is unlocked and not on a net of a diff
    pair among `nets`, the board's."""
    return not via.locked and not in_diff_pair(via.net, nets)


def chain_cuts(
    cutting: Sequence[Via], selected: Sequence[Via]
) -> Callable[[str, str], Cuts]:
    """Where `cutting`, among the `selected` vias, cut the chains of a layer
    and net (`split_chains`): the copper of each of them of that net that
    reaches that layer, so that a chain with a vertex on its centre ends
    there, and the chain ends each owns among `selected` (`end_owner`),
    which it carries, pin no other chain."""
    ids = {v.id for v in cutting}

    def cuts(layer: str, net: str) -> Cuts:
        candidates = _candidates(selected, layer, net)

        def carried(end: Point2) -> bool:
            owner = end_owner(candidates, end)
            return owner is not None and owner.id in ids

        return Cuts([v.ring for v in candidates if v.id in ids], carried)

    return cuts


def end_owner(candidates: Sequence[Via], end: Point2) -> Via | None:
    """Which of `candidates`, vias of the net of a chain end at `end` that
    reach its layer, owns it: one on whose centre it lies (`carries`), the
    nearer, then the smaller id among vias stacked there, so that the order
    of `candidates` does not matter; None if it lies on no centre."""
    on = [v for v in candidates if carries(v.ring, end)]
    return min(on, key=lambda v: (math.dist(end, v.position), v.id), default=None)


def carries(ring: Disc, end: Point2) -> bool:
    """Whether a via of copper `ring` may carry a chain end at `end` on a
    layer it reaches: the end lies on its centre, to nanometre rounding.
    KiCad's drag of a via carries only the track ends there, and an end
    elsewhere inside its copper reaches the centre through a stub
    (`chain.split_chains`)."""
    return math.dist(end, ring.centre) <= PIN_MERGE_TOLERANCE_MM


def owned_ends(
    vias: Sequence[Via], chains: Sequence[Chain]
) -> dict[str, tuple[ChainEnd, ...]]:
    """By the id of each of `vias`, the ends of `chains` it owns among them
    (`end_owner`), in chain order. No end has two owners, and the owners
    depend only on the ends and `vias`, so that two extractions of one
    selection agree on the ends they share."""
    owned: dict[str, list[ChainEnd]] = {v.id: [] for v in vias}
    for k, chain in enumerate(chains):
        candidates = _candidates(vias, chain.layer, chain.net)
        for last, point in ((False, chain.points[0]), (True, chain.points[-1])):
            owner = end_owner(candidates, point)
            if owner is not None:
                owned[owner.id].append(ChainEnd(k, last))
    return {via_id: tuple(ends) for via_id, ends in owned.items()}


def _candidates(vias: Sequence[Via], layer: str, net: str) -> list[Via]:
    """The vias among `vias` that may own the ends of chains on `layer` of
    `net`: those of `net` that reach `layer`."""
    return [v for v in vias if v.net == net and v.reaches(layer)]


def carried_copper(
    vias: Sequence[Via], chains: Sequence[Chain]
) -> dict[str, tuple[CarriedDisc, ...]]:
    """By the id of each of `vias`, the copper of the chain ends it owns
    among them (`owned_ends`), which it would carry, for
    `snapshot.ViaCopper.contacts` to find what touches it: each a disc of the
    chain's half width on its centre, which a wide track's end makes larger
    than its ring, on the chain's layer alone."""
    return {
        via_id: tuple(
            CarriedDisc(
                chain.points[-1 if end.last else 0], chain.width / 2, chain.layer
            )
            for end in ends
            for chain in (chains[end.chain],)
        )
        for via_id, ends in owned_ends(vias, chains).items()
    }


def movable_vias(
    vias: Sequence[Via],
    contacts: Mapping[str, Sequence[ViaContact]],
    chains: Sequence[Chain],
    *,
    frame: UserFrame,
    zones: Mapping[str, Sequence[ViaZone]],
    nets: Collection[str],
) -> list[MovableVia]:
    """The vias among `vias` that may move, logging once at debug level why
    each other one stays, at its position in `frame`.

    `vias` are every selected via, among which each chain end has its owner
    (`owned_ends`), and `chains` the selection's chains, cut at the vias
    that may move (`chain_cuts`). `contacts` gives the same-net copper
    touching each via, or the chain ends it owns on their own layer, as
    `snapshot.ViaCopper.contacts` finds it from `carried_copper`, and `zones` the
    zones of its net whose region reaches each one's ring, which keep it
    from moving only when, on some layer, its centre does not start where
    they connect it taken together
    (`ZoneUnion.centres`). `nets` are the board's net names, which tell its
    diff pairs.
    """
    owned = owned_ends(vias, chains)
    joins = Joins(owned, chains, [v for v in vias if not may_move(v, nets)])
    movable: list[MovableVia] = []
    for via in vias:
        ends = owned[via.id]
        inside = tuple(zones.get(via.id, ()))
        unions = zone_unions(inside)
        kept = {chains[end.chain].layer for end in ends} | unions.keys()
        touching = contacts.get(via.id, ())
        # A pad or a via touching it on several layers is a contact on each.
        strangers = list(
            dict.fromkeys(c.description for c in touching if not joins.joins(c, via.id))
        )
        # Joined vias are carried or pinned with it whatever layer they
        # touch it on; a joined track only on a layer it keeps.
        sliding = list(
            dict.fromkeys(
                c.description
                for c in touching
                if c.track_id is not None
                and c.layer not in kept
                and joins.joins(c, via.id)
            )
        )
        held = any(chains[end.chain].held for end in ends)
        reason = _fixed_reason(
            via, nets, strangers, sliding, bool(ends), bool(inside), held=held
        ) or (_edge_reason(via, unions))
        if reason is None:
            for layer, union in unions.items():
                logger.debug(
                    f"Via {via.id} stays inside {_zones(union.names)} on {layer}"
                )
            movable.append(MovableVia(via, ends, inside))
        else:
            logger.debug(
                f"Via {via.id} at {frame.point(via.position)} stays fixed: {reason}"
            )
    return movable


class Joins:
    """The graph whose nodes are the chains and their owners, the selected
    vias and the pieces of copper of the footprints that may move
    (`footprints.movable_footprints`), an edge joining each chain to the
    owner of each of its ends, each chain to each selected via that may not
    move on whose centre it has a vertex, on a layer of the via's net it
    reaches, and the chains of one layer and net that share an end:
    connections the run keeps whatever moves, since a via or a piece that
    moves carries the ends it owns, one that stays pins them, a via that may
    not move cuts no chain and pins the vertex on its centre
    (`chain.AnchoredCopper`), and ends that meet stay one point, pinned
    there, carried together or moving together as a junction's. It answers
    only whether copper is joined; the layers a via keeps are
    `movable_vias`'s to judge."""

    def __init__(
        self,
        owned: Mapping[str, Sequence[ChainEnd]],
        chains: Sequence[Chain],
        staying: Sequence[Via],
    ) -> None:
        """The graph of `chains` and their owners, by id in `owned` with
        the ends each owns, of which `staying` are the selected vias that may
        not move."""
        links: dict[int | str, list[int | str]] = defaultdict(list)
        for owner, ends in owned.items():
            for end in ends:
                links[owner].append(end.chain)
                links[end.chain].append(owner)
        for k, chain in enumerate(chains):
            for via in _candidates(staying, chain.layer, chain.net):
                if any(carries(via.ring, p) for p in chain.points):
                    links[via.id].append(k)
                    links[k].append(via.id)
        meeting: dict[tuple[str, str, Point2], list[int]] = defaultdict(list)
        for k, chain in enumerate(chains):
            for p in dict.fromkeys((chain.points[0], chain.points[-1])):
                meeting[chain.layer, chain.net, p].append(k)
        for at in meeting.values():
            for a, b in pairwise(at):
                links[a].append(b)
                links[b].append(a)
        # Each node's connected part, named by one of its owners.
        self._part: dict[int | str, str] = {}
        for owner in owned:
            if owner in self._part:
                continue
            self._part[owner] = owner
            reached: list[int | str] = [owner]
            while reached:
                for node in links[reached.pop()]:
                    if node not in self._part:
                        self._part[node] = owner
                        reached.append(node)
        self._chains_of: dict[str, list[int]] = defaultdict(list)
        for k, chain in enumerate(chains):
            for s in chain.segment_ids:
                self._chains_of[s].append(k)

    def joins(self, contact: ViaContact, via_id: str) -> bool:
        """Whether the graph joins `contact`, copper touching the via
        `via_id` or an end it owns, to it: a selected via joined to it, or a
        track one of whose chains is joined to it."""
        here = self._part[via_id]
        if contact.track_id is None:
            return contact.via_id is not None and self._part.get(contact.via_id) == here
        return any(
            self._part.get(k) == here for k in self._chains_of.get(contact.track_id, [])
        )

    def joins_chain(self, chain: int, owner: str) -> bool:
        """Whether the graph joins the chain of index `chain` to `owner`."""
        return self._part.get(chain) == self._part[owner]


def _fixed_reason(
    via: Via,
    nets: Collection[str],
    strangers: Sequence[str],
    sliding: Sequence[str],
    ended: bool,
    zoned: bool,
    *,
    held: bool,
) -> str | None:
    """Why `via` stays fixed, or None. `strangers` is the copper touching it
    that is not joined to it, `sliding` the joined tracks touching it on a
    layer it does not keep."""
    if via.locked:
        return "it is locked"
    if in_diff_pair(via.net, nets):
        return f"it is on {via.net}, a net of a diff pair"
    if held:
        return "a track of a selected group ends at it"
    touches: list[str] = []
    if strangers:
        verb = "connects" if len(strangers) == 1 else "connect"
        touches.append(f"{', '.join(strangers)} {verb} to it")
    if sliding:
        verb = "touches" if len(sliding) == 1 else "touch"
        touches.append(
            f"{', '.join(sliding)} {verb} it on a layer where no selected chain"
            " ends at it and no zone of its net reaches it"
        )
    if touches:
        return "; ".join(touches)
    if not ended and not zoned:
        return "no selected track ends at it and no zone of its net reaches it"
    return None


def _edge_reason(via: Via, unions: Mapping[str, ZoneUnion]) -> str | None:
    """Why `via` cannot stay inside its zones: on some layer, its centre
    does not start where they connect it taken together, by layer in
    `unions`."""
    centre = Point(via.position)
    edges: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for layer, union in unions.items():
        if _depth(union.centres, centre) < -INSIDE_TOLERANCE:
            edges[union.names].append(layer)
    if not edges:
        return None
    named = (
        f"{_zones(names)} on {' and '.join(layers)}" for names, layers in edges.items()
    )
    return f"it sits at the edge of {'; '.join(named)}"


def _zones(names: Sequence[str]) -> str:
    return f"{'zone' if len(names) == 1 else 'zones'} {' and '.join(names)}"


def _depth(area: BaseGeometry, point: Point) -> float:
    """How far `point` lies inside `area`, negative outside it, as the
    containment field judges it (`_core.zone_depth`)."""
    at = np.array([[point.x, point.y]])
    return float(_core.zone_depth(plain_shapes([area]), at)[0])
