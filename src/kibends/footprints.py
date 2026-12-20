"""Decide which selected footprints move as rigid bodies, and the chain
ends each carries.

A footprint that moves is a body carrying everything it holds: its pads,
its copper shapes, and the chain ends on its pads (`owned_ends`). The
chains are cut at the pads of every candidate (`pad_cuts`,
`chain.Cuts.pads`), and each end on such a pad's anchor or connection
point (`chain.Chain.pad_ends`) belongs to one pad: of the candidates' pads
of its layer and net, one whose copper its copper reaches, on whose anchor
it lies, else the nearest anchor, then the smaller id, so that the order of
the footprints does not matter.

The candidates are the selected footprints. One moves only when kibends can
carry everything it holds and nothing else holds it (`movable_footprints`);
every other stays fixed, with its reason logged at debug and returned for
the report:

- It is locked or in a group, or holds a group of its own, which KiCad's
  update from its message drops.
- It holds a child the commit does not carry (`CARRIED`: fields and texts,
  pads, shapes and 3D models), such as a zone, a rule area, a text box or a
  kind kipy cannot read; copper text, which KiCad renders, the dedicated
  fields on a copper layer included; a shape on the board's edge layer,
  which would move the board's outline; or a drilled pad.
- It holds no copper, or copper kibends does not model, such as a bezier
  copper shape, which the snapshot reads no copper for.
- A chain whose end it would carry stays as drawn, being a selected
  group's, or holds a coupled section of a diff pair, whose ends the
  optimizer carries none of (`pair_layout.coupled_chains`).
- Same-net copper touches a piece of its copper, where the two outlines
  meet on a layer, a track's grown by its half width, as pinning measures
  (`chain.split_chains`). A piece is its pads and copper shapes whose
  copper overlaps, with the copper of the chain ends those pads carry,
  which joins to the piece what it reaches; a shape that reaches neither a
  pad nor such an end is a piece of its own, carrying nothing (`_pieces`).
  The touching copper is an unselected track, a via of any kind, a via in
  one of its pads included, as under an exposed pad, another footprint's
  pad or copper shape, a copper shape of the board, or a selected chain
  that the graph of the chains and their owners, each piece an owner of
  the ends its pads carry (`vias.Joins`), does not join to that piece: a
  moving piece carries only its own ends, so the run would not keep that
  contact.

The start clearance, which needs the optimizer's fields, is the run's to
judge (`run`), with the same log line (`stays`).
"""

import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import NamedTuple

import shapely
from kipy.proto.board.board_types_pb2 import (
    BoardGraphicShape,
    BoardLayer,
    BoardText,
    Field,
    Footprint3DModel,
    Zone,
    ZoneType,
)
from kipy.proto.board.board_types_pb2 import (
    Pad as PadProto,
)
from kipy.util.board_layer import canonical_name
from loguru import logger
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry

from kibends.chain import NO_CUTS, AnchoredCopper, Chain, Cuts, Point2
from kibends.snapshot import Footprint, Graphic, LayerSnapshot, Pad, Via, pad_copper
from kibends.vias import ChainEnd, Joins, may_move
from kibends.vias import owned_ends as via_ends

CARRIED = frozenset(
    m.DESCRIPTOR.full_name
    for m in (Field, BoardText, PadProto, BoardGraphicShape, Footprint3DModel)
)
"""The kinds of child the commit carries with a footprint, by full name:
fields and texts, pads, shapes and 3D models."""

EDGE_LAYER = canonical_name(BoardLayer.BL_Edge_Cuts)


class MovableFootprint(NamedTuple):
    footprint: Footprint
    ends: tuple[ChainEnd, ...]
    """The chain ends it carries (`owned_ends`), in chain order."""


class FixedFootprint(NamedTuple):
    footprint: Footprint
    reason: str


class Judged(NamedTuple):
    """The candidates judged, each in the order given."""

    movable: list[MovableFootprint]
    fixed: list[FixedFootprint]


def pad_cuts(
    moving: Collection[str],
    snapshots: Mapping[str, LayerSnapshot],
    cuts: Callable[[str, str], Cuts] = lambda _layer, _net: NO_CUTS,
) -> Callable[[str, str], Cuts]:
    """`cuts`, the vias', with the pads of the footprints `moving`, by id,
    added (`Cuts.pads`): those of each layer and net with copper there."""

    pads: dict[tuple[str, str], list[AnchoredCopper]] = defaultdict(list)
    for layer, snapshot in snapshots.items():
        for p in snapshot.pads:
            if p.owner in moving and p.shape is not None:
                pads[layer, p.net].append(pad_copper(p))

    def with_pads(layer: str, net: str) -> Cuts:
        given = cuts(layer, net)
        here = pads.get((layer, net))
        return given if here is None else given._replace(pads=tuple(here))

    return with_pads


def owned_ends(
    footprints: Collection[str],
    chains: Sequence[Chain],
    snapshots: Mapping[str, LayerSnapshot],
) -> dict[str, tuple[ChainEnd, ...]]:
    """By id of each of `footprints`, the ends of `chains`, cut at their
    pads (`pad_cuts`), that it carries, in chain order: each of a chain's
    `pad_ends` belongs to the footprint of its pad (`_end_pad`)."""
    return {
        fp: tuple(end for end, _ in ends)
        for fp, ends in _pad_ends(footprints, chains, snapshots).items()
    }


def movable_footprints(
    footprints: Sequence[Footprint],
    chains: Sequence[Chain],
    snapshots: Mapping[str, LayerSnapshot],
    *,
    vias: Sequence[Via],
    nets: Collection[str],
    coupled: Collection[int] = (),
) -> Judged:
    """Which of `footprints`, the candidates, move and why each other one
    stays, logged at debug.

    `chains` are the selection's, cut at the candidates' pads (`pad_cuts`)
    and at the selected `vias` that may move, `snapshots` the layers read,
    without the tracks the run replaces, `nets` the board's net names,
    which tell its diff pairs, and `coupled` the chains that hold a coupled
    section (`pair_layout.coupled_chains`)."""
    ends = _pad_ends([f.id for f in footprints], chains, snapshots)
    pieces = _pieces(footprints, snapshots, ends, chains)
    owned: dict[str, list[ChainEnd]] = {piece: [] for piece in pieces.values()}
    for at in ends.values():
        for end, pad in at:
            owned[pieces[pad.id]].append(end)
    joins = Joins(
        {**via_ends(vias, chains), **owned},
        chains,
        [v for v in vias if not may_move(v, nets)],
    )
    pads = {p.id: p for snapshot in snapshots.values() for p in snapshot.pads}
    judged = Judged([], [])
    for fp in footprints:
        carried = ends[fp.id]
        reason = (
            _own_reason(fp, pads, snapshots)
            or _carried_reason(carried, chains, coupled)
            or _touch_reason(_strangers(fp, carried, chains, snapshots, pieces, joins))
        )
        if reason is None:
            judged.movable.append(
                MovableFootprint(fp, tuple(end for end, _ in carried))
            )
        else:
            judged.fixed.append(stays(fp, reason))
    return judged


def stays(fp: Footprint, reason: str) -> FixedFootprint:
    """`fp` fixed for `reason`, logged at debug."""
    logger.debug(f"Footprint {fp.reference} stays fixed: {reason}")
    return FixedFootprint(fp, reason)


def _moving_pads(
    snapshot: LayerSnapshot, moving: Collection[str], net: str
) -> list[Pad]:
    """The pads of `snapshot`'s layer, of `net`, with copper there, that the
    footprints `moving` hold."""
    return [
        p
        for p in snapshot.pads
        if p.owner in moving and p.net == net and p.shape is not None
    ]


def _pad_ends(
    footprints: Collection[str],
    chains: Sequence[Chain],
    snapshots: Mapping[str, LayerSnapshot],
) -> dict[str, list[tuple[ChainEnd, Pad]]]:
    """By id of each of `footprints`, the chain ends it carries, each with
    its pad, in chain order."""
    owned: dict[str, list[tuple[ChainEnd, Pad]]] = {fp: [] for fp in footprints}
    for k, chain in enumerate(chains):
        if not chain.pad_ends:
            continue
        pads = _moving_pads(snapshots[chain.layer], footprints, chain.net)
        for last, point in ((False, chain.points[0]), (True, chain.points[-1])):
            if point not in chain.pad_ends:
                continue
            pad = _end_pad(pads, point, chain.width / 2)
            if pad is not None and pad.owner is not None:
                owned[pad.owner].append((ChainEnd(k, last), pad))
    return owned


def _end_pad(pads: Sequence[Pad], end: Point2, half_width: float) -> Pad | None:
    """Which of `pads`, of a chain end at `end` of copper `half_width` wide
    each way, mm, carries it: one whose copper the end's copper reaches, on
    whose anchor it lies, else the nearest anchor, then the smaller id."""
    at = Point(end)

    def key(p: Pad) -> tuple[bool, float, str]:
        reaches = pad_copper(p).shape.distance(at) <= half_width
        return not reaches, math.dist(end, p.position), p.id

    return min(pads, key=key, default=None)


def _pieces(
    footprints: Iterable[Footprint],
    snapshots: Mapping[str, LayerSnapshot],
    carried: Mapping[str, Sequence[tuple[ChainEnd, Pad]]],
    chains: Sequence[Chain],
) -> dict[str, str]:
    """The piece of its footprint's copper that each pad and copper shape of
    `footprints` is in, by id: the pads and shapes of one footprint whose
    copper overlaps, a pad's copper with that of the chain ends it carries
    (`carried`, by footprint id), named by the smallest id of its pads, else
    of its shapes."""
    piece: dict[str, str] = {}
    for fp in footprints:
        links: dict[str, set[str]] = defaultdict(set)
        pads: set[str] = set()
        for snapshot in snapshots.values():
            copper = [
                (p.id, p.shape)
                for p in snapshot.pads
                if p.owner == fp.id and p.shape is not None
            ]
            pads |= {i for i, _ in copper}
            copper += [(g.id, g.geometry) for g in _shapes(fp, snapshot)]
            if not copper:
                continue
            geometries = [g for _, g in copper]
            tree = shapely.STRtree(geometries)
            # Each item overlaps itself, which puts every item in `links`.
            first, second = tree.query(geometries, predicate="intersects")
            for i, j in zip(map(int, first), map(int, second), strict=True):
                links[copper[i][0]].add(copper[j][0])
            ends = _end_copper(carried[fp.id], chains, snapshot.layer)
            if not ends:
                continue
            at, reached = tree.query(
                [c.geometry for _, c in ends],
                predicate="dwithin",
                distance=[c.reach for _, c in ends],
            )
            for i, j in zip(map(int, at), map(int, reached), strict=True):
                pad, other = ends[i][0].id, copper[j][0]
                links[pad].add(other)
                links[other].add(pad)
        for start in sorted(links, key=lambda i: (i not in pads, i)):
            if start in piece:
                continue
            piece[start] = start
            reached = [start]
            while reached:
                for other in links[reached.pop()]:
                    if other not in piece:
                        piece[other] = start
                        reached.append(other)
    return piece


def _shapes(fp: Footprint, snapshot: LayerSnapshot) -> list[Graphic]:
    """`fp`'s copper shapes on `snapshot`'s layer."""
    return [g for g in snapshot.graphics if g.owner == fp.id and g.id in fp.shape_ids]


def _own_reason(
    fp: Footprint, pads: Mapping[str, Pad], snapshots: Mapping[str, LayerSnapshot]
) -> str | None:
    """Why `fp` stays fixed whatever touches it, or None: what holds it, or
    what it holds that kibends cannot carry."""
    if fp.locked:
        return "it is locked"
    if fp.grouped:
        return "it is in a group"
    if fp.own_group:
        return "it holds a group of its own"
    child = _child_reason(fp)
    if child is not None:
        return child
    if fp.copper_texts:
        return f"it holds {', '.join(fp.copper_texts)}"
    edge = [i for i, layer in fp.shape_layers.items() if layer == EDGE_LAYER]
    if edge:
        return f"it holds shape {', '.join(edge)} on {EDGE_LAYER}"
    drilled = [pads[i].name for i in fp.pad_ids if i in pads and pads[i].drill > 0]
    if drilled:
        named = "pad" if len(drilled) == 1 else "pads"
        verb = "is" if len(drilled) == 1 else "are"
        return f"{named} {', '.join(drilled)} {verb} drilled"
    if not fp.copper_layers:
        return "it holds no copper"
    read = {g.id for s in snapshots.values() for g in s.graphics if g.owner == fp.id}
    unread = [i for i in fp.shape_ids if i not in read]
    if unread:
        return (
            f"it holds copper shape {', '.join(unread)}, which kibends does not model"
        )
    return None


def _child_reason(fp: Footprint) -> str | None:
    """Why a child of `fp` that the commit does not carry fixes it, or None
    if it holds none."""
    for url, item in zip(fp.children, fp.message.definition.items, strict=True):
        name = url.rpartition("/")[2]
        if name in CARRIED:
            continue
        if not name:
            return (
                "it holds a child KiCad sends without a type, which kibends cannot move"
            )
        if name == Zone.DESCRIPTOR.full_name:
            zone = Zone()
            item.Unpack(zone)
            return (
                "it holds a rule area"
                if zone.type == ZoneType.ZT_RULE_AREA
                else "it holds a zone"
            )
        kind = name.rpartition(".")[2]
        return f"it holds a child of type {kind}, which kibends cannot move"
    return None


def _carried_reason(
    carried: Sequence[tuple[ChainEnd, Pad]],
    chains: Sequence[Chain],
    coupled: Collection[int],
) -> str | None:
    """Why a chain end in `carried` cannot move with its footprint, or
    None."""
    for end, pad in carried:
        if chains[end.chain].held:
            return f"a track of a selected group ends on pad {pad.name}"
    for end, pad in carried:
        if end.chain in coupled:
            return f"a chain on pad {pad.name} holds a coupled section of a diff pair"
    return None


class _Copper(NamedTuple):
    """Copper on one layer: `geometry` grown by `reach`, mm."""

    net: str
    geometry: BaseGeometry
    reach: float
    description: str
    chain: int | None = None
    """The index of the selected chain it is, None for other copper."""

    def touches(self, other: _Copper) -> bool:
        return self.geometry.distance(other.geometry) <= self.reach + other.reach


def _strangers(
    fp: Footprint,
    carried: Sequence[tuple[ChainEnd, Pad]],
    chains: Sequence[Chain],
    snapshots: Mapping[str, LayerSnapshot],
    pieces: Mapping[str, str],
    joins: Joins,
) -> list[str]:
    """The same-net copper touching a piece of `fp`'s copper (`pieces`)
    that the run would not keep connected to it, sorted by description:
    other copper, or a selected chain that the graph `joins` does not join
    to that piece."""
    found: set[str] = set()
    for snapshot in snapshots.values():
        body = _body(fp, carried, chains, snapshot, pieces)
        if not body:
            continue
        nets = {c.net for _, c in body}
        found |= {
            o.description
            for o in _others(fp, chains, snapshot, nets)
            if o.description not in found
            and any(
                o.touches(b) and (o.chain is None or not joins.joins_chain(o.chain, p))
                for p, b in body
            )
        }
    return sorted(found)


def _body(
    fp: Footprint,
    carried: Sequence[tuple[ChainEnd, Pad]],
    chains: Sequence[Chain],
    snapshot: LayerSnapshot,
    pieces: Mapping[str, str],
) -> list[tuple[str, _Copper]]:
    """`fp`'s copper on `snapshot`'s layer, each with its piece (`pieces`):
    its pads, its copper shapes and the copper of the chain ends it carries
    there, an end's in the piece of its pad."""
    layer = snapshot.layer
    pads = [
        (pieces[p.id], _Copper(p.net, p.shape, 0.0, ""))
        for p in snapshot.pads
        if p.owner == fp.id and p.shape is not None
    ]
    shapes = [
        (pieces[g.id], _Copper(g.net, g.geometry, 0.0, ""))
        for g in _shapes(fp, snapshot)
    ]
    ends = [
        (pieces[pad.id], copper) for pad, copper in _end_copper(carried, chains, layer)
    ]
    return [*pads, *shapes, *ends]


def _end_copper(
    carried: Sequence[tuple[ChainEnd, Pad]], chains: Sequence[Chain], layer: str
) -> list[tuple[Pad, _Copper]]:
    """The copper on `layer` of the chain ends in `carried`, each with its
    pad: the end point grown by half its chain's width."""
    return [
        (
            pad,
            _Copper(
                chain.net,
                Point(chain.points[-1 if end.last else 0]),
                chain.width / 2,
                "",
            ),
        )
        for end, pad in carried
        for chain in (chains[end.chain],)
        if chain.layer == layer
    ]


def _others(
    fp: Footprint,
    chains: Sequence[Chain],
    snapshot: LayerSnapshot,
    nets: Collection[str],
) -> Iterable[_Copper]:
    """The copper of `nets` on `snapshot`'s layer that `fp` does not hold."""
    layer = snapshot.layer
    for t in snapshot.tracks:
        if t.net in nets:
            yield _Copper(t.net, t.centreline, t.width / 2, f"track {t.id} on {layer}")
    for v in snapshot.vias:
        if v.net in nets:
            yield _Copper(v.net, Point(v.position), v.diameter / 2, f"via {v.id}")
    for p in snapshot.pads:
        if p.net in nets and p.owner != fp.id and p.shape is not None:
            yield _Copper(p.net, p.shape, 0.0, f"pad {p.name}")
    for g in snapshot.graphics:
        if g.net in nets and g.owner != fp.id:
            yield _Copper(g.net, g.geometry, 0.0, f"{g.description} on {layer}")
    for k, chain in enumerate(chains):
        if chain.layer == layer and chain.net in nets:
            yield _Copper(
                chain.net,
                LineString(chain.points),
                chain.width / 2,
                f"selected track {chain.segment_ids[0]} on {layer}",
                k,
            )


def _touch_reason(strangers: Sequence[str]) -> str | None:
    if not strangers:
        return None
    verb = "connects" if len(strangers) == 1 else "connect"
    return f"{', '.join(strangers)} {verb} to it"
