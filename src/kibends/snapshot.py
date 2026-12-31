"""Read the selection and the copper layers from a kipy Board.

Everything returned is free of kipy: segments use integer nanometres as
`kibends.chain` expects, the rest is mm floats and shapely geometry. Every
coordinate is in KiCad's board frame, with y pointing down.

A run reads the selection, or every track, arc and via of the board
(`read_board`), and the board once: the copper layers of what it read, or
every enabled copper layer when a via it read may move. It reads the
board's vias ahead of the rest (`read_vias`), since extracting the chains
splits tracks at their centres, and hands them to that read.
`BoardSnapshot.slice` gives one `LayerSnapshot` per layer without further
requests. Footprints read without the children of their definitions that
kipy cannot read, such as KiCad 10's points (`_footprints`), and
`selected_items` reads None for a footprint holding one, as for any item
kipy cannot read; the selection keeps each selected footprint as KiCad
sent it, every child included (`Selection.footprints`), and so does a
whole-board read asked for footprints with every footprint of the board.
KiCad sends a footprint's shapes, rule areas and zones only inside its
definition, in the board's frame, so the read adds them to the board's
own.

Given the footprints a run may move, selected or every one of a
whole-board run, the read records each (`Footprint`): its pose, lock and
groups, the group of its own that only the board file's text shows
(`_own_groups`), the type of each child of its definition, its copper
text, the copper layers its pads and shapes lie on, which it reads
besides those asked for, and whether its `ROTATE_FIELD` holds its rotation
(`Footprint.rotation_held`): a value of false, in any case and trimmed,
does; true or no such field leaves the run's switch in charge, and any
other value is ignored with a warning naming the footprint. Every pad and
copper graphic names the footprint holding it (`Pad.owner`,
`Graphic.owner`). Which footprints may move is not the snapshot's to
judge.

For the vias it is asked for, the read keeps the same-net copper that may
touch them (`ViaCopper`), so that what touches each, its ring and the
chain ends it would carry, is found once the chains are known, without
further requests (`ViaCopper.contacts`).

For each candidate via that may move, the snapshot records the zones of
its net that may connect to it (`ViaZone`, `_via_zones`), and so for each
pad of a footprint a run may move, unless the pad connects to the zone by
none (`_pad_zones`). kibends never reads a zone's fill, which holds where
other copper stood at the last refill and turns stale once the run moves
copper: a zone's region is built from outlines and priorities alone
(`_zone_region`). Where such a via may go is `vias`' to decide
(`ZoneUnion`, `zone_unions`). Thermal reliefs, island removal, hatched
fills and minimum-width necks are not modelled.

Asked for (`with_pad_connections`), the read also records on which copper
layers each plated through-hole pad connects to copper of its net: a track
whose copper meets the pad's there, or a zone whose region there meets it
(`_pad_connections`), as kistitch's `returnvia` counts the layers a layer
change connects on. For tracks a run would move to another copper layer
(`moved_tracks`), it records whether a zone region of their net meets them
on their own layer (`moved_zones`). Vias, pads and tracks share each zone
region, built once.

Each net's clearance is its netclass's. Between the two nets of a diff
pair whose netclass sets a diff-pair gap narrower than its clearance, the
clearance is that gap instead (`pair_gaps`), as KiCad's DRC applies it.

A pad's drill is a capsule, as KiCad builds a hole: the segment between
the centres of its round ends, inflated by half its width (`Pad.drill`,
`Pad.slot`). A round drill is one of no length; a slot is rotated with
its pad (`_drill`).

Copper of no net reads with the empty net name and counts as one net, as
KiCad's DRC counts it, but each copper text item reads with a net of its
own that no other copper shares, not even another text (`text_net`), and
a zone with no net connects nothing (`_zone_net`).

Given footprints, the read also records every footprint's courtyard on
each side (`Courtyard`), its shapes on F.CrtYd or B.CrtYd joined into
closed outlines as the Edge.Cuts outline is; one that does not close is
left out, logged at debug (`_courtyards`).

The same read records the copper layers each net's zones cover
(`zone_layers`, rule areas left out) and the nets with zones, vias or pads
(`copper_nets`). From these `BoardSnapshot.ground_nets` resolves the
ground nets as kistitch does, with no further request: the nets given,
else those with zones on at least two inner layers, else GND if it has
copper, else none.

The converters `_ring`, `_polygon`, `arc_points`, `circle_points`,
`_pad_shapes`, `_clearance_override`, the Edge.Cuts outline helpers and the
canonical layer naming are copied and trimmed from kistitch's snapshot.py
(MIT, Copyright (c) 2025 Hat Labs Oy).
"""

import enum
import math
import re
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from itertools import pairwise
from types import MappingProxyType
from typing import NamedTuple, cast

import kipy.board
import kipy.board_types as kbt
import shapely
from google.protobuf.any_pb2 import Any as AnyMessage
from google.protobuf.message import Message
from kipy import common_types
from kipy.errors import ApiError
from kipy.geometry import PolygonWithHoles, PolyLine, Vector2
from kipy.project_types import NetClass
from kipy.proto.board.board_commands_pb2 import BoardOriginType
from kipy.proto.board.board_types_pb2 import (
    BoardLayer,
    DrillShape,
    PadType,
    RuleAreaSettings,
    ZoneConnectionStyle,
    ZoneType,
)
from kipy.proto.board.board_types_pb2 import FootprintInstance as FootprintProto
from kipy.proto.board.board_types_pb2 import Group as GroupProto
from kipy.proto.common import ApiStatusCode
from kipy.proto.common.commands import base_commands_pb2
from kipy.proto.common.commands.editor_commands_pb2 import (
    GetItems,
    GetItemsById,
    GetItemsResponse,
    GetSelection,
    SelectionResponse,
)
from kipy.proto.common.types import KIID, KiCadObjectType, LockedState
from kipy.util.board_layer import (
    canonical_name,
    is_copper_layer,
    layer_from_canonical_name,
)
from kipy.wrapper import Wrapper
from loguru import logger
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union

from kibends import _core
from kibends.chain import (
    NM_PER_MM,
    AnchoredCopper,
    NmPoint,
    Point2,
    SameNetCopper,
    SameNetTrack,
    Segment,
)
from kibends.coords import UserFrame

EDGE_CUTS = "Edge.Cuts"
COURTYARD_LAYERS = ("F.CrtYd", "B.CrtYd")
PAD_LAYER_SUFFIX = " pads"
DEFAULT_NETCLASS = "Default"
# KiCad's built-in Default netclass clearance, for a project that reports none.
FALLBACK_CLEARANCE = 0.2

# Edge.Cuts arc endpoints don't meet exactly in floating point; snapping to
# 1 µm lets polygonize close the outline.
EDGE_DECIMALS = 3
ARC_SEGMENT_ANGLE = math.radians(5)
MIN_ARC_SEGMENTS = 4
COLLINEAR_EPSILON = 1e-12

EdgeArcs = Mapping[tuple[Point2, Point2], tuple[Point2, float]]
"""By the ends of each chord of an Edge.Cuts arc or circle, as the board
outline holds them (`outline_from_edge_paths`), each way round: the arc's
centre and radius (`read_edge_arcs`)."""
NO_EDGE_ARCS: EdgeArcs = MappingProxyType({})


OUTER_COPPER = frozenset({"F.Cu", "B.Cu"})
MIN_GROUND_INNER_LAYERS = 2
FALLBACK_GROUND = "GND"


class SelectionError(ValueError):
    """The selection holds nothing kibends can smooth."""


class PadKind(enum.Enum):
    SMD = "smd"
    PTH = "pth"
    NPTH = "npth"
    OTHER = "other"


@dataclass(frozen=True, eq=False)
class Pad:
    """A pad of any layer; `shape` is its copper on the snapshot's layer."""

    id: str
    name: str
    net: str
    kind: PadKind
    position: Point2
    drill: float
    """The diameter of its hole's round ends, mm: a slot's short axis;
    0 for no hole."""
    shape: BaseGeometry | None
    clearance_override: float | None = None
    slot: Point2 = (0.0, 0.0)
    """Half the segment between the centres of its hole's round ends, from
    `position`, mm in the board frame; none for a round drill."""
    owner: str | None = None
    """The id of the footprint holding it, None for none."""

    @property
    def hole_ends(self) -> tuple[Point2, Point2]:
        """The ends of the segment its hole is `drill` wide around: the
        centres of a slot's round ends, `position` twice for a round
        drill."""
        (x, y), (dx, dy) = self.position, self.slot
        return (x - dx, y - dy), (x + dx, y + dy)


@dataclass(frozen=True, eq=False)
class Track:
    id: str
    net: str
    width: float
    centreline: LineString
    arc_centre: Point2 | None = None
    """For a track read from an arc, the arc's centre: its centreline is
    the arc's chords (`arc_points`). None for a straight track."""


@dataclass(frozen=True, eq=False)
class Via:
    """A via, with copper and a hole on the layers of its span."""

    id: str
    net: str
    position: Point2
    diameter: float
    drill: float
    span: tuple[str, str]
    """The copper layers its drill starts and ends on."""
    locked: bool = False

    def reaches(self, layer: str) -> bool:
        """Whether `layer` lies within the via's span."""
        low, high = self.layer_range
        return low <= layer_ordinal(layer) <= high

    def shares_layer(self, other: Via) -> bool:
        """Whether the spans of the two vias overlap."""
        low, high = self.layer_range
        other_low, other_high = other.layer_range
        return low <= other_high and other_low <= high

    @property
    def ring(self) -> Disc:
        """Its copper on each layer it reaches, mm."""
        return Disc(self.position, self.diameter / 2)

    @cached_property
    def layer_range(self) -> tuple[int, int]:
        """The ordinals of the copper layers its span starts and ends on,
        low to high (`layer_ordinal`)."""
        start, end = (layer_ordinal(s) for s in self.span)
        return min(start, end), max(start, end)


def layer_ordinal(layer: str) -> int:
    """The ordinal of a copper layer by its canonical name, in stack-up
    order from the front."""
    return layer_from_canonical_name(layer)


def pad_layer(layer: str) -> str:
    """The layer the footprints' pads on copper `layer` keep apart on,
    whatever their nets (`obstacles.build_pad_obstacles`): no board layer,
    so that no copper but those pads is on it, and of no ordinal a via's
    span reaches (`layer_ordinal`)."""
    return f"{layer}{PAD_LAYER_SUFFIX}"


def is_pad_layer(layer: str) -> bool:
    """Whether `layer` is a copper layer's `pad_layer`."""
    return layer.endswith(PAD_LAYER_SUFFIX)


class Disc(NamedTuple):
    centre: Point2
    radius: float
    """mm."""


class CarriedDisc(NamedTuple):
    """The copper of a chain end a via carries: a disc on the chain's
    layer alone."""

    centre: Point2
    radius: float
    """mm."""
    layer: str


class ViaContact(NamedTuple):
    """Same-net copper that touches a via on the copper layer `layer`;
    `track_id` is set for tracks, `via_id` for vias, `pad_id` for pads.
    Copper touching it on several layers, a pad's or another via's, is one
    contact on each."""

    description: str
    layer: str
    track_id: str | None = None
    via_id: str | None = None
    pad_id: str | None = None


KICAD_MAX_ERROR = 0.005
"""How far, in mm, KiCad lets a polygon stray from the arc it approximates:
the board's "maximum allowed deviation", at its default. The API does not
expose the board's setting."""


@dataclass(frozen=True)
class ViaZone:
    """A copper zone of a via's or a pad's net that may connect to it: on a
    layer the via spans, its region reaches the via's ring; on a layer of
    the pad's copper, unless the pad connects to it by none, it reaches
    that copper."""

    name: str
    regions: Mapping[str, BaseGeometry]
    """By layer, for the layers on which it reaches the via's ring or the
    pad's copper: where the next refill may fill it, before it keeps clear
    of other nets' copper (`_zone_region`)."""
    min_width: float
    """The zone's minimum fill width, mm."""
    clearance: float
    """The zone's own clearance to copper of other nets, mm."""

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self.regions)

    @property
    def description(self) -> str:
        return f"zone {self.name} on {' and '.join(self.layers)}"

    @property
    def margin(self) -> float:
        """How far inside the region a via's centre stays for the next refill
        to connect it: half the zone's minimum width, so that the fill there
        is as wide as the refill keeps, plus KiCad's arc error, which the
        refill's rounded edges may take back.

        Not its whole ring: where the zone's clearance to another net's
        copper reaches the ring, the fill cuts through it, and KiCad
        connects a via whose ring the fill only partly covers."""
        return self.min_width / 2 + KICAD_MAX_ERROR


class ZoneUnion(NamedTuple):
    """The zones of a via's net on one layer, taken together: the refill
    connects the via through any of them."""

    names: tuple[str, ...]
    centres: BaseGeometry
    """Where the via's centre may lie for the next refill to connect it:
    inside the region of one of them by that zone's margin
    (`ViaZone.margin`), or inside the union of their regions by the largest
    of their margins, as on the seam of two zones that meet edge to edge,
    where each zone's fill reaches the seam."""


def zone_unions(zones: Iterable[ViaZone]) -> dict[str, ZoneUnion]:
    """By layer, `zones` there taken together."""
    on: dict[str, list[ViaZone]] = defaultdict(list)
    for zone in zones:
        for layer in zone.layers:
            on[layer].append(zone)
    return {
        layer: ZoneUnion(
            tuple(z.name for z in found),
            _centres(tuple((z.regions[layer], z.margin) for z in found)),
        )
        for layer, found in on.items()
    }


ZONE_SHAPES_CACHED = 256
"""How many shrunk regions and unions `zone_unions` keeps. The vias of one
plane share its region objects (`_via_zones`), so a run shrinks each region
once however many vias it reaches."""


@lru_cache(maxsize=ZONE_SHAPES_CACHED)
def _centres(zones: tuple[tuple[BaseGeometry, float], ...]) -> BaseGeometry:
    """`ZoneUnion.centres` of zones given as (region, margin) pairs."""
    shrunk = [_shrunk(region, margin) for region, margin in zones]
    if len(zones) == 1:
        return shrunk[0]
    whole = unary_union([region for region, _ in zones])
    return unary_union([*shrunk, whole.buffer(-max(m for _, m in zones))])


@lru_cache(maxsize=ZONE_SHAPES_CACHED)
def _shrunk(region: BaseGeometry, margin: float) -> BaseGeometry:
    return region.buffer(-margin)


class GroundSource(enum.Enum):
    """Where a run's ground nets come from (`BoardSnapshot.ground_nets`)."""

    GIVEN = "given"
    INNER_ZONES = "inner zones"
    """Nets with copper zones on at least two inner layers."""
    FALLBACK = "fallback"
    """No net has those; the net named GND, which has copper."""
    NONE = "none"


class GroundNets(NamedTuple):
    nets: frozenset[str]
    source: GroundSource


@dataclass(frozen=True)
class Arc:
    """A selected arc track as read, in integer nanometres."""

    id: str
    start: NmPoint
    mid: NmPoint
    end: NmPoint
    width: int
    layer: str
    net: str
    locked: bool = False
    held: bool = False
    """As `Segment.held`."""

    def segments(self) -> list[Segment]:
        """Straight segments along the arc, as `arc_points` tessellates it,
        each with the arc's id: its two ends exact, the points between on
        KiCad's nanometre grid."""
        # arc_points works in any unit; in nanometres the points between
        # need only rounding.
        between = [
            (round(x), round(y))
            for x, y in arc_points(self.start, self.mid, self.end)[1:-1]
        ]
        path = [self.start, *between, self.end]
        return [
            Segment(
                self.id, a, b, self.width, self.layer, self.net, self.locked, self.held
            )
            for a, b in pairwise(path)
        ]


@dataclass(frozen=True)
class Selection:
    segments: list[Segment]
    """The selected straight tracks and the segments of the selected arcs."""
    vias: tuple[Via, ...]
    arcs: tuple[Arc, ...]
    """The selected arcs as read, for the commit to compare."""
    nets: frozenset[str] = frozenset()
    """The names of the board's nets, read only when an unlocked via is
    selected, or a free via is in range of a run that adds them
    (`run._free_candidates`), to tell which vias are on a diff pair
    (`pairs.in_diff_pair`)."""
    whole_board: bool = False
    """Read from the whole board rather than the selection (`read_board`)."""
    footprints: tuple[FootprintProto, ...] = ()
    """The selected footprints, those of a selected group included, or
    every footprint of the board (`read_board`), each once, as KiCad sent
    them: every child of their definitions is kept, those kipy cannot read
    included."""


TEXT_NET_PREFIX = "<copper text "
"""How the net of each copper text item starts (`text_net`)."""


def text_net(index: int) -> str:
    """The net copper text item `index` of a read reads with, also its id.
    KiCad's DRC counts copper text as sharing no net, not even with copper
    of no net or with other text, so each text item gets a name that no
    other copper's net equals and that pairs with no net
    (`pairs.complementary_net`). The netclass request leaves it out, so
    text keeps the Default clearance."""
    return f"{TEXT_NET_PREFIX}{index}>"


@dataclass(frozen=True, eq=False)
class Graphic:
    """Copper drawn as a shape or text. A shape's `net` is empty for no
    net; a text item's is its own (`text_net`)."""

    description: str
    net: str
    geometry: BaseGeometry
    arc_centre: Point2 | None = None
    """For a drawn arc or circle, whose `geometry` buffers its chords, the
    centre they bend about; None for any other copper."""
    arc_radius: float = 0.0
    """With `arc_centre`, the radius of the inside of its stroke, which
    the buffer's chords on that side stand for (`_arc_of`)."""
    id: str = ""
    """A shape's KiCad id, a text item's net (`text_net`), by which a run
    names the copper that moves (`obstacles.board_items`)."""
    owner: str | None = None
    """The id of the footprint holding it, None for the board."""
    kicad_id: str | None = None
    """The KiCad id of the shape or text it is drawn as, by which a refusal
    names it (`obstacles.Obstacle.id`); None where not read."""


@dataclass(frozen=True, eq=False)
class RuleArea:
    """One outline of a rule area that keeps something out."""

    id: str
    """The rule area's KiCad id, which all its outlines share."""
    outline: BaseGeometry


ROTATE_FIELD = "Kibends.Rotate"
"""The custom footprint field that holds a footprint's rotation, in KiCad's
dotted style of namespaced fields (`Sim.Device`)."""


@dataclass(frozen=True, eq=False)
class Footprint:
    """A footprint a run may move, as read: its pose, what it holds and its
    message.
    Facts only: whether it may move is for a judge to say."""

    id: str
    reference: str
    position: NmPoint
    angle: float
    """Its orientation, degrees as KiCad gives it, counterclockwise as the
    board shows it."""
    layer: str
    locked: bool
    grouped: bool
    """Whether a group of the board holds it, at any depth (`grouped_ids`)."""
    own_group: bool
    """Whether it holds a group of its own, which its message leaves out
    (`_own_groups`)."""
    pad_ids: tuple[str, ...]
    shape_layers: Mapping[str, str]
    """By id of each shape it holds, the layer the shape is drawn on."""
    children: tuple[str, ...]
    """The `Any` type URL of each child of its definition as KiCad sent it,
    those kipy cannot read included, empty for one sent without a type.
    The reference, value, datasheet and description fields are held apart
    from these, and are fields."""
    copper_texts: tuple[str, ...]
    """What it renders as copper text: each text, text box and visible
    field, its reference, value, datasheet and description included, on a
    copper layer."""
    copper_layers: frozenset[str]
    """The board's copper layers its pads and shapes have copper on."""
    drilled: bool
    """Whether a pad of it is drilled: its hole runs through every copper
    layer."""
    rotation_held: bool
    """Whether its `ROTATE_FIELD` is false, which keeps its orientation as
    it moves whatever the run's switch says (`_rotation_held`)."""
    message: FootprintProto
    """As KiCad sent it; never changed."""

    @property
    def shape_ids(self) -> tuple[str, ...]:
        """The ids of its shapes on copper layers."""
        return tuple(i for i, layer in self.shape_layers.items() if _is_copper(layer))


@dataclass(frozen=True, eq=False)
class Courtyard:
    """A footprint's courtyard on one side, as drawn on F.CrtYd or B.CrtYd,
    in the board frame."""

    footprint: str
    """The id of the footprint it is drawn in."""
    reference: str
    layer: str
    outline: BaseGeometry
    """A polygon or several, its closed loops nested even-odd as the board
    outline's are (`outline_from_edge_paths`)."""

    @property
    def description(self) -> str:
        return f"courtyard of {self.reference}"


def _is_copper(layer: str) -> bool:
    return is_copper_layer(layer_from_canonical_name(layer))


@dataclass(frozen=True, eq=False)
class LayerSnapshot:
    """The copper of one layer, without the tracks being replaced.

    Pads are listed whatever their layers, since their holes cross every
    layer; vias only on the layers they span. Copper zones are not read:
    they reflow after an edit.
    """

    layer: str
    pads: tuple[Pad, ...]
    tracks: tuple[Track, ...]
    vias: tuple[Via, ...]
    graphics: tuple[Graphic, ...]
    track_keepouts: tuple[RuleArea, ...]
    """Rule areas on the layer that keep out tracks."""
    via_keepouts: tuple[RuleArea, ...]
    """Rule areas on the layer that keep out vias."""
    edge_paths: tuple[tuple[Point2, ...], ...]
    clearances: Mapping[str, float]
    """Netclass clearance per net name, in mm."""
    default_clearance: float
    pair_gaps: Mapping[str, float]
    """By net, the clearance it keeps from the other net of its diff pair
    instead of the netclass clearance, mm (`_pair_gaps`)."""
    edge_arcs: EdgeArcs = NO_EDGE_ARCS
    pad_keepouts: tuple[RuleArea, ...] = ()
    """Rule areas on the layer that keep out pads."""

    def clearance(self, net: str) -> float:
        """The net's netclass clearance; the Default one for no net."""
        return self.clearances.get(net, self.default_clearance)

    def same_net_copper(self, net: str) -> list[SameNetCopper]:
        """Pad and via copper, copper shape outlines and the tracks of `net`
        on the layer, a zero-length one as its point.

        This is what `chain.split_chains` pins the chains to. A pad or a
        via pins a vertex on its anchor, its position, and holds no chain
        its selected copper reaches the anchor through otherwise
        (`chain.AnchoredCopper`); selected copper that overlaps a pad off
        its anchor reaches it through a stub, or, where none fits, connects
        to it at one point, which it pins as it does the anchor. A plated
        pad's drill may come as a hole in its copper, which would put the
        anchor outside it, so that hole is filled: a track over it still
        connects to the pad (`_drill_filled`). Any other hole, as in a
        drill-less ring pad, is no copper.
        """
        return [
            *(pad_copper(p) for p in self.pads if p.net == net and p.shape is not None),
            *(
                AnchoredCopper(Point(v.position).buffer(v.diameter / 2), v.position)
                for v in self.vias
                if v.net == net
            ),
            *(
                SameNetTrack(touching_line(t.centreline), t.width)
                for t in self.tracks
                if t.net == net
            ),
            *(g.geometry for g in self.graphics if g.net == net),
        ]


def pad_copper(pad: Pad) -> AnchoredCopper:
    """`pad`, which has copper on the layer read, as chain extraction takes
    it (`LayerSnapshot.same_net_copper`)."""
    return AnchoredCopper(_drill_filled(pad), pad.position, pad=True)


def _drill_filled(pad: Pad) -> BaseGeometry:
    """`pad`'s copper, with the hole its drill makes, the one around its
    position, filled if it is a plated pad with a drill."""
    assert pad.shape is not None
    if pad.kind is not PadKind.PTH or pad.drill <= 0:
        return pad.shape
    at = Point(pad.position)
    return unary_union(
        [
            Polygon(
                part.exterior,
                [r for r in part.interiors if not Polygon(r).contains(at)],
            )
            if isinstance(part, Polygon)
            else part
            for part in shapely.get_parts(pad.shape)
        ]
    )


def touching_line(centreline: LineString) -> LineString | Point:
    """A track's centreline as copper it touches: a zero-length one is its
    point, as shapely's empty-length line meets nothing."""
    if centreline.length == 0.0:
        return Point(centreline.coords[0])
    return centreline


@dataclass(frozen=True, eq=False)
class BoardSnapshot:
    """One read of the board, holding the copper of the layers asked for.

    Board-wide reads happen once; pad shapes and copper text, which KiCad
    hands out per layer, are read once per layer. Slicing makes no requests.
    """

    layers: frozenset[str]
    """The copper layers read, the ones `slice` accepts."""
    pads: Mapping[str, tuple[Pad, ...]]
    """Every pad, with its copper on each layer read."""
    tracks: Mapping[str, tuple[Track, ...]]
    vias: tuple[Via, ...]
    graphics: Mapping[str, tuple[Graphic, ...]]
    track_keepouts: Mapping[str, tuple[RuleArea, ...]]
    via_keepouts: Mapping[str, tuple[RuleArea, ...]]
    pad_keepouts: Mapping[str, tuple[RuleArea, ...]]
    edge_paths: tuple[tuple[Point2, ...], ...]
    clearances: Mapping[str, float]
    """Netclass clearance of every net on the board, in mm."""
    default_clearance: float
    pair_gaps: Mapping[str, float]
    """By net, the clearance it keeps from the other net of its diff pair
    instead of the netclass clearance, mm (`_pair_gaps`)."""
    via_copper: ViaCopper
    """The same-net copper of the vias asked for, which finds what touches
    each (`ViaCopper.contacts`)."""
    via_zones: Mapping[str, tuple[ViaZone, ...]]
    """By via id, for the vias asked for: the copper zones of its net that
    may connect to it, with the regions it stays inside; empty when none
    does."""
    zone_layers: Mapping[str, frozenset[str]]
    """By net, the copper layers its copper zones lie on, rule areas left
    out."""
    copper_nets: frozenset[str]
    """The nets with a copper zone, a via or a pad on the board."""
    pad_connections: Mapping[str, frozenset[str]]
    """By id of every plated through-hole pad with a net, when the read was
    asked for them: the copper layers read on which a track or copper zone
    of its net connects to it (`_pad_connections`); empty otherwise."""
    moved_zones: Mapping[str, bool]
    """By id of each track the read was given as moving to another layer
    (`moved_tracks`), whether a zone region of its net on its own layer
    meets its copper (`_moved_zones`)."""
    footprints: Mapping[str, Footprint]
    """By id, the footprints a run may move that the read was given, in
    their order."""
    pad_zones: Mapping[str, tuple[ViaZone, ...]]
    """By id of each pad of those footprints: the copper zones of its net
    that may connect to it (`_pad_zones`); empty when none does."""
    edge_arcs: EdgeArcs = NO_EDGE_ARCS
    courtyards: tuple[Courtyard, ...] = ()
    """Every footprint's courtyards on the board, selected or not, when the
    read was given footprints (`_courtyards`); empty otherwise."""

    @classmethod
    def read(
        cls,
        board: kipy.board.Board,
        layers: Iterable[str],
        selected_vias: Sequence[Via] = (),
        *,
        board_vias: Sequence[Via] | None = None,
        board_tracks: Sequence[kbt.Track | kbt.ArcTrack] | None = None,
        every_copper_layer: bool = False,
        with_pad_connections: bool = False,
        moved_tracks: Collection[str] = (),
        selected_footprints: Sequence[FootprintProto] = (),
    ) -> BoardSnapshot:
        """Read the board once for the copper layers `layers`, or for every
        copper layer the board enables, and the same-net copper of
        `selected_vias` (`via_copper`); with `with_pad_connections`, also the layers
        on which each plated through-hole pad connects, from what the read
        already holds, without a further request. Pads are judged on the
        layers read only, so a caller judging them on every layer asks for
        every copper layer. `board_vias` are every via of the board
        (`read_vias`), and `board_tracks` every track and arc (`get_tracks`),
        when the caller has read them already. `moved_tracks` are the ids of the
        tracks a run would move to another copper layer, for
        `moved_zones`. For `selected_footprints` (`Selection.footprints`)
        it also reads every copper layer they have copper on, every copper
        layer of the board where one has a drilled pad, whose hole runs
        through them all, records each (`footprints`), and reads every
        footprint's courtyards (`courtyards`)."""
        enabled = (
            set(board.get_enabled_layers())
            if every_copper_layer or selected_footprints
            else None
        )
        candidates = _read_footprints(board, selected_footprints, enabled or set())
        drilled = any(f.drilled for f in candidates)
        every = enabled if every_copper_layer or drilled else None
        wanted = sorted(
            {
                *layers,
                *(L for f in candidates for L in f.copper_layers),
                *(canonical_name(L) for L in every or () if is_copper_layer(L)),
            }
        )
        footprints = _footprints(board)
        all_tracks = board.get_tracks() if board_tracks is None else board_tracks
        kipy_pads = board.get_pads()
        vias = read_vias(board) if board_vias is None else tuple(board_vias)
        shapes = [
            *board.get_shapes(),
            *(s for f in footprints for s in f.definition.shapes),
        ]
        texts = _texts(board, footprints)
        owners = {
            c.id.value: f.id.value
            for f in footprints
            for c in (*f.definition.pads, *f.definition.shapes)
        }
        zones = [
            *board.get_zones(),
            *(
                z
                for f in footprints
                for z in f.definition.items
                if isinstance(z, kbt.Zone)
            ),
        ]
        zone_layers = _zone_layers(zones)
        default_clearance = _default_clearance(board)
        shapeless = _read_pads(kipy_pads, footprints, owners)
        pads_by_layer: dict[str, tuple[Pad, ...]] = {}
        pad_shapes: dict[str, dict[str, BaseGeometry]] = {}
        for layer in wanted:
            on_layer = _pad_shapes(board, kipy_pads, layer_from_canonical_name(layer))
            pad_shapes[layer] = on_layer
            pads_by_layer[layer] = tuple(
                replace(p, shape=on_layer.get(p.id)) for p in shapeless
            )
        graphics = {
            layer: (
                *_read_copper_shapes(shapes, layer, owners),
                *_read_copper_text(board, texts, layer),
            )
            for layer in wanted
        }
        nets = {
            *(p.net for p in shapeless),
            *(t.net.name for t in all_tracks),
            *(v.net for v in vias),
            *(
                g.net
                for gs in graphics.values()
                for g in gs
                if not g.net.startswith(TEXT_NET_PREFIX)
            ),
        } - {""}
        classes = _read_netclasses(board, sorted(nets))
        clearances = _clearances(classes, default_clearance)
        tracks = {
            layer: tuple(
                _read_track(t) for t in all_tracks if canonical_name(t.layer) == layer
            )
            for layer in wanted
        }
        zone_regions = _ZoneRegions(zones)
        return cls(
            layers=frozenset(wanted),
            pads=pads_by_layer,
            tracks=tracks,
            vias=vias,
            graphics=graphics,
            track_keepouts={
                layer: _read_keepouts(zones, layer, lambda r: r.keepout_tracks)
                for layer in wanted
            },
            via_keepouts={
                layer: _read_keepouts(zones, layer, lambda r: r.keepout_vias)
                for layer in wanted
            },
            pad_keepouts={
                layer: _read_keepouts(zones, layer, lambda r: r.keepout_pads)
                for layer in wanted
            },
            edge_paths=tuple(tuple(path) for path in read_edge_paths(shapes)),
            edge_arcs=read_edge_arcs(shapes),
            clearances=clearances,
            default_clearance=default_clearance,
            pair_gaps=_pair_gaps(classes, clearances),
            via_copper=_via_copper(
                board,
                selected_vias,
                _BoardCopper(
                    all_tracks, kipy_pads, shapeless, pad_shapes, vias, shapes
                ),
                enabled,
            ),
            via_zones=_via_zones(zone_regions, selected_vias),
            zone_layers=zone_layers,
            copper_nets=frozenset(
                {*zone_layers, *(v.net for v in vias), *(p.net for p in shapeless)}
            )
            - {""},
            pad_connections=(
                _pad_connections(pads_by_layer, tracks, zone_regions)
                if with_pad_connections
                else {}
            ),
            moved_zones=_moved_zones(zone_regions, all_tracks, moved_tracks),
            footprints={f.id: f for f in candidates},
            pad_zones=_pad_zones(zone_regions, pads_by_layer, candidates),
            courtyards=_courtyards(footprints) if candidates else (),
        )

    @cached_property
    def via_contacts(self) -> Mapping[str, tuple[ViaContact, ...]]:
        """By via id, for the vias asked for: the same-net copper touching
        each one's ring, as `ViaCopper.contacts` finds it with no chain
        ends carried."""
        return self.via_copper.contacts({})

    def ground_nets(self, given: Collection[str] = ()) -> GroundNets:
        """The nets `given`, else those with copper zones on at least two
        inner layers, a power plane's net included, else GND if it has
        copper, else none; from what the read holds, without a request.
        As kistitch's `returnvia` resolves them."""
        if given:
            return GroundNets(frozenset(given), GroundSource.GIVEN)
        inner = frozenset(
            net
            for net, layers in self.zone_layers.items()
            if len(layers - OUTER_COPPER) >= MIN_GROUND_INNER_LAYERS
        )
        if inner:
            return GroundNets(inner, GroundSource.INNER_ZONES)
        if FALLBACK_GROUND in self.copper_nets:
            return GroundNets(frozenset({FALLBACK_GROUND}), GroundSource.FALLBACK)
        return GroundNets(frozenset(), GroundSource.NONE)

    def slice(self, layer: str, replaced_ids: Collection[str]) -> LayerSnapshot:
        """`layer` and everything crossing it, less the tracks being replaced."""
        if layer not in self.layers:
            raise ValueError(f"{layer} was not read from the board")
        snap = LayerSnapshot(
            layer=layer,
            pads=self.pads[layer],
            tracks=tuple(t for t in self.tracks[layer] if t.id not in replaced_ids),
            vias=tuple(v for v in self.vias if v.reaches(layer)),
            graphics=self.graphics[layer],
            track_keepouts=self.track_keepouts[layer],
            via_keepouts=self.via_keepouts[layer],
            edge_paths=self.edge_paths,
            edge_arcs=self.edge_arcs,
            clearances=self.clearances,
            default_clearance=self.default_clearance,
            pair_gaps=self.pair_gaps,
            pad_keepouts=self.pad_keepouts[layer],
        )
        logger.debug(
            f"Snapshot of {layer}: {len(snap.pads)} pads, {len(snap.tracks)} tracks, "
            f"{len(snap.vias)} vias, {len(snap.graphics)} copper graphics, "
            f"{len(snap.track_keepouts)} track keepouts, "
            f"{len(snap.via_keepouts)} via keepouts"
        )
        return snap


def read_selection(
    board: kipy.board.Board,
    *,
    else_board: bool = False,
    with_footprints: bool = False,
) -> Selection:
    """The selected tracks, vias and footprints, any of which may be absent,
    anything else ignored; the whole board instead (`read_board`, its
    footprints read `with_footprints`) when nothing at all is selected and
    `else_board` is set. An arc becomes the straight segments of
    `Arc.segments`, which chain extraction treats as one track split into
    several edges. A selection holding footprints and neither tracks nor
    vias is refused unless `with_footprints`.

    A selected group, such as a length-tuning pattern, counts as its items
    and those of the groups in it, at any depth (`_grouped`): its tracks
    and arcs are held as drawn (`Segment.held`), and its vias stay fixed as
    locked ones do. Its footprints are among the selected ones."""
    messages = _selected_messages(board)
    if not messages and else_board:
        return read_board(board, with_footprints=with_footprints)
    items = [_unwrapped(m) for m in messages]
    held = _grouped(board, [i for i in items if isinstance(i, kbt.Group)])
    selection = _selection(
        board,
        [*((i, False) for i in items), *((_unwrapped(m), True) for m in held)],
        _footprint_messages([*messages, *held]),
    )
    if selection is None or not (
        selection.segments or selection.vias or with_footprints
    ):
        raise SelectionError(
            "selection has no tracks, vias or footprints"
            if with_footprints
            else "selection has no tracks or vias"
        )
    return selection


_GENERATED = re.compile(r'\(generated\s+\(uuid "([^"]+)"\)')
"""The uuid of each generator, such as a tuning pattern, in KiCad's board
file text."""


def selected_items(board: kipy.board.Board) -> list[Wrapper | None]:
    """The selected items, None for each that kipy cannot read.

    KiCad sends some selected kinds without a type, and kipy's
    get_selection fails on those, on kinds it does not know and on a
    footprint holding a child of either."""
    return [_unwrapped(item) for item in _selected_messages(board)]


def _selected_messages(board: kipy.board.Board) -> list[AnyMessage]:
    """The selected items as KiCad sends them."""
    command = GetSelection()
    command.header.document.CopyFrom(board.document)
    return list(board.client.send(command, SelectionResponse).items)


def items_by_id(board: kipy.board.Board, ids: Sequence[KIID]) -> list[Wrapper]:
    """The items of `ids` that KiCad finds and kipy can read; kipy's
    get_items_by_id fails on the others, as get_selection does."""
    return [i for m in _messages_by_id(board, ids) if (i := _unwrapped(m)) is not None]


def footprints_by_id(
    board: kipy.board.Board, ids: Sequence[KIID]
) -> tuple[FootprintProto, ...]:
    """The footprints of `ids` that KiCad finds, as it sends them, those
    holding a child kipy cannot read included."""
    return _footprint_messages(_messages_by_id(board, ids))


def _messages_by_id(board: kipy.board.Board, ids: Sequence[KIID]) -> list[AnyMessage]:
    """The items of `ids` that KiCad finds, as it sends them."""
    if not ids:
        return []
    command = GetItemsById()
    command.header.document.CopyFrom(board.document)
    command.items.extend(ids)
    return list(board.client.send(command, GetItemsResponse).items)


def _footprints(board: kipy.board.Board) -> list[kbt.FootprintInstance]:
    """Every footprint of the board, less the children of its definition
    that kipy cannot read, such as KiCad 10's points: kipy's
    get_footprints fails on a footprint holding one."""
    footprints: list[kbt.FootprintInstance] = []
    for proto in _board_footprint_messages(board):
        children = proto.definition.items
        readable = [c for c in children if _unwrapped(c) is not None]
        del children[:]
        children.extend(readable)
        footprints.append(kbt.FootprintInstance(proto=proto))
    return footprints


def _board_footprint_messages(board: kipy.board.Board) -> tuple[FootprintProto, ...]:
    """Every footprint of the board as KiCad sends it, every child kept."""
    command = GetItems()
    command.header.document.CopyFrom(board.document)
    command.types.append(KiCadObjectType.KOT_PCB_FOOTPRINT)
    return _footprint_messages(board.client.send(command, GetItemsResponse).items)


def _read_footprints(
    board: kipy.board.Board,
    messages: Sequence[FootprintProto],
    enabled: Collection[BoardLayer.ValueType],
) -> list[Footprint]:
    """`messages` as records, on the board's `enabled` copper layers; the
    board file's text is read once, for groups, only when there are any."""
    if not messages:
        return []
    text = board.get_as_string()
    grouped = grouped_ids(board, board_text=text)
    own = _own_groups(text, [m.id.value for m in messages])
    return [
        _footprint_record(m, m.id.value in grouped, m.id.value in own, enabled)
        for m in messages
    ]


def _courtyards(footprints: Iterable[kbt.FootprintInstance]) -> tuple[Courtyard, ...]:
    """The courtyard of each of `footprints` on each side it draws one,
    its shapes there joined end to end as the board outline's are
    (`read_edge_paths`). A courtyard that does not close is left out and
    logged: KiCad's DRC reports it as malformed."""
    found: list[Courtyard] = []
    for f in footprints:
        reference = f.reference_field.text.value
        paths: dict[str, list[list[Point2]]] = {}
        for shape in f.definition.shapes:
            layer = canonical_name(shape.layer)
            if layer in COURTYARD_LAYERS:
                paths.setdefault(layer, []).extend(_edge_paths(shape))
        for layer, drawn in paths.items():
            if not edge_paths_closed(drawn):
                logger.debug(
                    f"Ignoring the courtyard of {reference} on {layer}: "
                    "its outline does not close"
                )
                continue
            outline = outline_from_edge_paths(drawn)
            found.append(Courtyard(f.id.value, reference, layer, outline))
    return tuple(found)


def _footprint_record(
    message: FootprintProto,
    grouped: bool,
    own_group: bool,
    enabled: Collection[BoardLayer.ValueType],
) -> Footprint:
    children = [
        c for item in message.definition.items if (c := _unwrapped(item)) is not None
    ]
    pads = [c for c in children if isinstance(c, kbt.Pad)]
    shapes = [c for c in children if isinstance(c, kbt.BoardShape)]
    fields = (
        message.reference_field,
        message.value_field,
        message.datasheet_field,
        message.description_field,
    )
    texts = _rendered(
        [
            *(
                c
                for c in children
                if isinstance(c, kbt.BoardText | kbt.BoardTextBox | kbt.Field)
            ),
            *(kbt.Field(proto_ref=f) for f in fields),
        ]
    )
    copper = {
        *(L for p in pads for L in p.padstack.layers),
        *(s.layer for s in shapes),
    }
    reference = kbt.Field(proto_ref=message.reference_field).text.value
    return Footprint(
        id=message.id.value,
        reference=reference,
        position=(message.position.x_nm, message.position.y_nm),
        angle=message.orientation.value_degrees,
        layer=canonical_name(message.layer),
        locked=message.locked == LockedState.LS_LOCKED,
        grouped=grouped,
        own_group=own_group,
        pad_ids=tuple(p.id.value for p in pads),
        shape_layers={s.id.value: canonical_name(s.layer) for s in shapes},
        children=tuple(item.type_url for item in message.definition.items),
        copper_texts=tuple(
            f"copper text '{t.value}' on {canonical_name(t.layer)}"
            for t in texts
            if is_copper_layer(t.layer)
        ),
        copper_layers=frozenset(
            canonical_name(L) for L in copper if is_copper_layer(L) and L in enabled
        ),
        drilled=any(_drill(p.padstack)[0] > 0 for p in pads),
        rotation_held=_rotation_held(reference, children),
        message=message,
    )


def _rotation_held(reference: str, children: Iterable[Wrapper]) -> bool:
    """Whether the `ROTATE_FIELD` among the `children` of the footprint
    `reference` is false, in any case and trimmed; a value neither true nor
    false is ignored and logged."""
    for c in children:
        if isinstance(c, kbt.Field) and c.name == ROTATE_FIELD:
            value = c.text.value
            match value.strip().lower():
                case "false":
                    return True
                case "true":
                    return False
                case _:
                    logger.warning(
                        f"Footprint {reference} gives {ROTATE_FIELD} as "
                        f"{value!r}, which is not true or false; it is ignored"
                    )
                    return False
    return False


_FOOTPRINT_UUID = '(uuid "{}")'
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|\((\w*)|\)')
"""A string, an opening parenthesis with the word after it, or a closing
one, in KiCad's board file text."""


def _own_groups(text: str, ids: Iterable[str]) -> frozenset[str]:
    """The footprints of `ids` that hold a group of their own in the board
    file's `text`: KiCad sends no such group in a footprint's message, and
    an update from the message drops it."""
    found: set[str] = set()
    for fp_id in ids:
        at = text.find(_FOOTPRINT_UUID.format(fp_id))
        start = text.rfind("(footprint ", 0, at) if at >= 0 else -1
        if start >= 0 and _holds_group(text, start):
            found.add(fp_id)
    return frozenset(found)


def _holds_group(text: str, start: int) -> bool:
    """Whether the block opening at `start` in `text` holds a group."""
    depth = 0
    for token in _TOKEN.finditer(text, start):
        if token[0] == ")":
            depth -= 1
            if depth == 0:
                return False
        elif token[0].startswith("("):
            depth += 1
            if depth == 2 and token[1] == "group":
                return True
    return False


def _footprint_message(item: AnyMessage) -> FootprintProto:
    """`item`, a footprint as KiCad sends it, unpacked by hand: kipy fails
    on a footprint holding a child it cannot read."""
    proto = FootprintProto()
    item.Unpack(proto)
    return proto


def _footprint_messages(items: Iterable[AnyMessage]) -> tuple[FootprintProto, ...]:
    """The footprints among `items`, each once."""
    found: dict[str, FootprintProto] = {}
    for item in items:
        if item.Is(FootprintProto.DESCRIPTOR):
            proto = _footprint_message(item)
            found.setdefault(proto.id.value, proto)
    return tuple(found.values())


def _item_id(item: AnyMessage) -> str | None:
    """The id of the board item `item` holds, None for one kipy cannot
    read, but for a footprint."""
    if item.Is(FootprintProto.DESCRIPTOR):
        return _footprint_message(item).id.value
    wrapped = _unwrapped(item)
    return None if wrapped is None else cast(kbt.BoardItem, wrapped).id.value


def _unwrapped(item: AnyMessage) -> Wrapper | None:
    try:
        return kbt.unwrap(item)
    except ValueError, NotImplementedError:
        return None


def read_board(board: kipy.board.Board, *, with_footprints: bool = False) -> Selection:
    """Every track, arc and via on the board, whatever KiCad shows or lets
    be selected, as `read_selection` reads them, and `with_footprints`
    every footprint, as a selected one is kept; the members of the board's
    groups and tuning patterns, at any depth, are held as a selected
    group's are, and its footprints are among the footprints.

    The held members are `grouped_ids`'."""
    items: list[Wrapper] = [*board.get_tracks(), *board.get_vias()]
    held = grouped_ids(board)
    selection = _selection(
        board,
        [(i, cast(kbt.BoardItem, i).id.value in held) for i in items],
        _board_footprint_messages(board) if with_footprints else (),
    )
    if selection is None:
        raise SelectionError(
            "board has no tracks, vias or footprints"
            if with_footprints
            else "board has no tracks or vias"
        )
    return replace(selection, whole_board=True)


def grouped_ids(
    board: kipy.board.Board, *, board_text: str | None = None
) -> frozenset[str]:
    """The ids of the members of the board's groups and tuning patterns,
    at any depth, groups left out, footprints kipy cannot read included.

    `get_groups` leaves tuning patterns out and KiCad refuses a query for
    generators, so their ids come from the board file's `(generated (uuid
    ...))` blocks, its text read unless given as `board_text`; fetched by
    id, each is a group, as when selected."""
    text = board.get_as_string() if board_text is None else board_text
    ids = [KIID(value=i) for i in _GENERATED.findall(text)]
    patterns = items_by_id(board, ids)
    groups = [*board.get_groups(), *(p for p in patterns if isinstance(p, kbt.Group))]
    return frozenset(
        i for m in _grouped(board, groups) if (i := _item_id(m)) is not None
    )


def _selection(
    board: kipy.board.Board,
    items: Iterable[tuple[Wrapper | None, bool]],
    footprints: tuple[FootprintProto, ...] = (),
) -> Selection | None:
    """The tracks, arcs and vias among `items`, each with whether it is
    held, and `footprints`; None when there are none of either."""
    segments: list[Segment] = []
    arcs: list[Arc] = []
    vias: list[Via] = []
    for item, held in items:
        if isinstance(item, kbt.Track):
            segments.append(replace(segment_from_track(item), held=held))
        elif isinstance(item, kbt.ArcTrack):
            arcs.append(replace(arc_from_kipy(item), held=held))
            segments += arcs[-1].segments()
        elif isinstance(item, kbt.Via):
            via = via_from_kipy(item)
            vias.append(replace(via, locked=True) if held else via)
    if not segments and not vias and not footprints:
        return None
    read = tuple(vias)
    # A locked via stays fixed whatever its net.
    unlocked = any(not v.locked for v in read)
    nets = frozenset(n.name for n in board.get_nets()) if unlocked else frozenset[str]()
    return Selection(segments, read, tuple(arcs), nets, footprints=footprints)


def _grouped(board: kipy.board.Board, groups: Sequence[kbt.Group]) -> list[AnyMessage]:
    """The items of `groups`, and of the groups in those, as KiCad sends
    them, those kipy cannot read included, each group read once. kipy
    leaves a selected group's `items` empty; its proto lists their ids."""
    members: list[AnyMessage] = []
    seen: set[str] = set()
    while groups:
        fresh = {g.id.value: g for g in groups if g.id.value not in seen}
        seen |= fresh.keys()
        ids = [KIID(value=i.value) for g in fresh.values() for i in g.proto.items]
        found = _messages_by_id(board, ids)
        members += [m for m in found if not m.Is(GroupProto.DESCRIPTOR)]
        groups = [g for m in found if isinstance(g := _unwrapped(m), kbt.Group)]
    return members


def read_user_frame(board: kipy.board.Board) -> UserFrame:
    """The frame kibends prints coordinates in, at the board's grid origin."""
    return UserFrame(_mm(board.get_origin(BoardOriginType.BOT_GRID)))


def segment_from_track(t: kbt.Track) -> Segment:
    return Segment(
        id=t.id.value,
        start=(t.start.x, t.start.y),
        end=(t.end.x, t.end.y),
        width=t.width,
        layer=canonical_name(t.layer),
        net=t.net.name,
        locked=t.locked,
    )


def arc_from_kipy(a: kbt.ArcTrack) -> Arc:
    return Arc(
        id=a.id.value,
        start=(a.start.x, a.start.y),
        mid=(a.mid.x, a.mid.y),
        end=(a.end.x, a.end.y),
        width=a.width,
        layer=canonical_name(a.layer),
        net=a.net.name,
        locked=a.locked,
    )


# ---- geometry -----------------------------------------------------------------


def arc_points(start: Point2, mid: Point2, end: Point2) -> list[Point2]:
    """Tessellate the circular arc through start, mid and end. An arc that
    ends where it starts is the whole circle with mid opposite start, as
    KiCad gives a circular zone outline."""
    if start == end == mid:
        return [start, end]
    if start == end:
        ux, uy = (start[0] + mid[0]) / 2, (start[1] + mid[1]) / 2
        r = math.hypot(start[0] - ux, start[1] - uy)
        a1 = math.atan2(start[1] - uy, start[0] - ux)
        sweep = 2 * math.pi
    else:
        (x1, y1), (x2, y2), (x3, y3) = start, mid, end
        d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        if abs(d) < COLLINEAR_EPSILON:
            return [start, end]
        s1, s2, s3 = x1**2 + y1**2, x2**2 + y2**2, x3**2 + y3**2
        ux = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
        uy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
        r = math.hypot(x1 - ux, y1 - uy)
        a1, a2, a3 = (math.atan2(p[1] - uy, p[0] - ux) for p in (start, mid, end))
        sweep = (a3 - a1) % (2 * math.pi)
        if (a2 - a1) % (2 * math.pi) > sweep:
            sweep -= 2 * math.pi
    n = max(MIN_ARC_SEGMENTS, math.ceil(abs(sweep) / ARC_SEGMENT_ANGLE))
    pts = [
        (ux + r * math.cos(a1 + sweep * i / n), uy + r * math.sin(a1 + sweep * i / n))
        for i in range(1, n)
    ]
    # Keep the exact endpoints so neighbouring segments still meet.
    return [start, *pts, end]


def circle_points(centre: Point2, radius: float) -> list[Point2]:
    n = max(MIN_ARC_SEGMENTS, math.ceil(2 * math.pi / ARC_SEGMENT_ANGLE))
    cx, cy = centre
    pts = [
        (
            cx + radius * math.cos(2 * math.pi * i / n),
            cy + radius * math.sin(2 * math.pi * i / n),
        )
        for i in range(n)
    ]
    return [*pts, pts[0]]


def valid_polygon(
    shell: Sequence[Point2], holes: Sequence[Sequence[Point2]] = ()
) -> BaseGeometry:
    poly = Polygon(shell, list(holes))
    return poly if poly.is_valid else poly.buffer(0)


def _snap(p: Point2) -> Point2:
    return (round(p[0], EDGE_DECIMALS), round(p[1], EDGE_DECIMALS))


def _edge_lines(paths: Iterable[Sequence[Point2]]) -> list[LineString]:
    return [LineString([_snap(p) for p in path]) for path in paths if len(path) >= 2]


def edge_paths_closed(paths: Iterable[Sequence[Point2]]) -> bool:
    """Whether the Edge.Cuts paths form closed loops and nothing else.

    An open outline around a closed cutout still polygonises to the cutout,
    so the dangling and cut edges are what tell an open outline apart.
    """
    lines = _edge_lines(paths)
    if not lines:
        return False
    polygons, cuts, dangles, invalid = shapely.polygonize_full(
        shapely.get_parts(unary_union(lines))
    )
    return not shapely.is_empty(polygons) and all(
        shapely.is_empty(g) for g in (cuts, dangles, invalid)
    )


def outline_from_edge_paths(paths: Iterable[Sequence[Point2]]) -> BaseGeometry:
    """Board area polygonised from Edge.Cuts paths.

    Closed Edge.Cuts loops nest even-odd: a loop inside the outline is a
    cutout, a loop inside a cutout is board again.
    """
    lines = _edge_lines(paths)
    if not lines:
        return Polygon()
    outline: BaseGeometry = Polygon()
    for face in polygonize(unary_union(lines)):
        outline = outline.symmetric_difference(Polygon(face.exterior))
    return outline


# ---- kipy conversion ------------------------------------------------------------


def _mm(v: Vector2) -> Point2:
    return (v.x / NM_PER_MM, v.y / NM_PER_MM)


def _ring(polyline: PolyLine) -> list[Point2]:
    pts: list[Point2] = []
    for node in polyline.nodes:
        if node.has_point:
            pts.append(_mm(node.point))
        else:
            a = node.arc
            pts.extend(arc_points(_mm(a.start), _mm(a.mid), _mm(a.end)))
    return pts


def _polygon(pwh: PolygonWithHoles) -> BaseGeometry:
    return valid_polygon(_ring(pwh.outline), [_ring(h) for h in pwh.holes])


def _pad_kind(pad_type: PadType.ValueType) -> PadKind:
    return {
        PadType.PT_SMD: PadKind.SMD,
        PadType.PT_PTH: PadKind.PTH,
        PadType.PT_NPTH: PadKind.NPTH,
    }.get(pad_type, PadKind.OTHER)


def _pad_shapes(
    board: kipy.board.Board, pads: Sequence[kbt.Pad], layer_id: BoardLayer.ValueType
) -> dict[str, BaseGeometry]:
    """Pad copper on one layer, by pad id.

    `get_pad_shapes_as_polygons` silently drops pads with no shape on the
    layer, so the result can't be zipped with the request. Ask only for pads
    whose padstack lists the layer and fall back to per-pad queries if the
    lengths still differ.
    """
    on = [p for p in pads if layer_id in set(p.padstack.layers)]
    if not on:
        return {}
    result: list[PolygonWithHoles | None] = list(
        board.get_pad_shapes_as_polygons(on, layer_id)
    )
    if len(result) != len(on):
        logger.debug("Pad shape query dropped pads; querying one by one")
        result = [board.get_pad_shapes_as_polygons(p, layer_id) for p in on]
    return {
        pad.id.value: _polygon(pwh)
        for pad, pwh in zip(on, result, strict=True)
        if pwh is not None
    }


def _clearance_override(proto_owner: Message, field_name: str) -> float | None:
    if not proto_owner.HasField(field_name):
        return None
    value_nm: int = getattr(proto_owner, field_name).value_nm
    return value_nm / NM_PER_MM


def _read_pads(
    pads: Sequence[kbt.Pad],
    footprints: Sequence[kbt.FootprintInstance],
    owners: Mapping[str, str],
) -> tuple[Pad, ...]:
    """Every pad with no `shape` yet; the caller sets each layer's copper.
    Its owner is the footprint `owners` gives it, else its parent."""
    refs = {f.id.value: f.reference_field.text.value for f in footprints}
    fp_overrides = {
        f.id.value: _clearance_override(f.proto.overrides, "copper_clearance")
        for f in footprints
    }
    out: list[Pad] = []
    for p in pads:
        drill, slot = _drill(p.padstack)
        parent = p.parent.value if p.parent is not None else None
        override = _clearance_override(p.proto, "copper_clearance_override")
        if override is None and parent is not None:
            override = fp_overrides.get(parent)
        ref = refs.get(parent) if parent is not None else None
        out.append(
            Pad(
                id=p.id.value,
                name=f"{ref}:{p.number}" if ref else p.id.value,
                net=p.net.name,
                kind=_pad_kind(p.pad_type),
                position=_mm(p.position),
                drill=drill,
                shape=None,
                clearance_override=override,
                slot=slot,
                owner=owners.get(p.id.value, parent),
            )
        )
    return tuple(out)


def _drill(padstack: kbt.PadStack) -> tuple[float, Point2]:
    """A pad's drill as a capsule (`Pad.drill`, `Pad.slot`), as KiCad's
    `PAD::BuildEffectiveShapes` builds its hole: a round drill's diameter is
    its x size, and a slot's segment runs along its long axis, rotated with
    the pad as `RotatePoint` rotates it, anticlockwise on screen with y down."""
    size = padstack.drill.diameter
    x = size.x
    y = x if padstack.drill.shape == DrillShape.DS_CIRCLE else size.y
    width = min(x, y)
    half_x, half_y = (x - width) / 2, (y - width) / 2
    angle = math.radians(padstack.angle.degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    return width / NM_PER_MM, (
        (half_x * cos + half_y * sin) / NM_PER_MM,
        (half_y * cos - half_x * sin) / NM_PER_MM,
    )


def circle_centre(a: Point2, b: Point2, c: Point2) -> Point2 | None:
    """The centre of the circle through `a`, `b` and `c`, None where they
    are collinear."""
    (ax, ay), (bx, by), (cx, cy) = a, b, c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if d == 0.0:
        return None
    sa, sb, sc = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    return (
        (sa * (by - cy) + sb * (cy - ay) + sc * (ay - by)) / d,
        (sa * (cx - bx) + sb * (ax - cx) + sc * (bx - ax)) / d,
    )


def _read_track(t: kbt.Track | kbt.ArcTrack) -> Track:
    centre = None
    if isinstance(t, kbt.ArcTrack):
        start, mid, end = _mm(t.start), _mm(t.mid), _mm(t.end)
        line = LineString(arc_points(start, mid, end))
        centre = circle_centre(start, mid, end)
    else:
        line = LineString([_mm(t.start), _mm(t.end)])
    return Track(
        id=t.id.value,
        net=t.net.name,
        width=t.width / NM_PER_MM,
        centreline=line,
        arc_centre=centre,
    )


def via_from_kipy(v: kbt.Via) -> Via:
    drill = v.padstack.drill
    span = (drill.start_layer, drill.end_layer)
    if BoardLayer.BL_UNKNOWN in span:
        # As kipy's Via.type setter does; an unknown layer would otherwise
        # take the via off every layer.
        span = (BoardLayer.BL_F_Cu, BoardLayer.BL_B_Cu)
    return Via(
        id=v.id.value,
        net=v.net.name,
        position=_mm(v.position),
        diameter=v.diameter / NM_PER_MM,
        drill=v.drill_diameter / NM_PER_MM,
        span=(canonical_name(span[0]), canonical_name(span[1])),
        locked=v.locked,
    )


def read_vias(board: kipy.board.Board) -> tuple[Via, ...]:
    """Every via of the board, as `via_from_kipy` reads it."""
    return tuple(via_from_kipy(v) for v in board.get_vias())


def _rectangle_ring(shape: common_types.Rectangle) -> list[Point2]:
    """The closed outline of a rectangle, with arcs at rounded corners."""
    (ax, ay), (bx, by) = _mm(shape.top_left), _mm(shape.bottom_right)
    x0, x1, y0, y1 = min(ax, bx), max(ax, bx), min(ay, by), max(ay, by)
    # kipy 0.8.0 has no accessor for the corner radius KiCad 10 added, and
    # copper text renders as a plain Rectangle, so the proto is the only source.
    proto = shape._graphic_proto  # pyright: ignore[reportPrivateUsage]
    r = proto.rectangle.corner_radius.value_nm / NM_PER_MM
    r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
    if r <= 0:
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    d = r * (1 - math.sqrt(0.5))
    corners = [
        ((x1 - r, y0), (x1 - d, y0 + d), (x1, y0 + r)),
        ((x1, y1 - r), (x1 - d, y1 - d), (x1 - r, y1)),
        ((x0 + r, y1), (x0 + d, y1 - d), (x0, y1 - r)),
        ((x0, y0 + r), (x0 + d, y0 + d), (x0 + r, y0)),
    ]
    ring = [p for start, mid, end in corners for p in arc_points(start, mid, end)]
    return [*ring, ring[0]]


def _shape_geometry(
    shape: common_types.GraphicShape | kbt.BoardShape, min_stroke: float = 0.0
) -> BaseGeometry | None:
    """The area a drawn shape covers: its stroke, and its inside if filled.

    Returns None for a shape kind this does not convert.
    """
    half_stroke = max(shape.attributes.stroke.width / NM_PER_MM, min_stroke) / 2
    filled = shape.attributes.fill.filled
    area: BaseGeometry
    match shape:
        case common_types.Segment():
            return LineString([_mm(shape.start), _mm(shape.end)]).buffer(half_stroke)
        case common_types.Arc():
            path = arc_points(_mm(shape.start), _mm(shape.mid), _mm(shape.end))
            return LineString(path).buffer(half_stroke)
        case common_types.Circle():
            area = Point(_mm(shape.center)).buffer(shape.radius() / NM_PER_MM)
        case common_types.Rectangle():
            area = Polygon(_rectangle_ring(shape))
        case common_types.Polygon():
            area = unary_union([_polygon(p) for p in shape.polygons])
        case _:
            return None
    outline = area.buffer(half_stroke) if filled else area.boundary.buffer(half_stroke)
    return outline if not outline.is_empty else None


def _read_copper_shapes(
    shapes: Iterable[kbt.BoardShape], layer: str, owners: Mapping[str, str]
) -> list[Graphic]:
    """The copper shapes on `layer`, each owned by the footprint `owners`
    gives it."""
    graphics: list[Graphic] = []
    for s in shapes:
        if canonical_name(s.layer) != layer:
            continue
        geometry = _shape_geometry(s)
        if geometry is None:
            logger.warning(
                f"Ignoring copper {type(s).__name__} {s.id.value} on {layer}; "
                "only KiCad's DRC covers it"
            )
            continue
        description = f"copper shape {s.id.value}"
        owner = owners.get(s.id.value)
        arc = _arc_of(s)
        if arc is None:
            graphics.append(
                Graphic(
                    description,
                    s.net.name,
                    geometry,
                    id=s.id.value,
                    owner=owner,
                    kicad_id=s.id.value,
                )
            )
            continue
        centre, radius = arc
        inner = radius - s.attributes.stroke.width / NM_PER_MM / 2
        graphics.append(
            Graphic(
                description,
                s.net.name,
                geometry,
                centre,
                inner,
                s.id.value,
                owner,
                s.id.value,
            )
        )
    return graphics


def _arc_of(shape: kbt.BoardShape) -> tuple[Point2, float] | None:
    """The centre and radius of a drawn arc or circle, None for any other
    shape."""
    match shape:
        case kbt.BoardArc():
            start = _mm(shape.start)
            centre = circle_centre(start, _mm(shape.mid), _mm(shape.end))
            return None if centre is None else (centre, math.dist(start, centre))
        case kbt.BoardCircle():
            return _mm(shape.center), shape.radius() / NM_PER_MM
        case _:
            return None


Text = kbt.BoardText | kbt.BoardTextBox


def _texts(
    board: kipy.board.Board, footprints: Sequence[kbt.FootprintInstance]
) -> list[tuple[Text, str | None]]:
    """Every text and visible field, each with the id of the footprint
    holding it, None for the board."""
    texts: list[tuple[Text, str | None]] = [(t, None) for t in board.get_text()]
    for f in footprints:
        texts += [(t, f.id.value) for t in _rendered(f.texts_and_fields)]
    return texts


def _rendered(texts: Iterable[Text | kbt.Field]) -> list[Text]:
    """`texts` as KiCad renders them: a field only if visible."""
    return [
        t.text if isinstance(t, kbt.Field) else t
        for t in texts
        if not isinstance(t, kbt.Field) or t.visible
    ]


def _read_copper_text(
    board: kipy.board.Board,
    all_texts: Sequence[tuple[Text, str | None]],
    layer: str,
) -> list[Graphic]:
    """Copper text on `layer` as polygons, rendered by KiCad's GetTextAsShapes,
    each item of the net of its index among `all_texts` (`text_net`) and
    owned by the footprint given with it."""
    texts = [
        (k, t, owner)
        for k, (t, owner) in enumerate(all_texts)
        if canonical_name(t.layer) == layer
    ]
    if not texts:
        return []
    command = base_commands_pb2.GetTextAsShapes()
    for _, t, _ in texts:
        entry = command.text.add()
        if isinstance(t, kbt.BoardText):
            entry.text.CopyFrom(t.as_text().proto)
        else:
            entry.textbox.CopyFrom(t.as_textbox().proto)
    try:
        reply = board.client.send(command, base_commands_pb2.GetTextAsShapesResponse)
    except ApiError as e:
        # A busy KiCad refuses every later request too, so going on without
        # the text would only postpone the failure.
        if e.code == ApiStatusCode.AS_BUSY:
            raise
        logger.warning(
            f"KiCad could not render the copper text on {layer} ({e}); "
            "only KiCad's DRC covers it"
        )
        return []
    graphics: list[Graphic] = []
    for (k, t, owner), rendered in zip(texts, reply.text_with_shapes, strict=True):
        stroke = t.attributes.stroke_width / NM_PER_MM
        parts = [
            _shape_geometry(s, stroke)
            for s in common_types.CompoundShape(rendered.shapes).shapes
        ]
        geometry = unary_union([p for p in parts if p is not None])
        if not geometry.is_empty:
            net = text_net(k)
            graphics.append(
                Graphic(
                    f"copper text '{t.value}'",
                    net,
                    geometry,
                    id=net,
                    owner=owner,
                    kicad_id=t.id.value or None,
                )
            )
    return graphics


def _read_keepouts(
    zones: Iterable[kbt.Zone],
    layer: str,
    keeps_out: Callable[[RuleAreaSettings], bool],
) -> tuple[RuleArea, ...]:
    """The outlines of the rule areas on `layer` whose settings `keeps_out`."""
    return tuple(
        RuleArea(z.id.value, _polygon(PolygonWithHoles(p)))
        for z in zones
        if z.type == ZoneType.ZT_RULE_AREA
        and keeps_out(z.proto.rule_area_settings)
        and layer in {canonical_name(L) for L in z.layers}
        for p in z.proto.outline.polygons
    )


@dataclass(frozen=True)
class _BoardCopper:
    """What one board read already holds, for finding the copper at a via."""

    tracks: Sequence[kbt.Track | kbt.ArcTrack]
    kipy_pads: Sequence[kbt.Pad]
    pads: Sequence[Pad]
    pad_shapes: Mapping[str, Mapping[str, BaseGeometry]]
    """Pad copper by layer read, then by pad id."""
    vias: Sequence[Via]
    shapes: Sequence[kbt.BoardShape]


class _Copper(NamedTuple):
    net: str
    layer: str
    geometry: BaseGeometry
    reach: float
    """How far the copper extends beyond `geometry`: a track's half width."""
    contact: ViaContact


@dataclass(frozen=True)
class ViaCopper:
    """The same-net copper that may touch the `selected` vias of one read,
    on the copper layers they span: tracks, pads on every layer they lie
    on, copper shapes, and the board's `vias`; copper zones left out."""

    selected: tuple[Via, ...]
    copper: tuple[_Copper, ...]
    vias: tuple[Via, ...]
    pad_layers: frozenset[str]
    """The copper layers whose pad copper the read holds."""

    def contacts(
        self, carried: Mapping[str, Sequence[CarriedDisc]]
    ) -> dict[str, tuple[ViaContact, ...]]:
        """By id of each selected via, with the discs of the chain ends it
        carries (`carried`, by via id), the copper on a layer it spans that
        touches its ring or a carried disc on that layer, one contact on
        each layer touched. A carried disc can be wider than the ring, and
        copper on another layer that reaches only it does not touch the via.

        Another via that touches it is a contact on each layer they share
        among those the read knows of: the layers whose pads it read, those
        their spans end on and those of the carried discs. Reading every
        copper layer, as a run moving vias does, finds it on each layer
        they share."""
        return {
            via.id: tuple(sorted(self._touching(via, carried.get(via.id, ()))))
            for via in self.selected
        }

    def _touching(self, via: Via, carried: Sequence[CarriedDisc]) -> set[ViaContact]:
        def discs(layer: str) -> list[Disc]:
            """The via's copper on `layer`."""
            return [
                via.ring,
                *(Disc(d.centre, d.radius) for d in carried if d.layer == layer),
            ]

        def via_reaches(other: Via, layer: str) -> bool:
            return any(
                math.dist(other.position, d.centre) <= d.radius + other.diameter / 2
                for d in discs(layer)
            )

        every_disc = [via.ring, *(Disc(d.centre, d.radius) for d in carried)]

        def near(other: Via) -> bool:
            """Whether `other` reaches any of the via's discs on any layer:
            a cheap test before the layers they share."""
            return any(
                math.dist(other.position, d.centre) <= d.radius + other.diameter / 2
                for d in every_disc
            )

        def shared(other: Via) -> list[str]:
            known = {
                *self.pad_layers,
                *via.span,
                *other.span,
                *(d.layer for d in carried),
            }
            return sorted(L for L in known if via.reaches(L) and other.reaches(L))

        return {
            c.contact
            for c in self.copper
            if c.net == via.net
            and via.reaches(c.layer)
            and any(
                c.geometry.distance(Point(d.centre)) <= d.radius + c.reach
                for d in discs(c.layer)
            )
        } | {
            ViaContact(f"via {other.id}", layer, via_id=other.id)
            for other in self.vias
            if other.net == via.net
            and other.id != via.id
            and via.shares_layer(other)
            and near(other)
            for layer in shared(other)
            if via_reaches(other, layer)
        }


def _via_copper(
    board: kipy.board.Board,
    selected: Sequence[Via],
    copper: _BoardCopper,
    enabled: set[BoardLayer.ValueType] | None,
) -> ViaCopper:
    """The copper of `selected`'s nets that may touch them, from what the
    read holds.

    Pad copper on layers the snapshot did not read costs one request per
    such layer, asked only for pads of the vias' nets, and one for the
    board's `enabled` layers unless the caller has them.
    """
    if not selected:
        return ViaCopper((), (), (), frozenset(copper.pad_shapes))
    nets = {v.net for v in selected}
    pad_shapes = dict(copper.pad_shapes)
    of_nets = [p for p in copper.kipy_pads if p.net.name in nets]
    unread = {L for p in of_nets for L in p.padstack.layers if is_copper_layer(L)} - {
        layer_from_canonical_name(layer) for layer in pad_shapes
    }
    if unread:
        # A through-hole pad may list every copper layer KiCad knows of.
        unread &= set(board.get_enabled_layers()) if enabled is None else enabled
    for layer_id in sorted(unread):
        pad_shapes[canonical_name(layer_id)] = _pad_shapes(board, of_nets, layer_id)
    names = {p.id: p.name for p in copper.pads}
    found = [
        _Copper(
            t.net.name,
            layer,
            track.centreline,
            track.width / 2,
            ViaContact(f"track {track.id} on {layer}", layer, track.id),
        )
        for t in copper.tracks
        if t.net.name in nets
        for track, layer in ((_read_track(t), canonical_name(t.layer)),)
    ]
    found += [
        _Copper(
            p.net.name,
            layer,
            shape,
            0.0,
            ViaContact(f"pad {names[p.id.value]}", layer, pad_id=p.id.value),
        )
        for p in of_nets
        for layer, on_layer in pad_shapes.items()
        if (shape := on_layer.get(p.id.value)) is not None
    ]
    found += [
        _Copper(
            s.net.name,
            layer,
            geometry,
            0.0,
            ViaContact(f"copper shape {s.id.value} on {layer}", layer),
        )
        for s in copper.shapes
        if s.net.name in nets
        and is_copper_layer(s.layer)
        and (geometry := _shape_geometry(s)) is not None
        for layer in (canonical_name(s.layer),)
    ]
    return ViaCopper(
        tuple(selected),
        tuple(found),
        tuple(v for v in copper.vias if v.net in nets),
        frozenset(pad_shapes),
    )


class _ZoneRegions:
    """The board's zones, with each outline and region (`_zone_region`)
    built once, when first asked for, and shared by every via and pad that
    asks after it."""

    def __init__(self, zones: Sequence[kbt.Zone]) -> None:
        self.zones = zones
        self._outlines: dict[int, BaseGeometry] = {}
        self._regions: dict[tuple[int, str], BaseGeometry] = {}

    def of_net(self, net: str) -> list[tuple[int, kbt.Zone]]:
        """The copper zones of `net`, with their indices. A zone with no net
        is of no net, the empty one included (`_zone_net`)."""
        return [(k, z) for k, z in self.copper() if _zone_net(z) == net]

    def copper(self) -> list[tuple[int, kbt.Zone]]:
        """The copper zones, with their indices."""
        return [
            (k, z) for k, z in enumerate(self.zones) if z.type == ZoneType.ZT_COPPER
        ]

    def outline(self, k: int) -> BaseGeometry:
        if k not in self._outlines:
            self._outlines[k] = _outline(self.zones[k])
        return self._outlines[k]

    def region(self, k: int, layer: str) -> BaseGeometry:
        if (k, layer) not in self._regions:
            self._regions[k, layer] = _zone_region(self.zones, self.zones[k], layer)
        return self._regions[k, layer]


def _zone_net(zone: kbt.Zone) -> str | None:
    """`zone`'s net name, or None for a zone with no net, which matches no
    copper's net, not even copper of no net: KiCad's fill of such a zone
    connects nothing and keeps the zone's clearance from all copper."""
    return zone.net.name if zone.net is not None and zone.net.name else None


def _via_zones(
    zones: _ZoneRegions, vias: Sequence[Via]
) -> dict[str, tuple[ViaZone, ...]]:
    """By via id, the copper zones of each via's net that may connect to
    it, each with its region on the layers where it may: those the via
    spans on which the region reaches its ring (`_zone_region`). Whether
    its centre lies deep enough inside to move is `vias.movable_vias`'s to
    judge.

    Fills are never read: a fill holds where other copper stood at the last
    refill. Teardrops are not copper zones: KiCad reapplies them on the next
    refill.
    """
    found: dict[str, tuple[ViaZone, ...]] = {}
    for via in vias:
        centre = Point(via.position)
        ring = via.diameter / 2
        connected: list[ViaZone] = []
        for k, z in zones.of_net(via.net):
            if zones.outline(k).distance(centre) > ring:
                continue
            reached = {
                layer: zones.region(k, layer)
                for layer in (canonical_name(L) for L in sorted(z.layers))
                if via.reaches(layer)
                and zones.region(k, layer).distance(centre) <= ring
            }
            if reached:
                connected.append(_connecting(z, reached))
        found[via.id] = tuple(connected)
    return found


def _connecting(zone: kbt.Zone, regions: Mapping[str, BaseGeometry]) -> ViaZone:
    """`zone` as one that may connect to copper of its net, with its
    `regions` on the layers where it may."""
    return ViaZone(
        zone.name or zone.id.value,
        regions,
        (zone.min_thickness or 0) / NM_PER_MM,
        (zone.clearance or 0) / NM_PER_MM,
    )


def _pad_zones(
    zones: _ZoneRegions,
    pads: Mapping[str, Sequence[Pad]],
    footprints: Iterable[Footprint],
) -> dict[str, tuple[ViaZone, ...]]:
    """By id of each pad of `footprints`, the copper zones of its net that
    may connect to it, as `_via_zones` finds a via's, with its copper on
    each layer read (`pads`) for the via's ring: those whose region there
    reaches its copper, each with its region on the layers where it does.

    A pad connects to a zone as its own zone connection says, else its
    footprint's, else the zone's, as KiCad resolves an inherited one; one
    that resolves to none has no zone there."""
    shapes: dict[str, dict[str, BaseGeometry]] = defaultdict(dict)
    for layer, on_layer in pads.items():
        for pad in on_layer:
            if pad.shape is not None:
                shapes[pad.id][layer] = pad.shape
    found: dict[str, tuple[ViaZone, ...]] = {}
    for f in footprints:
        children = (_unwrapped(c) for c in f.message.definition.items)
        for pad in (c for c in children if isinstance(c, kbt.Pad)):
            own = _connection(
                pad.proto.pad_stack.zone_settings.zone_connection,
                f.message.overrides.zone_connection,
            )
            copper = shapes.get(pad.id.value, {})
            connected: list[ViaZone] = []
            for k, z in zones.of_net(pad.net.name):
                connection = z.proto.copper_settings.connection.zone_connection
                if _connection(own, connection) == ZoneConnectionStyle.ZCS_NONE:
                    continue
                reached = {
                    layer: zones.region(k, layer)
                    for layer in (canonical_name(L) for L in sorted(z.layers))
                    if (shape := copper.get(layer)) is not None
                    and zones.outline(k).intersects(shape)
                    and zones.region(k, layer).intersects(shape)
                }
                if reached:
                    connected.append(_connecting(z, reached))
            found[pad.id.value] = tuple(connected)
    return found


_INHERITING = frozenset(
    {ZoneConnectionStyle.ZCS_UNKNOWN, ZoneConnectionStyle.ZCS_INHERITED}
)


def _connection(
    *styles: ZoneConnectionStyle.ValueType,
) -> ZoneConnectionStyle.ValueType:
    """The first of `styles` that inherits nothing, in KiCad's order of
    resolving them, else unknown."""
    return next(
        (s for s in styles if s not in _INHERITING), ZoneConnectionStyle.ZCS_UNKNOWN
    )


def _pad_connections(
    pads: Mapping[str, Sequence[Pad]],
    tracks: Mapping[str, Sequence[Track]],
    zones: _ZoneRegions,
) -> dict[str, frozenset[str]]:
    """By id of every plated through-hole pad with a net, the copper layers
    read on which copper of its net connects to it, as kistitch's
    `returnvia` counts them: a track whose copper, its centreline (an arc's
    chords) grown by half its width, meets the pad's copper there, or a
    copper zone whose region there (`_zone_region`) meets it.

    A layer on which the pad has no copper does not count. Fills are not
    read, as for `_via_zones`, so a zone counts where the next refill may
    reach the pad, whatever other-net copper stands between.
    """
    found: dict[str, set[str]] = {}
    for layer, on_layer in pads.items():
        of_net: dict[str, list[Track]] = defaultdict(list)
        for t in tracks.get(layer, ()):
            of_net[t.net].append(t)
        for pad in on_layer:
            if pad.kind is not PadKind.PTH or not pad.net:
                continue
            connected = found.setdefault(pad.id, set())
            if pad.shape is None:
                continue
            if _tracks_meet(pad.shape, of_net[pad.net]) or any(
                layer in {canonical_name(L) for L in z.layers}
                and zones.outline(k).intersects(pad.shape)
                and zones.region(k, layer).intersects(pad.shape)
                for k, z in zones.of_net(pad.net)
            ):
                connected.add(layer)
    return {pad_id: frozenset(layers) for pad_id, layers in found.items()}


def _moved_zones(
    zones: _ZoneRegions,
    tracks: Sequence[kbt.Track | kbt.ArcTrack],
    moved: Collection[str],
) -> dict[str, bool]:
    """By id of each track in `moved`, whether a copper zone region of its
    net on its own layer meets its copper, its centreline (an arc's chords)
    grown by half its width. Fills are not read, as for `_via_zones`."""
    wanted = set(moved)

    def meets(track: Track, layer: str) -> bool:
        return any(
            layer in {canonical_name(L) for L in z.layers}
            and _tracks_meet(zones.outline(k), [track])
            and _tracks_meet(zones.region(k, layer), [track])
            for k, z in zones.of_net(track.net)
        )

    return {
        t.id.value: meets(_read_track(t), canonical_name(t.layer))
        for t in tracks
        if t.id.value in wanted
    }


def _tracks_meet(shape: BaseGeometry, tracks: Sequence[Track]) -> bool:
    """Whether the copper of any of `tracks` meets `shape`."""
    if not tracks:
        return False
    lines = [touching_line(t.centreline) for t in tracks]
    reach = [t.width / 2 for t in tracks]
    gaps = shapely.distance(lines, shape)  # pyright: ignore[reportUnknownMemberType]
    return bool((gaps <= reach).any())


def _zone_layers(zones: Iterable[kbt.Zone]) -> dict[str, frozenset[str]]:
    """By net, the copper layers its copper zones lie on."""
    found: dict[str, set[str]] = defaultdict(set)
    for z in zones:
        if z.type == ZoneType.ZT_COPPER and z.net is not None and z.net.name:
            found[z.net.name].update(
                canonical_name(L) for L in z.layers if is_copper_layer(L)
            )
    return {net: frozenset(layers) for net, layers in found.items()}


def _zone_region(zones: Sequence[kbt.Zone], zone: kbt.Zone, layer: str) -> BaseGeometry:
    """Where the next refill may fill `zone` on `layer`, before it keeps
    clear of other nets' copper: its outline, with its own cut-outs, less
    the outline of each other copper zone of another net that may fill first,
    having the higher or the same priority (KiCad breaks a tie by uuid),
    grown by the larger of the two zones' clearances, and the outline of
    each rule area keeping out copper pour. A zone with no net is of
    another net than every other zone (`_zone_net`), so two zones of no net
    cut each other; KiCad's fill leaves no gap between them, which the
    clearance here overstates.

    Outlines alone, which the run does not move."""
    net = _zone_net(zone)
    own_clearance = (zone.clearance or 0) / NM_PER_MM
    areas: list[BaseGeometry] = []
    for z in zones:
        if layer not in {canonical_name(L) for L in z.layers}:
            continue
        outline = [_polygon(PolygonWithHoles(p)) for p in z.proto.outline.polygons]
        if z.type == ZoneType.ZT_RULE_AREA:
            if z.proto.rule_area_settings.keepout_copper:
                areas.extend(outline)
        elif (
            z.type == ZoneType.ZT_COPPER
            and z is not zone
            and (net is None or _zone_net(z) != net)
            and z.priority >= zone.priority
        ):
            gap = max(own_clearance, (z.clearance or 0) / NM_PER_MM)
            areas.extend(o.buffer(gap) for o in outline)
    return _outline(zone).difference(unary_union(areas))


def _outline(zone: kbt.Zone) -> BaseGeometry:
    """`zone`'s outline, with its own cut-outs."""
    return unary_union(
        [_polygon(PolygonWithHoles(p)) for p in zone.proto.outline.polygons]
    )


def _default_clearance(board: kipy.board.Board) -> float:
    for nc in board.get_project().get_net_classes():
        if nc.name == DEFAULT_NETCLASS and nc.clearance is not None:
            return nc.clearance / NM_PER_MM
    logger.warning(
        f"Project reports no {DEFAULT_NETCLASS} netclass clearance; "
        f"assuming {FALLBACK_CLEARANCE} mm"
    )
    return FALLBACK_CLEARANCE


def _read_netclasses(
    board: kipy.board.Board, nets: Sequence[str]
) -> dict[str, NetClass]:
    """The effective netclass of each net."""
    if not nets:
        return {}
    return board.get_netclass_for_nets([kbt.Net(name=n) for n in nets])


def _clearances(classes: Mapping[str, NetClass], default: float) -> dict[str, float]:
    """The netclass clearance of each net, mm."""
    return {
        name: default if nc.clearance is None else nc.clearance / NM_PER_MM
        for name, nc in classes.items()
    }


def _pair_gaps(
    classes: Mapping[str, NetClass], clearances: Mapping[str, float]
) -> dict[str, float]:
    """By net of a diff pair whose other net is among `classes`, the
    clearance between the two where the netclass of either sets a diff-pair
    gap narrower than its clearance: that gap, the larger of two.

    KiCad's DRC adds a rule for each netclass whose diff-pair gap is
    narrower than its clearance, setting the clearance to the gap between
    copper of the netclass and copper of the other net of its pair
    (`AB.isCoupledDiffPair()`): tracks, arcs, vias, pads and zones alike.
    The rule overrides the larger netclass clearance of the two, and with
    two such rules the one KiCad orders last wins, so the larger gap is
    kept here."""
    gaps: dict[str, float] = {}
    for net in classes:
        other = _core.complementary_net(net)
        if other is None or other not in classes:
            continue
        narrower = [
            gap
            for n in (net, other)
            if (gap := _gap(classes[n])) is not None and gap < clearances[n]
        ]
        if narrower:
            gaps[net] = max(narrower)
    return gaps


def _gap(netclass: NetClass) -> float | None:
    """The netclass's diff-pair gap, mm, None where it sets none."""
    gap = netclass.diff_pair_gap
    return None if gap is None else gap / NM_PER_MM


def read_edge_paths(shapes: Iterable[kbt.BoardShape]) -> list[list[Point2]]:
    """The Edge.Cuts paths among `shapes`."""
    return [
        path
        for s in shapes
        if canonical_name(s.layer) == EDGE_CUTS
        for path in _edge_paths(s)
    ]


def read_edge_arcs(shapes: Iterable[kbt.BoardShape]) -> EdgeArcs:
    """The chords of the Edge.Cuts arcs and circles among `shapes`, each
    with its arc's centre and radius."""
    arcs: dict[tuple[Point2, Point2], tuple[Point2, float]] = {}
    for s in shapes:
        arc = _arc_of(s) if canonical_name(s.layer) == EDGE_CUTS else None
        if arc is None:
            continue
        for path in _edge_paths(s):
            for a, b in pairwise(_snap(p) for p in path):
                arcs[(a, b)] = arcs[(b, a)] = arc
    return MappingProxyType(arcs)


def _edge_paths(shape: kbt.BoardShape) -> list[list[Point2]]:
    match shape:
        case kbt.BoardSegment():
            return [[_mm(shape.start), _mm(shape.end)]]
        case kbt.BoardArc():
            return [arc_points(_mm(shape.start), _mm(shape.mid), _mm(shape.end))]
        case kbt.BoardCircle():
            return [circle_points(_mm(shape.center), shape.radius() / NM_PER_MM)]
        case kbt.BoardRectangle():
            return [_rectangle_ring(shape)]
        case kbt.BoardPolygon():
            return [
                [*ring, ring[0]]
                for pwh in shape.polygons
                for ring in (_ring(pwh.outline), *(_ring(h) for h in pwh.holes))
            ]
        case _:
            logger.warning(
                f"Ignoring unsupported {canonical_name(shape.layer)} shape "
                f"{type(shape).__name__}"
            )
            return []
