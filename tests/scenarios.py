"""Synthetic boards for optimizer tests and plots, in inflated (clearance) space.

Distances are to the clearance boundary: a centreline at distance 0 runs at
exactly the required clearance from the copper.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
from distance_fields import BoolArray, Box, Disc, FloatArray, FreeSpace, Union, Walls
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from kibends.bursts import OptimizerSettings
from kibends.chain import Chain
from kibends.energy import EnergyParams, ObstacleField
from kibends.neighbours import ChainInput
from kibends.obstacles import (
    HOLE_CLEARANCE,
    HOLE_TO_HOLE,
    Board,
    ChainCentreline,
    board_items,
    build_courtyard_obstacles,
    build_obstacles,
    build_rigid_obstacles,
    build_rigid_stops,
    build_wall_obstacles,
    build_wall_stops,
    hole_net,
    own_net_stops,
)
from kibends.optimize import BodyInput, Outline, courtyard_outline, wall_outline
from kibends.pair_blocks import PairInput
from kibends.pair_layout import split_pair
from kibends.pairs import find_pair, offset_pair
from kibends.snapshot import (
    Courtyard,
    Graphic,
    LayerSnapshot,
    Pad,
    PadKind,
    Track,
    Via,
    ViaZone,
    text_net,
)
from kibends.vias import ChainEnd, StaticPad, ViaInput

ENVELOPE = 0.35
"""Clearance plus half track width, mm: the corner radius of inflated boxes."""

PARAMS = EnergyParams(
    repulsion=0.0,
    falloff_range=1.0,
    clearance_weight=50.0,
    standoff=0.02,
    points_per_edge=3,
)

Field = FreeSpace | Disc | Box | Walls | Union


@dataclass(frozen=True)
class Scenario:
    name: str
    polyline: FloatArray
    fixed: BoolArray
    field: Field
    params: EnergyParams = PARAMS


def endpoints_fixed(polyline: FloatArray) -> BoolArray:
    fixed = np.zeros(len(polyline), dtype=bool)
    fixed[[0, -1]] = True
    return fixed


def path(*vertices: tuple[float, float]) -> FloatArray:
    return np.array(vertices, dtype=float)


def chain(*vertices: tuple[float, float]) -> tuple[FloatArray, BoolArray]:
    polyline = path(*vertices)
    return polyline, endpoints_fixed(polyline)


WRAP_BOX = Box(6.5, 3.5, 2.0, 2.0, corner_radius=ENVELOPE)


def wrap() -> Scenario:
    """L-shaped path around a box sitting in the inner corner of the L."""
    polyline, fixed = chain((0.0, 0.0), (10.0, 0.0), (10.0, 10.0))
    return Scenario("wrap", polyline, fixed, WRAP_BOX)


CHANNEL_HALF_GAP = 1.0
CHANNEL_HUG = -0.8


def channel(repulsion: float) -> Scenario:
    """Straight path hugging one wall of a channel between pinned endpoints."""
    polyline, fixed = chain((0.0, CHANNEL_HUG), (20.0, CHANNEL_HUG))
    return Scenario(
        f"channel-repulsion-{repulsion}",
        polyline,
        fixed,
        Walls(CHANNEL_HALF_GAP),
        replace(PARAMS, repulsion=repulsion, falloff_range=1.5),
    )


TOPOLOGY_DISC = Disc(0.0, 0.0, 1.0)


def topology() -> Scenario:
    """Path left of a disc that lies on the straight line between its endpoints."""
    polyline, fixed = chain((-5.0, 0.0), (0.0, 2.0), (5.0, 0.0))
    return Scenario("topology", polyline, fixed, TOPOLOGY_DISC)


def pad_row() -> Scenario:
    """Path at exactly the clearance along the flat bottoms of a row of boxes."""
    boxes = [
        Box(x, 0.5, 0.6, 0.5, corner_radius=ENVELOPE) for x in (2.0, 4.0, 6.0, 8.0)
    ]
    polyline, fixed = chain((0.0, 0.0), (10.0, 0.0))
    return Scenario(
        "pad-row",
        polyline,
        fixed,
        Union(boxes),
        replace(PARAMS, repulsion=0.5),
    )


INSIDE_DISC = Disc(5.0, 0.0, 1.0)
INSIDE_VERTEX = (5.0, -0.5)


def starts_inside() -> Scenario:
    """Path with a kink to pull out and a vertex deep inside a disc."""
    polyline, fixed = chain((0.0, -2.0), (2.5, -4.0), INSIDE_VERTEX, (10.0, -2.0))
    return Scenario("starts-inside", polyline, fixed, INSIDE_DISC)


DETOUR_HALF_WIDTH = ENVELOPE
"""Half-width of the channel's free band: the copper gap is four envelopes."""
DETOUR_LENGTH = 20.0
DETOUR_POCKET_X = 10.0
DETOUR_RISE = 2.5
"""Height of the excursion: 5 mm up and back."""
DETOUR_LEG_OFFSET = 0.15
FAR_SIDE = 50.0


def detour() -> Scenario:
    """Straight channel with a dead-end side pocket the path detours 5 mm into."""
    w, x, rise = DETOUR_HALF_WIDTH, DETOUR_POCKET_X, DETOUR_RISE
    pocket_top = rise + DETOUR_LEG_OFFSET
    left_edge, right_edge = x - w, x + w
    obstacles = Union(
        [
            Box(x, -w - FAR_SIDE, FAR_SIDE, FAR_SIDE),
            Box(left_edge - FAR_SIDE, w + FAR_SIDE, FAR_SIDE, FAR_SIDE),
            Box(right_edge + FAR_SIDE, w + FAR_SIDE, FAR_SIDE, FAR_SIDE),
            Box(x, pocket_top + FAR_SIDE, FAR_SIDE, FAR_SIDE),
        ]
    )
    polyline, fixed = chain(
        (0.0, 0.0),
        (x - DETOUR_LEG_OFFSET, 0.0),
        (x - DETOUR_LEG_OFFSET, rise),
        (x + DETOUR_LEG_OFFSET, rise),
        (x + DETOUR_LEG_OFFSET, 0.0),
        (DETOUR_LENGTH, 0.0),
    )
    return Scenario("detour", polyline, fixed, obstacles)


GAP_DISCS = (Disc(5.0, 1.0, 0.8), Disc(5.0, -1.0, 0.8))


def narrow_gap() -> Scenario:
    """Path threading a 0.4 mm gap that the straight line would pass above."""
    polyline, fixed = chain((0.0, 2.5), (5.0, 0.0), (10.0, 2.5))
    return Scenario("narrow-gap", polyline, fixed, Union(GAP_DISCS))


PAIR_WIDTH = 0.2
PAIR_CLEARANCE = 0.2
PAIR_INFLATION = PAIR_WIDTH + PAIR_CLEARANCE
"""Distance two chains of different nets keep between their centrelines."""


@dataclass(frozen=True)
class ChainsScenario:
    """Several chains on one layer, each with its own static field."""

    name: str
    chains: tuple[ChainInput, ...]
    params: EnergyParams = PARAMS


def selected(
    description: str,
    net: str,
    field: ObstacleField,
    *vertices: tuple[float, float],
    layer: str = "F.Cu",
    width: float = PAIR_WIDTH,
) -> ChainInput:
    polyline, fixed = chain(*vertices)
    return ChainInput(
        ChainCentreline(description, net, width, PAIR_CLEARANCE, polyline),
        layer,
        fixed,
        field,
    )


def channel_pair() -> ChainsScenario:
    """Two chains hugging opposite walls of a channel, each the other's obstacle."""
    walls = Walls(CHANNEL_HALF_GAP)
    hug = -CHANNEL_HUG
    return ChainsScenario(
        "channel-pair",
        (
            selected("A", "A", walls, (0.0, hug), (20.0, hug)),
            selected("B", "B", walls, (0.0, -hug), (20.0, -hug)),
        ),
        replace(PARAMS, repulsion=1.0, falloff_range=1.5),
    )


def uneven_channel_pair() -> ChainsScenario:
    """The channel pair with one chain starting nearer the middle, kinked."""
    pair = channel_pair()
    walls = Walls(CHANNEL_HALF_GAP)
    return replace(
        pair,
        name="uneven-channel-pair",
        chains=(
            pair.chains[0],
            selected("B", "B", walls, (0.0, -0.3), (8.0, -0.6), (20.0, -0.3)),
        ),
    )


TENT_HEIGHT = 1.0


def tent() -> ChainsScenario:
    """A chain arching over a short straight one that blocks its shortcut."""
    return ChainsScenario(
        "tent",
        (
            selected(
                "arch",
                "A",
                FreeSpace(),
                (0.0, 0.0),
                (3.0, 3.0),
                (7.0, 3.0),
                (10.0, 0.0),
            ),
            selected("bar", "B", FreeSpace(), (4.0, TENT_HEIGHT), (6.0, TENT_HEIGHT)),
        ),
    )


SAME_NET_DISC = Disc(5.0, 0.0, 1.0)


def same_net_wrap() -> ChainsScenario:
    """Two chains of one net arching over a disc, the outer one above the inner."""
    return ChainsScenario(
        "same-net-wrap",
        (
            selected("inner", "N", SAME_NET_DISC, (0.0, 0.0), (5.0, 1.5), (10.0, 0.0)),
            selected("outer", "N", SAME_NET_DISC, (0.0, 0.4), (5.0, 2.5), (10.0, 0.4)),
        ),
    )


CROWDED_VERTEX = (5.0, 0.0)
CROWDED_NEIGHBOUR_VERTEX = (5.0, PAIR_INFLATION)


def crowded() -> ChainsScenario:
    """Two chains hand-routed at their clearance at one vertex each."""
    return ChainsScenario(
        "crowded",
        (
            selected("A", "A", FreeSpace(), (0.0, 0.0), CROWDED_VERTEX, (10.0, 0.0)),
            selected(
                "B", "B", FreeSpace(), (0.0, 1.0), CROWDED_NEIGHBOUR_VERTEX, (10.0, 1.0)
            ),
        ),
    )


def drape() -> ChainsScenario:
    """A long arch above a short one, both pulled flat onto each other."""
    free = FreeSpace()
    return ChainsScenario(
        "drape",
        (
            selected("A", "A", free, (0.0, 0.0), (5.0, 3.0), (10.0, 0.0)),
            selected("B", "B", free, (3.0, 0.8), (5.0, 2.0), (7.0, 0.8)),
        ),
    )


def squeeze() -> ChainsScenario:
    """A V hanging inside an arch whose shortcut it blocks."""
    free = FreeSpace()
    return ChainsScenario(
        "squeeze",
        (
            selected("A", "A", free, (0.0, 0.0), (5.0, 4.0), (10.0, 0.0)),
            selected("B", "B", free, (4.0, 2.5), (5.0, 0.5), (6.0, 2.5)),
        ),
    )


BOWED_LENGTH = 40.0
"""mm between the ends of `bowed_among_many`'s long track: its solo length."""
BOWED_RISE = 2.0
BOWED_OTHERS = 20
BUS_TRACKS = 2
BUS_CORNER = 10.0
"""mm along x where `bowed_beside_bus`'s bus turns up."""


def bowed_among_many() -> ChainsScenario:
    """A 40 mm free track bowed up at its middle, then many short kinked
    chains of other nets above it, all in one problem. At 0.1 mm the track
    has 400 vertices, and its bow across the whole span is about N² softer
    than one vertex, so a few bursts at that spacing leave it bowed."""
    free = FreeSpace()
    others = tuple(
        selected(f"o{k}", f"N{k}", free, (x, 10.0), (x + 1.5, 11.0), (x + 3.0, 10.0))
        for k in range(BOWED_OTHERS)
        for x in (4.0 * k,)
    )
    return ChainsScenario(
        "bowed-among-many",
        (
            selected(
                "long",
                "L",
                free,
                (0.0, 0.0),
                (BOWED_LENGTH / 2, BOWED_RISE),
                (BOWED_LENGTH, 0.0),
            ),
            *others,
        ),
    )


def bowed_beside_bus() -> ChainsScenario:
    """`bowed_among_many`'s long track beside a bus of tracks that turn a
    corner nested at their clearance, so that coarse chords cut the
    corners into each other's clearance."""
    free = FreeSpace()
    bus = tuple(
        selected(
            f"bus{k}",
            f"B{k}",
            free,
            (0.0, 10.0 + offset),
            (BUS_CORNER - offset, 10.0 + offset),
            (BUS_CORNER - offset, 20.0),
        )
        for k in range(BUS_TRACKS)
        for offset in (k * PAIR_INFLATION,)
    )
    long = bowed_among_many().chains[0]
    return ChainsScenario("bowed-beside-bus", (long, *bus))


def hooks() -> ChainsScenario:
    """Two interlocked hooks, each pulled tight around the other's end."""
    free = FreeSpace()
    return ChainsScenario(
        "hooks",
        (
            selected("A", "A", free, (0.0, 0.0), (0.0, 4.0), (6.0, 4.0), (6.0, 1.0)),
            selected("B", "B", free, (8.0, 5.0), (8.0, -1.0), (2.0, -1.0), (2.0, 2.5)),
        ),
    )


WIDE = 0.5
NARROW = 0.25
NARROWS_AT = (12.0, 4.0)
WIDTH_CHANGE_END = (20.0, 4.0)


def width_change() -> ChainsScenario:
    """A WIDE route narrowing to NARROW at a corner, the two chains meeting
    end to end at NARROWS_AT, which nothing holds."""
    free = FreeSpace()
    wide = selected("wide", "N", free, (0.0, 0.0), (8.0, 0.0), NARROWS_AT, width=WIDE)
    narrow = selected("narrow", "N", free, NARROWS_AT, WIDTH_CHANGE_END, width=NARROW)
    wide_fixed, narrow_fixed = wide.fixed.copy(), narrow.fixed.copy()
    wide_fixed[-1] = narrow_fixed[0] = False
    return ChainsScenario(
        "width-change",
        (replace(wide, fixed=wide_fixed), replace(narrow, fixed=narrow_fixed)),
    )


VIA_DIAMETER = 0.6
VIA_DRILL = 0.3
VIA_TO_CHAIN = VIA_DIAMETER / 2 + PAIR_CLEARANCE + PAIR_WIDTH / 2
"""Distance a via keeps from another net's chain, centre to centreline."""
VIA_TO_VIA = VIA_DIAMETER + PAIR_CLEARANCE
"""Distance two vias of different nets keep between their centres, by copper."""
ROUTE_START = (0.0, 0.0)
ROUTE_END = (10.0, 0.0)
DETOUR_VIA = (5.0, 3.0)
STRAIGHT_VIA = (5.0, 0.0)


@dataclass(frozen=True)
class ViasScenario:
    """Chains joined by moving vias, each chain and via with its static field."""

    name: str
    chains: tuple[ChainInput, ...]
    vias: tuple[ViaInput, ...]
    params: EnergyParams = PARAMS


def through_via(via_id: str, net: str, at: tuple[float, float]) -> Via:
    return Via(via_id, net, at, VIA_DIAMETER, VIA_DRILL, ("F.Cu", "B.Cu"))


def route(
    net: str,
    via: tuple[float, float],
    start: tuple[float, float] = ROUTE_START,
    end: tuple[float, float] = ROUTE_END,
    *,
    top: ObstacleField | None = None,
) -> tuple[ChainInput, ChainInput]:
    """An F.Cu chain from `start` to a via at `via` and a B.Cu chain on to
    `end`; `top` is the F.Cu chain's static field."""
    return (
        selected(f"{net} top", net, top or FreeSpace(), start, via),
        selected(f"{net} bottom", net, FreeSpace(), via, end, layer="B.Cu"),
    )


def joining(via: Via, first: int, field: ObstacleField | None = None) -> ViaInput:
    """`via` joining the last end of chain `first` to the first of the next."""
    return ViaInput(
        via,
        (ChainEnd(first, True), ChainEnd(first + 1, False)),
        field or FreeSpace(),
        PAIR_CLEARANCE,
        own_vias=(),
    )


def via_detour(at: tuple[float, float] = DETOUR_VIA) -> ViasScenario:
    """An F.Cu - via - B.Cu route whose via sits off the straight line."""
    return ViasScenario(
        "via-detour", route("N", at), (joining(through_via("v", "N", at), 0),)
    )


def via_on_one_layer(at: tuple[float, float] = DETOUR_VIA) -> ViasScenario:
    """The detour route with both chains on F.Cu, each the other's neighbour."""
    via = through_via("v", "N", at)
    return ViasScenario(
        "via-on-one-layer",
        (
            selected("N left", "N", FreeSpace(), ROUTE_START, at),
            selected("N right", "N", FreeSpace(), at, ROUTE_END),
        ),
        (joining(via, 0),),
    )


FERMAT_START = (1.0, 0.2)
FERMAT_ENDS = ((0.0, 0.0), (10.0, 0.0), (5.0, 5.0))
FERMAT_POINT = (5.0, 5.0 / 3**0.5)
"""Where the three chains meet at 120 degrees, the shortest junction."""


def via_fermat() -> ViasScenario:
    """Three chains of one net meeting at a via near the first one's far end,
    two of them on F.Cu at an angle, so that each is the other's same-net
    neighbour, and one on B.Cu. The via travels along the first chain to
    where all three meet at 120 degrees, and the first chain then runs past
    where the junction was."""
    first, second, third = FERMAT_ENDS
    via = through_via("v", "N", FERMAT_START)
    return ViasScenario(
        "via-fermat",
        (
            selected("N first", "N", FreeSpace(), first, FERMAT_START),
            selected("N second", "N", FreeSpace(), FERMAT_START, second),
            selected("N third", "N", FreeSpace(), FERMAT_START, third, layer="B.Cu"),
        ),
        (
            ViaInput(
                via,
                (ChainEnd(0, True), ChainEnd(1, False), ChainEnd(2, False)),
                FreeSpace(),
                PAIR_CLEARANCE,
                own_vias=(),
            ),
        ),
    )


def via_detour_over(top: ObstacleField) -> ViasScenario:
    """The detour route with `top` the F.Cu chain's static field."""
    return ViasScenario(
        "via-detour-over",
        route("N", DETOUR_VIA, top=top),
        (joining(through_via("v", "N", DETOUR_VIA), 0),),
    )


HEMMING_TRACK = Box(5.0, 1.5, 3.0, 0.275)
"""A track on an inner layer across the via's way down, a 0.15 mm track and
its 0.2 mm clearance each side, too long to slide around: at one spacing the
via stops above it; a burst at a coarse spacing steps it across."""


def via_hemmed(params: EnergyParams = PARAMS) -> ViasScenario:
    """The detour route with a track on an inner layer under the via."""
    return ViasScenario(
        "via-hemmed",
        route("N", DETOUR_VIA),
        (joining(through_via("v", "N", DETOUR_VIA), 0, HEMMING_TRACK),),
        params,
    )


CORNER_BOX = Box(2.5, -2.1, 1.0, 2.9)
"""Sharp-cornered, its top at y = 0.8 just under the top chain's start."""


def via_corner() -> ViasScenario:
    """The detour route with a box on F.Cu that the top chain must wrap as
    the via pulls it down."""
    return ViasScenario(
        "via-corner",
        route("N", DETOUR_VIA, top=CORNER_BOX),
        (joining(through_via("v", "N", DETOUR_VIA), 0),),
    )


NEIGHBOUR_LEVEL = 0.5


def via_beside_chain() -> ViasScenario:
    """The detour route and a chain of another net on an inner layer, bowed
    down out of the via's way along a wall that slows its straightening, so
    that the via has moved before the chain reaches it."""
    neighbour = selected(
        "C",
        "C",
        Walls(CHANNEL_HALF_GAP),
        (3.0, NEIGHBOUR_LEVEL),
        (5.0, -0.95),
        (7.0, NEIGHBOUR_LEVEL),
        layer="In1.Cu",
    )
    return ViasScenario(
        "via-beside-chain",
        (*route("N", DETOUR_VIA), neighbour),
        (joining(through_via("v", "N", DETOUR_VIA), 0),),
    )


PAIR_LEVEL = 0.7
"""Height of the second route's ends: its via cannot reach its line."""


def via_pair() -> ViasScenario:
    """Two routes of different nets whose vias are pulled toward each other."""
    lower, upper = (5.0, -2.0), (5.0, PAIR_LEVEL + 2.0)
    return ViasScenario(
        "via-pair",
        (
            *route("A", lower),
            *route("B", upper, (0.0, PAIR_LEVEL), (10.0, PAIR_LEVEL)),
        ),
        (
            joining(through_via("a", "A", lower), 0),
            joining(through_via("b", "B", upper), 2),
        ),
    )


PINNED_LEVEL = 1.5


PINNED_STEP = 0.05
"""Shorter than any spacing used, so a chain pinned at every vertex this far
apart has no free vertex and stands still."""


def via_over_pinned(net: str) -> ViasScenario:
    """The detour route, of net N, above a chain of `net` on an inner layer,
    pinned throughout, so that only the via can keep the two apart."""
    count = round(10.0 / PINNED_STEP) + 1
    points = np.column_stack(
        [np.linspace(0.0, 10.0, count), np.full(count, PINNED_LEVEL)]
    )
    inner = ChainInput(
        ChainCentreline("inner", net, PAIR_WIDTH, PAIR_CLEARANCE, points),
        "In1.Cu",
        np.ones(count, dtype=bool),
        FreeSpace(),
    )
    return ViasScenario(
        f"via-over-pinned-{net}",
        (*route("N", DETOUR_VIA), inner),
        (joining(through_via("v", "N", DETOUR_VIA), 0),),
    )


SLACK_VIA = (5.0, 0.0)


def via_slack(
    field: ObstacleField, at: tuple[float, float] = SLACK_VIA
) -> ViasScenario:
    """A via at or near where it belongs, carrying two kinked chains, F.Cu
    and B.Cu, that straighten while it stays."""
    return ViasScenario(
        "via-slack",
        (
            selected("top", "N", field, ROUTE_START, (2.5, 2.0), at),
            selected("bottom", "N", field, at, (7.5, -2.0), ROUTE_END, layer="B.Cu"),
        ),
        (joining(through_via("v", "N", at), 0),),
    )


ROUTE_LEVEL = 3.0
BOWED_VIA = (5.0, ROUTE_LEVEL)


def via_over_bowed(net: str) -> ViasScenario:
    """A straight route of net N along y = 3 with its via over a chain of
    `net` on an inner layer, bowed down under the via and pulled up past
    it."""
    inner = selected(
        "inner",
        net,
        FreeSpace(),
        (3.0, ROUTE_LEVEL + 0.2),
        (5.0, 0.5),
        (7.0, ROUTE_LEVEL + 0.2),
        layer="In1.Cu",
    )
    return ViasScenario(
        f"via-over-bowed-{net}",
        (
            *route("N", BOWED_VIA, (0.0, ROUTE_LEVEL), (10.0, ROUTE_LEVEL)),
            inner,
        ),
        (joining(through_via("v", "N", BOWED_VIA), 0),),
    )


CROSSING_VIA = (4.0, 4.0)


def via_across_chain(nudge: float = 0.0) -> ViasScenario:
    """An L route, (0, 0) to (4, 0) down to a via at `CROSSING_VIA` and on
    by (8, 4) to (8, 0), and a chain of another net on an inner layer
    around the via's lower left, straight a line through the via. With
    repulsion, the chain straightens into the via and presses on it as the
    via starts up, then falls behind. `nudge` moves the chain's start along
    x, mm: the run is chaotic enough that a few nm decide when the chain
    joins and leaves the via's burst."""
    inner = selected(
        "C",
        "C",
        FreeSpace(),
        (2.0 + nudge, 2.0),
        (2.0, 6.0),
        (6.0, 6.0),
        layer="In1.Cu",
    )
    return ViasScenario(
        "via-across-chain",
        (
            selected("N top", "N", FreeSpace(), ROUTE_START, (4.0, 0.0), CROSSING_VIA),
            selected(
                "N bottom",
                "N",
                FreeSpace(),
                CROSSING_VIA,
                (8.0, 4.0),
                (8.0, 0.0),
                layer="B.Cu",
            ),
            inner,
        ),
        (joining(through_via("v", "N", CROSSING_VIA), 0),),
        replace(PARAMS, repulsion=0.5),
    )


GRID_ROW_PITCH = 1.2
"""Close enough that neighbouring rows repel, far enough that no via starts
inside its clearance."""
GRID_CELL = 12.0
GRID_BOW = 0.25


def via_grid(rows: int, columns: int, via_every: int = 2) -> ViasScenario:
    """Rows of cells, each its own net, bowed towards the next row: every
    `via_every`-th cell a route from F.Cu through a via to B.Cu, the others a
    chain on each layer, so that the vias tie both layers into one problem
    the size of a board region."""
    chains: list[ChainInput] = []
    vias: list[ViaInput] = []
    for row in range(rows):
        y = row * GRID_ROW_PITCH
        bow = GRID_BOW if row % 2 else -GRID_BOW
        for column in range(columns):
            x = column * GRID_CELL
            net = f"N{row}.{column}"
            middle = (x + GRID_CELL / 2, y)
            top = selected(
                f"{net} top", net, FreeSpace(), (x, y), (x + 3.0, y + bow), middle
            )
            bottom = selected(
                f"{net} bottom",
                net,
                FreeSpace(),
                middle,
                (x + 9.0, y - bow),
                (x + GRID_CELL - 1.0, y),
                layer="B.Cu",
            )
            if (row * columns + column) % via_every == 0:
                vias.append(joining(through_via(net, net, middle), len(chains)))
            chains += [top, bottom]
    return ViasScenario(
        f"via-grid-{rows}x{columns}",
        tuple(chains),
        tuple(vias),
        replace(PARAMS, repulsion=0.5),
    )


DP_GAP = 0.15
DP_PITCH = PAIR_WIDTH + DP_GAP
"""Between the two tracks' centrelines."""
DP_HALF_EXTENT = PAIR_WIDTH + DP_GAP / 2
"""From a pair's centreline to either track's outer edge."""
DP_PAD = 0.3
"""Radius of the round pads pairs pass, mm."""
DP_CHORD_TOLERANCE = 0.005


@dataclass(frozen=True)
class PairsScenario:
    """Coupled sections of differential pairs, and chains, on one layer."""

    name: str
    pairs: tuple[PairInput, ...]
    chains: tuple[ChainInput, ...] = ()
    params: EnergyParams = PARAMS


def pad_for_pair(x: float, y: float) -> Disc:
    """A round pad of another net as an obstacle to a pair's centreline."""
    return Disc(x, y, DP_PAD + PAIR_CLEARANCE + DP_HALF_EXTENT)


def pad_for_track(x: float, y: float) -> Disc:
    """The same pad as an obstacle to one track."""
    return Disc(x, y, DP_PAD + PAIR_CLEARANCE + PAIR_WIDTH / 2)


def tracks(*centreline: tuple[float, float]) -> tuple[FloatArray, FloatArray]:
    """Tracks P and N of a pair along `centreline`, P on its right."""
    return offset_pair(path(*centreline), DP_GAP, PAIR_WIDTH)


def coupled(field: ObstacleField, *centreline: tuple[float, float]) -> PairInput:
    """A section of pair P/N along `centreline`, P on its right."""
    p, n = tracks(*centreline)
    return PairInput(
        ChainCentreline("P", "P", PAIR_WIDTH, PAIR_CLEARANCE, p),
        ChainCentreline("N", "N", PAIR_WIDTH, PAIR_CLEARANCE, n),
        endpoints_fixed(p),
        endpoints_fixed(n),
        DP_GAP,
        "F.Cu",
        field,
    )


PAIR_PAD = (5.0, 0.5)
OVER_PAD = ((0.0, 0.0), (3.0, 0.0), (4.0, 2.0), (6.0, 2.0), (7.0, 0.0), (10.0, 0.0))


def pair_over_pad() -> PairsScenario:
    """A pair detouring high over a pad that sits just above its straight line."""
    return PairsScenario(
        "pair-over-pad", (coupled(pad_for_pair(*PAIR_PAD), *OVER_PAD),)
    )


def centreline_over_pad() -> ChainsScenario:
    """The centreline of `pair_over_pad` as one chain of the pair's extent."""
    return ChainsScenario(
        "centreline-over-pad",
        (
            ChainInput(
                ChainCentreline(
                    "centreline",
                    "PN",
                    2 * PAIR_WIDTH + DP_GAP,
                    PAIR_CLEARANCE,
                    path(*OVER_PAD),
                ),
                "F.Cu",
                endpoints_fixed(path(*OVER_PAD)),
                pad_for_pair(*PAIR_PAD),
            ),
        ),
    )


PAIR_BAR = ((4.0, 1.0), (5.0, 1.5), (6.0, 1.0))


def pair_tent() -> PairsScenario:
    """A pair arching over a chain of another net that blocks its shortcut,
    the chain bowed up into the arch."""
    return PairsScenario(
        "pair-tent",
        (coupled(FreeSpace(), (0.0, 0.0), (3.0, 3.0), (7.0, 3.0), (10.0, 0.0)),),
        (selected("bar", "B", FreeSpace(), *PAIR_BAR),),
    )


ROOF_EAVES = 2.5
"""y of the ends of `pair_tent_under_roof`'s roof, mm: below the top of the
pair's arch, outside its sides."""


def pair_tent_under_roof() -> PairsScenario:
    """`pair_tent` with a roof of another net drawn over the arch, its ends
    beside the arch's sides: once the pair comes down onto the bar, the roof
    pulls straight across where the pair was drawn."""
    (pair,) = pair_tent().pairs
    roof = selected(
        "roof",
        "R",
        FreeSpace(),
        (1.0, ROOF_EAVES),
        (1.0, 4.5),
        (9.0, 4.5),
        (9.0, ROOF_EAVES),
    )
    return PairsScenario(
        "pair-tent-under-roof",
        (pair,),
        (selected("bar", "B", FreeSpace(), *PAIR_BAR), roof),
    )


def pair_corner() -> PairsScenario:
    """A pair turning a sharp corner in free space, where length alone would
    bend its centreline tighter than the inner track allows."""
    return PairsScenario(
        "pair-corner",
        (coupled(FreeSpace(), (0.0, 0.0), (2.0, 0.0), (2.0, 2.0)),),
    )


ROUND_CORNER_RADIUS = 0.5
"""Wider than the inner track's limit of `pair_round_corner`, mm."""


def pair_round_corner() -> PairsScenario:
    """The pair of `pair_corner` routed round its corner on an arc of
    ROUND_CORNER_RADIUS, which length alone would pull into the corner."""
    corner = 2.0
    angles = np.linspace(-math.pi / 2, 0.0, 7)
    arc = [
        (
            corner - ROUND_CORNER_RADIUS * (1.0 - math.cos(a)),
            ROUND_CORNER_RADIUS * (1.0 + math.sin(a)),
        )
        for a in angles
    ]
    return PairsScenario(
        "pair-round-corner",
        (coupled(FreeSpace(), (0.0, 0.0), *arc, (corner, corner)),),
    )


UNEVEN_END = 0.012
"""How much farther out N's last edge runs than the rest of the pair, mm."""


def pair_uneven_end() -> PairsScenario:
    """The pair over the pad with N's last edge moved out: the gap at that
    end is wider than the pair's median gap."""
    (section,) = pair_over_pad().pairs
    n = section.b.points.copy()
    n[-2:, 1] -= UNEVEN_END
    return PairsScenario(
        "pair-uneven-end", (replace(section, b=replace(section.b, points=n)),)
    )


def pair_chamfered() -> PairsScenario:
    """A pair whose sections start and end in short 45° chamfers."""
    return PairsScenario(
        "pair-chamfered",
        (
            coupled(
                FreeSpace(),
                (0.0, 0.0),
                (0.05, 0.05),
                (2.0, 1.0),
                (4.0, 0.05),
                (4.05, 0.0),
            ),
        ),
    )


SPLIT_PAD = (5.0, 0.0)
SPLIT_DETOUR = 0.9


def pair_split() -> PairsScenario:
    """A pair of two arched coupled sections, split around a pad between
    them: P passes it below, N above."""
    p1, n1 = tracks((0.0, 0.0), (2.0, 0.6), (4.0, 0.0))
    p2, n2 = tracks((6.0, 0.0), (8.0, 0.6), (10.0, 0.0))
    detour = SPLIT_DETOUR
    p = np.concatenate([p1, path((4.5, detour), (5.5, detour)), p2])
    n = np.concatenate([n1, path((4.5, -detour), (5.5, -detour)), n2])

    def whole(net: str, points: FloatArray) -> Chain:
        return Chain(
            tuple((float(x), float(y)) for x, y in points),
            tuple(i in (0, len(points) - 1) for i in range(len(points))),
            PAIR_WIDTH,
            "F.Cu",
            net,
            (net,),
        )

    pair = find_pair(whole("P", p), whole("N", n), DP_CHORD_TOLERANCE)
    assert pair is not None
    a, b = (
        ChainInput(
            ChainCentreline(net, net, PAIR_WIDTH, PAIR_CLEARANCE, track.points),
            "F.Cu",
            track.pinned,
            pad_for_track(*SPLIT_PAD),
        )
        for net, track in (("P", pair.a), ("N", pair.b))
    )

    def pad(
        _layer: str, _a: ChainCentreline, _b: ChainCentreline, _gap: float
    ) -> ObstacleField:
        return pad_for_pair(*SPLIT_PAD)

    sections, pieces_a, pieces_b = split_pair(pair, a, b, pad)
    return PairsScenario(
        "pair-split",
        tuple(sections),
        tuple(piece for _, piece in (*pieces_a, *pieces_b)),
    )


TURN_BACK_LEG = 5.0
"""mm of the leg a pair turns back along."""


TURN_BACK_MARGIN = 0.05
"""How far beyond the pair's clearance of the pad its legs start, mm."""


def turning_back(turn: float) -> tuple[FloatArray, tuple[float, float]]:
    """The centreline of a pair turning back by `turn` degrees, and the
    centre of a pad inside the V on its bisector, as near the apex as keeps
    both legs TURN_BACK_MARGIN beyond the pair's clearance of it."""
    apex = np.array([4.0, 0.0])
    angle = math.radians(turn)
    back = np.array([math.cos(angle), math.sin(angle)])
    centre = np.stack([np.zeros(2), apex, apex + TURN_BACK_LEG * back])
    bisector = np.array([-1.0, 0.0]) + back
    half_angle = math.radians(180.0 - turn) / 2
    reach = DP_PAD + PAIR_CLEARANCE + DP_HALF_EXTENT + TURN_BACK_MARGIN
    pad = apex + reach / math.sin(half_angle) * bisector / np.linalg.norm(bisector)
    return centre, (float(pad[0]), float(pad[1]))


def pair_turning_back(turn: float = 150.0) -> PairsScenario:
    """A pair turning back by `turn` degrees, with a pad inside the V
    (`turning_back`), which the pair is pulled taut around."""
    centre, pad = turning_back(turn)
    section = coupled(pad_for_pair(*pad), *((float(x), float(y)) for x, y in centre))
    return PairsScenario(
        f"pair-turning-back-{turn:g}",
        (section,),
        params=replace(PARAMS, repulsion=0.5),
    )


TURNING_BACK = OptimizerSettings(spacing=0.15, settled_change=0.0015, burst_maxiter=30)
"""Settings for `pair_turning_back`, with bursts short enough to run fast."""


BODY_LAYER = "F.Cu"
PAD_0603 = (0.9, 0.95)
"""mm, a 0603 part's rectangular pads, along and across its axis."""
PITCH_0603 = 1.6
"""mm between a 0603 part's pad centres."""
PART_OFFSET = 1.5
"""mm a part starts off its route."""
PART_ROTATION = 30.0
"""Degrees a part starts rotated from its route."""
PART_AT = (5.0, PART_OFFSET)
BODY_BOARD = ((-5.0, -5.0), (15.0, -5.0), (15.0, 5.0), (-5.0, 5.0), (-5.0, -5.0))
"""The board outline the body scenarios lie in, mm."""

Point2 = tuple[float, float]


def rotated(centre: Point2, angle: float, local: Point2) -> Point2:
    """`local`, a point in a part's frame, in the board frame for the part
    at `centre` rotated `angle` degrees."""
    a = math.radians(angle)
    c, s = math.cos(a), math.sin(a)
    x, y = local
    return (centre[0] + c * x - s * y, centre[1] + s * x + c * y)


def part_polygon(centre: Point2, angle: float, *local: Point2) -> Polygon:
    """The polygon of `local` corners in the frame of a part at `centre`
    rotated `angle` degrees."""
    return Polygon([rotated(centre, angle, p) for p in local])


def rect(centre: Point2, angle: float, at: Point2, size: Point2) -> Polygon:
    """A `size` rectangle centred on `at` in the frame of a part at
    `centre` rotated `angle` degrees."""
    (x, y), (w, h) = at, (size[0] / 2, size[1] / 2)
    return part_polygon(
        centre, angle, (x - w, y - h), (x + w, y - h), (x + w, y + h), (x - w, y + h)
    )


def smd_pad(
    pad_id: str,
    net: str,
    centre: Point2,
    angle: float,
    at: Point2,
    shape: Polygon | None = None,
) -> Pad:
    """A surface-mount pad of a part at `centre` rotated `angle` degrees,
    anchored at `at` in the part's frame, a PAD_0603 rectangle there unless
    `shape` is given."""
    copper = shape if shape is not None else rect(centre, angle, at, PAD_0603)
    return Pad(
        pad_id, pad_id, net, PadKind.SMD, rotated(centre, angle, at), 0.0, copper
    )


def part_0603(
    ref: str,
    nets: tuple[str, str],
    centre: Point2 = PART_AT,
    angle: float = PART_ROTATION,
) -> tuple[Pad, Pad]:
    """A 0603 part's two pads, of `nets`, at `centre` rotated `angle`
    degrees, pad 1 on its -x side."""
    half = PITCH_0603 / 2
    return (
        smd_pad(f"{ref}-1", nets[0], centre, angle, (-half, 0.0)),
        smd_pad(f"{ref}-2", nets[1], centre, angle, (half, 0.0)),
    )


def body_board(
    pads: Sequence[Pad] = (),
    tracks: Sequence[Track] = (),
    vias: Sequence[Via] = (),
    graphics: Sequence[Graphic] = (),
    pair_gaps: Mapping[str, float] = MappingProxyType({}),
    cutouts: Sequence[Polygon] = (),
    outline: Sequence[Point2] = BODY_BOARD,
) -> LayerSnapshot:
    """BODY_LAYER of a board in `outline`, less `cutouts`, with this
    copper, every net keeping PAIR_CLEARANCE, and each net of `pair_gaps`
    that gap from the other net of its diff pair."""
    return LayerSnapshot(
        BODY_LAYER,
        tuple(pads),
        tuple(tracks),
        tuple(vias),
        tuple(graphics),
        (),
        (),
        (
            tuple(outline),
            *(tuple((x, y) for x, y in c.exterior.coords) for c in cutouts),
        ),
        {},
        PAIR_CLEARANCE,
        dict(pair_gaps),
    )


@dataclass(frozen=True)
class BodyBoard:
    """A board's layer and its items as a run's fields share them, the
    copper of `moving` left out, its holes keeping `hole_clearance` from
    copper."""

    snapshot: LayerSnapshot
    board: Board
    hole_clearance: float = HOLE_CLEARANCE

    @classmethod
    def of(
        cls,
        snapshot: LayerSnapshot,
        moving: Sequence[str],
        *,
        hole_clearance: float = HOLE_CLEARANCE,
    ) -> BodyBoard:
        return cls(snapshot, board_items([snapshot], moving), hole_clearance)

    def chain(
        self,
        description: str,
        net: str,
        *vertices: Point2,
        width: float = PAIR_WIDTH,
        pinned: bool = False,
    ) -> ChainInput:
        """A selected chain through `vertices` in its field of the board,
        its ends pinned, and with `pinned` every vertex."""
        polyline = path(*vertices)
        fixed = (
            np.ones(len(polyline), dtype=bool) if pinned else endpoints_fixed(polyline)
        )
        field = build_obstacles(
            self.snapshot,
            net,
            width,
            hole_clearance=self.hole_clearance,
            board=self.board,
        )
        return ChainInput(
            ChainCentreline(description, net, width, PAIR_CLEARANCE, polyline),
            BODY_LAYER,
            fixed,
            field,
        )

    def outline(
        self,
        description: str,
        net: str,
        geometry: BaseGeometry,
        *,
        zones: Sequence[ViaZone] = (),
        pad: bool = False,
    ) -> Outline:
        """`geometry`, copper of `net` a body carries, a `pad`'s or else a
        copper shape's, in its field, held by `zones` and, a pad's, stopped
        by its net's vias standing still."""
        field = build_rigid_obstacles(
            self.snapshot, net, hole_clearance=self.hole_clearance, board=self.board
        )
        own_net = build_rigid_stops(self.snapshot, net, board=self.board)
        return Outline(
            description,
            net,
            BODY_LAYER,
            geometry,
            self.snapshot.clearance(net),
            field,
            zones=tuple(zones),
            own_net=own_net,
            pad=pad,
        )

    def wall(self, pad: Pad, pair: StaticPad | None = None) -> Outline:
        """The wall of drilled `pad`'s hole, in its field of the board,
        stopped by its net's plated holes if plated, carrying `pair` in the
        pairwise via term."""
        plated = pad.kind is not PadKind.NPTH
        net = pad.net if plated else hole_net(pad.id)
        field = build_wall_obstacles(
            self.snapshot,
            net,
            plated=plated,
            holes=True,
            hole_clearance=self.hole_clearance,
            board=self.board,
        )
        stops = (
            build_wall_stops(
                self.snapshot, net, hole_clearance=self.hole_clearance, board=self.board
            )
            if plated
            else None
        )
        return wall_outline(
            pad,
            net,
            BODY_LAYER,
            field,
            hole_clearance=self.hole_clearance,
            hole_to_hole=HOLE_TO_HOLE,
            stops=stops,
            pair=pair,
        )

    def body(
        self,
        description: str,
        pads: Sequence[Pad],
        ends: Sequence[ChainEnd] = (),
        *,
        graphics: Sequence[Graphic] = (),
        rotates: bool = True,
        zones: Mapping[str, Sequence[ViaZone]] = MappingProxyType({}),
        courtyard: Courtyard | None = None,
        fixed: Sequence[Courtyard] = (),
        pairs: Mapping[str, StaticPad] = MappingProxyType({}),
    ) -> BodyInput:
        """A body of id `description`, of `pads`, their holes' walls and
        `graphics`, carrying
        `ends`, each outline held by the `zones` of its net and each pad's
        stopped by its net's vias, and of `courtyard`, kept apart from the
        `fixed` courtyards on its layer; each pad of `pairs`, by id, takes
        part in the pairwise via term as its entry there says."""
        copper = [
            *((f"pad {p.name}", p.net, p.shape, True) for p in pads if p.shape),
            *((g.description, g.net, g.geometry, False) for g in graphics),
        ]
        outlines = [
            self.outline(name, net, geometry, zones=zones.get(net, ()), pad=pad)
            for name, net, geometry, pad in copper
        ]
        outlines += [self.wall(p, pairs.get(p.id)) for p in pads if p.drill > 0]
        if courtyard is not None:
            others = [c for c in fixed if c.layer == courtyard.layer]
            field = build_courtyard_obstacles(others)
            outlines.append(courtyard_outline(courtyard, field))
        return BodyInput(
            description, tuple(outlines), tuple(ends), rotates, id=description
        )


@dataclass(frozen=True)
class BodiesScenario:
    """Chains and the moving footprints that carry their ends."""

    name: str
    chains: tuple[ChainInput, ...]
    bodies: tuple[BodyInput, ...]
    params: EnergyParams = PARAMS
    pair_gaps: Mapping[str, float] = MappingProxyType({})
    drawn: tuple[tuple[Pad, ...], ...] = ()
    """Each body's pads as drawn."""
    vias: tuple[ViaInput, ...] = ()
    allow_via_in_pad: bool = False
    """Whether a pad and a via of its net may overlap."""
    fixed: tuple[Courtyard, ...] = ()
    """The courtyards of the footprints that stay."""
    hole_clearance: float = HOLE_CLEARANCE
    """How far holes keep from copper."""


OTHER_PAD = (2.0, 1.9)
"""Where `part_in_route`'s pad of another net lies, mm: within the default
repulsion's range of the route and of the drawn part."""
OTHER_TRACK_Y = -1.0
"""Where `part_in_route`'s track of another net runs, mm."""


def part_in_route(
    *,
    rotates: bool = True,
    params: EnergyParams = PARAMS,
    others: bool = False,
    fixed: bool = False,
    zones: Mapping[str, Sequence[ViaZone]] = MappingProxyType({}),
) -> BodiesScenario:
    """A 0603 part PART_OFFSET off the straight route from (0, 0) to
    (10, 0), rotated PART_ROTATION degrees: chain "in" of net A from (0, 0) to
    pad 1's anchor, chain "out" of net B from pad 2's anchor to (10, 0).
    With `others`, a track of net C and a pad of net D lie within the
    default repulsion's range of the route. With `fixed`, the part is
    static copper and no body. `zones` hold its pads by net."""
    pads = part_0603("R1", ("A", "B"))
    other_pads = (smd_pad("U1-1", "D", OTHER_PAD, 0.0, (0.0, 0.0)),) if others else ()
    tracks = (
        (
            Track(
                "c", "C", 0.2, LineString([(0.0, OTHER_TRACK_Y), (10.0, OTHER_TRACK_Y)])
            ),
        )
        if others
        else ()
    )
    snapshot = body_board((*pads, *other_pads), tracks)
    board = BodyBoard.of(snapshot, () if fixed else [p.id for p in pads])
    p, q = (pad.position for pad in pads)
    chains = (
        board.chain("in", "A", (0.0, 0.0), p),
        board.chain("out", "B", q, (10.0, 0.0)),
    )
    bodies = (
        ()
        if fixed
        else (
            board.body(
                "R1",
                pads,
                (ChainEnd(0, True), ChainEnd(1, False)),
                rotates=rotates,
                zones=zones,
            ),
        )
    )
    return BodiesScenario(
        "part-in-route", chains, bodies, params, drawn=() if fixed else (pads,)
    )


DISC_RADIUS = 0.4
DISC_ABOVE = 1.6
"""mm from the route to each disc's centre."""
DISC_ROTATION = 15.0
"""Degrees `part_between_discs`' part starts rotated: held or rotating, it
stays between the discs."""
DISC_X = 5.3
"""Where the discs lie along the route, mm: off the part's centre, so that
no symmetry holds it where they push it hardest."""


def part_between_discs(
    *,
    rotates: bool = True,
    params: EnergyParams = PARAMS,
    rotation: float = DISC_ROTATION,
) -> BodiesScenario:
    """A 0603 part on the route from (0, 0) to (10, 0), centred at (5, 0)
    and rotated `rotation` degrees, between two copper discs of net D
    DISC_ABOVE above and below the route at DISC_X."""
    centre = (5.0, 0.0)
    pads = part_0603("R1", ("A", "B"), centre, rotation)
    discs = tuple(
        Graphic(f"disc {k}", "D", Point(DISC_X, y).buffer(DISC_RADIUS), id=f"disc {k}")
        for k, y in enumerate((-DISC_ABOVE, DISC_ABOVE))
    )
    board = BodyBoard.of(body_board(pads, graphics=discs), [p.id for p in pads])
    p, q = (pad.position for pad in pads)
    chains = (
        board.chain("in", "A", (0.0, 0.0), p),
        board.chain("out", "B", q, (10.0, 0.0)),
    )
    body = board.body(
        "R1", pads, (ChainEnd(0, True), ChainEnd(1, False)), rotates=rotates
    )
    return BodiesScenario("part-between-discs", chains, (body,), params, drawn=(pads,))


PASSING_Y = -0.6
"""Where a track of another net passes the route, mm: nearer than the
part's pads keep from it once the part lines up with its route."""


def part_beside_track() -> BodiesScenario:
    """`part_in_route` with a chain of net C, every vertex pinned, passing
    straight under the route at PASSING_Y."""
    pads = part_0603("R1", ("A", "B"))
    board = BodyBoard.of(body_board(pads), [p.id for p in pads])
    p, q = (pad.position for pad in pads)
    chains = (
        board.chain("in", "A", (0.0, 0.0), p),
        board.chain("out", "B", q, (10.0, 0.0)),
        board.chain(
            "passing",
            "C",
            (0.0, PASSING_Y),
            (5.0, PASSING_Y),
            (10.0, PASSING_Y),
            pinned=True,
        ),
    )
    body = board.body("R1", pads, (ChainEnd(0, True), ChainEnd(1, False)))
    return BodiesScenario("part-beside-track", chains, (body,), drawn=(pads,))


DP_GAPS = MappingProxyType({"D_P": DP_GAP / 2, "D_N": DP_GAP / 2})
"""A diff pair whose gap, half DP_GAP, is narrower than PAIR_CLEARANCE."""


def pair_part(
    *, both: bool, pair_gaps: Mapping[str, float] = DP_GAPS
) -> BodiesScenario:
    """A part whose pads are of nets D_P and D_N, with `both`, else of A
    and D_N, lined up on the route from (0, 0) to (10, 0) PART_OFFSET above
    it; and below the route, pinned chains of each net that its pads are
    not: one of D_P under pad 2 and, with `both`, one of D_N under pad 1,
    nearer the route than the pads keep from them by the netclass. Each net
    of `pair_gaps` keeps that gap from the other net of its pair."""
    nets = ("D_P", "D_N") if both else ("A", "D_N")
    pads = part_0603("R1", nets, angle=0.0)
    board = BodyBoard.of(body_board(pads, pair_gaps=pair_gaps), [p.id for p in pads])
    p, q = (pad.position for pad in pads)
    chains = [
        board.chain("in", nets[0], (0.0, 0.0), p),
        board.chain("out", "D_N", q, (10.0, 0.0)),
        board.chain(
            "D_P under", "D_P", (5.0, PASSING_Y), (12.0, PASSING_Y), pinned=True
        ),
    ]
    if both:
        chains.append(
            board.chain(
                "D_N under", "D_N", (-2.0, PASSING_Y), (5.0, PASSING_Y), pinned=True
            )
        )
    body = board.body("R1", pads, (ChainEnd(0, True), ChainEnd(1, False)))
    return BodiesScenario(
        "pair-part", tuple(chains), (body,), pair_gaps=pair_gaps, drawn=(pads,)
    )


TEXT_SIZE = (1.2, 0.4)
"""mm, a copper text's rectangle."""
TEXT_AT = (0.0, 0.8)
"""Where a part's copper text lies in its frame, mm: beside its pads."""
ROUTE_APART = 1.2
"""mm between the routes of `two_parts_with_text`: the parts' texts, each
on the side facing the other part, would overlap once both line up."""


def two_parts_with_text() -> BodiesScenario:
    """Two 0603 parts, each with a copper text TEXT_AT on the side facing
    the other, on routes ROUTE_APART apart from (0, 0) and (0, ROUTE_APART)
    to x = 10, each starting PART_OFFSET outward of its route, rotated."""
    first = part_0603("R1", ("A", "B"), (5.0, -PART_OFFSET), -PART_ROTATION)
    second = part_0603(
        "R2", ("E", "F"), (5.0, ROUTE_APART + PART_OFFSET), PART_ROTATION
    )
    texts = (
        Graphic(
            "copper text 'R1'",
            text_net(0),
            rect((5.0, -PART_OFFSET), -PART_ROTATION, (0.0, TEXT_AT[1]), TEXT_SIZE),
            id=text_net(0),
        ),
        Graphic(
            "copper text 'R2'",
            text_net(1),
            rect(
                (5.0, ROUTE_APART + PART_OFFSET),
                PART_ROTATION,
                (0.0, -TEXT_AT[1]),
                TEXT_SIZE,
            ),
            id=text_net(1),
        ),
    )
    moving = [*(p.id for p in (*first, *second)), *(t.id for t in texts)]
    board = BodyBoard.of(body_board((*first, *second), graphics=texts), moving)
    chains: list[ChainInput] = []
    bodies: list[BodyInput] = []
    for k, (pads, y, text) in enumerate(
        ((first, 0.0, texts[0]), (second, ROUTE_APART, texts[1]))
    ):
        (p, q), (a, b) = (pad.position for pad in pads), (pad.net for pad in pads)
        chains += [
            board.chain(f"{a} in", a, (0.0, y), p),
            board.chain(f"{b} out", b, q, (10.0, y)),
        ]
        bodies.append(
            board.body(
                f"R{k + 1}",
                pads,
                (ChainEnd(2 * k, True), ChainEnd(2 * k + 1, False)),
                graphics=(text,),
            )
        )
    return BodiesScenario(
        "two-parts-with-text", tuple(chains), tuple(bodies), drawn=(first, second)
    )


COURTYARD_MARGIN = 0.25
"""mm a 0603 part's courtyard reaches beyond its pads, as KiCad's library
draws it."""
COURTYARD_0603 = (
    PITCH_0603 + PAD_0603[0] + 2 * COURTYARD_MARGIN,
    PAD_0603[1] + 2 * COURTYARD_MARGIN,
)
"""mm, a 0603 part's courtyard along and across its axis: wider than
ROUTE_APART, so two parts lined up on their routes overlap courtyards while
their pads keep their clearance."""


def courtyard(
    ref: str,
    centre: Point2,
    angle: float,
    size: Point2 = COURTYARD_0603,
    layer: str = "F.CrtYd",
) -> Courtyard:
    """A `size` rectangle courtyard of part `ref`, centred on the part at
    `centre` rotated `angle` degrees."""
    return Courtyard(ref, ref, layer, rect(centre, angle, (0.0, 0.0), size))


def courtyard_parts(*, fixed: bool = False, back: bool = False) -> BodiesScenario:
    """`two_parts_with_text`'s parts, with no text and each with a 0603
    courtyard: lined up on their routes, their courtyards would overlap and
    their pads not. With `fixed`, R2 stands lined up on its route at
    (5, ROUTE_APART), its pads static copper and its courtyard fixed,
    with no chain; with `back`, R2's courtyard is on the back."""
    first_at, first_rotation = (5.0, -PART_OFFSET), -PART_ROTATION
    second_at, second_rotation = (
        ((5.0, ROUTE_APART), 0.0)
        if fixed
        else ((5.0, ROUTE_APART + PART_OFFSET), PART_ROTATION)
    )
    first = part_0603("R1", ("A", "B"), first_at, first_rotation)
    second = part_0603("R2", ("E", "F"), second_at, second_rotation)
    yards = (
        courtyard("R1", first_at, first_rotation),
        courtyard(
            "R2", second_at, second_rotation, layer="B.CrtYd" if back else "F.CrtYd"
        ),
    )
    moving = [p.id for p in (*first, *(() if fixed else second))]
    board = BodyBoard.of(body_board((*first, *second)), moving)
    still = (yards[1],) if fixed else ()
    chains: list[ChainInput] = []
    bodies: list[BodyInput] = []
    parts = (
        (first, 0.0, yards[0]),
        *(() if fixed else ((second, ROUTE_APART, yards[1]),)),
    )
    for k, (pads, y, yard) in enumerate(parts):
        (p, q), (a, b) = (pad.position for pad in pads), (pad.net for pad in pads)
        chains += [
            board.chain(f"{a} in", a, (0.0, y), p),
            board.chain(f"{b} out", b, q, (10.0, y)),
        ]
        bodies.append(
            board.body(
                f"R{k + 1}",
                pads,
                (ChainEnd(2 * k, True), ChainEnd(2 * k + 1, False)),
                courtyard=yard,
                fixed=still,
            )
        )
    return BodiesScenario(
        "courtyard-parts",
        tuple(chains),
        tuple(bodies),
        drawn=tuple(pads for pads, _, _ in parts),
        fixed=still,
    )


L_ARM = 1.0
L_THICKNESS = 0.3
L_CONNECTION = (-1.25, 0.25)
"""Where the L-shaped pad's chain connects, in the part's frame: inside
its vertical arm."""
L_ANCHOR = (-0.6, -0.1)
"""The L-shaped pad's anchor, in the part's frame: in its inner corner,
outside its copper."""


def l_pad_part() -> BodiesScenario:
    """A part of an L-shaped pad of net A, whose anchor and centroid lie
    outside its copper, and a PAD_0603 pad of net B, at PART_AT rotated
    PART_ROTATION degrees; chain "in" from (0, 0) ends at the L's connection
    point L_CONNECTION, chain "out" from pad 2's anchor to (10, 0)."""
    left, top = -1.4, -0.45
    corners = (
        (left, top),
        (left + L_ARM, top),
        (left + L_ARM, top + L_THICKNESS),
        (left + L_THICKNESS, top + L_THICKNESS),
        (left + L_THICKNESS, top + L_ARM),
        (left, top + L_ARM),
    )
    l_pad = smd_pad(
        "R1-1",
        "A",
        PART_AT,
        PART_ROTATION,
        L_ANCHOR,
        part_polygon(PART_AT, PART_ROTATION, *corners),
    )
    pad_2 = smd_pad("R1-2", "B", PART_AT, PART_ROTATION, (PITCH_0603 / 2, 0.0))
    pads = (l_pad, pad_2)
    board = BodyBoard.of(body_board(pads), [p.id for p in pads])
    chains = (
        board.chain(
            "in", "A", (0.0, 0.0), rotated(PART_AT, PART_ROTATION, L_CONNECTION)
        ),
        board.chain("out", "B", pad_2.position, (10.0, 0.0)),
    )
    body = board.body("R1", pads, (ChainEnd(0, True), ChainEnd(1, False)))
    return BodiesScenario("l-pad-part", chains, (body,), drawn=(pads,))


VIA_BESIDE = (4.0, 0.0)
"""A static via of net A beside pad 1 of `pad_to_via`'s part, mm."""
PAD_TO_VIA_AT = (6.5, 0.0)
"""Where `pad_to_via`'s part starts, mm: its pad 1 clear of the via."""
OVER_THE_VIA = (5.0, 0.0)
"""Where `pad_to_via`'s part starts over the via, mm: its pad 1 holds it."""


def pad_to_via(
    centre: Point2 = PAD_TO_VIA_AT, *, allow_via_in_pad: bool = False
) -> BodiesScenario:
    """A 0603 part at `centre`, not rotated, whose pad 1, of net A, has a
    short chain to a static via of net A at VIA_BESIDE, and whose pad 2
    has no chain: the chain pulls the pad's anchor toward the via, onto it
    if `allow_via_in_pad`."""
    pads = part_0603("R1", ("A", "B"), centre, 0.0)
    via = Via("v", "A", VIA_BESIDE, VIA_DIAMETER, VIA_DRILL, ("F.Cu", "B.Cu"))
    board = BodyBoard.of(body_board(pads, vias=(via,)), [p.id for p in pads])
    chains = (board.chain("to via", "A", VIA_BESIDE, pads[0].position),)
    body = board.body("R1", pads, (ChainEnd(0, True),))
    return BodiesScenario(
        "pad-to-via",
        chains,
        (body,),
        drawn=(pads,),
        allow_via_in_pad=allow_via_in_pad,
    )


def chained_parts() -> BodiesScenario:
    """Two 0603 parts, not rotated, R1 at (3, 0) and R2 at (7, 0), and one
    chain of net B from R1's pad 2 to R2's pad 1: nothing holds the parts
    apart, so the chain pulls them together until it has no length."""
    first = part_0603("R1", ("A", "B"), (3.0, 0.0), 0.0)
    second = part_0603("R2", ("B", "C"), (7.0, 0.0), 0.0)
    pads = (*first, *second)
    board = BodyBoard.of(body_board(pads), [p.id for p in pads])
    chains = (board.chain("link", "B", first[1].position, second[0].position),)
    bodies = (
        board.body("R1", first, (ChainEnd(0, False),)),
        board.body("R2", second, (ChainEnd(0, True),)),
    )
    return BodiesScenario("chained-parts", chains, bodies, drawn=(first, second))


FAN_VIA = (2.5, 1.0)
FAN_WIDTH = 0.5
"""mm, wider than the track that leaves the fan-out's via: weighting by
width pulls the via onto its pad's anchor."""


FAN_PART_AT = (5.0, 0.0)


def fan_out_to_part(
    *,
    allow_via_in_pad: bool = False,
    pads: Sequence[Pad] | None = None,
    hole_clearance: float = HOLE_CLEARANCE,
) -> BodiesScenario:
    """A part of `pads`, else a 0603 part, at FAN_PART_AT, not rotated,
    between chain "in" of net A from (0, 0) to a moving via at FAN_VIA,
    chain "fan", FAN_WIDTH wide, from the via to pad 1's anchor, and chain
    "out" of net B from pad 2's anchor to (10, 0): the via and the part
    carry the two ends of "fan", which pulls the via onto pad 1 if
    `allow_via_in_pad`. Holes keep `hole_clearance` from copper."""
    pads = tuple(pads or part_0603("R1", ("A", "B"), FAN_PART_AT, 0.0))
    via = Via("v", "A", FAN_VIA, VIA_DIAMETER, VIA_DRILL, ("F.Cu", "B.Cu"))
    snapshot = body_board(pads, vias=(via,))
    board = BodyBoard.of(
        snapshot, [via.id, *(p.id for p in pads)], hole_clearance=hole_clearance
    )
    p, q = pads[0].position, pads[1].position
    chains = (
        board.chain("in", "A", (0.0, 0.0), FAN_VIA),
        board.chain("fan", "A", FAN_VIA, p, width=FAN_WIDTH),
        board.chain("out", "B", q, (10.0, 0.0)),
    )
    moving = ViaInput(
        via,
        (ChainEnd(0, True), ChainEnd(1, False)),
        chains[0].field,
        PAIR_CLEARANCE,
        own_vias=(),
    )
    body = board.body("R1", pads, (ChainEnd(1, True), ChainEnd(2, False)))
    return BodiesScenario(
        "fan-out-to-part",
        chains,
        (body,),
        drawn=(pads,),
        vias=(moving,),
        allow_via_in_pad=allow_via_in_pad,
        hole_clearance=hole_clearance,
    )


FLOOR_Y = -0.6
"""Where the static copper under `part_over_static_copper`'s route is
centred, mm: nearer than the part's pads keep from it once the part lines
up with its route."""
FLOOR_PAD = (0.9, 0.2)
"""mm, the static pad under that part's pad 2, as tall as the track."""


def part_over_static_copper() -> tuple[BodiesScenario, Track, Pad]:
    """`part_in_route` over static copper of other nets, which it returns
    too: a track of net C along FLOOR_Y under pad 1, ending before pad 2,
    and a pad of net D centred on FLOOR_Y under pad 2. The route presses
    the part onto both."""
    pads = part_0603("R1", ("A", "B"))
    track = Track("c", "C", PAIR_WIDTH, LineString([(0.0, FLOOR_Y), (4.6, FLOOR_Y)]))
    floor = smd_pad(
        "U1-1",
        "D",
        (5.8, FLOOR_Y),
        0.0,
        (0.0, 0.0),
        rect((5.8, FLOOR_Y), 0.0, (0.0, 0.0), FLOOR_PAD),
    )
    board = BodyBoard.of(body_board((*pads, floor), (track,)), [p.id for p in pads])
    p, q = (pad.position for pad in pads)
    chains = (
        board.chain("in", "A", (0.0, 0.0), p),
        board.chain("out", "B", q, (10.0, 0.0)),
    )
    body = board.body("R1", pads, (ChainEnd(0, True), ChainEnd(1, False)))
    scenario = BodiesScenario("part-over-static-copper", chains, (body,), drawn=(pads,))
    return scenario, track, floor


THT_PAD = 1.2
"""mm, the diameter of a through-hole part's round pads."""
THT_DRILL = 0.8
THT_PITCH = 2.0
"""mm between a through-hole part's pad centres."""
HOLE_KEEPS = 0.5
"""The hole clearance of the hole scenarios, mm: wider than a through-hole
pad's copper reaches beyond its hole plus its clearance, so that its
hole's rule is the one that binds."""


def tht_pad(
    pad_id: str,
    net: str,
    centre: Point2,
    angle: float,
    at: Point2,
    *,
    kind: PadKind = PadKind.PTH,
    drill: float = THT_DRILL,
    slot: Point2 = (0.0, 0.0),
) -> Pad:
    """A drilled pad of a part at `centre` rotated `angle` degrees, anchored
    at `at` in the part's frame, a round THT_PAD of copper there unless
    unplated, its hole's `slot` given in the part's frame."""
    position = rotated(centre, angle, at)
    shape = None if kind is PadKind.NPTH else Point(position).buffer(THT_PAD / 2)
    ox, oy = rotated((0.0, 0.0), angle, slot)
    return Pad(pad_id, pad_id, net, kind, position, drill, shape, slot=(ox, oy))


def tht_part(
    ref: str,
    nets: tuple[str, str],
    centre: Point2 = PART_AT,
    angle: float = PART_ROTATION,
) -> tuple[Pad, Pad]:
    """A through-hole part's two plated pads, of `nets`, at `centre` rotated
    `angle` degrees, pad 1 on its -x side."""
    half = THT_PITCH / 2
    return (
        tht_pad(f"{ref}-1", nets[0], centre, angle, (-half, 0.0)),
        tht_pad(f"{ref}-2", nets[1], centre, angle, (half, 0.0)),
    )


THT_FLOOR_Y = -0.92
"""Where the track under `tht_part_over_track`'s route runs, mm: beyond its
pads' copper clearance of it once the part lines up with its route, but
within their holes' HOLE_KEEPS."""


def tht_part_over_track() -> tuple[BodiesScenario, Track]:
    """A through-hole part on the route of `part_in_route`, over a track of
    net C along THT_FLOOR_Y, which it returns too: the route presses the
    part's holes onto it."""
    pads = tht_part("J1", ("A", "B"))
    track = Track(
        "c", "C", PAIR_WIDTH, LineString([(0.0, THT_FLOOR_Y), (10.0, THT_FLOOR_Y)])
    )
    board = BodyBoard.of(
        body_board(pads, (track,)), [p.id for p in pads], hole_clearance=HOLE_KEEPS
    )
    p, q = (pad.position for pad in pads)
    chains = (
        board.chain("in", "A", (0.0, 0.0), p),
        board.chain("out", "B", q, (10.0, 0.0)),
    )
    body = board.body("J1", pads, (ChainEnd(0, True), ChainEnd(1, False)))
    scenario = BodiesScenario(
        "tht-part-over-track",
        chains,
        (body,),
        drawn=(pads,),
        hole_clearance=HOLE_KEEPS,
    )
    return scenario, track


MOUNT_DRILL = 0.6
MOUNT_AT = (0.0, -0.9)
"""Where a part's mounting hole lies in its frame, mm: below its pads."""
MOUNT_SLOT = (0.0, -0.3)
"""Half a slotted mounting hole's length, from its centre in the part's
frame, mm: it runs toward what lies under it."""
UNDER_MOUNT_Y = -1.7
"""Where the track under a lined-up part's mounting hole runs, mm: within
HOLE_KEEPS of the hole."""
UNDER_SLOT_Y = -2.0
"""Where the track under a lined-up part's slotted mounting hole runs, mm:
beyond HOLE_KEEPS of its middle, within it of its lower end."""
HOLE_UNDER = (5.0, -1.55)
"""Where the hole under a lined-up part's mounting hole lies, mm: within
hole-to-hole of it."""


def part_with_mounting_hole(under: str, *, slot: bool = False) -> BodiesScenario:
    """`part_in_route`'s part with an unplated mounting hole at MOUNT_AT,
    slotted along MOUNT_SLOT with `slot`, its route pressing the hole onto
    what lies `under` it once lined up: a "track" of net A, its pad 1's,
    along UNDER_MOUNT_Y (UNDER_SLOT_Y for a slot), a "still hole" or a
    "moving hole" of another body, which carries nothing, at HOLE_UNDER.
    Each body's pads as drawn, its hole last."""
    pads = part_0603("R1", ("A", "B"))
    hole = tht_pad(
        "R1-H",
        "",
        PART_AT,
        PART_ROTATION,
        MOUNT_AT,
        kind=PadKind.NPTH,
        drill=MOUNT_DRILL,
        slot=MOUNT_SLOT if slot else (0.0, 0.0),
    )
    other = tht_pad(
        "H2", "", HOLE_UNDER, 0.0, (0.0, 0.0), kind=PadKind.NPTH, drill=MOUNT_DRILL
    )
    y = UNDER_SLOT_Y if slot else UNDER_MOUNT_Y
    track = Track("a", "A", PAIR_WIDTH, LineString([(0.0, y), (10.0, y)]))
    own = (*pads, hole)
    still = {"track": (), "still hole": (other,), "moving hole": (other,)}[under]
    moving = [p.id for p in own] + ([other.id] if under == "moving hole" else [])
    board = BodyBoard.of(
        body_board((*own, *still), (track,) if under == "track" else ()),
        moving,
        hole_clearance=HOLE_KEEPS,
    )
    p, q = (pad.position for pad in pads)
    chains = (
        board.chain("in", "A", (0.0, 0.0), p),
        board.chain("out", "B", q, (10.0, 0.0)),
    )
    bodies = [board.body("R1", own, (ChainEnd(0, True), ChainEnd(1, False)))]
    drawn: list[tuple[Pad, ...]] = [own]
    if under == "moving hole":
        bodies.append(board.body("H2", (other,)))
        drawn.append((other,))
    return BodiesScenario(
        f"mounting-hole-over-{under.replace(' ', '-')}",
        chains,
        tuple(bodies),
        drawn=tuple(drawn),
        hole_clearance=HOLE_KEEPS,
    )


SHAPE_SIZE = (0.4, 0.4)
SHAPE_AT = (0.0, -0.75)
"""Where `part_with_shape_and_text`'s copper shape lies in its frame, mm:
on the side its route pulls it toward, past the passing track."""


def part_with_shape_and_text() -> tuple[BodiesScenario, Graphic, Graphic]:
    """`part_in_route`, the part also holding a copper shape of no net
    SHAPE_AT and a copper text TEXT_AT, and a pinned chain of net C
    passing at PASSING_Y; and the shape and the text as drawn."""
    pads = part_0603("R1", ("A", "B"))
    shape = Graphic(
        "copper shape logo",
        "",
        rect(PART_AT, PART_ROTATION, SHAPE_AT, SHAPE_SIZE),
        id="logo",
    )
    text = Graphic(
        "copper text 'R1'",
        text_net(0),
        rect(PART_AT, PART_ROTATION, TEXT_AT, TEXT_SIZE),
        id=text_net(0),
    )
    graphics = (shape, text)
    moving = [*(p.id for p in pads), *(g.id for g in graphics)]
    board = BodyBoard.of(body_board(pads, graphics=graphics), moving)
    p, q = (pad.position for pad in pads)
    chains = (
        board.chain("in", "A", (0.0, 0.0), p),
        board.chain("out", "B", q, (10.0, 0.0)),
        board.chain(
            "passing",
            "C",
            (0.0, PASSING_Y),
            (5.0, PASSING_Y),
            (10.0, PASSING_Y),
            pinned=True,
        ),
    )
    body = board.body(
        "R1", pads, (ChainEnd(0, True), ChainEnd(1, False)), graphics=graphics
    )
    scenario = BodiesScenario(
        "part-with-shape-and-text", chains, (body,), drawn=(pads,)
    )
    return scenario, shape, text


BIG_PAD = (2.0, 2.0)
"""mm, a square pad large enough to hold a via whole."""
BIG_PAD_AT = (5.0, 0.0)
SLIDE_FROM = (8.0, 2.0)
"""Where `sliding_pad`'s pad starts, mm: from there a coarse burst rotates
it and lands it on SLIDE_TO, but for what it may not cover there."""
SLIDE_TO = (0.0, 0.0)
"""Where `sliding_pad`'s chain pulls its pad's anchor, the pad's centre."""
IN_THE_WAY = (0.3, 0.0)
"""Where what `sliding_pad`'s pad would cover whole lies, mm: 0.7 mm inside
its right edge once it reaches SLIDE_TO, beyond any clearance of it."""
VIA_ABOVE = (5.0, 3.0)
"""Where `via_onto_pad`'s via starts, mm: 2 mm above BIG_PAD_AT's pad."""


def big_pad(pad_id: str, net: str, centre: Point2, size: Point2 = BIG_PAD) -> Pad:
    """A rectangular surface-mount pad of `size` anchored at its centre."""
    return smd_pad(
        pad_id, net, centre, 0.0, (0.0, 0.0), rect(centre, 0.0, (0.0, 0.0), size)
    )


def sliding_pad(
    pads: Sequence[Pad] = (),
    vias: Sequence[Via] = (),
    cutouts: Sequence[Polygon] = (),
    tracks: Sequence[Track] = (),
    *,
    zones: Sequence[ViaZone] = (),
    shape: bool = False,
    allow_via_in_pad: bool = False,
    start: Point2 = SLIDE_FROM,
    also: Sequence[Pad] = (),
) -> BodiesScenario:
    """A body of one BIG_PAD pad of net A at `start`, or with `shape` a
    copper shape of net A as large, and the pads `also`, carrying the last
    end of chain "in", on B.Cu from SLIDE_TO, which pulls the pad's centre
    there, over IN_THE_WAY from SLIDE_FROM; on a board holding the static
    `pads`, `vias` and `tracks`, with `cutouts`. The `zones` of net A hold
    it, and the vias of net A stop it unless `allow_via_in_pad`."""
    pad = big_pad("R1-1", "A", start)
    outline = rect(start, 0.0, (0.0, 0.0), BIG_PAD)
    copper = Graphic("copper shape", "A", outline, id="shape") if shape else None
    own = (*(() if copper else (pad,)), *also)
    snapshot = body_board(
        (*own, *pads),
        tracks,
        vias,
        () if copper is None else (copper,),
        cutouts=cutouts,
    )
    board = BodyBoard.of(
        snapshot, [*(p.id for p in own), *(() if copper is None else (copper.id,))]
    )
    chain = selected("in", "A", FreeSpace(), SLIDE_TO, start, layer="B.Cu")
    body = board.body(
        "R1",
        own,
        (ChainEnd(0, True),),
        graphics=() if copper is None else (copper,),
        zones={"A": zones},
    )
    return BodiesScenario(
        "sliding-pad",
        (chain,),
        (body,),
        drawn=((pad, *also),),
        allow_via_in_pad=allow_via_in_pad,
    )


def via_chains(net: str, start: Point2) -> tuple[ChainInput, ChainInput]:
    """A B.Cu chain of `net` from (0, 0) to a via at `start` and one on to
    (10, 0)."""
    return (
        selected(f"{net} left", net, FreeSpace(), (0.0, 0.0), start, layer="B.Cu"),
        selected(f"{net} right", net, FreeSpace(), start, (10.0, 0.0), layer="B.Cu"),
    )


def via_onto_pad(
    pad: Pad | None = None,
    start: Point2 = VIA_ABOVE,
    net: str = "V",
    *,
    shape: bool = False,
    also: Sequence[Pad] = (),
) -> BodiesScenario:
    """A body of `pad`, else of one BIG_PAD pad of net A at BIG_PAD_AT, or
    with `shape` of a copper shape of its net and outline, and of the pads
    `also`, carrying nothing, and a moving via of `net` at `start` joining
    the `via_chains`: their straight line runs through the pad's middle."""
    pad = pad or big_pad("R1-1", "A", BIG_PAD_AT)
    assert pad.shape is not None
    copper = Graphic("copper shape", pad.net, pad.shape, id="shape")
    pads = (*(() if shape else (pad,)), *also)
    graphics = (copper,) if shape else ()
    moving = [item.id for item in (*pads, *graphics)]
    board = BodyBoard.of(body_board(pads, graphics=graphics), moving)
    via = through_via("v", net, start)
    body = board.body("R1", pads, graphics=graphics)
    return BodiesScenario(
        "via-onto-pad",
        via_chains(net, start),
        (body,),
        drawn=((pad, *also),),
        vias=(joining(via, 0),),
    )


PAD_OVER_VIA_AT = (5.0, 2.0)
"""Where `via_in_pad`'s pad lies, mm: its bottom edge 1 mm above the
`via_chains`' straight line."""
VIA_IN_PAD = (5.0, 1.5)
"""Where `via_in_pad`'s via starts, mm: inside its pad, 0.5 mm above its
bottom edge."""


def via_in_pad(*, still: bool = False) -> BodiesScenario:
    """A BIG_PAD pad of net A at PAD_OVER_VIA_AT and a moving via of net A
    at VIA_IN_PAD inside it, which the `via_chains` pull out of its bottom
    edge. The pad is a body's, carrying nothing, or with `still` stands
    still and stops the via as `own_net_stops` gives it."""
    pad = big_pad("R1-1", "A", PAD_OVER_VIA_AT)
    if not still:
        return replace(via_onto_pad(pad, VIA_IN_PAD, "A"), name="via-in-pad")
    snapshot = body_board((pad,))
    via = through_via("v", "A", VIA_IN_PAD)
    moving = replace(joining(via, 0), own_net=own_net_stops([snapshot], via))
    return BodiesScenario(
        "via-in-still-pad", via_chains("A", VIA_IN_PAD), (), vias=(moving,)
    )


PULLED_ANCHOR = (5.0, 4.0)
"""Where `pulled_over_via`'s anchor pad lies, mm."""
PULLED_FROM = (9.0, 4.0)
"""Where `pulled_over_via`'s chain pulls its anchor pad, mm: 4 mm along +x."""


def pulled_over_via(
    pads: Sequence[Pad],
    via_at: Point2,
    *,
    still: bool = False,
    pull_from: Point2 = PULLED_FROM,
    allow_via_in_pad: bool = False,
    also_still: Sequence[Point2] = (),
    held_at: Point2 | None = None,
) -> BodiesScenario:
    """A body of `pads`, of net A, and a 0.6 mm square pad of net B at
    PULLED_ANCHOR carrying the last end of a chain from `pull_from`, which
    pulls the body toward it; and a via of net A at `via_at`, moving
    between two B.Cu chains of net A level with it, or with `held_at`
    between two from 2 mm below and above `held_at`, which hold it at
    `held_at`'s x; or with `still` standing still; and vias of net A
    standing still at `also_still`. The body only translates."""
    square = rect(PULLED_ANCHOR, 0.0, (0.0, 0.0), (0.6, 0.6))
    anchor = smd_pad("R1-3", "B", PULLED_ANCHOR, 0.0, (0.0, 0.0), square)
    own = (*pads, anchor)
    via = through_via("v", "A", via_at)
    others = tuple(through_via(f"s{k}", "A", at) for k, at in enumerate(also_still))
    snapshot = body_board(own, vias=(*((via,) if still else ()), *others))
    board = BodyBoard.of(snapshot, [p.id for p in own])
    pull = board.chain("pull", "B", pull_from, PULLED_ANCHOR)
    body = board.body("R1", own, (ChainEnd(0, True),), rotates=False)
    if still:
        chains: tuple[ChainInput, ...] = (pull,)
        vias: tuple[ViaInput, ...] = ()
    else:
        if held_at is None:
            _, y = via_at
            ends = ((0.0, y), (10.0, y))
        else:
            x, y = held_at
            ends = ((x, y - 2.0), (x, y + 2.0))
        chains = (
            pull,
            selected("A in", "A", FreeSpace(), ends[0], via_at, layer="B.Cu"),
            selected("A out", "A", FreeSpace(), via_at, ends[1], layer="B.Cu"),
        )
        vias = (joining(via, 1),)
    return BodiesScenario(
        "pulled-over-via",
        chains,
        (body,),
        drawn=(tuple(pads),),
        vias=vias,
        allow_via_in_pad=allow_via_in_pad,
    )


def via_to_still_pad(pad: Pad, via_at: Point2) -> BodiesScenario:
    """`pad`, of net A, standing still, and a moving via of net A at
    `via_at` between two B.Cu chains of net A to x = 0, 1 mm below and
    above it, which pull it along -x; the pad stops the via as
    `own_net_stops` gives it."""
    snapshot = body_board((pad,))
    via = through_via("v", "A", via_at)
    moving = replace(joining(via, 0), own_net=own_net_stops([snapshot], via))
    _, y = via_at
    chains = (
        selected("A low", "A", FreeSpace(), (0.0, y - 1.0), via_at, layer="B.Cu"),
        selected("A high", "A", FreeSpace(), via_at, (0.0, y + 1.0), layer="B.Cu"),
    )
    return BodiesScenario("via-to-still-pad", chains, (), vias=(moving,))


SMALL_PAD = (0.3, 0.3)


def small_pad_into_big() -> BodiesScenario:
    """Two bodies: one BIG_PAD pad of net A at SLIDE_TO carrying nothing,
    and one SMALL_PAD pad of net B at BIG_PAD_AT carrying the last end of a
    chain on B.Cu from IN_THE_WAY, which pulls it inside the big pad."""
    big = big_pad("R1-1", "A", SLIDE_TO)
    small = big_pad("R2-1", "B", BIG_PAD_AT, SMALL_PAD)
    board = BodyBoard.of(body_board((big, small)), [big.id, small.id])
    chain = selected("in", "B", FreeSpace(), IN_THE_WAY, BIG_PAD_AT, layer="B.Cu")
    bodies = (
        board.body("R1", (big,)),
        board.body("R2", (small,), (ChainEnd(0, True),)),
    )
    return BodiesScenario(
        "small-pad-into-big", (chain,), bodies, drawn=((big,), (small,))
    )
