"""Shared fixtures and kipy fakes.

FakeBoard and the kipy builders are adapted from kistitch's
tests/test_snapshot.py (MIT, Copyright (c) 2025 Hat Labs Oy).
"""

import functools
import itertools
import math
from collections import Counter
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Sequence,
)
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple, cast

import kipy.board
import kipy.board_types as kbt
import numpy as np
import pytest
import shapely
from google.protobuf import any_pb2
from google.protobuf.message import Message
from kipy.common_types import Commit, Text, TextBox
from kipy.errors import ApiError
from kipy.geometry import (
    Angle,
    ArcStartMidEnd,
    PolygonWithHoles,
    PolyLineNode,
    Vector2,
)
from kipy.project_types import NetClass
from kipy.proto.board.board_commands_pb2 import BoardOriginType
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.proto.board.board_types_pb2 import (
    DrillShape,
    PadStack,
    PadStackLayer,
    PadStackType,
    PadType,
    ViaType,
    ZoneConnectionStyle,
    ZoneType,
)
from kipy.proto.board.board_types_pb2 import FootprintInstance as FootprintProto
from kipy.proto.board.board_types_pb2 import Pad as PadProto
from kipy.proto.board.board_types_pb2 import Via as ViaProto
from kipy.proto.common.commands import base_commands_pb2
from kipy.proto.common.commands.editor_commands_pb2 import (
    AddToSelection,
    BoundingBoxMode,
    CreateItems,
    CreateItemsResponse,
    DeleteItems,
    DeleteItemsResponse,
    GetBoundingBox,
    GetBoundingBoxResponse,
    GetItems,
    GetItemsById,
    GetItemsResponse,
    GetSelection,
    ItemDeletionStatus,
    ItemStatusCode,
    RunActionResponse,
    RunActionStatus,
    SelectionResponse,
    UpdateItems,
    UpdateItemsResponse,
)
from kipy.proto.common.envelope_pb2 import ApiStatusCode
from kipy.proto.common.types import (
    KiCadObjectType,
    base_types_pb2,
    project_settings_pb2,
)
from kipy.proto.common.types.base_types_pb2 import KIID, DocumentSpecifier
from kipy.util.proto import pack_any
from kipy.wrapper import Wrapper
from loguru import _better_exceptions, logger

import kibends.optimize as optimize_module
from kibends import _core, run_log
from kibends.bursts import (
    DEFAULT_CHORD_TOLERANCE,
    FALLBACK_WARNING,
    INSIDE_TOLERANCE,
    OptimizerSettings,
)
from kibends.chain import (
    NM_PER_MM,
    NO_CUTS,
    Chain,
    Cuts,
    Point2,
    SameNetCopper,
    Segment,
    split_chains,
    split_locked,
)
from kibends.coords import UserFrame
from kibends.energy import (
    BoolArray,
    DistanceField,
    EnergyParams,
    FloatArray,
    IntArray,
    ObstacleField,
    TermValue,
    attraction_integrand,
    bend_radius_energy,
    edge_integral,
    obstacle_integrand,
    obstacle_reach,
    quadrature_points,
)
from kibends.inside import START_TOLERANCE, InsideClearanceError, Violation
from kibends.members import Member, members_energy, seen_parts
from kibends.neighbours import ChainInput
from kibends.obstacles import (
    EDGE_CLEARANCE,
    HOLE_CLEARANCE,
    HOLE_TO_HOLE,
    ChainCentreline,
    CompositeField,
    Obstacles,
    containment,
    core_field,
    split_via_obstacles,
)
from kibends.polylines import count_violations
from kibends.seen import Seen
from kibends.snapshot import ROTATE_FIELD, BoardSnapshot, LayerSnapshot, Via, ViaZone

PAD_HALF_SIZE = 0.25
BOARD_FILE = "board.kicad_pcb"
TEXT_HALF_WIDTH = 1.0
TEXT_HALF_HEIGHT = 0.5


def all_abnormal_bursts(settings: OptimizerSettings) -> int:
    """The bursts a problem whose every burst ends abnormally takes under
    `settings`: a streak of `optimize.MAX_ABNORMAL_BURSTS` at each level,
    the coarse ones and the final one, since a level that gives up hands
    over."""
    levels = len(settings.coarse_spacings)
    return (levels + 1) * optimize_module.MAX_ABNORMAL_BURSTS


class Ticking:
    """A clock that reads `now` and then advances by `step` seconds."""

    def __init__(self, now: float = 0.0, step: float = 1.0) -> None:
        self.now = now
        self.step = step

    def __call__(self) -> float:
        now = self.now
        self.now += self.step
        return now


def in_pool[T](threads: int, work: Callable[[], T]) -> T:
    """What `work` returns, run on a rayon pool of `threads` threads of its
    own, over which its evaluations spread."""
    answers: list[T] = []
    _core.testing.in_pool(threads, lambda: answers.append(work()))
    return answers[0]


class BurstClock:
    """A clock that reads how many bursts have ended since it was made,
    however often it is read: one per problem and outer iteration. It does
    not move during a burst, so a time limit never ends one early."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.bursts = 0
        real = cast(Callable[..., object], optimize_module.run_burst)

        def counted(*args: object, **kwargs: object) -> object:
            burst = real(*args, **kwargs)
            self.bursts += 1
            return burst

        monkeypatch.setattr(optimize_module, "run_burst", counted)

    def __call__(self) -> float:
        return float(self.bursts)


def first_check(
    monkeypatch: pytest.MonkeyPatch, run: Callable[[], object]
) -> tuple[_core.Revert, FloatArray]:
    """The check of the first burst that `run` starts, and where the burst
    starts."""
    real = cast(Callable[..., object], optimize_module.run_burst)
    captured: list[tuple[_core.Revert, FloatArray]] = []

    def capturing(
        objective: object, start: FloatArray, revert: object, *args: object
    ) -> object:
        assert isinstance(revert, _core.Revert)
        captured.append((revert, start.copy()))
        return real(objective, start, revert, *args)

    monkeypatch.setattr(optimize_module, "run_burst", capturing)
    run()
    return captured[0]


_LISTENERS: list[list[str]] = []
"""The lists each `FALLBACK_WARNING` is added to: one for each test and
each fixture setup in progress."""

# Each `logger.add` builds an exception formatter that looks up the library
# directories through sysconfig, about 3 ms. They do not change within a run,
# and smooth runs, the `log` fixture and the panel's workers add sinks
# thousands of times across the suite.
_formatter = _better_exceptions.ExceptionFormatter
_formatter._get_lib_dirs = staticmethod(  # pyright: ignore[reportPrivateUsage]
    functools.cache(_formatter._get_lib_dirs)  # pyright: ignore[reportPrivateUsage]
)

_SINK: list[int] = []
"""The session's one fallback sink. Loguru's `add` costs a few
milliseconds, too much to pay for each test and each fixture setup."""


def pytest_sessionstart() -> None:
    def to_listeners(message: object) -> None:
        for warned in _LISTENERS:
            warned.append(str(message))

    _SINK.append(
        logger.add(
            to_listeners,
            level="WARNING",
            filter=lambda record: record["message"] == FALLBACK_WARNING,
        )
    )


def pytest_sessionfinish() -> None:
    # Raises if a test removed every sink, which stopped the fallback from
    # being seen in every later test. That fails a serial (`-n0`) run;
    # under xdist the worker swallows it.
    logger.remove(_SINK.pop())


@contextmanager
def _fallback_listener() -> Generator[list[str]]:
    """The `FALLBACK_WARNING`s logged while the context is open. Contexts
    need not close in the order they opened: a generator fixture's opens
    inside the setup hook's and closes at teardown."""
    warned: list[str] = []
    _LISTENERS.append(warned)
    try:
        yield warned
    finally:
        del _LISTENERS[next(i for i, w in enumerate(_LISTENERS) if w is warned)]


_FALLBACK_FIXTURES: list[tuple[str, object]] = []
"""Each fixture value whose setup reached the fallback, by its fixture's
name; held, so that its identity names the setup it came from: of which
parameter, or of which of fixtures that share a name."""


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(
    fixturedef: pytest.FixtureDef[object],
) -> Generator[None, object, object]:
    """Records a fixture whose setup reaches the fallback, which a fixture
    shared by several tests sets up before `no_burst_moved_back_whole`
    listens."""
    with _fallback_listener() as warned:
        value = yield
    if warned:
        _FALLBACK_FIXTURES.append((fixturedef.argname, value))
    return value


def _uses_a_fallback_fixture(node: pytest.Item | pytest.Collector) -> bool:
    """Whether the test `node` got a fixture value whose setup reached the
    fallback."""
    if not isinstance(node, pytest.Function):
        return False
    return any(
        name in node.funcargs and node.funcargs[name] is value
        for name, value in _FALLBACK_FIXTURES
    )


@pytest.fixture(autouse=True)
def no_burst_moved_back_whole(request: pytest.FixtureRequest) -> Iterator[None]:
    """Fails any test in which a burst's check reaches the fallback that
    moves it back whole (`FALLBACK_WARNING`), or that uses a fixture whose
    setup did, unless marked `fallback`."""
    with _fallback_listener() as warned:
        yield
    reached = warned or _uses_a_fallback_fixture(request.node)
    if reached and request.node.get_closest_marker("fallback") is None:
        pytest.fail("a burst reached the fallback that moves it all back")


_LOG_DIRS = itertools.count()


@pytest.fixture(autouse=True)
def run_logs(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """The directory the test's runs log to, not yet created, in place of
    the user's log directory, which no test writes to."""
    directory = tmp_path_factory.getbasetemp() / "run-logs" / str(next(_LOG_DIRS))
    monkeypatch.setattr(run_log, "log_directory", lambda: directory)
    return directory


@pytest.fixture
def unrefused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lets runs start inside a clearance, for tests of how the bursts and
    the guard judge copper that starts inside, which the start check
    (`inside`) refuses but for a stretch inside that holds a pinned vertex,
    copper within START_TOLERANCE of a clearance, a selected arc's chords
    on its concave side within the arc's offset from them and on its convex
    side where they are clear, a pinned end on copper of its own net and
    what is inside only the optimizer's own keep-outs, a section's
    stand-in or a via's zone clearance and margin."""

    def nothing_inside(_problem: object, _chords: object) -> list[Violation]:
        return []

    monkeypatch.setattr(
        optimize_module._Problem,  # pyright: ignore[reportPrivateUsage]
        "start_violations",
        nothing_inside,
    )


@pytest.fixture
def log() -> Iterator[list[str]]:
    lines: list[str] = []
    sink = logger.add(lambda m: lines.append(str(m)), format="{level} {message}")
    yield lines
    logger.remove(sink)


def nm(v: float) -> int:
    return round(v * NM_PER_MM)


BOARD_FRAME = UserFrame()
"""The board frame itself, as a grid origin at the page origin gives it."""

CURVATURE_STEP = 1e-7
"""mm of a central difference of a gradient, for a curvature."""
CURVATURE_RTOL = 1e-5
CURVATURE_ATOL = 1e-6
"""How near an analytic curvature lies to its central difference."""

CENTRAL_STEP = 1e-7
"""mm of a central difference of an energy, for its gradient."""
CENTRAL_RTOL = 1e-5
CENTRAL_ATOL = 1e-7
"""How near an analytic gradient lies to its central difference at
CENTRAL_STEP."""
SUM_ORDER_ROUNDING = 1e-12
"""Error, relative or near zero absolute, of summing the same energy terms
in another order."""
POSITION_ROUND_OFF = 1e-9
"""Float rounding between a position or a distance (mm), or a unit
direction, and the same one computed another way."""
PRESSED = 0.05
"""How far beyond their clearance a part's copper or courtyard and what is
pressed against it end, at most, mm."""
NM_ROUNDING = math.sqrt(2) / NM_PER_MM
"""mm a distance between committed copper may differ from the drawn one:
KiCad rounds each end to whole nanometres, which moves it by at most
√2/2 nm, so a distance between two rounded items by at most √2 nm."""
NM_TOLERANCE = 1e-6
"""mm: KiCad's coordinate step. Distances within it are the same clearance
on the board."""

STRAIGHT_TOLERANCE = DEFAULT_CHORD_TOLERANCE
"""mm from the line between its ends within which a route is straight:
simplification commits it as one straight track."""
REPORTED = 5e-4
"""mm: half the last of the three decimals the CLI reports a length to."""


def off_straight(points: FloatArray) -> float:
    """How far `points` stray from the line between their first and last at
    most, mm."""
    start: FloatArray = points[0]
    end: FloatArray = points[-1]
    direction: FloatArray = (end - start) / np.linalg.norm(end - start)
    offset = points - start
    cross: FloatArray = offset[:, 0] * direction[1] - offset[:, 1] * direction[0]
    return float(np.abs(cross).max())


CLEARANCE_STEP = 0.01
"""mm between the points along a polyline's edges where `clearances` looks."""


def clearances(polyline: FloatArray, field: DistanceField) -> FloatArray:
    """The signed distance from `field` along each edge of `polyline`, in
    steps of at most CLEARANCE_STEP, both ends included."""
    points = [
        start + np.linspace(0.0, 1.0, steps + 1)[:, None] * (end - start)
        for start, end in itertools.pairwise(polyline)
        for steps in [max(1, math.ceil(math.dist(start, end) / CLEARANCE_STEP))]
    ]
    distance, _ = field.signed_distance(np.concatenate(points))
    return distance


GAP_SAMPLES_PER_WIDTH = 4
"""Points per track width at which `gap_range` samples each track."""
CORNER_SLACK = 1e-9
"""mm: a nearest point this close to a vertex lies at it, for `gap_range`."""


def gap_range(a: FloatArray, b: FloatArray, width: float) -> tuple[float, float]:
    """The smallest and largest edge-to-edge gap between two tracks of
    `width`.

    The smallest is exact: between polylines it occurs at a vertex. The
    largest is sampled, square across: from points whose nearest point on
    the other track lies inside an edge, not at a vertex. A mitred pair's
    outer corner lies farther from the inner track than either of its
    edges, but the gap across the edges stays the pair's."""
    smallest = shapely.LineString(a).distance(shapely.LineString(b))
    step = width / GAP_SAMPLES_PER_WIDTH
    across: list[FloatArray] = []
    for here, there in ((a, b), (b, a)):
        samples = shapely.points(
            shapely.get_coordinates(shapely.segmentize(shapely.LineString(here), step))
        )
        other = shapely.LineString(there)
        # types-shapely leaves the vectorised functions' kwargs untyped.
        at: FloatArray = np.asarray(
            shapely.line_locate_point(other, samples),  # pyright: ignore[reportUnknownMemberType]
            dtype=float,
        )
        distance: FloatArray = np.asarray(
            shapely.distance(samples, other),  # pyright: ignore[reportUnknownMemberType]
            dtype=float,
        )
        vertices = np.concatenate(
            [[0.0], np.cumsum(np.hypot(*np.diff(there, axis=0).T))]
        )
        square = np.abs(at[:, None] - vertices[None]).min(axis=1) > CORNER_SLACK
        across.append(distance[square])
    square_distances = np.concatenate(across)
    largest = (
        float(square_distances.max()) if len(square_distances) else float(smallest)
    )
    return float(smallest) - width, largest - width


def obstacle_energy(
    points: FloatArray, field: DistanceField, params: EnergyParams
) -> TermValue:
    """The obstacle terms of one polyline's energy in `field` alone, with
    the gradient of every vertex, fixed ones included."""
    distance, direction = field.smooth_distance(
        quadrature_points(points, params.points_per_edge),
        reach=obstacle_reach(params),
    )
    value, gradient, _ = edge_integral(
        points, distance, direction, obstacle_integrand(params), params.points_per_edge
    )
    return value, gradient


def total_energy(
    points: FloatArray,
    fixed: BoolArray,
    field: DistanceField,
    params: EnergyParams,
    hinge: tuple[float, float] | None = None,
) -> TermValue:
    """One polyline's energy in `field` alone, as the optimizer sums its
    terms (`members.members_energy`), with the bend-radius hinge at the
    limit of `hinge`, each edge weighed by its spacing, if given; raises
    ValueError if it is not finite."""
    points = np.asarray(points, dtype=float)
    alone = ChainInput(
        ChainCentreline("alone", "", 0.0, 0.0, points), "", fixed, core_field(field)
    )
    value, (gradient,), _ = members_energy(
        [alone],
        [points],
        [fixed],
        params,
        seen_parts([alone], [points]),
        (),
    )
    if hinge is not None:
        limit, spacing = hinge
        bend_value, bend_gradient = bend_radius_energy(
            points, fixed, limit, spacing, params
        )
        value += bend_value
        gradient = gradient + bend_gradient
        if not (np.isfinite(value) and np.all(np.isfinite(gradient))):
            raise ValueError(f"energy is not finite: {value}")
        gradient[fixed] = 0.0
    return value, gradient


def layer_energy(
    chains: Sequence[Member],
    polylines: Sequence[FloatArray],
    masks: Sequence[BoolArray],
    params: EnergyParams,
    seen: Seen | None = None,
) -> tuple[float, list[FloatArray]]:
    """`members.members_energy` of chains and sections of one layer without
    vias, by default seeing each other as `members.seen_parts` finds them."""
    if seen is None:
        seen = seen_parts(chains, polylines)
    value, gradients, _ = members_energy(chains, polylines, masks, params, seen, ())
    return value, gradients


def build_via_obstacles(
    layers: Sequence[LayerSnapshot],
    via: Via,
    *,
    moving: Collection[str] = frozenset(),
    edge_clearance: float = EDGE_CLEARANCE,
    hole_clearance: float = HOLE_CLEARANCE,
    hole_to_hole: float = HOLE_TO_HOLE,
    zones: Sequence[ViaZone] = (),
) -> ObstacleField:
    """`obstacles.split_via_obstacles`' field with every via of another net
    in it."""
    field, _ = split_via_obstacles(
        layers,
        via,
        (),
        moving=moving,
        edge_clearance=edge_clearance,
        hole_clearance=hole_clearance,
        hole_to_hole=hole_to_hole,
        zones=zones,
    )
    return field


def contained(field: ObstacleField, zones: Iterable[ViaZone]) -> ObstacleField:
    """`field` with the outside of the regions of `zones`: every limit on
    where a via may go."""
    inside = containment(zones)
    return field if inside is None else CompositeField([field, inside])


def violations(points: FloatArray, anchors: BoolArray, field: ObstacleField) -> int:
    """`polylines.count_violations` of a polyline against one field: the
    definition the optimizer's count over every member at once
    (`optimize._Problem.violations`) is held to."""
    distance, _ = field.signed_distance(points)
    inside = distance < -INSIDE_TOLERANCE
    ends_clear = ~inside[:-1] & ~inside[1:]
    cut = np.zeros(len(ends_clear), dtype=bool)
    cut[ends_clear] = ~field.segments_clear(
        points[:-1][ends_clear], points[1:][ends_clear], INSIDE_TOLERANCE
    )
    return count_violations(inside, cut, anchors)


def refused(run: Callable[[], object]) -> tuple[Violation, ...]:
    """The places `run` refuses to start from for being inside a clearance
    (`inside.InsideClearanceError`)."""
    with pytest.raises(InsideClearanceError) as raised:
        run()
    return raised.value.violations


def extract_chains(
    segments: Sequence[Segment],
    same_net_copper: Callable[[str, str], Iterable[SameNetCopper]] = (
        lambda _layer, _net: ()
    ),
    *,
    frame: UserFrame,
    cuts: Callable[[str, str], Cuts] = lambda _layer, _net: NO_CUTS,
    vias: Iterable[Via] = (),
) -> list[Chain]:
    """The chains of a selection, its locked segments split off and its
    tracks split at the centres of `vias` on their centrelines as the run
    splits them (`chain.split_chains`)."""
    kept, locked = split_locked(segments)
    return split_chains(
        kept,
        locked,
        same_net_copper,
        frame=frame,
        cuts=cuts,
        vias=vias,
        via_tolerance=START_TOLERANCE,
    )


def one_chain(
    segments: Sequence[Segment],
    same_net_copper: Iterable[SameNetCopper] = (),
    *,
    frame: UserFrame,
) -> Chain:
    """The one chain `extract_chains` gives `segments`, with `same_net_copper`
    on every layer and net."""
    copper = tuple(same_net_copper)
    (chain,) = extract_chains(segments, lambda _layer, _net: copper, frame=frame)
    return chain


def vec(x: float, y: float) -> Vector2:
    return Vector2.from_xy(nm(x), nm(y))


def kipy_polygon(points: Sequence[tuple[float, float]]) -> PolygonWithHoles:
    pwh = PolygonWithHoles()
    for x, y in points:
        pwh.outline.append(PolyLineNode.from_xy(nm(x), nm(y)))
    pwh.outline.closed = True
    return pwh


def kipy_circular_outline(
    centre: tuple[float, float], radius: float
) -> PolygonWithHoles:
    """A circular zone's outline as KiCad gives it: one arc that ends where it
    starts, with mid opposite."""
    cx, cy = centre
    arc = ArcStartMidEnd()
    arc.start = vec(cx + radius, cy)
    arc.mid = vec(cx - radius, cy)
    arc.end = vec(cx + radius, cy)
    node = PolyLineNode()
    node.arc = arc
    pwh = PolygonWithHoles()
    pwh.outline.append(node)
    pwh.outline.closed = True
    return pwh


def kipy_rect(x0: float, y0: float, x1: float, y1: float) -> PolygonWithHoles:
    return kipy_polygon(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def kipy_track(
    track_id: str,
    net: str,
    start: tuple[float, float],
    end: tuple[float, float],
    width: float = 0.25,
    layer: BL.ValueType = BL.BL_F_Cu,
    locked: bool = False,
) -> kbt.Track:
    t = kbt.Track()
    t.proto.id.value = track_id
    t.net = kbt.Net(name=net)
    t.start = vec(*start)
    t.end = vec(*end)
    t.width = nm(width)
    t.layer = layer
    t.locked = locked
    return t


def kipy_arc(
    track_id: str,
    net: str = "SIG",
    start: tuple[float, float] = (0, 0),
    mid: tuple[float, float] = (1, 1),
    end: tuple[float, float] = (2, 0),
    width: float = 0.25,
    layer: BL.ValueType = BL.BL_F_Cu,
    locked: bool = False,
) -> kbt.ArcTrack:
    a = kbt.ArcTrack()
    a.proto.id.value = track_id
    a.net = kbt.Net(name=net)
    a.start = vec(*start)
    a.mid = vec(*mid)
    a.end = vec(*end)
    a.width = nm(width)
    a.layer = layer
    a.locked = locked
    return a


def kipy_group(name: str, items: Sequence[kbt.BoardItem]) -> kbt.Group:
    """A group of `items` as KiCad's selection hands it over: its `items` is
    empty and only its proto lists their ids."""
    g = kbt.Group()
    g.proto.id.value = f"group-{name}"
    g.proto.name = name
    g.proto.items.extend(KIID(value=i.id.value) for i in items)
    return g


def _normal_padstack(padstack: PadStack) -> PadStackLayer:
    """Make `padstack` the normal one with its front copper layer, as kipy's
    `Pad()` and `Via()` do, and return that layer. kipy's `PadStack.type`
    setter lists every copper layer through protobuf's enum lookups, about a
    millisecond a call, which adds up over the thousands of pads and vias the
    tests build."""
    padstack.type = PadStackType.PST_NORMAL
    layer = padstack.copper_layers.add()
    layer.layer = BL.BL_F_Cu
    return layer


def kipy_pad(
    pad_id: str,
    net: str,
    x: float,
    y: float,
    layers: Sequence[int] = (BL.BL_F_Cu,),
    override: float | None = None,
    parent: str | None = None,
    pad_type: int = PadType.PT_SMD,
    drill: float = 0.0,
    number: str = "1",
    slot: tuple[float, float] | None = None,
    angle: float = 0.0,
    zone_connection: ZoneConnectionStyle.ValueType = ZoneConnectionStyle.ZCS_INHERITED,
) -> kbt.Pad:
    """A pad of a round `drill`, or with `slot`, an oblong drill of those x
    and y sizes, rotated `angle` degrees with the pad, connecting to zones
    as `zone_connection` says, as its footprint does by default."""
    p = kbt.Pad(proto_ref=PadProto())
    _normal_padstack(p.proto.pad_stack)
    p.proto.id.value = pad_id
    p.proto.net.name = net
    p.proto.type = pad_type
    p.proto.number = number
    p.position = vec(x, y)
    p.proto.pad_stack.layers.extend(layers)
    if drill:
        p.padstack.drill.diameter = vec(drill, drill)
    if slot is not None:
        p.padstack.drill.diameter = vec(*slot)
        p.padstack.drill.shape = DrillShape.DS_OBLONG
    p.padstack.angle = Angle.from_degrees(angle)
    if override is not None:
        p.proto.copper_clearance_override.value_nm = nm(override)
    if parent is not None:
        p.proto.parent.value = parent
    p.proto.pad_stack.zone_settings.zone_connection = zone_connection
    return p


def kipy_via(
    via_id: str,
    net: str,
    x: float,
    y: float,
    diameter: float = 0.6,
    drill: float = 0.3,
    *,
    locked: bool = False,
    via_type: ViaType.ValueType = ViaType.VT_THROUGH,
    span: tuple[BL.ValueType, BL.ValueType] = (BL.BL_F_Cu, BL.BL_B_Cu),
) -> kbt.Via:
    v = kbt.Via(proto_ref=ViaProto())
    _normal_padstack(v.proto.pad_stack).size.CopyFrom(vec(diameter, diameter).proto)
    v.proto.id.value = via_id
    v.net = kbt.Net(name=net)
    v.position = vec(x, y)
    v.drill_diameter = nm(drill)
    v.locked = locked
    v.type = via_type
    v.padstack.drill.start_layer, v.padstack.drill.end_layer = span
    return v


def kipy_footprint(
    fp_id: str,
    ref: str = "U1",
    override: float | None = None,
    items: Sequence[Wrapper] = (),
    *,
    position: tuple[float, float] = (0.0, 0.0),
    angle: float = 0.0,
    locked: bool = False,
    layer: BL.ValueType = BL.BL_F_Cu,
    zone_connection: ZoneConnectionStyle.ValueType = ZoneConnectionStyle.ZCS_INHERITED,
) -> kbt.FootprintInstance:
    """A footprint at `position`, mm, and `angle`, degrees as KiCad shows
    it, holding `items`, its pads' parent set to it as KiCad gives it. Its
    children are where `items` put them: setting the pose here moves none.
    A child kipy cannot read goes in `FakeBoard.unreadable_children`."""
    f = kbt.FootprintInstance()
    f.proto.id.value = fp_id
    f.reference_field.text.value = ref
    f.proto.position.CopyFrom(vec(*position).proto)
    f.proto.orientation.value_degrees = angle
    f.locked = locked
    f.layer = layer
    f.proto.overrides.zone_connection = zone_connection
    if override is not None:
        f.proto.overrides.copper_clearance.value_nm = nm(override)
    for item in items:
        if isinstance(item, kbt.Pad):
            item.proto.parent.value = fp_id
        f.definition.add_item(item)
    return f


def packed_footprint(
    f: kbt.FootprintInstance, children: Iterable[any_pb2.Any] = ()
) -> any_pb2.Any:
    """`f` as KiCad sends it, with `children` added to its definition's."""
    proto = FootprintProto()
    proto.CopyFrom(f.proto)
    proto.definition.items.extend(children)
    return pack_any(proto)


HOLDERS = ["board", "footprint"]
"""What holds a zone: the board itself, or a footprint's definition, which
KiCad serialises apart from the board's zones."""


def holding[BoardT: FakeBoard](fake: BoardT, by: str, *zones: kbt.Zone) -> BoardT:
    """`fake` with `zones` added to the board's zones, or held by a new
    footprint."""
    if by == "board":
        fake.zones = [*fake.zones, *zones]
    else:
        fake.footprints = [*fake.footprints, kipy_footprint("zoned", items=zones)]
    return fake


def _drawn[ShapeT: kbt.BoardShape](
    shape: ShapeT,
    layer: BL.ValueType,
    width: float,
    net: str,
    shape_id: str,
    filled: bool = False,
) -> ShapeT:
    shape.proto.id.value = shape_id
    shape.layer = layer
    shape.attributes.stroke.width = nm(width)
    shape.attributes.fill.filled = filled
    shape.net = kbt.Net(name=net)
    return shape


def kipy_segment(
    start: tuple[float, float],
    end: tuple[float, float],
    layer: BL.ValueType = BL.BL_F_Cu,
    width: float = 0.1,
    net: str = "",
    shape_id: str = "shape",
) -> kbt.BoardSegment:
    s = kbt.BoardSegment()
    s.start = vec(*start)
    s.end = vec(*end)
    return _drawn(s, layer, width, net, shape_id)


def kipy_board_arc(
    start: tuple[float, float],
    mid: tuple[float, float],
    end: tuple[float, float],
    layer: BL.ValueType = BL.BL_F_Cu,
    width: float = 0.1,
    shape_id: str = "arc",
) -> kbt.BoardArc:
    a = kbt.BoardArc()
    a.start = vec(*start)
    a.mid = vec(*mid)
    a.end = vec(*end)
    return _drawn(a, layer, width, "", shape_id)


def kipy_circle(
    centre: tuple[float, float],
    radius: float,
    filled: bool = False,
    layer: BL.ValueType = BL.BL_F_Cu,
    width: float = 0.1,
    shape_id: str = "circle",
) -> kbt.BoardCircle:
    c = kbt.BoardCircle()
    c.center = vec(*centre)
    c.radius_point = vec(centre[0] + radius, centre[1])
    return _drawn(c, layer, width, "", shape_id, filled)


def kipy_rectangle(
    top_left: tuple[float, float],
    bottom_right: tuple[float, float],
    filled: bool = False,
    layer: BL.ValueType = BL.BL_F_Cu,
    width: float = 0.1,
    shape_id: str = "rect",
    corner_radius: float = 0.0,
) -> kbt.BoardRectangle:
    r = kbt.BoardRectangle()
    r.top_left = vec(*top_left)
    r.bottom_right = vec(*bottom_right)
    r.proto.shape.rectangle.corner_radius.value_nm = nm(corner_radius)
    return _drawn(r, layer, width, "", shape_id, filled)


def kipy_board_polygon(
    *outlines: Sequence[tuple[float, float]],
    layer: BL.ValueType = BL.BL_F_Cu,
    width: float = 0.05,
    shape_id: str = "polygon",
) -> kbt.BoardPolygon:
    """A drawn polygon of one part per outline, mm."""
    p = kbt.BoardPolygon()
    for outline in outlines:
        p.polygons.append(kipy_polygon(outline))
    return _drawn(p, layer, width, "", shape_id)


def kipy_bezier(shape_id: str = "bezier") -> kbt.BoardBezier:
    b = kbt.BoardBezier()
    b.start = vec(0, 0)
    b.control1 = vec(1, 1)
    b.control2 = vec(2, 1)
    b.end = vec(3, 0)
    return _drawn(b, BL.BL_F_Cu, 0.1, "", shape_id)


def kipy_text(
    value: str, x: float, y: float, layer: BL.ValueType = BL.BL_F_Cu
) -> kbt.BoardText:
    t = kbt.BoardText()
    t.proto.id.value = f"text-{value}"
    t.value = value
    t.position = vec(x, y)
    t.layer = layer
    return t


def kipy_field(
    value: str,
    x: float,
    y: float,
    layer: BL.ValueType = BL.BL_F_Cu,
    visible: bool = True,
    name: str = "Reference",
) -> kbt.Field:
    f = kbt.Field()
    f.name = name
    f.text.value = value
    f.text.position = vec(x, y)
    f.layer = layer
    f.visible = visible
    return f


def rotate_field(value: str) -> kbt.Field:
    """A footprint's `Kibends.Rotate` field giving `value`, hidden on F.Fab
    as KiCad adds a field."""
    return kipy_field(value, 0, 0, layer=BL.BL_F_Fab, visible=False, name=ROTATE_FIELD)


def kipy_zone(
    outline: PolygonWithHoles,
    layers: Sequence[int],
    keepout_tracks: bool = True,
    rule_area: bool = True,
    keepout_vias: bool = False,
    zone_id: str = "zone",
    net: str = "GND",
    keepout_pads: bool = False,
) -> kbt.Zone:
    z = kbt.Zone()
    z.proto.id.value = zone_id
    z.proto.type = ZoneType.ZT_RULE_AREA if rule_area else ZoneType.ZT_COPPER
    z.proto.layers.extend(layers)
    z.proto.outline.polygons.add().CopyFrom(outline.proto)
    if rule_area:
        z.proto.rule_area_settings.keepout_tracks = keepout_tracks
        z.proto.rule_area_settings.keepout_vias = keepout_vias
        z.proto.rule_area_settings.keepout_pads = keepout_pads
    else:
        z.proto.copper_settings.net.name = net
    return z


def kipy_copper_zone(
    zone_id: str,
    net: str,
    outline: PolygonWithHoles,
    layers: Sequence[BL.ValueType],
    zone_type: ZoneType.ValueType = ZoneType.ZT_COPPER,
    *,
    min_width: float = 0.0,
    connection: ZoneConnectionStyle.ValueType = ZoneConnectionStyle.ZCS_THERMAL,
) -> kbt.Zone:
    """A copper zone of `net` drawn as `outline` on `layers`, unfilled,
    connecting to pads as `connection` says unless they say otherwise."""
    z = kipy_zone(outline, list(layers), rule_area=False, zone_id=zone_id, net=net)
    z.proto.type = zone_type
    z.proto.copper_settings.min_thickness.value_nm = round(min_width * NM_PER_MM)
    z.proto.copper_settings.connection.zone_connection = connection
    return z


def netclass(
    name: str, clearance: float | None = None, diff_pair_gap: float | None = None
) -> NetClass:
    # NetClass() without a proto shares one default proto between instances.
    nc = NetClass(project_settings_pb2.NetClass(name=name))
    nc.clearance = None if clearance is None else nm(clearance)
    nc.diff_pair_gap = None if diff_pair_gap is None else nm(diff_pair_gap)
    return nc


def _text_box(x: float, y: float) -> base_types_pb2.GraphicShape:
    shape = base_types_pb2.GraphicShape()
    polygon = kipy_rect(
        x - TEXT_HALF_WIDTH,
        y - TEXT_HALF_HEIGHT,
        x + TEXT_HALF_WIDTH,
        y + TEXT_HALF_HEIGHT,
    )
    shape.polygon.polygons.add().CopyFrom(polygon.proto)
    shape.attributes.fill.fill_type = base_types_pb2.GraphicFillType.GFT_FILLED
    return shape


TYPELESS = any_pb2.Any()
"""A selected item as KiCad sends kinds it does not serialize."""
UNKNOWN_TYPE = any_pb2.Any(type_url="type.googleapis.com/kiapi.board.types.Unknown")
"""A selected item of a kind kipy has no type for."""


@dataclass
class FakeClient:
    """Answers GetSelection with `board`'s selection, and renders every text
    as a filled box of 2 x 1 mm around its position."""

    error: Exception | None = None
    renders: int = 0
    board: FakeBoard | None = None

    def send(self, command: Message, response_type: type[Message]) -> Message:
        if isinstance(command, GetSelection):
            assert self.board is not None
            return self.board.answer_selection(command)
        if isinstance(command, GetItems):
            assert self.board is not None
            return self.board.answer_items(command)
        if isinstance(command, GetItemsById):
            assert self.board is not None
            return self.board.answer_items_by_id(command)
        assert isinstance(command, base_commands_pb2.GetTextAsShapes)
        self.renders += 1
        if self.error is not None:
            raise self.error
        response = base_commands_pb2.GetTextAsShapesResponse()
        for entry in command.text:
            if entry.HasField("text"):
                position = Text(entry.text).position
            else:
                position = TextBox(entry.textbox).top_left
            reply = response.text_with_shapes.add()
            reply.shapes.shapes.append(
                _text_box(position.x / NM_PER_MM, position.y / NM_PER_MM)
            )
        return response


@dataclass
class FakeProject:
    netclasses: list[NetClass]
    path: str = ""
    """The project's directory, empty when the board has no project."""
    name: str = ""
    """The project's name, its file's without `.kicad_pro`."""

    def get_net_classes(self) -> list[NetClass]:
        return self.netclasses


@dataclass
class FakeBoard:
    """Answers the reads the snapshot makes; `reads` counts them by method."""

    selection: list[Wrapper] = field(default_factory=list[Wrapper])
    unreadable: list[any_pb2.Any] = field(default_factory=list[any_pb2.Any])
    """More selected items, as KiCad sends them, that kipy cannot read
    (`TYPELESS`, `UNKNOWN_TYPE`)."""
    unreadable_members: dict[str, any_pb2.Any] = field(
        default_factory=dict[str, any_pb2.Any]
    )
    """Items by id that a fetch by id finds and kipy cannot read, as group
    members."""
    pads: list[kbt.Pad] = field(default_factory=list[kbt.Pad])
    vias: list[kbt.Via] = field(default_factory=list[kbt.Via])
    tracks: list[kbt.Track | kbt.ArcTrack] = field(
        default_factory=list[kbt.Track | kbt.ArcTrack]
    )
    shapes: list[kbt.BoardShape] = field(default_factory=list[kbt.BoardShape])
    texts: list[kbt.BoardText | kbt.BoardTextBox] = field(
        default_factory=list[kbt.BoardText | kbt.BoardTextBox]
    )
    footprints: list[kbt.FootprintInstance] = field(
        default_factory=list[kbt.FootprintInstance]
    )
    unreadable_children: dict[str, list[any_pb2.Any]] = field(
        default_factory=dict[str, list[any_pb2.Any]]
    )
    """More children of the footprints by id, as KiCad sends them, that kipy
    cannot read (`TYPELESS`, `UNKNOWN_TYPE`), in every answer that holds
    the footprint."""
    own_groups: dict[str, str] = field(default_factory=dict[str, str])
    """By footprint id, the name of a group the footprint holds of its own,
    which only the board file's text shows."""
    zones: list[kbt.Zone] = field(default_factory=list[kbt.Zone])
    groups: list[kbt.Group] = field(default_factory=list[kbt.Group])
    """Groups that `get_items_by_id` finds, as members of other groups, and
    that `get_groups` gives unless `top_groups` is set."""
    top_groups: list[kbt.Group] | None = None
    """What `get_groups` gives instead of `groups`, as KiCad might leave out
    groups inside groups."""
    patterns: list[kbt.Group] = field(default_factory=list[kbt.Group])
    """Tuning patterns: `get_items_by_id` finds them and `get_as_string`'s
    board text lists them, but `get_groups` leaves them out, as KiCad does."""
    netclasses: dict[str, NetClass] = field(default_factory=dict[str, NetClass])
    default_clearance: float | None = 0.2
    drops_pads: bool = False
    pad_shapes: dict[str, PolygonWithHoles] = field(
        default_factory=dict[str, PolygonWithHoles]
    )
    """By pad id, its copper on the layers its padstack lists, instead of a
    square of PAD_HALF_SIZE around its position."""
    shapeless: set[str] = field(default_factory=set[str])
    """The ids of the pads it gives no copper for on any layer."""
    enabled_layers: list[BL.ValueType] = field(
        default_factory=lambda: [BL.BL_F_Cu, BL.BL_B_Cu]
    )
    client: FakeClient = field(default_factory=FakeClient)
    grid_origin: tuple[float, float] = (0.0, 0.0)
    """mm."""
    project_path: str = ""
    """As `FakeProject.path`."""
    project_name: str = ""
    document: DocumentSpecifier = field(
        default_factory=lambda: DocumentSpecifier(board_filename=BOARD_FILE)
    )
    """Which board this is, as KiCad names it in every request."""
    reads: Counter[str] = field(default_factory=Counter[str])
    sizes: dict[str, list[int]] = field(default_factory=dict[str, list[int]])
    """The number of items in each request, by kind: `get_items_by_id`, and
    on a `CommitBoard` also `delete` and `create`."""
    read_ids: list[str] = field(default_factory=list[str])
    """The ids of every `get_items_by_id` request, in order."""
    read_error: ApiError | None = None
    """What `get_items_by_id` raises instead of answering, if set."""

    @property
    def name(self) -> str:
        """The board's file name, as `kipy.board.Board.name` gives it."""
        return self.document.board_filename

    def get_origin(self, origin_type: BoardOriginType.ValueType) -> Vector2:
        self.reads["get_origin"] += 1
        assert origin_type == BoardOriginType.BOT_GRID
        x, y = self.grid_origin
        return Vector2.from_xy(round(x * NM_PER_MM), round(y * NM_PER_MM))

    def __post_init__(self) -> None:
        self.client.board = self

    def answer_selection(self, command: GetSelection) -> SelectionResponse:
        self.reads["get_selection"] += 1
        assert command.header.document == self.document
        response = SelectionResponse()
        response.items.extend(self._packed(i) for i in self.selection)
        response.items.extend(self.unreadable)
        return response

    def _packed(self, item: Wrapper) -> any_pb2.Any:
        """`item` as KiCad sends it, a footprint with the children kipy
        cannot read that it holds."""
        if isinstance(item, kbt.FootprintInstance):
            return packed_footprint(
                item, self.unreadable_children.get(item.id.value, ())
            )
        return pack_any(item.proto)

    def answer_items(self, command: GetItems) -> GetItemsResponse:
        """The footprints, the only kind the snapshot reads this way."""
        assert command.header.document == self.document
        assert list(command.types) == [KiCadObjectType.KOT_PCB_FOOTPRINT]
        self.reads["get_footprints"] += 1
        response = GetItemsResponse()
        response.items.extend(self._packed(f) for f in self.footprints)
        return response

    def answer_items_by_id(self, command: GetItemsById) -> GetItemsResponse:
        """As KiCad, refusing a request in which no id is found."""
        assert command.header.document == self.document
        self.reads["get_items_by_id"] += 1
        self.sizes.setdefault("get_items_by_id", []).append(len(command.items))
        self.read_ids += (i.value for i in command.items)
        wanted = {i.value for i in command.items}
        items = [
            *self.tracks,
            *self.vias,
            *self.groups,
            *self.patterns,
            *self.footprints,
        ]
        response = GetItemsResponse()
        response.items.extend(self._packed(i) for i in items if i.id.value in wanted)
        response.items.extend(
            item
            for i in command.items
            if (item := self.unreadable_members.get(i.value)) is not None
        )
        if command.items and not response.items:
            raise ApiError(
                "KiCad returned error: none of the requested IDs were found or valid",
                code=ApiStatusCode.AS_BAD_REQUEST,
            )
        return response

    def get_items_by_id(self, ids: Sequence[KIID]) -> list[Wrapper]:
        """As kipy reads the answer, failing on items it cannot read."""
        command = GetItemsById()
        command.header.document.CopyFrom(self.document)
        command.items.extend(ids)
        if self.read_error is not None:
            raise self.read_error
        return [kbt.unwrap(i) for i in self.answer_items_by_id(command).items]

    def get_as_string(self) -> str:
        self.reads["get_as_string"] += 1
        generated = "".join(
            f'\t(generated\n\t\t(uuid "{p.id.value}")\n'
            f"\t\t(type tuning_pattern)\n\t\t(name {p.proto.name!r})\n\t)\n"
            for p in self.patterns
        )
        return (
            f'(kicad_pcb\n\t(generator "pcbnew")\n'
            f"{''.join(self._footprint_text(f) for f in self.footprints)}"
            f"{generated})\n"
        )

    def _footprint_text(self, f: kbt.FootprintInstance) -> str:
        """`f` as the board file writes it: a pad, a property whose value
        reads like a group, and a group of its own if it holds one."""
        group = self.own_groups.get(f.id.value)
        own = (
            f'\t\t(group "{group}"\n\t\t\t(uuid "{f.id.value}-group")\n'
            f'\t\t\t(members "{f.id.value}-pad")\n\t\t)\n'
            if group is not None
            else ""
        )
        return (
            f'\t(footprint "Lib:Part"\n\t\t(layer "F.Cu")\n'
            f'\t\t(uuid "{f.id.value}")\n'
            f'\t\t(property "Value" "(group \\"x\\" (uuid \\"y\\"))")\n'
            f'\t\t(pad "1" smd rect\n\t\t\t(uuid "{f.id.value}-pad")\n\t\t)\n'
            f"{own}\t)\n"
        )

    def get_groups(self) -> list[kbt.Group]:
        self.reads["get_groups"] += 1
        return self.groups if self.top_groups is None else self.top_groups

    def selected_ids(self) -> list[str]:
        return [cast(kbt.BoardItem, i).id.value for i in self.selection]

    def get_pads(self) -> list[kbt.Pad]:
        """`pads`, and the pads the footprints hold that it lacks."""
        self.reads["get_pads"] += 1
        listed = {p.id.value for p in self.pads}
        held = [
            p
            for f in self.footprints
            for p in f.definition.pads
            if p.id.value not in listed
        ]
        return [*self.pads, *held]

    def get_pad_shapes_as_polygons(
        self, pads: kbt.Pad | Sequence[kbt.Pad], layer: int
    ) -> PolygonWithHoles | list[PolygonWithHoles] | None:
        """A square around each pad on the layers its padstack lists, or
        its shape in `pad_shapes`, but none for the `shapeless`."""
        self.reads["get_pad_shapes_as_polygons"] += 1

        def shape(p: kbt.Pad) -> PolygonWithHoles | None:
            if layer not in p.padstack.layers or p.id.value in self.shapeless:
                return None
            custom = self.pad_shapes.get(p.id.value)
            if custom is not None:
                return custom
            x, y = p.position.x / NM_PER_MM, p.position.y / NM_PER_MM
            h = PAD_HALF_SIZE
            return kipy_rect(x - h, y - h, x + h, y + h)

        if isinstance(pads, kbt.Pad):
            return shape(pads)
        # KiCad silently leaves out pads it has no shape for.
        shapes = [shape(p) for p in pads[: -1 if self.drops_pads else None]]
        return [s for s in shapes if s is not None]

    def get_enabled_layers(self) -> list[BL.ValueType]:
        self.reads["get_enabled_layers"] += 1
        return self.enabled_layers

    def get_vias(self) -> list[kbt.Via]:
        self.reads["get_vias"] += 1
        return self.vias

    def get_tracks(self) -> list[kbt.Track | kbt.ArcTrack]:
        self.reads["get_tracks"] += 1
        return self.tracks

    def get_shapes(self) -> list[kbt.BoardShape]:
        self.reads["get_shapes"] += 1
        return self.shapes

    def get_text(self) -> list[kbt.BoardText | kbt.BoardTextBox]:
        self.reads["get_text"] += 1
        return self.texts

    def get_zones(self) -> list[kbt.Zone]:
        self.reads["get_zones"] += 1
        return self.zones

    def get_nets(self) -> list[kbt.Net]:
        """The nets of the board's tracks, vias, pads and copper zones."""
        self.reads["get_nets"] += 1
        names = {
            *(t.net.name for t in self.tracks),
            *(v.net.name for v in self.vias),
            *(p.net.name for p in self.pads),
            *(z.net.name for z in self.zones if z.net is not None),
        }
        return [kbt.Net(name=n) for n in sorted(names)]

    def get_netclass_for_nets(self, nets: Sequence[kbt.Net]) -> dict[str, NetClass]:
        self.reads["get_netclass_for_nets"] += 1
        default = self.default_netclass()
        return {n.name: self.netclasses.get(n.name, default) for n in nets}

    def default_netclass(self) -> NetClass:
        return netclass("Default", self.default_clearance)

    def get_project(self) -> FakeProject:
        self.reads["get_project"] += 1
        return FakeProject(
            [self.default_netclass(), *self.netclasses.values()],
            self.project_path,
            self.project_name,
        )


def layer_snapshot(
    board: FakeBoard, layer: str, replaced: Collection[str] = frozenset()
) -> LayerSnapshot:
    """`layer` of a board read for that layer alone, as a run on it reads it."""
    return BoardSnapshot.read(cast(kipy.board.Board, board), [layer]).slice(
        layer, replaced
    )


COMMIT_CALLS = ["begin_commit", "delete", "create", "push_commit", "select"]
"""`CommitBoard.calls` after a committed run."""


@dataclass
class CommitClient(FakeClient):
    """Answers the item commands commit.py sends directly, besides text shapes."""

    def send(self, command: Message, response_type: type[Message]) -> Message:
        board = self.board
        assert isinstance(board, CommitBoard)
        if isinstance(command, CreateItems):
            return board.answer_create(command)
        if isinstance(command, DeleteItems):
            return board.answer_delete(command)
        if isinstance(command, AddToSelection):
            return board.answer_select(command)
        if isinstance(command, UpdateItems):
            return board.answer_update(command)
        return super().send(command, response_type)


@dataclass
class CommitBoard(FakeBoard):
    """A FakeBoard that also records commits, deletions and creations.

    `calls` lists the commit lifecycle in order: begin_commit, delete,
    create, update, push_commit, select, drop_commit, and refill_zones,
    which kibends must never call. `short_create` answers CreateItems with
    one item fewer than sent, all reported as created. `refuse_create_nets`
    refuses only the tracks on those nets, `refuse_create_vias` only the
    vias.
    `unanswered_delete` leaves those ids out of the DeleteItems answer.

    Like KiCad, the CreateItems answer gives each created item sent without
    an id a new one, listed in `assigned_ids`; an item sent with an id keeps
    it, so a test sees whether kibends cleared it. The push deselects the
    deleted and updated items. AddToSelection, recorded in `calls` as select, raises
    `select_error` when it is set, and answers with an item kipy cannot
    unwrap, so reading the answer would fail.

    Like KiCad, UpdateItems replaces each footprint it is sent, by id, in
    `footprints` with the one sent, listed in `updated`, and answers with
    it; `refuse_update` refuses them all, and `answer_update_with` changes
    the footprint it answers with, as a KiCad that placed it otherwise.
    """

    calls: list[str] = field(default_factory=list[str])
    deleted: list[str] = field(default_factory=list[str])
    created: list[Wrapper] = field(default_factory=list[Wrapper])
    labels: list[str] = field(default_factory=list[str])
    refuse_create: bool = False
    refuse_create_nets: frozenset[str] = frozenset()
    short_create: bool = False
    refuse_create_vias: bool = False
    refuse_delete: frozenset[str] = frozenset()
    unanswered_delete: frozenset[str] = frozenset()
    push_error: BaseException | None = None
    assigned_ids: list[str] = field(default_factory=list[str])
    select_error: BaseException | None = None
    updated: list[FootprintProto] = field(default_factory=list[FootprintProto])
    refuse_update: bool = False
    answer_update_with: Callable[[FootprintProto], None] | None = None

    def __post_init__(self) -> None:
        self.client = CommitClient()
        super().__post_init__()

    def begin_commit(self) -> Commit:
        self.calls.append("begin_commit")
        return Commit(KIID(value="commit"))

    def push_commit(self, commit: Commit, message: str = "") -> None:
        self.calls.append("push_commit")
        self.labels.append(message)
        if self.push_error is not None:
            raise self.push_error
        # An updated footprint is a new item that replaces the old.
        replaced = {*self.deleted, *(f.id.value for f in self.updated)}
        self.selection = [
            i for i in self.selection if cast(kbt.BoardItem, i).id.value not in replaced
        ]

    def drop_commit(self, commit: Commit) -> None:
        self.calls.append("drop_commit")

    def refill_zones(self, block: bool = True) -> None:
        self.calls.append("refill_zones")

    def answer_create(self, command: CreateItems) -> CreateItemsResponse:
        self.calls.append("create")
        self.sizes.setdefault("create", []).append(len(command.items))
        response = CreateItemsResponse()
        answered = command.items[:-1] if self.short_create else command.items
        for packed in answered:
            item = kbt.unwrap(packed)
            refused = (
                self.refuse_create
                or (
                    isinstance(item, kbt.Track)
                    and item.net.name in self.refuse_create_nets
                )
                or (isinstance(item, kbt.Via) and self.refuse_create_vias)
            )
            result = response.created_items.add()
            result.status.code = (
                ItemStatusCode.ISC_INVALID_DATA if refused else ItemStatusCode.ISC_OK
            )
            if not refused:
                kiid = cast(kbt.BoardItem, item).id
                if not kiid.value:
                    kiid.value = f"new-{len(self.assigned_ids)}"
                    self.assigned_ids.append(kiid.value)
                self.created.append(item)
            result.item.CopyFrom(pack_any(item.proto))
        return response

    def answer_update(self, command: UpdateItems) -> UpdateItemsResponse:
        self.calls.append("update")
        response = UpdateItemsResponse()
        for packed in command.items:
            sent = FootprintProto()
            assert packed.Unpack(sent)
            result = response.updated_items.add()
            if self.refuse_update:
                result.status.code = ItemStatusCode.ISC_INVALID_DATA
                continue
            result.status.code = ItemStatusCode.ISC_OK
            self.updated.append(sent)
            self.footprints = [
                kbt.FootprintInstance(proto=sent) if f.id.value == sent.id.value else f
                for f in self.footprints
            ]
            answer = FootprintProto()
            answer.CopyFrom(sent)
            if self.answer_update_with is not None:
                self.answer_update_with(answer)
            result.item.CopyFrom(pack_any(answer))
        return response

    def answer_select(self, command: AddToSelection) -> SelectionResponse:
        self.calls.append("select")
        if self.select_error is not None:
            raise self.select_error
        created = {cast(kbt.BoardItem, i).id.value: i for i in self.created}
        created |= {f.id.value: f for f in self.footprints}
        self.selection += [created[i.value] for i in command.items]
        response = SelectionResponse()
        response.items.append(pack_any(KIID(value="not a board item")))
        return response

    def answer_delete(self, command: DeleteItems) -> DeleteItemsResponse:
        self.calls.append("delete")
        self.sizes.setdefault("delete", []).append(len(command.item_ids))
        response = DeleteItemsResponse()
        for kiid in command.item_ids:
            if kiid.value in self.unanswered_delete:
                continue
            refused = kiid.value in self.refuse_delete
            response.deleted_items.add(
                id=kiid,
                status=ItemDeletionStatus.IDS_IMMUTABLE
                if refused
                else ItemDeletionStatus.IDS_OK,
            )
            if not refused:
                self.deleted.append(kiid.value)
        return response


class FakeKiCad:
    def __init__(self, board: FakeBoard) -> None:
        self.board = board

    def get_board(self) -> FakeBoard:
        return self.board


class Box(NamedTuple):
    """A bounding box in mm, by its corner of least coordinates."""

    x: float
    y: float
    width: float
    height: float


@dataclass
class ViewClient(FakeClient):
    """Answers the bounding boxes and AddToSelection, sent directly."""

    def send(self, command: Message, response_type: type[Message]) -> Message:
        board = self.board
        assert isinstance(board, ViewBoard)
        if isinstance(command, GetBoundingBox):
            return board.answer_boxes(command)
        if isinstance(command, AddToSelection):
            return board.answer_add(command)
        return super().send(command, response_type)


@dataclass
class ViewBoard(FakeBoard):
    """A FakeBoard whose items are ids with bounding boxes, `boxes`, and
    which records in `calls`, in order, every request for a box ("boxes"),
    every change to the selection ("clear", "add") and, through
    `ViewKiCad`, every action by its name.

    It leaves ids it does not hold out of its answers, and answers
    AddToSelection with items kipy cannot unwrap, so reading them would
    fail. `errors` holds what a call raises instead of answering, `statuses`
    what an action answers instead of RAS_OK, both by the name in `calls`.
    """

    boxes: dict[str, Box] = field(default_factory=dict[str, Box])
    selected: list[str] = field(default_factory=list[str])
    unselectable: set[str] = field(default_factory=set[str])
    calls: list[str] = field(default_factory=list[str])
    errors: dict[str, Exception] = field(default_factory=dict[str, Exception])
    statuses: dict[str, RunActionStatus.ValueType] = field(
        default_factory=dict[str, RunActionStatus.ValueType]
    )

    def __post_init__(self) -> None:
        self.client = ViewClient()
        super().__post_init__()

    def record(self, call: str) -> None:
        self.calls.append(call)
        if (error := self.errors.get(call)) is not None:
            raise error

    def clear_selection(self) -> None:
        self.record("clear")
        self.selected.clear()

    def answer_boxes(self, command: GetBoundingBox) -> GetBoundingBoxResponse:
        assert command.header.document == self.document
        assert command.mode == BoundingBoxMode.BBM_ITEM_ONLY
        self.record("boxes")
        response = GetBoundingBoxResponse()
        for kiid in command.items:
            if (box := self.boxes.get(kiid.value)) is None:
                continue
            response.items.append(kiid)
            answer = response.boxes.add()
            answer.position.x_nm = round(box.x * NM_PER_MM)
            answer.position.y_nm = round(box.y * NM_PER_MM)
            answer.size.x_nm = round(box.width * NM_PER_MM)
            answer.size.y_nm = round(box.height * NM_PER_MM)
        return response

    def answer_add(self, command: AddToSelection) -> SelectionResponse:
        assert command.header.document == self.document
        self.record("add")
        self.selected += [
            i.value
            for i in command.items
            if i.value in self.boxes and i.value not in self.unselectable
        ]
        response = SelectionResponse()
        response.items.extend(pack_any(KIID(value=i)) for i in self.selected)
        return response


class ViewKiCad(FakeKiCad):
    """KiCad showing a `ViewBoard`, whose `calls` its actions join."""

    def __init__(self, board: ViewBoard) -> None:
        super().__init__(board)
        self._view = board

    def run_action(self, action: str) -> RunActionResponse:
        self._view.record(action)
        return RunActionResponse(
            status=self._view.statuses.get(action, RunActionStatus.RAS_OK)
        )


def via_ids(field: ObstacleField | None) -> set[str]:
    """The vias whose rings `field` holds."""
    assert isinstance(field, Obstacles)
    return {
        o.description.removeprefix("via ")
        for o in field.items
        if o.description.startswith("via ")
    }


RETURN_SIGNAL_VIA = (5.0, 0.0)
"""Where `return_via_board`'s SIG via sits: on the straight line between its
route's ends."""
RETURN_VIAS_APART = 0.8
"""The centre distance `return_via_board`'s two vias keep: their 0.6 mm
rings and the 0.2 mm clearance, mm."""


def return_via_board(ground: tuple[float, float], *, stitching: bool) -> CommitBoard:
    """A SIG route from (0, 0) to (10, 0), kinked on F.Cu and on B.Cu,
    through the selected SIG via at `RETURN_SIGNAL_VIA`, and a GND via at
    `ground`: unselected, or a selected stitching via in a GND plane on the
    inner layers."""
    route = [
        kipy_track("a", "SIG", (0, 0), (2.5, -1.0)),
        kipy_track("b", "SIG", (2.5, -1.0), RETURN_SIGNAL_VIA),
        kipy_track("c", "SIG", RETURN_SIGNAL_VIA, (7.5, 1.0), layer=BL.BL_B_Cu),
        kipy_track("d", "SIG", (7.5, 1.0), (10, 0), layer=BL.BL_B_Cu),
    ]
    signal = kipy_via("v", "SIG", *RETURN_SIGNAL_VIA)
    return_via = kipy_via("g", "GND", *ground)
    plane = kipy_copper_zone(
        "plane", "GND", kipy_rect(-2, -6, 12, 6), [BL.BL_In1_Cu, BL.BL_In2_Cu]
    )
    return CommitBoard(
        selection=[*route, signal, *([return_via] if stitching else [])],
        tracks=list(route),
        vias=[signal, return_via],
        zones=[plane] if stitching else [],
        enabled_layers=[BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_In2_Cu, BL.BL_B_Cu],
    )


HOP_WIDTH = 0.25
"""A `hop`'s track width by default, mm."""
HOP_JOIN = 5.0
"""How far each of a `hop`'s A tracks runs from its via, mm."""


@dataclass
class Hop:
    """A net that leaves layer `to` at via `.v1`, runs on `layer` through
    the path tracks `.p0`, `.p1`, ... and comes back to `to` at via `.v2`,
    each via joined by an A track `.a1` or `.a2` that runs on straight
    ahead."""

    tracks: list[kbt.Track | kbt.ArcTrack] = field(
        default_factory=list[kbt.Track | kbt.ArcTrack]
    )
    vias: list[kbt.Via] = field(default_factory=list[kbt.Via])


def hop(
    name: str,
    points: Sequence[Point2],
    net: str = "SIG",
    *,
    layer: BL.ValueType = BL.BL_B_Cu,
    to: BL.ValueType = BL.BL_F_Cu,
    widths: Sequence[float] = (HOP_WIDTH,),
    join_width: float = HOP_WIDTH,
    diameter: float = 0.6,
) -> Hop:
    """A hop on `points`, the first and the last the vias' centres."""

    def ahead(a: Point2, b: Point2) -> Point2:
        d = math.dist(a, b)
        step = HOP_JOIN / d
        return b[0] + (b[0] - a[0]) * step, b[1] + (b[1] - a[1]) * step

    first, last = points[0], points[-1]
    path: list[kbt.Track | kbt.ArcTrack] = [
        kipy_track(f"{name}.p{k}", net, a, b, widths[k % len(widths)], layer)
        for k, (a, b) in enumerate(pairwise(points))
    ]
    joins: list[kbt.Track | kbt.ArcTrack] = [
        kipy_track(f"{name}.a1", net, ahead(points[1], first), first, join_width, to),
        kipy_track(f"{name}.a2", net, last, ahead(points[-2], last), join_width, to),
    ]
    vias = [
        kipy_via(f"{name}.v1", net, *first, diameter),
        kipy_via(f"{name}.v2", net, *last, diameter),
    ]
    return Hop([*joins, *path], vias)


def in_a_row(*xs: float, y: float = 5.0) -> Hop:
    """A route of SIG along `y` that changes layer at each of `xs`, through
    the vias `v0`, `v1`, ...: in on F.Cu, then the paths `p0`, `p1`, ...
    on B.Cu, F.Cu, B.Cu, ... between them, and out on the other layer, each
    of `in` and `out` `HOP_JOIN` long."""
    points = [(x, y) for x in xs]
    layers = [BL.BL_B_Cu if k % 2 == 0 else BL.BL_F_Cu for k in range(len(xs))]
    tracks: list[kbt.Track | kbt.ArcTrack] = [
        kipy_track(f"p{k}", "SIG", a, b, layer=layers[k])
        for k, (a, b) in enumerate(pairwise(points))
    ]
    tracks += [
        kipy_track("in", "SIG", (xs[0] - HOP_JOIN, y), points[0]),
        kipy_track("out", "SIG", points[-1], (xs[-1] + HOP_JOIN, y), layer=layers[-1]),
    ]
    return Hop(tracks, [kipy_via(f"v{k}", "SIG", *p) for k, p in enumerate(points)])


NEUTRAL_TOLERANCE = 1e-12
"""How near `neutral_distance` brackets the distance, mm."""


def neutral_distance(params: EnergyParams, apart: float) -> float:
    """The centre distance at which a ground via and a regular one that
    keep `apart` stop pushing or pulling each other: where the slopes of
    their obstacle term and attraction cancel."""
    obstacle = obstacle_integrand(params)
    attraction = attraction_integrand(params)

    def slope(r: float) -> float:
        push = obstacle(np.array([r - apart]))[1]
        pull = attraction(np.array([r]), np.array([apart]))[1]
        return float(push[0] + pull[0])

    low, high = apart, apart + params.falloff_range
    rising = slope(high) > slope(low)
    while high - low > NEUTRAL_TOLERANCE:
        middle = (low + high) / 2
        if (slope(middle) > 0) == rising:
            high = middle
        else:
            low = middle
    return (low + high) / 2


JUDGED_NEAR = 1.0
"""mm: the obstacles nearer a point than this are those whose clearance it
lies in, not the next track over."""


class StaticDistances(NamedTuple):
    """(point, obstacle) pairs, by point then obstacle, and each point's
    exact signed distance to its obstacle."""

    point: IntArray
    obstacle: IntArray
    distance: FloatArray


def static_distances(
    field: Obstacles, points: FloatArray, below: float
) -> StaticDistances:
    """Each point's exact distance to each obstacle of `field` nearer than
    `below`, as a clearance check judges it (`StaticEdges.distances`)."""
    return StaticDistances(*field.static_edges.distances(points, below))


def judged_obstacles(field: Obstacles, at: FloatArray) -> int:
    """How many obstacles a clearance check judges the single point `at`
    against within JUDGED_NEAR."""
    return len(static_distances(field, at, JUDGED_NEAR).obstacle)
