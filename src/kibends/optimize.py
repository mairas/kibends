"""The optimizer: every chain, coupled section, moving via and moving
footprint of a run as one L-BFGS problem.

The run loop is Rust's (`kibends._core.advance`, `kibends._core.ProblemState`;
the design is in `kibends_core::optimize` and its modules `state`, `checks`
and `layout`). This module sets a run up: it gathers the members into the
run's problem (`_problem_of`), reads its members and vias once into its Rust
state (`_Problem`), and between the Rust calls asks `to_hold`, builds the
problem again when it holds sections and logs what the run reports.
Each burst runs through `bursts.run_burst`, its evaluations in Rust.

What does not depend on a problem lives beside it: `members` (the members
as the energy takes them), `polylines` (statistics) and `results` (what a
run returns).

Unless the settings ask for equal weights, the problem weighs each member
and moving via by width (`OptimizerSettings.weight_by_width`,
`kibends_core::optimize::problem::Problem::weigh_by_width`): each via by
the members whose ends it carries, which `_Problem` hands the Rust problem.
Every free point where widths meet then moves toward the wide side.

A moving footprint is a rigid body (`BodyInput`): each ring of its copper
outlines, pads, copper shapes and copper text, is a rigid member of no
width (`members.RigidOutline`), subdivided to the final spacing once at
setup and never laid out again, and its pose, a translation and a rotation,
carries those rings and the chain ends on its pads' connection points
(`kibends_core::optimize::layout`). Its outlines keep their clearance
from every other net's copper as the chains do: through each outline's
static field (`obstacles.build_rigid_obstacles`) and through what the
members and moving vias see of each other, and no burst ends with copper
of another net, a moving via's centre or a hole wholly inside an outline
that did not start there (`kibends_core::optimize::outlines`), since a
ring of no width sees only copper near its edge. What only stops an
outline (`Outline.stops`) holds each of its vertices as a moving via's
stops hold its centre: the zones of its net that connect it keep each
vertex inside them, or no further outside than it started, while the
outline keeps its own clearance, not theirs. Unless Allow via in pad
(`optimize_chains`), a pad and a via of its net, standing still
(`Outline.own_net`) or moving, never newly overlap, judged as a moving via
and a pad standing still are, by area and pad by pad: a via whose ring
starts in a pad's copper may leave it and goes no deeper into it, and
enters no other pad of its net. The clearance hinge a moving via's stops
take holds each pair apart, its wall at touching, so that a body pulled
onto a via of its net slides or rotates along it, a moving via steps aside,
and a pair that starts overlapping is pushed apart
(`kibends_core::optimize::outlines`). A copper shape or text of a via's
net may lie over it, beside a pad of the net or not, as standing still it
may. Each body's result is its pose as a
rigid motion of the board frame, fitted from its drawn to its final
outlines (`results.BodyResult`). Of footprint copper only plated
through-hole pads take attraction, which pulls between vias and such
pads, moving or not (`via_pairs`).

Each hole a body carries is an outline of it too, its wall on each copper
layer (`wall_outline`, `members.Wall`): a ring of no width around the
hole, the hole as a capsule, round or slotted, drawn just outside it, so
that what keeps clear of the ring keeps clear of the hole. It keeps a
via's hole's rules alone, the hole clearance from copper of every net but
of its own where it is plated, and hole-to-hole from every other hole,
counted on the first copper layer alone: the holes standing still are in
its field there, a plated one of its net only stopping it, the other
walls see it there, those of its net too, and a moving via sees each hole
once, on the first layer of it the via reaches, a plated one of its net
only stopping it (`via_moves.MovingVias.stops`). The checks judge a wall
as any outline, what lies wholly inside the hole included.

A body's courtyard on each side is an outline of it too
(`courtyard_outline`), on its courtyard layer, which holds no copper and
which no via reaches, of a net of its footprint's own: so it sees the
other bodies' courtyards there and, through its static field, those of
the footprints standing still, kept COURTYARD_GAP apart by the same
repulsion, checks and containment as copper outlines, and nothing else,
its repulsion at the run's weight but over COURTYARD_RANGE beyond the
gap in place of the run's range (`Outline.falloff_range`).

Each of a body's pads is an outline of it on its copper layer's pad layer
too (`pad_outline`, `snapshot.pad_layer`), which holds no other copper and
which no via reaches, of a net of its footprint's own: so it sees the other
bodies' pads on that copper layer and, through its static field, those of
the footprints standing still, whatever their nets, kept the larger of the
two pads' clearances apart, as courtyards are kept their gap, its
repulsion falling off over COURTYARD_RANGE too. Its copper outline on the
copper layer is unchanged, so its own net's tracks, vias and zones still
reach it.

Nothing in the energy keeps a chain's ends apart, so moving vias and
bodies may shrink a chain whose ends they carry to nothing, as a fan-out
whose via reaches its pad's anchor; two bodies' pads keep their clearance
on their pad layers, so a chain between them does not. The result then
moves one of its carriers, a via or a body's translation, by less than
twice MIN_TRACK_LENGTH, so that the chain commits as a track
(`_Problem.carrier_shift`).
"""

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple, cast

import numpy as np
import shapely
from loguru import logger
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from kibends import _core
from kibends.bursts import (
    DEFAULT_SETTINGS,
    FALLBACK_WARNING,
    INSIDE_TOLERANCE,
    Burst,
    OptimizerSettings,
    ScaledObjective,
    run_burst,
)
from kibends.chain import NM_PER_MM, Point2
from kibends.energy import (
    BoolArray,
    EnergyParams,
    FloatArray,
    ObstacleField,
    obstacle_reach,
)
from kibends.inside import (
    NO_CHORDS,
    START_TOLERANCE,
    ArcChords,
    InsideClearanceError,
    Rules,
    Violation,
    violations,
)
from kibends.members import (
    Member,
    RigidOutline,
    Wall,
    body_of,
    core_members,
    positions_array,
)
from kibends.neighbours import ChainInput
from kibends.obstacles import (
    COURTYARD_GAP,
    COURTYARD_RANGE,
    HOLE_CLEARANCE,
    HOLE_TO_HOLE,
    ChainCentreline,
    containment,
    core_field,
    courtyard_net,
    pad_net,
)
from kibends.pair_blocks import Hold, PairBlock, PairInput, pair_block
from kibends.pairs import complementary_net
from kibends.polylines import measure
from kibends.results import (
    BodyResult,
    ChainResult,
    OptimizeResult,
    PairResult,
    RunResult,
    Termination,
    ViaResult,
)
from kibends.seen import Seen, ViaSight
from kibends.snapshot import Courtyard, Pad, PadKind, ViaZone, pad_copper, pad_layer
from kibends.via_moves import FreeDistances, MovingVias
from kibends.via_pairs import ViaPairs
from kibends.vias import ChainEnd, StaticPad, StaticVia, ViaInput

MAX_ABNORMAL_BURSTS = _core.MAX_ABNORMAL_BURSTS
"""After this many abnormal L-BFGS ends in a row a problem counts as
settled and keeps what its bursts reached."""
LEVEL_WINDOW = _core.LEVEL_WINDOW
"""The bursts `LEVEL_GAIN` looks back over: a level's last ones, or all of
them while it has run fewer. Before a level has run this many, only a burst
L-BFGS ended by its own convergence, with nothing moved back, settles it by
levelling off or stalling."""
LEVEL_GAIN = _core.LEVEL_GAIN
"""The share of the run's energy decrease below which the bursts
`LEVEL_WINDOW` names count as levelled off."""


MIN_TRACK_LENGTH = math.sqrt(2) / NM_PER_MM
"""The shortest chain a moving via or body leaves, mm: its ends, each rounded to
KiCad's 1 nm grid, stay apart. KiCad takes a track whose ends coincide for
null and deletes it in its track cleanup, and its footprint drag, carrying
the track ends on a pad's anchor, would leave a via with no track to it
behind."""


# A run logs its progress at INFO at most this often, seconds, and not at all
# if it ends sooner; DEBUG gets every outer iteration.
PROGRESS_INTERVAL = 5.0


@dataclass(frozen=True)
class Progress:
    """Where a run stands after an outer iteration, or at iteration 0 where
    it starts."""

    elapsed: float
    """Seconds by the run's clock since it started."""
    iteration: int
    energy: float
    """The problem's energy."""
    length: float
    """The selected tracks' summed length at their current shapes, before
    simplification, mm."""
    level: int
    """The level of the schedule the run stands at, counted from 0."""
    levels: int
    """The schedule's levels: its coarse spacings, then the final one."""


def optimize(
    polyline: FloatArray,
    fixed: BoolArray,
    field: ObstacleField,
    params: EnergyParams,
    settings: OptimizerSettings = DEFAULT_SETTINGS,
) -> OptimizeResult:
    """Minimise the chain's energy with its fixed vertices held in place."""
    alone = ChainInput(
        ChainCentreline("chain", "", 0.0, 0.0, polyline), "", fixed, field
    )
    # A chain of no net has no diff pair.
    run = optimize_chains([alone], params, settings, pair_gaps={})
    (chain,) = run.chains
    after = (
        chain.before
        if run.termination is Termination.NOTHING_TO_DO
        else measure(chain.polyline, settings.spacing)
    )
    return OptimizeResult(
        polyline=chain.polyline,
        fixed=chain.fixed,
        termination=run.termination,
        iterations=run.iterations,
        rejected_edges=chain.rejected_edges,
        abnormal_bursts=sum(n for _, n in run.abnormal),
        before=chain.before,
        after=after,
    )


def stalled(
    lowest_energies: Sequence[float],
    lengths: Sequence[float],
    settings: OptimizerSettings,
    members: int,
    vias: int = 0,
) -> bool:
    """Whether a problem of `members` moving members and `vias` moving vias,
    each of weight 1, has stalled: over `stall_window` bursts its lowest
    energy fell by no more than `stall_tolerance` for each member and via,
    and its tracks' summed `lengths` by no more than one tolerance
    (`kibends_core::optimize::stalled`)."""
    return _core.stalled(
        list(lowest_energies),
        list(lengths),
        settings.stall_window,
        settings.stall_tolerance,
        float(members + vias),
    )


@dataclass(frozen=True)
class Outline:
    """Copper of a footprint on one layer that its body carries: a pad's,
    a copper shape's or a copper text's polygons, as KiCad gives them, in
    the board frame, its courtyard on its courtyard layer
    (`courtyard_outline`), or a pad on its pad layer (`pad_outline`). Each
    ring of each polygon, outer and interior,
    is a rigid member of the run (`members.RigidOutline`)."""

    description: str
    net: str
    """A text's is its own (`snapshot.text_net`)."""
    layer: str
    geometry: BaseGeometry
    """A polygon or several."""
    clearance: float
    """Its netclass clearance, or its pad's own where `own_clearance`."""
    field: ObstacleField
    """Its static field (`obstacles.build_rigid_obstacles`), without the
    copper of any moving body."""
    own_clearance: bool = False
    """Whether `clearance` is its pad's own override, which replaces its
    diff pair's gap as it replaces its netclass clearance, as in KiCad's
    DRC."""
    zones: tuple[ViaZone, ...] = ()
    """The zones of its net that connect it on its layer, which hold each
    of its vertices as they hold a moving via's centre, taken together
    (`obstacles.containment`): a vertex may start outside them, but no
    burst takes it newly or further outside. Their clearance is not its
    to keep: the refill connects copper it reaches only in part, and
    KiCad's DRC reports a connection the fill starves."""
    own_net: ObstacleField | None = None
    """The rings of its net's vias standing still, as
    `obstacles.build_rigid_stops` gives them, which a pad's outline may not
    newly cover, nor cover deeper, a stop hinge holding it apart, the run
    dropping them with Allow via in pad
    (`optimize_chains`)."""
    pad: bool = False
    """Whether it is a pad's, which alone a via of its net may not overlap,
    each pad judged apart, as a pad standing still alone stops a moving via
    of its net (`obstacles.own_net_stops`); a copper shape or text it may,
    though a pad of its net lies on its body and layer."""
    falloff_range: float | None = None
    """The range its repulsion falls off over, mm, against its field and
    the other members alike, at the run's weight; None for the run's
    (`EnergyParams.falloff_range`). A courtyard's, and a pad's on its pad
    layer, is COURTYARD_RANGE."""
    wall: Wall | None = None
    """For the wall of a hole (`wall_outline`), its rule; None for copper
    or a courtyard."""

    @property
    def stops(self) -> ObstacleField | None:
        """What only stops it, without repelling it: the outside of where
        its `zones` connect it on its layer, or a wall's stops."""
        if self.wall is not None:
            return self.wall.stops
        return containment(self.zones, self.layer)

    @property
    def rings(self) -> list[FloatArray]:
        """Each ring of each of its polygons, closed, outer ring first, it
        counterclockwise and its interior rings clockwise, so that the
        rings wind around their copper once and around a hole not at all
        (`kibends_core::optimize::outlines`)."""
        parts = shapely.get_parts(np.array([self.geometry], dtype=object))
        polygons = [
            orient(p) for p in parts if isinstance(p, Polygon) and not p.is_empty
        ]
        return [
            np.asarray(ring.coords, dtype=float)
            for polygon in polygons
            for ring in (polygon.exterior, *polygon.interiors)
        ]


def courtyard_outline(courtyard: Courtyard, field: ObstacleField) -> Outline:
    """`courtyard` as an outline its body carries on its layer, of its
    footprint's own net (`obstacles.courtyard_net`), so that it sees every
    other footprint's courtyard there and no copper, kept COURTYARD_GAP
    from them and pushing them only within COURTYARD_RANGE beyond it, in
    `field`, the courtyards standing still there
    (`obstacles.build_courtyard_obstacles`)."""
    return Outline(
        courtyard.description,
        courtyard_net(courtyard.footprint),
        courtyard.layer,
        courtyard.outline,
        COURTYARD_GAP,
        field,
        falloff_range=COURTYARD_RANGE,
    )


def pad_outline(
    pad: Pad, footprint: str, layer: str, clearance: float, field: ObstacleField
) -> Outline:
    """`pad` of the footprint of id `footprint`, its copper on copper
    `layer` (`snapshot.pad_copper`), as an outline its body carries on that
    layer's pad layer (`snapshot.pad_layer`), of its footprint's own net
    there (`obstacles.pad_net`), so that it sees every other footprint's
    pads on `layer`, whatever their nets, and no other copper, keeping
    `clearance`, its own, the larger of the two pads' from each, and
    pushing them only within COURTYARD_RANGE beyond it, in `field`, the
    pads there of the footprints standing still
    (`obstacles.build_pad_obstacles`)."""
    return Outline(
        f"pad {pad.name}",
        pad_net(footprint),
        pad_layer(layer),
        pad_copper(pad).shape,
        clearance,
        field,
        falloff_range=COURTYARD_RANGE,
    )


HOLE_ERROR = 0.005
"""How far outside its hole, at most, a wall's ring is drawn, mm: the
5 µm KiCad draws round shapes as polygons within. The ring's edges touch
the hole, so it keeps clear by that much more than the rules ask at
most."""


def wall_geometry(ends: tuple[Point2, Point2], drill: float) -> BaseGeometry:
    """The polygon a wall rings: the capsule `drill` wide around the
    segment between `ends` (`snapshot.Pad.hole_ends`), a disc for a round
    drill, drawn with each edge touching it from outside, no point further
    than HOLE_ERROR from it."""
    radius = drill / 2
    step = math.acos(radius / (radius + HOLE_ERROR))
    quad_segs = max(1, math.ceil(math.pi / (4 * step)))
    outer = radius / math.cos(math.pi / (4 * quad_segs))
    a, b = ends
    core = Point(a) if a == b else LineString([a, b])
    return core.buffer(outer, quad_segs=quad_segs)


def wall_outline(
    pad: Pad,
    net: str,
    layer: str,
    field: ObstacleField,
    *,
    hole_clearance: float,
    hole_to_hole: float | None,
    stops: ObstacleField | None = None,
    pair: StaticPad | None = None,
) -> Outline:
    """The wall of `pad`'s hole on `layer` as an outline its body carries,
    of `net`, its pad's for a plated hole, else its own
    (`obstacles.hole_net`), in `field`
    (`obstacles.build_wall_obstacles`): keeping `hole_clearance` from
    copper, and `hole_to_hole` from the other holes where given, on the one
    layer that counts them, stopped there by `stops`
    (`obstacles.build_wall_stops`) and carrying `pair`, the pad as the
    pairwise via term takes it, where it takes part (`members.Wall.pair`)."""
    ends = pad.hole_ends
    return Outline(
        f"hole of pad {pad.name}",
        net,
        layer,
        wall_geometry(ends, pad.drill),
        hole_clearance,
        field,
        wall=Wall(
            pad.kind is not PadKind.NPTH, ends, pad.drill, hole_to_hole, stops, pair
        ),
    )


@dataclass(frozen=True)
class BodyInput:
    """A footprint that moves as one rigid body: its copper `outlines` and
    the chain ends on its pads' connection points, which it carries,
    keeping their offset in its frame. Raises ValueError for a body with
    no copper outline, which has no pose to fit."""

    description: str
    outlines: tuple[Outline, ...]
    ends: tuple[ChainEnd, ...] = ()
    """Pinned ends of the chains given to `optimize_chains`."""
    rotates: bool = True
    """Whether it rotates; one that does not only translates."""
    id: str | None = None
    """Its footprint's KiCad id, by which a refusal names it
    (`inside.Violation`); None for none."""

    def __post_init__(self) -> None:
        if not any(outline.rings for outline in self.outlines):
            raise ValueError(f"{self.description} has no copper outline to carry")


def _subdivided(ring: FloatArray, spacing: float) -> FloatArray:
    """`ring` with each edge split evenly into edges no longer than
    `spacing`, its own vertices kept exactly."""
    a, b = ring[:-1], ring[1:]
    pieces = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / spacing).astype(int), 1)
    counts: list[int] = pieces.tolist()
    points: list[FloatArray] = [
        a[k] + (b[k] - a[k]) * (np.arange(n, dtype=float)[:, None] / n)
        for k, n in enumerate(counts)
    ]
    return np.vstack([*points, ring[-1:]])


def rigid_outlines(
    bodies: Sequence[BodyInput],
    spacing: float,
    pair_gaps: Mapping[str, float],
    allow_via_in_pad: bool,
) -> list[RigidOutline]:
    """Each ring of each body's outlines as a rigid member, subdivided to
    the final `spacing`, keeping the gap `pair_gaps` gives its net from the
    other net of its diff pair, but where its pad's own clearance replaces
    it, and a pad's stopped by its net's vias standing still unless
    `allow_via_in_pad`. A pad's rings share their pad's number, its
    outline's place among the bodies' outlines, and a hole's walls their
    hole's, by its body and ends in the order first met."""
    rigid: list[RigidOutline] = []
    holes: dict[tuple[int, tuple[Point2, Point2]], int] = {}
    numbered = (
        (b, outline) for b, body in enumerate(bodies) for outline in body.outlines
    )
    for n, (b, outline) in enumerate(numbered):
        body_id = bodies[b].id
        ids = () if body_id is None else (body_id,)
        wall = outline.wall
        hole = None if wall is None else holes.setdefault((b, wall.ends), len(holes))
        stops = outline.stops
        own_net = outline.own_net if outline.pad and not allow_via_in_pad else None
        pad = n if outline.pad else None
        other = complementary_net(outline.net)
        gap = pair_gaps.get(outline.net)
        pair = (
            None
            if outline.own_clearance or wall is not None or other is None or gap is None
            else (other, gap)
        )
        for ring in outline.rings:
            points = _subdivided(ring, spacing)
            rigid.append(
                RigidOutline(
                    ChainCentreline(
                        outline.description,
                        outline.net,
                        0.0,
                        outline.clearance,
                        points,
                        ids=ids,
                    ),
                    outline.layer,
                    np.ones(len(points), dtype=bool),
                    outline.field,
                    body=b,
                    pair=pair,
                    copper=outline.geometry,
                    stops=stops,
                    own_net=own_net,
                    pad=pad,
                    falloff_range=outline.falloff_range,
                    wall=wall,
                    hole=hole,
                )
            )
    return rigid


def _check_carried(
    chains: Sequence[ChainInput],
    vias: Sequence[ViaInput],
    moving_vias: MovingVias,
    bodies: Sequence[BodyInput],
) -> None:
    """Raises ValueError for a chain end a body carries that is not a
    pinned end of one of `chains`, that is an end of a held chain, or that
    a moving via or another body carries too: one end moves with one
    carrier, a loose one moves with its junction, and a held chain, a
    selected group's tracks, stays as drawn."""
    carriers: dict[tuple[int, int], str] = {
        (end.chain, end.index): f"via {vias[v].via.id}"
        for v, ends in enumerate(moving_vias.ends)
        for end in ends
    }
    for body in bodies:
        for carried in body.ends:
            i, end = carried.chain, -1 if carried.last else 0
            if not 0 <= i < len(chains):
                raise ValueError(f"{body.description} carries an end of no chain {i}")
            name = chains[i].centreline.description
            if not chains[i].fixed[end]:
                raise ValueError(
                    f"{body.description} carries a loose end of {name}; "
                    "a body carries pinned ends only"
                )
            if chains[i].held:
                raise ValueError(
                    f"{body.description} carries an end of {name}, which is held; "
                    "a body carries no end of a held chain"
                )
            other = carriers.get((i, end))
            if other is not None:
                raise ValueError(
                    f"an end of {name} is carried by both {other} and "
                    f"{body.description}"
                )
            carriers[(i, end)] = body.description


def _pose(drawn: FloatArray, final: FloatArray, rotates: bool) -> BodyResult:
    """The rigid motion p ↦ R(angle) p + t of the board frame that takes
    the `drawn` points nearest to the `final` ones, by least squares,
    rotating only where it `rotates`. Points that did not move give exactly
    the identity, and a held rotation exactly no angle."""
    drawn_centre = drawn.mean(axis=0)
    final_centre = final.mean(axis=0)
    angle = 0.0
    if rotates:
        a = drawn - drawn_centre
        b = final - final_centre
        cross = float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
        dot = float(np.sum(a * b))
        angle = math.atan2(cross, dot)
    c, s = math.cos(angle), math.sin(angle)
    x, y = float(drawn_centre[0]), float(drawn_centre[1])
    return BodyResult(
        angle,
        (
            float(final_centre[0]) - (c * x - s * y),
            float(final_centre[1]) - (s * x + c * y),
        ),
    )


class _SetUp(NamedTuple):
    """What a problem is built of besides its chains."""

    blocks: list[PairBlock]
    rigid: list[RigidOutline]
    vias: MovingVias


def _set_up(
    chains: Sequence[ChainInput],
    settings: OptimizerSettings,
    vias: Sequence[ViaInput],
    pairs: Sequence[PairInput],
    bodies: Sequence[BodyInput],
    *,
    hole_clearance: float,
    hole_to_hole: float,
    pair_gaps: Mapping[str, float],
    allow_via_in_pad: bool,
) -> _SetUp:
    """The sections, the bodies' rigid outlines and the moving vias of a
    problem of `chains`, checked as `optimize_chains` checks its inputs."""
    junctions(chains)
    blocks = [pair_block(pair, settings.spacing) for pair in pairs]
    rigid = rigid_outlines(bodies, settings.spacing, pair_gaps, allow_via_in_pad)
    everything = [*chains, *(block.chain for block in blocks), *rigid]
    moving_vias = MovingVias(
        everything, vias, hole_clearance, hole_to_hole, pair_gaps=pair_gaps
    )
    _check_carried(chains, vias, moving_vias, bodies)
    return _SetUp(blocks, rigid, moving_vias)


def start_violations(
    chains: Sequence[ChainInput],
    params: EnergyParams,
    settings: OptimizerSettings = DEFAULT_SETTINGS,
    vias: Sequence[ViaInput] = (),
    *,
    hole_clearance: float = HOLE_CLEARANCE,
    hole_to_hole: float = HOLE_TO_HOLE,
    pair_gaps: Mapping[str, float],
    pairs: Sequence[PairInput] = (),
    bodies: Sequence[BodyInput] = (),
    allow_via_in_pad: bool = False,
    static_vias: Sequence[StaticVia] = (),
    static_pads: Sequence[StaticPad] = (),
    arc_chords: ArcChords = NO_CHORDS,
) -> list[Violation]:
    """The places `optimize_chains`, given the same inputs, would refuse to
    start from (`inside.InsideClearanceError`), each with the bodies whose
    copper it involves (`inside.Violation.bodies`), without optimizing;
    none for a problem that does not move."""
    blocks, rigid, moving_vias = _set_up(
        chains,
        settings,
        vias,
        pairs,
        bodies,
        hole_clearance=hole_clearance,
        hole_to_hole=hole_to_hole,
        pair_gaps=pair_gaps,
        allow_via_in_pad=allow_via_in_pad,
    )
    if not _layers(moving_vias):
        return []
    problem = _problem_of(
        chains,
        blocks,
        moving_vias,
        params,
        settings,
        static_vias,
        static_pads,
        rigid=rigid,
        bodies=bodies,
        allow_via_in_pad=allow_via_in_pad,
    )
    return problem.start_violations(arc_chords) if problem.moving else []


class StoppedInSetupError(Exception):
    """`stop` answered true while the optimizer set its problem up:
    nothing optimized."""


End = tuple[int, int]
"""A chain end: the chain's index and 0 or -1."""


def optimize_chains(
    chains: Sequence[ChainInput],
    params: EnergyParams,
    settings: OptimizerSettings = DEFAULT_SETTINGS,
    vias: Sequence[ViaInput] = (),
    *,
    hole_clearance: float = HOLE_CLEARANCE,
    hole_to_hole: float = HOLE_TO_HOLE,
    pair_gaps: Mapping[str, float],
    pairs: Sequence[PairInput] = (),
    bodies: Sequence[BodyInput] = (),
    allow_via_in_pad: bool = False,
    clock: Callable[[], float] = time.monotonic,
    started: float | None = None,
    static_vias: Sequence[StaticVia] = (),
    static_pads: Sequence[StaticPad] = (),
    to_hold: Callable[[Sequence[PairResult]], Sequence[int]] | None = None,
    stop: Callable[[], bool] | None = None,
    skip: Callable[[int], bool] | None = None,
    on_progress: Callable[[Progress], None] | None = None,
    arc_chords: ArcChords = NO_CHORDS,
) -> RunResult:
    """Minimise the chains', sections', vias' and bodies' summed energy
    jointly, as one problem on every layer they are on.

    Takes chains whose ends are fixed or loose where they meet at junctions
    (`junctions`), coupled sections of pairs (`pairs`), moving `vias` and
    moving footprints (`bodies`), and returns each chain's, section's and
    via's best state and each body's pose; a junction's ends come back at
    one point, loose. Raises ValueError for a body that carries an end
    that is not a pinned chain end, an end of a held chain, or one a via
    or another body carries (`_check_carried`). A via keeps `hole_clearance` and
    `hole_to_hole` where holes are involved, and keeps `pair_gaps`, by net,
    from the other net of its diff pair. `static_vias` are the board's
    vias that are none of `vias`; the problem keeps those its moving vias
    share a layer with. `static_pads` are the plated through-hole pads the
    pairwise term takes, which every moving via shares a layer with. Unless
    `allow_via_in_pad`, a body's pad and a via of its net never newly
    overlap, a moving one on a layer it reaches or one standing still
    (`Outline.own_net`): as a via and a static pad of its net, they may
    touch, and copper that starts overlapping goes no deeper and is pushed
    apart, each pad judged apart and held by a stop hinge.

    `stop` is asked in setup after building the problem and after checking
    where the copper starts, and raises `StoppedInSetupError` if it answers
    true there, since setup runs no burst whose state could be kept. The
    build is not stopped within.

    Before any burst it raises `inside.InsideClearanceError` naming each
    place where the copper of a problem that moves starts inside a
    clearance, allowing copper on a selected arc's concave side the arc's
    offset from its chords (`arc_chords`, `inside`): a burst keeps the
    clearance its start keeps, and the run is to end clean.

    The problem runs through `settings`' schedule: its chains at each of
    `coarse_spacings` in turn, then at the final spacing, a level handing
    over when the problem settles at it (`kibends_core::optimize::state`).
    It keeps its best state, replaced only after a
    burst that does not raise its energy, leaves no chain, section or
    outline with more violations than it started with, a point an outline
    newly holds whole counting as one, and leaves no via deeper inside its
    clearance or its stops than it started, nor an outline's vertex
    further outside its stops. It goes on at the final
    spacing from the coarse levels' best state only if some coarse burst
    ended normally and that state passes the guard there; else from the
    inputs.

    The problem settles after MAX_ABNORMAL_BURSTS abnormal bursts in a row;
    at a level a descending coarser one handed over to, when its first burst
    ends abnormally and moves nothing; at a coarse level with no via and
    no body, once every chain is held; or, after any burst that ends normally and is not
    cut, from a level's first on, when that burst moved no shape or via by
    `settled_change` and moved nothing back, or, once the level has run
    LEVEL_WINDOW bursts or after a burst L-BFGS ended by its own convergence
    (gradient or decrease) with nothing moved back, since one that ran out
    of iterations or had moves put back is no evidence of how much is left:
    when the level's last LEVEL_WINDOW bursts, or all of them while it has
    run fewer, lowered the lowest energy by less than LEVEL_GAIN of the
    run's decrease from where it started
    (`kibends_core::optimize::state::levelled_off`), or when the lowest
    energy its bursts reached, whether or not the guard took them as its
    best state, and its tracks' length stalled over `stall_window` bursts
    (`stalled`); at a coarse level it hands over instead; the run
    converges when it has, and gives up (`Termination.GAVE_UP`) if it
    settled on abnormal bursts. The iteration cap counts the outer
    iterations at each level, from when the problem enters it: a coarse
    level that reaches it goes on at its next level as one the time limit
    ends does, the limit counted again from then (`_hand_over`), and at the
    final level it ends the run, `Termination.ITERATION_CAP`. A level that
    settles in the iteration that reaches the cap hands over as any that
    settles, and its next level counts from zero. With a time limit in
    `settings`, the limit
    runs out once `clock` reads it or more past the end of setup, when
    optimizing starts, and the problem owes no burst at its level
    (`_core.OwingNotice`): it owes one when it has not settled and has run
    none at a level a handover took it to. While it owes one, a burst past
    the limit runs until it accepts its first L-BFGS iteration and ends
    there, cut, so that each level a handover took it to descends. Once the
    limit has run out, the running burst ends before its next line-search
    trial, at its last accepted point (`bursts.run_burst`), and its state
    goes through the checks and the guard as any burst's. The problem, if
    still before the final level, then goes on at its next level as if it
    had settled where it runs, leaving level 0 if it has taken no step, and
    the limit counts again from then (`_hand_over`). At the final level the
    run ends `Termination.TIME_LIMIT`. So every level the problem reaches
    above level 0 runs a burst, and the limit counts at most once for each
    level, besides the overrun of the burst running when it runs out, about
    an L-BFGS iteration for an owed one, and the holds. Should it run out in
    the outer iteration that reaches the iteration cap, the level is handed
    over once, as the limit hands it over; after a hold the limit is still
    out, so the run goes on as when it runs out, with no burst first.
    `stop`, asked whenever the time limit is, ends the running burst the
    same way and the run at once, `Termination.STOPPED`, if it answered true
    before the limit ran out. `skip`, asked whenever the time limit is and
    given the level the problem runs at, numbered as `Progress.level` is,
    answers true once for each request to end that level: a request made
    at another level, as when the problem left it by itself before the
    request was read, is the caller's to drop. Before the final level, a
    request ends the level as the limit does, waiting as it does for an
    owed burst's first accepted iteration, and the problem goes on at its
    next level, the limit counted again from then. A request at the final
    level, or one that the problem entering a level by itself or the limit
    overtakes, is dropped, so that a request ends at most the level it was
    taken at; one in the iteration that reaches the cap hands the level over
    once. A run that `stop` ends
    while the problem runs at a coarse level ends it at the final spacing
    (`ProblemState.finish`), at its inputs if it has taken no step; either
    way it says so (`RunResult.before_final_spacing`).

    Whenever the run would end, `to_hold` is given each section's best
    state and names the sections to hold (`Hold.CROWDING`). The problem
    takes such a section back to its drawn shape and goes on from its best
    state (`_Problem.go_on_from`), with the members and vias that would
    come too close to the section, or to what was put back, put back where
    they started; the others keep their progress. The iteration cap
    counts again from the hold, at the level the problem runs at. A run
    that would end at the time limit or
    on `stop`, even in the iteration it converged, runs no further burst
    and ends on whichever ended it: it asks `to_hold` again after each hold, since
    what a hold put back may be bent too tightly, until it names no
    section that is not held.

    It logs at INFO when setup begins, once the problem is built, the
    setup time and the starting length and energy, as the problem enters a
    level of a schedule with coarse levels its spacing (`_stage`), each
    time the time limit, `skip` or the iteration cap ends a coarse level
    its spacing and which ended it (`_hand_over`),
    and at each hold what it put back. Each
    outer iteration
    logs its progress at DEBUG, and at INFO once `PROGRESS_INTERVAL` has
    passed since optimizing started or the last INFO line, and goes to
    `on_progress` as a `Progress`, its seconds counted from `started`, by
    default when optimizing starts; `on_progress` first hears the start, as
    iteration 0, once the problem is set up. Each burst logs what it cost
    at DEBUG only (`_burst_done`).
    """
    logger.info("Setting up the optimizer")
    set_up = clock()
    blocks, rigid, moving_vias = _set_up(
        chains,
        settings,
        vias,
        pairs,
        bodies,
        hole_clearance=hole_clearance,
        hole_to_hole=hole_to_hole,
        pair_gaps=pair_gaps,
        allow_via_in_pad=allow_via_in_pad,
    )

    def stopped_in_setup() -> None:
        if stop is not None and stop():
            raise StoppedInSetupError

    if not _layers(moving_vias):
        stopped_in_setup()
        return RunResult((), Termination.NOTHING_TO_DO, 0)
    problem = _problem_of(
        chains,
        blocks,
        moving_vias,
        params,
        settings,
        static_vias,
        static_pads,
        rigid=rigid,
        bodies=bodies,
        allow_via_in_pad=allow_via_in_pad,
    )
    stopped_in_setup()
    if problem.moving:
        unclean = problem.start_violations(arc_chords)
        if unclean:
            raise InsideClearanceError(unclean)
    stopped_in_setup()
    # Given up on before a hold, the problem stays given up on, though the
    # problem that replaces it converges.
    gave_up: tuple[str, int] | None = None

    def sections(*, best: bool) -> tuple[PairResult, ...]:
        return tuple(
            problem.pair_result(len(chains) + k, best=best) for k in range(len(blocks))
        )

    def result(termination: Termination, iterations: int, *, best: bool) -> RunResult:
        given_up = gave_up
        if given_up is None and problem.gave_up:
            given_up = (problem.description, problem.abnormal_streak)
        shifts = problem.carrier_shifts() if best else None
        return RunResult(
            tuple(problem.result(i, shifts) for i in range(len(chains))),
            termination,
            iterations,
            vias=tuple(problem.via_result(v, shifts) for v in range(len(vias))),
            pairs=sections(best=best),
            bodies=tuple(problem.body_result(b, shifts) for b in range(len(bodies))),
            gave_up=() if given_up is None else (given_up,),
            abnormal=(
                ((problem.description, problem.abnormal_bursts),)
                if problem.abnormal_bursts
                else ()
            ),
        )

    if not problem.moving:
        return result(Termination.NOTHING_TO_DO, 0, best=False)
    begun = clock()
    logger.info(_starting(problem, begun - set_up))
    origin = begun if started is None else started
    limit = settings.time_limit
    deadline = None if limit is None else begun + limit

    # Which of `stop` and the time limit answered true first, once one has.
    # Cast, as the checker would otherwise take it as None where `ended`
    # has set it.
    first_end = cast(Termination | None, None)
    # Whether the problem owes a burst at its level, as the run last said
    # (`_core.OwingNotice`): a burst then runs past the limit to its first
    # accepted iteration.
    owing = False
    # The level a `skip` request was taken at before the final level, until
    # acted on: one the problem has left by then is dropped.
    skipping: int | None = None
    # Whether the running `_core.advance` ended for `skipping`.
    skipped = False

    def owe(now: bool) -> None:
        nonlocal owing
        owing = now

    def ended(iterated: bool = False) -> bool:
        """Whether `stop` ends the run, or the time limit or `skip` the
        level, those two while the problem owes a burst only once the
        running one has `iterated`."""
        nonlocal first_end, skipping, skipped
        if stop is not None and stop():
            first_end = first_end or Termination.STOPPED
            return True
        # Taken before the limit is judged, so that a request the limit
        # overtakes ends no second level.
        if skip is not None and skip(report.level) and report.before_final:
            skipping = report.level
        if owing and not iterated:
            return False
        if deadline is not None and clock() >= deadline:
            first_end = first_end or Termination.TIME_LIMIT
            return True
        if skipping == report.level and first_end is None:
            skipped = True
            return True
        return False

    expired = None if deadline is None and stop is None and skip is None else ended
    report = _Report(problem, clock, origin, begun, owe, on_progress)
    report.start()

    def burst(
        objective: _core.Objective,
        start: FloatArray,
        scale: FloatArray,
        revert: _core.Revert,
    ) -> Burst:
        return run_burst(
            ScaledObjective(objective, scale, revert), start, revert, settings, expired
        )

    def advance(iteration: int) -> tuple[Termination, int]:
        """`_core.advance` from the run's `iteration`, the iteration cap
        counted at each level, handing each coarse level the cap, the time
        limit or `skip` ends over to the next (`_hand_over`) and counting
        the time limit again from there."""
        nonlocal deadline, first_end, skipping, skipped
        while True:
            if not problem.moving:
                # A hold left nothing free.
                return Termination.NOTHING_TO_DO, iteration
            report.read_level()
            skipped = False
            outcome, iteration = _core.advance(
                problem.state,
                iteration,
                settings.max_iterations,
                gave_up is not None,
                expired,
                burst,
                report,
            )
            termination = Termination(outcome)
            timed_out = first_end is Termination.TIME_LIMIT and limit is not None
            if termination is Termination.ITERATION_CAP:
                reason = CAP_REACHED
            elif termination is Termination.TIME_LIMIT and timed_out:
                reason = LIMIT_REACHED
            elif (
                termination is Termination.TIME_LIMIT and skipped and first_end is None
            ):
                reason = SKIP_ASKED
            else:
                return termination, iteration
            if not problem.state.before_final:
                return termination, iteration
            skipping = None
            _hand_over(problem, reason)
            if limit is not None:
                deadline = clock() + limit
            first_end = None

    iteration = 0
    termination = Termination.ITERATION_CAP
    while True:
        # Past the time limit, what a hold puts back is judged again, with
        # no burst, until it leaves no section to hold.
        if termination is not Termination.TIME_LIMIT:
            termination, iteration = advance(iteration)
            if termination is Termination.NOTHING_TO_DO:
                return result(Termination.NOTHING_TO_DO, iteration, best=False)
        named: Sequence[int] = () if to_hold is None else to_hold(sections(best=True))
        held = [k for k in named if not blocks[k].held]
        if not held:
            break
        for k in held:
            blocks[k] = pair_block(
                replace(blocks[k].given, hold=Hold.CROWDING), settings.spacing
            )
        if gave_up is None and problem.gave_up:
            gave_up = (problem.description, problem.abnormal_streak)
        rebuilt = _problem_of(
            chains,
            blocks,
            moving_vias,
            params,
            settings,
            static_vias,
            static_pads,
            rigid=rigid,
            bodies=bodies,
            allow_via_in_pad=allow_via_in_pad,
        )
        members, vias_back = rebuilt.go_on_from(problem)
        logger.info(
            f"Holding {len(held)} coupled section{'' if len(held) == 1 else 's'} "
            f"of {rebuilt.description} as drawn and going on; put back as "
            f"they started: {members} other member{'' if members == 1 else 's'} "
            f"and {vias_back} via{'' if vias_back == 1 else 's'}"
        )
        problem = rebuilt
        report.problem = problem
        # A stop or the time limit in the iteration that converged still
        # ends the run, as the hold has undone the convergence.
        if first_end is not None:
            termination = Termination.TIME_LIMIT
    # Within the loop a stop counts as the time limit, so that a hold after
    # it starts no burst.
    if termination is Termination.TIME_LIMIT and first_end is Termination.STOPPED:
        termination = Termination.STOPPED
    # A run stopped at a coarse level still ends at the final spacing.
    before_final = problem.moving and problem.state.before_final
    if problem.moving:
        problem.state.finish()
    return replace(
        result(termination, iteration, best=True),
        before_final_spacing=before_final,
    )


_Notice = (
    _core.FallbackNotice
    | _core.AbnormalNotice
    | _core.BurstNotice
    | _core.StageNotice
    | _core.OwingNotice
    | _core.ProgressNotice
)


class _Report:
    """What the run tells as it goes, logged: a fallback as
    `FALLBACK_WARNING`, an abnormal burst and each burst's cost at DEBUG
    (`_burst_done`), and the progress after each outer iteration at DEBUG,
    and at INFO once `PROGRESS_INTERVAL` has passed by `clock` since
    `shown`, the last INFO line, and handed to `on_progress`, which first
    hears the start (`start`). The problem entering a level is logged at
    INFO (`_stage`), and whether it owes a burst at its level goes to
    `on_owing`. The level, read before the run advances (`read_level`) and
    kept from the notices, is handed on in the progress and to `skip`, and
    says whether the problem is `before_final`. The elapsed
    seconds count from `origin`."""

    def __init__(
        self,
        problem: _Problem,
        clock: Callable[[], float],
        origin: float,
        shown: float,
        on_owing: Callable[[bool], None],
        on_progress: Callable[[Progress], None] | None = None,
    ) -> None:
        self.problem = problem
        self.clock = clock
        self.origin = origin
        self.shown = shown
        self.on_owing = on_owing
        self.on_progress = on_progress
        self.level = 0
        self.before_final = True
        self.read_level()

    def read_level(self) -> None:
        """Take the problem's level, and whether it is before the final
        one, from its state, which `_core.advance` holds while it reports:
        before each call to it, the level it reports from then on as
        `_core.StageNotice`s. A state that has taken no step stands at the
        final level and is before it; it reads as level 0, as `start` hands
        it on, the level its first step enters."""
        state = self.problem.state
        coarse = len(self.problem.settings.coarse_spacings)
        unstarted = state.before_final and state.level == coarse
        self.level = 0 if unstarted else state.level
        self.before_final = state.before_final

    def start(self) -> None:
        """Hand the run's start, at `shown`, to `on_progress` as iteration 0,
        at level 0: the problem stands at its inputs, laid out at the final
        spacing, and its first step enters the coarsest level."""
        self._hand_on(
            self.shown - self.origin,
            0,
            self.problem.energy,
            self.problem.length(),
            0,
        )

    def _hand_on(
        self,
        elapsed: float,
        iteration: int,
        energy: float,
        length: float,
        level: int,
    ) -> None:
        if self.on_progress is None:
            return
        self.on_progress(
            Progress(
                elapsed,
                iteration,
                energy,
                length,
                level,
                len(self.problem.settings.coarse_spacings) + 1,
            )
        )

    def __call__(self, notice: _Notice) -> None:
        if isinstance(notice, _core.FallbackNotice):
            logger.warning(FALLBACK_WARNING)
        elif isinstance(notice, _core.AbnormalNotice):
            logger.debug(
                "L-BFGS ended a burst of "
                f"{self.problem.description} abnormally, "
                f"{notice.streak} in a row"
            )
        elif isinstance(notice, _core.BurstNotice):
            _burst_done(self.problem, notice)
        elif isinstance(notice, _core.OwingNotice):
            self.on_owing(notice.owing)
        elif isinstance(notice, _core.StageNotice):
            self.level = notice.level
            coarse = len(self.problem.settings.coarse_spacings)
            self.before_final = notice.level < coarse
            logger.info(_stage(self.problem, notice.level))
        else:
            now = self.clock()
            elapsed = now - self.origin
            message = _progress(notice, elapsed)
            if now - self.shown >= PROGRESS_INTERVAL:
                logger.info(message)
                self.shown = now
            else:
                logger.debug(message)
            self._hand_on(
                elapsed,
                notice.iteration,
                notice.energy,
                notice.length,
                self.level,
            )


def _level_spacing(settings: OptimizerSettings, level: int) -> float:
    """The spacing of `level` of the schedule: its coarse spacings, then the
    final one."""
    coarse = settings.coarse_spacings
    return coarse[level] if level < len(coarse) else settings.spacing


def _stage(problem: _Problem, level: int) -> str:
    """The line that says `problem` enters `level`, a coarse one or the
    final one, and its spacing."""
    spacing = _level_spacing(problem.settings, level)
    if level < len(problem.settings.coarse_spacings):
        return f"Optimizing {problem.description} coarsely, at {spacing:g} mm spacing"
    return f"Refining {problem.description} at {spacing:g} mm spacing"


LIMIT_REACHED = "Time limit reached"
SKIP_ASKED = "Next level asked for"
CAP_REACHED = "Iteration cap reached"
"""What ended a coarse level early, as `_hand_over` logs it: the time limit,
the caller's `skip` or the iteration cap."""


def _hand_over(problem: _Problem, reason: str) -> None:
    """The problem, before the final level, goes on at the next, as if it
    had settled where it runs (`ProblemState.hand_over`). Logs at INFO
    `reason`, the level's spacing and the next one's."""
    level = problem.state.hand_over()
    if level is None:
        return
    settings = problem.settings
    logger.info(
        f"{reason} at {_level_spacing(settings, level):g} mm spacing; "
        f"going on at {_level_spacing(settings, level + 1):g} mm spacing "
        f"with {problem.description}"
    )


def _burst_done(problem: _Problem, notice: _core.BurstNotice) -> None:
    """Logs at DEBUG what a burst of `problem` cost: L-BFGS's iterations and
    energy evaluations, the seconds those evaluations took and the seconds
    of the rest of the step, and what L-BFGS says ended it, and the spacing
    of a coarse level it ran at. The seconds are wall time, not by the run's
    clock. The rest includes L-BFGS's own work and the after-burst check,
    which the benchmark's "outside L-BFGS" splits differently."""
    settings = problem.settings
    coarse = (
        f", at {_level_spacing(settings, notice.level):g} mm spacing"
        if notice.level < len(settings.coarse_spacings)
        else ""
    )
    logger.debug(
        f"Burst of {problem.description}: {notice.iterations} L-BFGS iterations, "
        f"{notice.evaluations} evaluations, {notice.evaluating:.3f} s in "
        f"evaluations, {notice.rest:.3f} s in the rest of the step, "
        f'ended with "{notice.message}"{coarse}'
    )


def _layers(vias: MovingVias) -> list[str]:
    """The run's layers: the chains' layers, those a via reaches first, or,
    when no via reaches one, the vias' own layers first (stitching vias
    selected alone); none for a run with nothing to move. `vias` holds the
    chains, then the sections' centrelines."""
    chain_layers = list(dict.fromkeys(chain.layer for chain in vias.chains))
    reached = [
        layer
        for layer in chain_layers
        if any(via.via.reaches(layer) for via in vias.vias)
    ]
    if not reached:
        reached = list(
            dict.fromkeys(layer for via in vias.vias for layer in via.via.span)
        )
    return list(dict.fromkeys([*reached, *chain_layers]))


def _problem_of(
    chains: Sequence[ChainInput],
    blocks: Sequence[PairBlock],
    vias: MovingVias,
    params: EnergyParams,
    settings: OptimizerSettings,
    static_vias: Sequence[StaticVia] = (),
    static_pads: Sequence[StaticPad] = (),
    *,
    rigid: Sequence[RigidOutline] = (),
    bodies: Sequence[BodyInput] = (),
    allow_via_in_pad: bool = False,
) -> _Problem:
    """The run's problem on its `_layers`: every chain, section, moving
    via and body, the bodies' `rigid` outlines last among the members of
    `vias`, with the `static_vias` that share a layer with a moving via and
    the `static_pads`; a moving via may not cover a rigid outline of its
    net's pad unless `allow_via_in_pad`."""
    return _Problem(
        _layers(vias),
        chains,
        blocks,
        [_problem_via(vias, v) for v in range(len(vias.vias))],
        params,
        settings,
        static_vias,
        static_pads,
        hole_clearance=vias.hole_clearance,
        hole_to_hole=vias.hole_to_hole,
        pair_gaps=vias.pair_gaps,
        rigid=rigid,
        bodies=bodies,
        allow_via_in_pad=allow_via_in_pad,
    )


def _problem_via(vias: MovingVias, v: int) -> _Via:
    """Via v of `vias` in the run's problem."""
    apart: dict[int, float] = {}
    for u in range(len(vias.vias)):
        if u == v:
            continue
        inflation = vias.apart(v, u)
        if inflation is not None:
            apart[u] = inflation
    return _Via(
        vias.vias[v],
        tuple((e.chain, e.index, e.offset) for e in vias.ends[v]),
        dict(vias.rings(v)),
        apart,
        vias.stops(v),
    )


@dataclass(frozen=True)
class _Via:
    """A via of a problem, with the problem's members and vias by their
    index in it."""

    given: ViaInput
    carried: tuple[tuple[int, int, FloatArray], ...]
    """The chain ends it carries: the member, 0 or -1 for its first or last
    point, and the end's offset from the via's centre."""
    rings: Mapping[int, float]
    """The members it sees and that see it, and how far their centrelines
    keep from its centre."""
    apart: Mapping[int, float]
    """The other vias it keeps clear of, and how far apart their centres
    keep."""
    stops: Mapping[int, float]
    """The walls of its net's plated holes that only stop it, and how far
    each keeps from its centre (`via_moves.MovingVias.stops`)."""


def junctions(chains: Sequence[ChainInput]) -> list[list[End]]:
    """The chain ends that are not fixed, grouped by the point, layer and
    net they share, but those that meet no other and
    may move on their own (`ChainInput.free_ends`); raises ValueError for
    any other end that meets no other."""
    groups: dict[tuple[str, str, float, float], list[End]] = {}
    for i, chain in enumerate(chains):
        for end in (0, -1):
            if not chain.fixed[end]:
                x, y = chain.centreline.points[end]
                key = (chain.layer, chain.centreline.net, float(x), float(y))
                groups.setdefault(key, []).append((i, end))
    shared: list[list[End]] = []
    for (layer, _, x, y), ends in groups.items():
        if len(ends) > 1:
            shared.append(ends)
            continue
        ((i, _),) = ends
        if (x, y) not in chains[i].free_ends:
            raise ValueError(
                "endpoints of a chain must be fixed or shared with another "
                f"chain: {chains[i].centreline.description} ends "
                f"loose at ({x:.3f}, {y:.3f}) on {layer}"
            )
    return shared


def _starting(problem: _Problem, setup: float) -> str:
    """One line on the run about to start, after `setup` seconds of setup."""
    return (
        f"Optimizer set up in {setup:.1f} s: "
        f"length {problem.length():.3f} mm, energy {problem.energy:.3f}"
    )


def _progress(notice: _core.ProgressNotice, elapsed: float) -> str:
    """One line on where the run stands after an outer iteration."""
    return (
        f"Iteration {notice.iteration}, {elapsed:.1f} s: "
        f"length {notice.length:.3f} mm, "
        f"energy {notice.energy:.3f}, "
        f"largest change {notice.change:.2e} mm"
    )


def _one_net(via: _Via, other: _Via) -> bool:
    return via.given.via.net == other.given.via.net


def _listed(names: Sequence[str]) -> str:
    """`names` as a list in a sentence: "a", "a and b", "a, b and c"."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _description(layers: Sequence[str], vias: bool, bodies: bool = False) -> str:
    """How log lines and results name a problem of `layers`, with moving
    `vias` or without, and with moving footprints, `bodies`, or without."""
    parts = ["chains", *(["vias"] if vias else []), *(["footprints"] if bodies else [])]
    return f"the {_listed(parts)} on {_listed(layers)}"


class _Problem:
    """The run's chains, coupled sections, vias and bodies, read once into
    their Rust state (`kibends._core.ProblemState`), with what the Python
    side builds them from. The chains come first, then the sections, as
    their centrelines, then the bodies' rigid outlines. A carrier is a
    moving via, by its index, or a body, by its index after the vias."""

    def __init__(
        self,
        layers: Sequence[str],
        chains: Sequence[ChainInput],
        sections: Sequence[PairBlock],
        vias: Sequence[_Via],
        params: EnergyParams,
        settings: OptimizerSettings,
        static_vias: Sequence[StaticVia] = (),
        static_pads: Sequence[StaticPad] = (),
        *,
        hole_clearance: float,
        hole_to_hole: float,
        pair_gaps: Mapping[str, float],
        rigid: Sequence[RigidOutline] = (),
        bodies: Sequence[BodyInput] = (),
        allow_via_in_pad: bool = False,
    ) -> None:
        self.vias = list(vias)
        self.rigid_bodies = list(bodies)
        self.hole_clearance = hole_clearance
        self.hole_to_hole = hole_to_hole
        self.pair_gaps = pair_gaps
        self.static_vias = [
            s
            for s in static_vias
            if any(s.via.shares_layer(via.given.via) for via in vias)
        ]
        first_rigid = len(chains) + len(sections)
        pairs = ViaPairs(
            [via.given for via in vias],
            [via.apart for via in vias],
            self.static_vias,
            params,
            hole_clearance=hole_clearance,
            hole_to_hole=hole_to_hole,
            pads=static_pads,
            carried=[
                (i, m.centreline.points, m.wall.pair)
                for i, m in enumerate(rigid, start=first_rigid)
                if m.wall is not None and m.wall.pair is not None
            ],
        )
        self.pairs = None if pairs.empty else pairs
        """The pairwise term (`via_pairs`); None without a pair, so that
        the energy is the one without ground vias term for term."""
        self.description = _description(layers, bool(vias), bool(bodies))
        groups = junctions(chains)
        self.members: list[Member] = [*chains, *sections, *rigid]
        count = len(self.members)
        self.body_ends = [
            [(e.chain, -1 if e.last else 0) for e in body.ends] for body in bodies
        ]
        """Per body, the chain ends it carries: the member and 0 or -1."""
        self.outlines: list[list[int]] = [[] for _ in bodies]
        """Per body, its rigid outlines by member."""
        for i, outline in enumerate(rigid, start=first_rigid):
            self.outlines[outline.body].append(i)
        self.carried: list[list[tuple[int, int]]] = [[] for _ in range(count)]
        """Per member, the carriers of its ends and which end each carries."""
        for k, via in enumerate(vias):
            for i, end, _ in via.carried:
                self.carried[i].append((k, end))
        for b, ends in enumerate(self.body_ends):
            for i, end in ends:
                self.carried[i].append((len(vias) + b, end))
        self.rings = [via.rings for via in vias]
        apart = [via.apart for via in vias]
        # Vias of one net only stop each other; the pairs of the pairwise
        # term are summed apart from the smooth minimum; the rest repel.
        own_net = [
            {u: d for u, d in a.items() if _one_net(vias[k], vias[u])}
            for k, a in enumerate(apart)
        ]
        rings = [dict(r) for r in self.rings]
        self.via_sight = ViaSight(
            rings,
            [
                {u: d for u, d in a.items() if u not in own}
                for a, own in zip(apart, own_net, strict=True)
            ],
            count,
        )
        paired = pairs.paired
        self.via_repel = ViaSight(
            rings,
            [
                {u: d for u, d in a.items() if u not in own and u not in pairs_of}
                for a, own, pairs_of in zip(apart, own_net, paired, strict=True)
            ],
            count,
        )
        self.via_stop = ViaSight([dict(via.stops) for via in vias], own_net, count)
        # A via may not cover a body's pad of its net, as a static pad.
        own_pads = [
            {}
            if allow_via_in_pad
            else {
                i: via.given.via.diameter / 2
                for i, m in enumerate(rigid, start=first_rigid)
                if m.pad is not None
                and m.centreline.net == via.given.via.net
                and via.given.via.reaches(m.layer)
            }
            for via in vias
        ]
        self.bodies = [body_of(member) for member in self.members]
        """Each member's own chain (`members.body_of`)."""
        self.params = params
        self.settings = settings
        self.reach = obstacle_reach(params)
        self.core = _core.Problem(
            core_members(self.members),
            rings,
            [via.given.via.diameter for via in vias],
            [core_field(via.given.field) for via in vias],
            [
                None if (stops := via.given.stops) is None else core_field(stops)
                for via in vias
            ],
            self.via_repel,
            self.via_stop,
            None if self.pairs is None else self.pairs.core,
            params,
            [[i for i, _, _ in via.carried] for via in vias],
            settings.weight_by_width,
            [[i for i, _ in ends] for ends in self.body_ends],
            own_pads,
        )
        """The problem's energy and what its members see of each other
        (`kibends_core::optimize::problem`)."""
        self.before = [
            measure(body.centreline.points, settings.spacing) for body in self.bodies
        ]
        self.state = _core.ProblemState(
            self.core,
            [body.centreline.points for body in self.bodies],
            [body.fixed for body in self.bodies],
            [body.held for body in self.bodies],
            positions_array([np.array(v.given.via.position) for v in vias]),
            [
                [(i, end == -1, (float(o[0]), float(o[1]))) for i, end, o in v.carried]
                for v in vias
            ],
            [core_field(v.given.copper) for v in vias],
            [
                [None if f is None else core_field(f) for f in v.given.stop_parts]
                for v in vias
            ],
            [[(i, end == -1) for i, end in group] for group in groups],
            [
                ([(i, end == -1) for i, end in ends], body.rotates)
                for ends, body in zip(self.body_ends, bodies, strict=True)
            ],
            self.via_sight,
            settings.spacing,
            settings.coarse_spacings,
            settings.settled_change,
            settings.stall_window,
            settings.stall_tolerance,
            settings.burst_maxiter,
            settings.lbfgs_ftol,
            settings.lbfgs_gtol,
        )
        """Its shapes, best state and progress (`kibends_core::optimize::state`)."""

    @property
    def moving(self) -> bool:
        return self.state.moving

    @property
    def free(self) -> list[int]:
        """The members that move."""
        return self.state.free

    @property
    def moved(self) -> bool:
        return self.state.moved

    @property
    def gave_up(self) -> bool:
        """Whether it settled on MAX_ABNORMAL_BURSTS abnormal bursts in a row."""
        return self.state.gave_up

    @property
    def abnormal_streak(self) -> int:
        return self.state.abnormal_streak

    @property
    def abnormal_bursts(self) -> int:
        return self.state.abnormal_bursts

    @property
    def energy(self) -> float:
        return self.state.energy

    @property
    def best_energy(self) -> float:
        return self.state.best_energy

    @property
    def points(self) -> list[FloatArray]:
        return self.state.points

    @property
    def masks(self) -> list[BoolArray]:
        return self.state.masks

    @property
    def positions(self) -> list[FloatArray]:
        return list(self.state.positions)

    @property
    def seen(self) -> Seen:
        """What the members see of each other at `points`."""
        return self.state.seen

    @property
    def allowed(self) -> list[int]:
        """Per member, the violations of its inputs, which the guard holds
        it to."""
        return self.state.allowed

    def length(self) -> float:
        """The summed length of the selected tracks at their current shapes,
        a section's as its two tracks, mm."""
        return self.state.length()

    def start_violations(self, chords: ArcChords) -> list[Violation]:
        """Where its inputs, the drawn copper, are inside a clearance by the
        rules a user can see, named (`inside`), each place on the concave
        side of the arc `chords` allowed the arc's offset from them."""
        return violations(
            self.state.start_inside(START_TOLERANCE),
            self.members,
            [v.given for v in self.vias],
            Rules(
                self.hole_clearance,
                self.hole_to_hole,
                pair_gaps=self.pair_gaps,
                chords=chords,
            ),
        )

    def go_on_from(self, earlier: _Problem) -> tuple[int, int]:
        """Take `earlier`'s best state, `earlier` being this problem with
        fewer sections held, but keep the sections held only here as drawn,
        and put back where they started the members and vias that would
        then come too close (`kibends_core::optimize::state::State::go_on_from`).
        Returns how many members that move and how many vias went back."""
        return self.state.go_on_from(earlier.state)

    def seeing(self, polylines: Sequence[FloatArray]) -> Seen:
        """What each member sees of the others and of the vias with the
        members at `polylines` (`members.seen_parts`)."""
        return self.core.seen(list(polylines))

    def guard(
        self,
        polylines: Sequence[FloatArray],
        masks: Sequence[BoolArray],
        positions: Sequence[FloatArray],
        seen: Seen,
    ) -> bool:
        """Whether nothing oversteps at `polylines` and `positions`: no
        member has more violations than `allowed`, and no via is newly or
        deeper inside its clearance or its stops than it started. `seen` is
        what the members see at `polylines`."""
        return self.state.guard(
            list(polylines), list(masks), positions_array(positions), seen
        )

    def violations(
        self,
        polylines: Sequence[FloatArray],
        masks: Sequence[BoolArray],
        positions: Sequence[FloatArray],
        seen: Seen,
    ) -> list[int]:
        """Per member at `polylines`, its `polylines.count_violations` of its
        static copper, the other members and the vias at `positions`
        together, every member's at once through `seen`."""
        return self.state.violations(
            list(polylines), list(masks), positions_array(positions), seen
        )

    def via_distances(
        self,
        polylines: Sequence[FloatArray],
        positions: Sequence[FloatArray],
        below: float = -INSIDE_TOLERANCE,
    ) -> FreeDistances:
        """Each moving via's free distance to each obstacle of the copper of
        other nets: its static copper, and those below `below` of the
        members near it at `polylines` and the vias of other nets at
        `positions`."""
        return self.state.via_distances(
            list(polylines), positions_array(positions), below
        )

    def via_energy(
        self,
        polylines: Sequence[FloatArray],
        positions: Sequence[FloatArray],
    ) -> tuple[float, list[FloatArray], FloatArray]:
        """The moving vias' own obstacle terms and their gradient at every
        vertex and at every via's centre
        (`kibends_core::optimize::problem::Problem::via_energy`)."""
        return self.core.via_energy(list(polylines), positions_array(positions))

    def via_stiffness(
        self,
        polylines: Sequence[FloatArray],
        positions: Sequence[FloatArray],
    ) -> FloatArray:
        """Each moving via's stiffness under its obstacle term, without what
        only stops it
        (`kibends_core::optimize::problem::Problem::via_stiffness`)."""
        return self.core.via_stiffness(list(polylines), positions_array(positions))

    def energy_masks(self, masks: Sequence[BoolArray]) -> list[BoolArray]:
        """`masks` with the ends the moving vias and bodies carry loose."""
        loose = [mask.copy() for mask in masks]
        for mask, carried in zip(loose, self.carried, strict=True):
            for _, end in carried:
                mask[end] = False
        return loose

    def layout(self, starts: Sequence[FloatArray]) -> _core.BurstLayout:
        """The variables of a burst from `starts` and the current centres."""
        return self.state.layout(list(starts))

    def entered(
        self,
        polylines: Sequence[FloatArray],
        positions: Sequence[FloatArray],
        seen: Seen,
    ) -> list[tuple[int, int]]:
        """Each (member, member or via) whose clearance the member's edges
        at `polylines` enter, the vias at `positions`, numbered after the
        members. `seen` is what the members see at `polylines`."""
        return self.state.entered(list(polylines), positions_array(positions), seen)

    def failing(
        self,
        polylines: Sequence[FloatArray],
        masks: Sequence[BoolArray],
        positions: Sequence[FloatArray],
        seen: Seen,
        at_start: Sequence[tuple[int, int]],
    ) -> BoolArray:
        """For each member, then each via, whether at `polylines` and
        `positions` it oversteps, enters a member or via that it did not
        enter at the start, `at_start` (`entered`), or is entered so, as
        `go_on_from` judges what to put back."""
        return self.state.failing(
            list(polylines),
            list(masks),
            positions_array(positions),
            seen,
            list(at_start),
        )

    def lookups(self, seen: Seen) -> _core.Lookups:
        """The neighbour list and the static lists made for `seen`, for the
        evaluations of one objective."""
        return self.core.lookups(seen)

    def objective(
        self, layout: _core.BurstLayout, seen: Seen, lookups: _core.Lookups | None
    ) -> _core.Objective:
        """The problem's energy as a function of `layout`'s variables, with
        what each member sees of the others as `seen`, searching through
        `lookups`, by default each evaluation its own search."""
        return self.core.objective(
            layout.starts,
            layout.index,
            layout.offsets,
            layout.via_index,
            layout.count,
            self.energy_masks(self.masks),
            seen,
            lookups,
        )

    def scale(
        self, starts: Sequence[FloatArray], seen: Seen, lookups: _core.Lookups | None
    ) -> FloatArray:
        """Each flat coordinate's scale for a burst from `starts`
        (`kibends_core::optimize::layout::scale`). `seen` and `lookups` are
        as for `objective`."""
        return self.state.scale(list(starts), seen, lookups)

    def result(self, k: int, shifts: Sequence[FloatArray] | None) -> ChainResult:
        """Chain k's best state, given `shifts` (`carrier_shifts`), its
        ends moved with their carriers' shifts, else its input."""
        polyline, mask, rejected = self.state.member(k, shifts is not None)
        if shifts is not None:
            polyline = polyline.copy()
            for c, end in self.carried[k]:
                polyline[end] += shifts[c]
        return ChainResult(
            polyline=polyline,
            fixed=mask,
            rejected_edges=rejected,
            before=self.before[k],
        )

    def pair_result(self, k: int, *, best: bool) -> PairResult:
        """Member k's, a section's, best state, with `best`, else its input."""
        block = self.members[k]
        assert isinstance(block, PairBlock)
        given = block.given
        moved = best and not block.held
        points, mask, rejected = self.state.member(k, best)
        a, b = block.offset(points) if best else (given.a.points, given.b.points)
        return PairResult(
            block=block,
            centreline=points,
            fixed=mask & ~block.mergeable_pins(points) if moved else mask,
            a=a,
            b=b,
            rejected_edges=rejected,
            before=self.before[k],
            bend=block.bend(points) if moved else block.tight_start,
        )

    def via_result(self, k: int, shifts: Sequence[FloatArray] | None) -> ViaResult:
        """Via k's best centre, given `shifts` (`carrier_shifts`), moved by
        its shift, else its input."""
        (x, y), rejected = self.state.via(k, shifts is not None)
        if shifts is not None:
            dx, dy = shifts[k]
            x, y = x + float(dx), y + float(dy)
        return ViaResult((x, y), rejected)

    def body_result(self, b: int, shifts: Sequence[FloatArray] | None) -> BodyResult:
        """Body b's pose, given `shifts` (`carrier_shifts`), fitted from its
        drawn outlines to their best state over its own pose variables, its
        translation alone where its rotation is held (`_pose`), and moved by its
        shift; else the identity."""
        if shifts is None:
            return BodyResult(0.0, (0.0, 0.0))
        members = self.outlines[b]
        drawn = np.vstack([self.state.member(i, False)[0] for i in members])
        final = np.vstack([self.state.member(i, True)[0] for i in members])
        pose = _pose(drawn, final, self.rigid_bodies[b].rotates)
        dx, dy = shifts[len(self.vias) + b]
        x, y = pose.translation
        return replace(pose, translation=(x + float(dx), y + float(dy)))

    def _carried_by(self, c: int) -> list[tuple[int, int]]:
        """The chain ends carrier c carries: the member and 0 or -1."""
        if c < len(self.vias):
            return [(i, end) for i, end, _ in self.vias[c].carried]
        return self.body_ends[c - len(self.vias)]

    def carrier_shifts(self) -> list[FloatArray]:
        """Each carrier's `carrier_shift` at the best state, vias first,
        then bodies at `len(vias) + b`, each computed once."""
        shifts: list[FloatArray] = []
        for c in range(len(self.vias) + len(self.body_ends)):
            shifts.append(self.carrier_shift(c, shifts))
        return shifts

    def carrier_shift(self, c: int, earlier: Sequence[FloatArray]) -> FloatArray:
        """How far carrier c, a via's centre or a body's translation, moves
        from its best state so that no chain it carries is shorter than
        MIN_TRACK_LENGTH: its end of that chain goes to MIN_TRACK_LENGTH
        from the other end, where that end stays or its carrier leaves it,
        toward where it was drawn, so that the direction comes from the
        drawn geometry and not from what rounding leaves of a chain shrunk
        to nothing. Of two carriers of a chain's ends the later by index,
        a body after every via, moves; one that carries both ends cannot
        lengthen the chain. A chain drawn with both ends on one point aims
        along its end's offset now instead, and one shrunk to exactly that
        point as well keeps it. Zero for most. `earlier` holds the shifts
        of the carriers before c, the only ones c's depends on."""
        for i, end in self._carried_by(c):
            others = [(k, e) for k, e in self.carried[i] if (k, e) != (c, end)]
            if any(k >= c for k, _ in others):
                continue
            points = self.state.member(i, True)[0].copy()
            for k, e in others:
                points[e] += earlier[k]
            other = points[-1 if end == 0 else 0]
            if float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) >= (
                MIN_TRACK_LENGTH
            ):
                continue
            toward: FloatArray = self.state.member(i, False)[0][end] - other
            if not toward.any():
                toward = points[end] - other
            if not toward.any():
                continue
            unit = toward / float(np.linalg.norm(toward))
            return other + MIN_TRACK_LENGTH * unit - points[end]
        return np.zeros(2)
