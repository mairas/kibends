"""One smoothing run, from the KiCad selection to the commit.

The command line and the GUI both call `run_smooth` and present the reports
it hands over; it prints nothing.

`run_smooth` reads the edge, hole and hole-to-hole clearance the options
leave out from the project file (`rules.read_clearances`), reads the
selection, or the whole board as `SmoothOptions.scope` asks (`ScopeOption`;
what it read is called the selection below), and the board once, extracts
the chains, their tracks split at the anchors of the board's vias and
their pads on their centrelines and joined by stubs to those whose copper
they overlap off the anchor (`chain.split_chains`), and cut at every
selected via
that may move, and, if any of them stays fixed, extracts them
again with the chains through that via whole and its copper pinning. A
diff pair's vias never move (`vias.may_move`), so no moving via carries a
paired chain. Selected tracks that form no chain, stray zero-length
tracks, stay on the board as unselected copper, and the chains are
extracted again with them pinning. When a selected via may move and
attraction is on, it finds the ground nets, logs them and classes every via
by them, spreads each moving via from the vias and pads of its net when its
net is a ground net or has a copper zone (`vias.ViaInput.spreads`), and
hands the pairwise term the plated through-hole pads with a
net that take part: every pad of a ground net, and each other one its
net's tracks or zones connect on at least MIN_CONNECTED_LAYERS layers
(`_pair_pad`), those of the footprints that stay as static pads
(`_static_pads`), those of a moving footprint on its holes' walls. With
attraction off nothing is classed, no pad is handed over, and the
optimizer's energy is the one without ground vias. It then builds the
fields, optimizes, simplifies and commits. A coupled section the
run would leave bent too tightly is held as drawn, and the optimizer goes on
in the same run (`optimize.optimize_chains`). A chain whose result equals
its selected tracks, and that shares no split track with a changed chain, is
left out of the commit; nothing is committed when every chain is unchanged
and no via moved. A stub is new copper that hangs off a selected track and
shares its id, so it is committed with that track's chains. A chain the
optimizer shrank under the junction tolerance from a loose end merges into
its pinned end (`commit.collapsed_merged`). A selected arc thus stays an
arc only in a chain left exactly as drawn; simplification merges its
pieces and the optimizer shortens it, so it is nearly always replaced.

With `SmoothOptions.add_free_vias` and attraction on, a selection's run adds
to its vias the free vias within the attraction range of the selection:
centre to centre from a selected via, or from a selected track's copper
edge, only what the user selected counting (`_in_range`). Selected, locked
and diff-pair vias, and those of a group or tuning pattern at any depth,
are never added; the groups are read only when some via is left to judge
(`_free_candidates`). The candidates go into the board's read with the
selected vias that may move, and one is free when no copper of its net but
a zone touches it and a zone of its net reaches it (`_free_vias`); the
rest are dropped before the chains are extracted. A free via touches no
track, so adding it changes no chain, and it moves as a selected stitching
via does. `Scope.added_vias` counts them. One that starts inside a
clearance refuses the run as selected copper does, named as added
(`inside.InsideClearanceError.places`). The commit leaves them out of
KiCad's selection, so a second run measures the range from what the user
selected. A whole-board run adds none.

With `SmoothOptions.move_footprints`, the selected footprints, every
footprint of the board in a whole-board run, are candidates to move as
rigid bodies, as the selected vias are (`footprints`). The chains are
extracted cut at the candidates' pads, whose copper and copper shapes pin
nothing, and the vias' judge and the footprints' take them; a candidate the
footprints' judge fixes pins the chains at its pads again, so they are
extracted and judged again until it fixes none (`_judged`). The bodies'
start is judged by the optimizer's own start check on the problem built
from them (`optimize.start_violations`): each footprint whose copper, hole
or courtyard a place names, against anything but its own, stays fixed with
that place for its reason, both where two start too close, and the run
judges and builds again (`_crowded`), so that the start check that may
refuse the run names no footprint's copper. Each footprint that moves is a
body (`optimize.BodyInput`) of its pads, copper shapes, holes and
courtyards (`snapshot.Courtyard`), rotating unless
`SmoothOptions.rotate_footprints` is off or its field holds its rotation
(`snapshot.Footprint.rotation_held`), and carries the chain ends on
its pads' anchors and connection points, pinned, a junction's all
together, as a moving via carries those on its centre. A pad's outline
keeps its own clearance where it has one, stays in the zones of its net
that connect it, and keeps out of the rule areas that keep out pads.
Each hole is a wall on every copper layer, a footprint with a drilled pad
being read on each (`snapshot.Footprint.drilled`), that keeps the hole
clearance from other copper and hole-to-hole from other holes, and an
unplated hole has a net of its own. Its courtyard on each side keeps
COURTYARD_GAP from every other footprint's there, the moving ones' and
those of every footprint that stays, fixed by a judge or never a candidate,
which are its field (`obstacles.build_courtyard_obstacles`), and pushes
them only within COURTYARD_RANGE beyond it; a footprint without a courtyard
moves with its copper alone. Each of its pads is an outline on its copper
layer's pad layer too (`snapshot.pad_layer`, `optimize.pad_outline`),
which keeps the pad's clearance, or the other pad's where larger, from
every other footprint's pads on that copper layer, whatever their nets,
the moving ones' and those of every footprint that stays, which are its
field (`obstacles.build_pad_obstacles`), and pushes them only within
COURTYARD_RANGE beyond it; there a pair that starts nearer than that
clearance starts, and the bursts take it no nearer, as courtyards that
start within their gap do. After optimizing, each is placed (`place`):
its rotation snapped to 0.1° about its copper's centroid, the ends it carries
on that pose, a pose that rounds to the drawn one leaving it and them as
drawn; simplification sees its copper there, as it sees the moved vias
where they end up, and the reports give its pose (`FootprintReport`), and
the reason of each candidate that stays (`FixedFootprintReport`).
The run checks no clearance of its own after placing: what the snap does is
KiCad's DRC's to report. The commit moves each footprint that moved to its
placement in the run's one commit (`commit.commit_chains`). Without the
switch no footprint is read as a candidate, and a run is as it would be
without footprints selected.

Before optimizing, the optimizer refuses a selection whose drawn copper
starts inside a clearance (`inside`), which raises with nothing committed.
The run checks no clearance of its own after optimizing: what the
optimizer and simplification leave is committed, and the user's KiCad DRC
reports any violation.

Before the commit, which may raise, `run_smooth` hands an `OptimizerReport`
(per-chain, per-pair and per-via figures, termination, abnormal bursts,
the optimize stage's wall time) to its `on_optimized` callback; it returns
a `RunReport`, which adds whether it committed, the `Scope` it read and
the settings file of the board it read (`settings.settings_path`), and
room for what the panel's write of that file did (`RunReport.saved`).
It tells an `on_stage` callback each `Stage` as it begins, and an
`on_progress` callback the optimizer's `Progress`, first at its start as
iteration 0, then after each outer iteration. A caller's `stop`
ends the run before optimizing with nothing changed, or ends the
optimizer with its best state, which goes on to the commit
(`Termination.STOPPED`); a caller's `skip` ends the optimizer's coarse
level and goes on at the next. Positions in reports stay in the board
frame; the `coords.UserFrame` they carry is what messages print positions
in.
"""

import importlib
import math
import secrets
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import partial
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import kipy
import kipy.board
import numpy as np
import shapely
from kipy.errors import ApiError
from kipy.proto.common.envelope_pb2 import ApiStatusCode
from loguru import logger
from shapely.geometry import LineString, Point

from kibends.bursts import DEFAULT_CHORD_TOLERANCE, DEFAULT_SETTINGS, OptimizerSettings
from kibends.chain import (
    NM_PER_MM,
    Chain,
    NmPoint,
    Point2,
    SameNetCopper,
    Segment,
    shared_track_groups,
    split_chains,
    split_locked,
)
from kibends.commit import ViaMove, commit_chains, snapped_path, snapped_points
from kibends.coords import UserFrame
from kibends.energy import (
    EnergyParams,
    FloatArray,
    ObstacleField,
    arc_lengths,
)
from kibends.footprints import (
    FixedFootprint,
    Judged,
    MovableFootprint,
    movable_footprints,
    pad_cuts,
    stays,
)
from kibends.footprints import owned_ends as footprint_ends
from kibends.inside import (
    START_TOLERANCE,
    InsideClearanceError,
    Violation,
    arc_chords,
)
from kibends.members import RigidOutline
from kibends.neighbours import ChainInput
from kibends.obstacles import (
    Board,
    ChainCentreline,
    CompositeField,
    Obstacles,
    board_items,
    build_courtyard_obstacles,
    build_obstacles,
    build_pad_keepouts,
    build_pad_obstacles,
    build_pair_obstacles,
    build_rigid_obstacles,
    build_rigid_stops,
    build_wall_obstacles,
    build_wall_stops,
    hole_net,
    own_net_stops,
    own_net_vias,
    split_via_obstacles,
)
from kibends.optimize import (
    BodyInput,
    Outline,
    Progress,
    StoppedInSetupError,
    courtyard_outline,
    optimize_chains,
    pad_outline,
    rigid_outlines,
    start_violations,
    wall_outline,
)
from kibends.pair_blocks import Hold, PairInput
from kibends.pair_layout import (
    ChainPair,
    ChainPart,
    Layout,
    Pairing,
    coupled_chains,
    cut_parts,
    lay_out,
    pair_up,
)
from kibends.place import Body, Placement, place
from kibends.polylines import measure
from kibends.results import (
    ChainResult,
    PairResult,
    PolylineStats,
    RunResult,
    Termination,
)
from kibends.rules import Clearances, read_clearances
from kibends.settings import Failed, Saved, Unreadable, settings_path
from kibends.simplify import simplify_chains
from kibends.snapshot import (
    COURTYARD_LAYERS,
    FALLBACK_GROUND,
    Arc,
    BoardSnapshot,
    Footprint,
    GroundSource,
    LayerSnapshot,
    Pad,
    PadKind,
    Selection,
    Via,
    ViaZone,
    grouped_ids,
    is_pad_layer,
    pad_copper,
    read_board,
    read_selection,
    read_user_frame,
    read_vias,
)
from kibends.via_moves import MovingVias
from kibends.vias import (
    MovableVia,
    StaticPad,
    StaticVia,
    ViaInput,
    carried_copper,
    chain_cuts,
    may_move,
    movable_vias,
    owned_ends,
    pairs_with,
)

# kipy's 2 s default is too short for reading a large board as text and for
# deleting or creating items on one.
KICAD_TIMEOUT_MS = 30_000
PUSH_TIMEOUT_MS = 600_000
"""How long a commit's push may take. KiCad does most of a commit's work
when it is pushed, and that grows faster than the items changed: on a
board of about 12,500 tracks, pushing 4000 new tracks and vias took 2 s and
8000 took 10 s, deleting them again 2 s and 17 s."""


def client_name() -> str:
    """A name for a run's connections to KiCad, which lets only the client
    that began a commit push it."""
    return f"kibends-{secrets.token_hex(4)}"


def push_board(name: str) -> kipy.board.Board:
    """The board, through a connection of the client `name` that waits
    `PUSH_TIMEOUT_MS` for KiCad's answers, for a commit's push."""
    return open_board(kipy.KiCad(client_name=name, timeout_ms=PUSH_TIMEOUT_MS))


MIN_CONNECTED_LAYERS = 2
"""The copper layers a signal pad's barrel connects, at least, for it to
change layers and take part in the pairwise term, as kistitch counts a
layer change's (`MIN_CONNECTED_LAYERS` in its `returnvia`)."""

PLOT_EXTRA_MESSAGE = (
    "--plot needs matplotlib, which comes with the `plot` extra: "
    "uv tool install --python 3.14 'kibends[plot]'"
)


class NoBoardError(RuntimeError):
    pass


class PlotUnavailableError(RuntimeError):
    pass


class ScopeOption(Enum):
    """What a run is asked to read."""

    SELECTION = "selection"
    BOARD = "board"
    """Every track, arc and via on the board, ignoring the selection."""
    SELECTION_ELSE_BOARD = "selection else board"
    """The selection, or the whole board when nothing is selected."""


@dataclass(frozen=True)
class SmoothOptions:
    params: EnergyParams
    chord_tolerance: float
    dry_run: bool
    plot: Path | None
    edge_clearance: float | None = None
    """mm; None takes the project's Board Setup rule, else the default
    (`rules.read_clearances`)."""
    hole_clearance: float | None = None
    """As `edge_clearance`."""
    hole_to_hole: float | None = None
    """As `edge_clearance`."""
    override_names: Mapping[str, str] = field(default_factory=dict[str, str])
    """What the caller's user gives to override each clearance, by
    `rules.Clearances` field, for the warning about a project rule below its
    default (`rules.read_clearances`)."""
    allow_via_in_pad: bool = False
    """Let a moving via settle inside a pad of its net, which KiCad's DRC
    cannot flag."""
    add_free_vias: bool = False
    """Add the free vias within the attraction range of the selection to
    it (`_free_vias`); ignored with attraction off and in a whole-board
    run."""
    settings: OptimizerSettings = DEFAULT_SETTINGS
    """Its time limit counts from the start of the optimize stage, and
    again each time it ends a coarse level; the final level's covers the
    holds.
    Its settle threshold should be half `chord_tolerance` at most, as
    `present.smooth_options` sets it; the default suits the default tolerance."""
    ground_nets: tuple[str, ...] = ()
    """The ground nets, overriding their detection when not empty
    (`BoardSnapshot.ground_nets`)."""
    scope: ScopeOption = ScopeOption.SELECTION
    move_footprints: bool = False
    """Move each selected footprint, each footprint of the board in a
    whole-board run, that the judge lets move as a rigid body, carrying the
    chain ends on its pads (`footprints.movable_footprints`)."""
    rotate_footprints: bool = True
    """With `move_footprints`, let the footprints rotate as they move; else
    they only translate. A footprint whose field holds its rotation
    (`snapshot.Footprint.rotation_held`) only translates either way."""


class Stage(Enum):
    """A stage of a run, in the order `run_smooth` reports them."""

    READING = "reading"
    OBSTACLES = "obstacles"
    OPTIMIZING = "optimizing"
    SIMPLIFYING = "simplifying"
    COMMITTING = "committing"


STOPPABLE_STAGES = frozenset({Stage.READING, Stage.OBSTACLES, Stage.OPTIMIZING})
"""The stages a caller's `stop` can still end: until simplifying, a stop
keeps the best result so far; from then on nothing is left to stop."""


class ScopeKind(Enum):
    """What a run reads from the board."""

    SELECTION = "selection"
    BOARD = "board"
    """The whole board."""


@dataclass(frozen=True)
class Scope:
    """What a run read: its kind and how many tracks and vias."""

    kind: ScopeKind
    tracks: int
    """Tracks and arcs, those of groups included."""
    vias: int
    """The vias selected, those of groups included, the free ones added
    left out."""
    added_vias: int = 0
    """The free vias added to the selection (`SmoothOptions.add_free_vias`)."""


@dataclass(frozen=True)
class ChainReport:
    net: str
    layer: str
    width: float
    """mm."""
    description: str
    """The chain as the optimizer's and simplification's log lines name it
    (`ChainCentreline.description`)."""
    tracks: int
    """Selected tracks it replaces, counting a track split at a junction or
    at a via's centre in each chain that has a part of it."""
    before: PolylineStats
    after: PolylineStats
    """Of the simplified result, or of the selection when unchanged."""
    rejected_edges: int
    changed: bool
    """False when the result equals the selected tracks and the chain shares
    no track with a changed chain, since a split track is replaced whole:
    then it is neither checked nor committed."""


@dataclass(frozen=True)
class ViaReport:
    """A selected via that may move, and where the run leaves it."""

    id: str
    start: Point2
    end: Point2
    """On KiCad's 1 nm grid, mm."""
    rejected_edges: int

    @property
    def moved(self) -> bool:
        return self.end != self.start


@dataclass(frozen=True)
class FootprintReport:
    """A candidate footprint that may move, and where the run leaves it
    (`place.Placement`). The candidate footprints are the selected ones, or
    every footprint of the board in a whole-board run."""

    reference: str
    start: Point2
    end: Point2
    """Its origin, on KiCad's 1 nm grid, mm."""
    rotation: float
    """Degrees, counterclockwise as KiCad gives angles, a multiple of
    0.1°."""
    angle: float
    """Its orientation after the run, degrees as KiCad gives it."""
    rotates: bool
    """Whether it was let rotate: not where `SmoothOptions.rotate_footprints`
    is off or its field holds its rotation (`snapshot.Footprint.rotation_held`)."""

    @property
    def moved(self) -> bool:
        return self.end != self.start or self.rotation != 0


@dataclass(frozen=True)
class FixedFootprintReport:
    """A candidate footprint that stays, and why (`footprints`). The
    candidate footprints are the selected ones, or every footprint of the
    board in a whole-board run."""

    reference: str
    reason: str


@dataclass(frozen=True)
class PairReport:
    """A differential pair among the selected chains."""

    nets: tuple[str, str]
    layer: str
    gap: float
    """The measured gap its coupled sections keep, their median, mm."""
    skew_before: float
    skew_after: float
    """Length difference of its two tracks, mm."""
    sections: int
    held: int
    """Coupled sections left as they are: their routing, or what same-net
    copper touching them keeps of it, bends too tightly, they are too short
    to move, or the copper around them kept them from rounding a corner
    (`Hold`)."""
    rejected_edges: int


@dataclass(frozen=True)
class OptimizerReport:
    chains: tuple[ChainReport, ...]
    """In the order `chain.split_chains` gives."""
    vias: tuple[ViaReport, ...]
    """The movable vias, in selection order."""
    pairs: tuple[PairReport, ...]
    """The differential pairs among the chains."""
    termination: Termination
    """How the run ended, `Termination.GAVE_UP` also where it converged
    after giving up on the problem before a hold built it again."""
    iterations: int
    """Outer iterations, each giving the problem one burst unless it has
    settled, holds included."""
    before_final_spacing: bool
    """Whether the caller's stop ended the run while the problem ran at a
    coarse spacing; the iteration cap and the time limit end a run only at
    the final spacing."""
    elapsed: float
    """Wall time of the optimize stage, holds included, s."""
    abnormal: tuple[tuple[str, int], ...]
    """The problem, by description, if L-BFGS ended some of its bursts
    abnormally, and how many, before and after any hold."""
    frame: UserFrame
    """The frame to print positions in. The report's positions stay in the
    board frame; its descriptions are text already formatted in this
    frame."""
    footprints: tuple[FootprintReport, ...] = field(default=(), kw_only=True)
    """The candidate footprints that may move: the selected ones, or every
    footprint of the board in a whole-board run, in selection order or
    board order."""
    fixed_footprints: tuple[FixedFootprintReport, ...] = field(default=(), kw_only=True)
    """The candidate footprints that stay: the selected ones, or every
    footprint of the board in a whole-board run, in the order the judges
    fixed them."""


@dataclass(frozen=True)
class RunReport(OptimizerReport):
    committed: bool
    scope: Scope
    settings_path: Path | None = None
    """The settings file of the board the run read, None for a board with
    no project (`settings.settings_path`)."""
    saved: Saved | Unreadable | Failed | None = None
    """What writing the settings to that file did after the commit, None
    when nothing wrote it: `run_smooth` never does, the panel does."""

    @property
    def changes(self) -> bool:
        """Whether some chain changed, or some via or footprint moved:
        whether there is anything to commit."""
        return (
            any(c.changed for c in self.chains)
            or any(v.moved for v in self.vias)
            or any(f.moved for f in self.footprints)
        )


@dataclass(frozen=True)
class _Read:
    """The selection as the board holds it, and its chains and movable vias."""

    selected: list[Segment]
    chains: list[Chain]
    snapshots: dict[str, LayerSnapshot]
    movable: list[MovableVia]
    frame: UserFrame
    """The frame warnings and descriptions give positions in."""
    ground_nets: frozenset[str]
    """Empty when no selected via may move or vias are not paired, as they
    are then not looked for."""
    spreading: frozenset[str]
    """The nets whose moving vias spread (`vias.ViaInput.spreads`): the
    ground nets and every net with a copper zone; empty with no ground
    nets."""
    pad_connections: Mapping[str, frozenset[str]]
    """By pad id, the layers each plated through-hole pad connects on
    (`BoardSnapshot.pad_connections`); read only when the ground nets
    are."""
    arcs: tuple[Arc, ...]
    """The selected arcs, whose segments are among `selected`, as read."""
    scope: Scope
    clearances: Clearances
    pair_gaps: Mapping[str, float]
    """By net, the gap it keeps from the other net of its diff pair
    (`BoardSnapshot.pair_gaps`)."""
    added: frozenset[str]
    """The ids of the free vias the run added (`_free_vias`)."""
    footprints: list[MovableFootprint]
    """The candidate footprints that move: the selected ones, or every
    footprint of the board in a whole-board run, in selection order or board
    order, each with the chain ends it carries."""
    fixed_footprints: tuple[FixedFootprint, ...]
    """The candidate footprints that stay: the selected ones, or every
    footprint of the board in a whole-board run, each with its reason, in
    the order the judges fixed them."""
    pad_zones: Mapping[str, tuple[ViaZone, ...]]
    """By id of each pad of the candidate footprints (the selected ones, or
    every footprint of the board in a whole-board run), the zones of its net
    that connect it (`BoardSnapshot.pad_zones`)."""
    parts: list[ChainPart]
    """The chains' parts (`pair_layout.cut_parts`), which `pairing` pairs."""
    pairing: Pairing
    """The differential pairs among `parts`, and what to say of those that
    do not pair, said once a run's chains are final (`Pairing.log`)."""
    sources: _Sources
    """What the chains and the judges were taken from, to judge again."""


@dataclass(frozen=True)
class _Sources:
    """What a run extracts its chains from and judges its vias and
    footprints by, read once: the selection split into `kept` and `locked`,
    the board as read, the ids of the tracks the run replaces, the selected
    vias, free vias added included, those of them that may move, every via
    of the board, the board's nets, whether the selection forms chains, the
    frame and the chord tolerance."""

    kept: Sequence[Segment]
    locked: Sequence[Segment]
    whole: BoardSnapshot
    replaced: frozenset[str]
    vias: tuple[Via, ...]
    may: Sequence[Via]
    board_vias: Sequence[Via]
    nets: frozenset[str]
    chained: bool
    frame: UserFrame
    chord_tolerance: float


class _Judged(NamedTuple):
    """The final chains, the layers they are extracted over, and which
    vias and footprints move."""

    chains: list[Chain]
    snapshots: dict[str, LayerSnapshot]
    movable: list[MovableVia]
    footprints: list[MovableFootprint]
    fixed: tuple[FixedFootprint, ...]


@dataclass(frozen=True)
class _Built:
    """The optimizer's inputs, their obstacle fields built."""

    whole: list[ChainInput]
    """One per selected chain."""
    parts: list[ChainPart]
    """The selected chains' parts, which `pairs` index."""
    pairs: list[ChainPair]
    layout: Layout
    via_inputs: list[ViaInput]
    """With the selected chains' ends."""
    static: dict[str, StaticVia]
    """The vias standing still, classed (`_static_vias`)."""
    pads: tuple[StaticPad, ...]
    """The plated through-hole pads the pairwise term takes
    (`_static_pads`)."""
    bodies: list[BodyInput]
    """One per moving footprint, with the selected chains' ends."""


@dataclass(frozen=True)
class _Optimized:
    built: _Built
    run: RunResult
    """Once placed, its chains carry their ends on the placements."""
    elapsed: float
    """Wall time of the optimize stage, s."""
    placements: tuple[Placement, ...] = ()
    """One per moving footprint, once placed (`_placed`)."""


@dataclass(frozen=True)
class _Tracks:
    """A coupled section's two tracks as the run leaves them, b running the
    same way as a."""

    a: FloatArray
    b: FloatArray


@dataclass(frozen=True)
class _WholeResult:
    """A selected chain as the optimizer left it, joined from its parts."""

    polyline: FloatArray
    before: PolylineStats
    rejected_edges: int


@dataclass(frozen=True)
class _Outcome:
    """The simplified result and its reports, per selected chain."""

    unsimplified: list[FloatArray]
    simplified: list[FloatArray]
    reports: tuple[ChainReport, ...]
    via_reports: tuple[ViaReport, ...]
    pair_reports: tuple[PairReport, ...]
    footprint_reports: tuple[FootprintReport, ...]


def run_smooth(
    options: SmoothOptions,
    on_optimized: Callable[[OptimizerReport], None] = lambda _report: None,
    *,
    stop: Callable[[], bool] | None = None,
    skip: Callable[[int], bool] | None = None,
    on_stage: Callable[[Stage], None] = lambda _stage: None,
    on_progress: Callable[[Progress], None] | None = None,
) -> RunReport:
    """Smooth the chains selected in KiCad, or the whole board's as
    `options.scope` asks, and, unless dry-running, commit them; a selection's
    run adds what it created to KiCad's selection, but for the free vias it
    added, a whole-board run adds nothing.

    `on_optimized` gets the optimizer's report before the commit, which may
    raise. Raises on failures that leave nothing to report (no board, a bad
    selection, a selection that starts inside a clearance, which
    `inside.InsideClearanceError` names in the run's frame, a refused
    commit).

    `on_stage` hears each `Stage` as it begins, committing only when there
    is something to commit. `stop` is asked after reading and after
    building the obstacles, and through the optimizer
    (`optimize.optimize_chains`): answering true before optimizing, the
    optimizer's setup included, ends the run there, `Termination.STOPPED`
    with nothing changed; while optimizing
    it ends the optimizer with its best state, which the run simplifies and
    commits as any other. `skip` goes to the optimizer, which gives it
    the level it runs at, and where each true answer ends that coarse level
    and goes on at the next (`optimize.optimize_chains`). `on_progress`
    hears where the optimizer stands, first at its start as iteration 0,
    then after each outer iteration, its seconds counted from the optimize
    stage's start.
    """
    if options.plot is not None:
        _require_plot()
    name = client_name()
    board = open_board(kipy.KiCad(client_name=name, timeout_ms=KICAD_TIMEOUT_MS))
    on_stage(Stage.READING)
    settings = settings_path(board.name, board.get_project().path)
    clearances = read_clearances(
        board,
        edge=options.edge_clearance,
        hole=options.hole_clearance,
        hole_to_hole=options.hole_to_hole,
        override_names=options.override_names,
    )
    read = _read(
        board,
        read_user_frame(board),
        clearances,
        scope=options.scope,
        ground_nets=options.ground_nets,
        paired=options.params.attraction > 0.0,
        free_within=(
            options.params.attraction_range if options.add_free_vias else None
        ),
        move_footprints=options.move_footprints,
        chord_tolerance=options.chord_tolerance,
    )
    if stop is not None and stop():
        return _stopped(read, settings)
    on_stage(Stage.OBSTACLES)
    built = _build(read, options)
    while crowded := _crowded(read, built, options):
        read = _rejudged(read, crowded)
        built = _build(read, options)
    read.pairing.log()
    if stop is not None and stop():
        return _stopped(read, settings)
    on_stage(Stage.OPTIMIZING)
    optimized = _optimize(read, built, options, stop, skip, on_progress)
    if optimized is None:
        return _stopped(read, settings)
    optimized = _placed(read, optimized)
    on_stage(Stage.SIMPLIFYING)
    outcome = _simplify_and_report(read, optimized, options)
    run = optimized.run
    if options.plot is not None:
        if read.chains:
            _draw(options.plot, read, optimized, outcome)
        else:
            logger.info("No plot: the selection has no chains to draw")
    on_optimized(
        OptimizerReport(
            outcome.reports,
            outcome.via_reports,
            outcome.pair_reports,
            run.termination,
            run.iterations,
            run.before_final_spacing,
            optimized.elapsed,
            run.abnormal,
            read.frame,
            footprints=outcome.footprint_reports,
            fixed_footprints=_fixed_reports(read),
        )
    )
    return _commit(board, name, read, optimized, outcome, options, on_stage, settings)


def _stopped(read: _Read, settings: Path | None) -> RunReport:
    """The report of a run stopped before optimizing, on the board whose
    settings file is `settings`."""
    return RunReport(
        (),
        (),
        (),
        Termination.STOPPED,
        0,
        False,
        0.0,
        (),
        read.frame,
        committed=False,
        scope=read.scope,
        settings_path=settings,
    )


def _read(
    board: kipy.board.Board,
    frame: UserFrame,
    clearances: Clearances,
    *,
    scope: ScopeOption = ScopeOption.SELECTION,
    ground_nets: Collection[str] = (),
    paired: bool = True,
    free_within: float | None = None,
    move_footprints: bool = False,
    chord_tolerance: float = DEFAULT_CHORD_TOLERANCE,
) -> _Read:
    """Read the selection, or the whole board as `scope` asks, and the
    copper it needs, split it into chains, its tracks split at the vias on
    their centrelines, and judge which of its vias, and with
    `move_footprints` which of its footprints, move (`_judged`), giving
    positions in `frame`. When such a via may move and vias are `paired`,
    find the ground nets, `ground_nets` if given, and name them. With
    `free_within` and `paired`, a selection's run adds the free vias within
    that distance of it, mm, to its vias (`_free_vias`). `chord_tolerance`
    cuts the chains into the parts that pair (`pair_layout.cut_parts`)."""
    match scope:
        case ScopeOption.SELECTION:
            selection = read_selection(board, with_footprints=move_footprints)
        case ScopeOption.BOARD:
            selection = read_board(board, with_footprints=move_footprints)
        case ScopeOption.SELECTION_ELSE_BOARD:
            selection = read_selection(
                board, else_board=True, with_footprints=move_footprints
            )
    selected = selection.segments
    # Locked tracks stay on the board, so they are obstacles or pins like any
    # unselected track.
    replaced = {s.id for s in selected if not s.locked}
    may = [v for v in selection.vias if may_move(v, selection.nets)]
    kept, locked = split_locked(selected)
    candidates = selection.footprints if move_footprints else ()
    # Unselected vias split tracks too, and every extraction below must split
    # the same tracks, so the board's vias are read here, ahead of the rest of
    # the board, and handed to its read.
    board_vias = read_vias(board)
    free_candidates, nets = (
        _free_candidates(board, selection, board_vias, free_within)
        if free_within is not None and paired and not selection.whole_board
        else ([], selection.nets)
    )
    # Selected vias and footprints without tracks that can be modified leave
    # no chains: only the stitching vias among them and the footprints move.
    chained = bool(kept) or not (selection.vias or candidates)
    # A moving via meets the copper of every layer it spans, so a selection
    # holding one, or a candidate that may be added, reads them all. The
    # candidates' contacts and zones come from the same read.
    moves = bool(may or free_candidates)
    whole = BoardSnapshot.read(
        board,
        {s.layer for s in selected if not s.locked},
        [*may, *free_candidates],
        board_vias=board_vias,
        every_copper_layer=moves,
        with_pad_connections=moves and paired,
        selected_footprints=candidates,
    )
    free = _free_vias(free_candidates, whole, frame)
    # A free via touches no track, so adding it changes no chain.
    selection = replace(selection, vias=(*selection.vias, *free), nets=nets)
    may += free
    grounded = bool(may) and paired
    ground = _ground_nets(whole, ground_nets) if grounded else frozenset[str]()
    spreading = ground.union(whole.zone_layers) if ground else ground
    sources = _Sources(
        kept,
        locked,
        whole,
        frozenset(replaced),
        selection.vias,
        may,
        board_vias,
        selection.nets,
        chained,
        frame,
        chord_tolerance,
    )
    judged = _judged(sources, list(whole.footprints.values()))
    parts = cut_parts(judged.chains, chord_tolerance)
    read_scope = Scope(
        ScopeKind.BOARD if selection.whole_board else ScopeKind.SELECTION,
        len({s.id for s in selected}),
        len(selection.vias) - len(free),
        len(free),
    )
    return _Read(
        selected,
        judged.chains,
        judged.snapshots,
        judged.movable,
        frame,
        ground,
        spreading,
        whole.pad_connections,
        selection.arcs,
        read_scope,
        clearances,
        whole.pair_gaps,
        frozenset(v.id for v in free),
        footprints=judged.footprints,
        fixed_footprints=judged.fixed,
        pad_zones=whole.pad_zones,
        parts=parts,
        pairing=pair_up([p.chain for p in parts], chord_tolerance),
        sources=sources,
    )


def _judged(
    sources: _Sources,
    candidates: Sequence[Footprint],
    fixed: Sequence[FixedFootprint] = (),
) -> _Judged:
    """The chains of `sources` and which of its vias and of the footprint
    `candidates` move, the judges brought to one fixed point; `fixed` are
    the footprints fixed already, which lead the result's.

    The chains are extracted cut at every via that may move and at the
    candidates' pads, and each judge takes them: the vias' (`movable_vias`)
    and the footprints' (`footprints.movable_footprints`). A candidate it
    fixes pins the chains at its pads again, so they are extracted and
    judged again until no candidate is fixed; the candidates only shrink.
    The vias are judged on the last extraction. Only then is the copper
    final: a moving via's copper must not hold the chains it carries where
    they leave it, nor a moving footprint's, and the chains through a via
    that stays end there no more, so they are extracted once more, cut at
    the moving vias' copper and the moving footprints' pads alone, when a
    via stays; the selected tracks no chain takes then pin them as
    unselected copper (`_leave_out`). The ends each mover carries are taken
    from those chains, and each end a footprint carries is pinned, as the
    optimizer takes it (`optimize.BodyInput.ends`): a junction's on a
    moving pad too, all its branches carried together, as a moving via
    carries a junction's ends on its centre."""
    s = sources
    snapshots = _slices(s.whole, s.replaced)
    staying = list(fixed)
    moving_footprints = list(candidates)
    while True:
        ids = {f.id for f in moving_footprints}
        notes: list[str] = []
        chains = (
            _extract_chains(
                s.kept,
                s.locked,
                snapshots,
                s.may,
                ids,
                s.vias,
                s.board_vias,
                s.frame,
                notes.append,
            )
            if s.chained
            else []
        )
        # The chain ends a via would carry are known only now: the copper
        # that pins, read above, decides where loops are cut and which ends
        # join a track, though an end on a via's centre stays there in every
        # extraction (`chain.split_chains`).
        movable = movable_vias(
            s.vias,
            s.whole.via_copper.contacts(carried_copper(s.vias, chains)),
            chains,
            frame=s.frame,
            zones=s.whole.via_zones,
            nets=s.nets,
        )
        judged = (
            movable_footprints(
                moving_footprints,
                chains,
                snapshots,
                vias=s.vias,
                nets=s.nets,
                coupled=_coupled(chains, s.chord_tolerance),
            )
            if moving_footprints
            else Judged([], [])
        )
        staying += judged.fixed
        if not judged.fixed:
            break
        moving_footprints = [m.footprint for m in judged.movable]
    moving = [m.via for m in movable]
    if s.chained and {v.id for v in moving} != {v.id for v in s.may}:
        notes = []
        chains = _extract_chains(
            s.kept,
            s.locked,
            snapshots,
            moving,
            ids,
            s.vias,
            s.board_vias,
            s.frame,
            notes.append,
        )
    chains, snapshots = _leave_out(
        _Extracted(s.kept, s.locked, snapshots, chains, notes),
        s.whole,
        s.replaced,
        moving,
        ids,
        s.vias,
        s.frame,
    )
    # Extracting again may order the chains differently, and leaves the
    # chains through a via that stays whole; an end it owns stays pinned.
    owned = owned_ends(s.vias, chains)
    movable = [replace(m, ends=owned[m.via.id]) for m in movable]
    carried = footprint_ends(ids, chains, snapshots)
    footprints = [MovableFootprint(f, carried[f.id]) for f in moving_footprints]
    return _Judged(
        _carried_pinned(chains, footprints),
        snapshots,
        movable,
        footprints,
        tuple(staying),
    )


def _coupled(chains: Sequence[Chain], chord_tolerance: float) -> frozenset[int]:
    """The `chains` that hold a coupled section
    (`pair_layout.coupled_chains`), found without a word (`Pairing.log`)."""
    parts = cut_parts(chains, chord_tolerance)
    pairing = pair_up([p.chain for p in parts], chord_tolerance)
    return coupled_chains(parts, pairing.found)


def _carried_pinned(
    chains: Sequence[Chain], footprints: Sequence[MovableFootprint]
) -> list[Chain]:
    """`chains` with each end one of `footprints` carries pinned."""
    ends: dict[int, set[int]] = {}
    for f in footprints:
        for end in f.ends:
            ends.setdefault(end.chain, set()).add(-1 if end.last else 0)
    pinned: list[Chain] = []
    for k, chain in enumerate(chains):
        if k not in ends:
            pinned.append(chain)
            continue
        pins = list(chain.pinned)
        for end in ends[k]:
            pins[end] = True
        pinned.append(replace(chain, pinned=tuple(pins)))
    return pinned


def _rejudged(read: _Read, crowded: Sequence[FixedFootprint]) -> _Read:
    """`read` judged again with the footprints `crowded` fixed too."""
    gone = {f.footprint.id for f in crowded}
    judged = _judged(
        read.sources,
        [m.footprint for m in read.footprints if m.footprint.id not in gone],
        [*read.fixed_footprints, *crowded],
    )
    tolerance = read.sources.chord_tolerance
    parts = cut_parts(judged.chains, tolerance)
    return replace(
        read,
        chains=judged.chains,
        snapshots=judged.snapshots,
        movable=judged.movable,
        footprints=judged.footprints,
        fixed_footprints=judged.fixed,
        parts=parts,
        pairing=pair_up([p.chain for p in parts], tolerance),
    )


def _free_candidates(
    board: kipy.board.Board,
    selection: Selection,
    board_vias: Sequence[Via],
    within: float,
) -> tuple[list[Via], frozenset[str]]:
    """The vias of `board_vias` within `within` of `selection` (`_in_range`),
    mm, that may move and are neither selected nor in a group or tuning
    pattern (`snapshot.grouped_ids`), and the board's net names, which tell
    its diff pairs: the selection's, else read when some via is in range.
    The groups are read only when some via is left to judge."""
    chosen = {v.id for v in selection.vias}
    in_range = _in_range(selection, within)
    near = [
        v for v in board_vias if v.id not in chosen and not v.locked and in_range(v)
    ]
    if not near:
        return [], selection.nets
    nets = selection.nets or frozenset(n.name for n in board.get_nets())
    near = [v for v in near if may_move(v, nets)]
    grouped = grouped_ids(board) if near else frozenset[str]()
    return [v for v in near if v.id not in grouped], nets


def _in_range(selection: Selection, within: float) -> Callable[[Via], bool]:
    """Whether a via's centre lies within `within` of the centre of a
    selected via, as attraction measures, or of a selected track's copper
    edge, mm. A track is measured only when the via lies in its box grown
    by its half width and `within`, so a via far from the selection costs
    comparisons of numbers alone."""
    reach = within * NM_PER_MM
    # A nanometre of slack keeps rounding from losing a via the distance
    # would count.
    boxes = [(s, s.width / 2 + reach + 1) for s in selection.segments]
    boxed = [
        (
            s,
            min(s.start[0], s.end[0]) - grow,
            min(s.start[1], s.end[1]) - grow,
            max(s.start[0], s.end[0]) + grow,
            max(s.start[1], s.end[1]) + grow,
        )
        for s, grow in boxes
    ]

    def near(via: Via) -> bool:
        if any(math.dist(via.position, v.position) <= within for v in selection.vias):
            return True
        x, y = via.position[0] * NM_PER_MM, via.position[1] * NM_PER_MM
        centre = Point(x, y)
        return any(
            x0 <= x <= x1
            and y0 <= y <= y1
            and LineString([s.start, s.end]).distance(centre) - s.width / 2 <= reach
            for s, x0, y0, x1, y1 in boxed
        )

    return near


def _free_vias(
    candidates: Sequence[Via], whole: BoardSnapshot, frame: UserFrame
) -> list[Via]:
    """The `candidates` that are free: no copper of their net but a zone
    touches them, and some zone of their net reaches them, by `whole`'s read
    of them. Each is logged at its position in `frame`."""
    free = [
        v for v in candidates if not whole.via_contacts[v.id] and whole.via_zones[v.id]
    ]
    for via in free:
        logger.debug(f"Added free via {via.id} at {frame.point(via.position)}")
    return free


def _slices(
    whole: BoardSnapshot, replaced: Collection[str]
) -> dict[str, LayerSnapshot]:
    """Each layer of `whole` without the tracks `replaced`."""
    return {layer: whole.slice(layer, replaced) for layer in sorted(whole.layers)}


class _Extracted(NamedTuple):
    """An extraction: what it took and gave, and its lines on what it left
    out."""

    kept: Sequence[Segment]
    locked: Sequence[Segment]
    snapshots: dict[str, LayerSnapshot]
    chains: list[Chain]
    notes: Sequence[str]


def _leave_out(
    extracted: _Extracted,
    whole: BoardSnapshot,
    replaced: Collection[str],
    moving: Sequence[Via],
    footprints: Collection[str],
    selected: Sequence[Via],
    frame: UserFrame,
) -> tuple[list[Chain], dict[str, LayerSnapshot]]:
    """The final chains and the layers they are extracted over. The selected
    tracks no chain of `extracted` took are taken out of the `replaced`
    ones and stay on the board as unselected copper, which pins and blocks
    the chains as any other does, and the chains are extracted again, cut
    at the vias `moving` among the `selected` ones and at the pads of the
    footprints `footprints`, by id; the extraction's notes on them are
    logged."""
    kept, locked, snapshots, chains, notes = extracted
    left_out = {s.id for s in kept} - {i for c in chains for i in c.segment_ids}
    if not left_out:
        return chains, snapshots
    for note in notes:
        logger.debug(note)
    still = [s for s in kept if s.id not in left_out]
    snapshots = _slices(whole, {*replaced} - left_out)
    if not still:
        return [], snapshots
    return (
        _extract_chains(
            still,
            locked,
            snapshots,
            moving,
            footprints,
            selected,
            whole.vias,
            frame,
            logger.debug,
        ),
        snapshots,
    )


def _ground_nets(whole: BoardSnapshot, given: Collection[str]) -> frozenset[str]:
    """The ground nets `whole.ground_nets` finds, logged with where they come
    from, warning of each of `given` without copper."""
    for net in sorted(set(given) - whole.copper_nets):
        logger.warning(
            f"Ground net {net} has no zones, vias or pads on the board; "
            "check --ground-nets"
        )
    found = whole.ground_nets(given)
    names = " and ".join(sorted(found.nets))
    noun = "Ground net" if len(found.nets) == 1 else "Ground nets"
    match found.source:
        case GroundSource.GIVEN:
            logger.info(f"{noun} {names}, as given")
        case GroundSource.INNER_ZONES:
            logger.info(f"{noun} {names}: zones on at least two inner layers")
        case GroundSource.FALLBACK:
            logger.info(
                f"{noun} {names}: no net has zones on at least two inner layers"
            )
        case GroundSource.NONE:
            logger.info(
                "No ground nets: no net has zones on at least two inner layers and "
                f"{FALLBACK_GROUND} has no zones, vias or pads"
            )
    return found.nets


def _build(read: _Read, options: SmoothOptions) -> _Built:
    """The optimizer's inputs for the chains, vias and footprints of
    `read`."""
    moving = {m.via.id for m in read.movable}
    clearances = read.clearances
    # Every field of the run shares the board's items, read once, without
    # the copper that moves.
    board = board_items(read.snapshots.values(), moving | _footprint_copper(read))
    whole = _chain_inputs(read.chains, read.snapshots, clearances, board, read.frame)
    parts, pairs = read.parts, read.pairing.found

    def section_field(
        layer: str, a: ChainCentreline, b: ChainCentreline, gap: float
    ) -> ObstacleField:
        return build_pair_obstacles(
            read.snapshots[layer],
            a,
            b,
            gap,
            edge_clearance=clearances.edge,
            hole_clearance=clearances.hole,
            board=board,
        )

    layout = lay_out(whole, parts, pairs, section_field)
    # One classing of the vias standing still both splits the moving vias'
    # fields and gives the pairwise term its vias.
    static = _static_vias(read.snapshots, moving, read.ground_nets)
    via_inputs = _via_inputs(
        read.movable,
        board,
        options,
        clearances,
        read.ground_nets,
        read.spreading,
        static,
    )
    pads = _static_pads(
        read.snapshots,
        read.pad_connections,
        read.ground_nets,
        {m.footprint.id for m in read.footprints},
    )
    bodies = _bodies(read, board, options)
    return _Built(whole, parts, pairs, layout, via_inputs, static, pads, bodies)


def _footprint_copper(read: _Read) -> set[str]:
    """The ids of the pads and copper shapes of `read`'s moving
    footprints."""
    return {
        i
        for m in read.footprints
        for i in (*m.footprint.pad_ids, *m.footprint.shape_ids)
    }


def _bodies(read: _Read, board: Board, options: SmoothOptions) -> list[BodyInput]:
    """One optimizer input per moving footprint of `read`, carrying the
    chain ends it carries, rotating as `options` say: an outline of each of
    its pads and copper shapes on each layer read, in its field over
    `board`'s items, which hold no moving copper. A pad's keeps its own
    clearance where it has one, stays in the zones of its net that connect
    it, is stopped by its net's vias standing still and keeps out of the
    rule areas keeping out pads (`obstacles.build_pad_keepouts`); outlines
    of one layer, net and clearance share a field. Each pad is an outline
    on its layer's pad layer too (`optimize.pad_outline`), whose field is
    the pads there of every footprint that does not move, one per layer and
    clearance. Each of its pads'
    holes is an outline on each layer read too, its wall
    (`optimize.wall_outline`), of its pad's net if plated, else of its own
    (`obstacles.hole_net`), counting the other holes on the first layer
    read alone. Its courtyard on each side is an outline too
    (`optimize.courtyard_outline`), whose field is the courtyards there of
    every footprint that does not move."""
    clearances = read.clearances
    courtyards = read.sources.whole.courtyards
    moving_ids = {m.footprint.id for m in read.footprints}
    yard_fields = {
        layer: build_courtyard_obstacles(
            c for c in courtyards if c.layer == layer and c.footprint not in moving_ids
        )
        for layer in {c.layer for c in courtyards}
    }
    fields: dict[tuple[str, str, float | None], Obstacles] = {}
    stops: dict[tuple[str, str], Obstacles | None] = {}
    keepouts = {
        layer: build_pad_keepouts(snapshot)
        for layer, snapshot in read.snapshots.items()
    }

    def field(snapshot: LayerSnapshot, net: str, own: float | None) -> Obstacles:
        key = (snapshot.layer, net, own)
        if key not in fields:
            fields[key] = build_rigid_obstacles(
                snapshot,
                net,
                clearance=own,
                edge_clearance=clearances.edge,
                hole_clearance=clearances.hole,
                board=board,
            )
        return fields[key]

    pad_fields: dict[tuple[str, float], Obstacles] = {}

    def pads_field(snapshot: LayerSnapshot, clearance: float) -> Obstacles:
        key = (snapshot.layer, clearance)
        if key not in pad_fields:
            pad_fields[key] = build_pad_obstacles(snapshot, clearance, moving_ids)
        return pad_fields[key]

    def stopping(snapshot: LayerSnapshot, net: str) -> Obstacles | None:
        key = (snapshot.layer, net)
        if key not in stops:
            stops[key] = build_rigid_stops(snapshot, net, board=board)
        return stops[key]

    counting = next(iter(read.snapshots), None)
    wall_fields: dict[tuple[str, str, bool], Obstacles] = {}
    wall_stops: dict[str, Obstacles | None] = {}

    def walls(pad: Pad) -> list[Outline]:
        """The walls of `pad`'s hole on each layer read."""
        plated = pad.kind is not PadKind.NPTH
        net = pad.net if plated else hole_net(pad.id)
        found: list[Outline] = []
        for layer, snapshot in read.snapshots.items():
            first = layer == counting
            key = (layer, net, plated)
            if key not in wall_fields:
                wall_fields[key] = build_wall_obstacles(
                    snapshot,
                    net,
                    plated=plated,
                    holes=first,
                    hole_clearance=clearances.hole,
                    hole_to_hole=clearances.hole_to_hole,
                    board=board,
                )
            if first and plated and net not in wall_stops:
                wall_stops[net] = build_wall_stops(
                    snapshot,
                    net,
                    hole_clearance=clearances.hole,
                    hole_to_hole=clearances.hole_to_hole,
                    board=board,
                )
            found.append(
                wall_outline(
                    pad,
                    net,
                    layer,
                    wall_fields[key],
                    hole_clearance=clearances.hole,
                    hole_to_hole=clearances.hole_to_hole if first else None,
                    stops=wall_stops.get(net) if first and plated else None,
                    pair=_pair_pad(
                        pad, snapshot, read.pad_connections, read.ground_nets
                    )
                    if first
                    else None,
                )
            )
        return found

    bodies: list[BodyInput] = []
    for moving in read.footprints:
        fp = moving.footprint
        outlines: list[Outline] = []
        for layer, snapshot in read.snapshots.items():
            for pad in snapshot.pads:
                if pad.owner != fp.id or pad.shape is None:
                    continue
                own = pad.clearance_override
                clearance = snapshot.clearance(pad.net) if own is None else own
                pad_field: ObstacleField = field(snapshot, pad.net, own)
                kept_out = keepouts[layer]
                if kept_out is not None:
                    pad_field = CompositeField([pad_field, kept_out])
                outlines += [
                    Outline(
                        f"pad {pad.name}",
                        pad.net,
                        layer,
                        pad_copper(pad).shape,
                        clearance,
                        pad_field,
                        own_clearance=own is not None,
                        zones=read.pad_zones.get(pad.id, ()),
                        own_net=stopping(snapshot, pad.net),
                        pad=True,
                    ),
                    pad_outline(
                        pad, fp.id, layer, clearance, pads_field(snapshot, clearance)
                    ),
                ]
            outlines += [
                Outline(
                    g.description,
                    g.net,
                    layer,
                    g.geometry,
                    snapshot.clearance(g.net),
                    field(snapshot, g.net, None),
                )
                for g in snapshot.graphics
                if g.owner == fp.id
            ]
        drilled = {
            p.id: p
            for snapshot in read.snapshots.values()
            for p in snapshot.pads
            if p.owner == fp.id and p.drill > 0
        }
        outlines += [wall for pad in drilled.values() for wall in walls(pad)]
        outlines += [
            courtyard_outline(c, yard_fields[c.layer])
            for c in courtyards
            if c.footprint == fp.id
        ]
        rotates = options.rotate_footprints and not fp.rotation_held
        bodies.append(
            BodyInput(fp.reference, tuple(outlines), moving.ends, rotates, fp.id)
        )
    return bodies


def _crowded(
    read: _Read, built: _Built, options: SmoothOptions
) -> list[FixedFootprint]:
    """The moving footprints of `read` whose copper or hole starts inside
    a clearance, or whose courtyard starts overlapping another's, by the
    start check of the problem `built` makes (`optimize.start_violations`),
    each fixed for the first place it names in its copper, hole or
    courtyard, against anything but its own: both, where two start too
    close. The reason quotes the place, which names the other footprint's
    copper, hole or courtyard."""
    if not built.bodies:
        return []
    layout = built.layout
    found = start_violations(
        layout.inputs,
        options.params,
        options.settings,
        _laid_out_vias(layout, built.via_inputs),
        hole_clearance=read.clearances.hole,
        hole_to_hole=read.clearances.hole_to_hole,
        pair_gaps=read.pair_gaps,
        pairs=layout.sections,
        bodies=_laid_out_bodies(layout, built.bodies),
        allow_via_in_pad=options.allow_via_in_pad,
        static_vias=tuple(built.static.values()),
        static_pads=built.pads,
        arc_chords=arc_chords(read.arcs),
    )
    courtyards = {c.description for c in read.sources.whole.courtyards}
    holes = [
        {o.description for o in body.outlines if o.wall is not None}
        for body in built.bodies
    ]
    first: dict[int, str] = {}
    for violation in found:
        for b in violation.bodies:
            if violation.subject in courtyards:
                what = "its courtyard starts overlapping another's"
            elif holes[b] & {violation.subject, violation.obstacle}:
                what = "its hole starts inside a clearance"
            else:
                what = "its copper starts inside a clearance"
            first.setdefault(b, f"{what} {violation.describe(read.frame)}")
    return [
        stays(read.footprints[b].footprint, reason)
        for b, reason in sorted(first.items())
    ]


def _optimize(
    read: _Read,
    built: _Built,
    options: SmoothOptions,
    stop: Callable[[], bool] | None,
    skip: Callable[[int], bool] | None,
    on_progress: Callable[[Progress], None] | None,
) -> _Optimized | None:
    """Optimize the chains of `read` from what `_build` made of them; None
    if `stop` ended the optimizer's setup."""
    layout = built.layout
    logger.info(
        _optimizing(
            len(read.chains),
            len(layout.diff_pairs),
            len(read.movable),
            len(read.footprints),
        )
    )
    started = monotonic()
    try:
        run = optimize_chains(
            layout.inputs,
            options.params,
            options.settings,
            vias=_laid_out_vias(layout, built.via_inputs),
            hole_clearance=read.clearances.hole,
            hole_to_hole=read.clearances.hole_to_hole,
            pair_gaps=read.pair_gaps,
            pairs=layout.sections,
            bodies=_laid_out_bodies(layout, built.bodies),
            allow_via_in_pad=options.allow_via_in_pad,
            clock=monotonic,
            started=started,
            static_vias=tuple(built.static.values()),
            static_pads=built.pads,
            to_hold=_bent_too_tightly,
            stop=stop,
            skip=skip,
            on_progress=on_progress,
            arc_chords=arc_chords(read.arcs),
        )
    except InsideClearanceError as e:
        narrowed = InsideClearanceError(_at_tracks(e.violations, read.selected))
        raise narrowed.in_frame(read.frame, read.added) from None
    except StoppedInSetupError:
        return None
    _log_gave_up(run.gave_up)
    elapsed = monotonic() - started
    return _Optimized(built, run, elapsed)


def _at_tracks(
    violations: Iterable[Violation], selected: Sequence[Segment]
) -> list[Violation]:
    """`violations` with each chain or section among their ids narrowed from
    all its tracks, of the `selected`, to the one nearest the place
    (`_nearest_tracks`)."""
    by_id: dict[str, list[Segment]] = defaultdict(list)
    for segment in selected:
        by_id[segment.id].append(segment)
    return [
        replace(
            v,
            subject_ids=_nearest_tracks(v.subject_ids, by_id, v.at),
            obstacle_ids=_nearest_tracks(v.obstacle_ids, by_id, v.at),
        )
        for v in violations
    ]


def _nearest_tracks(
    ids: tuple[str, ...], selected: Mapping[str, Sequence[Segment]], at: Point2
) -> tuple[str, ...]:
    """Of the tracks among `ids`, one item's, the one of each net nearest
    `at`, mm, the first of several as near: one of a chain, one of each of
    a section's two. A stub's place gives the track it hangs off, whose id
    it has. An id of none of the `selected` tracks, by id, is another
    item's and stays."""
    nearest: dict[str, tuple[float, str]] = {}
    others: list[str] = []
    for i in ids:
        if i not in selected:
            others.append(i)
            continue
        for segment in selected[i]:
            distance = _distance_to(segment, at)
            if segment.net not in nearest or distance < nearest[segment.net][0]:
                nearest[segment.net] = (distance, i)
    return (*others, *(i for _, i in nearest.values()))


def _distance_to(segment: Segment, at: Point2) -> float:
    """How far `at` is from the centreline of `segment`, mm."""
    ends = [(x / NM_PER_MM, y / NM_PER_MM) for x, y in (segment.start, segment.end)]
    return float(LineString(ends).distance(Point(at)))


def _placed(read: _Read, optimized: _Optimized) -> _Optimized:
    """`optimized` with each moving footprint of `read` placed
    (`place.place`), the chain ends it carries on its placement, its rotation
    snapped about its copper, its courtyard, its pads on their pad layers
    and its holes' walls left out."""
    built, run = optimized.built, optimized.run
    layout = built.layout
    pads = {p.id: p for snapshot in read.snapshots.values() for p in snapshot.pads}
    bodies = [
        Body(
            m.footprint,
            shapely.union_all(
                [
                    o.geometry
                    for o in given.outlines
                    if o.layer not in COURTYARD_LAYERS
                    and not is_pad_layer(o.layer)
                    and o.wall is None
                ]
            ),
            frozenset(_nm(pads[i].position) for i in m.footprint.pad_ids if i in pads),
            laid_out.ends,
            pose,
        )
        for m, given, laid_out, pose in zip(
            read.footprints,
            built.bodies,
            _laid_out_bodies(layout, built.bodies),
            run.bodies,
            strict=True,
        )
    ]
    placements, polylines = place(
        bodies,
        [c.polyline for c in run.chains],
        [given.centreline.points for given in layout.inputs],
    )
    chains = tuple(
        replace(c, polyline=p) for c, p in zip(run.chains, polylines, strict=True)
    )
    return replace(
        optimized, run=replace(run, chains=chains), placements=tuple(placements)
    )


def _nm(p: Point2) -> NmPoint:
    return round(p[0] * NM_PER_MM), round(p[1] * NM_PER_MM)


def _log_gave_up(gave_up: Sequence[tuple[str, int]]) -> None:
    for description, streak in gave_up:
        logger.debug(
            f"Gave up on {description} after {streak} abnormal optimizer bursts "
            "in a row; they keep their best shapes"
        )


def _bent_too_tightly(results: Sequence[PairResult]) -> list[int]:
    """The sections the run moved but could not keep within the bend-radius
    limit, by index: the copper around them kept them from rounding a
    corner too tightly. Each logged at debug."""
    held: list[int] = []
    for k, result in enumerate(results):
        bend = result.bend
        if result.block.held or bend is None or not bend.too_tight:
            continue
        given = result.block.given
        logger.debug(
            f"Kept {given.a.description} and {given.b.description} as they are: "
            f"{Hold.CROWDING.value} (a radius of {bend.radius:.3f} mm); "
            "holding them and going on"
        )
        held.append(k)
    return held


def _simplify_and_report(
    read: _Read, optimized: _Optimized, options: SmoothOptions
) -> _Outcome:
    """Simplify the optimizer's chains and the coupled sections' tracks
    together, join them into the selected chains and report on those."""
    run, layout = optimized.run, optimized.built.layout
    via_reports = _via_reports(read.movable, run)
    tracks = _section_tracks(layout.sections, run.pairs)
    chains, final_tracks = _simplify(
        optimized, tracks, via_reports, options, read.clearances, read.pair_gaps
    )
    unsimplified = layout.whole_polylines(
        [c.polyline for c in run.chains], [(t.a, t.b) for t in tracks]
    )
    simplified = layout.whole_polylines(chains, final_tracks)
    spacing = options.settings.spacing
    reports = _chain_reports(
        read.chains,
        optimized.built.whole,
        _whole_results(optimized, unsimplified, spacing),
        simplified,
        spacing,
    )
    pair_reports = _pair_reports(optimized, chains, final_tracks)
    return _Outcome(
        unsimplified,
        simplified,
        reports,
        via_reports,
        pair_reports,
        _footprint_reports(optimized.placements, optimized.built.bodies),
    )


def _footprint_reports(
    placements: Sequence[Placement], bodies: Sequence[BodyInput]
) -> tuple[FootprintReport, ...]:
    """A report on each of `placements`, of the `bodies` in their order."""
    return tuple(
        FootprintReport(
            p.footprint.reference,
            _mm(p.footprint.position),
            _mm(p.position),
            p.rotation,
            p.angle,
            b.rotates,
        )
        for p, b in zip(placements, bodies, strict=True)
    )


def _fixed_reports(read: _Read) -> tuple[FixedFootprintReport, ...]:
    return tuple(
        FixedFootprintReport(f.footprint.reference, f.reason)
        for f in read.fixed_footprints
    )


def _mm(p: NmPoint) -> Point2:
    return p[0] / NM_PER_MM, p[1] / NM_PER_MM


def _commit(
    board: kipy.board.Board,
    name: str,
    read: _Read,
    optimized: _Optimized,
    outcome: _Outcome,
    options: SmoothOptions,
    on_stage: Callable[[Stage], None],
    settings: Path | None,
) -> RunReport:
    """Commit the changed chains, moved vias and moved footprints unless
    dry-running, telling `on_stage` before committing, and push the commit through a
    connection of the client `name` that waits longer (`push_board`). The
    report names `settings` as the board's settings file."""
    run = optimized.run

    def report(*, committed: bool = False) -> RunReport:
        return RunReport(
            outcome.reports,
            outcome.via_reports,
            outcome.pair_reports,
            run.termination,
            run.iterations,
            run.before_final_spacing,
            optimized.elapsed,
            run.abnormal,
            read.frame,
            committed,
            read.scope,
            settings,
            footprints=outcome.footprint_reports,
            fixed_footprints=_fixed_reports(read),
        )

    if options.dry_run or not report().changes:
        return report()
    changed = [
        (chain, polyline)
        for chain, polyline, r in zip(
            read.chains, outcome.simplified, outcome.reports, strict=True
        )
        if r.changed
    ]
    moves = [
        ViaMove(m.via, r.end)
        for m, r in zip(read.movable, outcome.via_reports, strict=True)
        if r.moved
    ]
    on_stage(Stage.COMMITTING)
    commit_chains(
        board,
        changed,
        read.selected,
        read.arcs,
        moves,
        [p for p in optimized.placements if p.moved],
        select=read.scope.kind is ScopeKind.SELECTION,
        unselected=read.added,
        push_board=push_board(name),
    )
    return report(committed=True)


def _optimizing(chains: int, pairs: int, vias: int, footprints: int = 0) -> str:
    message = f"Optimizing {chains} chain{'' if chains == 1 else 's'}"
    if pairs:
        message += f", {pairs} differential pair{'' if pairs == 1 else 's'} among them"
    movers = [
        f"{count} moving {noun}{'' if count == 1 else 's'}"
        for count, noun in ((vias, "via"), (footprints, "footprint"))
        if count
    ]
    if not movers:
        return message
    *first, last = [message, *movers]
    return f"{', '.join(first)} and {last}"


def _extract_chains(
    kept: Sequence[Segment],
    locked: Sequence[Segment],
    snapshots: Mapping[str, LayerSnapshot],
    moving: Sequence[Via],
    footprints: Collection[str],
    selected: Sequence[Via],
    board_vias: Sequence[Via],
    frame: UserFrame,
    left_out: Callable[[str], None],
) -> list[Chain]:
    """The chains of the selection split into `kept` and `locked`, held by
    the same-net copper of their layers but the vias `moving` and the pads
    and copper shapes of the footprints `footprints`, by id: pinned where
    it touches them, or, for a pad or a via, pinned on its anchor. Its
    tracks are split at the anchors of the `board_vias` and the pads on
    their centrelines, and get stubs to those whose copper their copper
    overlaps off the anchor (`chain.split_chains`). The vias `moving` cut
    the chains through their centres instead, and carry the ends they own
    among the `selected` ones; the footprints' pads cut them at their
    anchors and connection points, and the footprints carry the ends there
    (`footprints.pad_cuts`). Each piece that forms no chain is said to
    `left_out`."""
    ids = {v.id for v in moving}

    def copper(layer: str, net: str) -> list[SameNetCopper]:
        snapshot = snapshots[layer]
        if ids or footprints:
            snapshot = replace(
                snapshot,
                vias=tuple(v for v in snapshot.vias if v.id not in ids),
                pads=tuple(p for p in snapshot.pads if p.owner not in footprints),
                graphics=tuple(
                    g for g in snapshot.graphics if g.owner not in footprints
                ),
            )
        return snapshot.same_net_copper(net)

    return split_chains(
        kept,
        locked,
        copper,
        frame=frame,
        left_out=left_out,
        cuts=pad_cuts(footprints, snapshots, chain_cuts(moving, selected)),
        vias=board_vias,
        via_tolerance=START_TOLERANCE,
    )


def _chain_inputs(
    chains: Sequence[Chain],
    snapshots: Mapping[str, LayerSnapshot],
    clearances: Clearances,
    board: Board,
    frame: UserFrame,
) -> list[ChainInput]:
    """One optimizer input per chain, over its layer's items in `board`,
    without the board's moving vias, which the optimizer adds where they
    are; chains of one layer, net and width share a field. Descriptions
    give positions in `frame`."""
    fields: dict[tuple[str, str, float], Obstacles] = {}
    inputs: list[ChainInput] = []
    for chain in chains:
        snapshot = snapshots[chain.layer]
        key = (chain.layer, chain.net, chain.width)
        if key not in fields:
            fields[key] = _static_field(snapshot, chain, clearances, board)
        centreline = ChainCentreline(
            f"{chain.net} on {chain.layer} from {frame.point(chain.points[0])}",
            chain.net,
            chain.width,
            snapshot.clearance(chain.net),
            np.array(chain.points),
            chain.weighs_as,
            chain.segment_ids,
        )
        inputs.append(
            ChainInput(
                centreline,
                chain.layer,
                np.array(chain.pinned),
                fields[key],
                held=chain.held,
                free_ends=chain.loose_inside,
            )
        )
    return inputs


def _static_field(
    snapshot: LayerSnapshot,
    chain: Chain,
    clearances: Clearances,
    board: Board,
) -> Obstacles:
    """The obstacles of `chain`'s net and width on `snapshot`'s layer, of
    `board`'s items."""
    return build_obstacles(
        snapshot,
        chain.net,
        chain.width,
        edge_clearance=clearances.edge,
        hole_clearance=clearances.hole,
        board=board,
    )


def _via_inputs(
    movable: Sequence[MovableVia],
    board: Board,
    options: SmoothOptions,
    clearances: Clearances,
    ground: Collection[str],
    spreading: Collection[str],
    static: Mapping[str, StaticVia],
) -> list[ViaInput]:
    """One optimizer input per movable via, its field over every layer of
    `board`, without the board's moving vias, which the optimizer adds
    where they are, and without the vias of `static`, by id, that it pairs
    with among the `ground` nets (`vias.pairs_with`), which are its
    `static_vias`; it spreads when its net is among the `spreading`
    nets."""
    moving = board.moving
    layers = board.snapshots
    inputs: list[ViaInput] = []
    for m in movable:
        grounded = m.via.net in ground
        split = {
            via_id
            for via_id, standing in static.items()
            if pairs_with(m.via, grounded, standing)
        }
        field, static_vias = _via_field(board, m.via, split, clearances, m.zones)
        build_rules = None
        if m.zones:
            build_rules = partial(_rules_copper, board, m.via, split, clearances)
        inputs.append(
            ViaInput(
                m.via,
                m.ends,
                field,
                layers[0].clearance(m.via.net),
                m.zones,
                own_net_stops(
                    None,
                    m.via,
                    board=board,
                    hole_clearance=clearances.hole,
                    hole_to_hole=clearances.hole_to_hole,
                    allow_via_in_pad=options.allow_via_in_pad,
                ),
                ground=grounded,
                spreads=m.via.net in spreading,
                static_vias=static_vias,
                own_vias=own_net_vias(layers, m.via, moving=moving),
                build_rules_copper=build_rules,
            )
        )
    return inputs


def _rules_copper(
    board: Board, via: Via, split: Collection[str], clearances: Clearances
) -> ObstacleField:
    """`via`'s field over `board`'s layers and the vias of `split`
    together, by the rules without its zones (`vias.ViaInput.rules_copper`)."""
    plain, plain_static = _via_field(board, via, split, clearances, ())
    return plain if plain_static is None else CompositeField([plain, plain_static])


def _via_field(
    board: Board,
    via: Via,
    split: Collection[str],
    clearances: Clearances,
    zones: Sequence[ViaZone],
) -> tuple[ObstacleField, Obstacles | None]:
    """`via`'s field over `board`'s layers and the vias of `split` apart,
    keeping `zones`' clearance and margin
    (`obstacles.split_via_obstacles`)."""
    return split_via_obstacles(
        None,
        via,
        split,
        board=board,
        edge_clearance=clearances.edge,
        hole_clearance=clearances.hole,
        hole_to_hole=clearances.hole_to_hole,
        zones=zones,
    )


def _static_vias(
    snapshots: Mapping[str, LayerSnapshot],
    moving: Collection[str],
    ground: Collection[str],
) -> dict[str, StaticVia]:
    """By id, the board's vias the snapshots hold but those `moving`, with
    their classes; none without `ground` nets."""
    if not ground:
        return {}
    vias = {
        v.id: (v, s.clearance(v.net))
        for s in snapshots.values()
        for v in s.vias
        if v.id not in moving
    }
    return {i: StaticVia(v, v.net in ground, c) for i, (v, c) in vias.items()}


def _static_pads(
    snapshots: Mapping[str, LayerSnapshot],
    connections: Mapping[str, frozenset[str]],
    ground: Collection[str],
    moving: Collection[str],
) -> tuple[StaticPad, ...]:
    """The plated through-hole pads standing still, but those of the
    `moving` footprints' ids, that the snapshots hold, once each, that
    take part in the pairwise term (`_pair_pad`)."""
    pads = {
        p.id: found
        for s in snapshots.values()
        for p in s.pads
        if p.owner not in moving
        and (found := _pair_pad(p, s, connections, ground)) is not None
    }
    return tuple(pads.values())


def _pair_pad(
    pad: Pad,
    snapshot: LayerSnapshot,
    connections: Mapping[str, frozenset[str]],
    ground: Collection[str],
) -> StaticPad | None:
    """`pad` as the pairwise term takes it, as drawn, where it takes part:
    a plated through-hole pad with a net, of the `ground` nets, or that
    `connections` connect on at least MIN_CONNECTED_LAYERS layers; none
    without `ground` nets."""
    if not ground or pad.kind is not PadKind.PTH or not pad.net:
        return None
    on_ground = pad.net in ground
    if not on_ground and len(connections.get(pad.id, ())) < MIN_CONNECTED_LAYERS:
        return None
    return StaticPad(
        pad.position,
        pad.drill,
        pad.net,
        on_ground,
        snapshot.clearance(pad.net),
        pad.slot,
    )


def _laid_out_vias(layout: Layout, via_inputs: Sequence[ViaInput]) -> list[ViaInput]:
    """`via_inputs` with their ends among the optimizer's chains."""
    return [replace(v, ends=layout.ends(v.ends)) for v in via_inputs]


def _laid_out_bodies(layout: Layout, bodies: Sequence[BodyInput]) -> list[BodyInput]:
    """`bodies` with their ends among the optimizer's chains."""
    return [replace(b, ends=layout.ends(b.ends)) for b in bodies]


def _section_tracks(
    sections: Sequence[PairInput], results: Sequence[PairResult]
) -> list[_Tracks]:
    """Each coupled section's tracks: its own where it is held or the run did
    nothing, else as the run offset them."""
    tracks: list[_Tracks] = []
    for given, result in zip(sections, results, strict=True):
        bend = result.bend
        if result.block.hold is Hold.ROUTING and bend is not None:
            logger.debug(
                f"Kept {given.a.description} and {given.b.description} as they "
                f"are: {Hold.ROUTING.value} (a radius of {bend.radius:.3f} mm)"
            )
        tracks.append(_Tracks(*result.kept()))
    return tracks


def _simplify(
    optimized: _Optimized,
    tracks: Sequence[_Tracks],
    via_reports: Sequence[ViaReport],
    options: SmoothOptions,
    clearances: Clearances,
    pair_gaps: Mapping[str, float],
) -> tuple[list[FloatArray], list[tuple[FloatArray, FloatArray]]]:
    """The optimizer's chains and each section's centreline simplified
    together, each against the others, the moved vias where they end up
    and the moved footprints' copper where they are placed, and each
    section's two tracks offset from its simplified centreline as the run
    offset them; `tracks` where the run did nothing."""
    run, layout = optimized.run, optimized.built.layout
    count = len(run.chains)
    if run.termination is Termination.NOTHING_TO_DO:
        return [c.polyline for c in run.chains], [(t.a, t.b) for t in tracks]
    blocks = {count + k: result.block for k, result in enumerate(run.pairs)}
    placed = _placed_outlines(optimized, options, pair_gaps)
    spacing = options.settings.spacing
    inputs = [
        *_with_vias(
            [*layout.inputs, *(block.facing for block in blocks.values())],
            _laid_out_vias(layout, optimized.built.via_inputs),
            via_reports,
            clearances,
            pair_gaps,
        ),
        *placed,
    ]
    results = [
        *run.chains,
        *(ChainResult(r.centreline, r.fixed, 0, r.before) for r in run.pairs),
        *(
            ChainResult(
                p.centreline.points, p.fixed, 0, measure(p.centreline.points, spacing)
            )
            for p in placed
        ),
    ]
    simplified = simplify_chains(
        inputs,
        replace(run, chains=tuple(results)),
        tolerance=options.chord_tolerance,
        sections=blocks,
    )
    return simplified[:count], [
        block.offset(simplified[i]) for i, block in blocks.items()
    ]


def _placed_outlines(
    optimized: _Optimized, options: SmoothOptions, pair_gaps: Mapping[str, float]
) -> list[RigidOutline]:
    """The rigid outlines of the moving footprints' copper where they are
    placed, as the optimizer builds them (`optimize.rigid_outlines`)."""
    built = optimized.built
    return rigid_outlines(
        [
            replace(
                body,
                outlines=tuple(
                    replace(o, geometry=placement.geometry(o.geometry))
                    for o in body.outlines
                ),
            )
            for body, placement in zip(built.bodies, optimized.placements, strict=True)
        ],
        options.settings.spacing,
        pair_gaps,
        options.allow_via_in_pad,
    )


def _via_reports(
    movable: Sequence[MovableVia], run: RunResult
) -> tuple[ViaReport, ...]:
    reports: list[ViaReport] = []
    for m, result in zip(movable, run.vias, strict=True):
        (end,) = snapped_points(np.array([result.position]))
        reports.append(ViaReport(m.via.id, m.via.position, end, result.rejected_edges))
    return tuple(reports)


def _with_vias(
    inputs: Sequence[ChainInput],
    via_inputs: Sequence[ViaInput],
    vias: Sequence[ViaReport],
    clearances: Clearances,
    pair_gaps: Mapping[str, float],
) -> list[ChainInput]:
    """`inputs` with the movable vias where they end up added to the fields
    of the chains near them, as the optimizer adds them."""
    if not via_inputs:
        return list(inputs)
    moving = MovingVias(
        inputs,
        via_inputs,
        clearances.hole,
        clearances.hole_to_hole,
        pair_gaps=pair_gaps,
    )
    positions = [np.array(r.end, dtype=float) for r in vias]
    out: list[ChainInput] = []
    for i, given in enumerate(inputs):
        part = moving.via_obstacles_for_chain(i, positions)
        out.append(
            given
            if part is None
            else replace(given, field=CompositeField([given.field, part]))
        )
    return out


def _whole_results(
    optimized: _Optimized, unsimplified: Sequence[FloatArray], spacing: float
) -> list[_WholeResult]:
    """Each selected chain as the optimizer left it: a chain of its own as
    its result, a chain of a pair from its pieces and its sections' tracks,
    measured before the run at the final `spacing`."""
    run, layout = optimized.run, optimized.built.layout
    results: list[_WholeResult] = []
    for k, slot in enumerate(layout.slots):
        if slot is not None:
            r = run.chains[slot]
            results.append(_WholeResult(r.polyline, r.before, r.rejected_edges))
            continue
        stretches = layout.chain_stretches(k)
        pieces = [run.chains[s.piece] for s in stretches if s.piece is not None]
        results.append(
            _WholeResult(
                unsimplified[k],
                measure(optimized.built.whole[k].centreline.points, spacing),
                sum(p.rejected_edges for p in pieces),
            )
        )
    return results


def _pair_reports(
    optimized: _Optimized,
    chains: Sequence[FloatArray],
    tracks: Sequence[tuple[FloatArray, FloatArray]],
) -> tuple[PairReport, ...]:
    """A report per pair of parts, from `chains` and `tracks` as simplified."""
    layout, results = optimized.built.layout, optimized.run.pairs
    pair_reports: list[PairReport] = []
    for pair, sections in zip(optimized.built.pairs, layout.pair_sections, strict=True):
        a, b = (optimized.built.parts[k].chain for k in (pair.a, pair.b))
        ours = [results[k] for k in sections]
        before = (_length(np.array(a.points)), _length(np.array(b.points)))
        after = (
            _length(layout.part_polyline(k, chains, tracks)) for k in (pair.a, pair.b)
        )
        pair_reports.append(
            PairReport(
                nets=(a.net, b.net),
                layer=a.layer,
                gap=pair.pair.gap,
                skew_before=abs(before[0] - before[1]),
                skew_after=abs(next(after) - next(after)),
                sections=len(sections),
                held=sum(r.block.held for r in ours),
                rejected_edges=sum(r.rejected_edges for r in ours),
            )
        )
    return tuple(pair_reports)


def _length(points: FloatArray) -> float:
    return float(arc_lengths(points)[-1])


def _chain_reports(
    chains: Sequence[Chain],
    inputs: Sequence[ChainInput],
    results: Sequence[_WholeResult],
    simplified: Sequence[FloatArray],
    spacing: float,
) -> tuple[ChainReport, ...]:
    reports: list[ChainReport] = []
    changes = _changed_with_shared_tracks(
        chains,
        [
            snapped_path(s) != snapped_path(given.centreline.points)
            for s, given in zip(simplified, inputs, strict=True)
        ],
    )
    for chain, given, result, polyline, changed in zip(
        chains, inputs, results, simplified, changes, strict=True
    ):
        # An unchanged chain stays on the board as it is.
        after = polyline if changed else given.centreline.points
        reports.append(
            ChainReport(
                net=chain.net,
                layer=chain.layer,
                width=chain.width,
                description=given.centreline.description,
                tracks=len(chain.segment_ids),
                before=result.before,
                after=measure(after, spacing),
                rejected_edges=result.rejected_edges,
                changed=changed,
            )
        )
    return tuple(reports)


def _changed_with_shared_tracks(
    chains: Sequence[Chain], changed: Sequence[bool]
) -> list[bool]:
    """`changed`, spread to every chain that shares a track with a changed
    one, since a split track is replaced whole."""
    groups = shared_track_groups([c.segment_ids for c in chains])
    replaced = {g for g, ch in zip(groups, changed, strict=True) if ch}
    return [g in replaced for g in groups]


def _require_plot() -> None:
    try:
        importlib.import_module("kibends.plot")
    except ImportError as e:
        raise PlotUnavailableError(f"{PLOT_EXTRA_MESSAGE} ({e})") from None


def _draw(
    path: Path,
    read: _Read,
    optimized: _Optimized,
    outcome: _Outcome,
) -> None:
    """One panel per chain, over its own static field with the moved vias
    where they end up, with the start and end of each via it ends at."""
    from kibends.plot import Panel, render

    run = optimized.run
    parts = optimized.built.parts
    partner = {
        parts[k].selected: parts[other].chain.net
        for p in optimized.built.pairs
        for k, other in ((p.a, p.b), (p.b, p.a))
    }
    render(
        path,
        [
            Panel(
                given.field,
                original=given.centreline.points,
                optimised=unsimplified,
                simplified=polyline,
                vias=[
                    (v.start, v.end)
                    for m, v in zip(read.movable, outcome.via_reports, strict=True)
                    if any(end.chain == i for end in m.ends)
                ],
                title=f"{r.net} on {r.layer}"
                + (f", pair with {partner[i]}" if i in partner else "")
                + f": {run.termination.value}, "
                f"length {r.before.length:.3f} → {r.after.length:.3f} mm",
            )
            for i, (given, unsimplified, polyline, r) in enumerate(
                zip(
                    _with_vias(
                        optimized.built.whole,
                        optimized.built.via_inputs,
                        outcome.via_reports,
                        read.clearances,
                        read.pair_gaps,
                    ),
                    outcome.unsimplified,
                    outcome.simplified,
                    outcome.reports,
                    strict=True,
                )
            )
        ],
    )
    logger.info(f"Wrote {path}")


def open_board(kicad: kipy.KiCad) -> kipy.board.Board:
    """The board open in KiCad's PCB editor; `NoBoardError` when there is
    none, and KiCad's busy error as it is."""
    try:
        return kicad.get_board()
    except ApiError as e:
        if e.code == ApiStatusCode.AS_BUSY:
            raise
        raise NoBoardError(f"No board is open in KiCad's PCB editor ({e})") from None
