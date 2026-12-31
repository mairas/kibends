import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

import kipy.board_types as kbt
import pytest
import tomlkit
from conftest import (
    BOARD_FILE,
    COMMIT_CALLS,
    TYPELESS,
    CommitBoard,
    FakeBoard,
    FakeKiCad,
    Ticking,
    kipy_copper_zone,
    kipy_footprint,
    kipy_group,
    kipy_rect,
)
from kipy.errors import ApiError
from kipy.errors import ConnectionError as KiCadConnectionError
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.proto.common.envelope_pb2 import ApiStatusCode
from kipy.proto.common.types.base_types_pb2 import DocumentSpecifier, ProjectSpecifier
from loguru import logger
from test_cli import (
    COARSE,
    NO_OUTLINE,
    SHORTENING_RANGE,
    SHORTENING_REPULSION,
    UNHOP_BLOCKER,
    at,
    free_via_board,
    l_board,
    part_board,
    unhop_board,
    unhopping,
)
from test_panel_probe import TRACKS, VIAS, prober, ten_tracks_four_vias
from test_present import chain, part, report, via

from kibends import run as pipeline
from kibends import unhop as unhop_pipeline
from kibends.chain import ChainError
from kibends.commit import (
    BoardChangedError,
    CommitUncertainError,
    CreateItemsError,
    DeleteItemsError,
)
from kibends.coords import UserFrame
from kibends.inside import InsideClearanceError, Violation
from kibends.optimize import Progress
from kibends.panel import controller as panel_controller
from kibends.panel.controller import (
    COMMITTING_HINT,
    FREE_VIAS_CAPTION,
    FROM_FILE,
    IDLE_HINT,
    MINUS,
    MOVING_ON,
    NEXT_LEVEL,
    NO_BOARD,
    NO_OPTIMIZATION,
    NO_PROJECT,
    NO_RUN_YET,
    NO_SETTINGS_FILE,
    NOTHING_TO_DO,
    NOTHING_TO_OPTIMIZE,
    ROTATE_FOOTPRINTS_CAPTION,
    SETTINGS_TIP,
    UNHOP_HINT,
    UNREACHABLE,
    Controller,
    GroundNets,
    Icon,
    Line,
    Operation,
    Outcome,
    Place,
    RunSmooth,
    RunUnhop,
    SettingsLine,
    Spawn,
    State,
    Switch,
    ago,
    duration,
    failure,
    signed,
)
from kibends.panel.probe import BoardId, Probe
from kibends.present import (
    MAPPED_ERRORS,
    Field,
    PanelFields,
    SmoothValues,
    footprint_lines,
    is_guidance,
    panel_settings,
    read_panel,
)
from kibends.results import Termination
from kibends.run import (
    FixedFootprintReport,
    NoBoardError,
    OptimizerReport,
    PlotUnavailableError,
    RunReport,
    Scope,
    ScopeKind,
    ScopeOption,
    SmoothOptions,
    Stage,
)
from kibends.run_log import RUN_LOG_MESSAGE
from kibends.settings import (
    SUFFIX,
    Loaded,
    SettingsError,
    read_settings,
    write_settings,
)
from kibends.snapshot import SelectionError
from kibends.unhop import RemovedDetour, UnhopReport

STAGES = (
    Stage.READING,
    Stage.OBSTACLES,
    Stage.OPTIMIZING,
    Stage.SIMPLIFYING,
    Stage.COMMITTING,
)
PROGRESS = (
    Progress(0.0, 0, 20.0, 10.0, 0, 1),
    Progress(0.5, 1, 18.0, 9.0, 0, 1),
    Progress(1.0, 2, 15.0, 8.0, 0, 1),
    Progress(1.5, 3, 14.0, 7.5, 0, 1),
)
"""A run at one spacing, from its start."""
LEVELLED = (
    Progress(0.0, 0, 20.0, 10.0, 0, 3),
    Progress(0.5, 1, 18.0, 9.0, 0, 3),
    Progress(1.0, 2, 16.0, 8.0, 0, 3),
    Progress(1.5, 3, 16.5, 8.25, 1, 3),
    Progress(2.0, 4, 15.8, 7.9, 1, 3),
    Progress(2.5, 5, 15.9, 7.95, 2, 3),
    Progress(3.0, 6, 15.6, 7.8, 2, 3),
)
"""A run through the default schedule's three levels, its length jumping as
it enters each finer one."""
CHANGED = report((chain(10.0, 7.5),))
STOPPED = replace(CHANGED, termination=Termination.STOPPED)
UNCHANGED_STOP = replace(report(), termination=Termination.STOPPED, iterations=0)
EDITED = PanelFields(time_limit="5", repulsion="0.7")
UNHOP_STAGES = (Stage.READING, Stage.COMMITTING)
REMOVED = UnhopReport(
    (
        RemovedDetour("SIG", ((5.0, 5.0), (10.0, 5.0)), "B.Cu", "F.Cu", 2),
        RemovedDetour("SIG", ((5.0, 15.0), (10.0, 15.0)), "B.Cu", "F.Cu", 3),
        RemovedDetour("CLK", ((5.0, 25.0), (12.5, 25.0)), "B.Cu", "F.Cu", 1),
    ),
    1,
    ScopeKind.BOARD,
    UserFrame((1.0, 2.0)),
)
"""Three detours removed on two nets, one left."""
LEFT = UnhopReport((), 3, ScopeKind.SELECTION, UserFrame())
NONE_FOUND = UnhopReport((), 0, ScopeKind.BOARD, UserFrame())


class Panic(BaseException):
    """Like the `PanicException` a Rust panic raises: no `Exception`."""


@dataclass
class Scripted:
    """A run that reports `stages` and, while optimizing, `progress`, calls
    `during` after each stage and ends with `outcome`."""

    outcome: RunReport | BaseException = CHANGED
    stages: Sequence[Stage] = STAGES
    progress: Sequence[Progress] = PROGRESS
    during: Callable[[Stage], None] = lambda _stage: None
    options: list[SmoothOptions] = field(default_factory=list[SmoothOptions])
    stop: Callable[[], bool] | None = None
    skip: Callable[[int], bool] | None = None

    def __call__(
        self,
        options: SmoothOptions,
        on_optimized: Callable[[OptimizerReport], None] = lambda _report: None,
        *,
        stop: Callable[[], bool] | None = None,
        skip: Callable[[int], bool] | None = None,
        on_stage: Callable[[Stage], None] = lambda _stage: None,
        on_progress: Callable[[Progress], None] | None = None,
    ) -> RunReport:
        self.options.append(options)
        self.stop = stop
        self.skip = skip
        for stage in self.stages:
            on_stage(stage)
            if stage is Stage.OPTIMIZING and on_progress is not None:
                for p in self.progress:
                    on_progress(p)
            self.during(stage)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


@dataclass
class ScriptedUnhop:
    """An unhop that reports `stages`, calls `during` after each and ends
    with `outcome`."""

    outcome: UnhopReport | BaseException = REMOVED
    stages: Sequence[Stage] = UNHOP_STAGES
    during: Callable[[Stage], None] = lambda _stage: None
    calls: int = 0

    def __call__(
        self, *, on_stage: Callable[[Stage], None] = lambda _stage: None
    ) -> UnhopReport:
        self.calls += 1
        for stage in self.stages:
            on_stage(stage)
            self.during(stage)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


@dataclass
class Manual:
    """A clock that reads what the test sets."""

    now: float = 0.0

    def __call__(self) -> float:
        return self.now


@dataclass
class Shown:
    """A select-and-zoom that records the ids it is given, calls `during`
    and raises `error`, if any."""

    error: BaseException | None = None
    during: Callable[[], object] = lambda: None
    asked: list[tuple[str, ...]] = field(default_factory=list[tuple[str, ...]])

    def __call__(self, ids: Sequence[str]) -> None:
        self.asked.append(tuple(ids))
        self.during()
        if self.error is not None:
            raise self.error


class Spawned:
    """Holds the work handed to worker threads until the test runs it."""

    def __init__(self) -> None:
        self.waiting: list[Callable[[], None]] = []
        self.daemons: list[bool] = []

    def __call__(self, work: Callable[[], None], *, daemon: bool) -> None:
        self.waiting.append(work)
        self.daemons.append(daemon)

    def finish(self) -> None:
        while self.waiting:
            self.waiting.pop(0)()


def logged(detail: str, directory: Path) -> str:
    """`detail` naming the latest run's log in `directory`, as a failure's
    detail does."""
    named = RUN_LOG_MESSAGE.format(path=max(directory.iterdir()))
    return f"{detail}\n\n{named}" if detail else named


def text(line: Line) -> str:
    return line.bold + line.rest


@dataclass
class Panel:
    """A controller whose workers run at once on the test's thread, unless
    `spawn` holds them, and whose every change of state and progress line
    is recorded in `seen`, each change told to `watchers`. Unless given a
    run, it runs `scripted`; a clicked place goes to `shown`."""

    controller: Controller
    scripted: Scripted
    unhopping: ScriptedUnhop
    shown: Shown
    seen: list[tuple[State, str]] = field(default_factory=list[tuple[State, str]])
    watchers: list[Callable[[], None]] = field(default_factory=list[Callable[[], None]])
    closed: list[bool] = field(default_factory=list[bool])


def panel(
    board: FakeBoard | None = None,
    run: RunSmooth | None = None,
    *,
    unhop: RunUnhop | None = None,
    spawn: Spawn = lambda work, daemon: work(),
    probe: Callable[[BoardId | None], Probe] | None = None,
    clock: Callable[[], float] | None = None,
) -> Panel:
    panels: list[Panel] = []

    def notify() -> None:
        p = panels[0]
        c = p.controller
        now = (c.state, text(c.progress_line))
        if not p.seen or p.seen[-1] != now:
            p.seen.append(now)
        for watcher in p.watchers:
            watcher()

    scripted = Scripted()
    unhopping = ScriptedUnhop()
    shown = Shown()
    controller = Controller(
        post=lambda call: call(),
        spawn=spawn,
        probe=probe or prober(board or ten_tracks_four_vias()),
        show=shown,
        smooth=run or scripted,
        unhop=unhop or unhopping,
        clock=clock or Ticking(),
        notify=notify,
        closable=lambda: panels[0].closed.append(True),
    )
    panels.append(Panel(controller, scripted, unhopping, shown))
    return panels[0]


def opened(
    board: FakeBoard | None = None,
    run: RunSmooth | None = None,
    *,
    unhop: RunUnhop | None = None,
) -> Panel:
    p = panel(board, run, unhop=unhop)
    p.controller.tick()
    p.seen.clear()
    return p


def outcome(c: Controller) -> Outcome:
    report = c.report
    assert isinstance(report, Outcome)
    return report


def rows(c: Controller) -> dict[str, str]:
    return dict(outcome(c).rows)


WHOLE_BOARD = Line("Whole board", f": {TRACKS} tracks, {VIAS} vias (nothing selected)")


class TestOpening:
    def test_reads_the_board_before_it_runs(self) -> None:
        p = panel(spawn=Spawned())

        c = p.controller
        assert c.state is State.READING_BOARD
        assert c.scope_line == Line("", "Connecting to KiCad…")
        assert c.progress_line == Line("", "Waiting for the board")
        assert c.report == IDLE_HINT
        assert not c.smooth_enabled and not c.stop_enabled
        assert c.title == "kibends"
        assert c.elapsed == ""

    def test_then_shows_the_board(self) -> None:
        c = opened().controller

        assert c.state is State.IDLE
        assert c.title == f"kibends — {BOARD_FILE}"
        assert c.scope_line == WHOLE_BOARD
        assert c.progress_line == Line("", "Ready")
        assert c.smooth_enabled and not c.stop_enabled
        assert c.smooth_tip == "Smooth the scope shown at the top"
        assert c.report == IDLE_HINT
        assert c.graph.points == () and c.graph.placeholder == NO_RUN_YET
        assert c.editable

    def test_fields_start_at_the_defaults(self) -> None:
        assert opened().controller.fields == PanelFields()


class TestScopeLine:
    def test_counts_the_selection_against_the_board(self) -> None:
        board = ten_tracks_four_vias()
        group = kipy_group("g", [cast(kbt.Track, board.tracks[2])])
        board.groups = [group]
        board.selection = [board.tracks[0], board.tracks[1], board.tracks[-1], group]

        c = opened(board).controller

        assert c.scope_line == Line(
            "Selection", f": 4 of {TRACKS} tracks, 0 of {VIAS} vias"
        )

    def test_follows_the_selection(self) -> None:
        board = ten_tracks_four_vias()
        p = panel(board, clock=Ticking(step=1.0))
        p.controller.tick()
        board.selection = [board.vias[0]]

        p.controller.tick()

        assert p.controller.scope_line == Line(
            "Selection", f": 0 of {TRACKS} tracks, 1 of {VIAS} vias"
        )

    def test_a_selection_without_copper_says_what_to_select(self) -> None:
        board = ten_tracks_four_vias()
        board.selection = [kipy_footprint("U1")]

        c = opened(board).controller

        assert c.scope_line == Line(
            "Selection",
            f": 0 of {TRACKS} tracks, 0 of {VIAS} vias — select tracks or vias, "
            "or nothing for the whole board",
        )
        assert c.smooth_enabled

    def test_counts_one_in_the_singular(self) -> None:
        board = ten_tracks_four_vias()
        board.tracks = board.tracks[:1]
        board.vias = board.vias[:1]

        assert opened(board).controller.scope_line == Line(
            "Whole board", ": 1 track, 1 via (nothing selected)"
        )

    def test_stays_while_kicad_is_busy_and_says_so(self) -> None:
        busy = ApiError("busy", code=ApiStatusCode.AS_BUSY)
        p = panel(probe=Answers([ten_tracks_four_vias(), busy]), clock=Ticking())
        p.controller.tick()

        p.controller.tick()

        c = p.controller
        assert c.scope_line == replace(
            WHOLE_BOARD, rest=f"{WHOLE_BOARD.rest} (KiCad is busy)"
        )
        assert c.smooth_enabled

    def test_kicad_unreachable_says_so_and_disables_run(self) -> None:
        lost = KiCadConnectionError("no socket")
        p = panel(probe=Answers([ten_tracks_four_vias(), lost]), clock=Ticking())
        p.controller.tick()

        p.controller.tick()

        c = p.controller
        assert c.scope_line == Line("", UNREACHABLE)
        assert not c.smooth_enabled
        assert c.state is State.IDLE

    def test_kicad_unreachable_at_open_keeps_waiting(self) -> None:
        p = panel(probe=Answers([KiCadConnectionError("no socket")]))

        p.controller.tick()

        c = p.controller
        assert c.state is State.READING_BOARD
        assert c.scope_line == Line("", UNREACHABLE)
        assert not c.smooth_enabled

    def test_no_board_open_says_so_and_disables_run(self) -> None:
        none = NoBoardError("No board is open in KiCad's PCB editor (none)")
        p = panel(probe=Answers([ten_tracks_four_vias(), none]), clock=Ticking())
        p.controller.tick()

        p.controller.tick()

        c = p.controller
        assert c.scope_line == Line("", NO_BOARD)
        assert c.title == "kibends"
        assert not c.smooth_enabled

    def test_kicad_busy_at_open_keeps_reading(self) -> None:
        busy = ApiError("busy", code=ApiStatusCode.AS_BUSY)
        p = panel(probe=Answers([busy]))

        p.controller.tick()

        c = p.controller
        assert c.state is State.READING_BOARD
        assert c.scope_line == Line("", "Connecting to KiCad… (KiCad is busy)")

    def test_a_probe_that_reaches_kicad_again_clears_its_problem(self) -> None:
        lost = KiCadConnectionError("no socket")
        board = ten_tracks_four_vias()
        p = panel(probe=Answers([board, lost, board]), clock=Ticking(step=2.0))
        for _ in range(3):
            p.controller.tick()

        assert p.controller.scope_line == WHOLE_BOARD
        assert p.controller.smooth_enabled


class Answers:
    """A probe answering from boards, or raising errors, in turn; the last
    answers from then on."""

    def __init__(self, answers: Sequence[FakeBoard | BaseException]) -> None:
        self.answers = list(answers)
        self.calls = 0
        self.known: list[BoardId | None] = []

    def __call__(self, known: BoardId | None) -> Probe:
        self.known.append(known)
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        if isinstance(answer, BaseException):
            raise answer
        return prober(answer)(known)


class TestProbing:
    def test_probes_about_once_a_second(self) -> None:
        probes = Answers([ten_tracks_four_vias()])
        p = panel(probe=probes, clock=Ticking(step=0.25))

        for _ in range(8):
            p.controller.tick()

        assert probes.calls == 2

    def test_a_probe_in_flight_is_not_queued_behind(self) -> None:
        spawned = Spawned()
        probes = Answers([ten_tracks_four_vias()])
        p = panel(probe=probes, spawn=spawned, clock=Ticking(step=2.0))

        for _ in range(3):
            p.controller.tick()
        spawned.finish()

        assert probes.calls == 1

    def test_no_probes_while_running(self) -> None:
        probes = Answers([ten_tracks_four_vias()])
        p = panel(probe=probes, clock=Ticking(step=2.0))
        p.controller.tick()
        calls: list[int] = []

        def during(_stage: Stage) -> None:
            p.controller.tick()
            calls.append(probes.calls)

        p.scripted.during = during
        p.controller.smooth()

        assert calls == [1] * len(STAGES)

    def test_a_probe_answering_during_a_run_is_ignored(self) -> None:
        spawned = Spawned()
        board = ten_tracks_four_vias()
        p = panel(board, Scripted(stages=(Stage.READING,)), spawn=spawned)
        p.controller.tick()
        spawned.finish()
        p.controller.tick()  # in flight
        board.selection = [board.vias[0]]
        p.controller.smooth()
        line = p.controller.scope_line

        spawned.waiting[0]()  # the probe answers, mid-run

        assert p.controller.scope_line == line
        assert p.controller.state is State.RUNNING

    def test_a_probe_from_before_a_run_cannot_switch_boards_under_it(
        self,
    ) -> None:
        spawned = Spawned()
        board = ten_tracks_four_vias()
        p = panel(board, spawn=spawned)
        p.controller.tick()
        spawned.finish()
        p.controller.tick()  # in flight
        seen: list[tuple[int, str, str]] = []
        p.controller.smooth()
        probe, run = spawned.waiting
        spawned.waiting.clear()

        def during(stage: Stage) -> None:
            if stage is Stage.OPTIMIZING:
                board.document = DocumentSpecifier(board_filename="other.kicad_pcb")
                probe()  # answers from the other board, mid-run
                c = p.controller
                seen.append((len(c.graph.points), c.title, c.elapsed))

        p.scripted.during = during
        run()

        assert seen[0][:2] == (len(PROGRESS), f"kibends — {BOARD_FILE}")
        assert seen[0][2] != ""
        assert len(p.controller.graph.points) == len(PROGRESS)

    def test_a_reread_sent_before_a_run_and_answering_after_it_is_ignored(
        self,
    ) -> None:
        spawned = Spawned()
        probes = Answers([ten_tracks_four_vias()])
        p = panel(probe=probes, spawn=spawned, clock=Ticking(step=2.0))
        p.controller.tick()
        spawned.finish()
        p.controller.smooth()
        spawned.finish()
        p.controller.tick()  # the reread after the run, in flight
        p.controller.smooth()
        stale, run = spawned.waiting
        spawned.waiting.clear()
        run()

        stale()  # answers with the totals from before the commit
        p.controller.tick()
        spawned.finish()

        assert len(probes.known) == 3
        assert probes.known[-1] is None  # read again after the second run

    def test_rereads_the_totals_after_a_failed_probe(self) -> None:
        lost = KiCadConnectionError("no socket")
        board = ten_tracks_four_vias()
        probes = Answers([board, lost, board])
        p = panel(probe=probes, clock=Ticking(step=2.0))

        for _ in range(3):
            p.controller.tick()

        assert probes.known[1] is not None
        assert probes.known[2] is None

    def test_probes_run_on_daemon_threads_and_runs_do_not(self) -> None:
        # A probe may be out when the window closes, and must not keep the
        # process alive; a run must end before the window closes.
        spawned = Spawned()
        p = panel(spawn=spawned)
        p.controller.tick()
        spawned.finish()

        p.controller.smooth()

        assert spawned.daemons == [True, False]

    def test_rereads_the_totals_after_a_run(self) -> None:
        probes = Answers([ten_tracks_four_vias()])
        p = panel(probe=probes, clock=Ticking(step=2.0))
        p.controller.tick()
        p.controller.tick()

        p.controller.smooth()
        p.controller.tick()

        assert probes.known[1] is not None
        assert probes.known[2] is None


class TestBoardSwitch:
    def switched(self, typed: str | None = None, *, ran: bool = False) -> Panel:
        board = ten_tracks_four_vias()
        p = panel(board, clock=Ticking(step=2.0))
        p.controller.tick()
        p.controller.edit(EDITED)
        if typed is not None:
            p.controller.type_ground_nets(typed)
        if ran:
            p.controller.smooth()
        board.document = DocumentSpecifier(board_filename="other.kicad_pcb")
        board.tracks = board.tracks[:3]
        p.controller.tick()
        return p

    def test_updates_title_and_totals(self) -> None:
        c = self.switched().controller

        assert c.title == "kibends — other.kicad_pcb"
        assert c.scope_line == Line(
            "Whole board", f": 3 tracks, {VIAS} vias (nothing selected)"
        )

    def test_drops_a_typed_list_says_so_and_keeps_the_rest(self) -> None:
        c = self.switched("GND3").controller

        assert c.fields == EDITED
        assert c.ground.text == "GND"
        assert c.ground.caption == (
            "Detected for this board; your list was for the previous board"
        )
        assert not c.ground.use_detected

    def test_says_so_until_the_next_edit(self) -> None:
        c = self.switched("GND3").controller

        c.type_ground_nets("AGND")

        assert c.ground.caption == "Your list, not detection."

    def test_detection_carries_on_silently(self) -> None:
        c = self.switched().controller

        assert c.ground.caption.startswith("Detected: ")

    def test_clears_the_last_runs_graph_and_report(self) -> None:
        c = self.switched(ran=True).controller

        assert c.state is State.IDLE
        assert c.graph.points == () and c.graph.placeholder == NO_RUN_YET
        assert c.report == IDLE_HINT
        assert c.progress_line == Line("", "Ready")
        assert c.elapsed == ""

    def test_a_run_in_progress_is_unaffected(self) -> None:
        board = ten_tracks_four_vias()
        p = panel(board, clock=Ticking(step=2.0))
        p.controller.tick()

        def during(stage: Stage) -> None:
            if stage is Stage.OPTIMIZING:
                board.document = DocumentSpecifier(board_filename="other.kicad_pcb")
                p.controller.tick()

        p.scripted.during = during
        p.controller.smooth()

        assert p.controller.title == f"kibends — {BOARD_FILE}"


def inner_zones() -> FakeBoard:
    board = ten_tracks_four_vias()
    board.zones = [
        kipy_copper_zone(
            f"plane {net}", net, kipy_rect(0, 0, 10, 10), [BL.BL_In1_Cu, BL.BL_In2_Cu]
        )
        for net in ("GND", "AGND")
    ]
    return board


class TestGroundNets:
    def test_before_the_board_is_read_the_field_waits(self) -> None:
        ground = panel(spawn=Spawned()).controller.ground

        assert (ground.text, ground.placeholder, ground.enabled) == (
            "",
            "reading the board…",
            False,
        )

    def test_shows_the_nets_detected_on_inner_zones(self) -> None:
        ground = opened(inner_zones()).controller.ground

        assert (ground.text, ground.caption, ground.enabled, ground.use_detected) == (
            "AGND, GND",
            "Detected: zones on two or more inner layers",
            True,
            False,
        )

    def test_shows_the_fallback(self) -> None:
        ground = opened().controller.ground

        assert (ground.text, ground.caption) == (
            "GND",
            "Detected: GND (no net has zones on two inner layers)",
        )

    def test_says_when_none_are_found(self) -> None:
        board = ten_tracks_four_vias()
        board.vias = []

        ground = opened(board).controller.ground

        assert (ground.text, ground.placeholder, ground.caption) == (
            "",
            "none found — type net names",
            "No ground net found: vias are not drawn to return vias",
        )

    def test_detection_is_left_to_the_run(self) -> None:
        run = Scripted()
        c = opened(run=run).controller

        c.smooth()

        assert c.fields.ground_nets == ""
        assert run.options[0].ground_nets == ()

    def test_typing_makes_the_list_the_users(self) -> None:
        run = Scripted()
        c = opened(run=run).controller

        c.type_ground_nets("GND, AGND")
        c.smooth()

        assert (c.ground.text, c.ground.caption, c.ground.use_detected) == (
            "GND, AGND",
            "Your list, not detection.",
            True,
        )
        assert run.options[0].ground_nets == ("GND", "AGND")

    def test_use_detected_goes_back_to_detection(self) -> None:
        c = opened().controller
        c.type_ground_nets("AGND")

        c.use_detected()

        assert c.fields.ground_nets == ""
        assert c.ground.text == "GND"
        assert c.ground.caption.startswith("Detected: ")

    def test_leaving_it_empty_goes_back_to_detection(self) -> None:
        c = opened().controller
        c.type_ground_nets(" , ")

        c.leave(Field.GROUND_NETS)

        assert (c.ground.text, c.ground.use_detected) == ("GND", False)

    def test_leaving_it_lists_the_names_with_commas(self) -> None:
        c = opened().controller
        c.type_ground_nets("GND3  AGND,")

        c.leave(Field.GROUND_NETS)

        assert c.ground.text == "GND3, AGND"

    @pytest.mark.parametrize("attraction", ["0", "0.0"])
    def test_is_ignored_while_attraction_is_0(self, attraction: str) -> None:
        c = opened().controller

        c.edit(PanelFields(attraction=attraction))

        assert (c.ground.enabled, c.ground.caption) == (
            False,
            "Ignored while Attraction is 0",
        )

    def test_a_typed_list_is_kept_but_ignored_while_attraction_is_0(self) -> None:
        c = opened().controller
        c.type_ground_nets("AGND")

        c.edit(PanelFields(attraction="0"))

        assert c.ground == GroundNets(
            "AGND", "", "Ignored while Attraction is 0", False, False
        )

    def test_an_invalid_attraction_leaves_it_enabled(self) -> None:
        c = opened().controller

        c.edit(PanelFields(attraction="x"))

        assert c.ground.enabled

    def test_cannot_be_typed_in_while_running(self) -> None:
        p = opened()
        p.scripted.during = lambda _stage: p.controller.type_ground_nets("AGND")

        p.controller.smooth()

        assert p.controller.fields.ground_nets == ""


class TestFreeVias:
    def test_are_added_by_default(self) -> None:
        run = Scripted()
        c = opened(run=run).controller

        c.smooth()

        assert c.fields.add_free_vias
        assert c.free_vias == Switch(True, FREE_VIAS_CAPTION)
        assert run.options[0].add_free_vias

    def test_turned_off_reach_the_runs_options(self) -> None:
        run = Scripted()
        c = opened(run=run).controller
        c.edit(PanelFields(add_free_vias=False))

        c.smooth()

        assert not run.options[0].add_free_vias

    @pytest.mark.parametrize("attraction", ["0", "0.0"])
    def test_are_ignored_while_attraction_is_0(self, attraction: str) -> None:
        c = opened().controller

        c.edit(PanelFields(attraction=attraction))

        assert c.free_vias == Switch(False, "Ignored while Attraction is 0")
        assert c.fields.add_free_vias

    def test_an_invalid_attraction_leaves_them_enabled(self) -> None:
        c = opened().controller

        c.edit(PanelFields(attraction="x"))

        assert c.free_vias.enabled


MOVING = PanelFields(move_footprints=True)


def two_parts() -> FakeBoard:
    """`ten_tracks_four_vias` with two footprints selected and nothing else."""
    board = ten_tracks_four_vias()
    board.selection = [kipy_footprint("U1", "U1"), kipy_footprint("U2", "U2")]
    return board


class TestFootprints:
    def test_stay_by_default(self) -> None:
        run = Scripted()
        c = opened(run=run).controller

        c.smooth()

        assert not c.fields.move_footprints
        assert not run.options[0].move_footprints

    def test_moving_them_reaches_the_runs_options(self) -> None:
        run = Scripted()
        c = opened(run=run).controller
        c.edit(MOVING)

        c.smooth()

        (options,) = run.options
        assert options.move_footprints and options.rotate_footprints

    def test_rotation_is_ignored_while_they_do_not_move(self) -> None:
        c = opened().controller
        assert c.rotate_footprints == Switch(
            False, "Ignored while Move footprints is off"
        )
        assert c.fields.rotate_footprints

        c.edit(MOVING)

        assert c.rotate_footprints == Switch(True, ROTATE_FOOTPRINTS_CAPTION)

    def test_restore_defaults_sets_both_switches_back(self) -> None:
        c = opened().controller
        c.edit(PanelFields(move_footprints=True, rotate_footprints=False))

        c.restore_defaults()

        assert (c.fields.move_footprints, c.fields.rotate_footprints) == (False, True)

    def test_the_whole_board_says_its_parts_are_included_while_they_move(
        self,
    ) -> None:
        board = ten_tracks_four_vias()
        c = opened(board).controller
        reads = dict(board.reads)

        c.edit(MOVING)

        assert c.scope_line == Line(
            "Whole board",
            f": {TRACKS} tracks, {VIAS} vias, footprints included",
        )
        assert board.reads == reads
        c.edit(PanelFields())
        assert c.scope_line == WHOLE_BOARD

    def test_a_selection_of_parts_names_them_while_they_move(self) -> None:
        c = opened(two_parts()).controller

        c.edit(MOVING)

        assert c.scope_line == Line(
            "Selection", f": 0 of {TRACKS} tracks, 0 of {VIAS} vias, 2 footprints"
        )
        assert c.smooth_enabled

    def test_while_they_stay_a_selection_of_parts_reads_as_without_copper(
        self,
    ) -> None:
        c = opened(two_parts()).controller

        assert c.scope_line == Line(
            "Selection",
            f": 0 of {TRACKS} tracks, 0 of {VIAS} vias — select tracks or vias, "
            "or nothing for the whole board",
        )

    def test_a_selection_with_nothing_to_move_asks_for_parts_too(self) -> None:
        board = ten_tracks_four_vias()
        board.unreadable = [TYPELESS]
        c = opened(board).controller

        c.edit(MOVING)

        assert c.scope_line == Line(
            "Selection",
            f": 0 of {TRACKS} tracks, 0 of {VIAS} vias, 0 footprints — select "
            "tracks, vias or footprints, or nothing for the whole board",
        )

    def test_a_run_that_moved_only_a_part_counts_and_lists_it(self) -> None:
        moved = report(footprints=(part(moved=True),))
        c = opened(run=Scripted(outcome=moved)).controller
        c.edit(MOVING)

        c.smooth()

        assert rows(c)["Changed"] == "1 footprint"
        assert rows(c)["Scope"] == "Selection of 12 tracks, 3 vias, 1 footprint"
        assert outcome(c).detail.splitlines() == footprint_lines(moved)
        assert c.status(Operation.SMOOTH) == "Settled: 1 footprint changed · just now"

    def test_each_part_moved_gets_a_line_to_copy(self) -> None:
        parts = (part(moved=True), part("R2", moved=False), part("R3", moved=True))
        moved = report((chain(10.0, 7.5),), footprints=parts)
        c = opened(run=Scripted(outcome=moved)).controller
        c.edit(MOVING)

        c.smooth()

        lines = outcome(c).detail.splitlines()
        assert [line.split()[1] for line in lines] == ["R1", "R3"]
        assert rows(c)["Changed"] == "1 chain, 0 vias, 2 footprints"
        assert rows(c)["Scope"] == "Selection of 12 tracks, 3 vias, 3 footprints"

    def test_parts_that_all_stay_are_counted_with_the_log_that_names_them(
        self, run_logs: Path
    ) -> None:
        fixed = (
            FixedFootprintReport("U1", "it is locked"),
            FixedFootprintReport("U2", "it is locked"),
        )
        stayed = replace(
            report(fixed=fixed), termination=Termination.NOTHING_TO_DO, iterations=0
        )
        c = opened(
            run=Scripted(outcome=stayed, stages=STAGES[:-1], progress=())
        ).controller
        c.edit(MOVING)

        c.smooth()

        o = outcome(c)
        assert (o.title, o.body, o.warnings) == ("Nothing to do", NOTHING_TO_DO, ())
        (path,) = run_logs.iterdir()
        assert o.detail == (
            "2 footprints stay fixed (the run's log names each and why)\n\n"
            + RUN_LOG_MESSAGE.format(path=path)
        )
        assert o.rows == (("Scope", "Selection of 12 tracks, 3 vias, 2 footprints"),)

    def test_a_selection_with_nothing_to_move_says_to_select_parts_too(
        self,
    ) -> None:
        empty = SelectionError("selection has no tracks, vias or footprints")
        c = opened(run=Scripted(outcome=empty)).controller
        c.edit(MOVING)

        c.smooth()

        assert outcome(c).body == (
            "Selection has no tracks, vias or footprints. Select unlocked tracks, "
            "vias or footprints, or nothing for the whole board."
        )


class TestValidation:
    def test_an_invalid_field_disables_run_and_names_itself_in_its_tip(
        self,
    ) -> None:
        c = opened().controller

        c.edit(PanelFields(repulsion="-1"))

        assert not c.smooth_enabled
        assert c.invalid == {Field.REPULSION: "Repulsion: must not be negative"}
        assert c.smooth_tip == "Repulsion: must not be negative"
        assert c.progress_line == Line("", "Ready — fix the marked field to smooth")

    def test_its_message_shows_once_the_field_is_left(self) -> None:
        c = opened().controller
        c.edit(PanelFields(repulsion="-1"))
        assert c.shown_invalid == {}

        c.leave(Field.REPULSION)

        assert c.shown_invalid == {Field.REPULSION: "Repulsion: must not be negative"}

    def test_smooth_with_an_invalid_field_runs_nothing(self) -> None:
        run = Scripted()
        c = opened(run=run).controller
        c.edit(PanelFields(time_limit="0", falloff_range="x"))

        assert not c.smooth()

        assert run.options == []
        assert c.state is State.IDLE

    def test_a_fixed_field_drops_its_message_until_left_again(self) -> None:
        c = opened().controller
        c.edit(PanelFields(repulsion="-1"))
        c.leave(Field.REPULSION)

        c.edit(PanelFields(repulsion="1"))
        assert c.smooth_enabled and c.shown_invalid == {}
        c.edit(PanelFields(repulsion="-"))

        assert c.shown_invalid == {}

    def test_counts_the_fields_behind_advanced_that_need_a_fix(self) -> None:
        c = opened().controller

        c.edit(PanelFields(time_limit="0", repulsion="-1", spacing="0.4 0.5"))

        assert c.advanced_fixes == 2

    @pytest.mark.parametrize(
        ("typed", "shown"), [("0.4 0.1", "0.4, 0.1"), ("0..5 x,", "0..5, x")]
    )
    def test_leaving_spacing_lists_it_with_commas(self, typed: str, shown: str) -> None:
        c = opened().controller
        c.edit(PanelFields(spacing=typed))

        c.leave(Field.SPACING)

        assert c.fields.spacing == shown

    def test_restore_defaults_resets_advanced_only(self) -> None:
        c = opened().controller
        c.type_ground_nets("AGND")
        c.edit(
            replace(
                c.fields,
                time_limit="5",
                max_iterations="350",
                weight_by_width=False,
                repulsion="0.7",
                falloff_range="x",
                attraction="0",
                attraction_range="2",
                spacing="0.1",
                allow_via_in_pad=True,
                add_free_vias=False,
            )
        )

        c.restore_defaults()

        assert c.fields == PanelFields(
            ground_nets="AGND",
            time_limit="5",
            max_iterations="350",
            weight_by_width=False,
            allow_via_in_pad=True,
            add_free_vias=False,
        )
        assert c.smooth_enabled


class TestRun:
    def test_goes_through_its_stages_to_done(self) -> None:
        p = opened()

        p.controller.smooth()

        assert p.seen == [
            (State.RUNNING, "Reading the board"),
            (State.RUNNING, "Building obstacles"),
            (State.RUNNING, "Optimizing · setting up"),
            (State.RUNNING, "Optimizing · iteration 0"),
            (State.RUNNING, "Optimizing · iteration 1"),
            (State.RUNNING, "Optimizing · iteration 2"),
            (State.RUNNING, "Optimizing · iteration 3"),
            (State.RUNNING, "Simplifying the result"),
            (State.COMMITTING, "Committing to KiCad"),
            (State.DONE, "Finished · 38 iterations"),
        ]

    def test_names_a_selection_it_reads(self) -> None:
        board = ten_tracks_four_vias()
        board.selection = [board.tracks[0]]
        lines: list[Line] = []
        p = opened(board)
        p.scripted.stages = ()
        p.watchers.append(lambda: lines.append(p.controller.progress_line))

        p.controller.smooth()

        assert lines[0] == Line("Reading the selection")

    def test_runs_the_selection_else_the_board_with_the_fields(self) -> None:
        run = Scripted()
        c = opened(run=run).controller
        c.edit(EDITED)

        c.smooth()

        options = run.options[0]
        assert options.scope is ScopeOption.SELECTION_ELSE_BOARD
        assert options.settings.time_limit == 5.0
        assert options.params.repulsion == 0.7

    @pytest.mark.parametrize(("typed", "cap"), [(None, 200), ("350", 350)])
    def test_runs_with_the_max_iterations_typed(
        self, typed: str | None, cap: int
    ) -> None:
        run = Scripted()
        c = opened(run=run).controller
        if typed is not None:
            c.edit(PanelFields(max_iterations=typed))

        c.smooth()

        assert run.options[0].settings.max_iterations == cap

    def test_says_it_is_setting_up_before_the_first_point(self) -> None:
        lines: list[Line] = []
        p = opened()
        p.scripted.progress = ()
        p.scripted.during = lambda _stage: lines.append(p.controller.progress_line)

        p.controller.smooth()

        assert lines[2] == Line("Optimizing", " · setting up")

    def test_graphs_the_length_change_from_the_start(self) -> None:
        c = opened().controller

        c.smooth()

        graph = c.graph
        assert graph.start == 10.0
        assert graph.points == ((0, 0.0), (1, -1.0), (2, -2.0), (3, -2.5))
        assert graph.levels == ()

    def test_marks_where_each_level_starts_and_names_its_spacing(self) -> None:
        lines: list[Line] = []
        p = opened()
        p.scripted.progress = LEVELLED
        p.scripted.during = lambda _stage: lines.append(p.controller.progress_line)

        p.controller.smooth()

        c = p.controller
        assert c.graph.levels == ((0, 1.6), (3, 0.4), (5, 0.1))
        assert lines[2] == Line("Optimizing", " · level 3 of 3, 0.1 mm · iteration 6")

    def test_names_the_level_as_it_runs(self) -> None:
        lines: list[Line] = []
        p = opened()
        p.scripted.progress = LEVELLED[:5]
        p.scripted.during = lambda _stage: lines.append(p.controller.progress_line)

        p.controller.smooth()

        assert lines[2] == Line("Optimizing", " · level 2 of 3, 0.4 mm · iteration 4")

    def test_the_figure_is_now_while_optimizing_then_before_simplifying(
        self,
    ) -> None:
        headers: list[tuple[str, str]] = []
        p = opened()

        def during(_stage: Stage) -> None:
            c = p.controller
            headers.append((c.graph_title, c.graph_figure))

        p.scripted.during = during
        p.controller.smooth()

        live = "Length change, mm, by iteration"
        later = "Length change before simplifying, mm"
        figure = f"{MINUS}2.50 mm ({MINUS}25.0 %)"
        assert headers == [
            (live, ""),
            (live, ""),
            (live, f"now {figure}"),
            (later, figure),
            (later, figure),
        ]
        c = p.controller
        assert (c.graph_title, c.graph_figure) == (later, figure)

    def test_a_run_of_vias_alone_has_no_length_change(self) -> None:
        p = opened()
        p.scripted.progress = (
            Progress(0.0, 0, 3.0, 0.0, 0, 1),
            Progress(0.5, 1, 2.0, 0.0, 0, 1),
        )

        p.controller.smooth()

        c = p.controller
        assert c.graph_figure == "vias only: no track length change"
        assert c.graph.points == ((0, 0.0), (1, 0.0))

    def test_describes_the_graph_in_words(self) -> None:
        p = opened()
        p.scripted.progress = LEVELLED

        p.controller.smooth()

        assert p.controller.graph_description == (
            f"Length change {MINUS}2.20 mm ({MINUS}22.0 %) after 6 iterations; "
            "levels 1.6 mm from iteration 0, 0.4 mm from 3, 0.1 mm from 5."
        )

    def test_the_report_area_is_empty_while_it_runs(self) -> None:
        reports: list[Outcome | str] = []
        p = opened()
        p.scripted.during = lambda _stage: reports.append(p.controller.report)

        p.controller.smooth()

        assert reports == [""] * len(STAGES)

    def test_stop_is_enabled_only_while_it_can_stop(self) -> None:
        buttons: list[tuple[bool, bool]] = []
        p = opened()

        def during(_stage: Stage) -> None:
            c = p.controller
            buttons.append((c.stop_enabled, c.smooth_enabled))

        p.scripted.during = during
        p.controller.smooth()

        assert buttons == [(True, False)] * 3 + [(False, False)] * 2
        c = p.controller
        assert (c.state, c.stop_enabled, c.smooth_enabled) == (State.DONE, False, True)

    def test_elapsed_counts_from_run_and_stops_at_the_end(self) -> None:
        times: list[str] = []
        clock = Manual()
        p = panel(clock=clock)
        p.controller.tick()

        def during(stage: Stage) -> None:
            if stage is Stage.READING:
                clock.now += 1.5
                times.append(p.controller.elapsed)
            if stage is Stage.SIMPLIFYING:
                clock.now += 70.0

        p.scripted.during = during
        clock.now = 10.0
        p.controller.smooth()
        clock.now += 5.0

        assert times == ["1.5 s"]
        assert p.controller.elapsed == "1:11"

    def test_fields_are_read_only_while_running(self) -> None:
        editable: list[bool] = []
        p = opened()

        def during(_stage: Stage) -> None:
            editable.append(p.controller.editable)
            p.controller.edit(EDITED)
            p.controller.restore_defaults()

        p.scripted.during = during
        p.controller.smooth()

        assert editable == [False] * len(STAGES)
        assert p.controller.fields == PanelFields()
        assert p.controller.editable

    def test_the_scope_line_holds_what_the_run_reads(self) -> None:
        board = ten_tracks_four_vias()
        lines: list[Line] = []
        p = panel(board, clock=Ticking(step=2.0))
        p.controller.tick()

        def during(_stage: Stage) -> None:
            board.selection = [board.vias[0]]
            p.controller.tick()
            lines.append(p.controller.scope_line)

        p.scripted.during = during
        p.controller.smooth()

        assert set(lines) == {WHOLE_BOARD}

    def test_reports_what_it_committed(self) -> None:
        clock = Manual()
        p = panel(clock=clock)
        p.controller.tick()
        p.scripted.during = lambda _stage: setattr(clock, "now", clock.now + 2.0)

        p.controller.smooth()

        o = outcome(p.controller)
        assert (o.icon, o.title, o.rest) == (
            Icon.SUCCESS,
            "Settled",
            " — committed as one undo step in KiCad",
        )
        assert o.rows == (
            ("Length", f"{MINUS}2.50 mm"),
            ("Changed", "1 chain, 0 vias"),
            ("Optimized", "38 iterations in 12.4 s (10.0 s in all)"),
            ("Rejected", "1 edge move"),
            ("Scope", "Selection of 12 tracks, 3 vias"),
        )

    def test_reports_a_whole_board_run_and_no_rejected_moves(self) -> None:
        whole = Scope(ScopeKind.BOARD, 1567, 210)
        moved = replace(report((), (via(moved=True),), scope=whole), iterations=1)
        c = opened(run=Scripted(outcome=moved)).controller

        c.smooth()

        assert rows(c)["Scope"] == "Whole board of 1567 tracks, 210 vias"
        assert rows(c)["Changed"] == "0 chains, 1 via"
        assert rows(c)["Rejected"] == "2 edge moves"
        assert rows(c)["Optimized"].startswith("1 iteration in ")

    @pytest.mark.parametrize(
        ("termination", "icon", "title", "rest"),
        [
            (
                Termination.STOPPED,
                Icon.INFO,
                "Stopped",
                " — best result so far committed as one undo step",
            ),
            (
                Termination.TIME_LIMIT,
                Icon.INFO,
                "Stopped at the time limit",
                " — best result committed as one undo step",
            ),
            (
                Termination.ITERATION_CAP,
                Icon.INFO,
                "Stopped at the iteration cap",
                " — best result committed as one undo step",
            ),
            (
                Termination.GAVE_UP,
                Icon.WARNING,
                "Stopped on abnormal bursts",
                " — best result committed; it may fall short of the smoothest",
            ),
        ],
    )
    def test_the_headline_says_how_it_ended(
        self, termination: Termination, icon: Icon, title: str, rest: str
    ) -> None:
        ended = replace(CHANGED, termination=termination)
        c = opened(run=Scripted(outcome=ended)).controller

        c.smooth()

        o = outcome(c)
        assert (o.icon, o.title, o.rest) == (icon, title, rest)

    def test_notes_a_stop_before_the_final_spacing(self) -> None:
        early = replace(STOPPED, before_final_spacing=True)
        c = opened(run=Scripted(outcome=early)).controller

        c.smooth()

        keys = [key for key, _ in outcome(c).rows]
        assert keys == ["Length", "Changed", "Optimized", "Note", "Rejected", "Scope"]
        assert rows(c)["Note"].startswith("Stopped before reaching the final spacing")

    def test_nothing_to_do(self) -> None:
        idle = replace(report(), termination=Termination.NOTHING_TO_DO, iterations=0)
        p = opened(run=Scripted(outcome=idle, stages=STAGES[:-1], progress=()))

        p.controller.smooth()

        c = p.controller
        o = outcome(c)
        assert (o.icon, o.title, o.rest) == (
            Icon.INFO,
            "Nothing to do",
            " — nothing committed",
        )
        assert o.body == NOTHING_TO_DO
        assert o.rows == (("Scope", "Selection of 12 tracks, 3 vias"),)
        assert c.graph.placeholder == NOTHING_TO_OPTIMIZE
        assert c.progress_line == Line("Finished")
        assert State.COMMITTING not in [s for s, _ in p.seen]

    @pytest.mark.parametrize(
        ("termination", "title"),
        [
            (Termination.CONVERGED, "Nothing to do"),
            (Termination.STOPPED, "Stopped; nothing changed"),
        ],
    )
    def test_nothing_changed_after_iterations_says_how_long_it_optimized(
        self, termination: Termination, title: str
    ) -> None:
        unchanged = report(termination=termination)
        c = opened(run=Scripted(outcome=unchanged)).controller

        c.smooth()

        o = outcome(c)
        assert o.title == title
        assert [key for key, _ in o.rows] == ["Optimized", "Scope"]
        assert rows(c)["Optimized"].startswith("38 iterations in 12.4 s (")

    def test_collects_the_warnings_the_run_logs_on_its_thread(self) -> None:
        p = opened()

        def during(stage: Stage) -> None:
            if stage is Stage.READING:
                logger.warning("No copper on net GND3")
                elsewhere = threading.Thread(target=lambda: logger.warning("other"))
                elsewhere.start()
                elsewhere.join()
                logger.info("not a warning")

        p.scripted.during = during
        p.controller.smooth()

        assert outcome(p.controller).warnings == ("No copper on net GND3",)

    @pytest.mark.parametrize(
        "ending",
        [CHANGED, SelectionError("bad"), Panic("boom")],
        ids=["success", "failure", "panic"],
    )
    def test_drops_its_warning_sink_however_it_ends(
        self, ending: RunReport | BaseException, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        live: list[int] = []
        add = cast(Callable[..., int], logger.add)
        remove = cast(Callable[[int], None], logger.remove)

        def adding(*args: object, **kwargs: object) -> int:
            sink = add(*args, **kwargs)
            live.append(sink)
            return sink

        def removing(sink: int) -> None:
            remove(sink)
            live.remove(sink)

        c = opened(run=Scripted(outcome=ending)).controller
        monkeypatch.setattr(logger, "add", adding)
        monkeypatch.setattr(logger, "remove", removing)

        c.smooth()

        assert c.state in (State.DONE, State.FAILED)
        assert live == []

    def test_a_new_run_starts_with_an_empty_graph_and_report(self) -> None:
        seen: list[tuple[int, Outcome | str]] = []
        p = opened()
        p.scripted.progress = LEVELLED
        p.controller.smooth()
        p.scripted.during = lambda _stage: seen.append(
            (len(p.controller.graph.levels), p.controller.report)
        )
        p.scripted.progress = PROGRESS

        p.controller.smooth()

        assert seen[0] == (0, "")
        assert p.controller.graph.levels == ()

    def test_runs_again_from_done(self) -> None:
        run = Scripted()
        c = opened(run=run).controller
        c.smooth()

        c.smooth()

        assert len(run.options) == 2
        assert c.state is State.DONE


class TestStop:
    def test_stops_and_commits_the_best_so_far(self) -> None:
        p = opened()

        def during(stage: Stage) -> None:
            if stage is Stage.OPTIMIZING:
                p.controller.stop()

        run = p.scripted
        run.outcome = STOPPED
        run.during = during
        p.controller.smooth()

        assert run.stop is not None and run.stop()
        assert [s for s, _ in p.seen][-4:] == [
            State.STOPPING,
            State.RUNNING,
            State.COMMITTING,
            State.DONE,
        ]
        assert outcome(p.controller).title == "Stopped"

    def test_stopping_says_so_and_disables_stop(self) -> None:
        seen: list[tuple[str, bool, Line, Outcome | str]] = []
        p = opened()

        def during(stage: Stage) -> None:
            c = p.controller
            if stage is Stage.OPTIMIZING:
                c.stop()
            seen.append((c.stop_label, c.stop_enabled, c.progress_line, c.report))

        p.scripted.outcome = STOPPED
        p.scripted.during = during
        p.controller.smooth()

        assert seen[2:] == [
            (
                "Stopping…",
                False,
                Line("Stopping", " — ending the current step"),
                "",
            ),
            ("Stop", False, Line("Simplifying", " the result"), ""),
            ("Stop", False, Line("Committing to KiCad"), ""),
        ]

    def test_the_graph_takes_the_points_until_the_last(self) -> None:
        p = opened()

        def during(stage: Stage) -> None:
            if stage is Stage.OBSTACLES:
                p.controller.stop()

        p.scripted.outcome = STOPPED
        p.scripted.during = during
        p.controller.smooth()

        assert len(p.controller.graph.points) == len(PROGRESS)

    def test_before_optimizing_nothing_changes(self) -> None:
        p = opened()

        def during(stage: Stage) -> None:
            if stage is Stage.OBSTACLES:
                p.controller.stop()

        p.scripted.outcome = UNCHANGED_STOP
        p.scripted.stages = STAGES[:2]
        p.scripted.during = during
        p.controller.smooth()

        c = p.controller
        o = outcome(c)
        assert (o.title, o.rest) == ("Stopped; nothing changed", " — nothing committed")
        assert o.rows == (("Scope", "Selection of 12 tracks, 3 vias"),)
        assert c.graph.placeholder == NO_OPTIMIZATION
        assert State.COMMITTING not in [s for s, _ in p.seen]

    def test_stop_while_simplifying_does_nothing(self) -> None:
        p = opened()
        states: list[State] = []

        def during(stage: Stage) -> None:
            if stage is Stage.SIMPLIFYING:
                p.controller.stop()
                states.append(p.controller.state)

        run = p.scripted
        run.during = during
        p.controller.smooth()

        assert states == [State.RUNNING]
        assert run.stop is not None and not run.stop()
        assert outcome(p.controller).title == "Settled"

    def test_stop_outside_a_run_does_nothing(self) -> None:
        c = opened().controller

        c.stop()

        assert c.state is State.IDLE


def levels_seen(p: Panel) -> list[tuple[int | None, bool]]:
    """After each change while optimizing, the level the progress line
    shows, None before any, and whether Next level is on."""
    seen: list[tuple[int | None, bool]] = []
    c = p.controller

    def watch() -> None:
        if c.state is State.RUNNING and c.progress_line.bold == "Optimizing":
            line = c.progress_line.rest
            level = next((n for n in range(1, 4) if f"level {n} of" in line), None)
            seen.append((level, c.next_level_enabled))

    p.watchers.append(watch)
    return seen


class TestNextLevel:
    def test_is_on_only_while_optimizing_before_the_final_level(self) -> None:
        p = opened()
        p.scripted.progress = LEVELLED
        seen = levels_seen(p)
        c = p.controller
        assert not c.next_level_enabled

        c.smooth()

        # Off while it sets up, before any progress.
        assert set(seen) == {(None, False), (1, True), (2, True), (3, False)}
        assert not c.next_level_enabled

    def test_is_off_at_one_spacing(self) -> None:
        p = opened()
        seen = levels_seen(p)

        p.controller.smooth()

        assert seen
        assert not any(on for _, on in seen)

    def test_is_off_before_optimizing_and_after(self) -> None:
        p = opened()
        p.scripted.progress = LEVELLED
        c = p.controller
        states: list[tuple[Stage, bool]] = []
        p.scripted.during = lambda stage: states.append((stage, c.next_level_enabled))

        c.smooth()

        assert [on for stage, on in states if stage is not Stage.OPTIMIZING] == [
            False
        ] * (len(STAGES) - 1)

    def test_a_press_asks_once_and_turns_it_off_until_the_next_level(
        self,
    ) -> None:
        p = opened()
        c = p.controller
        p.scripted.progress = LEVELLED
        asked: list[bool] = []
        shown: list[tuple[bool, str]] = []
        pressed: list[bool] = []

        def watch() -> None:
            last = c.progress_line.rest
            if "iteration 1" in last and not pressed:
                pressed.append(True)
                c.next_level()
                run = p.scripted
                assert run.skip is not None
                asked.extend([run.skip(0), run.skip(0)])
                shown.append((c.next_level_enabled, c.next_level_label))
            if "iteration 3" in last and len(shown) == 1:
                shown.append((c.next_level_enabled, c.next_level_label))

        p.watchers.append(watch)
        c.smooth()

        assert asked == [True, False]
        assert shown == [(False, MOVING_ON), (True, NEXT_LEVEL)]

    def test_a_press_the_run_left_its_level_before_reading_is_dropped(
        self,
    ) -> None:
        p = opened()
        c = p.controller
        p.scripted.progress = LEVELLED
        asked: list[bool] = []
        shown: list[tuple[bool, str]] = []
        pressed: list[int] = []

        def watch() -> None:
            last = c.progress_line.rest
            skip = p.scripted.skip
            if "iteration 2" in last and not pressed:
                pressed.append(0)
                # Made at level 0, which then settles by itself.
                c.next_level()
                shown.append((c.next_level_enabled, c.next_level_label))
            if "iteration 3" in last and len(pressed) == 1:
                pressed.append(1)
                shown.append((c.next_level_enabled, c.next_level_label))
                assert skip is not None
                asked.extend([skip(1), skip(0)])
                c.next_level()
                asked.append(skip(1))

        p.watchers.append(watch)
        c.smooth()

        assert shown == [(False, MOVING_ON), (True, NEXT_LEVEL)]
        assert asked == [False, False, True]

    def test_a_press_while_it_is_off_asks_nothing(self) -> None:
        p = opened()
        c = p.controller

        c.next_level()
        c.smooth()

        run = p.scripted
        assert run.skip is not None and not run.skip(0)

    def test_a_stop_turns_it_off(self) -> None:
        p = opened()
        c = p.controller
        p.scripted.progress = LEVELLED
        p.scripted.outcome = STOPPED
        after: list[bool] = []

        def during(stage: Stage) -> None:
            if stage is Stage.OPTIMIZING:
                c.stop()
                after.append(c.next_level_enabled)
                c.next_level()

        p.scripted.during = during
        c.smooth()

        assert after == [False]
        run = p.scripted
        assert run.skip is not None and not run.skip(0)

    def test_a_stop_after_a_press_no_longer_says_it_moves_on(self) -> None:
        p = opened()
        c = p.controller
        p.scripted.progress = LEVELLED[:2]
        p.scripted.outcome = STOPPED
        labels: list[str] = []

        def during(stage: Stage) -> None:
            if stage is Stage.OPTIMIZING:
                c.next_level()
                labels.append(c.next_level_label)
                c.stop()
                labels.append(c.next_level_label)

        p.scripted.during = during
        c.smooth()

        assert labels == [MOVING_ON, NEXT_LEVEL]
        assert c.next_level_label == NEXT_LEVEL

    def test_is_off_during_an_unhop(self) -> None:
        p = opened()
        c = p.controller
        seen: list[bool] = []
        p.unhopping.during = lambda _stage: seen.append(c.next_level_enabled)

        c.unhop()

        assert seen == [False, False]


class TestUnhop:
    def test_shows_its_stages_in_its_status_line_until_done(self) -> None:
        clock = Manual()
        statuses: list[str] = []
        p = panel(clock=clock)
        p.controller.tick()

        def during(_stage: Stage) -> None:
            clock.now += 1.5
            statuses.append(p.controller.status(Operation.UNHOP))

        p.unhopping.during = during
        assert p.controller.unhop()

        assert statuses == ["Reading the board… 1.5 s", "Committing to KiCad… 3.0 s"]
        assert [s for s, _ in p.seen][-3:] == [
            State.RUNNING,
            State.COMMITTING,
            State.DONE,
        ]
        assert p.controller.status(Operation.UNHOP) == (
            "Removed 3 detours (6 vias) on 2 nets · just now"
        )
        assert p.unhopping.calls == 1 and p.scripted.options == []

    def test_a_failure_puts_its_last_result_back_in_its_status_line(self) -> None:
        p = opened()
        p.unhopping.outcome = KiCadConnectionError("gone")

        p.controller.unhop()

        assert p.controller.status(Operation.UNHOP) == "No result yet"

    def test_leaves_smooths_progress_line_empty_while_it_runs(self) -> None:
        lines: list[tuple[Line, str]] = []
        p = opened()
        c = p.controller
        c.smooth()
        p.unhopping.during = lambda _stage: lines.append((c.progress_line, c.elapsed))

        c.unhop()

        assert lines == [(Line(""), "")] * len(UNHOP_STAGES)
        assert (c.progress_line, c.elapsed) == (Line("", "Ready"), "")

    def test_reports_what_it_removed_with_the_vias_to_copy(self) -> None:
        c = opened().controller

        c.unhop()

        assert outcome(c) == Outcome(
            Icon.SUCCESS,
            "Removed 3 detours (6 vias) on 2 nets",
            body="Scope: whole board",
            detail="Nets changed: CLK, SIG\n"
            "SIG: moved 2 tracks from B.Cu to F.Cu and deleted the vias at "
            "(4.000, 3.000) and (9.000, 3.000)\n"
            "SIG: moved 3 tracks from B.Cu to F.Cu and deleted the vias at "
            "(4.000, 13.000) and (9.000, 13.000)\n"
            "CLK: moved 1 track from B.Cu to F.Cu and deleted the vias at "
            "(4.000, 23.000) and (11.500, 23.000)",
        )
        assert c.status(Operation.UNHOP) == (
            "Removed 3 detours (6 vias) on 2 nets · just now"
        )
        assert c.status(Operation.SMOOTH) == "No result yet"

    def test_detours_left_are_counted_not_listed(self) -> None:
        c = opened(unhop=ScriptedUnhop(outcome=LEFT)).controller

        c.unhop()

        headline = "No detours removed; 3 left"
        assert outcome(c) == Outcome(Icon.INFO, headline, body="Scope: selection")
        assert c.status(Operation.UNHOP) == f"{headline} · just now"

    def test_none_found(self) -> None:
        c = opened(unhop=ScriptedUnhop(outcome=NONE_FOUND)).controller

        c.unhop()

        assert outcome(c).title == "No detours found"
        assert c.status(Operation.UNHOP) == "No detours found · just now"

    @pytest.mark.parametrize(
        "ending",
        [REMOVED, BoardChangedError(("t1",))],
        ids=["removed", "failed"],
    )
    def test_keeps_the_warnings_its_thread_logs(
        self, ending: UnhopReport | BaseException
    ) -> None:
        run = ScriptedUnhop(outcome=ending)
        run.during = lambda stage: (
            logger.warning("Cannot read the project file")
            if stage is Stage.READING
            else None
        )
        c = opened(unhop=run).controller

        c.unhop()

        assert outcome(c).warnings == ("Cannot read the project file",)

    def test_with_a_smooth_field_invalid_smooths_line_asks_for_a_fix(self) -> None:
        c = opened().controller
        c.edit(PanelFields(time_limit="0"))

        c.unhop()

        assert c.progress_line == Line("", "Ready — fix the marked field to smooth")
        assert c.status(Operation.UNHOP).startswith("Removed 3 detours")

    def test_a_field_made_invalid_after_a_smooth_asks_for_a_fix(self) -> None:
        c = opened().controller
        c.smooth()

        c.edit(PanelFields(time_limit="0"))

        assert c.progress_line == Line("", "Ready — fix the marked field to smooth")

    def test_leaves_smooths_status_and_graph(self) -> None:
        titles: list[str] = []
        p = opened()
        c = p.controller
        c.smooth()
        graph = c.graph
        smoothed = c.status(Operation.SMOOTH)
        p.unhopping.during = lambda _stage: titles.append(c.graph_title)

        c.unhop()

        assert c.graph == graph
        assert c.graph_title == "Length change before simplifying, mm"
        assert titles == ["Length change before simplifying, mm"] * 2
        assert c.status(Operation.SMOOTH) == smoothed
        assert smoothed.startswith("Settled: 1 chain, 0 vias changed · ")

    def test_disables_smooth_and_every_field_while_it_runs_and_the_reverse(
        self,
    ) -> None:
        seen: list[tuple[bool, bool, bool]] = []
        p = opened()

        def look(_stage: Stage) -> None:
            c = p.controller
            seen.append((c.smooth_enabled, c.unhop_enabled, c.editable))

        p.unhopping.during = look
        p.scripted.during = look
        p.controller.unhop()
        p.controller.smooth()

        assert seen == [(False, False, False)] * (len(UNHOP_STAGES) + len(STAGES))
        assert p.controller.smooth_enabled and p.controller.unhop_enabled

    def test_an_invalid_field_disables_smooth_and_not_unhop(self) -> None:
        p = opened()
        c = p.controller

        c.edit(PanelFields(repulsion="-1"))

        assert not c.smooth_enabled and c.unhop_enabled
        assert c.unhop()
        assert p.unhopping.calls == 1

    def test_is_disabled_until_the_panel_can_run(self) -> None:
        c = panel(spawn=Spawned()).controller

        assert not c.unhop_enabled
        assert not c.unhop()

    def test_has_no_stop(self) -> None:
        seen: list[tuple[bool, State]] = []
        p = opened()
        c = p.controller

        def during(_stage: Stage) -> None:
            c.stop()
            seen.append((c.stop_enabled, c.state))

        p.unhopping.during = during
        c.unhop()

        assert seen == [(False, State.RUNNING), (False, State.COMMITTING)]
        assert outcome(c).title == "Removed 3 detours (6 vias) on 2 nets"

    def test_says_how_it_commits_while_it_runs(self) -> None:
        seen: list[str | Outcome] = []
        p = opened()
        p.unhopping.during = lambda _stage: seen.append(p.controller.report)

        p.controller.unhop()

        assert seen == [UNHOP_HINT, COMMITTING_HINT]
        assert "Stop" not in UNHOP_HINT

    def test_kicad_busy_shows_and_keeps_the_last_result(self) -> None:
        p = opened()
        p.controller.unhop()
        before = p.controller.status(Operation.UNHOP)
        p.unhopping.outcome = ApiError("busy", code=ApiStatusCode.AS_BUSY)
        p.unhopping.stages = UNHOP_STAGES[:1]

        p.controller.unhop()

        c = p.controller
        assert outcome(c) == Outcome(
            Icon.WARNING,
            "KiCad is busy",
            " — nothing committed",
            "Close any open tool or dialog in KiCad's PCB editor, then Unhop again.",
        )
        assert c.progress_line == Line("", "Ready")
        assert c.status(Operation.UNHOP) == before

    def test_a_failure_in_the_push_says_the_commit_may_have_landed(self) -> None:
        lost = CommitUncertainError("Lost the connection; it may have landed")
        c = opened(unhop=ScriptedUnhop(outcome=lost)).controller

        c.unhop()

        assert outcome(c).title == "The commit may have landed"
        assert c.status(Operation.UNHOP) == "The commit may have landed · just now"

    @pytest.mark.parametrize(
        ("error", "title", "body"),
        [
            (
                SelectionError("selection has no tracks or vias"),
                "Nothing to unhop",
                "Selection has no tracks or vias. Select both vias of a detour and "
                "the tracks between them, or nothing for the whole board.",
            ),
            (
                BoardChangedError(("t1",)),
                "The board changed during the run",
                "Tracks or vias the run read were edited in KiCad meanwhile. "
                "Unhop again.",
            ),
            (
                NoBoardError("No board is open in KiCad"),
                "No board open",
                "Open a board in KiCad's PCB editor, then Unhop again.",
            ),
        ],
        ids=lambda v: type(v).__name__ if isinstance(v, BaseException) else "",
    )
    def test_a_failure_is_worded_for_unhop(
        self, error: BaseException, title: str, body: str
    ) -> None:
        c = opened(unhop=ScriptedUnhop(outcome=error)).controller

        c.unhop()

        assert (outcome(c).title, outcome(c).body) == (title, body)
        assert c.status(Operation.UNHOP) == "No result yet"

    def test_closing_asks_nothing_and_closes_once_it_ends(self) -> None:
        answers: list[tuple[bool, bool]] = []
        statuses: list[str] = []
        p = opened()
        c = p.controller

        def during(stage: Stage) -> None:
            if stage is Stage.READING:
                answers.append((c.close_asks, c.close()))
            statuses.append(c.status(Operation.UNHOP))

        p.unhopping.during = during
        c.unhop()

        assert answers == [(False, False)]
        assert statuses == ["Closing when the run ends…"] * len(UNHOP_STAGES)
        assert p.closed == [True]
        assert outcome(c).title == "Removed 3 detours (6 vias) on 2 nets"

    def test_a_smooth_after_an_unhop_says_smooths_words(self) -> None:
        seen: list[tuple[str | Outcome, str]] = []
        p = opened()
        p.controller.unhop()
        p.scripted.during = lambda stage: (
            seen.append((p.controller.report, p.controller.close_question))
            if stage is Stage.READING
            else None
        )

        p.controller.smooth()

        assert seen == [("", "Stop it and commit the best result so far, then close?")]


class TestStatusLines:
    def test_say_no_result_yet_at_launch(self) -> None:
        c = opened().controller

        assert c.status(Operation.SMOOTH) == "No result yet"
        assert c.status(Operation.UNHOP) == "No result yet"

    def test_smooth_gives_its_ending_and_counts(self) -> None:
        c = opened().controller

        c.smooth()

        assert c.status(Operation.SMOOTH) == (
            "Settled: 1 chain, 0 vias changed · just now"
        )

    def test_a_smooth_that_changed_nothing_says_so(self) -> None:
        c = opened(run=Scripted(outcome=report())).controller

        c.smooth()

        assert c.status(Operation.SMOOTH) == "Nothing to do · just now"

    def test_a_smooth_stopped_before_it_changed_anything_keeps_the_last(
        self,
    ) -> None:
        p = opened()
        p.controller.smooth()
        before = p.controller.status(Operation.SMOOTH)
        p.scripted.outcome = UNCHANGED_STOP

        p.controller.smooth()

        assert p.controller.status(Operation.SMOOTH) == before

    def test_a_failed_smooth_keeps_the_last(self) -> None:
        p = opened()
        p.controller.smooth()
        before = p.controller.status(Operation.SMOOTH)
        p.scripted.outcome = KiCadConnectionError("gone")

        p.controller.smooth()

        assert p.controller.status(Operation.SMOOTH) == before

    def test_a_smooth_stopped_after_changing_something_says_stopped(
        self,
    ) -> None:
        c = opened(run=Scripted(outcome=STOPPED)).controller

        c.smooth()

        assert c.status(Operation.SMOOTH) == (
            "Stopped: 1 chain, 0 vias changed · just now"
        )

    def test_a_smooth_that_may_have_committed_says_so(self) -> None:
        p = opened()
        p.controller.smooth()
        p.scripted.outcome = CommitUncertainError("Lost the connection")

        p.controller.smooth()

        assert p.controller.status(Operation.SMOOTH) == (
            "The commit may have landed · just now"
        )

    def test_unhops_keeps_its_result_during_a_smooth(self) -> None:
        seen: list[str] = []
        p = opened()
        p.controller.unhop()
        before = p.controller.status(Operation.UNHOP)
        p.scripted.during = lambda _stage: seen.append(
            p.controller.status(Operation.UNHOP)
        )

        p.controller.smooth()

        assert seen and set(seen) == {before}

    def test_say_how_long_ago(self) -> None:
        clock = Manual()
        p = panel(clock=clock)
        p.controller.tick()

        p.controller.unhop()
        clock.now += 61

        assert p.controller.status(Operation.UNHOP).endswith(" · 1 min ago")

    def test_a_board_switch_clears_both(self) -> None:
        board = ten_tracks_four_vias()
        p = panel(board, clock=Ticking(step=2.0))
        p.controller.tick()
        p.controller.smooth()
        p.controller.unhop()
        board.document = DocumentSpecifier(board_filename="other.kicad_pcb")

        p.controller.tick()

        assert p.controller.status(Operation.SMOOTH) == "No result yet"
        assert p.controller.status(Operation.UNHOP) == "No result yet"


VIOLATIONS = (
    Violation("Chain /USB_D+ on F.Cu", "pad J3.4", (12.3, 40.115), 0.008, 0.15),
    Violation("Via /SDA", "track /SCL", (30.02, 18.5), 0.21, 0.2),
)

NOT_FROM_PANEL_RUNS: frozenset[type[BaseException]] = frozenset(
    {
        KeyboardInterrupt,  # the run is on a worker thread
        PlotUnavailableError,  # the panel never plots
        SettingsError,  # the panel's write of the settings never raises
    }
)
"""The mapped errors a panel run never raises."""
PANEL_FAILURES: tuple[BaseException, ...] = (
    SelectionError("selection has no tracks or vias"),
    ChainError("no tracks that can be modified"),
    BoardChangedError(("t1",)),
    CommitUncertainError("Lost the connection; it may have landed"),
    CreateItemsError("KiCad created 0 of 2 tracks"),
    DeleteItemsError("KiCad deleted 0 of 2 tracks"),
    InsideClearanceError(VIOLATIONS),
    NoBoardError("No board is open in KiCad"),
    ApiError("nope"),
    KiCadConnectionError("no socket"),
)
"""One of each mapped error a panel run can raise."""


class TestErrors:
    @pytest.mark.parametrize(
        ("error", "icon", "title", "body", "detail"),
        [
            (
                ApiError("busy", code=ApiStatusCode.AS_BUSY),
                Icon.WARNING,
                "KiCad is busy",
                "Close any open tool or dialog in KiCad's PCB editor, then Smooth "
                "again.",
                "",
            ),
            (
                KiCadConnectionError("no socket"),
                Icon.CRITICAL,
                "Cannot reach KiCad",
                "Start KiCad 10 or later with the API server on (Preferences > "
                "Plugins), or retry: a request timed out after 30 s.",
                "no socket",
            ),
            (
                NoBoardError("No board is open in KiCad's PCB editor (x)"),
                Icon.CRITICAL,
                "No board open",
                "Open a board in KiCad's PCB editor, then Smooth again.",
                "",
            ),
            (
                SelectionError("selection has no tracks or vias"),
                Icon.INFO,
                "Nothing to smooth",
                "Selection has no tracks or vias. Select unlocked tracks or vias, "
                "or nothing for the whole board.",
                "",
            ),
            (
                ChainError("selection has no tracks that can be modified"),
                Icon.INFO,
                "Nothing to smooth",
                "Selection has no tracks that can be modified. Select unlocked "
                "tracks or vias, or nothing for the whole board.",
                "",
            ),
            (
                InsideClearanceError(VIOLATIONS, UserFrame()),
                Icon.CRITICAL,
                "Starts inside a clearance",
                "Move the copper apart or relax the rules, then Smooth again. "
                "2 places:",
                "\n".join(v.describe(UserFrame()) for v in VIOLATIONS),
            ),
            (
                BoardChangedError(("t1", "v2")),
                Icon.WARNING,
                "The board changed during the run",
                "Tracks or vias the run read were edited in KiCad meanwhile. Select "
                "them again and Smooth.",
                "t1, v2",
            ),
            (
                CreateItemsError("KiCad created 0 of 2 tracks"),
                Icon.CRITICAL,
                "KiCad refused the change",
                "KiCad rejected the request. Try again; if it persists, the detail "
                "below says why.",
                "KiCad created 0 of 2 tracks",
            ),
            (
                ApiError("nope"),
                Icon.CRITICAL,
                "KiCad refused the change",
                "KiCad rejected the request. Try again; if it persists, the detail "
                "below says why.",
                "nope",
            ),
        ],
        ids=lambda v: type(v).__name__ if isinstance(v, BaseException) else "",
    )
    def test_a_failure_says_what_failed_and_what_to_do(
        self,
        error: Exception,
        icon: Icon,
        title: str,
        body: str,
        detail: str,
        run_logs: Path,
    ) -> None:
        c = opened(run=Scripted(outcome=error)).controller
        c.edit(EDITED)

        c.smooth()

        assert c.state is State.FAILED
        assert outcome(c) == Outcome(
            icon,
            title,
            " — nothing committed",
            body,
            (),
            logged(detail, run_logs) if icon is Icon.CRITICAL else detail,
            places=tuple(Place(v.describe(UserFrame())) for v in VIOLATIONS)
            if isinstance(error, InsideClearanceError)
            else (),
        )
        assert c.fields == EDITED
        assert c.smooth_enabled and not c.stop_enabled
        assert c.editable

    def test_a_via_the_run_added_is_named_as_added_by_the_checkbox(self) -> None:
        places = (
            Violation("via g", "via h", (1.0, 2.0), 0.1, 0.2),
            Violation("via v", "track t", (3.0, 4.0), 0.1, 0.2),
        )
        error = InsideClearanceError(places, UserFrame(), added=("g", "h"))

        assert failure(error, Operation.SMOOTH).detail == (
            "at (1.000, 2.000) mm: via g (added by Add free vias) is 0.100 mm "
            "from via h (added by Add free vias), 0.200 mm required\n"
            "at (3.000, 4.000) mm: via v is 0.100 mm from track t, "
            "0.200 mm required"
        )

    @pytest.mark.parametrize("error", PANEL_FAILURES, ids=lambda e: type(e).__name__)
    def test_guidance_is_what_the_panel_shows_without_the_error_icon(
        self, error: BaseException
    ) -> None:
        icon = failure(error, Operation.SMOOTH).icon

        assert is_guidance(error) == (icon is not Icon.CRITICAL)

    def test_every_mapped_error_a_run_can_raise_is_sampled(self) -> None:
        sampled = {type(e) for e in PANEL_FAILURES}

        assert sampled == set(MAPPED_ERRORS) - NOT_FROM_PANEL_RUNS

    @pytest.mark.parametrize("error", PANEL_FAILURES, ids=lambda e: type(e).__name__)
    def test_every_mapped_error_a_run_can_raise_has_its_own_wording(
        self, error: BaseException
    ) -> None:
        assert (
            failure(error, Operation.SMOOTH).title
            != failure(RuntimeError("boom"), Operation.SMOOTH).title
        )

    def test_a_commit_that_may_have_landed_does_not_say_nothing_committed(
        self,
    ) -> None:
        lost = CommitUncertainError("Lost the connection; it may have landed")
        c = opened(run=Scripted(outcome=lost)).controller

        c.smooth()

        o = outcome(c)
        assert (o.icon, o.title, o.rest, o.detail) == (
            Icon.WARNING,
            "The commit may have landed",
            "",
            str(lost),
        )
        assert c.progress_line == Line("Failed", " while committing")

    @pytest.mark.parametrize(
        ("stages", "doing"),
        [
            ((), "connecting to KiCad"),
            (STAGES[:1], "reading the board"),
            (STAGES[:2], "building obstacles"),
            (STAGES[:3], "optimizing"),
        ],
    )
    def test_the_progress_line_names_the_stage_it_failed_in(
        self, stages: tuple[Stage, ...], doing: str
    ) -> None:
        p = opened(run=Scripted(outcome=SelectionError("bad"), stages=stages))

        p.controller.smooth()

        assert p.controller.progress_line == Line("Failed", f" while {doing}")

    def test_a_failure_before_optimizing_leaves_the_graph_saying_so(self) -> None:
        p = opened(run=Scripted(outcome=SelectionError("bad"), stages=STAGES[:2]))

        p.controller.smooth()

        assert p.controller.graph.placeholder == NO_OPTIMIZATION

    def test_a_failure_while_optimizing_keeps_the_curve_and_its_last_figure(
        self,
    ) -> None:
        p = opened(run=Scripted(outcome=SelectionError("bad"), stages=STAGES[:3]))

        p.controller.smooth()

        c = p.controller
        assert len(c.graph.points) == len(PROGRESS)
        assert c.graph_figure.startswith("last ")

    def test_an_unexpected_error_is_named_logged_and_detailed(
        self, log: list[str]
    ) -> None:
        c = opened(run=Scripted(outcome=RuntimeError("boom"))).controller

        c.smooth()

        o = outcome(c)
        assert (o.icon, o.title) == (Icon.CRITICAL, "Unexpected error")
        assert o.detail.startswith("RuntimeError: boom\n\nTraceback")
        assert any("Traceback" in line for line in log)
        assert o.warnings == ()

    def test_a_panic_fails_the_run_and_is_logged(self, log: list[str]) -> None:
        c = opened(run=Scripted(outcome=Panic("boom"))).controller

        c.smooth()

        assert c.state is State.FAILED
        assert outcome(c).detail.startswith("Panic: boom")
        assert any("Traceback" in line for line in log)
        assert c.close()

    @pytest.mark.parametrize("error", [RuntimeError("boom"), Panic("boom")])
    def test_an_unexpected_probe_failure_is_named_and_the_next_probe_runs(
        self, error: BaseException, log: list[str]
    ) -> None:
        probes = Answers([error, ten_tracks_four_vias()])
        p = panel(probe=probes, clock=Ticking(step=2.0))

        p.controller.tick()
        assert p.controller.scope_line == Line(
            "", f"Unexpected error: {type(error).__name__}: boom"
        )
        assert any("Traceback" in line for line in log)
        p.controller.tick()

        assert probes.calls == 2
        assert p.controller.scope_line == WHOLE_BOARD

    def test_keeps_the_warnings_the_run_logged(self) -> None:
        def during(stage: Stage) -> None:
            if stage is Stage.READING:
                logger.warning("Cannot read the project file")

        ending = InsideClearanceError(VIOLATIONS, UserFrame())
        run = Scripted(outcome=ending, stages=STAGES[:3], during=during)
        c = opened(run=run).controller

        c.smooth()

        assert c.state is State.FAILED
        assert outcome(c).warnings == ("Cannot read the project file",)


THREE_PLACES = (
    Violation(
        "Chain /A<B> on F.Cu",
        "pad J3.4",
        (12.3, 40.115),
        0.008,
        0.15,
        subject_ids=("t1",),
        obstacle_ids=("p4",),
    ),
    Violation("Via /SDA & /SCL", "the board edge", (30.02, 18.5), 0.21, None),
    Violation(
        "Via /SDA",
        "track /SCL",
        (31.0, 18.5),
        0.21,
        0.2,
        subject_ids=("v1",),
        obstacle_ids=("t2", "v1"),
    ),
)
"""A refusal's places, the second without ids."""


def refusal() -> InsideClearanceError:
    return InsideClearanceError(THREE_PLACES, UserFrame())


def refused(
    *,
    spawn: Spawn = lambda work, daemon: work(),
    probe: Callable[[BoardId | None], Probe] | None = None,
    clock: Callable[[], float] | None = None,
) -> Panel:
    """A panel showing a refusal with THREE_PLACES."""
    p = panel(spawn=spawn, probe=probe, clock=clock)
    if isinstance(spawn, Spawned):
        p.controller.tick()
        spawn.finish()
    else:
        p.controller.tick()
    p.scripted.outcome = refusal()
    p.scripted.stages = STAGES[:3]
    p.controller.smooth()
    if isinstance(spawn, Spawned):
        spawn.finish()
    assert p.controller.state is State.FAILED
    return p


class TestPlaces:
    def test_each_place_carries_its_line_and_the_ids_it_names(self) -> None:
        o = failure(refusal(), Operation.SMOOTH)

        assert o.places == (
            Place(THREE_PLACES[0].describe(UserFrame()), ("t1", "p4")),
            Place(THREE_PLACES[1].describe(UserFrame())),
            Place(THREE_PLACES[2].describe(UserFrame()), ("v1", "t2")),
        )
        assert o.detail == "\n".join(p.text for p in o.places)
        assert o.after_places == ""

    def test_what_follows_the_places_is_the_runs_log(self, run_logs: Path) -> None:
        o = outcome(refused().controller)

        assert o.after_places == logged("x", run_logs)[1:]

    @pytest.mark.parametrize(
        "error",
        [e for e in PANEL_FAILURES if not isinstance(e, InsideClearanceError)],
        ids=lambda e: type(e).__name__,
    )
    def test_no_other_failure_has_places(self, error: BaseException) -> None:
        o = failure(error, Operation.SMOOTH)

        assert o.places == ()
        assert o.after_places == o.detail

    def test_a_click_shows_its_places_items_and_marks_it(self) -> None:
        p = refused()
        assert p.controller.shown_place is None

        p.controller.show_place(2)

        assert p.shown.asked == [("v1", "t2")]
        assert p.controller.shown_place == 2
        assert outcome(p.controller).title == "Starts inside a clearance"

    def test_the_call_runs_on_a_daemon_worker(self) -> None:
        spawned = Spawned()
        p = refused(spawn=spawned)

        p.controller.show_place(0)

        assert p.shown.asked == [] and p.controller.shown_place == 0
        assert spawned.daemons[-1]
        spawned.finish()
        assert p.shown.asked == [("t1", "p4")]

    def test_a_place_without_ids_does_nothing(self) -> None:
        p = refused()

        p.controller.show_place(1)

        assert p.shown.asked == [] and p.controller.shown_place is None

    def test_no_outcome_with_places_shows_nothing(self) -> None:
        p = opened()

        p.controller.show_place(0)
        p.controller.smooth()
        p.controller.show_place(0)

        assert p.shown.asked == [] and p.controller.shown_place is None

    def test_a_click_while_one_runs_is_ignored(self) -> None:
        spawned = Spawned()
        p = refused(spawn=spawned)
        p.controller.show_place(0)

        p.controller.show_place(2)

        assert p.controller.shown_place == 0
        spawned.finish()
        assert p.shown.asked == [("t1", "p4")]
        p.controller.show_place(2)
        spawned.finish()
        assert p.shown.asked == [("t1", "p4"), ("v1", "t2")]

    @pytest.mark.parametrize(
        ("error", "says"),
        [
            (
                ApiError("busy", code=ApiStatusCode.AS_BUSY),
                "KiCad is busy — close any open tool or dialog in the PCB editor "
                "and retry",
            ),
            (SelectionError("The items are gone"), "The items are gone"),
            (NoBoardError("No board is open"), "No board is open"),
            (ApiError("nope"), "KiCad refused the request: nope"),
            (Panic("boom"), "Unexpected error: Panic: boom"),
        ],
        ids=lambda v: type(v).__name__ if isinstance(v, BaseException) else "",
    )
    def test_a_failed_click_shows_beside_the_list_and_probes_leave_it(
        self, error: BaseException, says: str, log: list[str]
    ) -> None:
        clock = Manual()
        p = refused(clock=clock)
        c = p.controller
        report = c.report
        assert c.click_failure == ""
        p.shown.error = error

        c.show_place(0)

        assert c.click_failure == says
        assert c.scope_line == WHOLE_BOARD
        assert c.report == report and c.state is State.FAILED
        assert any("Traceback" in line for line in log) == isinstance(error, Panic)
        clock.now = 60.0
        c.tick()
        assert c.click_failure == says and c.shown_place == 0

    def test_the_next_click_clears_a_failure_as_it_is_made(self) -> None:
        spawned = Spawned()
        p = refused(spawn=spawned)
        p.shown.error = SelectionError("gone")
        p.controller.show_place(0)
        spawned.finish()
        assert p.controller.click_failure == "gone"

        p.controller.show_place(2)

        assert p.controller.click_failure == ""

    def test_a_new_run_clears_a_failed_click(self) -> None:
        p = refused()
        p.shown.error = SelectionError("gone")
        p.controller.show_place(0)
        during: list[str] = []
        p.scripted.during = lambda _stage: during.append(p.controller.click_failure)

        p.controller.smooth()

        assert during and not any(during)
        assert p.controller.click_failure == ""

    def test_a_board_switch_clears_a_failed_click(self) -> None:
        clock = Manual()
        board = ten_tracks_four_vias()
        p = refused(probe=prober(board), clock=clock)
        p.shown.error = SelectionError("gone")
        p.controller.show_place(0)
        board.document = DocumentSpecifier(board_filename="other.kicad_pcb")
        clock.now = 60.0

        p.controller.tick()

        assert p.controller.title.endswith("other.kicad_pcb")
        assert p.controller.click_failure == ""

    @pytest.mark.parametrize("error", [None, SelectionError("gone"), Panic("boom")])
    def test_no_run_starts_from_a_click_until_a_probe_sent_after_it_answers(
        self, error: BaseException | None
    ) -> None:
        spawned = Spawned()
        p = refused(spawn=spawned)
        c = p.controller
        c.tick()
        spawned.finish()
        assert c.smooth_enabled and c.unhop_enabled
        p.shown.error = error

        def refuses() -> bool:
            runs = len(p.scripted.options), p.unhopping.calls
            assert not c.smooth_enabled and not c.unhop_enabled
            assert not c.smooth() and not c.unhop()
            return (len(p.scripted.options), p.unhopping.calls) == runs

        c.show_place(0)
        assert refuses()
        (click,) = spawned.waiting
        spawned.waiting.clear()
        click()

        assert refuses()
        # The click's end sent the probe, with no tick.
        (probe,) = spawned.waiting
        spawned.waiting.clear()
        probe()
        assert c.smooth_enabled and c.unhop_enabled
        assert c.smooth()

    @pytest.mark.parametrize("answers_first", [True, False])
    def test_a_probe_sent_before_a_click_ends_does_not_enable_a_run(
        self, answers_first: bool
    ) -> None:
        spawned = Spawned()
        p = refused(spawn=spawned)
        c = p.controller
        c.tick()
        c.show_place(0)
        probe, click = spawned.waiting
        spawned.waiting.clear()

        for work in (probe, click) if answers_first else (click, probe):
            work()
            assert not c.smooth_enabled and not c.unhop_enabled

        c.tick()
        (fresh,) = spawned.waiting
        spawned.waiting.clear()
        fresh()
        assert c.smooth_enabled and c.unhop_enabled

    def test_no_probe_is_sent_while_a_click_is_out(self) -> None:
        spawned = Spawned()
        clock = Manual()
        p = refused(spawn=spawned, clock=clock)
        p.controller.tick()
        spawned.finish()
        p.controller.show_place(0)
        clock.now = 60.0

        p.controller.tick()

        assert len(spawned.waiting) == 1

    @pytest.mark.parametrize(
        "error",
        [
            ApiError("busy", code=ApiStatusCode.AS_BUSY),
            KiCadConnectionError("down"),
            ApiError("nope"),
        ],
        ids=["busy", "unreachable", "refused"],
    )
    def test_a_failed_probe_after_a_click_keeps_runs_off_until_one_succeeds(
        self, error: BaseException
    ) -> None:
        clock = Manual()
        read = prober(ten_tracks_four_vias())
        failing: list[BaseException] = []

        def probe(known: BoardId | None) -> Probe:
            if failing:
                raise failing[0]
            return read(known)

        p = refused(probe=probe, clock=clock)
        c = p.controller
        failing.append(error)

        c.show_place(0)
        for clock.now in (60.0, 120.0):
            c.tick()
            assert not c.smooth_enabled and not c.unhop_enabled

        failing.clear()
        clock.now = 180.0
        c.tick()
        assert c.smooth_enabled and c.unhop_enabled

    def test_a_worker_that_cannot_start_leaves_no_button_off(self) -> None:
        full: list[bool] = []

        def spawn(work: Callable[[], None], *, daemon: bool) -> None:
            if full:
                raise RuntimeError("can't start new thread")
            work()

        clock = Manual()
        p = refused(spawn=spawn, clock=clock)
        c = p.controller
        full.append(True)

        c.show_place(0)

        assert "can't start new thread" in c.click_failure
        assert not c.smooth_enabled
        full.clear()
        clock.now = 60.0
        c.tick()
        assert c.smooth_enabled and c.unhop_enabled
        c.show_place(2)
        assert p.shown.asked == [("v1", "t2")]

    def test_the_selection_is_read_again_at_once_after_a_click(self) -> None:
        board = ten_tracks_four_vias()
        p = refused(probe=prober(board), clock=Manual())
        p.shown.during = lambda: setattr(board, "selection", [board.vias[0]])

        p.controller.show_place(0)

        assert p.controller.scope_line.bold == "Selection"

    def test_a_click_during_a_run_is_ignored(self) -> None:
        p = refused()
        p.scripted.during = lambda _stage: p.controller.show_place(0)

        p.controller.smooth()

        assert p.shown.asked == []

    def test_a_new_outcome_clears_the_mark(self) -> None:
        p = refused()
        p.controller.show_place(0)

        p.controller.smooth()

        assert outcome(p.controller).places and p.controller.shown_place is None

    def test_closing_during_a_click_closes_at_once(self) -> None:
        spawned = Spawned()
        p = refused(spawn=spawned)
        p.shown.error = SelectionError("gone")
        p.controller.show_place(0)

        assert not p.controller.close_asks and p.controller.close()
        p.seen.clear()
        notified: list[bool] = []
        p.watchers.append(lambda: notified.append(True))
        spawned.finish()

        assert notified == []
        p.controller.show_place(2)
        assert spawned.waiting == []


class TestClose:
    def test_closes_at_once_when_idle(self) -> None:
        p = opened()

        assert not p.controller.close_asks
        assert p.controller.close()

    def test_asks_first_while_the_run_can_stop(self) -> None:
        asks: list[bool] = []
        p = opened()
        p.scripted.during = lambda _stage: asks.append(p.controller.close_asks)

        p.controller.smooth()

        assert asks == [True] * 3 + [False] * 2

    def test_while_running_stops_and_closes_after_the_commit(self) -> None:
        p = opened()
        answers: list[bool] = []
        lines: list[Line] = []

        def during(stage: Stage) -> None:
            if stage is Stage.OPTIMIZING:
                answers.append(p.controller.close())
                lines.append(p.controller.progress_line)

        run = p.scripted
        run.outcome = STOPPED
        run.during = during
        p.controller.smooth()

        assert answers == [False]
        assert lines == [Line("Closing", " after the commit…")]
        assert run.stop is not None and run.stop()
        assert p.closed == [True]
        assert p.controller.close()

    def test_while_committing_waits_for_the_push(self) -> None:
        p = opened()
        answers: list[bool] = []
        stops: list[bool] = []

        def during(stage: Stage) -> None:
            if stage is Stage.COMMITTING:
                answers.append(p.controller.close())
                answers.append(p.controller.close())
                assert run.stop is not None
                stops.append(run.stop())

        run = p.scripted
        run.during = during
        p.controller.smooth()

        assert answers == [False, False]
        assert stops == [False]
        assert p.closed == [True]

    def test_after_a_failure_mid_close_it_stays_open_on_the_failure(self) -> None:
        p = opened()
        c = p.controller

        def during(stage: Stage) -> None:
            if stage is Stage.OPTIMIZING:
                c.close()

        p.scripted.outcome = KiCadConnectionError("gone")
        p.scripted.during = during
        c.smooth()

        assert p.closed == []
        assert c.state is State.FAILED
        assert c.progress_line == Line("Failed", " while committing")
        assert not c.close_asks
        assert c.close()

    def test_after_an_unhop_push_failure_mid_close_it_stays_open(self) -> None:
        p = opened()
        c = p.controller
        p.unhopping.outcome = CommitUncertainError(
            "Lost the connection; it may have landed"
        )

        def during(stage: Stage) -> None:
            if stage is Stage.READING:
                c.close()

        p.unhopping.during = during
        c.unhop()

        assert p.closed == []
        assert outcome(c).title == "The commit may have landed"
        assert c.status(Operation.UNHOP) == "The commit may have landed · just now"
        assert c.close()

    def test_no_probes_after_closing(self) -> None:
        probes = Answers([ten_tracks_four_vias()])
        p = panel(probe=probes, clock=Ticking(step=2.0))
        p.controller.tick()
        p.controller.close()

        p.controller.tick()

        assert probes.calls == 1


class TestFormats:
    @pytest.mark.parametrize(
        ("value", "decimals", "shown"),
        [
            (-2.306, 2, f"{MINUS}2.31"),
            (0.5, 2, "+0.50"),
            (-0.004, 2, "0.00"),
            (0.0, 1, "0.0"),
        ],
    )
    def test_signed(self, value: float, decimals: int, shown: str) -> None:
        assert signed(value, decimals) == shown

    @pytest.mark.parametrize(
        ("seconds", "shown"), [(12.44, "12.4 s"), (59.94, "59.9 s"), (65.2, "1:05")]
    )
    def test_duration(self, seconds: float, shown: str) -> None:
        assert duration(seconds) == shown

    @pytest.mark.parametrize(
        ("seconds", "shown"),
        [
            (0.0, "just now"),
            (59.9, "just now"),
            (60.0, "1 min ago"),
            (3599.0, "59 min ago"),
            (3600.0, "1 h ago"),
            (5430.0, "1 h 30 min ago"),
        ],
    )
    def test_ago(self, seconds: float, shown: str) -> None:
        assert ago(seconds) == shown

    def test_the_module_names_the_fields_behind_advanced(self) -> None:
        assert Field.TIME_LIMIT not in panel_controller.ADVANCED
        assert Field.MAX_ITERATIONS not in panel_controller.ADVANCED
        assert Field.SPACING in panel_controller.ADVANCED


@pytest.fixture
def connected(monkeypatch: pytest.MonkeyPatch) -> Callable[[CommitBoard], Panel]:
    """A panel running the real pipeline, at coarse settings, on a board."""
    monkeypatch.setattr(pipeline, "optimize_chains", at(COARSE))

    def connect(board: CommitBoard) -> Panel:
        def kicad(**_options: object) -> FakeKiCad:
            return FakeKiCad(board)

        monkeypatch.setattr(pipeline.kipy, "KiCad", kicad)
        p = panel(
            board,
            pipeline.run_smooth,
            probe=prober(board),
        )
        p.controller.tick()
        p.seen.clear()
        return p

    return connect


class TestPipeline:
    def test_a_run_smooths_and_commits_the_selection(
        self, connected: Callable[[CommitBoard], Panel]
    ) -> None:
        board = l_board()
        p = connected(board)
        p.controller.edit(
            PanelFields(
                repulsion=f"{SHORTENING_REPULSION:g}",
                falloff_range=f"{SHORTENING_RANGE:g}",
            )
        )

        p.controller.smooth()

        c = p.controller
        assert board.calls == COMMIT_CALLS
        assert [s for s, _ in p.seen][-2:] == [State.COMMITTING, State.DONE]
        assert outcome(c).title == "Settled"
        assert rows(c)["Scope"] == "Selection of 2 tracks, 0 vias"
        graph = c.graph
        assert graph.points[0] == (0, 0.0)
        assert graph.points[-1][1] < 0

    def test_a_stop_while_optimizing_commits_the_best_so_far(
        self, connected: Callable[[CommitBoard], Panel]
    ) -> None:
        board = l_board()
        p = connected(board)
        stopped: list[bool] = []

        def notify() -> None:
            c = p.controller
            # After the start and the first iteration.
            if c.state is State.RUNNING and len(c.graph.points) > 1 and not stopped:
                stopped.append(True)
                c.stop()

        p.watchers.append(notify)
        p.controller.smooth()

        assert board.calls == COMMIT_CALLS
        assert outcome(p.controller).title == "Stopped"

    def test_a_stop_before_optimizing_commits_nothing(
        self, connected: Callable[[CommitBoard], Panel]
    ) -> None:
        board = l_board()
        p = connected(board)

        def notify() -> None:
            c = p.controller
            if c.progress_line == Line("Building obstacles"):
                c.stop()

        p.watchers.append(notify)
        p.controller.smooth()

        assert board.calls == []
        assert outcome(p.controller).title == "Stopped; nothing changed"

    def test_a_connection_lost_in_the_push_may_have_landed(
        self, connected: Callable[[CommitBoard], Panel]
    ) -> None:
        board = l_board(push_error=KiCadConnectionError("gone"))
        p = connected(board)

        p.controller.smooth()

        assert p.controller.state is State.FAILED
        assert outcome(p.controller).title == "The commit may have landed"

    def test_a_run_adds_a_free_via_by_default_and_says_so(
        self, connected: Callable[[CommitBoard], Panel]
    ) -> None:
        board = free_via_board()
        p = connected(board)

        p.controller.smooth()

        assert outcome(p.controller).title == "Settled"
        assert rows(p.controller)["Scope"] == (
            "Selection of 4 tracks, 1 via, 1 free via added"
        )
        assert "g" in board.deleted

    def test_an_empty_selection_runs_the_whole_board(
        self, connected: Callable[[CommitBoard], Panel]
    ) -> None:
        board = l_board()
        board.selection = []
        p = connected(board)

        p.controller.smooth()

        assert rows(p.controller)["Scope"] == "Whole board of 2 tracks, 0 vias"

    def test_a_run_that_moves_a_part_lists_it(
        self, connected: Callable[[CommitBoard], Panel]
    ) -> None:
        p = connected(part_board())
        p.controller.edit(MOVING)

        p.controller.smooth()

        c = p.controller
        assert outcome(c).title == "Settled"
        assert rows(c)["Changed"].endswith(", 1 footprint")
        (line,) = outcome(c).detail.splitlines()
        assert line.startswith("Footprint R1 moved by ")

    def test_a_part_that_stays_is_counted_and_its_reason_logged_at_debug_only(
        self, connected: Callable[[CommitBoard], Panel], run_logs: Path
    ) -> None:
        p = connected(part_board(locked=True))
        p.controller.edit(MOVING)

        p.controller.smooth()

        o = outcome(p.controller)
        assert o.detail.splitlines()[0] == (
            "1 footprint stays fixed (the run's log names it and why)"
        )
        assert not [w for w in o.warnings if "R1" in w]
        (path,) = run_logs.iterdir()
        assert "| DEBUG    | " in next(
            line
            for line in path.read_text().splitlines()
            if "Footprint R1 stays fixed: it is locked" in line
        )


@pytest.fixture
def unhop_connected(monkeypatch: pytest.MonkeyPatch) -> Callable[[CommitBoard], Panel]:
    """A panel running the real unhop pipeline on a board."""

    def connect(board: CommitBoard) -> Panel:
        def kicad(**_options: object) -> FakeKiCad:
            return FakeKiCad(board)

        monkeypatch.setattr(unhop_pipeline.kipy, "KiCad", kicad)
        p = panel(board, unhop=unhop_pipeline.run_unhop, probe=prober(board))
        p.controller.tick()
        p.seen.clear()
        return p

    return connect


class TestUnhopPipeline:
    def test_an_unhop_removes_a_detour_and_says_so(
        self, unhop_connected: Callable[[CommitBoard], Panel]
    ) -> None:
        board = unhop_board(unhopping())
        p = unhop_connected(board)

        p.controller.unhop()

        c = p.controller
        assert board.calls == [c for c in COMMIT_CALLS if c != "select"]
        assert sorted(board.deleted) == ["h.p0", "h.p1", "h.v1", "h.v2"]
        assert [s for s, _ in p.seen][-2:] == [State.COMMITTING, State.DONE]
        assert outcome(c).title == "Removed 1 detour (2 vias) on 1 net"
        assert outcome(c).detail.startswith("Nets changed: SIG\nSIG: moved 2 tracks")
        assert c.status(Operation.UNHOP).startswith("Removed 1 detour")

    def test_a_detour_left_for_clearance_is_only_counted(
        self, unhop_connected: Callable[[CommitBoard], Panel]
    ) -> None:
        board = unhop_board(unhopping(), tracks=[UNHOP_BLOCKER])
        p = unhop_connected(board)

        p.controller.unhop()

        assert board.calls == []
        o = outcome(p.controller)
        assert replace(o, warnings=()) == Outcome(
            Icon.INFO,
            "No detours removed; 1 left",
            body="Scope: whole board",
        )
        assert [w.startswith(NO_OUTLINE) for w in o.warnings] == [True]


class TestRunLog:
    def test_each_run_logs_its_threads_records_at_debug_to_a_file(
        self, run_logs: Path
    ) -> None:
        p = opened()

        def during(stage: Stage) -> None:
            if stage is Stage.READING:
                logger.debug("our burst")
                elsewhere = threading.Thread(target=lambda: logger.debug("theirs"))
                elsewhere.start()
                elsewhere.join()

        p.scripted.during = during
        p.unhopping.during = during
        p.controller.smooth()
        p.controller.unhop()

        smoothed, unhopped = sorted(run_logs.iterdir())
        assert smoothed.name.endswith("-smooth.log")
        assert unhopped.name.endswith("-unhop.log")
        for path in (smoothed, unhopped):
            (line,) = path.read_text().splitlines()
            assert line.endswith(" - our burst")
        assert str(unhopped) not in outcome(p.controller).detail

    def test_a_probe_gets_no_file(self, run_logs: Path) -> None:
        opened()

        assert not run_logs.exists()

    def test_an_unexpected_failure_leaves_its_traceback_in_the_file(
        self, run_logs: Path
    ) -> None:
        c = opened(run=Scripted(outcome=Panic("boom"))).controller

        c.smooth()

        (path,) = run_logs.iterdir()
        assert path.read_text().rstrip().endswith("Panic: boom")
        assert outcome(c).detail.endswith(f"\n\n{RUN_LOG_MESSAGE.format(path=path)}")

    def test_an_error_names_the_file_in_its_detail(self, run_logs: Path) -> None:
        refused = CreateItemsError("KiCad created 0 of 2 tracks")
        c = opened(run=Scripted(outcome=refused)).controller

        c.smooth()

        (path,) = run_logs.iterdir()
        assert outcome(c).detail == (
            f"{refused}\n\n{RUN_LOG_MESSAGE.format(path=path)}"
        )

    def test_guidance_names_no_file(self, run_logs: Path) -> None:
        busy = ApiError("busy", code=ApiStatusCode.AS_BUSY)
        c = opened(run=Scripted(outcome=busy, stages=())).controller

        c.smooth()

        (path,) = run_logs.iterdir()
        assert str(path) not in outcome(c).detail
        assert outcome(c).detail == ""


SETTINGS_FILE = f"board{SUFFIX}"


def move(board: FakeBoard, directory: Path | None, name: str = BOARD_FILE) -> None:
    """Make `board` the board file `name` of the project in `directory`, or
    of none, as KiCad names it to the probe and to a run."""
    project = "" if directory is None else str(directory)
    board.document = DocumentSpecifier(
        board_filename=name, project=ProjectSpecifier(path=project)
    )
    board.project_path = project


def in_project(directory: Path, text: str | None = None) -> FakeBoard:
    """A board in the project in `directory`, with a settings file holding
    `text` unless None."""
    board = ten_tracks_four_vias()
    move(board, directory)
    if text is not None:
        (directory / SETTINGS_FILE).write_text(text, encoding="utf-8")
    return board


def committing(p: Panel, directory: Path, name: str = SETTINGS_FILE) -> None:
    """Have `p`'s scripted run commit on the board whose settings file is
    `name` in `directory`."""
    p.scripted.outcome = replace(CHANGED, settings_path=directory / name)


def file_values(path: Path) -> dict[str, object]:
    """What the settings file at `path` holds, but the version."""
    values = tomlkit.parse(path.read_text(encoding="utf-8")).unwrap()
    return {k: v for k, v in values.items() if k != "kibends_version"}


def defaults_written(tmp_path: Path) -> Path:
    """The file a committed smooth with the panel's defaults writes."""
    values = read_panel(PanelFields())
    assert isinstance(values, SmoothValues)
    path = tmp_path / SETTINGS_FILE
    write_settings(path, panel_settings(values))
    return path


class TestSettingsFile:
    def test_the_line_is_empty_before_the_first_probe(self) -> None:
        assert panel().controller.settings_line == SettingsLine("", "", False)

    def test_opening_takes_the_files_values(self, tmp_path: Path) -> None:
        c = opened(in_project(tmp_path, "repulsion = 2\n")).controller

        assert c.fields == PanelFields(repulsion="2")
        assert c.settings_line == SettingsLine(
            f"From {SETTINGS_FILE}", SETTINGS_TIP, False
        )

    def test_a_board_with_no_file_says_so(self, tmp_path: Path) -> None:
        c = opened(in_project(tmp_path)).controller

        assert c.fields == PanelFields()
        assert c.settings_line == SettingsLine(NO_SETTINGS_FILE, SETTINGS_TIP, False)

    def test_a_board_with_no_project_asks_to_save_it(self) -> None:
        c = opened().controller

        assert c.settings_line == SettingsLine(NO_PROJECT, SETTINGS_TIP, False)

    def test_ignored_keys_are_counted_and_named_in_the_tip(
        self, tmp_path: Path
    ) -> None:
        text = 'repulsion = "x"\nattraction = 0.5\nmood = 1\n'
        c = opened(in_project(tmp_path, text)).controller

        assert c.fields == PanelFields(attraction="0.5")
        line = c.settings_line
        assert line.text == f"From {SETTINGS_FILE} · 2 keys ignored"
        loaded = read_settings(tmp_path / SETTINGS_FILE)
        assert isinstance(loaded, Loaded)
        assert line.tip == "\n\n".join(
            (SETTINGS_TIP, "\n".join(loaded.ignored.values()))
        )

    def test_the_files_values_replace_what_was_typed_before_the_first_probe(
        self, tmp_path: Path
    ) -> None:
        p = panel(in_project(tmp_path, "repulsion = 2\n"))
        p.controller.edit(EDITED)

        p.controller.tick()

        assert p.controller.fields == PanelFields(repulsion="2")

    def test_a_committed_smooth_writes_the_values_it_started_with(
        self, tmp_path: Path
    ) -> None:
        p = opened(in_project(tmp_path))
        committing(p, tmp_path)
        p.controller.edit(EDITED)

        p.controller.smooth()

        values = read_panel(EDITED)
        assert isinstance(values, SmoothValues)
        expected = panel_settings(values)
        assert file_values(tmp_path / SETTINGS_FILE) == {
            "ground_nets": [],
            "time_limit": 5.0,
            "max_iterations": expected.max_iterations,
            "weight_by_width": expected.weight_by_width,
            "add_free_vias": True,
            "allow_via_in_pad": False,
            "move_footprints": False,
            "rotate_footprints": True,
            "repulsion": 0.7,
            "range": expected.falloff_range,
            "attraction": expected.attraction,
            "attraction_range": expected.attraction_range,
            "spacing": list(expected.spacing),
        }
        assert p.controller.settings_line.text == f"Saved to {SETTINGS_FILE}"

    def test_a_committed_smooth_runs_with_and_writes_back_the_footprint_switches(
        self, tmp_path: Path
    ) -> None:
        text = "move_footprints = true\nrotate_footprints = false\n"
        p = opened(in_project(tmp_path, text))
        committing(p, tmp_path)

        p.controller.smooth()

        (options,) = p.scripted.options
        assert options.move_footprints and not options.rotate_footprints
        written = file_values(tmp_path / SETTINGS_FILE)
        assert (written["move_footprints"], written["rotate_footprints"]) == (
            True,
            False,
        )

    def test_values_equal_to_the_files_leave_it_untouched(self, tmp_path: Path) -> None:
        path = defaults_written(tmp_path)
        before = path.stat().st_mtime_ns, path.read_bytes()
        p = opened(in_project(tmp_path))
        committing(p, tmp_path)

        p.controller.smooth()

        assert (path.stat().st_mtime_ns, path.read_bytes()) == before
        assert p.controller.settings_line.text == f"Saved to {SETTINGS_FILE}"

    def test_detected_ground_nets_are_written_empty_and_still_detected(
        self, tmp_path: Path
    ) -> None:
        board = in_project(tmp_path)
        p = opened(board)
        committing(p, tmp_path)

        p.controller.smooth()

        assert file_values(tmp_path / SETTINGS_FILE)["ground_nets"] == []
        c = opened(board).controller
        assert c.settings_line.text == f"From {SETTINGS_FILE}"
        assert c.ground.text == "GND" and not c.ground.use_detected

    def test_an_edit_differs_from_the_file_until_edited_back(
        self, tmp_path: Path
    ) -> None:
        c = opened(in_project(tmp_path, "repulsion = 2\n")).controller

        c.edit(PanelFields(repulsion="2.5"))
        assert c.settings_line.text == f"Differs from {SETTINGS_FILE}"
        c.edit(PanelFields(repulsion="2.0"))
        assert c.settings_line.text == f"From {SETTINGS_FILE}"

    def test_an_edit_after_a_save_differs_from_what_it_wrote(
        self, tmp_path: Path
    ) -> None:
        p = opened(in_project(tmp_path))
        committing(p, tmp_path)
        p.controller.smooth()

        p.controller.edit(PanelFields(attraction="0"))

        assert p.controller.settings_line.text == f"Differs from {SETTINGS_FILE}"

    def test_restore_defaults_over_loaded_values_differs(self, tmp_path: Path) -> None:
        c = opened(in_project(tmp_path, "repulsion = 2\n")).controller

        c.restore_defaults()

        assert c.fields == PanelFields()
        assert c.settings_line.text == f"Differs from {SETTINGS_FILE}"

    def test_a_hand_edit_while_open_is_not_read_and_a_smooth_overwrites_it(
        self, tmp_path: Path
    ) -> None:
        p = opened(in_project(tmp_path, "repulsion = 2\n"))
        path = tmp_path / SETTINGS_FILE
        path.write_text("repulsion = 3\n", encoding="utf-8")
        for _ in range(3):
            p.controller.tick()
        assert p.controller.fields.repulsion == "2"
        committing(p, tmp_path)

        p.controller.smooth()

        assert file_values(path)["repulsion"] == 2.0

    @pytest.mark.parametrize(
        "ending",
        [
            replace(report(), committed=False),
            replace(CHANGED, committed=False),
            SelectionError("bad"),
            CommitUncertainError("gone"),
        ],
        ids=["nothing to do", "not committed", "failed", "may have landed"],
    )
    @pytest.mark.parametrize("held", [None, "repulsion = 2\n"], ids=["none", "file"])
    def test_a_run_that_commits_nothing_writes_nothing(
        self, ending: RunReport | BaseException, held: str | None, tmp_path: Path
    ) -> None:
        p = opened(in_project(tmp_path, held))
        p.scripted.outcome = (
            ending
            if isinstance(ending, BaseException)
            else replace(ending, settings_path=tmp_path / SETTINGS_FILE)
        )
        p.controller.edit(EDITED)

        p.controller.smooth()

        path = tmp_path / SETTINGS_FILE
        assert (path.read_text(encoding="utf-8") if held else path.exists()) == (
            held or False
        )

    def test_an_outcome_for_another_board_leaves_the_line(self, tmp_path: Path) -> None:
        p = opened(in_project(tmp_path))
        committing(p, tmp_path, f"other{SUFFIX}")

        p.controller.smooth()

        assert (tmp_path / f"other{SUFFIX}").exists()
        assert p.controller.settings_line.text == NO_SETTINGS_FILE

    def test_a_long_float_shows_exactly_and_is_written_back_unchanged(
        self, tmp_path: Path
    ) -> None:
        p = opened(in_project(tmp_path, "repulsion = 0.0123456789\n"))
        values = read_panel(p.controller.fields)
        assert isinstance(values, SmoothValues)
        assert values.repulsion == 0.0123456789
        committing(p, tmp_path)

        p.controller.smooth()

        path = tmp_path / SETTINGS_FILE
        assert "repulsion = 0.0123456789\n" in path.read_text(encoding="utf-8")
        assert file_values(path)["repulsion"] == 0.0123456789

    def test_ground_nets_from_the_file_are_a_typed_list_that_stays(
        self, tmp_path: Path
    ) -> None:
        p = opened(in_project(tmp_path, 'ground_nets = ["AGND"]\n'))
        c = p.controller

        c.tick()
        c.tick()

        assert c.ground.text == "AGND" and c.ground.use_detected
        assert c.ground.caption == FROM_FILE
        assert c.settings_line.text == f"From {SETTINGS_FILE}"
        committing(p, tmp_path)
        c.smooth()
        assert file_values(tmp_path / SETTINGS_FILE)["ground_nets"] == ["AGND"]
        c.type_ground_nets("AGND, PGND")
        assert c.ground.caption == "Your list, not detection."

    def test_an_unreadable_file_keeps_the_defaults_warns_and_is_kept(
        self, tmp_path: Path
    ) -> None:
        p = opened(in_project(tmp_path, "repulsion = 2\nrange = [\n"))
        c = p.controller
        path = tmp_path / SETTINGS_FILE
        before = path.read_bytes()

        assert c.fields == PanelFields()
        unreadable = SettingsLine(
            f"Cannot read {SETTINGS_FILE}, line 2", SETTINGS_TIP, True
        )
        assert c.settings_line == unreadable
        committing(p, tmp_path)
        c.edit(EDITED)
        c.smooth()

        assert path.read_bytes() == before
        assert c.state is State.DONE
        assert c.settings_line == unreadable

    def test_a_failed_write_keeps_the_commit_and_says_not_saved(
        self, tmp_path: Path
    ) -> None:
        p = opened(in_project(tmp_path))
        committing(p, tmp_path)
        mode = tmp_path.stat().st_mode
        tmp_path.chmod(0o500)
        try:
            p.controller.smooth()
        finally:
            tmp_path.chmod(mode)

        c = p.controller
        assert c.state is State.DONE
        assert outcome(c).title == "Settled"
        assert outcome(c).warnings == (
            f"Cannot save the settings to {SETTINGS_FILE}: Permission denied",
        )
        assert c.settings_line == SettingsLine(
            "Not saved: Permission denied", SETTINGS_TIP, True
        )
        c.edit(EDITED)
        assert c.settings_line.text == "Not saved: Permission denied"

    def test_a_value_the_checks_reject_shows_its_message_at_once(
        self, tmp_path: Path
    ) -> None:
        c = opened(in_project(tmp_path, "repulsion = -1\n")).controller

        assert c.fields.repulsion == "-1"
        assert c.shown_invalid == {Field.REPULSION: "Repulsion: must not be negative"}
        assert not c.smooth_enabled
        assert c.settings_line.text == f"From {SETTINGS_FILE}"
        c.edit(PanelFields(repulsion="-2"))
        assert c.settings_line.text == f"Differs from {SETTINGS_FILE}"


class TestSettingsOnSwitch:
    def switched(
        self, tmp_path: Path, text: str | None, *, project: bool = True
    ) -> Controller:
        board = in_project(tmp_path, "repulsion = 2\n")
        p = panel(board, clock=Ticking(step=2.0))
        c = p.controller
        c.tick()
        c.edit(EDITED)
        c.type_ground_nets("GND3")
        other = tmp_path / "other"
        other.mkdir()
        if text is not None:
            (other / f"other{SUFFIX}").write_text(text, encoding="utf-8")
        move(board, other if project else None, "other.kicad_pcb")
        c.tick()
        return c

    def test_to_a_board_with_no_file_keeps_the_fields_but_a_typed_list(
        self, tmp_path: Path
    ) -> None:
        c = self.switched(tmp_path, None)

        assert c.fields == EDITED
        assert c.ground.text == "GND" and not c.ground.use_detected
        assert c.settings_line.text == NO_SETTINGS_FILE

    def test_to_a_board_with_no_project_keeps_the_fields_too(
        self, tmp_path: Path
    ) -> None:
        c = self.switched(tmp_path, None, project=False)

        assert c.fields == EDITED
        assert c.settings_line.text == NO_PROJECT

    def test_to_a_board_with_a_file_takes_its_values(self, tmp_path: Path) -> None:
        c = self.switched(tmp_path, "attraction = 0.5\n")

        assert c.fields == PanelFields(attraction="0.5")
        assert c.ground.caption.startswith("Detected: ")
        assert c.settings_line.text == f"From other{SUFFIX}"

    def test_to_a_board_with_an_unreadable_file_keeps_the_fields_and_warns(
        self, tmp_path: Path
    ) -> None:
        c = self.switched(tmp_path, "attraction = \n")

        assert c.fields == EDITED
        assert c.settings_line == SettingsLine(
            f"Cannot read other{SUFFIX}, line 1", SETTINGS_TIP, True
        )

    def test_the_first_save_of_a_board_is_no_switch(self, tmp_path: Path) -> None:
        board = ten_tracks_four_vias()
        p = panel(board, clock=Ticking(step=2.0))
        c = p.controller
        c.tick()
        c.edit(EDITED)
        c.type_ground_nets("GND3")
        assert c.settings_line.text == NO_PROJECT

        move(board, tmp_path)
        c.tick()

        assert c.fields == replace(EDITED, ground_nets="GND3")
        assert c.ground.caption == "Your list, not detection."
        assert c.settings_line.text == NO_SETTINGS_FILE

    def test_opening_a_saved_board_after_an_unsaved_one_is_a_switch(
        self, tmp_path: Path
    ) -> None:
        board = ten_tracks_four_vias()
        p = panel(board, clock=Ticking(step=2.0))
        c = p.controller
        c.tick()
        c.edit(EDITED)
        c.type_ground_nets("GND3")
        c.smooth()
        (tmp_path / f"other{SUFFIX}").write_text("repulsion = 2\n", encoding="utf-8")

        move(board, tmp_path, "other.kicad_pcb")
        c.tick()

        assert c.fields == PanelFields(repulsion="2")
        assert c.settings_line.text == f"From other{SUFFIX}"
        assert c.status(Operation.SMOOTH) == "No result yet"

    def test_a_file_broken_while_open_is_kept_and_named(self, tmp_path: Path) -> None:
        p = opened(in_project(tmp_path, "repulsion = 2\n"))
        c = p.controller
        path = tmp_path / SETTINGS_FILE
        path.write_text("repulsion = [\n", encoding="utf-8")
        before = path.read_bytes()
        committing(p, tmp_path)

        c.smooth()

        assert path.read_bytes() == before
        assert c.state is State.DONE
        assert c.settings_line == SettingsLine(
            f"Cannot read {SETTINGS_FILE}, line 1", SETTINGS_TIP, True
        )


class TestSettingsPipeline:
    def test_a_stop_before_committing_writes_nothing(
        self, connected: Callable[[CommitBoard], Panel], tmp_path: Path
    ) -> None:
        board = l_board()
        move(board, tmp_path)
        p = connected(board)

        def notify() -> None:
            c = p.controller
            if c.progress_line == Line("Building obstacles"):
                c.stop()

        p.watchers.append(notify)
        p.controller.smooth()

        assert outcome(p.controller).title == "Stopped; nothing changed"
        assert not (tmp_path / SETTINGS_FILE).exists()

    def test_a_push_that_may_have_landed_writes_nothing(
        self, connected: Callable[[CommitBoard], Panel], tmp_path: Path
    ) -> None:
        board = l_board(push_error=KiCadConnectionError("gone"))
        move(board, tmp_path)
        p = connected(board)

        p.controller.smooth()

        assert outcome(p.controller).title == "The commit may have landed"
        assert not (tmp_path / SETTINGS_FILE).exists()

    def test_a_switch_before_the_runs_read_saves_to_the_board_it_read(
        self, connected: Callable[[CommitBoard], Panel], tmp_path: Path
    ) -> None:
        board = l_board()
        move(board, tmp_path)
        p = connected(board)
        p.controller.edit(PanelFields(repulsion="0.6"))
        other = tmp_path / "other"
        other.mkdir()
        move(board, other, "other.kicad_pcb")

        p.controller.smooth()

        assert outcome(p.controller).title == "Settled"
        assert not (tmp_path / SETTINGS_FILE).exists()
        assert file_values(other / f"other{SUFFIX}")["repulsion"] == 0.6
        assert p.controller.settings_line.text == NO_SETTINGS_FILE
