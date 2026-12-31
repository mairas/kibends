"""The panel's state and everything its window shows, free of Qt.

The panel runs two operations (`Operation`), Smooth and Unhop, one at a
time, through one state machine: the states (`State`) run Reading board →
Idle → Running → (Stopping) → Committing → Done or Failed, and either
operation starts Running again from Idle, Done or Failed, which behave
alike for editing and running. A run of either disables both and every
field. An invalid field is no state of its own: it disables Smooth in
those three, not Unhop, which has no fields, and its message shows once
the user has left the field (`leave`). Only a smooth stops: Stop works
while it can still stop (`run.STOPPABLE_STAGES`), until simplifying, and
closing then asks first. An unhop, a few seconds of reading KiCad, has no
Stop, and closing during one waits for it to end without asking. A run
that fails drops a pending close, so the window stays open on the failure.

Next level asks a smooth to leave the coarse spacing level it optimizes at
for the next, as the time limit running out or Max iterations being
reached does at a coarse level (`optimize.optimize_chains`, its `skip`).
It is on while Stop is and the smooth optimizes before its final level, by
the level and level count of its latest progress; once pressed it stays
off, its label saying the run is moving on, until the progress shows
another level. A press is made at the level the latest progress shows
(`_Press`) and ends that level only: one the optimizer reads at another,
having left the level by itself, is dropped, so the button turning on
again at the next level never leaves a press behind to end that one.

Smooth's progress line (`progress_line`) and its elapsed time follow the
latest smooth until an unhop starts, are empty while the unhop runs and
say "Ready" after it; an unhop's progress shows in its status line instead
(`status`).

All methods run on one thread, the controller's. Workers report back
through the injected `post`, which runs a callable on that thread; the
work itself goes to `spawn`, which runs it on a new worker thread, a
daemon one for a probe. A run worker calls `smooth` or `unhop`,
`run.run_smooth` and `unhop.run_unhop` in the app, a smooth with the
run's stop flag; it reports stages, progress, the outcome and the warnings
the run logged on its thread, and logs that thread's records at DEBUG to
the run's file (`run_log`), which the detail of a failure shown with the
error icon names; probes get no file. Between runs,
`tick`, called several times a second, sends `probe` off about once a
second, never two at once: a probe still out when the next is due skips
it. The probe reads the board it does not know, on opening, on a board
switch and after every run, whose commit changed its totals. While a run
is in progress no probe starts, and one sent before the run started is
ignored whenever it answers, so the scope line keeps what the run read
and the board's totals are read again after the commit. The probe counts
the selected footprints; the scope line names them only while Move
footprints is on, so that with it off a selection of footprints alone
reads as one with nothing to smooth. While it is on, the whole board's
line says its footprints are included, uncounted, so that it needs no
request of its own, in place of "nothing selected", so that it keeps to
one line and the report area its height.

Ground nets follow detection until the user types in the field or the
board's settings file gives a list; a typed list holds until the user
empties the field, asks for detection again (`use_detected`) or KiCad
shows another board, which also clears the last run's graph and report and
both status lines.

The board's settings file (`settings`) is read when the panel first sees a
board and when KiCad shows another, never otherwise. A file that reads
gives every field its value, a key it lacks or gives the wrong type the
field's default, dropping edits no smooth committed, and a value the
checks reject shows its message at once; with no file, no project or a
file that does not read, the fields stay as they are, but for a typed
ground-net list. A board saved for the first time, which gains a project
with no settings file of its name yet, is no switch: everything stays, as
when another board with no file opens after an unsaved one, which a probe
cannot tell from it. A smooth keeps the values it starts with and, once
it has committed, writes them to the settings file of the board it read,
inside its worker so that the write's warning joins the run's
(`_saved`). The settings line (`settings_line`) says what the latest read
or write found, or that the fields differ from what it read or wrote
(`present.same_values`), from a write only when it was the shown board's.

The graph plots the last smooth's summed track length change from its
start, by iteration, with each spacing level's start marked (`Graph`); an
unhop leaves it as it is. The report area holds a hint while there is no
outcome, nothing while a smooth runs and a hint while an unhop does, then
the latest run's outcome (`Outcome`), of either operation:
a smooth's ending and figures (`present.figures`) and, to copy, the lines
on its footprints (`present.footprint_lines`), an unhop's headline
(`present.unhop_headline`), its scope and, to copy, the nets it changed
and the vias it deleted, or what failed and what to do. Detours an unhop
left are only counted, in its headline, and so are footprints a smooth
left fixed, in their line, with the run's file, which names each and why
at DEBUG.

A refused start's outcome holds its places (`Outcome.places`), each with
the KiCad ids of the items it names. A click on one (`show_place`) has
`show`, `zoom.select_and_zoom` in the app, select them in KiCad and zoom to
them, on a daemon worker with a connection of its own. The place clicked
last stays marked (`shown_place`) until the outcome goes. A click while an
earlier one is still out, or during a run, is ignored. A click changes the
selection, even one that fails, so both operations are disabled from the
click until a probe sent after it ended has succeeded, and a run always
starts from the scope the scope line shows. No probe starts while a click
is out, one sent before it is ignored, and the next goes out as it ends. A
failed click's message (`click_failure`) stays beside the list until the
next click or until the outcome goes.

Each operation's status line (`status`) holds its latest result and how
long ago (`ago`): a smooth's ending and what it changed, an unhop's
headline. A failure or a stop that committed nothing keeps the last
result, but a failure during the push says the commit may have landed.
`ago` follows kistitch's panel controller (MIT, Copyright (c) 2025 Hat
Labs Oy).
"""

import threading
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Protocol, assert_never

from kipy.errors import ApiError
from kipy.errors import ConnectionError as KiCadConnectionError
from kipy.proto.common.envelope_pb2 import ApiStatusCode
from loguru import logger

from kibends.chain import ChainError
from kibends.commit import (
    BoardChangedError,
    CommitUncertainError,
    CreateItemsError,
    DeleteItemsError,
)
from kibends.inside import InsideClearanceError
from kibends.optimize import Progress
from kibends.panel.probe import BoardId, Counts, Probe, Totals
from kibends.present import (
    MAPPED_ERRORS,
    Field,
    Invalid,
    PanelFields,
    SmoothValues,
    changed_counts,
    counted,
    error_message,
    figures,
    file_fields,
    footprint_lines,
    normalised,
    panel_settings,
    read_panel,
    removed_detours,
    same_values,
    scope_counts,
    smooth_options,
    summary,
    unhop_headline,
)
from kibends.results import Termination
from kibends.run import (
    KICAD_TIMEOUT_MS,
    STOPPABLE_STAGES,
    NoBoardError,
    OptimizerReport,
    RunReport,
    ScopeKind,
    SmoothOptions,
    Stage,
    run_smooth,
)
from kibends.run_log import RUN_LOG_MESSAGE, run_log
from kibends.settings import (
    Failed,
    Loaded,
    Saved,
    Settings,
    Unreadable,
    read_settings,
    settings_path,
    write_settings,
)
from kibends.snapshot import GroundSource, SelectionError
from kibends.unhop import UnhopReport, run_unhop

PROBE_INTERVAL = 1.0
"""Seconds between the starts of two probes."""
TITLE = "kibends"
MINUS = "\N{MINUS SIGN}"
NOTHING_COMMITTED = " — nothing committed"
ADVANCED = frozenset(
    {
        Field.REPULSION,
        Field.RANGE,
        Field.ATTRACTION,
        Field.ATTRACTION_RANGE,
        Field.SPACING,
    }
)
"""The fields behind the Advanced disclosure."""

IDLE_HINT = (
    "Select tracks in KiCad, or nothing for the whole board, then Smooth or Unhop."
)
UNHOP_HINT = "Commits as one undo step once the board is read."
COMMITTING_HINT = "Committing as one undo step…"
SMOOTH_TIP = "Smooth the scope shown at the top"
UNHOP_TIP = "Unhop the scope shown at the top"
NO_RESULT = "No result yet"
MAY_HAVE_LANDED = "The commit may have landed"
STOP = "Stop"
STOPPING = "Stopping…"
STOP_TIP = "Stop optimizing and commit the best result so far (Esc)"
CLOSE_QUESTION = "Stop it and commit the best result so far, then close?"
NEXT_LEVEL = "Next level"
NEXT_LEVEL_TIP = (
    "End this spacing level and go on at the next, finer one "
    "from the best result so far"
)
MOVING_ON = "Moving on…"

NO_RUN_YET = "Track length change appears here during a run"
NO_OPTIMIZATION = "No optimization ran"
NOTHING_TO_OPTIMIZE = "Nothing to optimize"
NOTHING_TO_DO = "These settings leave everything in scope as it is."

UNREACHABLE = (
    "Cannot reach KiCad — is it running with the API server on? Retrying every second"
)
NO_BOARD = "No board open in KiCad's PCB editor"
BUSY = " (KiCad is busy)"
FREE_VIAS_CAPTION = "Also moves the stitching vias near the selection."
FROM_FILE = "From the board's settings file."
SETTINGS_TIP = (
    "Settings are saved to this file, beside the board, after each smooth that commits."
)
NO_SETTINGS_FILE = "No settings file yet"
NO_PROJECT = "Save the board to keep its settings"
ATTRACTION_OFF = "Ignored while Attraction is 0"
ROTATE_FOOTPRINTS_CAPTION = "Also rotates the footprints that move."
MOVE_FOOTPRINTS_OFF = "Ignored while Move footprints is off"
FIXED_NAMED_BY = "the run's log"
"""What names each fixed footprint's reason, for `present.footprint_lines`."""


class State(Enum):
    READING_BOARD = "reading board"
    IDLE = "idle"
    RUNNING = "running"
    STOPPING = "stopping"
    COMMITTING = "committing"
    DONE = "done"
    FAILED = "failed"


class Operation(Enum):
    SMOOTH = "Smooth"
    UNHOP = "Unhop"


class Source(Enum):
    """What the settings line says of the board's settings file, the first
    that applies winning."""

    UNREADABLE = "unreadable"
    """It does not parse, at a read or a write the read refused."""
    NOT_SAVED = "not saved"
    """The latest write failed."""
    DIFFERS = "differs"
    """The fields differ from what was last read from it or written."""
    SAVED = "saved"
    """A committing smooth wrote it or found it holding its values."""
    FROM = "from"
    """It was read, and the fields match it."""
    NO_FILE = "no file"
    NO_PROJECT = "no project"


_SETTLED = frozenset({State.IDLE, State.DONE, State.FAILED})
"""The states that edit fields and start runs."""
_IN_RUN = frozenset({State.RUNNING, State.STOPPING, State.COMMITTING})


@dataclass(frozen=True)
class Line:
    """A line of text, its first part in bold."""

    bold: str
    rest: str = ""


class Icon(Enum):
    SUCCESS = "success"
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True)
class Place:
    """A place a run refused to start from, as the report area lists it."""

    text: str
    ids: tuple[str, ...] = ()
    """The KiCad ids of the items a click on it shows; empty when it names
    none, and is no link."""


@dataclass(frozen=True)
class Outcome:
    """How a run ended, for the report area: an icon and a headline, its
    `title` in bold, then a `body`, rows of figures, a `detail` too long
    or many-lined for the body, and the warnings the run logged."""

    icon: Icon
    title: str
    rest: str = ""
    body: str = ""
    rows: tuple[tuple[str, str], ...] = ()
    detail: str = ""
    warnings: tuple[str, ...] = ()
    places: tuple[Place, ...] = ()
    """The places a refused start names, whose texts, one after the other
    on lines of their own, begin `detail`."""

    @property
    def after_places(self) -> str:
        """The rest of `detail`, from the line break after the last place."""
        return self.detail.removeprefix("\n".join(p.text for p in self.places))


@dataclass(frozen=True)
class GroundNets:
    """What the Ground nets field shows."""

    text: str
    placeholder: str
    caption: str
    enabled: bool
    use_detected: bool
    """Whether the field holds a typed list detection can replace."""


@dataclass(frozen=True)
class SettingsLine:
    """What the Smooth card's settings line shows; all empty before the
    first probe."""

    text: str
    tip: str
    warn: bool
    """Whether the settings will not be saved, which a folded card shows."""


@dataclass(frozen=True)
class Switch:
    """What a checkbox that can be ignored shows besides its state, Add
    free vias or Rotate footprints: whether it is enabled and its caption."""

    enabled: bool
    caption: str


@dataclass(frozen=True)
class Graph:
    """The run's track length by iteration, for the graph."""

    start: float
    """The summed track length at iteration 0, mm."""
    points: tuple[tuple[int, float], ...]
    """Each iteration and the length's change from `start` there, mm."""
    levels: tuple[tuple[int, float], ...]
    """Where each spacing level starts, the first at the first point, and
    its spacing, mm; empty for a schedule of one level."""
    placeholder: str
    """What the graph says while it has no points."""


class RunSmooth(Protocol):
    def __call__(
        self,
        options: SmoothOptions,
        on_optimized: Callable[[OptimizerReport], None] = ...,
        *,
        stop: Callable[[], bool] | None = ...,
        skip: Callable[[int], bool] | None = ...,
        on_stage: Callable[[Stage], None] = ...,
        on_progress: Callable[[Progress], None] | None = ...,
    ) -> RunReport: ...


class RunUnhop(Protocol):
    def __call__(self, *, on_stage: Callable[[Stage], None] = ...) -> UnhopReport: ...


type Post = Callable[[Callable[[], None]], None]
"""Runs a callable on the controller's thread."""


class Spawn(Protocol):
    """Runs a callable on a new worker thread, a daemon one if `daemon`."""

    def __call__(self, work: Callable[[], None], *, daemon: bool) -> None: ...


def text(line: Line) -> str:
    return line.bold + line.rest


class _Press:
    """Next level's latest unread press, made on the GUI thread at the level
    the smooth's progress showed, and read on the run's thread (`take`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._level: int | None = None

    def press(self, level: int) -> None:
        with self._lock:
            self._level = level

    def take(self, level: int) -> bool:
        """Whether a press was made at `level`, the level the optimizer runs
        at, clearing it whatever level it was made at, so that each press
        is read once and ends no level but its own."""
        with self._lock:
            pressed, self._level = self._level, None
        return pressed == level


def signed(value: float, decimals: int) -> str:
    """`value` to `decimals`, with a plus sign or a minus sign (U+2212)
    unless it rounds to zero."""
    text = f"{abs(value):.{decimals}f}"
    if float(text) == 0:
        return text
    return ("+" if value > 0 else MINUS) + text


def duration(seconds: float) -> str:
    """`12.4 s` under a minute, `1:05` from then on."""
    if seconds < 60:
        return f"{seconds:.1f} s"
    whole = int(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def ago(seconds: float) -> str:
    """`just now` under a minute, then whole minutes and hours ago."""
    minutes = int(seconds // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes} min ago"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h ago" if not minutes else f"{hours} h {minutes} min ago"


class Controller:
    """The panel's state; `notify` hears each change, and `closable` hears
    when a close the window asked for mid-run can go ahead."""

    def __init__(
        self,
        *,
        post: Post,
        spawn: Spawn,
        probe: Callable[[BoardId | None], Probe],
        show: Callable[[Sequence[str]], None],
        smooth: RunSmooth = run_smooth,
        unhop: RunUnhop = run_unhop,
        clock: Callable[[], float] = monotonic,
        notify: Callable[[], None] = lambda: None,
        closable: Callable[[], None] = lambda: None,
    ) -> None:
        self._post = post
        self._spawn = spawn
        self._probe = probe
        self._show = show
        self._smooth = smooth
        self._unhop = unhop
        self._clock = clock
        self._notify = notify
        self._closable = closable

        self._state = State.READING_BOARD
        self._fields = PanelFields()
        self._read: SmoothValues | Invalid = read_panel(self._fields)
        self._revealed: set[Field] = set()
        """The invalid fields whose message shows."""
        self._typed = False
        """Whether Ground nets holds the user's list, not detection."""
        self._dropped = False
        """Whether a board switch dropped the typed list, until the next
        edit."""
        self._from_file = False
        """Whether the typed list came from the settings file, until the
        next edit of Ground nets."""
        self._settings: Path | None = None
        """The settings file of the board the panel shows."""
        self._source: Source | None = None
        """What the latest read or write found, None before the first
        probe; never `Source.DIFFERS`, which the fields decide."""
        self._detail = ""
        """The unreadable file's line or the failed write's reason."""
        self._ignored: tuple[str, ...] = ()
        """The warning for each key the latest read ignored."""
        self._baseline: PanelFields | None = None
        """The fields as last read from the file or written to it."""
        self._run_fields = self._fields
        """The fields the latest smooth started with."""
        self._board: BoardId | None = None
        self._totals: Totals | None = None
        self._selected: Counts | None = None
        self._known = False
        """Whether `_totals` still hold for `_board`."""
        self._problem: str | None = None
        """Why the last probe failed, while no later one has answered."""
        self._blocked = False
        """Whether that failure leaves no board to run on."""
        self._busy = False
        """Whether the last probe found KiCad busy."""
        self._probing = False
        self._last_probe = -float("inf")
        self._epoch = 0
        """How many runs and clicks on a place have started; a probe sent
        before the latest answers with what that may have changed, and is
        ignored."""
        self._showing = False
        """Whether a click on a place is out."""
        self._scope_stale = False
        """Whether no probe has succeeded since the latest click on a place,
        so that the scope line may not say what KiCad has selected."""
        self._shown_place: int | None = None
        self._click_failure = ""
        self._operation = Operation.SMOOTH
        """The operation of the latest run, or Smooth before any."""
        self._results: dict[Operation, tuple[str, float]] = {}
        """Each operation's latest result for its status line, and when."""
        self._stage: Stage | None = None
        self._stop = threading.Event()
        self._press = _Press()
        self._skip_level: int | None = None
        """The level Next level was last pressed at in this run."""
        self._run_scope = Line("")
        self._run_board = False
        """Whether the run reads the whole board."""
        self._schedule: tuple[float, ...] = ()
        self._started: float | None = None
        """When the last run started."""
        self._ended: float | None = None
        self._last: Progress | None = None
        """The last run's latest progress."""
        self._lengths: list[tuple[int, float]] = []
        self._levels: list[tuple[int, float]] = []
        self._graph_description = ""
        self._outcome: Outcome | None = None
        self._ending = Line("")
        """The progress line once the run has ended."""
        self._no_points = NO_RUN_YET
        self._failed_optimizing = False
        self._closing = False
        self._closed = False

    # What the window shows.

    @property
    def state(self) -> State:
        return self._state

    @property
    def title(self) -> str:
        if self._board is None or (self._blocked and self._state not in _IN_RUN):
            return TITLE
        return f"{TITLE} — {self._board.name}"

    @property
    def fields(self) -> PanelFields:
        return self._fields

    @property
    def editable(self) -> bool:
        return self._state not in _IN_RUN

    @property
    def invalid(self) -> Mapping[Field, str]:
        """Each invalid field's message."""
        read = self._read
        return read.messages if isinstance(read, Invalid) else {}

    @property
    def shown_invalid(self) -> Mapping[Field, str]:
        """The messages of the invalid fields the user has left."""
        return {f: m for f, m in self.invalid.items() if f in self._revealed}

    @property
    def advanced_fixes(self) -> int:
        """How many fields behind Advanced are invalid."""
        return len(ADVANCED & self.invalid.keys())

    @property
    def scope_line(self) -> Line:
        if self._state in _IN_RUN:
            return self._run_scope
        if self._problem is not None:
            return Line("", self._problem)
        totals = self._totals
        if totals is None:
            text = (
                "Connecting to KiCad…" if self._board is None else "Reading the board…"
            )
            return Line("", text + (BUSY if self._busy else ""))
        busy = BUSY if self._busy else ""
        tracks = counted(totals.tracks, "track")
        vias = counted(totals.vias, "via")
        selected = self._selected
        if selected is None:
            why = (
                ", footprints included"
                if self._fields.move_footprints
                else " (nothing selected)"
            )
            return Line("Whole board", f": {tracks}, {vias}{why}{busy}")
        counts = f": {selected.tracks} of {tracks}, {selected.vias} of {vias}"
        what = "tracks or vias"
        if self._fields.move_footprints:
            counts += f", {counted(selected.footprints, 'footprint')}"
            what = "tracks, vias or footprints"
        else:
            selected = selected._replace(footprints=0)
        empty = (
            f" — select {what}, or nothing for the whole board"
            if selected == Counts(0, 0, 0)
            else ""
        )
        return Line("Selection", f"{counts}{empty}{busy}")

    @property
    def ground(self) -> GroundNets:
        totals = self._totals
        if totals is None:
            return GroundNets("", "reading the board…", "", False, False)
        detected = totals.ground
        off = self._attraction_off
        if self._typed:
            yours = FROM_FILE if self._from_file else "Your list, not detection."
            caption = ATTRACTION_OFF if off else yours
            return GroundNets(self._fields.ground_nets, "", caption, not off, not off)
        text = ", ".join(sorted(detected.nets))
        placeholder = ""
        match detected.source:
            case GroundSource.INNER_ZONES | GroundSource.GIVEN:
                caption = "Detected: zones on two or more inner layers"
            case GroundSource.FALLBACK:
                caption = "Detected: GND (no net has zones on two inner layers)"
            case GroundSource.NONE:
                placeholder = "none found — type net names"
                caption = "No ground net found: vias are not drawn to return vias"
            case _:
                assert_never(detected.source)
        if self._dropped:
            caption = "Detected for this board; your list was for the previous board"
        if off:
            caption = ATTRACTION_OFF
        return GroundNets(text, placeholder, caption, not off, False)

    @property
    def free_vias(self) -> Switch:
        off = self._attraction_off
        return Switch(not off, ATTRACTION_OFF if off else FREE_VIAS_CAPTION)

    @property
    def rotate_footprints(self) -> Switch:
        """Ignored while footprints stay, keeping its state for the file."""
        on = self._fields.move_footprints
        return Switch(on, ROTATE_FOOTPRINTS_CAPTION if on else MOVE_FOOTPRINTS_OFF)

    @property
    def settings_line(self) -> SettingsLine:
        """The Smooth card's line on the board's settings file, by `Source`;
        its tooltip names the keys the latest read ignored while the line
        stands on that read."""
        source = self._source
        path = self._settings
        if source is None:
            return SettingsLine("", "", False)
        name = "" if path is None else path.name
        baseline = self._baseline
        read = source is Source.FROM
        if (
            source in (Source.SAVED, Source.FROM)
            and baseline is not None
            and not same_values(self._fields, baseline)
        ):
            source = Source.DIFFERS
        ignored = self._ignored if read else ()
        match source:
            case Source.UNREADABLE:
                text = f"Cannot read {name}{self._detail}"
            case Source.NOT_SAVED:
                text = f"Not saved: {self._detail}"
            case Source.DIFFERS:
                text = f"Differs from {name}"
            case Source.SAVED:
                text = f"Saved to {name}"
            case Source.FROM:
                text = f"From {name}" + (
                    f" · {counted(len(ignored), 'key')} ignored" if ignored else ""
                )
            case Source.NO_FILE:
                text = NO_SETTINGS_FILE
            case Source.NO_PROJECT:
                text = NO_PROJECT
        tip = SETTINGS_TIP + ("\n\n" + "\n".join(ignored) if ignored else "")
        warn = source in (Source.UNREADABLE, Source.NOT_SAVED)
        return SettingsLine(text, tip, warn)

    @property
    def _attraction_off(self) -> bool:
        try:
            return float(self._fields.attraction) == 0.0
        except ValueError:
            return False

    @property
    def operation(self) -> Operation:
        """The operation of the latest run, or Smooth before any."""
        return self._operation

    def status(self, operation: Operation) -> str:
        """`operation`'s status line: its latest result and how long ago,
        or, while an unhop runs, its stage and time."""
        if (
            operation is Operation.UNHOP
            and self._operation is Operation.UNHOP
            and self._state in _IN_RUN
        ):
            if self._closing:
                return "Closing when the run ends…"
            return f"{text(self._stage_line)}… {self._elapsed}"
        result = self._results.get(operation)
        if result is None:
            return NO_RESULT
        headline, at = result
        return f"{headline} · {ago(self._clock() - at)}"

    @property
    def _can_run(self) -> bool:
        return self._state in _SETTLED and not (
            self._blocked or self._totals is None or self._scope_stale
        )

    @property
    def smooth_enabled(self) -> bool:
        return self._can_run and not self.invalid

    @property
    def unhop_enabled(self) -> bool:
        return self._can_run

    @property
    def smooth_tip(self) -> str:
        return "\n".join(self.invalid.values()) or SMOOTH_TIP

    @property
    def stop_enabled(self) -> bool:
        return (
            self._state is State.RUNNING
            and self._operation is Operation.SMOOTH
            and self._stoppable
        )

    @property
    def stop_tip(self) -> str:
        return STOP_TIP

    @property
    def next_level_enabled(self) -> bool:
        """Whether Next level is on: while a smooth that can still stop
        optimizes before its final level, and has not been asked to leave
        the level it is at."""
        last = self._last
        return (
            self.stop_enabled
            and self._stage is Stage.OPTIMIZING
            and last is not None
            and last.level < last.levels - 1
            and not self._going_on
        )

    @property
    def _going_on(self) -> bool:
        """Whether Next level was pressed at the level the smooth's latest
        progress shows."""
        last = self._last
        return last is not None and last.level == self._skip_level

    @property
    def next_level_tip(self) -> str:
        return NEXT_LEVEL_TIP

    @property
    def next_level_label(self) -> str:
        """Next level, or, once pressed at the level the progress shows and
        while the smooth still optimizes and is not stopping, that it is
        moving on to the next."""
        optimizing = self.stop_enabled and self._stage is Stage.OPTIMIZING
        return MOVING_ON if optimizing and self._going_on else NEXT_LEVEL

    @property
    def close_question(self) -> str:
        """What closing mid-run asks."""
        return CLOSE_QUESTION

    @property
    def stop_label(self) -> str:
        return STOPPING if self._state is State.STOPPING else STOP

    @property
    def close_asks(self) -> bool:
        """Whether closing now should first ask to stop the run."""
        return self.stop_enabled and not self._closing

    @property
    def progress_line(self) -> Line:
        """Smooth's progress line."""
        state = self._state
        if state in _IN_RUN and self._operation is Operation.UNHOP:
            return Line("")
        if self._closing and state in _IN_RUN:
            return Line("Closing", " after the commit…")
        match state:
            case State.READING_BOARD:
                return Line("", "Waiting for the board")
            case State.RUNNING:
                return self._stage_line
            case State.STOPPING:
                return Line("Stopping", " — ending the current step")
            case State.COMMITTING:
                return Line("Committing to KiCad")
            case State.IDLE | State.DONE | State.FAILED:
                if self.invalid:
                    return Line("", "Ready — fix the marked field to smooth")
                if state is State.IDLE or self._operation is Operation.UNHOP:
                    return Line("", "Ready")
                return self._ending

    @property
    def _stage_line(self) -> Line:
        match self._stage:
            case None | Stage.READING:
                return Line(
                    "Reading the board" if self._run_board else "Reading the selection"
                )
            case Stage.OBSTACLES:
                return Line("Building obstacles")
            case Stage.OPTIMIZING:
                last = self._last
                if last is None:
                    return Line("Optimizing", " · setting up")
                if last.levels == 1:
                    return Line("Optimizing", f" · iteration {last.iteration}")
                return Line(
                    "Optimizing",
                    f" · level {last.level + 1} of {last.levels}, "
                    f"{self._spacing(last.level):g} mm · iteration {last.iteration}",
                )
            case Stage.SIMPLIFYING:
                return Line("Simplifying", " the result")
            case Stage.COMMITTING:
                return Line("Committing to KiCad")

    @property
    def elapsed(self) -> str:
        """The time since the smooth started, or its total once it has
        ended; empty once an unhop has started."""
        if self._operation is Operation.UNHOP:
            return ""
        return self._elapsed

    @property
    def _elapsed(self) -> str:
        if self._started is None:
            return ""
        end = self._clock() if self._ended is None else self._ended
        return duration(end - self._started)

    @property
    def graph(self) -> Graph:
        start = self._lengths[0][1] if self._lengths else 0.0
        return Graph(
            start,
            tuple((i, length - start) for i, length in self._lengths),
            tuple(self._levels),
            self._no_points,
        )

    @property
    def _optimized(self) -> bool:
        """Whether the last smooth has its optimizer's result, which
        simplification changes before the commit."""
        if self._state in _SETTLED or self._operation is not Operation.SMOOTH:
            return bool(self._lengths) and not self._failed_optimizing
        return self._stage in (Stage.SIMPLIFYING, Stage.COMMITTING)

    @property
    def graph_title(self) -> str:
        """The graph's header: what it plots, and that its figure comes
        before simplification once the run has gone past optimizing, so
        that it is not read as the committed change."""
        if self._optimized:
            return "Length change before simplifying, mm"
        return "Length change, mm, by iteration"

    @property
    def graph_figure(self) -> str:
        """The graph's latest length change: `now` while optimizing, `last`
        once a run failed while optimizing."""
        if not self._lengths:
            return ""
        start = self._lengths[0][1]
        if start == 0:
            return "vias only: no track length change"
        change = self._lengths[-1][1] - start
        figure = f"{signed(change, 2)} mm ({signed(100 * change / start, 1)} %)"
        if self._optimized:
            return figure
        return f"{'last' if self._failed_optimizing else 'now'} {figure}"

    @property
    def graph_description(self) -> str:
        """The graph in words, as of the last level change or the run's
        end."""
        return self._graph_description

    @property
    def report(self) -> Outcome | str:
        """The run's outcome, or a hint in its place: none during a smooth,
        whose progress line and Stop's tooltip say what it does."""
        if self._state not in _IN_RUN:
            return self._outcome or IDLE_HINT
        if self._operation is Operation.SMOOTH:
            return ""
        return COMMITTING_HINT if self._state is State.COMMITTING else UNHOP_HINT

    @property
    def shown_place(self) -> int | None:
        """The place clicked last, by its index among the outcome's."""
        return self._shown_place

    @property
    def click_failure(self) -> str:
        """Why the latest click on a place failed, empty if it did not."""
        return self._click_failure

    # What the window asks.

    def tick(self) -> None:
        """Send a probe off when one is due."""
        now = self._clock()
        if (
            self._closed
            or self._probing
            or self._showing
            or self._state in _IN_RUN
            or now - self._last_probe < PROBE_INTERVAL
        ):
            return
        self._probing = True
        self._last_probe = now
        known = self._board if self._known else None
        epoch = self._epoch

        def work() -> None:
            try:
                probe = self._probe(known)
            # A Rust panic is a BaseException; any failure must reach the
            # controller, or it waits for this worker forever.
            except BaseException as e:
                if not isinstance(e, MAPPED_ERRORS):
                    logger.opt(exception=e).error("The panel's probe failed")
                self._post(partial(self._probe_failed, epoch, e))
                return
            self._post(partial(self._probed, epoch, probe))

        # A probe out when the window closes must not keep the process
        # alive for the IPC timeout.
        try:
            self._spawn(work, daemon=True)
        except RuntimeError as e:  # No thread to be had: retry later.
            self._probe_failed(epoch, e)

    def show_place(self, index: int) -> None:
        """Select the items of the outcome's place `index` in KiCad, in place
        of its selection, and zoom to them; nothing for a place without
        items, and nothing while a click is out or a run is in progress,
        when no outcome shows."""
        report = self.report
        if self._closed or self._showing or not isinstance(report, Outcome):
            return
        if index >= len(report.places) or not report.places[index].ids:
            return
        ids = report.places[index].ids
        show = self._show
        self._epoch += 1
        self._showing = True
        self._scope_stale = True
        self._shown_place = index
        self._click_failure = ""
        self._notify()

        def work() -> None:
            error: BaseException | None = None
            try:
                show(ids)
            except BaseException as e:  # as the probe's
                error = e
                if not isinstance(e, MAPPED_ERRORS):
                    logger.opt(exception=e).error("Showing a place in KiCad failed")
            self._post(partial(self._place_shown, error))

        # As a probe's worker, it must not outlive a closed window.
        try:
            self._spawn(work, daemon=True)
        except RuntimeError as e:  # as the probe's
            self._place_shown(e)

    def edit(self, fields: PanelFields) -> None:
        """Take the fields as typed; Ground nets only through
        `type_ground_nets`."""
        if not self.editable:
            return
        self._set(replace(fields, ground_nets=self._fields.ground_nets))

    def type_ground_nets(self, text: str) -> None:
        if not self.editable:
            return
        self._typed = True
        self._dropped = False
        self._from_file = False
        self._set(replace(self._fields, ground_nets=text))

    def use_detected(self) -> None:
        if not self.editable:
            return
        self._typed = False
        self._dropped = False
        self._from_file = False
        self._set(replace(self._fields, ground_nets=""))

    def leave(self, field: Field) -> None:
        """The user left `field`: show its message, if any, and list its
        items as the field shows them; an emptied Ground nets goes back to
        detection."""
        if not self.editable:
            return
        self._revealed.add(field)
        if field is Field.SPACING:
            self._set(replace(self._fields, spacing=normalised(self._fields.spacing)))
        elif field is Field.GROUND_NETS and self._typed:
            nets = normalised(self._fields.ground_nets)
            if nets:
                self._set(replace(self._fields, ground_nets=nets))
            else:
                self.use_detected()
        else:
            self._notify()

    def restore_defaults(self) -> None:
        """Every field behind Advanced, and both footprint switches, back
        at their defaults."""
        if not self.editable:
            return
        f = self._fields
        self._set(
            replace(
                PanelFields(),
                ground_nets=f.ground_nets,
                time_limit=f.time_limit,
                max_iterations=f.max_iterations,
                weight_by_width=f.weight_by_width,
                add_free_vias=f.add_free_vias,
                allow_via_in_pad=f.allow_via_in_pad,
            )
        )

    def _set(self, fields: PanelFields) -> None:
        self._fields = fields
        self._read = read_panel(fields)
        self._revealed &= self.invalid.keys()
        self._notify()

    def smooth(self) -> bool:
        """Start a smooth, if Smooth is enabled. Whether it started."""
        values = self._read
        if isinstance(values, Invalid) or not self.smooth_enabled:
            return False
        options = smooth_options(values)
        settings = panel_settings(values)
        self._run_fields = self._fields
        self._schedule = values.spacing
        self._last = None
        self._lengths = []
        self._levels = []
        self._graph_description = ""
        self._no_points = NO_RUN_YET
        self._failed_optimizing = False
        self._begin(Operation.SMOOTH)
        run = self._smooth
        post = self._post
        skip = self._press.take
        self._launch(
            lambda stop, on_stage: _saved(
                run(
                    options,
                    stop=stop,
                    skip=skip,
                    on_stage=on_stage,
                    on_progress=lambda p: post(partial(self._progressed, p)),
                ),
                settings,
            )
        )
        return True

    def unhop(self) -> bool:
        """Start an unhop, if Unhop is enabled. Whether it started."""
        if not self.unhop_enabled:
            return False
        self._begin(Operation.UNHOP)
        run = self._unhop
        self._launch(lambda _stop, on_stage: run(on_stage=on_stage))
        return True

    def _begin(self, operation: Operation) -> None:
        self._operation = operation
        self._run_scope = self.scope_line
        self._run_board = self._selected is None
        self._epoch += 1
        self._state = State.RUNNING
        self._stage = None
        self._stop = threading.Event()
        self._press = _Press()
        self._skip_level = None
        self._started = self._clock()
        self._ended = None
        self._outcome = None
        self._shown_place = None
        self._click_failure = ""
        self._notify()

    def _launch(
        self,
        call: Callable[
            [Callable[[], bool], Callable[[Stage], None]], RunReport | UnhopReport
        ],
    ) -> None:
        """Run `call` with the run's stop flag and stage callback on a
        worker thread, and report how it ended."""
        stop = self._stop
        post = self._post
        operation = self._operation.value.lower()

        def work() -> None:
            thread = threading.get_ident()
            warnings: list[str] = []
            sink = logger.add(
                lambda m: warnings.append(m.record["message"]),
                level="WARNING",
                filter=lambda record: record["thread"].id == thread,
                format="{message}",
            )
            log: Path | None = None
            try:
                with run_log(operation, thread=thread) as log:
                    ending: RunReport | UnhopReport | BaseException = call(
                        stop.is_set, lambda stage: post(partial(self._staged, stage))
                    )
            except BaseException as e:  # as the probe's
                ending = e
            finally:
                logger.remove(sink)
            if not isinstance(ending, BaseException):
                post(partial(self._finished, ending, tuple(warnings), log))
                return
            if not isinstance(ending, MAPPED_ERRORS):
                logger.opt(exception=ending).error("The panel's run failed")
            post(partial(self._failed, ending, tuple(warnings), log))

        self._spawn(work, daemon=False)

    @property
    def _stoppable(self) -> bool:
        """Whether the run can still stop: before its first stage, or in
        one of `STOPPABLE_STAGES`."""
        return self._stage is None or self._stage in STOPPABLE_STAGES

    def stop(self) -> None:
        if not self.stop_enabled:
            return
        self._stop.set()
        self._state = State.STOPPING
        self._notify()

    def next_level(self) -> None:
        """Ask the smooth to leave the coarse level it optimizes at for the
        next, once, if Next level is on."""
        last = self._last
        if last is None or not self.next_level_enabled:
            return
        self._press.press(last.level)
        self._skip_level = last.level
        self._notify()

    def close(self) -> bool:
        """Whether the window may close now. Mid-run it may not: a smooth
        that can still stop is stopped, and `closable` hears when the run
        has ended, unless it failed."""
        if self._state in _IN_RUN:
            if not self._closing:
                self._closing = True
                self.stop()
                self._notify()
            return False
        self._closed = True
        return True

    # What the workers report.

    def _probed(self, epoch: int, probe: Probe) -> None:
        self._probing = False
        if epoch != self._epoch:
            return
        if probe.totals is not None:
            known = self._board
            new = known is None or probe.board != known
            # Saving a board for the first time gives it a project, and a
            # settings file there belongs to another board KiCad opened.
            path = settings_path(probe.board.name, probe.board.project)
            first_save = (
                known is not None
                and not known.project
                and path is not None
                and not path.exists()
            )
            if new and known is not None and not first_save:
                self._switched()
            self._board = probe.board
            self._totals = probe.totals
            self._known = True
            if new:
                self._read_settings(load=not first_save)
        self._selected = probe.selected
        self._scope_stale = False
        self._problem = None
        self._blocked = False
        self._busy = False
        if self._state is State.READING_BOARD:
            self._state = State.IDLE
        self._notify()

    def _switched(self) -> None:
        """Forget what belonged to the board KiCad no longer shows: a typed
        ground net list, the last run's graph and report, and both status
        lines."""
        if self._typed:
            self._typed = False
            self._dropped = True
            self._from_file = False
            self._set(replace(self._fields, ground_nets=""))
        self._lengths = []
        self._levels = []
        self._graph_description = ""
        self._outcome = None
        self._shown_place = None
        self._click_failure = ""
        self._no_points = NO_RUN_YET
        self._started = None
        self._results.clear()
        if self._state in _SETTLED:
            self._state = State.IDLE

    def _read_settings(self, *, load: bool) -> None:
        """Read the settings file of the board just probed and, if `load`
        and it reads, take its values into the fields, revealing each one
        the checks reject."""
        board = self._board
        path = None if board is None else settings_path(board.name, board.project)
        self._settings = path
        self._baseline = None
        self._ignored = ()
        if path is None:
            self._source = Source.NO_PROJECT
            return
        match read_settings(path):
            case None:
                self._source = Source.NO_FILE
            case Unreadable() as unreadable:
                self._unreadable(unreadable)
            case Loaded(values=values, ignored=ignored):
                fields = file_fields(values)
                self._source = Source.FROM
                self._baseline = fields
                self._ignored = tuple(ignored.values())
                if load:
                    self._typed = self._from_file = bool(values.ground_nets)
                    self._dropped = False
                    self._fields = fields
                    self._read = read_panel(fields)
                    self._revealed = set(self.invalid)

    def _unreadable(self, unreadable: Unreadable) -> None:
        self._source = Source.UNREADABLE
        line = unreadable.line
        self._detail = "" if line is None else f", line {line}"

    def _probe_failed(self, epoch: int, error: BaseException) -> None:
        self._probing = False
        if epoch != self._epoch:
            return
        if isinstance(error, ApiError) and error.code == ApiStatusCode.AS_BUSY:
            self._busy = True
            self._notify()
            return
        match error:
            case KiCadConnectionError():
                self._problem, self._blocked = UNREACHABLE, True
            case NoBoardError():
                self._problem, self._blocked = NO_BOARD, True
            case _:
                self._problem, self._blocked = error_message(error), False
        self._busy = False
        self._known = False
        self._notify()

    def _place_shown(self, error: BaseException | None) -> None:
        """A click on a place has ended, with `error` if it failed: read the
        selection it left at once, or, while a probe from before the click
        is out, at the first tick after that one answers."""
        self._showing = False
        if self._closed:
            return
        self._last_probe = -float("inf")
        if error is not None:
            self._click_failure = error_message(error)
            self._notify()
        self.tick()

    def _staged(self, stage: Stage) -> None:
        if stage is Stage.COMMITTING or self._state is State.COMMITTING:
            self._state = State.COMMITTING
        elif stage not in STOPPABLE_STAGES:
            self._state = State.RUNNING
        self._stage = stage
        self._notify()

    def _progressed(self, progress: Progress) -> None:
        if self._state not in (State.RUNNING, State.STOPPING):
            return
        last = self._last
        self._last = progress
        self._lengths.append((progress.iteration, progress.length))
        entered = last is None or progress.level > last.level
        if entered and progress.levels > 1:
            self._levels.append((progress.iteration, self._spacing(progress.level)))
        if entered:
            self._describe()
        self._notify()

    def _spacing(self, level: int) -> float:
        schedule = self._schedule
        return schedule[min(level, len(schedule) - 1)]

    def _describe(self) -> None:
        if not self._lengths:
            self._graph_description = ""
            return
        start = self._lengths[0][1]
        iteration, length = self._lengths[-1]
        change = length - start
        percent = f" ({signed(100 * change / start, 1)} %)" if start else ""
        text = (
            f"Length change {signed(change, 2)} mm{percent} after "
            f"{counted(iteration, 'iteration')}"
        )
        if self._levels:
            parts = [
                f"{spacing:g} mm from {'iteration ' if k == 0 else ''}{i}"
                for k, (i, spacing) in enumerate(self._levels)
            ]
            text += f"; levels {', '.join(parts)}"
        self._graph_description = text + "."

    def _finished(
        self,
        report: RunReport | UnhopReport,
        warnings: tuple[str, ...],
        log: Path | None,
    ) -> None:
        if isinstance(report, UnhopReport):
            self._unhopped(report, warnings)
            return
        if report.saved is not None and report.settings_path == self._settings:
            self._wrote(report.saved)
        if report.changes or report.termination is not Termination.STOPPED:
            self._record(_smooth_headline(report))
        if not self._lengths:
            self._no_points = (
                NOTHING_TO_OPTIMIZE
                if report.termination is Termination.NOTHING_TO_DO
                else NO_OPTIMIZATION
            )
        iterations = report.iterations
        self._ending = Line(
            "Finished", f" · {counted(iterations, 'iteration')}" if iterations else ""
        )
        self._end(State.DONE, self._outcome_of(report, warnings, log))

    def _wrote(self, saved: Saved | Unreadable | Failed) -> None:
        """Take what the latest smooth's write of the board's settings file
        did."""
        match saved:
            case Saved():
                self._source = Source.SAVED
                self._baseline = self._run_fields
            case Unreadable():
                self._unreadable(saved)
            case Failed(reason=reason):
                self._source = Source.NOT_SAVED
                self._detail = reason

    def _outcome_of(
        self, report: RunReport, warnings: tuple[str, ...], log: Path | None
    ) -> Outcome:
        """What the report area says of a smooth that ended with `report`,
        with the lines on its footprints to copy and, when some stay, the
        run's `log`, which names each and why."""
        f = figures(report)
        total = self._clock() - (self._started or 0.0)
        optimized = (
            "Optimized",
            f"{counted(f.iterations, 'iteration')} in {duration(f.elapsed)} "
            f"({duration(total)} in all)",
        )
        kind = "Selection" if f.scope.kind is ScopeKind.SELECTION else "Whole board"
        candidates = len(report.footprints) + len(report.fixed_footprints)
        parts = f", {counted(candidates, 'footprint')}" if candidates else ""
        scope = ("Scope", f"{kind} of {scope_counts(f.scope)}{parts}")
        ran = (optimized,) if f.iterations else ()
        lines = footprint_lines(report, FIXED_NAMED_BY)
        if report.fixed_footprints and log is not None:
            lines += ["", RUN_LOG_MESSAGE.format(path=log)]
        detail = "\n".join(lines)
        if not report.changes:
            if report.termination is Termination.STOPPED:
                return Outcome(
                    Icon.INFO,
                    "Stopped; nothing changed",
                    NOTHING_COMMITTED,
                    rows=(*ran, scope),
                    detail=detail,
                    warnings=warnings,
                )
            return Outcome(
                Icon.INFO,
                "Nothing to do",
                NOTHING_COMMITTED,
                NOTHING_TO_DO,
                rows=(*ran, scope),
                detail=detail,
                warnings=warnings,
            )
        icon, rest = _ENDINGS[report.termination]
        note = (
            (
                (
                    "Note",
                    "Stopped before reaching the final spacing; the result is "
                    "laid out at it but less refined.",
                ),
            )
            if report.before_final_spacing
            else ()
        )
        return Outcome(
            icon,
            f.ending,
            rest,
            rows=(
                ("Length", f"{signed(f.length_change, 2)} mm"),
                ("Changed", changed_counts(f)),
                optimized,
                *note,
                (
                    "Rejected",
                    counted(f.rejected, "edge move") if f.rejected else "none",
                ),
                scope,
            ),
            detail=detail,
            warnings=warnings,
        )

    def _unhopped(self, report: UnhopReport, warnings: tuple[str, ...]) -> None:
        self._record(unhop_headline(report))
        self._end(State.DONE, replace(_unhop_outcome(report), warnings=warnings))

    def _record(self, headline: str) -> None:
        """`headline` as the latest result of the run's operation."""
        self._results[self._operation] = (headline, self._clock())

    def _failed(
        self, error: BaseException, warnings: tuple[str, ...], log: Path | None
    ) -> None:
        outcome = replace(
            failure(
                error, self._operation, footprints=self._run_fields.move_footprints
            ),
            warnings=warnings,
        )
        if log is not None and outcome.icon is Icon.CRITICAL:
            named = RUN_LOG_MESSAGE.format(path=log)
            detail = f"{outcome.detail}\n\n{named}" if outcome.detail else named
            outcome = replace(outcome, detail=detail)
        if self._operation is Operation.SMOOTH:
            self._failed_optimizing = self._stage is Stage.OPTIMIZING
            if not self._lengths:
                self._no_points = NO_OPTIMIZATION
        if isinstance(error, CommitUncertainError):
            self._record(MAY_HAVE_LANDED)
        self._ending = Line("Failed", f" while {self._doing(self._stage)}")
        self._end(State.FAILED, outcome)

    def _doing(self, stage: Stage | None) -> str:
        match stage:
            case None:
                return "connecting to KiCad"
            case Stage.READING:
                return (
                    "reading the board" if self._run_board else "reading the selection"
                )
            case Stage.OBSTACLES:
                return "building obstacles"
            case Stage.OPTIMIZING:
                return "optimizing"
            case Stage.SIMPLIFYING:
                return "simplifying"
            case Stage.COMMITTING:
                return "committing"

    def _end(self, state: State, outcome: Outcome) -> None:
        if state is State.FAILED:
            # The user must see a failure, "may have landed" above all.
            self._closing = False
        self._state = state
        self._outcome = outcome
        self._ended = self._clock()
        self._describe()
        self._known = False
        self._last_probe = -float("inf")
        self._notify()
        if self._closing:
            self._closed = True
            self._closable()


_ENDINGS: Mapping[Termination, tuple[Icon, str]] = {
    Termination.CONVERGED: (Icon.SUCCESS, " — committed as one undo step in KiCad"),
    Termination.NOTHING_TO_DO: (
        Icon.SUCCESS,
        " — committed as one undo step in KiCad",
    ),
    Termination.STOPPED: (
        Icon.INFO,
        " — best result so far committed as one undo step",
    ),
    Termination.TIME_LIMIT: (Icon.INFO, " — best result committed as one undo step"),
    Termination.ITERATION_CAP: (
        Icon.INFO,
        " — best result committed as one undo step",
    ),
    Termination.GAVE_UP: (
        Icon.WARNING,
        " — best result committed; it may fall short of the smoothest",
    ),
}
"""Each ending's icon and the headline after its name, for a run that
changed something."""


def _saved(report: RunReport, settings: Settings) -> RunReport:
    """`report` with what writing `settings` to the settings file of the
    board it read did, if it committed; `write_settings` raises nothing."""
    path = report.settings_path
    if not report.committed or path is None:
        return report
    return replace(report, saved=write_settings(path, settings))


def _smooth_headline(report: RunReport) -> str:
    """A smooth's status line: its ending and what it changed, or that it
    changed nothing."""
    if not report.changes:
        return summary(report)
    f = figures(report)
    return f"{f.ending}: {changed_counts(f)} changed"


def _unhop_outcome(report: UnhopReport) -> Outcome:
    """What the report area says of an unhop that ended: its headline, its
    scope and, to copy, the nets it changed and the vias it deleted."""
    kind = "selection" if report.scope is ScopeKind.SELECTION else "whole board"
    detail = ""
    if report.removed:
        nets = ", ".join(sorted({r.net for r in report.removed}))
        detail = "\n".join((f"Nets changed: {nets}", *removed_detours(report)))
    return Outcome(
        Icon.SUCCESS if report.removed else Icon.INFO,
        unhop_headline(report),
        body=f"Scope: {kind}",
        detail=detail,
    )


def failure(
    error: BaseException, operation: Operation, *, footprints: bool = False
) -> Outcome:
    """What the report area says of a run of `operation` that failed with
    `error`, one that moved `footprints` asking for them too."""
    again = f"then {operation.value} again."
    match error:
        case ApiError() if error.code == ApiStatusCode.AS_BUSY:
            return Outcome(
                Icon.WARNING,
                "KiCad is busy",
                NOTHING_COMMITTED,
                f"Close any open tool or dialog in KiCad's PCB editor, {again}",
            )
        case KiCadConnectionError():
            return Outcome(
                Icon.CRITICAL,
                "Cannot reach KiCad",
                NOTHING_COMMITTED,
                "Start KiCad 10 or later with the API server on (Preferences > "
                "Plugins), or retry: a request timed out after "
                f"{KICAD_TIMEOUT_MS / 1000:g} s.",
                detail=str(error),
            )
        case NoBoardError():
            return Outcome(
                Icon.CRITICAL,
                "No board open",
                NOTHING_COMMITTED,
                f"Open a board in KiCad's PCB editor, {again}",
            )
        case SelectionError() | ChainError():
            message = str(error).rstrip(".")
            what = (
                "both vias of a detour and the tracks between them"
                if operation is Operation.UNHOP
                else "unlocked tracks, vias or footprints"
                if footprints
                else "unlocked tracks or vias"
            )
            return Outcome(
                Icon.INFO,
                f"Nothing to {operation.value.lower()}",
                NOTHING_COMMITTED,
                f"{message[:1].upper()}{message[1:]}. Select {what}, or nothing "
                "for the whole board.",
            )
        case InsideClearanceError():
            places = tuple(
                Place(line, tuple(dict.fromkeys((*v.subject_ids, *v.obstacle_ids))))
                for line, v in zip(
                    error.places("Add free vias"), error.violations, strict=True
                )
            )
            return Outcome(
                Icon.CRITICAL,
                "Starts inside a clearance",
                NOTHING_COMMITTED,
                f"Move the copper apart or relax the rules, {again} "
                f"{counted(len(places), 'place')}:",
                detail="\n".join(p.text for p in places),
                places=places,
            )
        case BoardChangedError():
            return Outcome(
                Icon.WARNING,
                "The board changed during the run",
                NOTHING_COMMITTED,
                "Tracks or vias the run read were edited in KiCad meanwhile. "
                + (
                    "Select them again and Smooth."
                    if operation is Operation.SMOOTH
                    else "Unhop again."
                ),
                detail=", ".join(error.changed),
            )
        case CommitUncertainError():
            return Outcome(
                Icon.WARNING,
                "The commit may have landed",
                "",
                "The connection to KiCad was lost while committing. Check KiCad's "
                "undo history (Edit > Undo) before running again.",
                detail=str(error),
            )
        case CreateItemsError() | DeleteItemsError() | ApiError():
            return Outcome(
                Icon.CRITICAL,
                "KiCad refused the change",
                NOTHING_COMMITTED,
                "KiCad rejected the request. Try again; if it persists, the detail "
                "below says why.",
                detail=str(error),
            )
        case _:
            return Outcome(
                Icon.CRITICAL,
                "Unexpected error",
                NOTHING_COMMITTED,
                "kibends hit an error it does not expect. Please report it with "
                "the details below.",
                detail=f"{type(error).__name__}: {error}\n\n"
                + "".join(traceback.format_exception(error)),
            )
