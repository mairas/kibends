"""What the command line and the panel both present: the values a run takes
and the `SmoothOptions` they give (`SmoothValues`, `smooth_options`), the
checks on the fields the panel edits (`PanelFields`, `read_panel`), the
fields a board's settings file gives, the settings the fields give for it
and whether two sets of fields give the same values (`file_fields`,
`panel_settings`, `same_values`), the checks on the command line's
numbers (`finite_problem` and its kin, `schedule_problem`), a finished
run's figures, what it changed and its summary (`figures`,
`changed_counts`, `summary`), the lines on its footprints
(`footprint_lines`) and the message for a failure
(`error_message`); and an unhop
run's headline, removed detours and failures (`unhop_headline`,
`removed_detours`, `unhop_error_message`).

The failure messages follow kistitch's cli.py error mapping (MIT,
Copyright (c) 2025 Hat Labs Oy).
"""

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import pairwise
from pathlib import Path
from typing import assert_never

from kipy.errors import ApiError
from kipy.errors import ConnectionError as KiCadConnectionError
from kipy.proto.common.envelope_pb2 import ApiStatusCode

from kibends.bursts import (
    DEFAULT_CHORD_TOLERANCE,
    DEFAULT_SETTINGS,
    MAX_COARSE_LEVELS,
)
from kibends.chain import ChainError
from kibends.commit import (
    BoardChangedError,
    CommitUncertainError,
    CreateItemsError,
    DeleteItemsError,
)
from kibends.coords import DECIMALS, UserFrame
from kibends.energy import DEFAULT_ATTRACTION_RANGE, EnergyParams
from kibends.inside import InsideClearanceError
from kibends.results import Termination
from kibends.run import (
    KICAD_TIMEOUT_MS,
    NoBoardError,
    OptimizerReport,
    PlotUnavailableError,
    RunReport,
    Scope,
    ScopeKind,
    ScopeOption,
    SmoothOptions,
)
from kibends.settings import FileSettings, Settings, SettingsError
from kibends.snapshot import SelectionError
from kibends.unhop import RemovedDetour, UnhopReport

# Chosen on real boards: they spread tracks so that copper fills reach
# between them. On the Z buses of scripts/benchmark.py, at 0.6 mm pitch, the
# median gap past clearance is 1.32 mm and the tracks shorten by 0.2 %; a
# 90° corner around a pad bends at about 2.05 mm.
DEFAULT_REPULSION = 1.0
DEFAULT_RANGE = 1.5
# Chosen on real boards, with the repulsion above. With nothing else near, a
# ground via and a signal via of 0.6/0.3 mm at 0.127 mm clearance rest
# 0.21 mm past the distance they keep, a pair of 0.4/0.2 mm 0.10 mm and one
# of 0.8/0.4 mm 0.40 mm past it. A via's tracks hold it farther: at 0.2 mm
# clearance a signal via on a straight route with a return via 1.5 mm
# across it ends 1.66 mm from it, 0.86 mm past the distance they keep, the
# route 0.019 mm shorter than without attraction. Stitching grids that
# routes cross settled in 11 to 19 iterations, as scripts/benchmark.py
# measured.
DEFAULT_ATTRACTION = 4.0
# Not user-facing: the clearance hinge only shapes the approach to the
# clearance boundary, which the burst's edge check keeps edges from newly
# crossing.
CLEARANCE_WEIGHT = 50.0
# Above the worst-case sag between quadrature points at the final spacing,
# at most MAX_SPACING; the coarse levels' longer edges sag more, and the final
# level runs at the final spacing.
STANDOFF = 0.02
POINTS_PER_EDGE = 3
MAX_SPACING = 0.1
"""The coarsest final spacing a schedule takes, mm: STANDOFF and the
obstacle fields' MAX_EDGE_LENGTH are tuned to it."""
DEFAULT_SCHEDULE = (*DEFAULT_SETTINGS.coarse_spacings, DEFAULT_SETTINGS.spacing)

BUSY_MESSAGE = (
    "KiCad is busy — close any open tool or dialog in the PCB editor and retry"
)


# Failures that need no traceback; all but CommitUncertainError leave the
# board untouched.
EXPECTED_ERRORS = (
    SelectionError,
    ChainError,
    BoardChangedError,
    CommitUncertainError,
    CreateItemsError,
    DeleteItemsError,
    InsideClearanceError,
    NoBoardError,
    PlotUnavailableError,
    SettingsError,
)
MAPPED_ERRORS = (KeyboardInterrupt, *EXPECTED_ERRORS, ApiError, KiCadConnectionError)
"""The failures `error_message` words; any other is unexpected."""


@dataclass(frozen=True)
class SmoothValues:
    """The values a run takes, as the user gives them; the defaults are the
    command line's."""

    repulsion: float = DEFAULT_REPULSION
    falloff_range: float = DEFAULT_RANGE
    attraction: float = DEFAULT_ATTRACTION
    attraction_range: float = DEFAULT_ATTRACTION_RANGE
    edge_clearance: float | None = None
    hole_clearance: float | None = None
    hole_to_hole: float | None = None
    override_names: Mapping[str, str] = field(default_factory=dict[str, str])
    chord_tolerance: float = DEFAULT_CHORD_TOLERANCE
    spacing: tuple[float, ...] = DEFAULT_SCHEDULE
    """Coarsest first; the last is the final spacing."""
    settled_change: float | None = None
    """None: half `chord_tolerance`."""
    stall_tolerance: float = DEFAULT_SETTINGS.stall_tolerance
    stall_window: int = DEFAULT_SETTINGS.stall_window
    max_iterations: int = DEFAULT_SETTINGS.max_iterations
    burst_iterations: int = DEFAULT_SETTINGS.burst_maxiter
    lbfgs_ftol: float = DEFAULT_SETTINGS.lbfgs_ftol
    lbfgs_gtol: float = DEFAULT_SETTINGS.lbfgs_gtol
    time_limit: float | None = None
    weight_by_width: bool = DEFAULT_SETTINGS.weight_by_width
    scope: ScopeOption = ScopeOption.SELECTION
    dry_run: bool = False
    plot: Path | None = None
    allow_via_in_pad: bool = False
    add_free_vias: bool = False
    ground_nets: tuple[str, ...] = ()
    move_footprints: bool = False
    rotate_footprints: bool = True


def smooth_options(values: SmoothValues) -> SmoothOptions:
    """The run's options for `values`. A problem settles at half the chord
    tolerance unless `values` gives its own settled change, so that
    simplification does not undo what the last bursts moved."""
    return SmoothOptions(
        params=EnergyParams(
            repulsion=values.repulsion,
            falloff_range=values.falloff_range,
            clearance_weight=CLEARANCE_WEIGHT,
            standoff=STANDOFF,
            points_per_edge=POINTS_PER_EDGE,
            attraction=values.attraction,
            attraction_range=values.attraction_range,
        ),
        edge_clearance=values.edge_clearance,
        hole_clearance=values.hole_clearance,
        hole_to_hole=values.hole_to_hole,
        override_names=values.override_names,
        chord_tolerance=values.chord_tolerance,
        dry_run=values.dry_run,
        plot=values.plot,
        allow_via_in_pad=values.allow_via_in_pad,
        add_free_vias=values.add_free_vias,
        ground_nets=values.ground_nets,
        scope=values.scope,
        move_footprints=values.move_footprints,
        rotate_footprints=values.rotate_footprints,
        settings=replace(
            DEFAULT_SETTINGS,
            spacing=values.spacing[-1],
            coarse_spacings=values.spacing[:-1],
            settled_change=(
                values.chord_tolerance / 2
                if values.settled_change is None
                else values.settled_change
            ),
            stall_tolerance=values.stall_tolerance,
            stall_window=values.stall_window,
            max_iterations=values.max_iterations,
            burst_maxiter=values.burst_iterations,
            lbfgs_ftol=values.lbfgs_ftol,
            lbfgs_gtol=values.lbfgs_gtol,
            time_limit=values.time_limit,
            weight_by_width=values.weight_by_width,
        ),
    )


def finite_problem(value: float) -> str | None:
    return None if math.isfinite(value) else "must be a finite number"


def non_negative_problem(value: float) -> str | None:
    return finite_problem(value) or (None if value >= 0 else "must not be negative")


def positive_problem(value: float) -> str | None:
    return finite_problem(value) or (None if value > 0 else "must be positive")


def schedule_problem(spacings: Sequence[float], separator: str) -> str | None:
    """What is wrong with a spacing schedule whose values are each positive
    and finite: they must fall strictly to a final spacing of at most
    MAX_SPACING and number at most one more than MAX_COARSE_LEVELS. The
    message lists the values with `separator`, as they were typed."""
    if any(finer >= coarser for coarser, finer in pairwise(spacings)):
        return f"must fall strictly, coarsest first, got {listed(spacings, separator)}"
    if spacings[-1] > MAX_SPACING:
        return (
            f"the final spacing, the last value, must be at most {MAX_SPACING:g}, "
            f"got {spacings[-1]:g}"
        )
    if len(spacings) > MAX_COARSE_LEVELS + 1:
        return f"takes at most {MAX_COARSE_LEVELS + 1} values, got {len(spacings)}"
    return None


def listed(spacings: Sequence[float], separator: str = ", ") -> str:
    """`spacings` as the panel's Spacing field shows them, or joined with
    `separator`."""
    return separator.join(f"{s:g}" for s in spacings)


class Field(Enum):
    """A field the panel edits, by its label."""

    GROUND_NETS = "Ground nets"
    TIME_LIMIT = "Time limit"
    MAX_ITERATIONS = "Max iterations"
    REPULSION = "Repulsion"
    RANGE = "Repulsion range"
    ATTRACTION = "Attraction"
    ATTRACTION_RANGE = "Attraction range"
    SPACING = "Spacing"


@dataclass(frozen=True)
class PanelFields:
    """The panel's fields as the user typed them, starting at the defaults.
    Empty ground nets means their detection, an empty time limit none; every
    other text field needs a value."""

    ground_nets: str = ""
    """Net names separated by commas or spaces."""
    time_limit: str = ""
    max_iterations: str = f"{DEFAULT_SETTINGS.max_iterations}"
    weight_by_width: bool = DEFAULT_SETTINGS.weight_by_width
    repulsion: str = f"{DEFAULT_REPULSION:g}"
    falloff_range: str = f"{DEFAULT_RANGE:g}"
    attraction: str = f"{DEFAULT_ATTRACTION:g}"
    attraction_range: str = f"{DEFAULT_ATTRACTION_RANGE:g}"
    spacing: str = listed(DEFAULT_SCHEDULE)
    """Values separated by commas or spaces, coarsest first."""
    allow_via_in_pad: bool = False
    add_free_vias: bool = True
    """On in the panel, off on the command line (`SmoothValues`)."""
    move_footprints: bool = False
    rotate_footprints: bool = True


@dataclass(frozen=True)
class Invalid:
    """The fields that hold no valid value, each with its message, which
    names the field."""

    messages: Mapping[Field, str]


class _FieldError(ValueError):
    pass


_SEPARATORS = re.compile(r"[,\s]+")


def _words(text: str) -> list[str]:
    return [w for w in _SEPARATORS.split(text) if w]


def normalised(text: str) -> str:
    """The items of a list field, as typed, separated by a comma and a
    space."""
    return ", ".join(_words(text))


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise _FieldError(f"must be a number, got {text}") from None


def _checked(text: str, problem: Callable[[float], str | None]) -> float:
    value = _number(text.strip())
    found = problem(value)
    if found is not None:
        raise _FieldError(found)
    return value


def _required(text: str, problem: Callable[[float], str | None]) -> float:
    if not text.strip():
        raise _FieldError("needs a value")
    return _checked(text, problem)


def _time_limit(text: str) -> float | None:
    return _checked(text, positive_problem) if text.strip() else None


def _positive_int(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        raise _FieldError("needs a value")
    try:
        value = int(stripped)
    except ValueError:
        raise _FieldError("must be a whole number") from None
    if value <= 0:
        raise _FieldError("must be positive")
    return value


def _schedule(text: str) -> tuple[float, ...]:
    words = _words(text)
    if not words:
        raise _FieldError("needs a value")
    spacings = tuple(_checked(w, positive_problem) for w in words)
    found = schedule_problem(spacings, ", ")
    if found is not None:
        raise _FieldError(found)
    return spacings


def read_panel(fields: PanelFields) -> SmoothValues | Invalid:
    """The values the panel's fields give, for a run that reads the
    selection, else the whole board; or, when some field holds no valid
    value, a message for each such field."""
    messages: dict[Field, str] = {}

    def read[T](which: Field, parse: Callable[[], T], fallback: T) -> T:
        try:
            return parse()
        except _FieldError as e:
            messages[which] = f"{which.value}: {e}"
            return fallback

    values = SmoothValues(
        ground_nets=tuple(_words(fields.ground_nets)),
        time_limit=read(Field.TIME_LIMIT, lambda: _time_limit(fields.time_limit), None),
        max_iterations=read(
            Field.MAX_ITERATIONS,
            lambda: _positive_int(fields.max_iterations),
            DEFAULT_SETTINGS.max_iterations,
        ),
        weight_by_width=fields.weight_by_width,
        repulsion=read(
            Field.REPULSION,
            lambda: _required(fields.repulsion, non_negative_problem),
            DEFAULT_REPULSION,
        ),
        falloff_range=read(
            Field.RANGE,
            lambda: _required(fields.falloff_range, positive_problem),
            DEFAULT_RANGE,
        ),
        attraction=read(
            Field.ATTRACTION,
            lambda: _required(fields.attraction, non_negative_problem),
            DEFAULT_ATTRACTION,
        ),
        attraction_range=read(
            Field.ATTRACTION_RANGE,
            lambda: _required(fields.attraction_range, positive_problem),
            DEFAULT_ATTRACTION_RANGE,
        ),
        spacing=read(
            Field.SPACING, lambda: _schedule(fields.spacing), DEFAULT_SCHEDULE
        ),
        allow_via_in_pad=fields.allow_via_in_pad,
        add_free_vias=fields.add_free_vias,
        move_footprints=fields.move_footprints,
        rotate_footprints=fields.rotate_footprints,
        scope=ScopeOption.SELECTION_ELSE_BOARD,
    )
    return Invalid(messages) if messages else values


def field_text(value: float) -> str:
    """`value` as a field shows it: as `:g` gives it where that reads back
    as the same float, else in full (`repr`)."""
    short = f"{value:g}"
    return short if float(short) == value else repr(value)


def file_fields(values: FileSettings) -> PanelFields:
    """The fields that show `values`, a settings file's, each key it lacks
    at the field's default. Each number reads back as the value it came
    from (`field_text`), and a value the checks reject is shown as it is."""
    d = PanelFields()

    def number(value: float | None, default: str) -> str:
        return default if value is None else field_text(value)

    def switch(value: bool | None, default: bool) -> bool:
        return default if value is None else value

    nets, cap, spacing = values.ground_nets, values.max_iterations, values.spacing
    return PanelFields(
        ground_nets=d.ground_nets if nets is None else ", ".join(nets),
        time_limit=number(values.time_limit, d.time_limit),
        max_iterations=d.max_iterations if cap is None else str(cap),
        weight_by_width=switch(values.weight_by_width, d.weight_by_width),
        repulsion=number(values.repulsion, d.repulsion),
        falloff_range=number(values.falloff_range, d.falloff_range),
        attraction=number(values.attraction, d.attraction),
        attraction_range=number(values.attraction_range, d.attraction_range),
        spacing=(
            d.spacing if spacing is None else ", ".join(field_text(s) for s in spacing)
        ),
        allow_via_in_pad=switch(values.allow_via_in_pad, d.allow_via_in_pad),
        add_free_vias=switch(values.add_free_vias, d.add_free_vias),
        move_footprints=switch(values.move_footprints, d.move_footprints),
        rotate_footprints=switch(values.rotate_footprints, d.rotate_footprints),
    )


def panel_settings(values: SmoothValues) -> Settings:
    """What the settings file holds of `values`, which the panel's fields
    gave: no ground nets while they follow detection."""
    return Settings(
        ground_nets=values.ground_nets,
        time_limit=values.time_limit,
        max_iterations=values.max_iterations,
        weight_by_width=values.weight_by_width,
        add_free_vias=values.add_free_vias,
        allow_via_in_pad=values.allow_via_in_pad,
        move_footprints=values.move_footprints,
        rotate_footprints=values.rotate_footprints,
        repulsion=values.repulsion,
        falloff_range=values.falloff_range,
        attraction=values.attraction,
        attraction_range=values.attraction_range,
        spacing=values.spacing,
    )


type _Reader = tuple[Callable[[PanelFields], str], Callable[[str], object]]
_TEXT_FIELDS: tuple[_Reader, ...] = (
    (lambda f: f.time_limit, _time_limit),
    (lambda f: f.max_iterations, _positive_int),
    (lambda f: f.repulsion, lambda t: _required(t, non_negative_problem)),
    (lambda f: f.falloff_range, lambda t: _required(t, positive_problem)),
    (lambda f: f.attraction, lambda t: _required(t, non_negative_problem)),
    (lambda f: f.attraction_range, lambda t: _required(t, positive_problem)),
    (lambda f: f.spacing, _schedule),
)
"""Each text field but Ground nets, and how `read_panel` reads it."""


def same_values(fields: PanelFields, other: PanelFields) -> bool:
    """Whether `fields` give the values `other` give: the same switches,
    the same ground net names, empty for detection, and for each other
    field the same value, or, where either text is rejected, the same
    text."""

    def same(a: str, b: str, parse: Callable[[str], object]) -> bool:
        if a == b:
            return True
        try:
            return parse(a) == parse(b)
        except _FieldError:
            return False

    def switches(f: PanelFields) -> tuple[bool, ...]:
        return (
            f.weight_by_width,
            f.add_free_vias,
            f.allow_via_in_pad,
            f.move_footprints,
            f.rotate_footprints,
        )

    return (
        switches(fields) == switches(other)
        and _words(fields.ground_nets) == _words(other.ground_nets)
        and all(same(text(fields), text(other), parse) for text, parse in _TEXT_FIELDS)
    )


def _ending(termination: Termination) -> str:
    match termination:
        case Termination.CONVERGED | Termination.NOTHING_TO_DO:
            return "Settled"
        case Termination.STOPPED:
            return "Stopped"
        case Termination.TIME_LIMIT:
            return "Stopped at the time limit"
        case Termination.ITERATION_CAP:
            return "Stopped at the iteration cap"
        case Termination.GAVE_UP:
            return "Stopped on abnormal bursts"
        case _:
            assert_never(termination)


def counted(n: int, noun: str) -> str:
    """`n` and `noun`, plural unless `n` is one."""
    return f"{n} {noun}{'' if n == 1 else 's'}"


def scope_counts(scope: Scope) -> str:
    """The tracks and vias `scope` read, and the free vias it added unless
    none."""
    added = (
        f", {counted(scope.added_vias, 'free via')} added" if scope.added_vias else ""
    )
    return f"{counted(scope.tracks, 'track')}, {counted(scope.vias, 'via')}{added}"


@dataclass(frozen=True)
class RunFigures:
    """What a run did, as its summary tells it."""

    ending: str
    iterations: int
    elapsed: float
    """The optimize stage's wall time, s."""
    chains: int
    """The chains it changed."""
    vias: int
    """The vias it moved."""
    footprints: int
    """The footprints it moved."""
    length_change: float
    """The changed chains' summed length change, mm, rounded to 0.01 mm."""
    rejected: int
    """The edge moves it rejected."""
    scope: Scope


def figures(report: RunReport) -> RunFigures:
    changed = [c for c in report.chains if c.changed]
    # Adding 0.0 turns a -0.0 from rounding into 0.0.
    change = round(sum(c.after.length - c.before.length for c in changed), 2) + 0.0
    return RunFigures(
        ending=_ending(report.termination),
        iterations=report.iterations,
        elapsed=report.elapsed,
        chains=len(changed),
        vias=sum(v.moved for v in report.vias),
        footprints=sum(f.moved for f in report.footprints),
        length_change=change,
        rejected=(
            sum(c.rejected_edges for c in report.chains)
            + sum(v.rejected_edges for v in report.vias)
            + sum(p.rejected_edges for p in report.pairs)
        ),
        scope=report.scope,
    )


def changed_counts(f: RunFigures) -> str:
    """The chains and vias a run changed, then the footprints it moved if
    any; the footprints alone when it changed neither chains nor vias."""
    parts = (
        [counted(f.chains, "chain"), counted(f.vias, "via")]
        if f.chains or f.vias
        else []
    )
    if f.footprints:
        parts.append(counted(f.footprints, "footprint"))
    return ", ".join(parts)


def summary(report: RunReport) -> str:
    """How a run ended, in one line: its ending,
    iterations and time, the chains and vias it changed, their summed
    length change, the edge moves it rejected and its scope, with the free
    vias it added (`scope_counts`); "Nothing to
    do" or, for a stop, "Stopped; nothing changed" when nothing changed."""
    if not report.changes:
        return (
            "Stopped; nothing changed"
            if report.termination is Termination.STOPPED
            else "Nothing to do"
        )
    f = figures(report)
    change = f.length_change
    kind = "selection" if f.scope.kind is ScopeKind.SELECTION else "whole board"
    return (
        f"{f.ending} after {counted(f.iterations, 'iteration')} in {f.elapsed:.1f} s; "
        f"{counted(f.chains, 'chain')}, {counted(f.vias, 'via')} changed; "
        f"length {change:{'+' if change else ''}.2f} mm; "
        f"{counted(f.rejected, 'rejected edge move')}; "
        f"{kind} of {scope_counts(f.scope)}"
    )


def footprint_lines(report: OptimizerReport, named_by: str = "-v") -> list[str]:
    """The lines on a run's footprints: one for each footprint the run
    moved, by reference, saying how far its origin moved, where to in the
    report's frame and its angle as KiCad gives it, and that it moved
    without rotating where it was not let rotate, by the run's switch or
    its field alike; then, if any candidate
    footprint stays (selected or, in a whole-board run, any), one counting
    them and saying that `named_by`, the command line's switch or the
    panel's run log, names each and why. A whole-board run can fix
    hundreds, so the judge names each and its reason at debug instead
    (`footprints.stays`)."""
    frame = report.frame
    lines = [
        f"Footprint {f.reference} moved by "
        f"{_vector(f.end[0] - f.start[0], f.end[1] - f.start[1])} mm to "
        f"{frame.point(f.end)}, at {_degrees(f.angle)}"
        f"{'' if f.rotates else ', without rotating'}"
        for f in report.footprints
        if f.moved
    ]
    if n := len(report.fixed_footprints):
        one = n == 1
        lines.append(
            f"{counted(n, 'footprint')} {'stays' if one else 'stay'} fixed "
            f"({named_by} names {'it' if one else 'each'} and why)"
        )
    return lines


def _vector(dx: float, dy: float) -> str:
    # Adding 0.0 turns a -0.0 from rounding into 0.0.
    x, y = (round(v, DECIMALS) + 0.0 for v in (dx, dy))
    return f"({x:.{DECIMALS}f}, {y:.{DECIMALS}f})"


def _degrees(angle: float) -> str:
    return f"{round(angle, DECIMALS) + 0.0:g}°"


def is_guidance(error: BaseException) -> bool:
    """Whether `error` tells the user what to do rather than reporting an
    error, so that the run's log would not help them: KiCad busy, a
    selection with nothing to run on, a board edited during the run, a
    commit that may have landed, a plot without its extra, a settings file
    the run cannot use and the user's own interrupt. The panel shows these
    without its error icon."""
    match error:
        case KeyboardInterrupt():
            return True
        case ApiError() if error.code == ApiStatusCode.AS_BUSY:
            return True
        case (
            SelectionError()
            | ChainError()
            | BoardChangedError()
            | CommitUncertainError()
            | PlotUnavailableError()
            | SettingsError()
        ):
            return True
        case _:
            return False


def error_message(error: BaseException, free_vias: str = "--add-free-vias") -> str:
    """The one line that tells the user of `error`, naming a free via the
    start check refuses as added by `free_vias`, the switch the run took
    free vias from. An error outside `MAPPED_ERRORS` is unexpected, named by
    its type; the caller logs its traceback."""
    match error:
        case KeyboardInterrupt():
            # The push maps its own interrupt to CommitUncertainError.
            return "Interrupted: nothing committed"
        case InsideClearanceError():
            return error.message(free_vias)
        case _ if isinstance(error, EXPECTED_ERRORS):
            return str(error)
        case ApiError() if error.code == ApiStatusCode.AS_BUSY:
            return BUSY_MESSAGE
        case ApiError():
            return f"KiCad refused the request: {error}"
        case KiCadConnectionError():
            return (
                f"Cannot reach KiCad ({error}): either it is not running — start "
                "KiCad 10 or later with the API server enabled (Preferences > "
                "Plugins) — or a request timed out after "
                f"{KICAD_TIMEOUT_MS / 1000:g} s"
            )
        case _:
            return f"Unexpected error: {type(error).__name__}: {error}"


def unhop_headline(report: UnhopReport) -> str:
    """An unhop run's outcome in one line: what it removed, else how many
    detours it left, else that it found none."""
    if report.removed:
        return (
            f"Removed {counted(len(report.removed), 'detour')} "
            f"({counted(report.vias, 'via')}) on {counted(report.nets, 'net')}"
        )
    if report.left:
        return f"No detours removed; {report.left} left"
    return "No detours found"


def removed_detours(report: UnhopReport) -> list[str]:
    """Each detour an unhop run removed, one line each, with its net, its
    layers and the positions of the vias it deleted in the run's frame."""
    return [
        f"{r.net}: moved {counted(r.tracks, 'track')} from {r.layer} to "
        f"{r.to_layer} and deleted {_deleted_vias(r, report.frame)}"
        for r in report.removed
    ]


def _deleted_vias(removed: RemovedDetour, frame: UserFrame) -> str:
    """The vias `removed` deleted, by their positions in `frame`."""
    points = [frame.point(p) for p in removed.vias]
    if len(points) == 1:
        return f"the via at {points[0]}"
    return f"the vias at {' and '.join(points)}"


def unhop_error_message(error: BaseException) -> str:
    """`error_message`, worded for unhop where smooth's wording would not
    fit: a selection unhop cannot use, and items changed since the read,
    which need not be selected."""
    match error:
        case SelectionError():
            return (
                f"Nothing to unhop: {error}; select both vias of a detour and "
                "the tracks between them, or nothing for the whole board"
            )
        case BoardChangedError():
            return (
                "Tracks or vias changed in KiCad since they were read: "
                f"{', '.join(error.changed)}; run again"
            )
        case _:
            return error_message(error)
