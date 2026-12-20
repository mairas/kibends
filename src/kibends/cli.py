"""The `kibends` command line.

`smooth` prints the optimizer's outcome line, logs its warnings (an
iteration cap or time limit), a line on each footprint it moved and one
counting the footprints it was to move that stay, selected or, with
`--all`, any (`present.footprint_lines`), and, at debug, the abnormal
bursts, all from `run_smooth`'s `on_optimized` callback. The judges log
each via and footprint that stays, and why, at debug. The per-chain,
per-pair and per-via figures stay in the reports and are not printed.
The footprint switches, `--move-footprints` and `--rotate-footprints`,
are experimental. The first Ctrl-C while reading, building the obstacles
or optimizing is the run's `stop`, so the run commits the best result so
far; a second, or one from simplifying on, raises `KeyboardInterrupt`,
which ends the run with nothing committed, or, during the push, as one
that may have landed.
Every IPC failure ends the run with one log line (`_exit_on_failure`),
except a copper-text render KiCad refuses for another reason, which only
warns, and the selection after the push (`commit._select`), logged at
debug since the commit has landed.

`smooth` takes the board's settings file (`settings`) as the defaults of
the options it holds: a flag given wins, else the file's value, else the
built-in default, so a key the file lacks takes the command line's own
default. The switches, equal weight among them, come in pairs
(`--no-add-free-vias`) so that a flag overrides the file either way.
Before the run, `execute_smooth` reads the board's name and project
through a connection of its own, inside the logged run, so that its
failures are worded and logged as any other's; the run cannot be handed
that board, since only the client that began a commit may push it. A file
that does not parse, or holds a value the flags' checks refuse, fails the
command with a `SettingsError` before the run; a key the file ignores
warns. One line logs each value and where it came from, at info when a
file was read, else at debug, and a switch the file turns from its default
without a flag is logged at info, with the flag that turns it back.
`--ignore-settings` reads no file and opens no extra connection. After a
commit, the file at the report's settings path is read again, whatever
was applied, and a value it sets that the run did not use warns that the
file no longer matches the board; a report whose settings path is not the
one applied (KiCad switched boards) warns too. The command never writes
the file.

`unhop` prints its outcome headline (`present.unhop_headline`), saying
where to find why detours it left stay (`UNHOP_REASONS`), and logs
each removed detour; `run_unhop` logs each detour it leaves at debug. It
has no stop: a Ctrl-C raises `KeyboardInterrupt`, which ends the run with
nothing committed, or, during the push, as one that may have landed. Its
failures are worded by `present.unhop_error_message`.

Each run of either logs at DEBUG to a file of its own (`run_log`), which
gets the traceback of a failure; a run that fails with an error, not
guidance (`present.is_guidance`), names it on stderr after the error
(`_logged_run`). An unexpected failure prints its traceback and exits 1.

`kibends-panel` (`panel_main`) opens the panel (`kibends.panel`), imported
only then, since PySide6 comes with the `gui` extra; without it the command
says how to install it. `kibends` never imports it. Both commands take
`--version`, which prints `kibends X.Y.Z` before anything imports PySide6.

`_exit_on`-style error mapping and `configure_logging` follow kistitch's
cli.py (MIT, Copyright (c) 2025 Hat Labs Oy).
"""

import argparse
import importlib.metadata
import os
import signal
import sys
import traceback
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import NoReturn, assert_never, cast

import kipy
from loguru import logger

from kibends import present
from kibends.bursts import DEFAULT_CHORD_TOLERANCE, DEFAULT_SETTINGS
from kibends.energy import DEFAULT_ATTRACTION_RANGE
from kibends.obstacles import EDGE_CLEARANCE, HOLE_CLEARANCE, HOLE_TO_HOLE
from kibends.present import (
    DEFAULT_ATTRACTION,
    DEFAULT_RANGE,
    DEFAULT_REPULSION,
    DEFAULT_SCHEDULE,
    MAPPED_ERRORS,
    MAX_SPACING,
    SmoothValues,
    error_message,
    footprint_lines,
    is_guidance,
    listed,
    non_negative_problem,
    positive_problem,
    removed_detours,
    schedule_problem,
    unhop_error_message,
    unhop_headline,
)
from kibends.results import Termination
from kibends.run import (
    KICAD_TIMEOUT_MS,
    STOPPABLE_STAGES,
    OptimizerReport,
    RunReport,
    ScopeOption,
    SmoothOptions,
    Stage,
    client_name,
    open_board,
    run_smooth,
)
from kibends.run_log import RUN_LOG_MESSAGE, run_log
from kibends.settings import (
    SUFFIX,
    FileSettings,
    Loaded,
    SettingsError,
    Unreadable,
    read_settings,
    settings_path,
)
from kibends.unhop import run_unhop

CLEARANCE_FLAGS = {
    "edge": "--edge-clearance",
    "hole": "--hole-clearance",
    "hole_to_hole": "--hole-to-hole",
}
"""The options that override the project's clearance rules, by
`rules.Clearances` field."""
GUI_EXTRA_MESSAGE = (
    "The panel needs PySide6, which comes with the `gui` extra: "
    "uv tool install --python 3.14 'kibends[gui]'"
)
GUI_EXTRA_EXIT = 3
"""`kibends-panel`'s exit code without the `gui` extra, apart from a
failure (1) and a usage error (2): the KiCad plugin's launcher keys on it
to offer adding the extra, and keeps its own copy, since it cannot import
kibends."""
UNHOP_REASONS = "`kibends unhop -v` gives reasons"
STOPPING_MESSAGE = "Stopping; press Ctrl-C again to abort"

DEFAULT_LOG_LEVEL = "INFO"
VERBOSE_LOG_LEVEL = "DEBUG"
LOG_LEVEL_VARIABLE = "LOGURU_LEVEL"


_FROM_FILE = "the board's settings file, else "
"""How a settings option's help begins its default."""


def _fail(message: str, code: int = 1) -> NoReturn:
    logger.error(message)
    raise SystemExit(code)


def _name_log(logs: list[Path]) -> None:
    """Name the run's log, if it has one, on stderr, outside the log
    itself."""
    for log in logs:
        print(RUN_LOG_MESSAGE.format(path=log), file=sys.stderr)


@contextmanager
def _exit_on_failure(
    message: Callable[[BaseException], str], logs: list[Path]
) -> Generator[None]:
    """Report an expected failure as one log line, worded by `message`, and
    an unexpected one by its traceback, then name the run's log in `logs`
    unless the failure is guidance (`is_guidance`), and exit 1."""
    try:
        yield
    except MAPPED_ERRORS as e:
        logger.error(message(e))
        if not is_guidance(e):
            _name_log(logs)
        raise SystemExit(1) from None
    except Exception as e:
        traceback.print_exception(e)
        _name_log(logs)
        raise SystemExit(1) from None


@contextmanager
def _logged_run(
    operation: str, message: Callable[[BaseException], str] = error_message
) -> Generator[None]:
    """Run `operation` under `run_log` inside `_exit_on_failure`, so that
    a failure leaves its traceback in the log before it is reported, and a
    Ctrl-C while the log opens is reported like any other."""
    logs: list[Path] = []
    with _exit_on_failure(message, logs), run_log(operation) as log:
        if log is not None:
            logs.append(log)
        yield


@contextmanager
def _first_interrupt_stops() -> Generator[
    tuple[Callable[[], bool], Callable[[Stage], None]]
]:
    """A run's `stop` and `on_stage`, with a SIGINT handler under which the
    first Ctrl-C makes `stop` answer true and a second raises
    `KeyboardInterrupt`. From the first stage outside `STOPPABLE_STAGES`
    on, and always on leaving, the previous handler is back.

    The handler sets a flag and writes its notice straight to stderr's file
    descriptor, so the notice shows at once, while `stop` may not be asked
    for seconds. It runs wherever the main thread is, the burst's signal
    check included, and logging from there could re-enter the logger.
    """
    previous = signal.getsignal(signal.SIGINT)
    interrupted = False

    def handle(_signum: int, _frame: FrameType | None) -> None:
        nonlocal interrupted
        if interrupted:
            raise KeyboardInterrupt
        interrupted = True
        os.write(sys.stderr.fileno(), f"{STOPPING_MESSAGE}\n".encode())

    def stop() -> bool:
        return interrupted

    def on_stage(stage: Stage) -> None:
        if stage not in STOPPABLE_STAGES:
            signal.signal(signal.SIGINT, previous)

    signal.signal(signal.SIGINT, handle)
    try:
        yield stop, on_stage
    finally:
        signal.signal(signal.SIGINT, previous)


def smooth(options: SmoothOptions) -> RunReport:
    """Smooth the chains selected in KiCad, print the optimizer's outcome
    and, unless dry-running, commit them. The first Ctrl-C while reading,
    building the obstacles or optimizing stops the run, which commits the
    best result so far (`_first_interrupt_stops`)."""

    def show(optimized: OptimizerReport) -> None:
        print(format_outcome(optimized))
        for warning in report_warnings(optimized, options.settings.max_iterations):
            logger.warning(warning)
        for line in footprint_lines(optimized):
            logger.info(line)
        for description, n in optimized.abnormal:
            logger.debug(
                f"L-BFGS ended {n} burst{'' if n == 1 else 's'} of "
                f"{description} abnormally; the run judged each like any other"
            )

    with _first_interrupt_stops() as (stop, on_stage):
        report = run_smooth(options, show, stop=stop, on_stage=on_stage)
    if not report.changes:
        logger.info(
            "Stopped before anything changed: nothing committed"
            if report.termination is Termination.STOPPED
            else "Nothing to do: the optimizer leaves the selection as it is"
        )
    elif options.dry_run:
        logger.info("Dry run: nothing committed")
    return report


def unhop() -> None:
    """Remove the detours selected in KiCad, or every one on the board when
    nothing is selected, and print the outcome."""
    report = run_unhop()
    for line in removed_detours(report):
        logger.info(line)
    reasons = "" if report.removed or not report.left else f" ({UNHOP_REASONS})"
    print(unhop_headline(report) + reasons)


def format_outcome(report: OptimizerReport) -> str:
    """How the optimizer ended, after how many iterations and seconds, with
    the rejected edge moves it counted."""
    rejected = (
        sum(c.rejected_edges for c in report.chains)
        + sum(v.rejected_edges for v in report.vias)
        + sum(p.rejected_edges for p in report.pairs)
    )
    return (
        f"Optimizer: {report.termination.value} after {report.iterations} "
        f"iterations in {report.elapsed:.1f} s, {rejected} rejected edge moves"
    )


def report_warnings(report: OptimizerReport, max_iterations: int) -> list[str]:
    """The iteration cap, `max_iterations` per spacing level, or the time
    limit, both of which end a run only at the final spacing, one line
    each; a stop, only when it came before the final spacing, since the
    user asked for it."""
    warnings: list[str] = []
    if report.termination is Termination.ITERATION_CAP:
        warnings.append(
            "The optimizer stopped at the final spacing without converging, "
            f"at its cap of {max_iterations} outer iterations per spacing "
            "level; using the best result found"
        )
    if report.termination is Termination.TIME_LIMIT:
        warnings.append(
            "The optimizer stopped at its time limit without converging; "
            "using the best result found"
        )
    if report.termination is Termination.STOPPED and report.before_final_spacing:
        warnings.append(
            "Stopped before reaching the final spacing; using the best result found"
        )
    return warnings


def _checked(text: str, problem: Callable[[float], str | None]) -> float:
    value = float(text)
    found = problem(value)
    if found is not None:
        raise argparse.ArgumentTypeError(f"{found}, got {text}")
    return value


def _non_negative(text: str) -> float:
    return _checked(text, non_negative_problem)


def _positive(text: str) -> float:
    return _checked(text, positive_problem)


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {text}")
    return value


class _Schedule(argparse.Action):
    """Takes --spacing's values, each already positive and finite, as a
    tuple once `schedule_problem` finds nothing wrong with them."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[object] | None,
        option_string: str | None = None,
    ) -> None:
        spacings = tuple(cast(Sequence[float], values))
        problem = schedule_problem(spacings, " ")
        if problem is not None:
            raise argparse.ArgumentError(self, problem)
        setattr(namespace, self.dest, spacings)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="kibends",
        description="Smooth KiCad tracks, or remove layer-change detours, "
        "through the IPC API.",
    )
    _add_version(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)
    smooth_parser = subparsers.add_parser(
        "smooth",
        help="Smooth the track chains selected in the PCB editor",
        description="Replace each selected chain of tracks with a short, smooth "
        "path of straight tracks that keeps clearance to other copper and to "
        "the other selected chains. The result minimises length + "
        "repulsion from nearby copper. The board's settings file, "
        f"<board>{SUFFIX} beside its project file, which the panel writes, "
        "gives the defaults of the options it sets; kibends smooth never "
        "writes it.",
    )
    smooth_parser.add_argument(
        "--repulsion",
        type=_non_negative,
        metavar="WEIGHT",
        help="Weight of keeping away from other nets' copper, relative to "
        "length: copper rests with a margin beyond its clearance, which more "
        f"repulsion widens; 0 disables it (default: {_FROM_FILE}"
        f"{DEFAULT_REPULSION:g})",
    )
    smooth_parser.add_argument(
        "--range",
        type=_positive,
        metavar="MM",
        help="Distance beyond the required clearance at which repulsion fades "
        f"to zero, and so the widest margin it keeps (default: {_FROM_FILE}"
        f"{DEFAULT_RANGE:g})",
    )
    smooth_parser.add_argument(
        "--attraction",
        type=_non_negative,
        metavar="WEIGHT",
        help="Weight of the pull between ground vias and other vias, and between "
        "vias and plated through-hole pads, so that signal vias keep their "
        "return vias near. While it is above 0, vias of one net that is a ground "
        "net or has a copper zone also repel each other and that net's pads, "
        "with --repulsion and --range. "
        f"0 turns off both (default: {_FROM_FILE}{DEFAULT_ATTRACTION:g})",
    )
    smooth_parser.add_argument(
        "--attraction-range",
        type=_positive,
        metavar="MM",
        help="Distance at which that pull fades to zero: centre to centre "
        "between vias, from a pad's hole wall to a via's centre "
        f"(default: {_FROM_FILE}{DEFAULT_ATTRACTION_RANGE:g})",
    )
    smooth_parser.add_argument(
        CLEARANCE_FLAGS["edge"],
        type=_non_negative,
        metavar="MM",
        help="Clearance to the board edge (default: the minimum copper to edge "
        "clearance in the project's Board Setup, as last saved, else "
        f"{EDGE_CLEARANCE:g})",
    )
    smooth_parser.add_argument(
        CLEARANCE_FLAGS["hole"],
        type=_non_negative,
        metavar="MM",
        help="Clearance to drilled holes (default: the minimum hole clearance "
        "in the project's Board Setup, as last saved, else "
        f"{HOLE_CLEARANCE:g})",
    )
    smooth_parser.add_argument(
        CLEARANCE_FLAGS["hole_to_hole"],
        type=_non_negative,
        metavar="MM",
        help="Clearance between a moving via's or footprint's hole and other "
        "holes (default: "
        "the minimum hole to hole in the project's Board Setup, as last saved, "
        f"else {HOLE_TO_HOLE:g})",
    )
    smooth_parser.add_argument(
        "--chord-tolerance",
        type=_positive,
        default=DEFAULT_CHORD_TOLERANCE,
        metavar="MM",
        help="How far the committed tracks may depart from the optimised curve; "
        "larger values give fewer, longer tracks "
        f"(default: {DEFAULT_CHORD_TOLERANCE:g})",
    )
    smooth_parser.add_argument(
        "--spacing",
        nargs="+",
        type=_positive,
        action=_Schedule,
        metavar="MM",
        help="Distances between a chain's vertices that the run optimizes at, "
        "coarsest first, each handing over to the next as the tracks "
        "settle, --time-limit runs out or --max-iterations is reached; the "
        "last, at most "
        f"{MAX_SPACING:g}, is the final spacing, and one value runs at it alone "
        f"(default: {_FROM_FILE}{listed(DEFAULT_SCHEDULE, ' ')})",
    )
    smooth_parser.add_argument(
        "--settled-change",
        type=_positive,
        metavar="MM",
        help="A problem, the chains of one layer or of the layers moving vias "
        "tie together, settles when its burst moves no chain and no via by "
        "this much (default: half --chord-tolerance)",
    )
    smooth_parser.add_argument(
        "--stall-tolerance",
        type=_positive,
        default=DEFAULT_SETTINGS.stall_tolerance,
        metavar="MM",
        help="A problem also settles when, over --stall-window of its bursts, "
        "its energy, in mm of track length, improves by less than this for "
        "each unit of its moving chains' and vias' summed weight, and its "
        "tracks' summed length, each times its weight, by less than this; "
        "each weight is its width over the narrowest selected track's, or 1 "
        "with equal weight "
        f"(default: {DEFAULT_SETTINGS.stall_tolerance:g})",
    )
    smooth_parser.add_argument(
        "--stall-window",
        type=_positive_int,
        default=DEFAULT_SETTINGS.stall_window,
        metavar="N",
        help=f"Bursts of a problem the stall check looks back over "
        f"(default: {DEFAULT_SETTINGS.stall_window})",
    )
    smooth_parser.add_argument(
        "--max-iterations",
        type=_positive_int,
        metavar="N",
        help="Outer iterations each spacing level may take, each one burst "
        "unless the tracks have settled; a coarse level that reaches it hands "
        "over to the next, and at the final spacing the optimizer stops with "
        "the best result found "
        f"(default: {_FROM_FILE}{DEFAULT_SETTINGS.max_iterations})",
    )
    smooth_parser.add_argument(
        "--burst-iterations",
        type=_positive_int,
        default=DEFAULT_SETTINGS.burst_maxiter,
        metavar="N",
        help="L-BFGS iterations per burst, which moves every chain and via "
        "of a problem at once; fewer are faster but may leave a different "
        f"result (default: {DEFAULT_SETTINGS.burst_maxiter})",
    )
    smooth_parser.add_argument(
        "--lbfgs-ftol",
        type=_positive,
        default=DEFAULT_SETTINGS.lbfgs_ftol,
        metavar="TOL",
        help="L-BFGS ends a burst early when the energy's relative reduction "
        f"falls below this (default: {DEFAULT_SETTINGS.lbfgs_ftol:g})",
    )
    smooth_parser.add_argument(
        "--lbfgs-gtol",
        type=_positive,
        default=DEFAULT_SETTINGS.lbfgs_gtol,
        metavar="TOL",
        help="L-BFGS ends a burst early when the largest gradient component "
        f"falls below this (default: {DEFAULT_SETTINGS.lbfgs_gtol:g})",
    )
    smooth_parser.add_argument(
        "--time-limit",
        type=_positive,
        metavar="SECONDS",
        help="How long each spacing may optimize, past which the first burst "
        "at a spacing the run was handed to still takes one L-BFGS step: "
        "when the time is up at a coarse spacing, the run goes on at the next "
        "and the time starts again, and at the final spacing optimizing stops "
        "and goes on with the best result found so far; so "
        "it takes the time at most once per spacing, besides its overrun "
        f"(default: {_FROM_FILE}no limit)",
    )
    smooth_parser.add_argument(
        "--equal-weight",
        action=argparse.BooleanOptionalAction,
        help="Give every selected track the same weight. Otherwise each "
        "track's energy is weighed by its width, so that where a wide track "
        "and a thin one compete for room, the thin one gives way; use this "
        "where widths do not follow current, such as wide ground returns or "
        "impedance-set widths (default: the board's settings file, where "
        "weight_by_width = false gives equal weight, else off)",
    )
    smooth_parser.add_argument(
        "--all",
        action="store_true",
        help="Smooth every track and via on the board, whatever is selected, "
        "shown or filtered in KiCad; group members stay as drawn",
    )
    smooth_parser.add_argument(
        "--dry-run",
        "-n",
        action="store_true",
        help="Optimize without changing the board",
    )
    smooth_parser.add_argument(
        "--plot",
        type=Path,
        metavar="FILE",
        help="Draw each original and smoothed chain over the area it must "
        "avoid, one subplot per chain; the format follows the extension "
        "(needs the `plot` extra)",
    )
    smooth_parser.add_argument(
        "--allow-via-in-pad",
        action=argparse.BooleanOptionalAction,
        help="Let a moving via settle inside a pad of its own net. KiCad's DRC "
        "does not check via-in-pad; without this option a moving via never "
        f"overlaps a pad (default: {_FROM_FILE}off)",
    )
    smooth_parser.add_argument(
        "--add-free-vias",
        action=argparse.BooleanOptionalAction,
        help="Also move the free vias within --attraction-range of a selected "
        "via or a selected track's copper: those no track touches and no "
        "copper but a zone of their net reaches, which are not locked, in a "
        "group or on a diff pair. Ignored with --attraction 0 and with --all "
        f"(default: {_FROM_FILE}off)",
    )
    smooth_parser.add_argument(
        "--ground-nets",
        nargs="+",
        metavar="NET",
        help="The ground nets, whose vias and plated through-hole pads are "
        "returns for the other nets' vias; by default the board's settings "
        "file's, else the nets with copper zones on at least two inner layers, "
        "else GND if it has copper. Ignored with --attraction 0",
    )
    smooth_parser.add_argument(
        "--ignore-settings",
        action="store_true",
        help="Do not read the board's settings file: the options it would set "
        "take their built-in defaults",
    )
    smooth_parser.add_argument(
        "--move-footprints",
        action=argparse.BooleanOptionalAction,
        help="Experimental: also move each selected footprint, or with --all "
        "every footprint, as a rigid body, carrying the tracks on its pads, "
        "its rotation a multiple of 0.1°, keeping its courtyard apart from "
        "every other footprint's on its side and its pads the clearance from "
        "every other footprint's, whatever their nets; one whose courtyard "
        f"starts overlapping another's stays (default: {_FROM_FILE}off)",
    )
    smooth_parser.add_argument(
        "--rotate-footprints",
        action=argparse.BooleanOptionalAction,
        help="Experimental: with --move-footprints, let the footprints rotate "
        "as they move; with --no-rotate-footprints they only translate, as a "
        "footprint whose Kibends.Rotate field is false does either way "
        f"(default: {_FROM_FILE}on)",
    )
    _add_verbose(smooth_parser)
    unhop_parser = subparsers.add_parser(
        "unhop",
        help="Remove layer-change detours from the selection, or from the whole "
        "board when nothing is selected",
        description="Move each track that hops to the other outer layer and "
        "straight back onto the layer it left, as drawn, and delete its vias, "
        "but one other copper of its net needs, where the moved copper keeps "
        "clearance there. In a selection, select "
        "both vias and every track of the hop. Refill the zones afterwards.",
    )
    _add_verbose(unhop_parser)
    return parser.parse_args(argv)


def _add_version(parser: argparse.ArgumentParser) -> None:
    """`--version`, printing `kibends X.Y.Z`: the plugin's launcher parses
    that line to check the installed version."""
    parser.add_argument(
        "--version",
        action="version",
        version=f"kibends {importlib.metadata.version('kibends')}",
    )


def _add_verbose(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help=f"Log at {VERBOSE_LOG_LEVEL}, overriding the level "
        f"{LOG_LEVEL_VARIABLE} sets",
    )


def parse_panel_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="kibends-panel",
        description="Open a small window that runs kibends smooth on the PCB "
        "editor's selection, or on the whole board when nothing is selected, "
        "shows its progress and can stop it, keeping the result so far. Needs "
        "the gui extra.",
    )
    _add_version(parser)
    _add_verbose(parser)
    return parser.parse_args(argv)


_DEFAULTS = SmoothValues()
_NO_FILE = FileSettings()


@dataclass(frozen=True)
class _Merged:
    """A run's values, from its flags over the board's settings file over the
    built-in defaults."""

    values: SmoothValues
    sources: tuple[str, ...]
    """Each value the file may set, with where it came from, in the file's
    key order, as the log names them."""


def smooth_options(
    args: argparse.Namespace, file: FileSettings = _NO_FILE
) -> SmoothOptions:
    return present.smooth_options(_merged(args, file).values)


def _merged(args: argparse.Namespace, file: FileSettings) -> _Merged:
    """The values of the run `args` ask for, each flag not given taking
    `file`'s value, else the built-in default."""
    sources: list[str] = []

    def pick[T](
        label: str,
        given: T | None,
        filed: T | None,
        default: T,
        shown: Callable[[T], str],
    ) -> T:
        if given is not None:
            value, source = given, "as given"
        elif filed is not None:
            value, source = filed, "from the file"
        else:
            value, source = default, "by default"
        sources.append(f"{label} {shown(value)} {source}")
        return value

    given_nets: list[str] | None = args.ground_nets
    equal_weight: bool | None = args.equal_weight
    values = SmoothValues(
        ground_nets=pick(
            "ground nets",
            None if given_nets is None else tuple(given_nets),
            file.ground_nets,
            _DEFAULTS.ground_nets,
            _nets,
        ),
        time_limit=pick(
            "time limit", args.time_limit, file.time_limit, None, _time_limit
        ),
        max_iterations=pick(
            "max iterations",
            args.max_iterations,
            file.max_iterations,
            _DEFAULTS.max_iterations,
            str,
        ),
        weight_by_width=pick(
            "weight by width",
            None if equal_weight is None else not equal_weight,
            file.weight_by_width,
            _DEFAULTS.weight_by_width,
            _switch,
        ),
        add_free_vias=pick(
            "add free vias",
            args.add_free_vias,
            file.add_free_vias,
            _DEFAULTS.add_free_vias,
            _switch,
        ),
        allow_via_in_pad=pick(
            "allow via in pad",
            args.allow_via_in_pad,
            file.allow_via_in_pad,
            _DEFAULTS.allow_via_in_pad,
            _switch,
        ),
        move_footprints=pick(
            "move footprints",
            args.move_footprints,
            file.move_footprints,
            _DEFAULTS.move_footprints,
            _switch,
        ),
        rotate_footprints=pick(
            "rotate footprints",
            args.rotate_footprints,
            file.rotate_footprints,
            _DEFAULTS.rotate_footprints,
            _switch,
        ),
        repulsion=pick(
            "repulsion", args.repulsion, file.repulsion, _DEFAULTS.repulsion, _number
        ),
        falloff_range=pick(
            "range", args.range, file.falloff_range, _DEFAULTS.falloff_range, _number
        ),
        attraction=pick(
            "attraction",
            args.attraction,
            file.attraction,
            _DEFAULTS.attraction,
            _number,
        ),
        attraction_range=pick(
            "attraction range",
            args.attraction_range,
            file.attraction_range,
            _DEFAULTS.attraction_range,
            _number,
        ),
        spacing=pick(
            "spacing", args.spacing, file.spacing, _DEFAULTS.spacing, _spacings
        ),
        edge_clearance=args.edge_clearance,
        hole_clearance=args.hole_clearance,
        hole_to_hole=args.hole_to_hole,
        override_names=CLEARANCE_FLAGS,
        chord_tolerance=args.chord_tolerance,
        settled_change=args.settled_change,
        stall_tolerance=args.stall_tolerance,
        stall_window=args.stall_window,
        burst_iterations=args.burst_iterations,
        lbfgs_ftol=args.lbfgs_ftol,
        lbfgs_gtol=args.lbfgs_gtol,
        scope=ScopeOption.BOARD if args.all else ScopeOption.SELECTION,
        dry_run=args.dry_run,
        plot=args.plot,
    )
    return _Merged(values, tuple(sources))


def _nets(nets: tuple[str, ...]) -> str:
    return " ".join(nets) if nets else "detected"


def _time_limit(seconds: float | None) -> str:
    return "none" if seconds is None else f"{seconds:g} s"


def _switch(on: bool) -> str:
    return "on" if on else "off"


def _number(value: float) -> str:
    return f"{value:g}"


def _spacings(spacings: tuple[float, ...]) -> str:
    return listed(spacings, " ")


@dataclass(frozen=True)
class _BoardSettings:
    """The board's settings file as read before the run."""

    path: Path | None
    """None for a board with no project."""
    values: FileSettings | None
    """None when there is no file."""


def _board_settings() -> _BoardSettings:
    """The settings file of the board open in KiCad, through a connection
    of its own, its values checked as the flags' are; `SettingsError` for a
    file the run cannot use."""
    board = open_board(
        kipy.KiCad(client_name=client_name(), timeout_ms=KICAD_TIMEOUT_MS)
    )
    path = settings_path(board.name, board.get_project().path)
    if path is None:
        logger.debug("The board has no project: no settings file to read")
        return _BoardSettings(None, None)
    match read_settings(path):
        case None:
            logger.debug(f"No settings file {path.name}")
            return _BoardSettings(path, None)
        case Unreadable(line=line, reason=reason):
            raise SettingsError(path, reason, line=line)
        case Loaded(values=values, ignored=ignored):
            for warning in ignored.values():
                logger.warning(warning)
            _check_file(path, values)
            return _BoardSettings(path, values)


def _check_file(path: Path, file: FileSettings) -> None:
    """Raise `SettingsError` for the first value of `file`, the file at
    `path`'s, that the flags' checks would refuse, in the file's key
    order."""

    def check(
        key: str, value: float | None, problem: Callable[[float], str | None]
    ) -> None:
        found = None if value is None else problem(value)
        if found is not None:
            raise SettingsError(path, found, key=key)

    check("time_limit", file.time_limit, positive_problem)
    if file.max_iterations is not None and file.max_iterations <= 0:
        raise SettingsError(path, "must be positive", key="max_iterations")
    check("repulsion", file.repulsion, non_negative_problem)
    check("range", file.falloff_range, positive_problem)
    check("attraction", file.attraction, non_negative_problem)
    check("attraction_range", file.attraction_range, positive_problem)
    if file.spacing is not None:
        if not file.spacing:
            raise SettingsError(path, "needs a value", key="spacing")
        for spacing in file.spacing:
            check("spacing", spacing, positive_problem)
        found = schedule_problem(file.spacing, ", ")
        if found is not None:
            raise SettingsError(path, found, key="spacing")


def _log_settings(
    board: _BoardSettings | None, args: argparse.Namespace, run: _Merged
) -> None:
    """Where each value came from, at info when the run read a file, which
    the line names, else at debug; and each switch the file turns from its
    default that no flag gave, with the flag that turns it back."""
    sources = ", ".join(run.sources)
    if board is None or board.path is None or board.values is None:
        if board is None:
            logger.debug("Ignoring the board's settings file")
        logger.debug(f"Settings: {sources}")
        return
    name = board.path.name
    file = board.values
    logger.info(f"Read the settings file {name}: {sources}")
    for label, filed, given, default, option in (
        (
            "add free vias",
            file.add_free_vias,
            args.add_free_vias,
            _DEFAULTS.add_free_vias,
            "add-free-vias",
        ),
        (
            "allow via in pad",
            file.allow_via_in_pad,
            args.allow_via_in_pad,
            _DEFAULTS.allow_via_in_pad,
            "allow-via-in-pad",
        ),
        (
            "move footprints",
            file.move_footprints,
            args.move_footprints,
            _DEFAULTS.move_footprints,
            "move-footprints",
        ),
        (
            "rotate footprints",
            file.rotate_footprints,
            args.rotate_footprints,
            _DEFAULTS.rotate_footprints,
            "rotate-footprints",
        ),
    ):
        if given is None and filed is not None and filed != default:
            flag = f"--{option}" if default else f"--no-{option}"
            logger.info(
                f"{name} turns {_switch(filed)} {label}; {flag} turns it "
                f"{_switch(default)}"
            )


def _check_still_matches(path: Path | None, used: SmoothValues) -> None:
    """Warn when the settings file at `path` sets a value other than the
    one the run used, an absent time limit counting as none."""
    if path is None:
        return
    loaded = read_settings(path)
    if loaded is None:
        return
    if isinstance(loaded, Unreadable):
        where = "" if loaded.line is None else f", line {loaded.line}"
        logger.warning(
            f"Cannot read {path.name}{where} to compare it with this run: "
            f"{loaded.reason}"
        )
        return
    file = loaded.values
    found: list[str] = []

    def differs[T](
        label: str, filed: T | None, value: T, shown: Callable[[T], str]
    ) -> None:
        if filed is not None and filed != value:
            found.append(f"{label} {shown(value)} where the file has {shown(filed)}")

    differs("ground nets", file.ground_nets, used.ground_nets, _nets)
    if "time_limit" not in loaded.ignored and file.time_limit != used.time_limit:
        found.append(
            f"time limit {_time_limit(used.time_limit)} where the file has "
            f"{_time_limit(file.time_limit)}"
        )
    differs("max iterations", file.max_iterations, used.max_iterations, str)
    differs("weight by width", file.weight_by_width, used.weight_by_width, _switch)
    differs("add free vias", file.add_free_vias, used.add_free_vias, _switch)
    differs("allow via in pad", file.allow_via_in_pad, used.allow_via_in_pad, _switch)
    differs("move footprints", file.move_footprints, used.move_footprints, _switch)
    differs(
        "rotate footprints", file.rotate_footprints, used.rotate_footprints, _switch
    )
    differs("repulsion", file.repulsion, used.repulsion, _number)
    differs("range", file.falloff_range, used.falloff_range, _number)
    differs("attraction", file.attraction, used.attraction, _number)
    differs("attraction range", file.attraction_range, used.attraction_range, _number)
    differs("spacing", file.spacing, used.spacing, _spacings)
    if found:
        logger.warning(
            f"{path.name} no longer matches the board: this run used {', '.join(found)}"
        )


def _named(path: Path | None) -> str:
    return "none" if path is None else path.name


def execute_smooth(args: argparse.Namespace) -> None:
    """Run `smooth` with the values `_merged` gives over the board's
    settings file, read through a connection of its own unless
    `--ignore-settings`; after a commit, warn if the file no longer matches
    what the run used."""
    free_vias = "--add-free-vias"
    with _logged_run("smooth", lambda error: error_message(error, free_vias)):
        board = None if args.ignore_settings else _board_settings()
        file = _NO_FILE if board is None or board.values is None else board.values
        if board is not None and args.add_free_vias is None and file.add_free_vias:
            free_vias = f"{_named(board.path)}'s add_free_vias"
        run = _merged(args, file)
        _log_settings(board, args, run)
        report = smooth(present.smooth_options(run.values))
        if board is not None and board.path != report.settings_path:
            logger.warning(
                "The board's settings file was not the one applied: KiCad "
                "switched boards between the two reads (applied "
                f"{_named(board.path)}, the board's is "
                f"{_named(report.settings_path)})"
            )
        if report.committed:
            _check_still_matches(report.settings_path, run.values)


def execute_unhop() -> None:
    with _logged_run("unhop", unhop_error_message):
        unhop()


def panel_main(argv: Sequence[str] | None = None) -> None:
    """The `kibends-panel` command."""
    args = parse_panel_args(argv)
    configure_logging(verbose=args.verbose)
    try:
        from kibends.panel.window import main as open_panel
    except ModuleNotFoundError as e:
        if (e.name or "").partition(".")[0] != "PySide6":
            _fail(f"The panel could not start: {e}")
        _fail(f"{GUI_EXTRA_MESSAGE} ({e})", GUI_EXTRA_EXIT)
    except ImportError as e:
        # PySide6 is there but cannot load, such as a missing system library;
        # reinstalling the extra would not help.
        _fail(f"The panel could not start: {e}")
    open_panel()


def log_level(*, verbose: bool) -> str:
    """DEBUG when verbose, else the level in LOGURU_LEVEL, else INFO."""
    if verbose:
        return VERBOSE_LOG_LEVEL
    return os.environ.get(LOG_LEVEL_VARIABLE, DEFAULT_LOG_LEVEL)


def configure_logging(*, verbose: bool) -> None:
    """Log to stderr at `log_level`.

    Loguru's own default sink logs at DEBUG.
    """
    logger.remove()
    logger.add(sys.stderr, level=log_level(verbose=verbose))


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)
    match args.command:
        case "smooth":
            execute_smooth(args)
        case "unhop":
            execute_unhop()
        case _:
            assert_never(args.command)
