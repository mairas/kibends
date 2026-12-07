"""The `kibends` command line.

`smooth` prints the optimizer's outcome line, logs its warnings (an
iteration cap or time limit) and, at debug, the abnormal bursts, all from
`run_smooth`'s `on_optimized` callback. The per-chain, per-pair and
per-via figures stay in the reports and are not printed. The first
Ctrl-C while reading, building the obstacles or optimizing is the run's
`stop`, so the run commits the best
result so far; a second, or one from simplifying on, raises
`KeyboardInterrupt`, which ends the run with nothing committed, or, during
the push, as one that may have landed. Every IPC failure ends the
run with one log line (`_exit_on_failure`), except a copper-text render
KiCad refuses for another reason, which only warns, and the selection
after the push (`commit._select`), logged at debug since the commit has
landed.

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
from pathlib import Path
from types import FrameType
from typing import NoReturn, assert_never, cast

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
    is_guidance,
    non_negative_problem,
    positive_problem,
    removed_detours,
    schedule_problem,
    unhop_error_message,
    unhop_headline,
)
from kibends.results import Termination
from kibends.run import (
    STOPPABLE_STAGES,
    OptimizerReport,
    ScopeOption,
    SmoothOptions,
    Stage,
    run_smooth,
)
from kibends.run_log import RUN_LOG_MESSAGE, run_log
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


def smooth(options: SmoothOptions) -> None:
    """Smooth the chains selected in KiCad, print the optimizer's outcome
    and, unless dry-running, commit them. The first Ctrl-C while reading,
    building the obstacles or optimizing stops the run, which commits the
    best result so far (`_first_interrupt_stops`)."""

    def show(optimized: OptimizerReport) -> None:
        print(format_outcome(optimized))
        for warning in report_warnings(optimized, options.settings.max_iterations):
            logger.warning(warning)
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
        "repulsion from nearby copper.",
    )
    smooth_parser.add_argument(
        "--repulsion",
        type=_non_negative,
        default=DEFAULT_REPULSION,
        metavar="WEIGHT",
        help="Weight of keeping away from other copper, relative to length; "
        f"0 disables it (default: {DEFAULT_REPULSION:g})",
    )
    smooth_parser.add_argument(
        "--range",
        type=_positive,
        default=DEFAULT_RANGE,
        metavar="MM",
        help="Distance beyond the required clearance at which repulsion fades "
        f"to zero (default: {DEFAULT_RANGE:g})",
    )
    smooth_parser.add_argument(
        "--attraction",
        type=_non_negative,
        default=DEFAULT_ATTRACTION,
        metavar="WEIGHT",
        help="Weight of the pull between ground vias and other vias, and between "
        "vias and plated through-hole pads, so that signal vias keep their "
        "return vias near. While it is above 0, vias of one net that is a ground "
        "net or has a copper zone also repel each other and that net's pads, "
        "with --repulsion and --range. "
        f"0 turns off both (default: {DEFAULT_ATTRACTION:g})",
    )
    smooth_parser.add_argument(
        "--attraction-range",
        type=_positive,
        default=DEFAULT_ATTRACTION_RANGE,
        metavar="MM",
        help="Distance at which that pull fades to zero: centre to centre "
        "between vias, from a pad's hole wall to a via's centre "
        f"(default: {DEFAULT_ATTRACTION_RANGE:g})",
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
        help="Clearance between a moving via's hole and other holes (default: "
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
        default=DEFAULT_SCHEDULE,
        metavar="MM",
        help="Distances between a chain's vertices that the run optimizes at, "
        "coarsest first, each handing over to the next as the tracks "
        "settle, --time-limit runs out or --max-iterations is reached; the "
        "last, at most "
        f"{MAX_SPACING:g}, is the final spacing, and one value runs at it alone "
        f"(default: {' '.join(f'{s:g}' for s in DEFAULT_SCHEDULE)})",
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
        "with --equal-weight "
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
        default=DEFAULT_SETTINGS.max_iterations,
        metavar="N",
        help="Outer iterations each spacing level may take, each one burst "
        "unless the tracks have settled; a coarse level that reaches it hands "
        "over to the next, and at the final spacing the optimizer stops with "
        "the best result found "
        f"(default: {DEFAULT_SETTINGS.max_iterations})",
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
        "(default: no limit)",
    )
    smooth_parser.add_argument(
        "--equal-weight",
        action="store_true",
        help="Give every selected track the same weight. By default each "
        "track's energy is weighed by its width, so that where a wide track "
        "and a thin one compete for room, the thin one gives way; use this "
        "where widths do not follow current, such as wide ground returns or "
        "impedance-set widths",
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
        action="store_true",
        help="Let a moving via settle inside a pad of its own net. KiCad's DRC "
        "does not check via-in-pad; without this option a moving via never "
        "overlaps a pad",
    )
    smooth_parser.add_argument(
        "--add-free-vias",
        action="store_true",
        help="Also move the free vias within --attraction-range of a selected "
        "via or a selected track's copper: those no track touches and no "
        "copper but a zone of their net reaches, which are not locked, in a "
        "group or on a diff pair. Ignored with --attraction 0 and with --all",
    )
    smooth_parser.add_argument(
        "--ground-nets",
        nargs="+",
        default=(),
        metavar="NET",
        help="The ground nets, whose vias and plated through-hole pads are "
        "returns for the other nets' vias; by default the nets with copper "
        "zones on at least two inner layers, else GND if it has copper. "
        "Ignored with --attraction 0",
    )
    _add_verbose(smooth_parser)
    unhop_parser = subparsers.add_parser(
        "unhop",
        help="Remove layer-change detours from the selection, or from the whole "
        "board when nothing is selected",
        description="Move each track that hops to the other outer layer and "
        "straight back onto the layer it left, as drawn, and delete both vias, "
        "where the moved copper keeps clearance there. In a selection, select "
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


def smooth_options(args: argparse.Namespace) -> SmoothOptions:
    return present.smooth_options(
        SmoothValues(
            repulsion=args.repulsion,
            falloff_range=args.range,
            attraction=args.attraction,
            attraction_range=args.attraction_range,
            edge_clearance=args.edge_clearance,
            hole_clearance=args.hole_clearance,
            hole_to_hole=args.hole_to_hole,
            override_names=CLEARANCE_FLAGS,
            chord_tolerance=args.chord_tolerance,
            spacing=args.spacing,
            settled_change=args.settled_change,
            stall_tolerance=args.stall_tolerance,
            stall_window=args.stall_window,
            max_iterations=args.max_iterations,
            burst_iterations=args.burst_iterations,
            lbfgs_ftol=args.lbfgs_ftol,
            lbfgs_gtol=args.lbfgs_gtol,
            time_limit=args.time_limit,
            weight_by_width=not args.equal_weight,
            scope=ScopeOption.BOARD if args.all else ScopeOption.SELECTION,
            dry_run=args.dry_run,
            plot=args.plot,
            allow_via_in_pad=args.allow_via_in_pad,
            add_free_vias=args.add_free_vias,
            ground_nets=tuple(args.ground_nets),
        )
    )


def execute_smooth(args: argparse.Namespace) -> None:
    options = smooth_options(args)
    with _logged_run("smooth"):
        smooth(options)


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
