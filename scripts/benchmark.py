"""Measure the optimizer: wall and CPU time, the seconds of setup and those
after it outside L-BFGS, outer iterations, bursts, energy evaluations, the
times a layer's neighbour list found its pairs (`seen.NeighbourList`), the
bursts L-BFGS ended abnormally, the line searches that failed and the
trials the bursts' checks rejected, all from the Rust statistics
(`kibends._core.statistics`), and
the farthest move in one burst on stitched ground planes, on such a plane
beside a proto area of pads, on the synthetic
scenarios and on buses of parallel tracks, how a lone track settles in one
problem with a cluster of others, and where return vias settle. Besides
the time table, the scenarios and buses print a table of the gaps past
clearance along their moving tracks (`track_gaps`), the planes and crossed
grids one of their stitching vias' spacing, and the return sweep one of
where return vias rest.

Usage: ./run bench [--tree TREE]
                   [--only grid|proto|crossed|scenarios|bus|return|joint|rest|body]
                   [--case TEXT] [--plot DIR]
                   [-- SMOOTH_ARGS]

`--case` runs only the planes, proto, grids, buses, joint, return sweep
and body cases whose names contain TEXT. `--plot` saves each joint case's per-chain
length against outer iteration as a PNG in DIR.
Arguments after `--` go to `kibends smooth` for the runs through a fake
KiCad and give the crossed grids' and the body cases' energy parameters
and optimizer settings and the buses' and joint cases' optimizer settings,
a `--time-limit` among
them overriding TIME_LIMIT, so a run can be measured at other settings:
`-- --spacing 0.1`, for one, runs those without coarse levels. The time
limit counts again at each spacing a problem reaches, so a run at the
default spacings may optimize for up to three times it. The
scenarios, return vias and the return sweep take none and run at the
library defaults, coarse levels included. Each row of a time table is one
run; the gap and spacing tables after it give those runs' results.

`--tree` gives TREE the same arguments, so `--spacing` there needs a
`kibends smooth` that takes it. To compare one spacing here with a checkout
from before coarse levels, run `./run bench -- --spacing 0.1` here and
`./run bench` in that checkout, and compare their tables. A checkout from
before the time limit counted at each spacing takes it for the whole run,
so with coarse levels its rows and this checkout's stop at different
budgets: the limit once against the limit at each spacing. A checkout from
before the limit counted from when optimizing starts counts it from before
the optimizer's setup, so `--tree` against one compares time-limited rows
at different budgets too: there the first spacing has the setup's time
less.

`--tree` compares this checkout with TREE, another checkout such as an
older commit from `git worktree add`, on one machine. It brings TREE's
virtualenv up to date with `uv sync --frozen --all-extras`, creating it if
TREE has none and building TREE's Rust extension if it has one; runs
TREE's own `scripts/benchmark.py` with TREE's interpreter, then this
checkout's, each with the other arguments; and after both outputs prints
every table row of this checkout's, with the row of the same case from
TREE's above it where TREE has one with as many cells, so that a table
TREE lacks or whose columns differ shows this checkout's rows alone. Each
runs in its own interpreter, so TREE may be of any era, scipy's or Rust's.
With `--plot`, TREE's plots go to DIR's `before` and this checkout's to its
`after`.

Setup ends when the optimizer logs that its problems are built; in a run
through a fake KiCad it holds reading the board and building the obstacle
fields too. The seconds outside L-BFGS are the rest of the run but
L-BFGS and the energy evaluations it makes: laying the shapes out, the checks
around each burst, the guard and, through a fake KiCad, simplifying.

- grid: two-layer GND planes whose stitching vias are all selected, among
  them a 30 mm plane with 194 vias at 1.72 mm pitch, with and without three
  signal routes that change layers through a via inside it, run end to end
  through a fake KiCad as `kibends smooth --dry-run` runs, setup included,
  each stopped after TIME_LIMIT seconds at each spacing unless it
  converges first.
- proto: a GND plane as in grid, with 29 and with 130 stitching vias, all
  selected, and one route, beside a proto area of 3136 pads at 2.54 mm
  pitch that do not touch: round plated through-hole pads and square SMD
  pads, most on no net, some on GND and some on small nets, as on a board
  with a proto area; with a few vias of other nets touching their tracks
  and a 2 mm power track. Each moving via's field spans the whole board, so
  each holds every pad, and setup grows with the number of moving vias.
  Each runs end to end through a fake KiCad for one outer iteration at the
  final spacing alone, so that its row times setup.
- crossed: GND stitching grids in a GND zone that signal routes cross,
  each through the optimizer at default settings, stopped after TIME_LIMIT
  seconds at each spacing unless it converges first.
- scenarios: the cases of `tests/scenarios.py`, each through the optimizer
  at default settings (`OptimizerSettings()`, coarse levels included).
- bus: tracks of different nets side by side, each case stopped after
  TIME_LIMIT seconds at each spacing unless it ends first. Five go through
  the optimizer in free space with the scenarios' energy parameters and the
  default repulsion and range: ten Z-shaped tracks at 0.6 mm pitch, each as
  far from one neighbour as from the other; the same with each track up to
  0.03 mm off its pitch;
  262 chains of 5 mm for one outer iteration at the final spacing alone,
  to time setup and the
  work around a burst among many chains; the same, then simplified, the
  simplification timed in its note and counted in its wall time and its
  time outside L-BFGS; and the same chains all of one
  net with one of another net far from them. The last runs
  end to end
  through a fake KiCad as the planes do: ten tracks 2 mm apart between
  rows of pads at 1 mm pitch, whose distance field every energy evaluation
  queries.
- joint: a lone free track, run alone and in one problem with a cluster of
  chains pressed against each other at clearance far from it on its layer,
  so that the two cannot interact. Each burst records every chain's length
  and its shape change (`polylines.shape_change`); the table gives the lone
  track's length when the alone run settled and when the joint run did.
- return: a signal via and a ground via settling together, at default
  settings and without repulsion.
- rest: the return sweep, at `kibends smooth`'s defaults: for each of
  three via sizes and two netclass clearances, the gap past the distance
  they keep at which a signal via comes to rest with a GND via, both
  moving alone in free space, the GND via also inside a GND zone of two
  clearances, each from a near and a far start; with the GND via standing
  still across its straight route, as `return` runs the first of its
  cases; and alone beside a GND plated through-hole pad.
- body: moving footprints as rigid bodies (`optimize.BodyInput`), each
  case once through the optimizer at `kibends smooth`'s defaults, stopped
  after TIME_LIMIT seconds at each spacing unless it converges first, and
  each beside its fixed twin, the same copper static and no body: a 0603
  off its route with a track and a pad of other nets in range
  (`scenarios.part_in_route`), rotating and with its rotation held; a QFN-48,
  0.25 x 0.8 mm pads at 0.5 mm pitch around an exposed pad, drawn off the
  centre and the angle its 48 fanned-out chains pull it to; a 2x8
  through-hole header at 2.54 mm pitch, its holes' walls among its
  outlines, drawn so off its 16 fanned-out chains' pull; two 0603s, and
  PASSIVES of them, chained pad to pad along a route, drawn off it and
  rotated; and WHOLE_ROWS routes of WHOLE_COLUMNS two-pad parts with
  courtyards, chained so along each and drawn off it unrotated, run end to
  end through a fake KiCad as `kibends smooth --all --move-footprints
  --dry-run` runs, nothing selected, its twin the same run without
  `--move-footprints`. The table gives wall time from the optimizer's
  call, from the run's for the whole board, the milliseconds per energy
  evaluation that the evaluations themselves took, the rigid outlines'
  vertices among all at the end, and the outlines' share of the
  evaluations' time at each level, coarsest first: 1 less the ratio of the
  fixed twin's milliseconds per evaluation at that level to the case's,
  since the core reports no time by member. A share is rough where a level
  ran few evaluations, and it includes the cost of the chains seeing the
  pads as members instead of in their static fields. It gives too the
  edges the bursts' checks moved back (a moved-back point of a body moves
  the whole body back), the line-search trials they rejected, the median
  and last of the outer iterations' largest change, and the members of the
  problem its result came from.

The gaps are those the optimizer judges by: a point's exact distance past
the distance it keeps from copper, each track sampled at points
SAMPLE_STEP apart on its best state, from its static field, the other
members as they see each other and the moving vias.
"""

import argparse
import itertools
import math
import os
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[1]


def parse_args(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure the optimizer.")
    parser.add_argument(
        "--tree", type=Path, help="another checkout to compare this one with"
    )
    parser.add_argument(
        "--only",
        choices=(
            "grid",
            "proto",
            "crossed",
            "scenarios",
            "bus",
            "return",
            "joint",
            "rest",
            "body",
        ),
    )
    parser.add_argument("--case", default="", help="run only the cases naming this")
    parser.add_argument(
        "--plot", type=Path, help="directory for the joint cases' length plots"
    )
    parser.add_argument("smooth", nargs="*", help="arguments for kibends smooth")
    return parser.parse_args(args)


# Imported, as the baseline test imports it, it measures this tree at the
# defaults.
ARGS = parse_args(sys.argv[1:] if __name__ == "__main__" else [])

Row = tuple[str, ...]
"""A table row's cells."""
Table = tuple[Row, list[Row]]
"""A table's header and rows."""


def tree_args(plot: str) -> list[str]:
    """This run's arguments without `--tree`, plots going to `plot` under
    the `--plot` directory."""
    args: list[str] = []
    if ARGS.only is not None:
        args += ["--only", ARGS.only]
    if ARGS.case:
        args += ["--case", ARGS.case]
    if ARGS.plot is not None:
        args += ["--plot", str(ARGS.plot.resolve() / plot)]
    return [*args, "--", *ARGS.smooth]


def run_tree(tree: Path, python: Path, plot: str) -> list[str]:
    """Run `tree`'s benchmark with `python`, echoing its output; returns
    its lines."""
    command = [str(python), str(tree / "scripts" / "benchmark.py"), *tree_args(plot)]
    lines: list[str] = []
    with subprocess.Popen(
        command, cwd=tree, stdout=subprocess.PIPE, text=True
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line.rstrip("\n"))
    if process.returncode:
        sys.exit(f"{command[1]} failed with exit status {process.returncode}")
    return lines


def tables(lines: Sequence[str]) -> Iterator[Table]:
    """The markdown tables in a benchmark's output."""
    header: Row | None = None
    rows: list[Row] = []
    for line, after in itertools.zip_longest(lines, lines[1:], fillvalue=""):
        if not line.startswith("|"):
            if header is not None:
                yield header, rows
            header, rows = None, []
        elif after.startswith("|---"):
            header = cells(line)
        elif not line.startswith("|---"):
            rows.append(cells(line))
    if header is not None:
        yield header, rows


def cells(line: str) -> Row:
    return tuple(c.strip() for c in line.strip("|").split("|"))


def keyed(table: Table) -> Iterator[tuple[tuple[int, str, int], Row]]:
    """Each row of a table by the table's number of columns, which tells
    apart tables that name the same cases, its case and how many rows of
    that case came before it in the table, the scenarios' total under one
    case whatever its count."""
    header, rows = table
    seen: Counter[str] = Counter()
    for row in rows:
        case = "**all**" if row[0].startswith("**all ") else row[0]
        yield (len(header), case, seen[case]), row
        seen[case] += 1


def compare_trees(tree: Path) -> None:
    """Measure `tree` and this checkout, each in its own interpreter, and
    print their common rows side by side."""
    environment = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    python = tree / ".venv" / "bin" / "python"
    subprocess.run(
        ["uv", "sync", "--frozen", "--all-extras", "--quiet"],
        cwd=tree,
        env={**environment, "PYO3_PYTHON": str(python)},
        check=True,
    )
    before = run_tree(tree, python, "before")
    print()
    after = run_tree(ROOT, Path(sys.executable), "after")
    earlier = dict(item for table in tables(before) for item in keyed(table))
    print(f"\nBefore: {tree}\nAfter: {ROOT}")
    for header, rows in tables(after):
        print(f"\n| {header[0]} | tree | {' | '.join(header[1:])} |")
        print(f"|{'---|' * (len(header) + 1)}")
        for key, row in keyed((header, rows)):
            old = earlier.get(key)
            if old is not None and len(old) == len(row):
                print(f"| {old[0]} | before | {' | '.join(old[1:])} |")
            print(f"| {row[0]} | after | {' | '.join(row[1:])} |")


if __name__ == "__main__" and ARGS.tree is not None:
    compare_trees(ARGS.tree.resolve())
    sys.exit()

sys.path.insert(0, str(ROOT / "tests"))
# Run as a script, it measures this checkout's code. Imported by the tests,
# it uses whichever kibends they test, which may be an installed wheel.
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))

import conftest  # noqa: E402
import numpy as np  # noqa: E402
import scenarios  # noqa: E402
from conftest import (  # noqa: E402
    CommitBoard,
    FakeKiCad,
    kipy_circular_outline,
    kipy_copper_zone,
    kipy_footprint,
    kipy_pad,
    kipy_rect,
    kipy_rectangle,
    kipy_track,
    kipy_via,
)
from distance_fields import Box, FreeSpace  # noqa: E402
from kipy.board_types import ArcTrack, FootprintInstance, Pad, Track, Via  # noqa: E402
from kipy.geometry import PolygonWithHoles  # noqa: E402
from kipy.proto.board.board_types_pb2 import BoardLayer, PadType  # noqa: E402
from loguru import logger  # noqa: E402
from scenarios import (  # noqa: E402
    BodiesScenario,
    BodyBoard,
    ChainsScenario,
    PairsScenario,
    ViasScenario,
)
from shapely.geometry import LineString, Point, box  # noqa: E402

import kibends  # noqa: E402
from kibends import (  # noqa: E402
    _core,
    cli,
    snapshot,
)
from kibends import optimize as optimize_module  # noqa: E402
from kibends import run as pipeline  # noqa: E402
from kibends.bursts import (  # noqa: E402
    DEFAULT_SETTINGS,
    Burst,
    Check,
    Objective,
    OptimizerSettings,
)
from kibends.chain import NM_PER_MM, Point2  # noqa: E402
from kibends.energy import EnergyParams, FloatArray  # noqa: E402
from kibends.members import shown  # noqa: E402
from kibends.neighbours import ChainInput  # noqa: E402
from kibends.obstacles import (  # noqa: E402
    split_via_obstacles,
    via_via_inflation,
)
from kibends.optimize import (  # noqa: E402
    OptimizeResult,
    RunResult,
    optimize,
    optimize_chains,
)
from kibends.present import DEFAULT_RANGE, DEFAULT_REPULSION  # noqa: E402
from kibends.simplify import simplify_chains  # noqa: E402
from kibends.snapshot import LayerSnapshot, PadKind, ViaZone  # noqa: E402
from kibends.vias import ChainEnd, StaticPad, ViaInput  # noqa: E402

Problem = optimize_module._Problem  # pyright: ignore[reportPrivateUsage]

if __name__ == "__main__":
    assert Path(kibends.__file__).is_relative_to(ROOT), kibends.__file__


SET_UP = "Optimizer set up"
"""How the line starts that the optimizer logs once its problems are built."""


@dataclass
class Count:
    bursts: int = 0
    evaluations: int = 0
    searches: int = 0
    """How many times a layer's neighbour list found its pairs."""
    step: float = 0.0
    """The farthest any vertex or via centre moved in one burst, mm."""
    ready: float | None = None
    """When the optimizer first had its problems built, as
    `time.perf_counter` reads; None while it has not."""
    minimising: float = 0.0
    """Seconds L-BFGS ran, its energy evaluations included."""
    abnormal: int = 0
    """Bursts L-BFGS ended abnormally."""
    failed_searches: int = 0
    """Line searches that failed, whatever followed."""
    rejected: int = 0
    """Line-search trials the bursts' checks rejected."""


@contextmanager
def counted() -> Generator[Count]:
    """Count the bursts the optimizer runs and the energy evaluations in
    them, and time its setup and L-BFGS."""
    count = Count()
    real = optimize_module.run_burst
    started = _core.statistics()

    def heard(message: str) -> None:
        if count.ready is None and message.startswith(SET_UP):
            count.ready = time.perf_counter()

    def burst(
        objective: Objective,
        start: FloatArray,
        revert: Check,
        settings: OptimizerSettings,
        stop: Callable[[bool], bool] | None = None,
    ) -> Burst:
        count.bursts += 1
        checking = 0.0

        def checked(x: FloatArray) -> int:
            nonlocal checking
            began = time.perf_counter()
            crossed = revert(x)
            checking += time.perf_counter() - began
            return crossed

        began = time.perf_counter()
        result = real(objective, start, checked, settings, stop)
        count.minimising += time.perf_counter() - began - checking
        if len(start):
            moved = (result.points - start).reshape(-1, 2)
            count.step = max(count.step, float(np.linalg.norm(moved, axis=1).max()))
        return result

    setattr(optimize_module, "run_burst", burst)  # noqa: B010
    sink = logger.add(heard, level="INFO", format="{message}")
    try:
        yield count
    finally:
        logger.remove(sink)
        ended = _core.statistics()
        count.evaluations = ended.evaluations - started.evaluations
        count.searches = ended.list_searches - started.list_searches
        count.abnormal = ended.abnormal - started.abnormal
        count.failed_searches = ended.failed_searches - started.failed_searches
        count.rejected = ended.rejected - started.rejected
        setattr(optimize_module, "run_burst", real)  # noqa: B010


@dataclass(frozen=True)
class Measured:
    wall: float
    cpu: float
    setup: float
    """Seconds until the optimizer had its problems built: the whole run if
    it never had."""
    outside: float
    """Seconds after setup outside L-BFGS."""
    iterations: int
    count: Count
    note: str


def measure(name: str, work: Callable[[], tuple[int, str]]) -> Measured:
    with counted() as count:
        began, cpu = time.perf_counter(), time.process_time()
        iterations, note = work()
        ended, cpu = time.perf_counter(), time.process_time() - cpu
    wall = ended - began
    setup = (ended if count.ready is None else count.ready) - began
    outside = wall - setup - count.minimising
    measured = Measured(wall, cpu, setup, outside, iterations, count, note)
    print(
        f"| {name} | {wall:.2f} | {cpu:.2f} | {setup:.2f} | {outside:.2f} "
        f"| {iterations} | {count.bursts} | {count.evaluations} "
        f"| {count.searches} | {count.step:.2f} | {count.abnormal} "
        f"| {count.failed_searches} | {count.rejected} | {note} |",
        flush=True,
    )
    return measured


HEADER = (
    "| case | wall s | CPU s | setup s | outside L-BFGS s | iterations | bursts "
    "| evaluations | list searches | largest step mm | abnormal bursts "
    "| failed searches | rejected trials | result |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
)


@contextmanager
def built() -> Generator[list[Problem]]:
    """The problems the optimizer builds while it runs, in order: the last
    is the one whose best state is the run's result."""
    problems: list[Problem] = []
    real = cast(Callable[..., Problem], getattr(optimize_module, "_problem_of"))  # noqa: B009

    def build(*args: object, **kwargs: object) -> Problem:
        problem = real(*args, **kwargs)
        problems.append(problem)
        return problem

    setattr(optimize_module, "_problem_of", build)  # noqa: B010
    try:
        yield problems
    finally:
        setattr(optimize_module, "_problem_of", real)  # noqa: B010


SAMPLE_STEP = 0.01
"""The longest piece of a track between the points its gaps are sampled
at, mm."""
QUANTILES = (0.1, 0.5, 0.9)


@dataclass(frozen=True)
class Gaps:
    """The gaps past clearance along a run's moving tracks, as the optimizer
    takes them: each point's exact distance past the distance it keeps from
    the nearest copper of its static field, of the other members and of
    the moving vias."""

    gaps: FloatArray
    """At the points within the range of the energy's repulsion, mm."""
    weights: FloatArray
    """The length of centreline each of those points stands for, mm."""
    near: float
    """The length of centreline within the standoff, mm."""
    within: float
    """The length of centreline within the range, mm."""
    sampled: float
    """The length of centreline sampled, mm."""
    length: float
    """The tracks' length, a coupled section's as its two tracks, mm."""

    @staticmethod
    def pooled(parts: Sequence[Gaps]) -> Gaps:
        return Gaps(
            np.concatenate([p.gaps for p in parts]),
            np.concatenate([p.weights for p in parts]),
            sum(p.near for p in parts),
            sum(p.within for p in parts),
            sum(p.sampled for p in parts),
            sum(p.length for p in parts),
        )


def samples(points: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The middles of `points`' edges split evenly into pieces at most
    SAMPLE_STEP long, and each piece's length."""
    fine, _ = _core.resample(points, np.ones(len(points), dtype=bool), SAMPLE_STEP)
    pieces = np.linalg.norm(np.diff(fine, axis=0), axis=1)
    return (fine[:-1] + fine[1:]) / 2, pieces


def weighted_quantiles(
    values: FloatArray, weights: FloatArray, quantiles: Sequence[float]
) -> list[float]:
    """The `quantiles` of `values`, each value counting by its weight and
    standing at the middle of its weight's span."""
    order = np.argsort(values)
    ordered, w = values[order], weights[order]
    middles = np.cumsum(w) - w / 2
    total = float(w.sum())
    return [float(np.interp(q * total, middles, ordered)) for q in quantiles]


def track_gaps(problem: Problem) -> Gaps:
    """The gaps along the moving members of `problem` at its best state."""
    params = problem.params
    reach = params.falloff_range
    count = len(problem.members)
    polylines = [problem.state.member(k, True)[0] for k in range(count)]
    positions = np.array(
        [problem.state.via(k, True)[0] for k in range(len(problem.vias))], dtype=float
    ).reshape(-1, 2)
    free = set(problem.free)
    pieces = [
        samples(p) if k in free else (np.empty((0, 2)), np.empty(0))
        for k, p in enumerate(polylines)
    ]
    seen = problem.core.seen(polylines)
    flat = problem.core.shown_flat(polylines, positions)
    by_members = seen.distances([at for at, _ in pieces], flat, reach)
    gaps: list[FloatArray] = []
    weights: list[FloatArray] = []
    near = within = sampled = length = 0.0
    for k in sorted(free):
        at, w = pieces[k]
        static, _ = problem.bodies[k].field.signed_distance(at, reach)
        gap = np.minimum(static, by_members[k])
        close = gap < reach
        gaps.append(gap[close])
        weights.append(w[close])
        near += float(w[gap < params.standoff].sum())
        within += float(w[close].sum())
        sampled += float(w.sum())
        length += sum(
            float(np.linalg.norm(np.diff(t, axis=0), axis=1).sum())
            for _, t in shown(problem.members[k], polylines[k])
        )
    return Gaps(
        np.concatenate(gaps) if gaps else np.empty(0),
        np.concatenate(weights) if weights else np.empty(0),
        near,
        within,
        sampled,
        length,
    )


def gap_cells(gaps: Gaps | None) -> str:
    """A gap table row's cells after its case."""
    if gaps is None or not gaps.sampled:
        return "— | — | — | — | — | —"
    if len(gaps.gaps):
        quantiles = " | ".join(
            f"{q:.4f}" for q in weighted_quantiles(gaps.gaps, gaps.weights, QUANTILES)
        )
    else:
        quantiles = "— | — | —"
    return (
        f"{quantiles} | {100 * gaps.near / gaps.sampled:.1f} "
        f"| {100 * gaps.within / gaps.sampled:.1f} | {gaps.length:.4f}"
    )


GAP_HEADER = (
    "| case | gap p10 mm | gap p50 mm | gap p90 mm | within standoff % "
    "| within range % | length mm |\n|---|---|---|---|---|---|---|"
)


def gap_table(rows: Sequence[tuple[str, Gaps | None]]) -> None:
    """Each case's gaps past clearance along its moving tracks."""
    print(
        "\nGaps past clearance along the moving tracks, at points "
        f"{SAMPLE_STEP:g} mm apart within the repulsion's range; the "
        "percentiles weigh each point by its length of centreline, the shares "
        "are of the centreline's length, and the length is the tracks'.\n"
    )
    print(GAP_HEADER)
    for name, gaps in rows:
        print(f"| {name} | {gap_cells(gaps)} |", flush=True)


def measure_gaps(name: str, case: Case) -> Gaps | None:
    """`measure` the case, then the gaps along its tracks at its result,
    untimed; None if it built no problem."""
    with built() as problems:
        measure(name, case)
    return track_gaps(problems[-1]) if problems else None


def nearest(points: FloatArray) -> FloatArray:
    """Each point's distance to the nearest other point."""
    apart = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(apart, math.inf)
    return apart.min(axis=1)


SPACING_HEADER = (
    "| case | stitching vias | nearest median mm | nearest min mm "
    "| start median mm | start min mm |\n|---|---|---|---|---|---|"
)


def spacing_table(rows: Sequence[tuple[str, FloatArray, FloatArray]]) -> None:
    """Each case's stitching vias' centre distances to their nearest
    stitching via, at the result and at the start."""
    print("\nEach stitching via's centre distance to the nearest one of its net.\n")
    print(SPACING_HEADER)
    for name, end, start in rows:
        if len(end) < 2:
            print(f"| {name} | {len(end)} | — | — | — | — |")
            continue
        after, before = nearest(end), nearest(start)
        print(
            f"| {name} | {len(end)} | {float(np.median(after)):.4f} "
            f"| {float(after.min()):.4f} | {float(np.median(before)):.4f} "
            f"| {float(before.min()):.4f} |",
            flush=True,
        )


ROUTE_KEEPOUT = 0.7
"""How near a route's track no stitching via is placed, mm."""
ROUTE_ROWS = (5.3 / 30, 12.7 / 30, 20.1 / 30)
"""Where the signal routes start, as fractions of the plane's size."""
ROUTE_COLUMNS = (2.1 / 30, 15.1 / 30, 28.1 / 30)
"""Where a route starts, drops to its via and ends, as fractions of the
plane's size."""
ROUTE_DROP = 0.2
"""How far a route runs down to its via, as a fraction of the plane's size."""
FAR = -5.0
"""The height of the track selected with no signal route, mm."""
TIME_LIMIT = 8.0
"""Seconds each spacing of a plane, crossed or bus run may optimize, so
that at the three default spacings each measurement stays under 30 s,
besides the overrun of the bursts running when the limit runs out; a later
`--time-limit` overrides it."""
B_CU = BoardLayer.BL_B_Cu


@dataclass(frozen=True)
class Plane:
    """A square two-layer GND plane of `size` mm with GND stitching vias on
    a grid of `pitch` mm, `count` to a side but those on a route's copper,
    and `routes` signal routes: each along F.Cu into the plane, down to a
    via and on along B.Cu, with a corner on each side to cut. A plane
    without routes keeps the gaps three routes leave in its grid."""

    count: int
    pitch: float
    routes: int
    size: float

    def tracks(self, routes: int) -> tuple[list[Track], list[Via]]:
        tracks: list[Track] = []
        vias: list[Via] = []
        s = self.size
        rows = ROUTE_ROWS[1:2] if routes == 1 else ROUTE_ROWS[:routes]
        for k, row in enumerate(rows):
            net = f"SIG{k}"
            y, low = row * s, (row + ROUTE_DROP) * s
            start, middle, end = (c * s for c in ROUTE_COLUMNS)
            tracks += [
                kipy_track(f"{net}a", net, (start, y), (middle, y)),
                kipy_track(f"{net}b", net, (middle, y), (middle, low)),
                kipy_track(f"{net}c", net, (middle, low), (end, low), layer=B_CU),
                kipy_track(f"{net}d", net, (end, low), (end, y), layer=B_CU),
            ]
            vias.append(kipy_via(f"x{k}", net, middle, low))
        return tracks, vias

    def board(self) -> CommitBoard:
        """The plane with its stitching vias and routes all selected."""
        tracks, signal_vias = self.tracks(self.routes)
        keepout = self.tracks(self.routes or len(ROUTE_ROWS))[0]
        stitching = [
            kipy_via(f"g{i}_{j}", "GND", i * self.pitch, j * self.pitch)
            for i in range(1, self.count + 1)
            for j in range(1, self.count + 1)
            if clear_of(i * self.pitch, j * self.pitch, keepout)
        ]
        if not tracks:
            # The selection needs a track: a straight one, out of every via's reach.
            tracks = [kipy_track("far", "FAR", (0.0, FAR), (self.size, FAR))]
        outline = kipy_rect(-1, -1, self.size + 1, self.size + 1)
        return CommitBoard(
            selection=[*tracks, *stitching, *signal_vias],
            tracks=list(tracks),
            vias=[*stitching, *signal_vias],
            zones=[kipy_copper_zone("gnd", "GND", outline, [BoardLayer.BL_F_Cu, B_CU])],
        )

    def on_edge(self, via_id: str) -> bool:
        """Whether a via is a stitching via on the grid's outer row."""
        if not via_id.startswith("g"):
            return False
        return any(int(k) in (1, self.count) for k in via_id[1:].split("_"))


PLANES = {
    "194 vias at 1.72 mm, 3 routes": Plane(16, 1.72, 3, 30.0),
    "194 vias at 1.72 mm, no route": Plane(16, 1.72, 0, 30.0),
    # 13.5 mm wide, so that each route keeps clear of the via above it.
    "9x9 at 1.27 mm, 3 routes": Plane(9, 1.27, 3, 13.5),
    "6x6 at 1.27 mm, 1 route": Plane(6, 1.27, 1, 8.9),
    "7x7 at 1.5 mm, 1 route": Plane(7, 1.5, 1, 12.0),
}


def clear_of(x: float, y: float, tracks: Sequence[Track]) -> bool:
    for t in tracks:
        (x0, y0), (x1, y1) = sorted(
            (
                (t.start.x / NM_PER_MM, t.start.y / NM_PER_MM),
                (t.end.x / NM_PER_MM, t.end.y / NM_PER_MM),
            )
        )
        if x0 - ROUTE_KEEPOUT < x < x1 + ROUTE_KEEPOUT and (
            y0 - ROUTE_KEEPOUT < y < y1 + ROUTE_KEEPOUT
        ):
            return False
    return True


def connect(board: CommitBoard) -> None:
    """Point the pipeline's KiCad connection at `board`."""

    def kicad(**_: object) -> FakeKiCad:
        return FakeKiCad(board)

    setattr(pipeline.kipy, "KiCad", kicad)  # noqa: B010


def smooth_board(
    board: CommitBoard, options: pipeline.SmoothOptions
) -> pipeline.OptimizerReport:
    """Run `kibends smooth` with `options` on `board` through a fake KiCad;
    returns the optimizer's report."""
    connect(board)
    reports: list[pipeline.OptimizerReport] = []
    pipeline.run_smooth(options, reports.append)
    (report,) = reports
    return report


def stitching_starts(board: CommitBoard) -> dict[str, Point2]:
    """The board's stitching vias' centres, by id, mm."""
    return {
        v.id.value: (v.position.x / NM_PER_MM, v.position.y / NM_PER_MM)
        for v in board.vias
        if v.id.value.startswith("g")
    }


def plane_run(plane: Plane) -> tuple[Case, tuple[FloatArray, FloatArray]]:
    """The run of `plane`, and its stitching vias' centres at the end and
    at the start, (n, 2) each, the first filled as it runs."""
    board = plane.board()
    options = replace(smooth_options(), dry_run=True)
    starts = stitching_starts(board)
    start = np.array(list(starts.values()), dtype=float).reshape(-1, 2)
    end = start.copy()

    def go() -> tuple[int, str]:
        report = smooth_board(board, options)
        ends = {v.id: v.end for v in report.vias}
        end[:] = [ends.get(k, at) for k, at in starts.items()]
        moves = {v.id: math.dist(v.start, v.end) for v in report.vias}
        rows = {
            "outer row": [m for k, m in moves.items() if plane.on_edge(k)],
            "inside": [
                m
                for k, m in moves.items()
                if k.startswith("g") and not plane.on_edge(k)
            ],
            "signal vias": [m for k, m in moves.items() if not k.startswith("g")],
        }
        farthest = ", ".join(f"{max(m):.2f} {row}" for row, m in rows.items() if m)
        length = sum(c.after.length for c in report.chains if c.net != "FAR")
        return report.iterations, (
            f"{report.termination.value}; {sum(m > 0 for m in moves.values())} "
            f"of {len(board.vias)} vias moved, farthest (mm): {farthest}; "
            f"chains {length:.3f} mm"
        )

    return go, (end, start)


def grid() -> None:
    print(HEADER)
    spacings: list[tuple[str, FloatArray, FloatArray]] = []
    for name, plane in PLANES.items():
        if ARGS.case in name:
            run, (end, start) = plane_run(plane)
            measure(name, run)
            spacings.append((name, end, start))
    spacing_table(spacings)


Case = Callable[[], tuple[int, str]]
"""A run to measure, which returns its outer iterations and outcome."""


PROTO_SIDE = 56
"""Pads to a side of the proto area's square grid."""
PROTO_PITCH = 2.54
"""The proto grid's pitch, mm."""
PROTO_PAD = 1.7
"""Each proto pad's diameter or side, mm, so that neighbours stay 0.84 mm
apart."""
PROTO_GAP = 3.0
"""How far the proto area lies beyond the plane's zone, mm."""
PROTO_DRILL = 1.0
"""A plated through-hole pad's drill, mm."""
PROTO_GROUND = 16
"""One pad in this many is on GND, as about one in twenty is on the board
it stands for."""
PROTO_NETS = 64
"""Each run of this many pads has two on a net of their own and the rest
on none, as most of that board's proto pads are."""
PROTO_VIAS = 5
"""Through vias of other nets below the proto area, each with an unselected
track of its net ending on its centre."""
PROTO_VIA_PITCH = 4.0
"""Between those vias, mm."""
PROTO_TRACK = 2.0
"""The length of each one's track, mm."""
POWER_WIDTH = 2.0
"""The width of an unselected power track below the vias, mm: wide copper
that must not widen the pads' search for copper that touches them."""


class ProtoBoard(CommitBoard):
    """A board whose plated through-hole pads are round and whose other pads
    are square, PROTO_PAD across, as KiCad gives their shapes."""

    def get_pad_shapes_as_polygons(
        self, pads: Pad | Sequence[Pad], layer: int
    ) -> PolygonWithHoles | list[PolygonWithHoles] | None:
        def shape(p: Pad) -> PolygonWithHoles | None:
            if layer not in p.padstack.layers:
                return None
            x, y = p.position.x / NM_PER_MM, p.position.y / NM_PER_MM
            h = PROTO_PAD / 2
            if p.pad_type == PadType.PT_PTH:
                return kipy_circular_outline((x, y), h)
            return kipy_rect(x - h, y - h, x + h, y + h)

        if isinstance(pads, Pad):
            return shape(pads)
        return [s for p in pads if (s := shape(p)) is not None]


@dataclass(frozen=True)
class Proto:
    """`plane` with all its stitching vias and its routes selected, and beyond
    its zone a square proto area of pads close together that do not touch:
    columns of round plated through-hole pads on both layers alternating
    with columns of square SMD pads on F.Cu, mostly on no net, some on GND
    and some on small nets; below them a few vias of other nets, each
    touching a track of its net, and a wide power track. Each moving via's
    field spans the whole board, so it holds every proto pad."""

    plane: Plane

    def board(self) -> ProtoBoard:
        board = self.plane.board()
        left = self.plane.size + 1 + PROTO_GAP
        pads: list[Pad] = []
        for i, j in itertools.product(range(PROTO_SIDE), repeat=2):
            k = i * PROTO_SIDE + j
            net = (
                "GND"
                if k % PROTO_GROUND == 0
                else f"P{k // PROTO_NETS}"
                if k % PROTO_NETS in (1, 2)
                else ""
            )
            x, y = left + i * PROTO_PITCH, j * PROTO_PITCH
            pads.append(
                kipy_pad(
                    f"proto{i}_{j}",
                    net,
                    x,
                    y,
                    layers=(BoardLayer.BL_F_Cu, B_CU),
                    pad_type=PadType.PT_PTH,
                    drill=PROTO_DRILL,
                )
                if i % 2 == 0
                else kipy_pad(f"proto{i}_{j}", net, x, y)
            )
        below = PROTO_SIDE * PROTO_PITCH + PROTO_GAP
        vias = [
            kipy_via(f"pv{k}", f"PV{k}", left + k * PROTO_VIA_PITCH, below)
            for k in range(PROTO_VIAS)
        ]
        tracks = [
            kipy_track(
                f"pt{k}",
                f"PV{k}",
                (left + k * PROTO_VIA_PITCH, below),
                (left + k * PROTO_VIA_PITCH + PROTO_TRACK, below),
            )
            for k in range(PROTO_VIAS)
        ]
        power = below + PROTO_GAP
        tracks.append(
            kipy_track(
                "power",
                "POWER",
                (left, power),
                (left + PROTO_SIDE * PROTO_PITCH, power),
                width=POWER_WIDTH,
            )
        )
        return ProtoBoard(
            selection=board.selection,
            pads=pads,
            vias=[*board.vias, *vias],
            tracks=[*board.tracks, *tracks],
            zones=board.zones,
        )


PROTOS = {
    "29 vias among 3136 pads": Proto(Plane(6, 1.27, 1, 8.9)),
    "130 vias among 3136 pads": Proto(Plane(12, 1.27, 1, 17.8)),
}


def one_iteration(settings: OptimizerSettings) -> OptimizerSettings:
    """`settings` for one outer iteration: at the final spacing alone, as
    the iteration cap counts at each level."""
    return replace(settings, max_iterations=1, coarse_spacings=())


def proto_run(proto: Proto) -> Case:
    """`proto` through a fake KiCad for one outer iteration, so that its
    row times setup rather than optimizing."""
    board = proto.board()
    options = smooth_options()
    options = replace(options, dry_run=True, settings=one_iteration(options.settings))

    def go() -> tuple[int, str]:
        report = smooth_board(board, options)
        moved = sum(math.dist(v.start, v.end) > 0 for v in report.vias)
        return report.iterations, (
            f"{report.termination.value}; {moved} of {len(report.vias)} vias moved"
        )

    return go


def proto() -> None:
    print(HEADER)
    for name, case in PROTOS.items():
        if ARGS.case in name:
            measure(name, proto_run(case))


Several = ChainsScenario | ViasScenario | PairsScenario


def scenario_makers() -> dict[str, Callable[[], scenarios.Scenario | Several]]:
    """The scenarios of `tests/scenarios.py` the benchmark runs, by name."""
    free = FreeSpace()
    return {
        "wrap": scenarios.wrap,
        "channel-0": lambda: scenarios.channel(0.0),
        "channel-1": lambda: scenarios.channel(1.0),
        "topology": scenarios.topology,
        "pad-row": scenarios.pad_row,
        "detour": scenarios.detour,
        "narrow-gap": scenarios.narrow_gap,
        "channel-pair": scenarios.channel_pair,
        "uneven-channel-pair": scenarios.uneven_channel_pair,
        "tent": scenarios.tent,
        "same-net-wrap": scenarios.same_net_wrap,
        "crowded": scenarios.crowded,
        "drape": scenarios.drape,
        "squeeze": scenarios.squeeze,
        "hooks": scenarios.hooks,
        "width-change": scenarios.width_change,
        "centreline-over-pad": scenarios.centreline_over_pad,
        "via-detour": scenarios.via_detour,
        "via-on-one-layer": scenarios.via_on_one_layer,
        "via-fermat": scenarios.via_fermat,
        "via-hemmed": scenarios.via_hemmed,
        "via-corner": scenarios.via_corner,
        "via-beside-chain": scenarios.via_beside_chain,
        "via-pair": scenarios.via_pair,
        "via-over-pinned-N": lambda: scenarios.via_over_pinned("N"),
        "via-over-pinned-P": lambda: scenarios.via_over_pinned("P"),
        "via-over-bowed-N": lambda: scenarios.via_over_bowed("N"),
        "via-over-bowed-P": lambda: scenarios.via_over_bowed("P"),
        "via-detour-over": lambda: scenarios.via_detour_over(free),
        # A 0.15 mm track on F.Cu with 0.2 mm clearance each side, 2 mm
        # long, across the via's way down.
        "via-detour-over-track": lambda: scenarios.via_detour_over(
            Box(4.9, 2.0, 1.0, 0.275)
        ),
        "via-slack": lambda: scenarios.via_slack(free),
        "via-across-chain": scenarios.via_across_chain,
        "via-grid-3x4": lambda: scenarios.via_grid(3, 4),
        "pair-over-pad": scenarios.pair_over_pad,
        "pair-tent": scenarios.pair_tent,
        "pair-corner": scenarios.pair_corner,
        "pair-round-corner": scenarios.pair_round_corner,
        "pair-uneven-end": scenarios.pair_uneven_end,
        "pair-chamfered": scenarios.pair_chamfered,
        "pair-split": scenarios.pair_split,
        "pair-turning-back-150": scenarios.pair_turning_back,
    }


def run_scenario(
    s: scenarios.Scenario | Several,
    settings: OptimizerSettings = DEFAULT_SETTINGS,
) -> OptimizeResult | RunResult:
    """The scenario through the optimizer at `settings`, the defaults
    unless given."""
    if isinstance(s, scenarios.Scenario):
        return optimize(s.polyline, s.fixed, s.field, s.params, settings)
    return optimize_chains(
        s.chains,
        s.params,
        settings,
        vias=s.vias if isinstance(s, ViasScenario) else (),
        pairs=s.pairs if isinstance(s, PairsScenario) else (),
        pair_gaps={},
    )


def scenario_cases() -> dict[str, Case]:
    def case(make: Callable[[], scenarios.Scenario | Several]) -> Case:
        def go() -> tuple[int, str]:
            result = run_scenario(make())
            if isinstance(result, OptimizeResult):
                total = length(result.polyline)
            else:
                total = sum(length(c.polyline) for c in result.chains) + sum(
                    length(t) for p in result.pairs for t in p.kept()
                )
            return result.iterations, f"{result.termination.value}, {total:.4f} mm"

        return go

    return {name: case(make) for name, make in scenario_makers().items()}


def length(points: FloatArray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def scenarios_table() -> None:
    print(HEADER)
    total = Count()
    wall = cpu = setup = outside = 0.0
    iterations = 0
    gaps: list[tuple[str, Gaps | None]] = []
    for name, case in scenario_cases().items():
        with built() as problems:
            m = measure(name, case)
        gaps.append((name, track_gaps(problems[-1]) if problems else None))
        wall, cpu, iterations = wall + m.wall, cpu + m.cpu, iterations + m.iterations
        setup, outside = setup + m.setup, outside + m.outside
        total.bursts += m.count.bursts
        total.evaluations += m.count.evaluations
        total.searches += m.count.searches
        total.step = max(total.step, m.count.step)
        total.abnormal += m.count.abnormal
        total.failed_searches += m.count.failed_searches
        total.rejected += m.count.rejected
    print(
        f"| **all {len(scenario_cases())}** | {wall:.2f} | {cpu:.2f} | {setup:.2f} "
        f"| {outside:.2f} | {iterations} | {total.bursts} | {total.evaluations} "
        f"| {total.searches} | {total.step:.2f} | {total.abnormal} "
        f"| {total.failed_searches} | {total.rejected} | |"
    )
    every = [g for _, g in gaps if g is not None]
    gap_table([*gaps, (f"**all {len(gaps)}**", Gaps.pooled(every))])


CROSSED = {
    "crossed 9x9 at 1.27 mm, 3 routes": (9, 1.27, 3),
    "crossed 6x6 at 1.27 mm, 1 route": (6, 1.27, 1),
    "crossed 7x7 at 1.5 mm, 1 route": (7, 1.5, 1),
}
"""Stitching grids, by vias to a side, pitch in mm and signal routes."""
CROSSED_SPAN = 3.0
"""How far a crossing route starts and ends beyond the grid, mm."""
CROSSED_RISE = 1.5
"""How far a crossing route rises to each side of its via, mm."""
SIGNAL_KEEPOUT = 0.85
"""How near a signal via no stitching via is placed, mm: farther than its
ring, the stitching via's and the clearance."""


def crossed_grid(count: int, pitch: float, routes: int) -> ViasScenario:
    """GND stitching vias on a square grid in a GND zone on F.Cu and B.Cu,
    and signal routes crossing it, F.Cu to a via amid the grid and B.Cu on,
    each rising across it; the grid leaves out the vias the drawn routes'
    clearance reaches."""
    size = (count - 1) * pitch
    region = box(-1.0, -1.0, size + 1.0, size + 1.0)
    zone = ViaZone("GND", {layer: region for layer in ("F.Cu", "B.Cu")}, 0.2, 0.0)
    params = smooth_options().params
    chains: list[ChainInput] = []
    vias: list[ViaInput] = []
    drawn: list[LineString] = []
    for k in range(routes):
        row = round(size * (k + 1) / (routes + 1) / pitch - 0.5) + 0.5
        at = ((round(count / 2) - 0.5) * pitch, row * pitch)
        start = (-CROSSED_SPAN, at[1] - CROSSED_RISE)
        end = (size + CROSSED_SPAN, at[1] + CROSSED_RISE)
        net = f"S{k}"
        signal = scenarios.through_via(f"x{k}", net, at)
        vias.append(scenarios.joining(signal, len(chains)))
        chains += scenarios.route(net, at, start, end)
        drawn.append(LineString([start, at, end]))
    signals = [v.via.position for v in vias]
    for i in range(count):
        for j in range(count):
            at = (i * pitch, j * pitch)
            clear = all(r.distance(Point(at)) >= scenarios.VIA_TO_CHAIN for r in drawn)
            if clear and all(math.dist(at, s) > SIGNAL_KEEPOUT for s in signals):
                via = scenarios.through_via(f"g{i}_{j}", "GND", at)
                stitching = ViaInput(
                    via,
                    (),
                    FreeSpace(),
                    scenarios.PAIR_CLEARANCE,
                    zones=(zone,),
                    own_vias=(),
                )
                grounded = bool(params.attraction)
                vias.append(replace(stitching, ground=grounded, spreads=grounded))
    return ViasScenario("crossed", tuple(chains), tuple(vias), params)


def smooth_options() -> pipeline.SmoothOptions:
    """The options `kibends smooth` takes with the arguments given after
    `--`, its time limit TIME_LIMIT unless they give one."""
    args = ["smooth", f"--time-limit={TIME_LIMIT:g}", *ARGS.smooth]
    return cli.smooth_options(cli.parse_args(args))


def crossed_run(scenario: ViasScenario) -> tuple[Case, tuple[FloatArray, FloatArray]]:
    """The run of `scenario`, and its stitching vias' centres at the end and
    at the start, (n, 2) each, the first filled as it runs."""
    settings = smooth_options().settings
    stitching = [k for k, v in enumerate(scenario.vias) if v.via.net == "GND"]
    start = np.array(
        [scenario.vias[k].via.position for k in stitching], dtype=float
    ).reshape(-1, 2)
    end = start.copy()

    def go() -> tuple[int, str]:
        result = optimize_chains(
            scenario.chains, scenario.params, settings, scenario.vias, pair_gaps={}
        )
        end[:] = [result.vias[k].position for k in stitching]
        total = sum(length(c.polyline) for c in result.chains)
        moved = max(
            math.dist(v.position, given.via.position)
            for v, given in zip(result.vias, scenario.vias, strict=True)
            if given.via.net == "GND"
        )
        return result.iterations, (
            f"{result.termination.value}; {len(scenario.vias)} vias, stitching "
            f"moved up to {moved:.2f} mm; chains {total:.3f} mm"
        )

    return go, (end, start)


def crossed() -> None:
    print(HEADER)
    spacings: list[tuple[str, FloatArray, FloatArray]] = []
    for name, (count, pitch, routes) in CROSSED.items():
        if ARGS.case in name:
            run, (end, start) = crossed_run(crossed_grid(count, pitch, routes))
            measure(name, run)
            spacings.append((name, end, start))
    spacing_table(spacings)


BUS_TRACKS = 10
BUS_PITCH = 0.6
"""How far apart a bus's tracks lie, mm."""
BUS_JITTER = 0.03
"""How far off its pitch an unevenly placed track lies at most, mm."""
BUS_SEED = 1
"""Seeds the uneven tracks' offsets, so that every run places them alike."""
SHORT_CHAINS = 262
FAR_TRACK = 50.0
"""How far below the chains of one net the chain of another lies, mm."""
PAD_TRACK_LENGTH = 30.0
"""How far the tracks between the pad rows run, mm."""
PAD_TRACK_PITCH = 2.0
"""How far apart they lie, mm."""
PAD_TRACK_JOG = 0.3
"""How far each of them steps aside over its middle third, mm."""
PAD_PITCH = 1.0
PAD_ROW_OFFSET = 1.15
"""How far a row of pads lies from the track before it, mm."""


def bus_rows(count: int, jitter: float) -> list[float]:
    """Where `count` tracks BUS_PITCH apart lie, each up to `jitter` mm off
    its place, the same in every run."""
    off = np.random.default_rng(BUS_SEED).uniform(-jitter, jitter, count)
    return [i * BUS_PITCH + float(o) for i, o in enumerate(off)]


def z_bus(jitter: float) -> list[ChainInput]:
    """BUS_TRACKS tracks of as many nets, each 30 mm across with a diagonal
    6 mm down in between, nested, in free space."""
    return [
        scenarios.selected(
            f"S{i}",
            f"S{i}",
            FreeSpace(),
            (0.0, y),
            (10.0 - y, y),
            (16.0 - y, y + 6.0),
            (30.0, y + 6.0),
        )
        for i, y in enumerate(bus_rows(BUS_TRACKS, jitter))
    ]


def short_chains() -> list[ChainInput]:
    """SHORT_CHAINS chains of as many nets, each 5 mm across with a 0.15 mm
    bump, unevenly placed, in free space."""
    return [
        scenarios.selected(
            f"S{i}", f"S{i}", FreeSpace(), (0.0, y), (2.5, y + 0.15), (5.0, y)
        )
        for i, y in enumerate(bus_rows(SHORT_CHAINS, BUS_JITTER))
    ]


def one_net_chains() -> list[ChainInput]:
    """`short_chains`, all of one net, and one chain of another net
    FAR_TRACK below them."""
    chains = [
        replace(c, centreline=replace(c.centreline, net="GND")) for c in short_chains()
    ]
    far = scenarios.selected(
        "far",
        "S",
        FreeSpace(),
        (0.0, -FAR_TRACK),
        (2.5, 0.15 - FAR_TRACK),
        (5.0, -FAR_TRACK),
    )
    return [*chains, far]


def pad_rows_board() -> CommitBoard:
    """BUS_TRACKS selected tracks of as many nets, each with a jog over its
    middle third, and rows of pads, each pad of its own net: one row between
    every two tracks and one beyond each outer track."""
    tracks: list[Track] = []
    for i in range(BUS_TRACKS):
        net = f"S{i}"
        y = i * PAD_TRACK_PITCH
        jogged = y + PAD_TRACK_JOG
        corners = [
            (0.0, y),
            (10.0, y),
            (10.6, jogged),
            (20.0, jogged),
            (20.6, y),
            (PAD_TRACK_LENGTH, y),
        ]
        tracks += [
            kipy_track(f"{net}_{k}", net, start, end)
            for k, (start, end) in enumerate(itertools.pairwise(corners))
        ]
    pads = [
        kipy_pad(
            f"p{row}_{k}",
            f"P{row}_{k}",
            k * PAD_PITCH,
            row * PAD_TRACK_PITCH + PAD_ROW_OFFSET,
        )
        for row in range(-1, BUS_TRACKS)
        for k in range(round(PAD_TRACK_LENGTH / PAD_PITCH) + 1)
    ]
    return CommitBoard(selection=list(tracks), tracks=list(tracks), pads=pads)


def bus_note(
    termination: str, before: float, after: float, abnormal: Sequence[tuple[str, int]]
) -> str:
    """A bus run's outcome, its chains' summed length after and before, mm,
    and how many of its bursts L-BFGS ended abnormally."""
    bursts = sum(n for _, n in abnormal)
    return (
        f"{termination}; chains {after:.3f} mm, from {before:.3f} mm; "
        f"{bursts} abnormal burst{'' if bursts == 1 else 's'}"
    )


def bus_run(
    chains: Sequence[ChainInput],
    settings: OptimizerSettings,
    *,
    simplified: bool = False,
) -> Case:
    """The chains through the optimizer, and, if `simplified`, through
    simplification after it, timed in the note."""
    params = replace(
        scenarios.PARAMS, repulsion=DEFAULT_REPULSION, falloff_range=DEFAULT_RANGE
    )

    def go() -> tuple[int, str]:
        result = optimize_chains(chains, params, settings, pair_gaps={})
        note = bus_note(
            result.termination.value,
            sum(length(c.centreline.points) for c in chains),
            sum(length(c.polyline) for c in result.chains),
            result.abnormal,
        )
        if simplified:
            began = time.perf_counter()
            simplify_chains(chains, result)
            note += f"; simplified in {time.perf_counter() - began:.2f} s"
        return result.iterations, note

    return go


def pad_rows_run() -> Case:
    board = pad_rows_board()
    options = replace(smooth_options(), dry_run=True)

    def go() -> tuple[int, str]:
        report = smooth_board(board, options)
        return report.iterations, bus_note(
            report.termination.value,
            sum(c.before.length for c in report.chains),
            sum(c.after.length for c in report.chains),
            report.abnormal,
        )

    return go


def bus_cases() -> dict[str, Case]:
    settings = smooth_options().settings
    return {
        "10 Z tracks at 0.6 mm, equal pitch": bus_run(z_bus(0.0), settings),
        "10 Z tracks at 0.6 mm, pitch varied by 0.03 mm": bus_run(
            z_bus(BUS_JITTER), settings
        ),
        "262 chains of 5 mm, 1 iteration": bus_run(
            short_chains(), one_iteration(settings)
        ),
        "262 chains of 5 mm, 1 iteration, simplified": bus_run(
            short_chains(), one_iteration(settings), simplified=True
        ),
        "262 chains of one net and one far off, 1 iteration": bus_run(
            one_net_chains(), one_iteration(settings)
        ),
        "10 tracks between pad rows at 1 mm": pad_rows_run(),
    }


def bus() -> None:
    print(HEADER)
    gaps = [
        (name, measure_gaps(name, case))
        for name, case in bus_cases().items()
        if ARGS.case in name
    ]
    gap_table(gaps)


LONE = "lone"
"""The lone track's description."""
LONE_OFFSET = 50.0
"""How far below the cluster the lone track lies, mm: beyond any reach."""
PRESSED_PITCH = scenarios.PAIR_WIDTH + scenarios.PAIR_CLEARANCE
"""Centre to centre at exactly the clearance, mm."""


@dataclass
class ChainTrace:
    """One chain's length and shape change after each burst of its problem,
    mm, and the run's seconds when the burst ended."""

    lengths: list[float]
    moves: list[float]
    seconds: list[float]


@contextmanager
def traced() -> Generator[dict[str, ChainTrace]]:
    """Record every free member's length and shape change after each burst,
    from what each burst reports (`optimize._burst_done`), whose shape
    change counts the first burst from the shapes as given, as the settle
    rule does."""
    traces: dict[str, ChainTrace] = {}
    began = time.perf_counter()
    done = cast(Callable[..., None], getattr(optimize_module, "_burst_done"))  # noqa: B009

    def reported(problem: Problem, notice: _core.BurstNotice) -> None:
        done(problem, notice)
        for i, chain_length, move in zip(
            notice.members, notice.lengths, notice.changes, strict=True
        ):
            trace = traces.setdefault(
                problem.bodies[i].centreline.description, ChainTrace([], [], [])
            )
            trace.lengths.append(chain_length)
            trace.moves.append(move)
            trace.seconds.append(time.perf_counter() - began)

    setattr(optimize_module, "_burst_done", reported)  # noqa: B010
    try:
        yield traces
    finally:
        setattr(optimize_module, "_burst_done", done)  # noqa: B010


def lone_track() -> ChainInput:
    """A Z track 30 mm across with a diagonal 6 mm down, in free space."""
    y = -LONE_OFFSET
    return scenarios.selected(
        LONE,
        LONE,
        FreeSpace(),
        (0.0, y),
        (10.0, y),
        (16.0, y + 6.0),
        (30.0, y + 6.0),
    )


def pressed_bus(count: int) -> list[ChainInput]:
    """`count` nested Z tracks as `z_bus` lays them, but PRESSED_PITCH
    apart, so that every one is at clearance to its neighbours."""
    return [
        scenarios.selected(
            f"S{i}",
            f"S{i}",
            FreeSpace(),
            (0.0, y),
            (10.0 - y, y),
            (16.0 - y, y + 6.0),
            (30.0, y + 6.0),
        )
        for i, y in enumerate(i * PRESSED_PITCH for i in range(count))
    ]


@dataclass(frozen=True)
class JointCase:
    chains: Callable[[], list[ChainInput]]
    params: EnergyParams


JOINT_PARAMS = replace(
    scenarios.PARAMS, repulsion=DEFAULT_REPULSION, falloff_range=DEFAULT_RANGE
)


def joint_cases() -> dict[str, JointCase]:
    return {
        "lone alone": JointCase(lambda: [lone_track()], JOINT_PARAMS),
        "lone beside its copy": JointCase(
            lambda: [lone_track(), replace_net(lone_track(), "copy", LONE_OFFSET)],
            JOINT_PARAMS,
        ),
        "lone beside 10 Z tracks at 0.6 mm": JointCase(
            lambda: [lone_track(), *z_bus(0.0)], JOINT_PARAMS
        ),
        **{
            f"lone beside {n} pressed Z tracks": JointCase(
                lambda n=n: [lone_track(), *pressed_bus(n)], JOINT_PARAMS
            )
            for n in (3, 5, 10)
        },
    }


def replace_net(chain: ChainInput, net: str, shift: float) -> ChainInput:
    """`chain` as a chain of `net`, `shift` mm lower in y."""
    points = chain.centreline.points + np.array([0.0, shift])
    centreline = replace(chain.centreline, description=net, net=net, points=points)
    return replace(chain, centreline=centreline)


def joint_run(case: JointCase) -> tuple[Case, dict[str, ChainTrace]]:
    """The run of `case`, and the traces it fills as it runs."""
    settings = smooth_options().settings
    traces: dict[str, ChainTrace] = {}

    def go() -> tuple[int, str]:
        with traced() as trace:
            result = optimize_chains(case.chains(), case.params, settings, pair_gaps={})
        traces.update(trace)
        lone = trace[LONE]
        return result.iterations, (
            f"{result.termination.value}; lone {lone.lengths[-1]:.4f} mm "
            f"after {len(lone.lengths)} bursts, {lone.seconds[-1]:.2f} s; "
            f"all {sum(length(c.polyline) for c in result.chains):.4f} mm"
        )

    return go, traces


REACHED = smooth_options().settings.stall_tolerance
"""How near the alone run's final length the lone track counts as there, mm:
the runs' stall tolerance."""


def plot_traces(
    name: str, alone: ChainTrace, trace: dict[str, ChainTrace], directory: Path
) -> Path:
    """The lone track's length and shape change per outer iteration, alone
    and in the case, and the case's other chains' lengths, as a PNG."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 10))
    lone_lengths, moves, others = figure.subplots(3, 1, sharex=True)
    final = alone.lengths[-1]
    runs = (("alone", alone, "C0"), ("in the case", trace[LONE], "C3"))
    for label, t, colour in runs:
        rounds = range(1, len(t.lengths) + 1)
        lone_lengths.plot(
            rounds, [x - final for x in t.lengths], color=colour, label=label
        )
        moves.semilogy(rounds, t.moves, color=colour, label=label)
    lone_lengths.set_yscale("symlog", linthresh=REACHED)
    lone_lengths.set_ylabel("lone track above its alone length, mm")
    lone_lengths.legend()
    moves.set_ylabel("lone track's shape change, mm")
    for chain, t in trace.items():
        if chain != LONE:
            rounds = range(1, len(t.lengths) + 1)
            others.plot(rounds, [x - t.lengths[0] for x in t.lengths], linewidth=0.8)
    others.set_ylabel("other chains' length change, mm")
    others.set_xlabel("outer iteration")
    lone_lengths.set_title(name)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name.replace(' ', '-')}.png"
    figure.savefig(path, dpi=100)  # pyright: ignore[reportUnknownMemberType]
    return path


def reached(trace: ChainTrace, target: float) -> str:
    """The first burst after which the track is within REACHED of `target`."""
    for k, x in enumerate(trace.lengths):
        if x <= target + REACHED:
            return f"burst {k + 1}, {trace.seconds[k]:.2f} s"
    return "never"


def joint() -> None:
    print(HEADER)
    alone: ChainTrace | None = None
    lines: list[str] = []
    for name, case in joint_cases().items():
        if alone is not None and ARGS.case not in name:
            continue
        run, trace = joint_run(case)
        measure(name, run)
        lone = trace[LONE]
        if alone is None:
            alone = lone
            continue
        settled = len(alone.lengths)
        at = min(settled, len(lone.lengths)) - 1
        lines.append(
            f"- {name}: lone {lone.lengths[at] - alone.lengths[at]:+.4f} mm against "
            f"alone at burst {at + 1} (alone settled at {settled}, "
            f"{alone.lengths[-1]:.4f} mm); within {REACHED:g} mm of it at "
            f"{reached(lone, alone.lengths[-1])}; alone at "
            f"{reached(alone, alone.lengths[-1])}"
        )
        if ARGS.plot is not None:
            lines.append(f"  plot: {plot_traces(name, alone, trace, ARGS.plot)}")
    print("\n".join(lines))


RETURN_CASES = {
    "unselected GND via 1.5 mm across the route": ((5.0, 1.5), False),
    "unselected GND via 1.5 mm diagonally": ((6.15, 1.15), False),
    "stitching GND via 2.5 mm across the route": ((5.0, 2.5), True),
}
RETURN_SETTINGS = {"defaults": [], "--repulsion 0": ["--repulsion", "0"]}


def return_run(
    ground: tuple[float, float], stitching: bool, args: Sequence[str]
) -> tuple[float, float, EnergyParams]:
    """The run's summed chain length and the distance between the SIG and
    GND vias where it leaves them, both mm, and its energy parameters."""
    connect(conftest.return_via_board(ground, stitching=stitching))
    options = cli.smooth_options(cli.parse_args(["smooth", "--dry-run", *args]))
    reports: list[pipeline.OptimizerReport] = []
    pipeline.run_smooth(options, reports.append)
    (report,) = reports
    ends = {v.id: v.end for v in report.vias}
    signal = ends["v"]
    return_via = ends.get("g", ground)
    length = sum(c.after.length for c in report.chains)
    return length, math.dist(signal, return_via), options.params


def return_vias() -> None:
    """Where the SIG via and its return via settle, against the neutral
    distance their energy gives them, and how the chains' length compares
    with the run without attraction."""
    print(
        "| case | settings | distance mm | neutral distance mm "
        "| chains vs `--attraction 0`, µm |\n|---|---|---|---|---|"
    )
    for name, (ground, stitching) in RETURN_CASES.items():
        for label, args in RETURN_SETTINGS.items():
            off, _, _ = return_run(ground, stitching, [*args, "--attraction", "0"])
            length, distance, params = return_run(ground, stitching, args)
            neutral = (
                conftest.neutral_distance(params, conftest.RETURN_VIAS_APART)
                if params.repulsion
                else conftest.RETURN_VIAS_APART + params.standoff
            )
            print(
                f"| {name} | {label} | {distance:.3f} | {neutral:.3f} "
                f"| {1000 * (length - off):+.1f} |",
                flush=True,
            )


REST_SIZES = ((0.4, 0.2), (0.6, 0.3), (0.8, 0.4))
"""The return sweep's via diameters and drills, mm."""
REST_CLEARANCES = (0.127, 0.2)
"""The return sweep's netclass clearances, mm."""
REST_NEAR = 0.03
"""How far past the distance it keeps a pair starts from near, mm."""
REST_FAR_SHORT = 0.1
"""How far short of the repulsion's range a pair starts from far, mm."""
REST_ZONE_CLEARANCES = (0.2, 0.5)
"""The GND zone's clearances in the return sweep, mm: one that adds
nothing to what the netclass keeps for these vias, since the zone keeps it
from the other via's ring to its fill, which reaches within its margin of
the via's centre, and KiCad's default, which adds to it."""
REST_ZONE_MIN_WIDTH = 0.25
"""The GND zone's minimum width in the return sweep, mm: KiCad's default."""
REST_ZONE = box(-5.0, -5.0, 5.0, 5.0)
"""The GND zone's region on each layer the return sweep's vias span."""
REST_ACROSS = 1.5
"""How far across the route the return via stands, mm, as in the first of
RETURN_CASES."""
REST_SIGNAL = "SIG"
SPAN = ("F.Cu", "B.Cu")


@dataclass(frozen=True)
class Rest:
    """Where a return sweep case ended: the distance its pair keeps and the
    gap past it, mm, and how the run ended."""

    kept: float
    """Between the vias' centres, or from the via's centre to a pad, mm."""
    gap: float
    termination: str
    vias: bool = True
    """Whether `kept` is between two vias' centres."""


def rest_options() -> pipeline.SmoothOptions:
    """`kibends smooth`'s defaults, which the return sweep runs at."""
    return cli.smooth_options(cli.parse_args(["smooth"]))


def sized_via(
    via_id: str, net: str, at: Point2, size: tuple[float, float]
) -> snapshot.Via:
    diameter, drill = size
    return snapshot.Via(via_id, net, at, diameter, drill, SPAN)


def far_pinned_chain() -> ChainInput:
    """A pinned chain of another net out of every via's reach, which gives
    the vias' layers a problem."""
    chain = scenarios.selected("far", "FAR", FreeSpace(), (-5.0, FAR), (5.0, FAR))
    return replace(chain, fixed=np.ones(2, dtype=bool))


def free_via(
    via: snapshot.Via, clearance: float, zones: tuple[ViaZone, ...] = ()
) -> ViaInput:
    """`via` moving in free space, a ground via if it is on GND."""
    ground = via.net == "GND"
    return ViaInput(
        via,
        (),
        FreeSpace(),
        clearance,
        zones=zones,
        ground=ground,
        spreads=ground,
        own_vias=(),
    )


def run_vias(vias: Sequence[ViaInput], pads: Sequence[StaticPad] = ()) -> RunResult:
    options = rest_options()
    return optimize_chains(
        (far_pinned_chain(),),
        options.params,
        options.settings,
        vias,
        static_pads=pads,
        pair_gaps={},
    )


def kept_apart(signal: ViaInput, ground: ViaInput) -> float:
    """The distance the two vias' centres keep, their zones included."""
    kept = via_via_inflation(
        signal.via,
        ground.via,
        lambda _: signal.clearance,
        zones=signal.zones,
        other_zones=ground.zones,
        pair_gaps={},
    )
    assert kept is not None
    return kept


def pair_rest(
    size: tuple[float, float],
    clearance: float,
    start_gap: float,
    zone_clearance: float | None = None,
) -> Rest:
    """A signal via and a GND via, both moving, alone, the GND via inside a
    GND zone of `zone_clearance` if given, starting `start_gap` past the
    distance they keep."""
    zones = (
        ()
        if zone_clearance is None
        else (
            ViaZone(
                "GND",
                dict.fromkeys(SPAN, REST_ZONE),
                REST_ZONE_MIN_WIDTH,
                zone_clearance,
            ),
        )
    )
    signal = free_via(sized_via("s", REST_SIGNAL, (0.0, 0.0), size), clearance)
    ground = free_via(sized_via("g", "GND", (0.0, 0.0), size), clearance, zones)
    kept = kept_apart(signal, ground)
    ground = replace(ground, via=replace(ground.via, position=(0.0, kept + start_gap)))
    result = run_vias([signal, ground])
    ends = [v.position for v in result.vias]
    return Rest(kept, math.dist(*ends) - kept, result.termination.value)


def pad_rest(size: tuple[float, float], clearance: float, start_gap: float) -> Rest:
    """A signal via moving beside a GND plated through-hole pad, PROTO_PAD
    across with a PROTO_DRILL hole, starting `start_gap` past the distance
    its field keeps it from the pad."""
    at = (0.0, 0.0)
    pad = snapshot.Pad(
        "p", "1", "GND", PadKind.PTH, at, PROTO_DRILL, Point(at).buffer(PROTO_PAD / 2)
    )
    layers = [
        LayerSnapshot(
            layer=name,
            pads=(pad,),
            tracks=(),
            vias=(),
            graphics=(),
            track_keepouts=(),
            via_keepouts=(),
            edge_paths=(),
            clearances={},
            default_clearance=clearance,
            pair_gaps={},
        )
        for name in SPAN
    ]
    probe = PROTO_PAD + size[0]
    via = sized_via("s", REST_SIGNAL, (0.0, probe), size)
    field, _ = split_via_obstacles(layers, via, ())

    def gap(centre: Point2) -> float:
        return float(field.signed_distance(np.array([centre], dtype=float))[0][0])

    kept = probe - gap(via.position)
    signal = replace(
        free_via(replace(via, position=(0.0, kept + start_gap)), clearance),
        field=field,
    )
    standing = StaticPad(pad.position, pad.drill, pad.net, True, clearance)
    result = run_vias([signal], [standing])
    (end,) = result.vias
    return Rest(kept, gap(end.position), result.termination.value, vias=False)


def route_board(size: tuple[float, float], clearance: float) -> CommitBoard:
    """`conftest.return_via_board`'s route through its selected signal via,
    with an unselected GND via REST_ACROSS across it, both vias of `size`,
    at a netclass clearance of `clearance`."""
    signal = conftest.RETURN_SIGNAL_VIA
    route = [
        kipy_track("a", REST_SIGNAL, (0, 0), (2.5, -1.0)),
        kipy_track("b", REST_SIGNAL, (2.5, -1.0), signal),
        kipy_track("c", REST_SIGNAL, signal, (7.5, 1.0), layer=B_CU),
        kipy_track("d", REST_SIGNAL, (7.5, 1.0), (10, 0), layer=B_CU),
    ]
    vias = [
        kipy_via("v", REST_SIGNAL, *signal, *size),
        kipy_via("g", "GND", signal[0], signal[1] + REST_ACROSS, *size),
    ]
    return CommitBoard(
        selection=[*route, vias[0]],
        tracks=list(route),
        vias=vias,
        default_clearance=clearance,
    )


def route_rest(size: tuple[float, float], clearance: float) -> Rest:
    """The signal via of `route_board` through `kibends smooth`, against
    the GND via standing still."""
    connect(route_board(size, clearance))
    options = cli.smooth_options(cli.parse_args(["smooth", "--dry-run"]))
    reports: list[pipeline.OptimizerReport] = []
    with built() as problems:
        pipeline.run_smooth(options, reports.append)
    (report,) = reports
    problem = problems[-1]
    (moving,) = problem.vias
    (ground,) = problem.static_vias
    kept = via_via_inflation(
        moving.given.via,
        ground.via,
        {REST_SIGNAL: moving.given.clearance, "GND": ground.clearance}.__getitem__,
        hole_clearance=problem.hole_clearance,
        hole_to_hole=problem.hole_to_hole,
        zones=moving.given.zones,
        pair_gaps=problem.pair_gaps,
    )
    assert kept is not None
    (end,) = (v.end for v in report.vias if v.id == "v")
    gap = math.dist(end, ground.via.position) - kept
    return Rest(kept, gap, report.termination.value)


def rest_cases() -> dict[str, Callable[[], Rest]]:
    """The return sweep's cases by name, each through the optimizer at
    `kibends smooth`'s defaults."""
    far = rest_options().params.falloff_range - REST_FAR_SHORT
    starts = {"near": REST_NEAR, "far": far}
    cases: dict[str, Callable[[], Rest]] = {}
    for (diameter, drill), clearance in itertools.product(REST_SIZES, REST_CLEARANCES):
        size = (diameter, drill)
        vias = f"{diameter:g}/{drill:g} mm at {clearance:g} mm"
        for start, gap in starts.items():
            cases[f"free {vias}, {start} start"] = partial(
                pair_rest, size, clearance, gap
            )
        cases[f"on a route {vias}"] = partial(route_rest, size, clearance)
        for zone, (start, gap) in itertools.product(
            REST_ZONE_CLEARANCES, starts.items()
        ):
            cases[f"GND in a {zone:g} mm zone {vias}, {start} start"] = partial(
                pair_rest, size, clearance, gap, zone
            )
        for start, gap in starts.items():
            cases[f"beside a GND pad {vias}, {start} start"] = partial(
                pad_rest, size, clearance, gap
            )
    return cases


def rest_sweep() -> None:
    """Where a signal via rests against its return via or a GND pad: the
    gap past the distance they keep, against the gap at which a free pair's
    push and pull cancel (`conftest.neutral_distance`)."""
    params = rest_options().params
    print(
        f"Return vias at `kibends smooth`'s defaults; a GND zone has "
        f"{REST_ZONE_MIN_WIDTH:g} mm minimum width; a GND pad is "
        f"{PROTO_PAD:g} mm across with a {PROTO_DRILL:g} mm hole; a near start "
        f"is {REST_NEAR:g} mm past the distance kept, a far one "
        f"{REST_FAR_SHORT:g} mm short of the range.\n"
    )
    print(
        "| case | kept mm | rest gap mm | free pair's neutral gap mm | result |"
        "\n|---|---|---|---|---|"
    )
    for name, case in rest_cases().items():
        if ARGS.case not in name:
            continue
        rest = case()
        neutral = (
            f"{conftest.neutral_distance(params, rest.kept) - rest.kept:.4f}"
            if rest.vias
            else "—"
        )
        print(
            f"| {name} | {rest.kept:.4f} | {rest.gap:.4f} | {neutral} "
            f"| {rest.termination} |",
            flush=True,
        )


QFN_SIDE_PADS = 12
QFN_PITCH = 0.5
QFN_PAD = (0.25, 0.8)
"""mm, a QFN-48's pads across and along their row's outward direction."""
QFN_ROW = 3.4
"""mm from the part's centre to each row of its pads' anchors."""
QFN_EXPOSED = 5.15
"""mm, the side of its square exposed pad."""
QFN_KNEE = 1.2
"""mm past its pad's anchor, outward, where each fan-out track turns."""
QFN_REACH = 7.0
"""mm past its pad's anchor, outward, where each fan-out track ends."""
QFN_SPREAD = 1.6
"""How many times their pads' pitch the fan-out tracks' far ends lie apart."""
QFN_AT = (0.3, 0.2)
QFN_ROTATION = 5.0
"""Where the QFN is drawn, mm, and rotated by how many degrees, off the
centre and the angle its fan-out pulls it to."""
QFN_BOARD = ((-13.0, -13.0), (13.0, -13.0), (13.0, 13.0), (-13.0, 13.0), (-13.0, -13.0))

PASSIVE_PITCH = 3.5
"""mm along the route between chained passives' centres."""
PASSIVE_OFFSET = 0.6
PASSIVE_ROTATION = 15.0
"""How far each chained passive is drawn off the route, mm, and rotated by
how many degrees, alternately to either side."""
PASSIVES = 24
"""How many passives the long chain holds."""


def qfn(*, fixed: bool) -> BodiesScenario:
    """A QFN-48 at QFN_AT rotated QFN_ROTATION degrees: twelve pads of their own
    nets on each side, an exposed GND pad, and from each side pad a chain
    that runs out QFN_KNEE in the part's frame and on to a far end fanned
    out about the board's origin, so that the chains pull the part toward
    the origin unrotated. With `fixed` its copper is static and no body."""
    sides = ((0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0))
    first = -(QFN_SIDE_PADS - 1) / 2 * QFN_PITCH
    pads: list[snapshot.Pad] = []
    routes: list[tuple[str, Point2, Point2]] = []
    for (ox, oy), k in itertools.product(sides, range(QFN_SIDE_PADS)):
        along = first + k * QFN_PITCH
        across = (-oy, ox)
        at = (QFN_ROW * ox + along * across[0], QFN_ROW * oy + along * across[1])
        net = f"Q{len(pads)}"
        size = QFN_PAD if ox == 0.0 else (QFN_PAD[1], QFN_PAD[0])
        pads.append(
            scenarios.smd_pad(
                f"U1-{len(pads) + 1}",
                net,
                QFN_AT,
                QFN_ROTATION,
                at,
                scenarios.rect(QFN_AT, QFN_ROTATION, at, size),
            )
        )
        knee = scenarios.rotated(
            QFN_AT, QFN_ROTATION, (at[0] + QFN_KNEE * ox, at[1] + QFN_KNEE * oy)
        )
        reach = QFN_ROW + QFN_REACH
        spread = QFN_SPREAD * along
        far = (reach * ox + spread * across[0], reach * oy + spread * across[1])
        routes.append((net, knee, far))
    exposed = (0.0, 0.0)
    pads.append(
        scenarios.smd_pad(
            "U1-49",
            "GND",
            QFN_AT,
            QFN_ROTATION,
            exposed,
            scenarios.rect(QFN_AT, QFN_ROTATION, exposed, (QFN_EXPOSED, QFN_EXPOSED)),
        )
    )
    snapshot = scenarios.body_board(pads, outline=QFN_BOARD)
    board = BodyBoard.of(snapshot, () if fixed else [p.id for p in pads])
    chains = tuple(
        board.chain(f"fan {k}", net, pad.position, knee, far)
        for k, (pad, (net, knee, far)) in enumerate(zip(pads, routes, strict=False))
    )
    ends = tuple(ChainEnd(k, False) for k in range(len(chains)))
    bodies = () if fixed else (board.body("U1", pads, ends),)
    return BodiesScenario("qfn", chains, bodies, drawn=() if fixed else (tuple(pads),))


HEADER_COLUMNS = 8
HEADER_PITCH = 2.54
"""A header's pins in each of its two rows, and their pitch, mm."""
HEADER_AT = (0.4, -0.3)
HEADER_ROTATION = 4.0
"""Where a header is drawn and how far it is rotated, degrees, off where
its chains pull it."""
HEADER_REACH = 8.0
"""How far beyond a header's rows its chains end, mm."""
HEADER_SPREAD = 1.5
"""How much its chains fan out along the rows, as a factor of each pin's
offset."""
HEADER_BOARD = (
    (-16.0, -13.0),
    (16.0, -13.0),
    (16.0, 13.0),
    (-16.0, 13.0),
    (-16.0, -13.0),
)
"""The header case's board outline."""


def header(*, fixed: bool) -> BodiesScenario:
    """A through-hole header of two rows of HEADER_COLUMNS plated pins at
    HEADER_PITCH, each of its own net, at HEADER_AT rotated HEADER_ROTATION
    degrees, and from each pin a chain out from its row to a far end
    fanned out about the board's origin, so that the chains pull the
    header there unrotated. With `fixed` its copper is static and no body."""
    first = -(HEADER_COLUMNS - 1) / 2 * HEADER_PITCH
    pads: list[snapshot.Pad] = []
    fars: list[Point2] = []
    for side, k in itertools.product((-1.0, 1.0), range(HEADER_COLUMNS)):
        at = (first + k * HEADER_PITCH, side * HEADER_PITCH / 2)
        pads.append(
            scenarios.tht_pad(
                f"J1-{len(pads) + 1}", f"H{len(pads)}", HEADER_AT, HEADER_ROTATION, at
            )
        )
        fars.append((HEADER_SPREAD * at[0], side * HEADER_REACH))
    board_snapshot = scenarios.body_board(pads, outline=HEADER_BOARD)
    board = BodyBoard.of(board_snapshot, () if fixed else [p.id for p in pads])
    chains = tuple(
        board.chain(f"pin {k}", pad.net, pad.position, far)
        for k, (pad, far) in enumerate(zip(pads, fars, strict=True))
    )
    ends = tuple(ChainEnd(k, False) for k in range(len(chains)))
    bodies = () if fixed else (board.body("J1", pads, ends),)
    return BodiesScenario(
        "header", chains, bodies, drawn=() if fixed else (tuple(pads),)
    )


def chained_passives(count: int, *, fixed: bool) -> BodiesScenario:
    """`count` 0603 parts in a row along the route from (0, 0), each
    PASSIVE_PITCH from the last, drawn PASSIVE_OFFSET off the route and
    rotated PASSIVE_ROTATION degrees, alternately to either side, chained pad to
    pad: a chain from (0, 0) to the first part's pad 1, one from each
    part's pad 2 to the next one's pad 1, each of its own net, and one from
    the last part's pad 2 to the route's end. With `fixed` their copper is
    static and no body."""
    parts = [
        scenarios.part_0603(
            f"R{k + 1}",
            (f"N{k}", f"N{k + 1}"),
            (PASSIVE_PITCH * (k + 1), PASSIVE_OFFSET * (-1) ** k),
            PASSIVE_ROTATION * (-1) ** k,
        )
        for k in range(count)
    ]
    pads = [pad for part in parts for pad in part]
    end = (PASSIVE_PITCH * (count + 1), 0.0)
    outline = (
        (-2.0, -5.0),
        (end[0] + 2.0, -5.0),
        (end[0] + 2.0, 5.0),
        (-2.0, 5.0),
        (-2.0, -5.0),
    )
    snapshot = scenarios.body_board(pads, outline=outline)
    board = BodyBoard.of(snapshot, () if fixed else [p.id for p in pads])
    stops = [(0.0, 0.0), *(p.position for p in pads), end]
    chains = tuple(
        board.chain(f"link {k}", f"N{k}", stops[2 * k], stops[2 * k + 1])
        for k in range(count + 1)
    )
    bodies = (
        ()
        if fixed
        else tuple(
            board.body(f"R{k + 1}", part, (ChainEnd(k, True), ChainEnd(k + 1, False)))
            for k, part in enumerate(parts)
        )
    )
    return BodiesScenario(
        "chained passives", chains, bodies, drawn=() if fixed else tuple(parts)
    )


@dataclass
class BurstCosts:
    """What a run's bursts cost and moved, as its report gives them."""

    by_level: dict[int, tuple[int, float]]
    """Per level of the schedule, its bursts' energy evaluations and the
    seconds they took."""
    changes: list[float]
    """Each outer iteration's largest change, mm."""

    def per_evaluation(self, level: int | None = None) -> float:
        """Seconds per energy evaluation, at `level` or over the run."""
        costs = (
            list(self.by_level.values())
            if level is None
            else [self.by_level.get(level, (0, 0.0))]
        )
        evaluations = sum(n for n, _ in costs)
        return sum(s for _, s in costs) / evaluations if evaluations else math.nan


@contextmanager
def burst_costs() -> Generator[BurstCosts]:
    """The cost of each burst the optimizer reports, by level, and the
    change of each outer iteration."""
    costs = BurstCosts({}, [])
    done = cast(
        Callable[[Problem, _core.BurstNotice], None],
        getattr(optimize_module, "_burst_done"),  # noqa: B009
    )
    progress = cast(
        Callable[[_core.ProgressNotice, float], str],
        getattr(optimize_module, "_progress"),  # noqa: B009
    )

    def burst_done(problem: Problem, notice: _core.BurstNotice) -> None:
        n, seconds = costs.by_level.get(notice.level, (0, 0.0))
        costs.by_level[notice.level] = (
            n + notice.evaluations,
            seconds + notice.evaluating,
        )
        done(problem, notice)

    def progressed(notice: _core.ProgressNotice, elapsed: float) -> str:
        costs.changes.append(notice.change)
        return progress(notice, elapsed)

    setattr(optimize_module, "_burst_done", burst_done)  # noqa: B010
    setattr(optimize_module, "_progress", progressed)  # noqa: B010
    try:
        yield costs
    finally:
        setattr(optimize_module, "_burst_done", done)  # noqa: B010
        setattr(optimize_module, "_progress", progress)  # noqa: B010


def scenario_body_cases() -> dict[str, tuple[Callable[[], BodiesScenario], str | None]]:
    """The body group's scenarios by name, each with the name of its fixed
    twin, the same copper static and no body, or None for a twin."""
    return {
        "0603 in a route, fixed": (
            partial(scenarios.part_in_route, others=True, fixed=True),
            None,
        ),
        "0603 in a route, rotating": (
            partial(scenarios.part_in_route, others=True),
            "0603 in a route, fixed",
        ),
        "0603 in a route, rotation held": (
            partial(scenarios.part_in_route, others=True, rotates=False),
            "0603 in a route, fixed",
        ),
        "QFN-48 fanned out, fixed": (partial(qfn, fixed=True), None),
        "QFN-48 fanned out, rotating": (
            partial(qfn, fixed=False),
            "QFN-48 fanned out, fixed",
        ),
        "2x8 header fanned out, fixed": (partial(header, fixed=True), None),
        "2x8 header fanned out, moving": (
            partial(header, fixed=False),
            "2x8 header fanned out, fixed",
        ),
        "two 0603s joined, fixed": (partial(chained_passives, 2, fixed=True), None),
        "two 0603s joined, moving": (
            partial(chained_passives, 2, fixed=False),
            "two 0603s joined, fixed",
        ),
        f"{PASSIVES} 0603s chained, fixed": (
            partial(chained_passives, PASSIVES, fixed=True),
            None,
        ),
        f"{PASSIVES} 0603s chained, moving": (
            partial(chained_passives, PASSIVES, fixed=False),
            f"{PASSIVES} 0603s chained, fixed",
        ),
    }


BODY_HEADER = (
    "| case | wall s | evaluations | bursts | ms per evaluation "
    "| outline vertices | outline share by level | edges moved back "
    "| rejected trials | change per burst mm | result |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|"
)


def body_note(scenario: BodiesScenario, result: RunResult) -> str:
    """How a body run ended: its termination, its chains' summed length,
    and how far its bodies rotated and their pads' anchors moved at most."""
    total = sum(length(c.polyline) for c in result.chains)
    note = f"{result.termination.value}; chains {total:.3f} mm"
    if result.bodies:
        rotated = max(abs(math.degrees(b.angle)) for b in result.bodies)
        moved = max(
            float(np.linalg.norm(pose.apply(anchors) - anchors, axis=1).max())
            for pose, pads in zip(result.bodies, scenario.drawn, strict=True)
            for anchors in [np.array([p.position for p in pads])]
        )
        note += f"; rotated up to {rotated:.1f}°, anchors moved up to {moved:.2f} mm"
    return note


WHOLE_ROWS = 4
WHOLE_COLUMNS = 8
"""The rows of the whole-board body case, and the parts in each."""
WHOLE_ROW_PITCH = 3.0
"""mm between the whole-board case's routes."""
WHOLE_PAD_OFFSET = 0.8
"""How far each of a whole-board part's two pads lies from its centre
along the row, mm."""
WHOLE_YARD_MARGIN = 0.25
"""How far a whole-board part's courtyard lies beyond its pads, mm."""


def whole_board_part(ref: str, nets: tuple[str, str], at: Point2) -> FootprintInstance:
    """A two-pad part centred `at`, its pads of `nets` WHOLE_PAD_OFFSET to
    either side along x, its courtyard WHOLE_YARD_MARGIN beyond them."""
    x, y = at
    left, right = x - WHOLE_PAD_OFFSET, x + WHOLE_PAD_OFFSET
    h = conftest.PAD_HALF_SIZE + WHOLE_YARD_MARGIN
    return kipy_footprint(
        ref,
        ref,
        items=[
            kipy_pad(f"{ref}-1", nets[0], left, y, number="1"),
            kipy_pad(f"{ref}-2", nets[1], right, y, number="2"),
            kipy_rectangle(
                (left - h, y - h),
                (right + h, y + h),
                layer=BoardLayer.BL_F_CrtYd,
                shape_id=f"{ref}-yard",
            ),
        ],
        position=at,
    )


def whole_board() -> CommitBoard:
    """WHOLE_ROWS routes WHOLE_ROW_PITCH apart, each through WHOLE_COLUMNS
    parts with courtyards chained pad to pad as `chained_passives` chains
    them, PASSIVE_PITCH apart and drawn PASSIVE_OFFSET off the route,
    alternately to either side, nothing selected: the chains pull each
    part onto its route and toward its neighbours, whose courtyards stop
    it."""
    parts: list[FootprintInstance] = []
    tracks: list[Track] = []
    for row in range(WHOLE_ROWS):
        y = row * WHOLE_ROW_PITCH
        stops: list[Point2] = [(0.0, y)]
        for k in range(WHOLE_COLUMNS):
            at = (PASSIVE_PITCH * (k + 1), y + PASSIVE_OFFSET * (-1) ** k)
            nets = (f"W{row}_{k}", f"W{row}_{k + 1}")
            parts.append(whole_board_part(f"R{row}_{k + 1}", nets, at))
            stops += [
                (at[0] - WHOLE_PAD_OFFSET, at[1]),
                (at[0] + WHOLE_PAD_OFFSET, at[1]),
            ]
        stops.append((PASSIVE_PITCH * (WHOLE_COLUMNS + 1), y))
        tracks += [
            kipy_track(f"w{row}_{k}", f"W{row}_{k}", stops[2 * k], stops[2 * k + 1])
            for k in range(WHOLE_COLUMNS + 1)
        ]
    return CommitBoard(tracks=list[Track | ArcTrack](tracks), footprints=parts)


BodyRun = Callable[[], str]
"""A body case made ready to run, which runs it and returns its result's
note."""


def scenario_run(make: Callable[[], BodiesScenario]) -> BodyRun:
    """The scenario `make` makes, through the optimizer at `kibends
    smooth`'s defaults."""
    scenario = make()
    options = smooth_options()

    def go() -> str:
        result = optimize_chains(
            scenario.chains,
            options.params,
            options.settings,
            scenario.vias,
            bodies=scenario.bodies,
            pair_gaps=scenario.pair_gaps,
            allow_via_in_pad=scenario.allow_via_in_pad,
        )
        return body_note(scenario, result)

    return go


def whole_board_run(*, move: bool) -> BodyRun:
    """`whole_board` end to end through a fake KiCad, as `kibends smooth
    --all --dry-run` runs it, with `--move-footprints` if `move`."""
    board = whole_board()
    options = replace(
        smooth_options(),
        dry_run=True,
        scope=pipeline.ScopeOption.BOARD,
        move_footprints=move,
    )

    def go() -> str:
        report = smooth_board(board, options)
        total = sum(c.after.length for c in report.chains)
        note = f"{report.termination.value}; chains {total:.3f} mm"
        moved = [f for f in report.footprints if f.moved]
        if report.footprints:
            rotated = max(abs(f.rotation) for f in report.footprints)
            farthest = max(math.dist(f.start, f.end) for f in report.footprints)
            note += (
                f"; {len(moved)} of {len(board.footprints)} parts moved, "
                f"up to {farthest:.2f} mm, rotated up to {rotated:.1f}°, "
                f"{len(report.fixed_footprints)} fixed"
            )
        return note

    return go


def body_cases() -> dict[str, tuple[Callable[[], BodyRun], str | None]]:
    """The body group's cases by name, each with the name of its fixed
    twin, the same copper static and no body, or None for a twin."""
    scenario_cases = {
        name: (partial(scenario_run, make), twin)
        for name, (make, twin) in scenario_body_cases().items()
    }
    whole = f"{WHOLE_ROWS * WHOLE_COLUMNS} parts in {WHOLE_ROWS} rows, whole board"
    return {
        **scenario_cases,
        f"{whole}, fixed": (partial(whole_board_run, move=False), None),
        f"{whole}, moving": (partial(whole_board_run, move=True), f"{whole}, fixed"),
    }


def bodies() -> None:
    """Each body case once at `kibends smooth`'s defaults, TIME_LIMIT at
    each spacing; the share of its evaluations' time that its outlines
    take is measured against its fixed twin, level by level."""
    print(BODY_HEADER)
    measured: dict[str, BurstCosts] = {}
    for name, (make, twin) in body_cases().items():
        if ARGS.case not in name:
            continue
        go = make()
        with counted() as count, burst_costs() as costs, built() as problems:
            began = time.perf_counter()
            note = go()
            wall = time.perf_counter() - began
        measured[name] = costs
        problem = problems[-1]
        state = problem.state
        members = range(len(problem.members))
        rigid = sum(len(state.member(i, True)[0]) for b in problem.outlines for i in b)
        vertices = sum(len(state.member(i, True)[0]) for i in members)
        back = sum(state.member(i, True)[2] for i in members) + sum(
            state.via(k, True)[1] for k in range(len(problem.vias))
        )
        fixed = None if twin is None else measured.get(twin)
        shares = (
            "—"
            if fixed is None
            else " / ".join(
                f"{1 - fixed.per_evaluation(level) / costs.per_evaluation(level):.0%}"
                for level in sorted(costs.by_level)
                if level in fixed.by_level
            )
        )
        changes = costs.changes
        change = (
            f"median {float(np.median(changes)):.4f}, last {changes[-1]:.4f}"
            if changes
            else "—"
        )
        print(
            f"| {name} | {wall:.2f} | {count.evaluations} | {count.bursts} "
            f"| {1000 * costs.per_evaluation():.3f} | {rigid} of {vertices} "
            f"| {shares} | {back} | {count.rejected} | {change} "
            f"| {note}; {len(problem.members)} members |",
            flush=True,
        )


def main() -> None:
    logger.remove()
    print(f"Source: {ROOT}\n")
    if ARGS.only in (None, "grid"):
        grid()
        print()
    if ARGS.only in (None, "proto"):
        proto()
        print()
    if ARGS.only in (None, "crossed"):
        crossed()
        print()
    if ARGS.only in (None, "scenarios"):
        scenarios_table()
        print()
    if ARGS.only in (None, "bus"):
        bus()
        print()
    if ARGS.only in (None, "joint"):
        joint()
        print()
    if ARGS.only in (None, "return"):
        return_vias()
        print()
    if ARGS.only in (None, "rest"):
        rest_sweep()
        print()
    if ARGS.only in (None, "body"):
        bodies()


if __name__ == "__main__":
    main()
