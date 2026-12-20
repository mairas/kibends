"""What the optimizer returns (`optimize.optimize_chains`): a `RunResult`
with a `ChainResult` per chain, a `ViaResult` per moving via, a
`PairResult` per coupled section and a `BodyResult` per moving footprint,
each chain's and section's statistics before the run (`PolylineStats`,
from `polylines.measure`) and how the run ended (`Termination`).
`OptimizeResult` is the single-chain form `optimize.optimize` returns.
`run` turns these into its reports.
"""

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from kibends.chain import Point2
from kibends.energy import BoolArray, FloatArray
from kibends.pair_blocks import PairBlock
from kibends.pairs import BendCheck


class Termination(Enum):
    CONVERGED = "converged"
    NOTHING_TO_DO = "nothing to do"
    ITERATION_CAP = "iteration cap reached"
    TIME_LIMIT = "time limit reached"
    STOPPED = "stopped"
    """The caller's stop answered true before the time limit passed; the
    run keeps its best state as at a time limit."""
    GAVE_UP = "stopped on abnormal bursts"
    """Every problem settled, some of them only after
    `optimize.MAX_ABNORMAL_BURSTS` abnormal bursts in a row, before or
    after a hold built the problem again (`optimize.optimize_chains`). The
    best state is used, though it may be short of the minimum."""


@dataclass(frozen=True)
class PolylineStats:
    length: float
    segment_count: int
    tightest_bend_radius: float
    """Smallest discrete radius of curvature after resampling at the spacing;
    infinite for a straight polyline, mm."""


@dataclass(frozen=True)
class OptimizeResult:
    polyline: FloatArray
    fixed: BoolArray
    """Pinned vertices of `polyline`; simplification keeps them."""
    termination: Termination
    iterations: int
    rejected_edges: int
    """Edges whose burst moves were undone because they crossed an obstacle."""
    abnormal_bursts: int
    """Bursts L-BFGS ended abnormally; each was judged like any other."""
    before: PolylineStats
    after: PolylineStats


@dataclass(frozen=True)
class ChainResult:
    polyline: FloatArray
    fixed: BoolArray
    """Pinned vertices of `polyline`; simplification keeps them."""
    rejected_edges: int
    """Edges whose burst moves were undone because they crossed an obstacle."""
    before: PolylineStats


@dataclass(frozen=True)
class ViaResult:
    position: Point2
    rejected_edges: int
    """End edges of its chains whose crossing an obstacle undid its move."""


@dataclass(frozen=True)
class BodyResult:
    """A moving footprint's pose: the rigid motion p ↦ R(angle) p +
    translation of the board frame that takes its drawn copper to where the
    run leaves it, its carried chain ends with it: fitted by least squares
    from its drawn outlines to their final state over its own pose
    variables, its translation alone where its rotation is held, then moved by
    the shift that keeps a chain it carries a track's length
    (`optimize._Problem.carrier_shift`). The identity, exactly, for a
    footprint that did not move."""

    angle: float
    """Radians, rotating the board's x axis toward its y axis: clockwise as
    KiCad shows the board, whose y points down. Exactly 0 where its
    rotation is held."""
    translation: Point2
    """mm."""

    def apply(self, points: FloatArray) -> FloatArray:
        """`points`, (n, 2) in the board frame, moved by the pose."""
        c, s = math.cos(self.angle), math.sin(self.angle)
        x, y = points[:, 0], points[:, 1]
        dx, dy = self.translation
        return np.column_stack([c * x - s * y + dx, s * x + c * y + dy])


@dataclass(frozen=True)
class PairResult:
    block: PairBlock
    """The section as the run took it."""
    centreline: FloatArray
    fixed: BoolArray
    """The vertices of `centreline` that simplification keeps: those the run
    pinned, but the direction pins of a section it moved that
    `PairBlock.mergeable_pins` gives, as a merged edge stays within the
    chord tolerance of them. Those bounding an uneven end's edge stay."""
    a: FloatArray
    b: FloatArray
    """The two tracks along `centreline`, b running the same way as a; the
    section's own tracks when the run did nothing."""
    rejected_edges: int
    before: PolylineStats
    """Of the starting centreline."""
    bend: BendCheck | None
    """The centreline's bend radius against the limit of the section's
    gap: its routing's for a section held because that bends too
    tightly, its result's for one the run moved; else None."""

    def kept(self) -> tuple[FloatArray, FloatArray]:
        """The tracks the run leaves: the section's own where it is held or
        the run did nothing, else `a` and `b`."""
        if self.block.held or self.bend is None:
            given = self.block.given
            return given.a.points, given.b.points
        return self.a, self.b


@dataclass(frozen=True)
class RunResult:
    chains: tuple[ChainResult, ...]
    """In the order the chains were given."""
    termination: Termination
    iterations: int
    """Outer iterations, each giving the problem one burst unless it has
    settled."""
    vias: tuple[ViaResult, ...] = ()
    """In the order the vias were given."""
    pairs: tuple[PairResult, ...] = ()
    """In the order the coupled sections were given."""
    bodies: tuple[BodyResult, ...] = ()
    """In the order the bodies were given."""
    gave_up: tuple[tuple[str, int], ...] = ()
    """The problem, by description, if it was given up on after abnormal
    bursts in a row, and how many there were."""
    abnormal: tuple[tuple[str, int], ...] = ()
    """The problem, by description, if L-BFGS ended some of its bursts
    abnormally, and how many. A burst moves every chain, section and via,
    so it is counted once."""
    before_final_spacing: bool = False
    """Whether the caller's stop ended the run while the problem ran at a
    coarse level or had taken no
    step: its result is that level's best state subdivided to the final
    spacing, or, where that costs more than its input, no coarse burst
    ended normally or it took no step, its input."""
