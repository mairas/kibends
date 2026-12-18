"""One unhop run: find the layer-change detours, judge which may move,
and remove those in one commit.

The command line and the panel both call `run_unhop` and present the
`UnhopReport` it hands back; it prints nothing. A run reads the selection,
or the whole board when nothing is selected, then every track, arc and via
of the board once, in integer nanometres, and finds the detours among them
(`detours.find`). Only when it finds some does it read the board's copper,
for the found detours' layers and with the contacts and zones of their vias
alone, and judge them (`detours.judge`), with the clearances the project
file gives, the board's net names and its groups. The tracks fetched for
the search are handed to that read, so the board's tracks are fetched once.
A hop that branches at a via is left before the read, which it does not
widen.

Each detour left is logged at debug with its reason, its net and its vias'
positions in the run's frame; the report counts them. The moved ones go to
`commit.commit_detours` in one commit, which a selection's run follows by
selecting the moved tracks. The commit re-reads every item it deletes
and every A track at the vias, but not copper added at the vias' centres between the
read and the push, a window `smooth`'s commit leaves too. `run_unhop`
tells `on_stage` `Stage.READING`, then `Stage.COMMITTING` when there is
something to commit. It takes no stop: nearly all of a run is KiCad
answering requests, which a stop could not interrupt.
Positions in the report stay in the board frame; the `coords.UserFrame` it
carries is what messages print them in.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import kipy
import kipy.board
import kipy.board_types as kbt
from loguru import logger

from kibends.chain import Point2
from kibends.commit import commit_detours
from kibends.coords import UserFrame
from kibends.detours import Detour, Found, Judged, find, judge
from kibends.rules import read_clearances
from kibends.run import (
    KICAD_TIMEOUT_MS,
    ScopeKind,
    Stage,
    client_name,
    open_board,
    push_board,
)
from kibends.snapshot import (
    BoardSnapshot,
    SelectionError,
    Via,
    arc_from_kipy,
    grouped_ids,
    read_selection,
    read_user_frame,
    read_vias,
    segment_from_track,
    selected_items,
)

__all__ = ["RemovedDetour", "SelectionError", "UnhopReport", "run_unhop"]


@dataclass(frozen=True)
class RemovedDetour:
    net: str
    vias: tuple[Point2, Point2]
    """The deleted vias' centres, the smaller id first, mm."""
    layer: str
    """The layer the path left, B."""
    to_layer: str
    """The layer it moved to, A."""
    tracks: int
    """The path's tracks."""


@dataclass(frozen=True)
class UnhopReport:
    removed: tuple[RemovedDetour, ...]
    """By the vias' ids."""
    left: int
    """The detours left as they are, whatever the reason."""
    scope: ScopeKind
    frame: UserFrame
    """The frame to print positions in; the report's stay in the board
    frame."""

    @property
    def committed(self) -> bool:
        return bool(self.removed)

    @property
    def vias(self) -> int:
        """The vias deleted."""
        return sum(len(r.vias) for r in self.removed)

    @property
    def nets(self) -> int:
        """The nets changed."""
        return len({r.net for r in self.removed})


def run_unhop(
    *, on_stage: Callable[[Stage], None] = lambda _stage: None
) -> UnhopReport:
    """Remove the detours selected in KiCad, or every one on the board
    when nothing is selected, in one commit; a selection's run then selects
    the moved tracks.

    Raises on failures that leave nothing to report: no board, a selection
    without tracks or vias (`SelectionError`), a refused commit, or an
    item changed since the read (`commit.BoardChangedError`)."""
    name = client_name()
    board = open_board(kipy.KiCad(client_name=name, timeout_ms=KICAD_TIMEOUT_MS))
    on_stage(Stage.READING)
    frame = read_user_frame(board)
    selected = _selected(board)
    scope = ScopeKind.BOARD if selected is None else ScopeKind.SELECTION
    tracks = board.get_tracks()
    vias = read_vias(board)
    found = find(
        [segment_from_track(t) for t in tracks if isinstance(t, kbt.Track)],
        [arc_from_kipy(a) for a in tracks if isinstance(a, kbt.ArcTrack)],
        vias,
        selected,
    )
    judged = _judged(board, found, tracks, vias)
    for detour, reason in judged.left:
        logger.debug(f"Left {_described(detour, frame)}: {reason.value}")
    report = UnhopReport(
        tuple(_removed(d) for d in judged.moved), len(judged.left), scope, frame
    )
    if judged.moved:
        on_stage(Stage.COMMITTING)
        commit_detours(
            board,
            judged.moved,
            select=selected is not None,
            push_board=push_board(name),
        )
    return report


def _selected(board: kipy.board.Board) -> frozenset[str] | None:
    """The ids of the selected tracks, arcs and vias, a selected group's
    members included; None when nothing is selected."""
    if not selected_items(board):
        return None
    selection = read_selection(board)
    return frozenset(
        {s.id for s in selection.segments} | {v.id for v in selection.vias}
    )


def _judged(
    board: kipy.board.Board,
    found: Found,
    tracks: Sequence[kbt.Track | kbt.ArcTrack],
    vias: Sequence[Via],
) -> Judged:
    """`found` judged against one read of the board; nothing is read when
    nothing but branched hops was found, and the groups, which cost the
    board's text, only when some detour is left to judge besides those
    sharing a via on one layer, which are left whatever else is judged."""
    if not found.detours and not found.overlapping:
        return Judged((), found.left_branched)
    snapshot = BoardSnapshot.read(
        board,
        found.layers,
        found.vias,
        board_vias=vias,
        board_tracks=tracks,
        moved_tracks=found.moved_tracks,
    )
    return judge(
        found,
        snapshot,
        nets=frozenset(n.name for n in board.get_nets()),
        clearances=read_clearances(
            board, edge=None, hole=None, hole_to_hole=None, override_names={}
        ),
        grouped=grouped_ids(board) if found.detours else frozenset[str](),
    )


def _removed(detour: Detour) -> RemovedDetour:
    first, second = detour.vias
    return RemovedDetour(
        detour.net,
        (first.position, second.position),
        detour.layer,
        detour.to_layer,
        len(detour.path),
    )


def _described(detour: Detour, frame: UserFrame) -> str:
    """`detour` as log lines name it, its vias' positions in `frame`."""
    first, second = (frame.point(v.position) for v in detour.vias)
    return (
        f"the detour of {detour.net} on {detour.layer} between the vias at "
        f"{first} and {second}"
    )
