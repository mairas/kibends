"""Shows items in KiCad's PCB editor (`select_and_zoom`): replaces the
editor's selection with them and fits the view to it, no closer than
`MIN_VIEW_MM`."""

import math
from collections.abc import Callable, Sequence

import kipy
import kipy.board
from kipy.errors import ApiError
from kipy.proto.common.commands.editor_commands_pb2 import (
    AddToSelection,
    BoundingBoxMode,
    GetBoundingBox,
    GetBoundingBoxResponse,
    RunActionStatus,
    SelectionResponse,
)
from kipy.proto.common.types.base_types_pb2 import KIID, Box2

from kibends.chain import NM_PER_MM
from kibends.panel.probe import connect
from kibends.run import open_board
from kibends.snapshot import SelectionError

MIN_VIEW_MM = 5.0
"""The least of the board a view shows across its window."""
ZOOM_STEP = 1.58
"""How much wider one zoom-out step makes the view: the mean ratio of
KiCad's default zoom presets, whose own ratios are 1.4 to 1.8. Presets the
user changed make `MIN_VIEW_MM` approximate."""
FIT_ACTION = "common.Control.zoomFitSelection"
ZOOM_OUT_ACTION = "common.Control.zoomOutCenter"


def select_and_zoom(
    ids: Sequence[str], *, make: Callable[[], kipy.KiCad] = connect
) -> None:
    """Replace the selection in the open board with the items `ids` and fit
    the view to them, on a KiCad connection of its own.

    Items no longer on the board are left out. `SelectionError` when none
    is left, which keeps the user's selection, or when KiCad selects none;
    `ApiError` when KiCad refuses a request or does not run a zoom action;
    `run.NoBoardError` and kipy's `ConnectionError` as from a probe. A
    failure ends the call, leaving what KiCad had done by then.
    """
    kicad = make()
    board = open_board(kicad)
    found = _boxes(board, ids)
    if not found.items:
        raise SelectionError("The items at this place are no longer on the board")
    board.clear_selection()
    if not _add_to_selection(board, found.items):
        raise SelectionError("KiCad selected none of the items at this place")
    _run_action(kicad, FIT_ACTION)
    for _ in range(_zoom_out_steps(_extent(found.boxes))):
        _run_action(kicad, ZOOM_OUT_ACTION)


def _boxes(board: kipy.board.Board, ids: Sequence[str]) -> GetBoundingBoxResponse:
    """The items of `ids` that KiCad finds, and their bounding boxes.

    kipy's get_item_bounding_box takes whole items, not ids, and does not
    say which of them it found.
    """
    command = GetBoundingBox(mode=BoundingBoxMode.BBM_ITEM_ONLY)
    command.header.document.CopyFrom(board.document)
    command.items.extend(KIID(value=i) for i in ids)
    return board.client.send(command, GetBoundingBoxResponse)


def _add_to_selection(board: kipy.board.Board, ids: Sequence[KIID]) -> bool:
    """Whether anything is selected after adding the items `ids`, sent
    without kipy's add_to_selection for the reason `commit._select` gives."""
    command = AddToSelection()
    command.header.document.CopyFrom(board.document)
    command.items.extend(ids)
    return bool(board.client.send(command, SelectionResponse).items)


def _extent(boxes: Sequence[Box2]) -> float:
    """The larger side, in mm, of the box around `boxes`, leaving out those
    of no size, whose position means nothing; 0 when none has a size."""
    sized = [b for b in boxes if b.size.x_nm or b.size.y_nm]
    if not sized:
        return 0.0
    width = max(b.position.x_nm + b.size.x_nm for b in sized) - min(
        b.position.x_nm for b in sized
    )
    height = max(b.position.y_nm + b.size.y_nm for b in sized) - min(
        b.position.y_nm for b in sized
    )
    return max(width, height) / NM_PER_MM


def _zoom_out_steps(extent: float) -> int:
    """How many steps widen a view of `extent` mm to `MIN_VIEW_MM`; none for
    an extent of 0, which no number of steps would."""
    if extent <= 0 or extent >= MIN_VIEW_MM:
        return 0
    return math.ceil(math.log(MIN_VIEW_MM / extent, ZOOM_STEP))


def _run_action(kicad: kipy.KiCad, action: str) -> None:
    status = kicad.run_action(action).status
    if status != RunActionStatus.RAS_OK:
        raise ApiError(f"{action} answered {RunActionStatus.Name(status)}")
