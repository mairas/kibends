from typing import cast

import kipy
import pytest
from conftest import Box, FakeBoard, FakeKiCad, ViewBoard, ViewKiCad
from kipy.errors import ApiError
from kipy.errors import ConnectionError as KiCadConnectionError
from kipy.proto.common.commands.editor_commands_pb2 import RunActionStatus
from kipy.proto.common.envelope_pb2 import ApiStatusCode

from kibends.panel.zoom import select_and_zoom
from kibends.present import error_message
from kibends.run import NoBoardError
from kibends.snapshot import SelectionError

FIT = "common.Control.zoomFitSelection"
OUT = "common.Control.zoomOutCenter"
SELECT = ["boxes", "clear", "add"]
"""The calls before the view changes."""

VIA = Box(10, 20, 0.6, 0.6)


def zoom(board: ViewBoard, *ids: str) -> None:
    select_and_zoom(ids, make=lambda: cast(kipy.KiCad, ViewKiCad(board)))


class TestView:
    def test_a_small_selection_is_fitted_then_zoomed_out_to_5_mm(self) -> None:
        board = ViewBoard(boxes={"via": VIA})

        zoom(board, "via")

        assert board.calls == [*SELECT, FIT, *[OUT] * 5]

    @pytest.mark.parametrize("size", [5.0, 12.0])
    def test_a_selection_of_5_mm_or_more_is_only_fitted(self, size: float) -> None:
        board = ViewBoard(boxes={"track": Box(0, 0, 0.2, size)})

        zoom(board, "track")

        assert board.calls == [*SELECT, FIT]

    def test_a_selection_just_under_5_mm_is_zoomed_out_once(self) -> None:
        board = ViewBoard(boxes={"track": Box(0, 0, 4.9, 0.2)})

        zoom(board, "track")

        assert board.calls == [*SELECT, FIT, OUT]

    def test_the_view_covers_every_item(self) -> None:
        """Two vias, each far under 5 mm, whose boxes span 6 mm."""
        board = ViewBoard(boxes={"a": VIA, "b": VIA._replace(x=VIA.x - 5.4)})

        zoom(board, "a", "b")

        assert board.calls == [*SELECT, FIT]

    def test_an_empty_box_does_not_stretch_the_view_to_it(self) -> None:
        board = ViewBoard(boxes={"via": VIA, "empty": Box(0, 0, 0, 0)})

        zoom(board, "via", "empty")

        assert board.selected == ["via", "empty"]
        assert board.calls == [*SELECT, FIT, *[OUT] * 5]

    def test_only_empty_boxes_are_selected_and_fitted(self) -> None:
        board = ViewBoard(boxes={"empty": Box(0, 0, 0, 0)})

        zoom(board, "empty")

        assert board.selected == ["empty"]
        assert board.calls == [*SELECT, FIT]


class TestSelection:
    def test_replaces_the_selection(self) -> None:
        board = ViewBoard(boxes={"via": VIA, "pad": VIA}, selected=["old"])

        zoom(board, "via", "pad")

        assert board.selected == ["via", "pad"]

    def test_an_item_no_longer_on_the_board_is_left_out(self) -> None:
        board = ViewBoard(boxes={"via": VIA})

        zoom(board, "gone", "via")

        assert board.selected == ["via"]
        assert board.calls == [*SELECT, FIT, *[OUT] * 5]

    def test_no_item_left_fails_and_keeps_the_selection(self) -> None:
        board = ViewBoard(selected=["old"])

        with pytest.raises(SelectionError) as raised:
            zoom(board, "gone")

        assert board.selected == ["old"]
        assert board.calls == ["boxes"]
        assert "no longer on the board" in error_message(raised.value)

    def test_nothing_selected_fails_without_moving_the_view(self) -> None:
        board = ViewBoard(boxes={"via": VIA}, unselectable={"via"})

        with pytest.raises(SelectionError) as raised:
            zoom(board, "via")

        assert board.calls == SELECT
        assert "selected none" in error_message(raised.value)


class TestFailures:
    def test_busy_on_the_first_call_sends_nothing_more(self) -> None:
        busy = ApiError("busy", code=ApiStatusCode.AS_BUSY)
        board = ViewBoard(boxes={"via": VIA}, errors={"boxes": busy})

        with pytest.raises(ApiError) as raised:
            zoom(board, "via")

        assert raised.value is busy
        assert board.calls == ["boxes"]

    def test_a_connection_lost_midway_sends_nothing_more(self) -> None:
        lost = KiCadConnectionError("gone")
        board = ViewBoard(boxes={"via": VIA}, errors={"add": lost})

        with pytest.raises(KiCadConnectionError):
            zoom(board, "via")

        assert board.calls == SELECT

    @pytest.mark.parametrize(
        ("action", "calls"), [(FIT, [*SELECT, FIT]), (OUT, [*SELECT, FIT, OUT])]
    )
    def test_an_action_kicad_does_not_run_is_named(
        self, action: str, calls: list[str]
    ) -> None:
        board = ViewBoard(
            boxes={"via": VIA}, statuses={action: RunActionStatus.RAS_INVALID}
        )

        with pytest.raises(ApiError) as raised:
            zoom(board, "via")

        assert board.calls == calls
        message = error_message(raised.value)
        assert action in message
        assert "RAS_INVALID" in message

    def test_no_board_open(self) -> None:
        class Empty(FakeKiCad):
            def get_board(self) -> FakeBoard:
                raise ApiError("Expected to be able to retrieve at least one board")

        with pytest.raises(NoBoardError):
            select_and_zoom(["via"], make=lambda: cast(kipy.KiCad, Empty(FakeBoard())))
