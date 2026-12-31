"""The panel's window on Qt's offscreen platform; skipped without the `gui`
extra."""

import os
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Protocol

import pytest

pytest.importorskip("PySide6.QtWidgets")
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from conftest import FakeBoard
from loguru import logger
from PySide6.QtCore import QCoreApplication, QMimeData, QPoint, Qt
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QFontMetricsF,
    QGuiApplication,
    QImage,
    QPalette,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QLabel,
    QStyleFactory,
    QWidget,
)
from test_panel_controller import (
    LEVELLED,
    PROGRESS,
    SETTINGS_FILE,
    STAGES,
    STOPPED,
    THREE_PLACES,
    UNHOP_STAGES,
    Scripted,
    ScriptedUnhop,
    Shown,
    in_project,
    move,
    refusal,
)
from test_panel_probe import prober, ten_tracks_four_vias
from test_present import part, report

from kibends.coords import UserFrame
from kibends.inside import InsideClearanceError, Violation
from kibends.optimize import Progress
from kibends.panel.controller import (
    FREE_VIAS_CAPTION,
    MINUS,
    MOVE_FOOTPRINTS_OFF,
    ROTATE_FOOTPRINTS_CAPTION,
    SETTINGS_TIP,
    Graph,
    Operation,
    Outcome,
    State,
)
from kibends.panel.curve import (
    FLOOR,
    HEIGHT,
    Axis,
    LengthGraph,
    level_labels,
    nice_step,
    small,
    tick_label,
    x_axis,
    y_axis,
)
from kibends.panel.window import (
    KICAD_PANEL,
    MIN_WIDTH,
    MOVE_FOOTPRINTS_CAPTION,
    PLACES_NOTE,
    REPORT_HEIGHT,
    STYLE,
    WIDTH,
    PanelWindow,
    Poster,
    error_colour,
    start_thread,
)
from kibends.present import Field, PanelFields
from kibends.run import Stage
from kibends.settings import SUFFIX
from kibends.snapshot import SelectionError


@pytest.fixture(scope="session")
def app() -> QApplication:
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def test_the_panels_style_is_one_qt_offers() -> None:
    """`setStyle` with a name Qt lacks keeps the native style without a word."""
    styles = QStyleFactory.keys()
    assert STYLE.casefold() in {style.casefold() for style in styles}


def settle() -> None:
    """Deliver what workers posted."""
    QCoreApplication.processEvents()


class Make(Protocol):
    def __call__(
        self,
        run: Scripted,
        unhop: ScriptedUnhop | None = None,
        *,
        board: FakeBoard | None = None,
        show: Shown | None = None,
    ) -> PanelWindow: ...


@pytest.fixture
def window(app: QApplication) -> Iterator[Make]:
    made: list[PanelWindow] = []

    def make(
        run: Scripted,
        unhop: ScriptedUnhop | None = None,
        *,
        board: FakeBoard | None = None,
        show: Shown | None = None,
    ) -> PanelWindow:
        w = PanelWindow(
            prober(board or ten_tracks_four_vias()),
            run,
            unhop=unhop or ScriptedUnhop(),
            show=show or Shown(),
            spawn=lambda work, daemon: work(),
        )
        made.append(w)
        w.show()
        w.controller.tick()
        settle()
        return w

    yield make
    for w in made:
        w.controller.stop()
        settle()
        if w.confirm is not None:
            w.confirm.done(0)
        w.close()
        w.deleteLater()
    settle()


def texts(widget: QWidget) -> list[str]:
    """The text of every visible label in `widget`."""
    return [label.text() for label in widget.findChildren(QLabel) if label.isVisible()]


class TestLayout:
    def test_shows_the_board_after_reading_it(self, window: Make) -> None:
        w = window(Scripted())

        assert w.windowTitle() == "kibends — board.kicad_pcb"
        assert w.scope.text() == (
            "<b>Whole board</b>: 10 tracks, 4 vias (nothing selected)"
        )
        assert w.progress.text() == "Ready"
        assert w.smooth_button.isEnabled() and not w.stop_button.isEnabled()

    def test_focus_starts_on_smooth(self, window: Make) -> None:
        w = window(Scripted())

        assert w.focusWidget() is w.smooth_button

    def test_smooth_is_open_and_unhop_folded_at_launch(self, window: Make) -> None:
        w = window(Scripted())

        assert w.smooth_card.is_open and not w.unhop_card.is_open
        assert w.nets.isVisible() and w.weight_by_width.isVisible()
        assert not w.unhop_card.content.isVisible()
        assert w.smooth_card.status.text() == "No result yet"
        assert w.unhop_card.status.text() == "No result yet"
        assert w.unhop_button.isVisible() and w.unhop_button.isEnabled()
        assert w.unhop_button.toolTip() == "Unhop the scope shown at the top"

    def test_the_cards_name_their_folds_and_buttons(self, window: Make) -> None:
        w = window(Scripted())

        names = [
            b.accessibleName()
            for b in (
                w.smooth_card.fold,
                w.smooth_button,
                w.unhop_card.fold,
                w.unhop_button,
            )
        ]
        assert names == ["Smooth section", "Smooth", "Unhop section", "Unhop"]

    def test_unfolding_unhop_shows_what_it_does(self, window: Make) -> None:
        w = window(Scripted())
        height = w.height()

        w.unhop_card.fold.click()

        assert w.unhop_card.is_open
        assert any(t.startswith("Moves a track that hops") for t in texts(w))
        assert w.height() > height

    def test_folding_smooth_hides_its_settings_but_not_its_result(
        self, window: Make
    ) -> None:
        w = window(Scripted())
        w.smooth_button.click()
        settle()

        w.smooth_card.fold.click()

        assert not w.nets.isVisible() and not w.disclosure.isVisible()
        assert w.smooth_card.status.isVisible()
        assert w.graph.isVisible()
        assert w.progress.isVisible() and w.stop_button.isVisible()
        assert w.report.height() >= REPORT_HEIGHT

    def test_the_graph_appears_when_the_first_smooth_starts_and_stays(
        self, window: Make
    ) -> None:
        seen: list[bool] = []
        run = Scripted()
        w = window(run)
        height = w.height()
        assert not w.graph.isVisible() and not w.graph_title.isVisible()

        def during(_stage: Stage) -> None:
            settle()
            seen.append(w.graph.isVisible())

        run.during = during
        w.smooth_button.click()
        settle()

        assert seen and all(seen)
        assert w.graph.isVisible() and w.graph_title.isVisible()
        assert w.height() > height

    def test_smooths_progress_and_stop_sit_in_its_card_under_the_graph(
        self, window: Make
    ) -> None:
        w = window(Scripted())
        w.smooth_button.click()
        settle()
        card = w.smooth_card

        assert card.isAncestorOf(w.progress) and card.isAncestorOf(w.elapsed)
        assert card.isAncestorOf(w.stop_button)
        assert not card.isAncestorOf(w.report)
        assert not w.unhop_card.isAncestorOf(w.report)
        tops = [
            x.mapTo(w, x.rect().topLeft()).y()
            for x in (w.graph, w.progress, w.stop_button, w.unhop_card, w.report)
        ]
        assert tops == sorted(tops)

    def test_next_level_sits_left_of_stop_on_its_row(self, window: Make) -> None:
        w = window(Scripted())
        w.smooth_button.click()
        settle()
        nxt, stop = (
            b.mapTo(w, b.rect().topLeft()) for b in (w.next_button, w.stop_button)
        )

        assert w.smooth_card.isAncestorOf(w.next_button)
        assert nxt.y() == stop.y()
        assert nxt.x() + w.next_button.width() <= stop.x()
        assert w.next_button.text() == "&Next level"
        assert w.next_button.toolTip()

    def test_has_its_default_and_least_width(self, window: Make) -> None:
        w = window(Scripted())

        assert w.width() == WIDTH
        layout = w.layout()
        assert layout is not None
        assert w.minimumSize().width() == MIN_WIDTH
        assert w.minimumSize().height() == layout.minimumSize().height()

    def test_advanced_is_collapsed_at_launch_and_opens_in_height_only(
        self, window: Make
    ) -> None:
        w = window(Scripted())
        width, height = w.width(), w.height()

        assert not w.advanced.isVisible()
        w.disclosure.click()

        assert w.advanced.isVisible()
        assert w.width() == width and w.height() > height
        w.disclosure.click()
        assert w.height() == height

    def test_the_graph_and_the_report_area_hold_their_height(
        self, window: Make
    ) -> None:
        heights: list[tuple[int, int]] = []
        run = Scripted()
        w = window(run)

        def during(_stage: Stage) -> None:
            settle()
            heights.append((w.graph.height(), w.report.height()))

        run.during = during
        w.smooth_button.click()
        settle()

        assert w.graph.height() == HEIGHT
        assert w.report.height() >= REPORT_HEIGHT
        assert len(set(heights)) == 1

    def test_the_report_area_keeps_its_height_while_footprints_move(
        self, window: Make
    ) -> None:
        w = window(Scripted())

        w.move_footprints.click()
        settle()

        assert "footprints included" in w.scope.text()
        assert w.report.height() >= REPORT_HEIGHT

    def test_every_input_has_a_label_and_an_accessible_name(self, window: Make) -> None:
        w = window(Scripted())
        inputs: list[QWidget] = [w.nets, *w.edits.values()]
        buddies = {label.buddy() for label in w.findChildren(QLabel)}

        assert all(i in buddies for i in inputs)
        assert [i.accessibleName() for i in inputs] == [
            "Ground nets",
            "Time limit",
            "Max iterations",
            "Repulsion",
            "Repulsion range",
            "Attraction",
            "Attraction range",
            "Spacing",
        ]
        assert all(i.toolTip() and i.accessibleDescription() for i in inputs)
        assert w.graph.accessibleName() == "Track length change graph"

    def test_stays_on_top(self, window: Make) -> None:
        w = window(Scripted())

        assert w.windowFlags() & Qt.WindowType.WindowStaysOnTopHint

    def test_the_tab_order_runs_top_to_bottom(self, window: Make) -> None:
        w = window(Scripted())
        w.disclosure.click()
        w.unhop_card.fold.click()
        order: list[QWidget] = [
            w.smooth_card.fold,
            w.smooth_button,
            w.nets,
            w.use_detected,
            w.edits[Field.TIME_LIMIT],
            w.edits[Field.MAX_ITERATIONS],
            w.weight_by_width,
            w.free_vias,
            w.via_in_pad,
            w.move_footprints,
            w.rotate_footprints,
            w.disclosure,
            w.edits[Field.REPULSION],
            w.edits[Field.RANGE],
            w.edits[Field.ATTRACTION],
            w.edits[Field.ATTRACTION_RANGE],
            w.edits[Field.SPACING],
            w.restore,
            w.next_button,
            w.stop_button,
            w.unhop_card.fold,
            w.unhop_button,
        ]

        chain: list[QWidget] = []
        widget: QWidget | None = order[0]
        while widget is not None and widget not in chain:
            chain.append(widget)
            widget = widget.nextInFocusChain()
        assert [c for c in chain if c in order] == order
        shown = [o.mapTo(w, o.rect().center()).y() for o in order if o.isVisible()]
        assert shown == sorted(shown)

    def test_a_light_palette_takes_kicads_panel_colour(
        self, app: QApplication, window: Make
    ) -> None:
        w = window(Scripted())
        original = app.palette()
        light = QPalette(QColor("#ffffff"))
        dark = QPalette(QColor("#202020"))
        window_role = QPalette.ColorRole.Window
        try:
            for system, expected in (
                (light, KICAD_PANEL),
                (dark, dark.color(window_role)),
                (light, KICAD_PANEL),
            ):
                app.setPalette(system)
                settle()
                assert w.palette().color(window_role) == expected
                assert w.palette().color(QPalette.ColorRole.Base) == system.color(
                    QPalette.ColorRole.Base
                )
        finally:
            app.setPalette(original)
            settle()

    def test_ground_nets_show_the_detected_nets(self, window: Make) -> None:
        w = window(Scripted())

        assert w.nets.toPlainText() == "GND"
        assert w.ground_caption.text() == (
            "Detected: GND (no net has zones on two inner layers)"
        )
        assert not w.use_detected.isVisible()
        assert w.edits[Field.TIME_LIMIT].placeholderText() == "none"

    def test_max_iterations_shows_its_default_with_no_placeholder(
        self, window: Make
    ) -> None:
        w = window(Scripted())
        edit = w.edits[Field.MAX_ITERATIONS]

        assert edit.text() == "200" and edit.placeholderText() == ""
        assert edit.isVisible() and "per spacing level" in texts(w)

    def test_mnemonics_do_not_collide(self, window: Make) -> None:
        w = window(Scripted())
        labelled: list[QLabel | QAbstractButton] = [
            *w.findChildren(QLabel),
            *w.findChildren(QAbstractButton),
        ]
        keys = [
            t[t.index("&") + 1].lower()
            for t in (x.text() for x in labelled)
            if "&" in t
        ]

        assert "i" in keys
        assert len(keys) == len(set(keys))


class TestEditing:
    def test_typing_edits_the_fields(self, window: Make) -> None:
        w = window(Scripted())

        QTest.keyClicks(w.edits[Field.TIME_LIMIT], "5")
        w.via_in_pad.click()

        assert w.controller.fields == PanelFields(time_limit="5", allow_via_in_pad=True)

    def test_free_vias_are_on_without_advanced_and_off_reaches_the_run(
        self, window: Make
    ) -> None:
        run = Scripted()
        w = window(run)
        assert w.free_vias.isChecked()
        assert w.free_vias.isVisible()
        assert w.free_vias_caption.isVisible()
        assert not w.advanced.isVisible()

        w.free_vias.click()
        w.smooth_button.click()
        settle()

        assert w.free_vias.accessibleName() == "Add free vias"
        assert w.free_vias.toolTip() and w.free_vias.accessibleDescription()
        assert w.controller.fields == PanelFields(add_free_vias=False)
        assert not run.options[0].add_free_vias

    def test_free_vias_are_disabled_while_attraction_is_0(self, window: Make) -> None:
        w = window(Scripted())
        assert w.free_vias.isEnabled()
        assert w.free_vias_caption.text() == FREE_VIAS_CAPTION

        w.edits[Field.ATTRACTION].setText("0")
        w.edits[Field.ATTRACTION].textEdited.emit("0")

        assert not w.free_vias.isEnabled()
        assert w.free_vias.isChecked()
        assert w.free_vias_caption.text() == "Ignored while Attraction is 0"

    def test_move_footprints_is_off_without_advanced_and_on_reaches_the_run(
        self, window: Make
    ) -> None:
        run = Scripted()
        w = window(run)
        assert not w.move_footprints.isChecked()
        assert w.move_footprints.isVisible()
        assert not w.advanced.isVisible()

        w.move_footprints.click()
        w.smooth_button.click()
        settle()

        assert w.move_footprints.accessibleName() == "Move footprints"
        assert w.move_footprints.toolTip() and w.move_footprints.accessibleDescription()
        assert w.controller.fields == PanelFields(move_footprints=True)
        (options,) = run.options
        assert options.move_footprints and options.rotate_footprints

    def test_rotate_footprints_is_greyed_while_move_footprints_is_off(
        self, window: Make
    ) -> None:
        run = Scripted()
        w = window(run)
        assert w.rotate_footprints.isVisible() and w.rotate_caption.isVisible()
        assert not w.rotate_footprints.isEnabled()
        assert w.rotate_footprints.isChecked()
        assert w.rotate_caption.text() == MOVE_FOOTPRINTS_OFF

        w.move_footprints.click()

        assert w.rotate_footprints.isEnabled()
        assert w.rotate_caption.text() == ROTATE_FOOTPRINTS_CAPTION
        assert w.rotate_footprints.accessibleName() == "Rotate footprints"
        assert w.rotate_footprints.toolTip()
        assert w.rotate_footprints.accessibleDescription()
        w.rotate_footprints.click()
        w.smooth_button.click()
        settle()
        (options,) = run.options
        assert options.move_footprints and not options.rotate_footprints

    def test_the_footprint_captions_fit_on_one_line(self, window: Make) -> None:
        w = window(Scripted())
        assert w.move_caption.isVisible()
        assert w.move_caption.text() == MOVE_FOOTPRINTS_CAPTION
        assert w.move_caption in w.captions
        metrics = QFontMetrics(w.rotate_caption.font())

        for text in (MOVE_FOOTPRINTS_OFF, ROTATE_FOOTPRINTS_CAPTION):
            assert metrics.horizontalAdvance(text) <= w.rotate_caption.width()
        assert (
            metrics.horizontalAdvance(MOVE_FOOTPRINTS_CAPTION) <= w.move_caption.width()
        )

    def test_the_moved_parts_lines_show_in_the_report_to_copy(
        self, window: Make
    ) -> None:
        moved = report(footprints=(part(moved=True),))
        w = window(Scripted(outcome=moved))
        w.move_footprints.click()

        w.smooth_button.click()
        settle()

        assert w.report.detail.isVisible() and w.report.copy.isVisible()
        assert w.report.detail.toPlainText().startswith("Footprint R1 moved by ")
        assert "1 footprint" in texts(w.report)

    def test_weight_by_width_is_on_and_shown_without_advanced(
        self, window: Make
    ) -> None:
        w = window(Scripted())

        assert w.weight_by_width.isChecked()
        assert w.weight_by_width.isVisible()
        assert not w.advanced.isVisible()

    def test_via_in_pad_is_off_and_shown_without_advanced(self, window: Make) -> None:
        w = window(Scripted())

        assert not w.via_in_pad.isChecked()
        assert w.via_in_pad.isVisible()
        assert w.via_in_pad_caption.isVisible()
        assert not w.advanced.isVisible()

    def test_weight_by_width_off_reaches_the_runs_settings(self, window: Make) -> None:
        run = Scripted()
        w = window(run)

        w.weight_by_width.click()
        w.smooth_button.click()
        settle()

        assert w.controller.fields == PanelFields(weight_by_width=False)
        assert not run.options[0].settings.weight_by_width

    def test_each_edit_holds_its_own_field(self, window: Make) -> None:
        w = window(Scripted())
        typed = {
            Field.TIME_LIMIT: "5",
            Field.MAX_ITERATIONS: "350",
            Field.REPULSION: "0.7",
            Field.RANGE: "0.4",
            Field.ATTRACTION: "0.2",
            Field.ATTRACTION_RANGE: "0.3",
            Field.SPACING: "0.5, 0.1",
        }

        for f, text in typed.items():
            w.edits[f].selectAll()
            QTest.keyClicks(w.edits[f], text)

        assert w.controller.fields == PanelFields(
            time_limit="5",
            max_iterations="350",
            repulsion="0.7",
            falloff_range="0.4",
            attraction="0.2",
            attraction_range="0.3",
            spacing="0.5, 0.1",
        )
        assert {f: e.text() for f, e in w.edits.items()} == typed

    def test_typing_net_names_makes_them_the_users_list(self, window: Make) -> None:
        w = window(Scripted())
        w.nets.selectAll()

        QTest.keyClicks(w.nets, "AGND")

        assert w.controller.fields.ground_nets == "AGND"
        assert w.ground_caption.text() == "Your list, not detection."
        assert w.use_detected.isVisible()
        w.use_detected.click()
        assert w.nets.toPlainText() == "GND"
        assert not w.use_detected.isVisible()

    def test_the_net_list_wraps_up_to_three_lines(self, window: Make) -> None:
        w = window(Scripted())
        one = w.nets.height()

        w.nets.set_text(", ".join(f"/Isolated/GND_{i}" for i in range(4)))
        two_or_three = w.nets.height()
        w.nets.set_text(", ".join(f"/Isolated/GND_{i}" for i in range(40)))

        lines = w.nets.fontMetrics().lineSpacing()
        assert one < two_or_three < w.nets.height() == one + 2 * lines

    def test_return_in_the_net_list_neither_runs_nor_breaks_the_line(
        self, window: Make
    ) -> None:
        run = Scripted()
        w = window(run)
        w.nets.setFocus()

        QTest.keyClick(w.nets, Qt.Key.Key_Return)
        settle()

        assert "\n" not in w.nets.toPlainText()
        assert run.options == []

    def test_pasted_lines_become_a_list(self, window: Make) -> None:
        w = window(Scripted())
        w.nets.selectAll()
        pasted = QMimeData()
        pasted.setText("GND\nAGND\tPGND")

        w.nets.insertFromMimeData(pasted)

        assert w.controller.fields.ground_nets == "GND, AGND, PGND"

    def test_an_invalid_field_is_marked_once_left(self, window: Make) -> None:
        w = window(Scripted())
        w.disclosure.click()
        edit = w.edits[Field.REPULSION]
        edit.setFocus()
        edit.selectAll()

        QTest.keyClicks(edit, "-1")
        assert "Repulsion: must not be negative" not in texts(w)
        assert not w.smooth_button.isEnabled()
        w.edits[Field.RANGE].setFocus()

        assert "Repulsion: must not be negative" in texts(w)
        assert "border" in edit.styleSheet()
        assert edit.accessibleDescription() == "Repulsion: must not be negative"
        assert w.smooth_button.toolTip() == "Repulsion: must not be negative"
        assert w.progress.text() == "Ready — fix the marked field to smooth"

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("", "Max iterations: needs a value"),
            ("0", "Max iterations: must be positive"),
            ("-3", "Max iterations: must be positive"),
            ("2.5", "Max iterations: must be a whole number"),
            ("many", "Max iterations: must be a whole number"),
        ],
    )
    def test_a_bad_max_iterations_is_marked_once_left(
        self, window: Make, text: str, message: str
    ) -> None:
        w = window(Scripted())
        edit = w.edits[Field.MAX_ITERATIONS]
        edit.setFocus()
        edit.selectAll()
        QTest.keyClick(edit, Qt.Key.Key_Delete)

        QTest.keyClicks(edit, text)
        assert message not in texts(w)
        w.edits[Field.TIME_LIMIT].setFocus()

        assert message in texts(w)
        assert edit.accessibleDescription() == message
        assert not w.smooth_button.isEnabled()

    def test_typed_max_iterations_reach_the_run(self, window: Make) -> None:
        run = Scripted()
        w = window(run)
        edit = w.edits[Field.MAX_ITERATIONS]
        edit.selectAll()
        QTest.keyClicks(edit, "350")

        w.smooth_button.click()
        settle()

        assert run.options[0].settings.max_iterations == 350

    def test_a_folded_card_counts_the_fields_to_fix(self, window: Make) -> None:
        w = window(Scripted())
        w.smooth_card.fold.click()
        plain = w.smooth_card.fold.iconSize().width()

        w.controller.edit(PanelFields(time_limit="-3"))

        assert w.smooth_card.fold.text() == "Smooth — 1 field needs a fix"
        assert w.smooth_card.fold.iconSize().width() > plain
        w.controller.edit(PanelFields(time_limit="-3", spacing="0.4 0.5"))
        assert w.smooth_card.fold.text() == "Smooth — 2 fields need a fix"
        w.controller.edit(PanelFields(max_iterations="0"))
        assert w.smooth_card.fold.text() == "Smooth — 1 field needs a fix"
        w.smooth_card.fold.click()
        assert w.smooth_card.fold.text() == "Smooth"

    def test_leaving_the_spacing_lists_it_with_commas(self, window: Make) -> None:
        w = window(Scripted())
        w.disclosure.click()
        edit = w.edits[Field.SPACING]
        edit.setFocus()
        edit.selectAll()
        QTest.keyClicks(edit, "0.4 0.1")

        w.edits[Field.REPULSION].setFocus()

        assert edit.text() == "0.4, 0.1"

    def test_restore_defaults(self, window: Make) -> None:
        w = window(Scripted())
        w.disclosure.click()
        w.edits[Field.REPULSION].setText("0.9")
        QTest.keyClicks(w.edits[Field.TIME_LIMIT], "5")
        w.edits[Field.MAX_ITERATIONS].selectAll()
        QTest.keyClicks(w.edits[Field.MAX_ITERATIONS], "350")
        w.weight_by_width.click()
        w.edits[Field.REPULSION].textEdited.emit("0.9")

        w.restore.click()

        assert w.edits[Field.REPULSION].text() == PanelFields().repulsion
        assert w.edits[Field.TIME_LIMIT].text() == "5"
        assert w.edits[Field.MAX_ITERATIONS].text() == "350"
        assert not w.weight_by_width.isChecked()

    def test_fields_are_read_only_while_running(self, window: Make) -> None:
        read_only: list[bool] = []
        run = Scripted()
        w = window(run)

        def during(_stage: Stage) -> None:
            settle()
            read_only.append(
                all(e.isReadOnly() for e in w.edits.values())
                and w.nets.isReadOnly()
                and not w.weight_by_width.isEnabled()
                and not w.via_in_pad.isEnabled()
                and not w.free_vias.isEnabled()
                and not w.move_footprints.isEnabled()
                and not w.rotate_footprints.isEnabled()
                and not w.restore.isEnabled()
            )

        run.during = during
        w.move_footprints.click()
        w.smooth_button.click()
        settle()

        assert read_only and all(read_only)
        assert not any(e.isReadOnly() for e in w.edits.values())


def top(w: QWidget, widget: QWidget) -> int:
    return widget.mapTo(w, widget.rect().topLeft()).y()


def left(w: QWidget, widget: QWidget) -> int:
    return widget.mapTo(w, widget.rect().topLeft()).x()


class TestSettingsLine:
    def test_sits_in_the_fold_between_the_switches_and_advanced(
        self, window: Make, tmp_path: Path
    ) -> None:
        w = window(Scripted(), board=in_project(tmp_path, "repulsion = 2\n"))

        assert w.smooth_card.content.isAncestorOf(w.source)
        assert top(w, w.via_in_pad_caption) < top(w, w.move_footprints)
        assert top(w, w.rotate_caption) < top(w, w.source)
        assert top(w, w.source) < top(w, w.disclosure)
        assert left(w, w.source) == left(w, w.rotate_caption)
        assert w.source.text() == f"From {SETTINGS_FILE}"
        assert w.source.toolTip() == SETTINGS_TIP
        assert w.edits[Field.REPULSION].text() == "2"

    def test_an_edit_keeps_the_files_footprint_switches_for_the_run(
        self, window: Make, tmp_path: Path
    ) -> None:
        text = "move_footprints = true\nrotate_footprints = false\n"
        run = Scripted()
        w = window(run, board=in_project(tmp_path, text))

        QTest.keyClicks(w.edits[Field.TIME_LIMIT], "5")
        w.smooth_button.click()
        settle()

        (options,) = run.options
        assert options.move_footprints and not options.rotate_footprints

    def test_a_file_that_moves_footprints_ticks_the_switch(
        self, window: Make, tmp_path: Path
    ) -> None:
        text = "move_footprints = true\nrotate_footprints = false\n"
        w = window(Scripted(), board=in_project(tmp_path, text))

        assert w.move_footprints.isChecked()
        assert not w.rotate_footprints.isChecked()
        assert w.rotate_footprints.isEnabled()

    def test_ticking_move_footprints_differs_from_the_file(
        self, window: Make, tmp_path: Path
    ) -> None:
        w = window(Scripted(), board=in_project(tmp_path, "repulsion = 2\n"))

        w.move_footprints.click()

        assert w.source.accessibleDescription() == f"Differs from {SETTINGS_FILE}"

    def test_its_text_is_its_accessible_description(
        self, window: Make, tmp_path: Path
    ) -> None:
        w = window(Scripted(), board=in_project(tmp_path, "repulsion = 2\n"))
        assert w.source.accessibleDescription() == f"From {SETTINGS_FILE}"

        w.controller.edit(PanelFields(repulsion="3"))

        assert w.source.accessibleDescription() == f"Differs from {SETTINGS_FILE}"
        assert w.source.text() == f"Differs from {SETTINGS_FILE}"

    def test_the_card_and_the_report_area_keep_their_height_between_states(
        self, window: Make, tmp_path: Path
    ) -> None:
        w = window(Scripted(), board=in_project(tmp_path, "repulsion = 2\n"))
        before = (w.smooth_card.height(), w.report.height(), w.source.height())

        w.controller.edit(PanelFields(repulsion="3"))
        settle()

        assert (w.smooth_card.height(), w.report.height(), w.source.height()) == (
            before
        )
        assert w.report.height() >= REPORT_HEIGHT

    def test_a_long_file_name_is_elided_in_the_middle_on_one_line(
        self, window: Make, tmp_path: Path
    ) -> None:
        short = window(Scripted(), board=in_project(tmp_path, "repulsion = 2\n"))
        name = "the-top-board-of-a-two-board-sandwich-with-a-very-long-file-name"
        directory = tmp_path / "long"
        directory.mkdir()
        (directory / f"{name}{SUFFIX}").write_text("repulsion = 2\n")
        board = ten_tracks_four_vias()
        move(board, directory, f"{name}.kicad_pcb")

        w = window(Scripted(), board=board)

        text = w.source.text()
        assert text.startswith("From the-") and text.endswith(SUFFIX)
        assert "\N{HORIZONTAL ELLIPSIS}" in text
        assert w.source.accessibleDescription() == f"From {name}{SUFFIX}"
        assert w.source.height() == short.source.height()
        assert w.smooth_card.height() == short.smooth_card.height()
        assert w.width() == short.width()

    def test_a_folded_card_says_the_settings_are_not_saved(
        self, window: Make, tmp_path: Path
    ) -> None:
        w = window(Scripted(), board=in_project(tmp_path, "repulsion = [\n"))
        assert w.source.text().startswith(f"Cannot read {SETTINGS_FILE}, line ")
        assert w.smooth_card.fold.text() == "Smooth"
        plain = w.smooth_card.fold.iconSize().width()

        w.smooth_card.fold.click()

        assert w.smooth_card.fold.text() == "Smooth — settings not saved"
        assert w.smooth_card.fold.iconSize().width() > plain
        w.controller.edit(PanelFields(time_limit="-3"))
        assert w.smooth_card.fold.text() == "Smooth — 1 field needs a fix"
        w.controller.edit(PanelFields())
        assert w.smooth_card.fold.text() == "Smooth — settings not saved"

    def test_switches_from_the_file_show_in_their_checkboxes(
        self, window: Make, tmp_path: Path
    ) -> None:
        text = (
            "weight_by_width = false\nallow_via_in_pad = true\nadd_free_vias = false\n"
        )
        w = window(Scripted(), board=in_project(tmp_path, text))

        assert not w.weight_by_width.isChecked()
        assert w.via_in_pad.isChecked()
        assert not w.free_vias.isChecked()
        assert w.controller.fields == PanelFields(
            weight_by_width=False, allow_via_in_pad=True, add_free_vias=False
        )


class TestRunning:
    def test_run_shows_progress_the_graph_and_the_report(self, window: Make) -> None:
        seen: list[tuple[str, bool, bool]] = []
        run = Scripted(progress=LEVELLED)
        w = window(run)

        def during(stage: Stage) -> None:
            settle()
            if stage is Stage.OPTIMIZING:
                seen.append(
                    (
                        w.progress.text(),
                        w.stop_button.isEnabled(),
                        w.smooth_button.isEnabled(),
                    )
                )

        run.during = during
        w.smooth_button.click()
        settle()

        assert seen == [
            (
                "<b>Optimizing</b> · level 3 of 3, 0.1 mm · iteration 6",
                True,
                False,
            )
        ]
        assert w.controller.state is State.DONE
        assert w.graph.graph.levels == ((0, 1.6), (3, 0.4), (5, 0.1))
        assert w.graph_title.text() == "Length change before simplifying, mm"
        shown = texts(w.report)
        assert "<b>Settled</b> — committed as one undo step in KiCad" in shown
        assert f"{MINUS}2.50 mm" in shown
        # The run is over: only Run is on.
        assert not w.stop_button.isEnabled() and w.smooth_button.isEnabled()

    @pytest.mark.parametrize(
        ("progress", "on"), [(LEVELLED[:3], True), (LEVELLED, False)]
    )
    def test_next_level_is_on_only_before_the_final_level(
        self, window: Make, progress: tuple[Progress, ...], on: bool
    ) -> None:
        seen: list[bool] = []
        run = Scripted(progress=progress)
        w = window(run)
        assert not w.next_button.isEnabled()

        def during(stage: Stage) -> None:
            settle()
            if stage is Stage.OPTIMIZING:
                seen.append(w.next_button.isEnabled())

        run.during = during
        w.smooth_button.click()
        settle()

        assert seen == [on]
        assert not w.next_button.isEnabled()

    def test_next_level_asks_once_and_return_never_presses_it(
        self, window: Make
    ) -> None:
        asked: list[bool] = []
        run = Scripted(progress=LEVELLED[:3])
        w = window(run)

        def during(stage: Stage) -> None:
            settle()
            if stage is not Stage.OPTIMIZING:
                return
            assert run.skip is not None
            w.next_button.setFocus()
            QTest.keyClick(w.next_button, Qt.Key.Key_Return)
            settle()
            asked.append(run.skip(0))
            w.next_button.click()
            settle()
            asked.extend([run.skip(0), run.skip(0), w.next_button.isEnabled()])
            labels.append(w.next_button.text())

        labels: list[str] = []
        run.during = during
        w.smooth_button.click()
        settle()

        assert asked == [False, True, False, False]
        assert labels == ["Moving on…"]
        assert w.next_button.text() == "&Next level"

    def test_return_on_smooth_runs(self, window: Make) -> None:
        run = Scripted()
        w = window(run)

        QTest.keyClick(w.smooth_button, Qt.Key.Key_Return)
        settle()

        assert len(run.options) == 1
        assert w.focusWidget() is w.smooth_button

    def test_return_in_a_field_does_nothing(self, window: Make) -> None:
        run = Scripted()
        w = window(run)
        w.edits[Field.TIME_LIMIT].setFocus()

        QTest.keyClick(w.edits[Field.TIME_LIMIT], Qt.Key.Key_Return)
        settle()

        assert run.options == []
        assert w.focusWidget() is w.edits[Field.TIME_LIMIT]

    def test_a_second_return_while_optimizing_does_not_stop(self, window: Make) -> None:
        focused: list[QWidget | None] = []
        run = Scripted()
        w = window(run)

        def during(stage: Stage) -> None:
            settle()
            if stage is Stage.OPTIMIZING:
                focus = w.focusWidget()
                focused.append(focus)
                assert focus is not None
                QTest.keyClick(focus, Qt.Key.Key_Return)
                settle()

        run.during = during
        QTest.keyClick(w.smooth_button, Qt.Key.Key_Return)
        settle()

        assert focused == [w.stop_button]
        assert w.focusWidget() is w.smooth_button
        assert run.stop is not None and not run.stop()
        assert len(run.options) == 1
        assert w.controller.state is State.DONE

    def test_return_on_a_button_activates_it(self, window: Make) -> None:
        run = Scripted()
        w = window(run)
        w.disclosure.setFocus()

        QTest.keyClick(w.disclosure, Qt.Key.Key_Return)

        assert w.advanced.isVisible()
        assert run.options == []

    def test_esc_stops_and_never_closes(self, window: Make) -> None:
        buttons: list[tuple[str, bool]] = []
        run = Scripted(outcome=STOPPED)
        w = window(run)

        def during(stage: Stage) -> None:
            settle()
            if stage is Stage.OPTIMIZING:
                buttons.append((w.stop_button.text(), w.stop_button.isEnabled()))
                QTest.keyClick(w, Qt.Key.Key_Escape)
                settle()
                buttons.append((w.stop_button.text(), w.stop_button.isEnabled()))

        run.during = during
        QTest.keyClick(w.smooth_button, Qt.Key.Key_Return)
        settle()
        QTest.keyClick(w, Qt.Key.Key_Escape)

        assert buttons == [("&Stop", True), ("Stopping…", False)]
        assert run.stop is not None and run.stop()
        assert "<b>Stopped</b> — best result so far committed as one undo step" in (
            texts(w.report)
        )
        assert w.isVisible()

    def test_closing_mid_run_asks_and_stop_and_close_closes_after_the_commit(
        self, window: Make
    ) -> None:
        visible: list[bool] = []
        run = Scripted(outcome=STOPPED)
        w = window(run)

        def during(stage: Stage) -> None:
            settle()
            if stage is Stage.OPTIMIZING:
                w.close()
                assert w.confirm is not None
                assert (w.confirm.text(), w.confirm.informativeText()) == (
                    "A run is in progress",
                    "Stop it and commit the best result so far, then close?",
                )
                (stop_close,) = (
                    b for b in w.confirm.buttons() if b.text() == "Stop and close"
                )
                stop_close.click()
                visible.append(w.isVisible())

        run.during = during
        w.smooth_button.click()
        settle()

        assert visible == [True]
        assert run.stop is not None and run.stop()
        assert not w.isVisible()

    def test_keep_running_keeps_the_run_and_the_window(self, window: Make) -> None:
        run = Scripted()
        w = window(run)

        def during(stage: Stage) -> None:
            settle()
            if stage is Stage.OPTIMIZING:
                w.close()
                assert w.confirm is not None
                (keep,) = (b for b in w.confirm.buttons() if b.text() == "Keep running")
                keep.click()

        run.during = during
        w.smooth_button.click()
        settle()

        assert run.stop is not None and not run.stop()
        assert w.isVisible()
        assert w.controller.state is State.DONE

    def test_the_question_goes_once_the_smooth_simplifies(self, window: Make) -> None:
        """A run that can no longer stop takes the question away, and an
        answer that comes anyway keeps the window open on the outcome."""
        gone: list[bool] = []
        run = Scripted()
        w = window(run)
        stale: list[QAbstractButton] = []

        def during(stage: Stage) -> None:
            settle()
            if stage is Stage.OPTIMIZING:
                w.close()
                assert w.confirm is not None
                stale.extend(
                    b for b in w.confirm.buttons() if b.text() == "Stop and close"
                )
            elif stage is Stage.SIMPLIFYING:
                gone.append(w.confirm is None)
                stale[0].click()

        run.during = during
        w.smooth_button.click()
        settle()

        assert gone == [True]
        assert run.stop is not None and not run.stop()
        assert w.isVisible()
        assert w.controller.state is State.DONE
        assert "<b>Settled</b> — committed as one undo step in KiCad" in texts(w.report)

    def test_closing_while_committing_waits_and_says_so(self, window: Make) -> None:
        lines: list[str] = []
        run = Scripted()
        w = window(run)

        def during(stage: Stage) -> None:
            settle()
            if stage is Stage.COMMITTING:
                w.close()
                lines.append(w.progress.text())

        run.during = during
        w.smooth_button.click()
        settle()

        assert lines == ["<b>Closing</b> after the commit…"]
        assert w.confirm is None
        assert not w.isVisible()

    def test_shows_the_runs_warnings_on_asking(self, window: Make) -> None:
        run = Scripted()
        w = window(run)
        run.during = lambda stage: (
            logger.warning("No copper on net GND3") if stage is Stage.READING else None
        )
        w.smooth_button.click()
        settle()
        assert '1 — <a href="#">show</a>' in texts(w.report)
        assert not w.report.detail.isVisible()

        w.report.toggle_warnings()

        assert w.report.detail.isVisible()
        assert w.report.detail.toPlainText() == "No copper on net GND3"

    def test_hiding_the_warnings_brings_the_detail_back(self, window: Make) -> None:
        unhop = ScriptedUnhop()
        w = window(Scripted(), unhop)
        unhop.during = lambda stage: (
            logger.warning("No copper on net GND3") if stage is Stage.READING else None
        )
        w.unhop_button.click()
        settle()
        detail = w.report.detail.toPlainText()
        assert detail.startswith("Nets changed: CLK, SIG")

        w.report.toggle_warnings()
        w.report.toggle_warnings()

        assert w.report.detail.isVisible()
        assert w.report.detail.toPlainText() == detail

    def test_a_failure_shows_its_detail_to_copy(self, window: Make) -> None:
        w = window(Scripted(outcome=RuntimeError("boom")))

        w.smooth_button.click()
        settle()
        w.report.copy.click()

        assert w.progress.text() == "<b>Failed</b> while committing"
        assert "<b>Unexpected error</b> — nothing committed" in texts(w.report)
        assert w.report.detail.isVisible()
        clipboard = QGuiApplication.clipboard().text()
        assert clipboard.startswith("RuntimeError: boom")

    def test_a_selection_without_tracks_says_what_to_select(self, window: Make) -> None:
        error = SelectionError("selection has no tracks or vias")
        w = window(Scripted(outcome=error, stages=()))

        w.smooth_button.click()
        settle()

        assert w.progress.text() == "<b>Failed</b> while connecting to KiCad"
        assert not w.report.detail.isVisible()

    def test_a_run_on_a_worker_thread_reports_on_the_gui_thread(
        self, app: QApplication
    ) -> None:
        threads: list[threading.Thread] = []
        seen: list[bool] = []

        class Watched(PanelWindow):
            def refresh(self) -> None:
                seen.append(threading.current_thread() is threading.main_thread())
                super().refresh()

        def spawn(work: Callable[[], None], *, daemon: bool) -> None:
            threads.append(threading.Thread(target=work, daemon=daemon))
            threads[-1].start()

        w = Watched(
            prober(ten_tracks_four_vias()),
            Scripted(),
            unhop=ScriptedUnhop(),
            show=Shown(),
            spawn=spawn,
        )
        w.controller.tick()
        for t in threads:
            t.join()
        settle()

        w.smooth_button.click()
        for t in threads:
            t.join()
        settle()

        assert w.controller.state is State.DONE
        assert seen and all(seen)
        w.deleteLater()


def refusing(
    window: Make, shown: Shown | None = None, error: BaseException | None = None
) -> PanelWindow:
    """A window showing a refusal, with THREE_PLACES unless given `error`."""
    w = window(Scripted(outcome=error or refusal(), stages=STAGES[:3]), show=shown)
    w.smooth_button.click()
    settle()
    return w


def spot(w: PanelWindow, place: int) -> QPoint:
    """A point on the first line of a listed place, in the box's viewport,
    scrolled into view."""
    box = w.report.detail
    text = THREE_PLACES[place].describe(UserFrame())
    cursor = QTextCursor(box.document())
    cursor.setPosition(box.toPlainText().index(text) + 3)
    y = box.cursorRect(cursor).center().y()
    bar = box.verticalScrollBar()
    bar.setValue(bar.value() + y - box.viewport().height() // 2)
    return box.cursorRect(cursor).center()


def click(w: PanelWindow, place: int) -> None:
    QTest.mouseClick(
        w.report.detail.viewport(), Qt.MouseButton.LeftButton, pos=spot(w, place)
    )
    settle()  # the click's end, which sends a probe
    settle()  # the probe's answer


def formats(w: PanelWindow, line: str) -> list[QTextCharFormat]:
    """The format of each character of `line` of the report's box."""
    cursor = QTextCursor(w.report.detail.document())
    start = w.report.detail.toPlainText().index(line)
    found: list[QTextCharFormat] = []
    for end in range(start + 1, start + len(line) + 1):
        cursor.setPosition(end)
        found.append(cursor.charFormat())
    return found


def linked(w: PanelWindow) -> list[str]:
    """The lines of the report's box that are links from end to end."""
    lines = filter(None, w.report.detail.toPlainText().splitlines())
    return [line for line in lines if all(f.isAnchor() for f in formats(w, line))]


def marked(w: PanelWindow) -> list[str]:
    """The lines of the report's box with a background."""
    found: list[str] = []
    block = w.report.detail.document().begin()
    while block.isValid():
        if block.blockFormat().background().style() != Qt.BrushStyle.NoBrush:
            found.append(block.text())
        block = block.next()
    return found


class TestPlaces:
    LINES = tuple(v.describe(UserFrame()) for v in THREE_PLACES)

    def test_places_with_ids_are_links_and_the_others_text(self, window: Make) -> None:
        w = refusing(window)

        assert linked(w) == [self.LINES[0], self.LINES[2]]
        lines = w.report.detail.toPlainText().splitlines()
        assert tuple(lines[:3]) == self.LINES
        assert "/A<B>" in lines[0] and "&" in lines[1]
        assert w.report.places_note.isVisible()

    def test_the_list_opens_at_its_top(self, window: Make) -> None:
        w = refusing(window)
        bar = w.report.detail.verticalScrollBar()

        assert bar.maximum() > 0 and bar.value() == 0

    def test_the_box_grows_with_the_window_alone(self, window: Make) -> None:
        w = refusing(window)
        w.resize(w.width(), w.minimumHeight())
        settle()
        height = w.report.detail.height()
        assert height >= w.report.detail.minimumHeight()

        w.resize(w.width(), w.height() + 100)
        settle()

        assert w.report.detail.height() == height + 100

    def test_links_take_the_palettes_link_colour_and_follow_it(
        self, app: QApplication, window: Make
    ) -> None:
        w = refusing(window)
        original = app.palette()
        try:
            for name in ("#00aa11", "#77bbff"):
                palette = QPalette(original)
                palette.setColor(QPalette.ColorRole.Link, QColor(name))
                app.setPalette(palette)
                settle()
                colours = {
                    f.foreground().color().name() for f in formats(w, self.LINES[0])
                }
                assert colours == {name}
        finally:
            app.setPalette(original)
            settle()

    def test_the_cursor_is_a_hand_over_a_link_alone(self, window: Make) -> None:
        w = refusing(window)
        view = w.report.detail.viewport()

        QTest.mouseMove(view, spot(w, 0))
        settle()
        assert view.cursor().shape() == Qt.CursorShape.PointingHandCursor
        QTest.mouseMove(view, spot(w, 1))
        settle()
        assert view.cursor().shape() != Qt.CursorShape.PointingHandCursor

    def test_a_click_shows_its_place_and_marks_it_without_scrolling(
        self, window: Make
    ) -> None:
        shown = Shown()
        w = refusing(window, shown)
        at = spot(w, 2)
        scrolled = w.report.detail.verticalScrollBar().value()
        assert scrolled > 0
        text = w.report.detail.toPlainText()

        QTest.mouseClick(w.report.detail.viewport(), Qt.MouseButton.LeftButton, pos=at)
        settle()

        assert shown.asked == [("v1", "t2")]
        assert marked(w) == [self.LINES[2]]
        colours = {f.foreground().color().name() for f in formats(w, self.LINES[2])}
        assert colours == {
            w.palette()
            .color(QPalette.ColorGroup.Active, QPalette.ColorRole.HighlightedText)
            .name()
        }
        assert w.report.detail.verticalScrollBar().value() == scrolled
        assert w.report.detail.toPlainText() == text
        click(w, 0)
        assert marked(w) == [self.LINES[0]]

    def test_the_buttons_turn_off_at_a_click_and_on_once_the_scope_is_read(
        self, window: Make
    ) -> None:
        shown = Shown()
        w = refusing(window, shown)
        enabled: list[bool] = []

        def during() -> None:
            for button in (w.smooth_button, w.unhop_button):
                enabled.append(button.isEnabled())
                button.click()
            w.attempt_run()

        shown.during = during

        click(w, 0)

        assert enabled == [False, False]
        assert w.controller.state is State.FAILED and marked(w) == [self.LINES[0]]
        assert w.smooth_button.isEnabled() and w.unhop_button.isEnabled()

    def test_marking_a_place_lays_the_list_out_once(self, window: Make) -> None:
        w = refusing(window)
        edits: list[bool] = []
        w.report.detail.document().contentsChanged.connect(lambda: edits.append(True))

        click(w, 0)

        assert marked(w) == [self.LINES[0]] and edits == [True]

    def test_a_click_on_a_place_without_ids_does_nothing(self, window: Make) -> None:
        shown = Shown()
        w = refusing(window, shown)

        click(w, 1)

        assert shown.asked == [] and marked(w) == []

    def test_links_work_from_the_keyboard(self, window: Make) -> None:
        shown = Shown()
        w = refusing(window, shown)
        w.unhop_button.setFocus()

        QTest.keyClick(w.unhop_button, Qt.Key.Key_Tab)
        box = w.report.detail
        assert w.focusWidget() is box
        QTest.keyClick(box, Qt.Key.Key_Tab)
        QTest.keyClick(box, Qt.Key.Key_Return)
        settle()
        QTest.keyClick(box, Qt.Key.Key_Tab)
        QTest.keyClick(box, Qt.Key.Key_Return)
        settle()

        assert shown.asked == [("t1", "p4"), ("v1", "t2")]
        assert marked(w) == [self.LINES[2]]
        QTest.keyClick(box, Qt.Key.Key_Tab)
        assert w.focusWidget() is w.report.copy

    def test_copy_gives_the_detail_as_plain_text(self, window: Make) -> None:
        w = refusing(window)
        outcome = w.controller.report
        assert isinstance(outcome, Outcome)

        click(w, 0)
        w.report.copy.click()

        assert QGuiApplication.clipboard().text() == outcome.detail
        w.report.detail.selectAll()
        w.report.detail.copy()
        mime = QGuiApplication.clipboard().mimeData()
        assert mime.text() == outcome.detail and not mime.hasHtml()

    def test_a_failed_click_shows_in_place_of_the_note_and_keeps_the_refusal(
        self, window: Make
    ) -> None:
        shown = Shown(error=SelectionError("Net <b>A</b> is gone"))
        w = refusing(window, shown)
        text = w.report.detail.toPlainText()
        scope = w.scope.text()

        click(w, 0)

        failed = w.report.click_failed
        assert failed.isVisible() and not w.report.places_note.isVisible()
        assert failed.text.text() == "Net <b>A</b> is gone"
        assert failed.text.textFormat() == Qt.TextFormat.PlainText
        assert failed.text.palette().windowText().color() == error_colour(w.palette())
        assert w.report.detail.accessibleDescription() == "Net <b>A</b> is gone"
        assert w.scope.text() == scope
        assert "<b>Starts inside a clearance</b> — nothing committed" in texts(w.report)
        assert w.report.detail.toPlainText() == text

        shown.error = None
        click(w, 2)

        assert not failed.isVisible() and w.report.places_note.isVisible()
        assert w.report.detail.accessibleDescription() == PLACES_NOTE

    def test_the_warnings_hide_a_failed_click_and_give_it_back(
        self, window: Make
    ) -> None:
        run = Scripted(outcome=refusal(), stages=STAGES[:3])
        run.during = lambda _stage: logger.warning("No copper on net GND3")
        w = window(run, show=Shown(error=SelectionError("gone")))
        w.smooth_button.click()
        settle()
        click(w, 0)

        w.report.toggle_warnings()
        assert not w.report.click_failed.isVisible()
        assert not w.report.places_note.isVisible()

        w.report.toggle_warnings()
        assert w.report.click_failed.isVisible()
        assert not w.report.places_note.isVisible()

    @pytest.mark.parametrize(
        "message", ["The items at this place are gone. " * 8, "x" * 400]
    )
    def test_a_long_failure_wraps_and_the_report_area_keeps_its_shape(
        self, window: Make, message: str
    ) -> None:
        w = refusing(window, Shown(error=SelectionError(message)))
        w.resize(w.width(), w.minimumHeight())
        settle()
        width = w.width()

        click(w, 0)
        settle()

        report, failed = w.report, w.report.click_failed
        label = failed.text
        assert w.width() == width and w.minimumWidth() == MIN_WIDTH
        assert report.height() >= report.minimumSizeHint().height()
        assert report.detail.height() >= report.detail.minimumHeight()
        assert label.height() >= label.heightForWidth(label.width())
        assert not failed.geometry().intersects(report.copy.geometry())
        assert report.rect().contains(failed.geometry())

    def test_the_same_refusal_again_shows_no_mark(self, window: Make) -> None:
        w = refusing(window)
        click(w, 0)

        w.smooth_button.click()
        settle()

        assert len(linked(w)) == 2 and marked(w) == []

    def test_the_warnings_take_the_places_box_and_give_it_back(
        self, window: Make
    ) -> None:
        run = Scripted(outcome=refusal(), stages=STAGES[:3])
        run.during = lambda stage: (
            logger.warning("No copper on net GND3") if stage is Stage.READING else None
        )
        w = window(run)
        w.smooth_button.click()
        settle()
        click(w, 0)

        w.report.toggle_warnings()

        assert w.report.detail.toPlainText() == "No copper on net GND3"
        assert linked(w) == [] and marked(w) == []
        assert not w.report.places_note.isVisible()
        w.report.toggle_warnings()
        assert linked(w) == [self.LINES[0], self.LINES[2]]
        assert marked(w) == [self.LINES[0]]
        assert w.report.places_note.isVisible()

    def test_places_without_any_ids_show_no_link_and_no_note(
        self, window: Make
    ) -> None:
        place = Violation("Via /SDA", "the board edge", (30.02, 18.5), 0.21, None)
        w = refusing(window, error=InsideClearanceError([place]))

        assert linked(w) == [] and not w.report.places_note.isVisible()

    def test_a_later_outcome_shows_no_links(self, window: Make) -> None:
        run = Scripted(outcome=refusal(), stages=STAGES[:3])
        w = window(run)
        w.smooth_button.click()
        settle()
        click(w, 0)
        run.outcome = RuntimeError("boom <b>&amp;")

        w.smooth_button.click()
        settle()

        assert linked(w) == [] and marked(w) == []
        assert not w.report.places_note.isVisible()
        text = w.report.detail.toPlainText()
        assert text.startswith("RuntimeError: boom <b>&amp;")

    def test_closing_during_a_click_is_safe(self, app: QApplication) -> None:
        held = threading.Event()
        threads: list[threading.Thread] = []
        refreshed: list[bool] = []

        class Watched(PanelWindow):
            def refresh(self) -> None:
                refreshed.append(True)
                super().refresh()

        def spawn(work: Callable[[], None], *, daemon: bool) -> None:
            threads.append(threading.Thread(target=work, daemon=daemon))
            threads[-1].start()
            if len(threads) < 3:
                threads[-1].join()

        shown = Shown(error=SelectionError("gone"), during=lambda: held.wait(10))
        w = Watched(
            prober(ten_tracks_four_vias()),
            Scripted(outcome=refusal(), stages=STAGES[:3]),
            unhop=ScriptedUnhop(),
            show=shown,
            spawn=spawn,
        )
        w.controller.tick()
        settle()
        w.controller.smooth()
        settle()
        w.controller.show_place(0)
        refreshed.clear()

        assert w.close()
        held.set()
        threads[-1].join(10)
        settle()

        assert shown.asked == [("t1", "p4")] and refreshed == []
        w.deleteLater()


class TestUnhop:
    def test_unhop_shows_its_outcome_and_status_and_leaves_smooths(
        self, window: Make
    ) -> None:
        w = window(Scripted())

        w.unhop_button.click()
        settle()

        assert "<b>Removed 3 detours (6 vias) on 2 nets</b>" in texts(w.report)
        assert "Scope: whole board" in texts(w.report)
        assert w.report.detail.toPlainText().startswith("Nets changed: CLK, SIG\n")
        assert w.report.copy.isVisible()
        assert w.unhop_card.status.text() == (
            "Removed 3 detours (6 vias) on 2 nets · just now"
        )
        assert w.smooth_card.status.text() == "No result yet"
        assert not w.graph.isVisible()

    def test_after_a_smooth_and_an_unhop_smooth_keeps_its_status_and_graph(
        self, window: Make
    ) -> None:
        w = window(Scripted())
        w.smooth_button.click()
        settle()
        smoothed = w.smooth_card.status.text()
        points = w.graph.graph.points

        w.unhop_button.click()
        settle()

        assert smoothed.startswith("Settled: 1 chain, 0 vias changed")
        assert w.smooth_card.status.text() == smoothed
        assert w.graph.isVisible() and w.graph.graph.points == points
        assert not any(t in texts(w.report) for t in ("Length", "Changed", "Scope"))

    def test_unhop_stays_enabled_while_a_field_is_invalid(self, window: Make) -> None:
        w = window(Scripted())

        w.controller.edit(PanelFields(repulsion="-1"))

        assert not w.smooth_button.isEnabled() and w.unhop_button.isEnabled()

    def test_while_it_runs_every_button_is_off_and_stop_is_not_offered(
        self, window: Make
    ) -> None:
        seen: list[tuple[bool, bool, bool, bool]] = []
        unhop = ScriptedUnhop()
        w = window(Scripted(), unhop)

        def during(_stage: Stage) -> None:
            settle()
            seen.append(
                (
                    w.smooth_button.isEnabled(),
                    w.unhop_button.isEnabled(),
                    w.stop_button.isEnabled(),
                    "Stop" in " ".join(texts(w.report)),
                )
            )

        unhop.during = during
        w.unhop_button.click()
        settle()

        assert seen == [(False, False, False, False)] * len(UNHOP_STAGES)
        assert not w.stop_button.isEnabled()

    def test_shows_its_progress_in_its_status_line(self, window: Make) -> None:
        seen: list[tuple[str, str]] = []
        unhop = ScriptedUnhop()
        w = window(Scripted(), unhop)

        def during(_stage: Stage) -> None:
            settle()
            seen.append((w.unhop_card.status.text(), w.progress.text()))

        unhop.during = during
        w.unhop_button.click()
        settle()

        assert [s.split("… ")[0] for s, _ in seen] == [
            "Reading the board",
            "Committing to KiCad",
        ]
        assert all(s.endswith(" s") for s, _ in seen)
        assert [p for _, p in seen] == ["", ""]
        assert w.unhop_card.status.text() == (
            "Removed 3 detours (6 vias) on 2 nets · just now"
        )
        assert w.progress.text() == "Ready"

    def test_focus_returns_to_unhop_when_it_ends(self, window: Make) -> None:
        focused: list[QWidget | None] = []
        unhop = ScriptedUnhop()
        w = window(Scripted(), unhop)

        def during(stage: Stage) -> None:
            settle()
            if stage is Stage.READING:
                focused.append(w.focusWidget())

        unhop.during = during
        w.unhop_button.setFocus()
        QTest.keyClick(w.unhop_button, Qt.Key.Key_Return)
        settle()

        assert focused == [w]
        assert w.focusWidget() is w.unhop_button

    def test_a_held_return_after_starting_it_does_not_stop_it(
        self, window: Make
    ) -> None:
        unhop = ScriptedUnhop()
        w = window(Scripted(), unhop)

        def during(stage: Stage) -> None:
            settle()
            if stage is Stage.READING:
                focus = w.focusWidget()
                assert focus is not None
                QTest.keyClick(focus, Qt.Key.Key_Return)
                settle()

        unhop.during = during
        w.unhop_button.setFocus()
        QTest.keyClick(w.unhop_button, Qt.Key.Key_Return)
        settle()

        assert unhop.calls == 1
        assert "<b>Removed 3 detours (6 vias) on 2 nets</b>" in texts(w.report)

    def test_esc_during_it_changes_nothing(self, window: Make) -> None:
        states: list[State] = []
        unhop = ScriptedUnhop()
        w = window(Scripted(), unhop)

        def during(_stage: Stage) -> None:
            settle()
            before = w.controller.state
            QTest.keyClick(w, Qt.Key.Key_Escape)
            settle()
            states.extend((before, w.controller.state))

        unhop.during = during
        w.unhop_button.click()
        settle()

        assert states == [State.RUNNING] * 2 + [State.COMMITTING] * 2
        assert "<b>Removed 3 detours (6 vias) on 2 nets</b>" in texts(w.report)
        assert w.isVisible()

    def test_closing_mid_unhop_asks_nothing_and_closes_once_it_ends(
        self, window: Make
    ) -> None:
        seen: list[tuple[bool, bool, str]] = []
        unhop = ScriptedUnhop()
        w = window(Scripted(), unhop)

        def during(stage: Stage) -> None:
            settle()
            if stage is Stage.READING:
                w.close()
                settle()
                seen.append(
                    (w.confirm is None, w.isVisible(), w.unhop_card.status.text())
                )

        unhop.during = during
        w.unhop_button.click()
        settle()

        assert seen == [(True, True, "Closing when the run ends…")]
        assert not w.isVisible()
        assert w.controller.status(Operation.UNHOP).startswith("Removed 3 detours")


class TestPoster:
    def test_runs_a_callable_posted_from_another_thread_on_its_own(
        self, app: QApplication
    ) -> None:
        poster = Poster()
        ran_on: list[threading.Thread] = []

        worker = threading.Thread(
            target=lambda: poster.post(
                lambda: ran_on.append(threading.current_thread())
            )
        )
        worker.start()
        worker.join()
        settle()

        assert ran_on == [threading.main_thread()]

    def test_drops_what_is_posted_once_closed(self, app: QApplication) -> None:
        poster = Poster()
        ran: list[bool] = []
        poster.close()

        worker = threading.Thread(target=lambda: poster.post(lambda: ran.append(True)))
        worker.start()
        worker.join()
        settle()

        assert ran == []

    def test_the_window_closes_its_poster_as_it_closes(self, window: Make) -> None:
        w = window(Scripted())
        ran: list[bool] = []

        w.close()
        w.poster.post(lambda: ran.append(True))
        settle()

        assert ran == []


class TestThreads:
    @pytest.mark.parametrize("daemon", [True, False])
    def test_starts_work_on_a_thread_as_asked(self, daemon: bool) -> None:
        seen: list[bool] = []
        done = threading.Event()

        def work() -> None:
            seen.append(threading.current_thread().daemon)
            done.set()

        start_thread(work, daemon=daemon)

        assert done.wait(timeout=5.0)
        assert seen == [daemon]


def graph_of(progress: tuple[float, ...], start: float = 10.0) -> Graph:
    return Graph(start, tuple(enumerate(progress)), (), "")


class TestScales:
    @pytest.mark.parametrize(
        ("span", "intervals", "step"),
        [(37, 5, 10.0), (87, 5, 20.0), (10, 5, 2.0), (3.08, 4, 1.0), (0.52, 4, 0.2)],
    )
    def test_steps_are_1_2_or_5_times_a_power_of_ten(
        self, span: float, intervals: int, step: float
    ) -> None:
        assert nice_step(span, intervals) == step

    @pytest.mark.parametrize(
        ("last", "axis"),
        [
            (0, Axis(0.0, 10.0, 2.0)),
            (3, Axis(0.0, 10.0, 2.0)),
            (37, Axis(0.0, 40.0, 10.0)),
            (87, Axis(0.0, 100.0, 20.0)),
        ],
    )
    def test_iterations_start_at_0_and_reach_at_least_10(
        self, last: int, axis: Axis
    ) -> None:
        assert x_axis(last) == axis

    def test_the_length_holds_0_and_rounds_out_to_at_most_4_steps(self) -> None:
        axis = y_axis(-3.08, 0.0)

        assert axis == Axis(-4.0, 0.0, 1.0)
        assert axis.ticks == [-4.0, -3.0, -2.0, -1.0, 0.0]

    def test_a_rise_above_the_start_shows(self) -> None:
        axis = y_axis(-0.5, 0.12)

        assert axis.low <= -0.5 and axis.high >= 0.12
        assert len(axis.ticks) <= 5

    def test_a_long_selection_scales_to_its_change(self, app: QApplication) -> None:
        graph = LengthGraph()

        graph.set_graph(graph_of((0.0, 1.6, -0.8), start=3890.0))

        assert graph.up == Axis(-1.0, 2.0, 1.0)

    def test_a_tiny_change_keeps_the_least_span(self, app: QApplication) -> None:
        graph = LengthGraph()

        graph.set_graph(graph_of((0.0, -0.003, -0.004), start=50.0))

        assert graph.up == Axis(-FLOOR, 0.0, 0.05)

    @pytest.mark.parametrize(
        ("value", "step", "label"),
        [
            (-1.0, 0.5, f"{MINUS}1.0"),
            (0.0, 0.5, "0.0"),
            (-2.0, 1.0, f"{MINUS}2"),
            (0.15, 0.05, "0.15"),
        ],
    )
    def test_tick_labels_take_the_decimals_the_step_needs(
        self, value: float, step: float, label: str
    ) -> None:
        assert tick_label(value, step) == label

    def test_the_range_only_grows_during_a_run(self, app: QApplication) -> None:
        graph = LengthGraph()
        graph.set_graph(graph_of((0.0, -3.5)))
        wide = graph.up

        graph.set_graph(graph_of((0.0, -3.5, -0.2)))

        assert graph.up == wide

    def test_a_new_run_starts_the_range_again(self, app: QApplication) -> None:
        graph = LengthGraph()
        graph.set_graph(graph_of((0.0, -3.5)))

        graph.set_graph(graph_of((0.0, -0.2), start=10.0))

        assert graph.up == y_axis(-0.2, 0.0)


ISSUE_LEVELS = ((0, 1.6), (38, 0.4), (45, 0.1))
"""The default schedule where the 0.4 mm level lasts 7 of 52 iterations."""


class TestLevelLabels:
    """`level_labels`: each label's left and width in, the ones drawn out,
    by index, with where each starts."""

    def test_labels_far_apart_are_all_drawn(self) -> None:
        assert level_labels([10, 200], [40, 40], right=300, gap=6) == [
            (0, 10),
            (1, 200),
        ]

    def test_a_label_running_into_the_next_is_left_out(self) -> None:
        assert level_labels([10, 150, 180], [40, 40, 40], right=300, gap=6) == [
            (0, 10),
            (2, 180),
        ]

    def test_a_label_is_judged_against_the_next_one_drawn(self) -> None:
        assert level_labels([10, 50, 90], [40, 40, 40], right=300, gap=6) == [
            (0, 10),
            (2, 90),
        ]

    def test_the_gap_counts_as_overlap(self) -> None:
        assert level_labels([10, 52], [40, 40], right=300, gap=6) == [(1, 52)]

    def test_only_the_last_of_crowded_labels_is_drawn(self) -> None:
        assert level_labels([10, 30, 50], [40, 40, 40], right=300, gap=6) == [(2, 50)]

    def test_the_last_label_shifts_left_to_end_at_the_right(self) -> None:
        assert level_labels([10, 280], [40, 40], right=300, gap=6) == [
            (0, 10),
            (1, 260),
        ]

    def test_a_label_the_shifted_last_one_reaches_is_left_out(self) -> None:
        assert level_labels([220, 280], [40, 40], right=300, gap=6) == [(1, 260)]

    def test_one_level(self) -> None:
        assert level_labels([10], [40], right=300, gap=6) == [(0, 10)]

    def test_no_levels(self) -> None:
        assert level_labels([], [], right=300, gap=6) == []


class TestGraphPaint:
    def test_draws_the_line_in_the_accent_colour(self, app: QApplication) -> None:
        graph = LengthGraph()
        graph.resize(300, HEIGHT)
        blank = graph.grab().toImage()

        graph.set_graph(graph_of((0.0, -1.0, -2.0, -2.5)))

        drawn = graph.grab().toImage()
        assert accent_pixels(drawn, graph) > accent_pixels(blank, graph)

    def test_marks_each_level_start_with_a_dashed_line(self, app: QApplication) -> None:
        graph = LengthGraph()
        graph.resize(300, HEIGHT)
        points = tuple((p.iteration, p.length - 10.0) for p in LEVELLED)
        graph.set_graph(Graph(10.0, points, (), ""))
        plain = graph.grab().toImage()

        graph.set_graph(Graph(10.0, points, ((0, 1.6), (3, 0.4), (5, 0.1)), ""))

        marked = graph.grab().toImage()
        plot = graph.plot_rect()
        across = graph.across
        expected = [
            plot.left() + plot.width() * i / (across.high - across.low) for i in (3, 5)
        ]
        found = changed_columns(plain, marked, graph)
        assert len(found) == len(expected)
        for x, at in zip(found, expected, strict=True):
            assert abs(x - at) <= 1.5

    def test_a_short_level_drops_its_label_but_keeps_its_line(
        self, app: QApplication
    ) -> None:
        graph = LengthGraph()
        graph.resize(WIDTH - 40, HEIGHT)
        points = tuple((i, -0.04 * i) for i in range(53))
        graph.set_graph(Graph(10.0, points, (), ""))
        plain = graph.grab().toImage()

        graph.set_graph(Graph(10.0, points, ISSUE_LEVELS, ""))

        assert [text for text, _ in graph.level_labels()] == ["1.6 mm", "0.1 mm"]
        assert len(changed_columns(plain, graph.grab().toImage(), graph)) == 2

    def test_the_last_label_stays_inside_the_plot(self, app: QApplication) -> None:
        graph = LengthGraph()
        graph.resize(WIDTH - 40, HEIGHT)
        points = tuple((i, -0.04 * i) for i in range(61))

        graph.set_graph(Graph(10.0, points, ((0, 1.6), (60, 0.1)), ""))

        labels = graph.level_labels()
        metrics = QFontMetricsF(small(graph.font()))
        text, left = labels[-1]
        assert text == "0.1 mm"
        right = graph.plot_rect().right()
        assert left + metrics.horizontalAdvance(text) <= right

    def test_without_points_says_why_and_draws_no_ticks(
        self, app: QApplication
    ) -> None:
        graph = LengthGraph()
        graph.resize(300, HEIGHT)
        graph.set_graph(Graph(0.0, (), (), "No optimization ran"))

        assert graph.up is None
        assert graph.plot_rect().left() == 8

    def test_the_graph_follows_the_controllers(self, window: Make) -> None:
        w = window(Scripted())

        w.smooth_button.click()
        settle()

        assert w.graph.graph.points == tuple(
            (p.iteration, p.length - PROGRESS[0].length) for p in PROGRESS
        )
        assert w.graph_figure.text() == f"{MINUS}2.50 mm ({MINUS}25.0 %)"


def accent_pixels(image: QImage, graph: LengthGraph) -> int:
    accent = graph.palette().color(graph.palette().ColorRole.Accent).rgb()
    return sum(
        image.pixel(x, y) == accent
        for x in range(image.width())
        for y in range(image.height())
    )


def changed_columns(before: QImage, after: QImage, graph: LengthGraph) -> list[int]:
    """The columns inside the plot where a third of the rows changed, each
    run of neighbours as its first."""
    plot = graph.plot_rect().toRect()
    rows = range(plot.top() + 2, plot.bottom() - 1)
    ratio = before.devicePixelRatio()
    changed = [
        x
        for x in range(plot.left() + 2, plot.right() - 1)
        if sum(
            before.pixel(round(x * ratio), round(y * ratio))
            != after.pixel(round(x * ratio), round(y * ratio))
            for y in rows
        )
        * 3
        >= len(rows)
    ]
    return [x for x in changed if x - 1 not in changed]
