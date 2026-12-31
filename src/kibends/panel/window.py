"""The panel's window and Qt application (`main`), one per KiCad instance:
`main` brings an open panel for the same KiCad forward instead of opening
another, and brings its own window forward at start (`instance`).

`PanelWindow` lays out one column: the scope line (what an operation
touches), one card per operation (`card`), then the report area, which
shows the latest run of either operation. The Smooth card, open at
launch, holds the settings (Ground nets, Time limit, Max iterations,
Weight by width, Add free vias, Allow via in pad, Move footprints and
Rotate footprints, then the settings line, which says where the
settings come from and whether they were saved
(`Controller.settings_line`), one line elided in the middle so that the
card keeps its height whatever it says, then the rest behind an Advanced
fold, folded at launch) and, outside its fold, its status line, the graph's
header and graph (`curve`), which appear when the first smooth starts and
then stay, then its progress line with the elapsed time and, under it,
Next level and Stop, right-aligned on one row. The Unhop card, folded at
launch, holds what Unhop does and, outside its fold, its status line,
which shows an unhop's stage and time while it runs. Unhop is enabled
whenever the panel can run, whatever Smooth's fields hold. It mirrors its
`Controller` on every change and keeps no state of its own beyond what the widgets hold,
which parts are open and whether the run's warnings are shown: each edit
hands the controller the fields as typed, each field the user leaves is
reported (`leave`), and each refresh sets the widgets from the
controller. A timer
ticks the controller ten times a second, which sends the probe and keeps
the elapsed time and the status lines' ages moving.

The report area's box (`DetailBox`) lists a refused start's places as
links, those that name KiCad items; a click, or Return on the one Tab has
reached, goes to `Controller.show_place`, and the place clicked last
stays marked without the list scrolling. The note under the list says what
a click does, or why the latest one failed (`Controller.click_failure`).

Return activates the focused button or checkbox and otherwise does
nothing, as in kistitch; it never activates Stop or Next level, so it
never changes a run; Next level takes its mnemonic, N, or a click.
Focus moves to Stop as a smooth starts; an unhop, which has no Stop,
parks it on the window. Either way it goes back to the button of the
operation that ran as it ends. Esc stops a smooth, does nothing during an
unhop, and never closes the window. Closing while a smooth can still
stop asks first; later in a smooth, and throughout an unhop, the window
waits for the run to end and closes then, unless the run failed
(`Controller.close`). A question still open
when the smooth can no longer stop goes away unanswered, and the window
stays open on the outcome.

The panel draws in Qt's Fusion style (`STYLE`) on every platform, as
kistitch's does: macOS's native style draws the Advanced disclosure as a
square bevel button. Fusion still follows the system palette.

Colours come from the palette (`curve.secondary` for captions), but for
the window's background under a light palette, which takes KiCad's panel
grey (`KICAD_PANEL`) since Qt reads macOS's light window as white. The
only style sheet is an invalid field's border, in an error red picked for
a light or a dark palette. The window asks to stay above other windows
with Qt's stay-on-top hint, a normal window rather than a tool window,
which macOS hides when the app loses focus; Wayland ignores the hint.
"""

import html
import sys
import threading
from collections.abc import Callable, Sequence
from functools import partial
from itertools import pairwise
from typing import cast

from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QMimeData,
    QObject,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QCloseEvent,
    QColor,
    QFocusEvent,
    QFont,
    QGuiApplication,
    QKeyEvent,
    QKeySequence,
    QPalette,
    QResizeEvent,
    QShortcut,
    QShowEvent,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from kibends.panel.card import (
    LINE_GAP,
    PART_GAP,
    Card,
    fixes_text,
    fold_button,
    fold_icon,
)
from kibends.panel.controller import (
    ADVANCED,
    MOVING_ON,
    NEXT_LEVEL,
    STOP,
    STOPPING,
    UNHOP_TIP,
    Controller,
    Icon,
    Line,
    Operation,
    Outcome,
    Place,
    RunSmooth,
    RunUnhop,
    Spawn,
    State,
)
from kibends.panel.curve import LengthGraph, secondary, small
from kibends.panel.instance import (
    Claim,
    bring_forward,
    claim,
    kicad_socket,
    kicad_token,
    serve,
    server_name,
)
from kibends.panel.probe import BoardId, Probe, Prober
from kibends.panel.zoom import select_and_zoom
from kibends.present import Field, PanelFields
from kibends.run import run_smooth
from kibends.unhop import run_unhop

TICK_MS = 100
"""How often the window ticks its controller and the elapsed time."""
WIDTH = 380
MIN_WIDTH = 360
MARGINS = (14, 12, 14, 12)
"""Left, top, right, bottom, px."""
BLOCK_SPACING = 8
REPORT_HEIGHT = 138
REPORT_LINES = 7
"""The report area's least height, px, or in lines of the font if more."""
DETAIL_LINES = 4
PLACE_SCHEME = "place"
"""The scheme of a listed place's link, whose path is the place's index."""
PLACE_GAP = 4
"""px under each listed place, whose text may wrap."""
PLACES_NOTE = (
    "Click a place to select its items and show them in KiCad. "
    "This replaces the selection there."
)
NET_LINES = 3
"""The ground net list's most lines before it scrolls."""
BUTTON_WIDTH = 88
STOPPING_PAD = 24
"""px a button needs beyond its text's width."""
ERROR_LIGHT = "#C4161C"
ERROR_DARK = "#FF6B62"
DARK = 0.5
"""A palette whose window is darker than this lightness is dark."""
STYLE = "Fusion"
"""Qt's style for the panel, the same on every platform."""
KICAD_PANEL = QColor("#ECECEC")
"""The background of KiCad's own panels in its light theme."""
MESSAGE_ICON = 12
HEADLINE_ICON = 16
GRID_GAP = 12
SOURCE_GAP = 4
"""px above the settings file's line, beyond the grid's spacing."""
UNHOP_TEXT = (
    "Moves a track that hops to the other outer layer and straight back, and "
    "deletes its vias, but one other copper of its net needs. In a selection, "
    "select both vias and the whole hop. "
    "Refill zones afterwards."
)

ATTRIBUTES = {
    Field.GROUND_NETS: "ground_nets",
    Field.TIME_LIMIT: "time_limit",
    Field.MAX_ITERATIONS: "max_iterations",
    Field.REPULSION: "repulsion",
    Field.RANGE: "falloff_range",
    Field.ATTRACTION: "attraction",
    Field.ATTRACTION_RANGE: "attraction_range",
    Field.SPACING: "spacing",
}
"""The `PanelFields` attribute each field's edit holds."""
DIGITS = {
    Field.TIME_LIMIT: 6,
    Field.MAX_ITERATIONS: 6,
    Field.REPULSION: 5,
    Field.RANGE: 5,
    Field.ATTRACTION: 5,
    Field.ATTRACTION_RANGE: 5,
    Field.SPACING: 14,
}
"""How many digits wide each line edit is."""
TIPS = {
    Field.GROUND_NETS: "Vias and plated through-hole pads of these nets are returns: "
    "other vias are drawn toward them, and their vias spread apart. Separate "
    "names with commas. Override detection when it picked a power net poured on "
    "inner layers.",
    Field.TIME_LIMIT: "How long each spacing level may optimize. When it runs out "
    "at a coarse level, the run moves to the next level and the time starts "
    "again, as it does when a level settles or reaches Max iterations; at the "
    "final level, optimizing stops and the best result so far is "
    "committed. Empty: no limit.",
    Field.MAX_ITERATIONS: "How many iterations each spacing level may take. When "
    "a coarse level reaches it, the run moves to the next level and the count "
    "starts again; at the final level, optimizing stops and the best result so "
    "far is committed. Raise it for large selections that stop at the cap.",
    Field.REPULSION: "Weight of keeping tracks and vias away from other nets' "
    "copper, relative to length. Copper rests with a margin beyond its "
    "clearance and is pressed toward it only where space is tight. It rounds "
    "bends and centres tracks in free space. 0 turns it off: tracks pull tight "
    "against obstacles at exactly the clearance.",
    Field.RANGE: "Distance beyond the required clearance at which the push fades "
    "to zero, and so the widest margin it keeps. Copper farther away has no "
    "effect.",
    Field.ATTRACTION: "Weight of the pull between ground vias and other vias, so "
    "that signal vias keep their return vias near. Plated through-hole pads pull "
    "too: ground pads draw signal vias, and signal pads connected on two or more "
    "layers draw ground vias. While it is above 0, vias of one net that is a "
    "ground net or has a copper zone also push each other apart, and away from "
    "pads of their net, with Repulsion's range. 0 turns all of it off, and Ground "
    "nets is then ignored.",
    Field.ATTRACTION_RANGE: "Distance at which the pull fades to zero: centre to "
    "centre between a ground via and another via, and from a pad's hole wall to "
    "a via's centre.",
    Field.SPACING: "The optimizer models each track as points joined by straight "
    "edges no longer than the spacing. It runs at each spacing in turn, coarsest "
    "first: with few points, long bowed tracks straighten quickly, and the finer "
    "levels add the detail around pads, vias and other copper. A level hands over "
    "to the next when the tracks settle, the time limit runs out or it reaches "
    "Max iterations. The last "
    "value, at most 0.1 mm, is the final spacing; one value runs at it alone. At "
    "most 8 values, each smaller than the one before.",
}
WEIGHT_BY_WIDTH_TIP = (
    "Wide tracks weigh more, so thin tracks give way to them where they compete "
    "for room. Turn it off where width does not follow current, such as wide "
    "ground returns or impedance-set widths."
)
FREE_VIAS_TIP = (
    "Also move the free vias within attraction range of a selected via or a "
    "selected track's copper: vias no track touches and no copper but a zone "
    "of their net reaches. Locked and grouped vias, and those of a diff pair, "
    "stay. Not for the whole board."
)
VIA_IN_PAD_TIP = (
    "Let a moving via settle inside a pad of its own net. KiCad's DRC does not "
    "check via-in-pad, so this is the only guard: use it only where the "
    "fabricator fills and caps vias in pads."
)
VIA_IN_PAD_CAPTION = "Only for filled, capped vias; DRC does not check it."
MOVE_FOOTPRINTS_TIP = (
    "Also move the selected footprints, or every footprint in a whole-board "
    "run, carrying the selected track ends on their pads. Locked footprints "
    "and those kibends cannot carry stay; the run's log names each and why."
)
MOVE_FOOTPRINTS_CAPTION = "Also moves the selected footprints."
ROTATE_FOOTPRINTS_TIP = (
    "Let moving footprints rotate as well as move, in steps of 0.1°. Off, "
    "every footprint keeps its orientation. A footprint whose Kibends.Rotate "
    "field is false keeps it either way."
)
ICONS = {
    Icon.SUCCESS: QStyle.StandardPixmap.SP_DialogApplyButton,
    Icon.INFO: QStyle.StandardPixmap.SP_MessageBoxInformation,
    Icon.WARNING: QStyle.StandardPixmap.SP_MessageBoxWarning,
    Icon.CRITICAL: QStyle.StandardPixmap.SP_MessageBoxCritical,
}


class Poster(QObject):
    """Runs callables posted from any thread on the thread it lives on,
    through a queued signal; once closed, drops them, since a probe may
    answer after the window is gone."""

    _posted = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._posted.connect(self._call, Qt.ConnectionType.QueuedConnection)
        self._lock = threading.Lock()
        self._closed = False

    def post(self, call: Callable[[], None]) -> None:
        # Under the lock, so no post emits once `close` has returned.
        with self._lock:
            if not self._closed:
                self._posted.emit(call)

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def _call(self, call: Callable[[], None]) -> None:
        call()


def is_dark(palette: QPalette) -> bool:
    return palette.color(QPalette.ColorRole.Window).lightnessF() < DARK


def error_colour(palette: QPalette) -> QColor:
    return QColor(ERROR_DARK if is_dark(palette) else ERROR_LIGHT)


def rich(line: Line) -> str:
    bold = f"<b>{html.escape(line.bold)}</b>" if line.bold else ""
    return bold + html.escape(line.rest)


def tinted(label: QWidget, colour: QColor) -> None:
    palette = label.palette()
    palette.setColor(QPalette.ColorRole.WindowText, colour)
    palette.setColor(QPalette.ColorRole.Text, colour)
    label.setPalette(palette)


class NetEditor(QPlainTextEdit):
    """A line edit for a list of net names that wraps instead of
    scrolling: one to `NET_LINES` lines high, as its text needs. Return
    goes to the window, and pasted line breaks and tabs become separators.
    `edited` hears the user's changes, `left` the focus leaving."""

    edited = Signal(str)
    left = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setTabChangesFocus(True)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._setting = False
        self.textChanged.connect(self._changed)
        self._fit()

    def set_text(self, text: str) -> None:
        """Show `text`, keeping the cursor at its end, as no edit."""
        if self.toPlainText() == text:
            return
        self._setting = True
        self.setPlainText(text)
        self.moveCursor(self.textCursor().MoveOperation.End)
        self._setting = False
        self._fit()

    def _changed(self) -> None:
        self._fit()
        if not self._setting:
            self.edited.emit(self.toPlainText())

    def _fit(self) -> None:
        lines = max(1, min(NET_LINES, round(self.document().size().height())))
        margins = self.contentsMargins()
        height = (
            self.fontMetrics().lineSpacing() * lines
            + 2 * self.document().documentMargin()
            + margins.top()
            + margins.bottom()
            + 2 * self.frameWidth()
        )
        self.setFixedHeight(round(height))

    def resizeEvent(self, e: QResizeEvent) -> None:
        super().resizeEvent(e)
        self._fit()

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            e.ignore()
            return
        super().keyPressEvent(e)

    def insertFromMimeData(self, source: QMimeData) -> None:
        text = source.text().replace("\r", "").replace("\t", ", ").replace("\n", ", ")
        self.insertPlainText(text)

    def focusOutEvent(self, e: QFocusEvent) -> None:
        super().focusOutEvent(e)
        self.left.emit()


class ElidedLine(QLabel):
    """One line of plain text, elided in the middle to the width it has, so
    that it neither wraps nor widens the window, and as high with no text."""

    def __init__(self) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.full = ""

    def set_full(self, text: str) -> None:
        if text != self.full:
            self.full = text
            self._elide()

    def sizeHint(self) -> QSize:
        return QSize(0, self.fontMetrics().height())

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def resizeEvent(self, e: QResizeEvent) -> None:
        super().resizeEvent(e)
        self._elide()

    def _elide(self) -> None:
        self.setText(
            self.fontMetrics().elidedText(
                self.full, Qt.TextElideMode.ElideMiddle, self.width()
            )
        )


class Message(QWidget):
    """An invalid field's message, or a failed click's: a warning icon and
    the plain text, in the error colour."""

    def __init__(self) -> None:
        super().__init__()
        self.icon = QLabel()
        self.text = QLabel()
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.text.setWordWrap(True)
        self.text.setFont(small(self.text.font()))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        row.addWidget(self.text, 1)
        self.icon.setPixmap(
            self.style()
            .standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning)
            .pixmap(MESSAGE_ICON, MESSAGE_ICON)
        )
        self.hide()


class Row:
    """A settings row's fields, the message for those invalid and the
    caption the message replaces."""

    def __init__(self, fields: tuple[Field, ...], caption: QLabel | None) -> None:
        self.fields = fields
        self.caption = caption
        self.message = Message()

    def show(self, messages: dict[Field, str]) -> None:
        shown = [messages[f] for f in self.fields if f in messages]
        self.message.text.setText("\n".join(shown))
        self.message.setVisible(bool(shown))
        if self.caption is not None:
            self.caption.setVisible(not shown and bool(self.caption.text()))


class DetailBox(QTextBrowser):
    """A read-only box of plain text, led by a refused start's places, each
    with items a link that `clicked` reports by its index. Its text is
    inserted as text, never read as HTML, so it needs no escaping."""

    clicked = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setOpenLinks(False)
        self.anchorClicked.connect(self._clicked)
        self._places: list[tuple[Place, int, int]] = []
        """Each place listed and where its text starts and ends."""
        self._marked: int | None = None

    def show_text(self, text: str, places: tuple[Place, ...] = ()) -> None:
        """Show `places`, each on lines of its own, then `text`."""
        self.clear()
        self._places = []
        self._marked = None
        plain = QTextCharFormat()
        cursor = QTextCursor(self.document())
        for i, place in enumerate(places):
            if i:
                cursor.insertText("\n", plain)
            start = cursor.position()
            link = QTextCharFormat()
            if place.ids:
                link.setAnchor(True)
                link.setAnchorHref(f"{PLACE_SCHEME}:{i}")
            cursor.insertText(place.text, link)
            self._places.append((place, start, cursor.position()))
        cursor.insertText(text, plain)
        # The insertions took the box's own cursor, and the view, to the end.
        self.moveCursor(QTextCursor.MoveOperation.Start)
        self._colour()

    def mark(self, index: int | None) -> None:
        """Mark the place `index` alone, or none."""
        if index != self._marked:
            self._marked = index
            self._colour()

    def sizeHint(self) -> QSize:
        # Its least height, set by its owner: it grows with the window only.
        return QSize(super().sizeHint().width(), self.minimumHeight())

    def changeEvent(self, e: QEvent) -> None:
        # The box takes a new palette only after its window has.
        super().changeEvent(e)
        if e.type() == QEvent.Type.PaletteChange:
            self._colour()

    def _colour(self) -> None:
        """Colour the links, and the marked one as a selected row, from the
        palette, in place, which keeps the scroll position and the focused
        link, and in one edit block, so that Qt lays the list out once, not
        once a place."""
        palette = self.palette()
        # The active colours: a click in KiCad deactivates the panel.
        colour = partial(palette.color, QPalette.ColorGroup.Active)
        role = QPalette.ColorRole
        cursor = QTextCursor(self.document())
        cursor.beginEditBlock()
        for i, (place, start, end) in enumerate(self._places):
            cursor.setPosition(start)
            cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            marked = i == self._marked
            if place.ids:
                link = QTextCharFormat()
                link.setForeground(
                    colour(role.HighlightedText if marked else role.Link)
                )
                cursor.mergeCharFormat(link)
            block = QTextBlockFormat()
            block.setBottomMargin(PLACE_GAP)
            if marked:
                block.setBackground(QBrush(colour(role.Highlight)))
            cursor.setBlockFormat(block)
        cursor.endEditBlock()

    def createMimeDataFromSelection(self) -> QMimeData:
        # As plain text alone: a link leads nowhere outside the panel.
        data = QMimeData()
        data.setText(self.textCursor().selection().toPlainText())
        return data

    def _clicked(self, url: QUrl) -> None:
        self.clicked.emit(int(url.path()))


class ReportArea(QWidget):
    """The run's outcome, or a hint in its place: a headline, a body, a
    grid of figures and a box for a detail, a refused start's places among
    it, or the run's warnings."""

    def __init__(self) -> None:
        super().__init__()
        self.outcome: Outcome | str | None = None
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setFont(small(self.hint.font()))
        self.icon = QLabel()
        self.headline = QLabel()
        self.headline.setWordWrap(True)
        self.headline.setTextFormat(Qt.TextFormat.RichText)
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(GRID_GAP)
        self.grid.setVerticalSpacing(2)
        self.grid.setColumnStretch(1, 1)
        self.keys: list[QLabel] = []
        self.values: list[QLabel] = []
        self.detail = DetailBox()
        self.places_note = QLabel(PLACES_NOTE)
        self.places_note.setWordWrap(True)
        self.places_note.setFont(small(self.places_note.font()))
        self.click_failed = Message()
        """Why the latest click on a place failed, in place of the note."""
        # No word of it widens the window.
        policy = self.click_failed.text.sizePolicy()
        policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
        self.click_failed.text.setSizePolicy(policy)
        self.copy = QPushButton("Copy")
        self.copy.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self.detail.toPlainText())
        )
        self.warnings: tuple[str, ...] = ()
        self.warnings_shown = False
        self.marked: int | None = None
        """The place clicked last, by its index."""

        column = QVBoxLayout(self)
        column.setContentsMargins(0, 4, 0, 0)
        column.setSpacing(4)
        column.addWidget(self.hint)
        top = QHBoxLayout()
        top.setSpacing(6)
        top.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        top.addWidget(self.headline, 1)
        column.addLayout(top)
        column.addWidget(self.body)
        column.addLayout(self.grid)
        column.addWidget(self.detail, 1)
        under = QHBoxLayout()
        under.setSpacing(GRID_GAP)
        under.addWidget(self.places_note, 1)
        # Centred as one, or its icon would sit above the line it belongs to.
        under.addWidget(self.click_failed, 1, Qt.AlignmentFlag.AlignVCenter)
        under.addStretch()
        under.addWidget(self.copy, 0, Qt.AlignmentFlag.AlignTop)
        column.addLayout(under)
        column.addStretch()
        lines = self.fontMetrics().lineSpacing()
        self.detail.setMinimumHeight(
            round(
                lines * DETAIL_LINES
                + 2 * self.detail.document().documentMargin()
                + 2 * self.detail.frameWidth()
            )
        )
        self.least = max(REPORT_HEIGHT, lines * REPORT_LINES)
        self.set_outcome("")

    def minimumSizeHint(self) -> QSize:
        # At the width it has, since its wrapped lines need more height
        # than the layout's minimum gives them.
        hint = super().minimumSizeHint()
        layout = self.layout()
        height = hint.height()
        if layout is not None and self.width() > 0:
            height = max(height, layout.totalHeightForWidth(self.width()))
        return QSize(hint.width(), max(height, self.least))

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self.updateGeometry()

    def set_outcome(self, outcome: Outcome | str) -> None:
        if outcome == self.outcome:
            return
        self.outcome = outcome
        self.warnings_shown = False
        is_hint = isinstance(outcome, str)
        self.hint.setVisible(is_hint)
        for widget in (self.icon, self.headline, self.body):
            widget.setVisible(not is_hint)
        for label in (*self.keys, *self.values):
            self.grid.removeWidget(label)
            # Hidden now: deleteLater waits for the event loop.
            label.hide()
            label.deleteLater()
        self.keys, self.values = [], []
        if isinstance(outcome, str):
            self.hint.setText(outcome)
            self.warnings = ()
            self._show_detail()
            return
        self.icon.setPixmap(
            self.style()
            .standardIcon(ICONS[outcome.icon])
            .pixmap(HEADLINE_ICON, HEADLINE_ICON)
        )
        self.headline.setText(rich(Line(outcome.title, outcome.rest)))
        self.body.setText(outcome.body)
        self.body.setVisible(bool(outcome.body))
        rows = list(outcome.rows)
        self.warnings = outcome.warnings
        if outcome.warnings:
            rows.append(("Warnings", ""))
        for i, (key, value) in enumerate(rows):
            k = QLabel(key)
            v = QLabel(value)
            v.setWordWrap(True)
            v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.grid.addWidget(k, i, 0, Qt.AlignmentFlag.AlignTop)
            self.grid.addWidget(v, i, 1, Qt.AlignmentFlag.AlignTop)
            k.show()
            v.show()
            self.keys.append(k)
            self.values.append(v)
        if outcome.warnings:
            toggle = self.values[-1]
            toggle.setTextInteractionFlags(
                Qt.TextInteractionFlag.LinksAccessibleByMouse
            )
            toggle.linkActivated.connect(self._link)
            self._label_warnings()
        self.recolour()
        self._show_detail()
        self.updateGeometry()

    def _link(self, _href: str) -> None:
        self.toggle_warnings()

    def toggle_warnings(self) -> None:
        self.warnings_shown = not self.warnings_shown
        self._label_warnings()
        self._show_detail()
        self.updateGeometry()

    def _label_warnings(self) -> None:
        action = "hide" if self.warnings_shown else "show"
        self.values[-1].setText(f'{len(self.warnings)} — <a href="#">{action}</a>')

    def mark(self, place: int | None) -> None:
        """Mark the place clicked last, by its index, or none."""
        self.marked = place
        self.detail.mark(None if self.warnings_shown else place)

    def set_click_failure(self, message: str) -> None:
        """Show why the latest click on a place failed, or, with no
        message, the note again."""
        if message != self.click_failed.text.text():
            self.click_failed.text.setText(message)
            self._show_note()

    def _show_note(self) -> None:
        """The note under the box, while it lists a place with items."""
        outcome = self.outcome
        links = (
            isinstance(outcome, Outcome)
            and not self.warnings_shown
            and any(p.ids for p in outcome.places)
        )
        failure = self.click_failed.text.text()
        self.places_note.setVisible(links and not failure)
        self.click_failed.setVisible(links and bool(failure))
        self.detail.setAccessibleDescription((failure or PLACES_NOTE) if links else "")
        self.updateGeometry()

    def _show_detail(self) -> None:
        """Fill the box with the warnings if they are shown, else with the
        outcome's detail."""
        outcome = self.outcome
        text = ""
        places: tuple[Place, ...] = ()
        if self.warnings_shown:
            text = "\n".join(self.warnings)
        elif isinstance(outcome, Outcome):
            text, places = outcome.after_places, outcome.places
        self.detail.show_text(text, places)
        self.mark(self.marked)
        shown = bool(text or places)
        self.detail.setVisible(shown)
        self.copy.setVisible(shown)
        self._show_note()

    def recolour(self) -> None:
        muted = secondary(self.palette())
        for label in (self.hint, self.places_note, *self.keys):
            tinted(label, muted)
        tinted(self.click_failed.text, error_colour(self.palette()))


class PanelWindow(QWidget):
    def __init__(
        self,
        probe: Callable[[BoardId | None], Probe],
        run: RunSmooth,
        *,
        unhop: RunUnhop,
        show: Callable[[Sequence[str]], None],
        spawn: Spawn,
    ) -> None:
        super().__init__()
        self._built = False
        self._sized = False
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.poster = Poster(self)
        self.controller = Controller(
            post=self.poster.post,
            spawn=spawn,
            probe=probe,
            show=show,
            smooth=run,
            unhop=unhop,
            notify=self.refresh,
            closable=self._closable,
        )
        self.confirm: QMessageBox | None = None
        self._focused = False

        self.scope = QLabel()
        self.scope.setWordWrap(True)
        self.scope.setTextFormat(Qt.TextFormat.RichText)
        self.nets = NetEditor()
        self.edits = {f: QLineEdit() for f in Field if f is not Field.GROUND_NETS}
        self.edits[Field.TIME_LIMIT].setPlaceholderText("none")
        for f, edit in self.edits.items():
            digits = edit.fontMetrics().horizontalAdvance("0" * DIGITS[f])
            edit.setFixedWidth(digits + 16)
        self.ground_caption = QLabel()
        self.use_detected = QPushButton("Use detected")
        self.use_detected.setFlat(True)
        self.use_detected.setCursor(Qt.CursorShape.PointingHandCursor)
        self.weight_by_width = QCheckBox("Weight by &width")
        self.via_in_pad = QCheckBox("Allow via in pad")
        self.via_in_pad_caption = QLabel(VIA_IN_PAD_CAPTION)
        self.free_vias = QCheckBox("Add free vias")
        self.free_vias_caption = QLabel()
        self.move_footprints = QCheckBox("Move footprints")
        self.move_caption = QLabel(MOVE_FOOTPRINTS_CAPTION)
        self.rotate_footprints = QCheckBox("Rotate footprints")
        self.rotate_caption = QLabel()
        self.source = ElidedLine()
        self.restore = QPushButton("Restore defaults")
        self.disclosure = fold_button()
        self.advanced = QWidget()
        self.smooth_card = Card("Smooth", "S&mooth")
        self.smooth_button = self.smooth_card.button
        self.unhop_card = Card("Unhop", "&Unhop")
        self.unhop_button = self.unhop_card.button
        self.unhop_button.setToolTip(UNHOP_TIP)
        self.progress = QLabel()
        self.progress.setTextFormat(Qt.TextFormat.RichText)
        self.progress.setWordWrap(True)
        self.elapsed = QLabel()
        self.elapsed.setAlignment(Qt.AlignmentFlag.AlignRight)
        figures = QFont(self.elapsed.font())
        figures.setFeature(QFont.Tag("tnum"), 1)
        self.elapsed.setFont(figures)
        self.graph_title = QLabel()
        self.graph_figure = QLabel()
        self.graph_figure.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.graph = LengthGraph()
        self.graph_box = QWidget()
        self.activity = QWidget()
        self.report = ReportArea()
        self.stop_button = QPushButton(f"&{STOP}")
        self.next_button = QPushButton(f"&{NEXT_LEVEL}")
        self.next_button.setToolTip(self.controller.next_level_tip)
        self.captions: list[QLabel] = [
            self.ground_caption,
            self.free_vias_caption,
            self.via_in_pad_caption,
            self.move_caption,
            self.rotate_caption,
            self.source,
        ]
        self.rows: list[Row] = []
        self._lay_out()
        self._describe()

        fields = self.controller.fields
        for f, edit in self.edits.items():
            edit.setText(cast(str, getattr(fields, ATTRIBUTES[f])))
            edit.textEdited.connect(self._edited)
            edit.editingFinished.connect(partial(self.controller.leave, f))
        self.nets.edited.connect(self.controller.type_ground_nets)
        self.nets.left.connect(lambda: self.controller.leave(Field.GROUND_NETS))
        self.use_detected.clicked.connect(self.controller.use_detected)
        self.weight_by_width.setChecked(fields.weight_by_width)
        self.weight_by_width.toggled.connect(self._edited)
        self.via_in_pad.setChecked(fields.allow_via_in_pad)
        self.via_in_pad.toggled.connect(self._edited)
        self.free_vias.setChecked(fields.add_free_vias)
        self.free_vias.toggled.connect(self._edited)
        self.move_footprints.setChecked(fields.move_footprints)
        self.move_footprints.toggled.connect(self._edited)
        self.rotate_footprints.setChecked(fields.rotate_footprints)
        self.rotate_footprints.toggled.connect(self._edited)
        self.restore.clicked.connect(self.controller.restore_defaults)
        self.disclosure.clicked.connect(
            lambda: self._disclose(not self.advanced.isVisible())
        )
        self.smooth_button.clicked.connect(self.attempt_run)
        self.unhop_button.clicked.connect(self.controller.unhop)
        for card in (self.smooth_card, self.unhop_card):
            card.folded.connect(self._fit)
        self.report.detail.clicked.connect(self.controller.show_place)
        self.stop_button.clicked.connect(self.controller.stop)
        self.next_button.clicked.connect(self.controller.next_level)
        QShortcut(QKeySequence.StandardKey.Close, self).activated.connect(self.close)
        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._backdrop()
        self._recolour()
        self.unhop_card.set_open(False)
        self.graph_box.hide()
        self._disclose(False)
        self.setFocus()
        self.refresh()
        self._built = True

    def _lay_out(self) -> None:
        column = QVBoxLayout(self)
        column.setContentsMargins(*MARGINS)
        column.setSpacing(BLOCK_SPACING)
        column.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        column.addWidget(self.scope)
        top = rule()
        top.setMinimumWidth(MIN_WIDTH - MARGINS[0] - MARGINS[2])
        column.addWidget(top)
        column.addWidget(self.smooth_card)
        column.addWidget(self.unhop_card)

        settings = QGridLayout()
        settings.setHorizontalSpacing(8)
        settings.setVerticalSpacing(3)
        settings.setColumnStretch(1, 1)
        nets_label = QLabel("&Ground nets")
        nets_label.setBuddy(self.nets)
        settings.addWidget(nets_label, 0, 0, Qt.AlignmentFlag.AlignRight)
        settings.addWidget(self.nets, 0, 1)
        under = QHBoxLayout()
        under.setSpacing(4)
        self.ground_caption.setWordWrap(True)
        under.addWidget(self.ground_caption, 1)
        under.addWidget(self.use_detected)
        settings.addLayout(under, 1, 1)
        time_label = QLabel("&Time limit")
        time_label.setBuddy(self.edits[Field.TIME_LIMIT])
        settings.addWidget(
            time_label,
            2,
            0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        settings.addLayout(
            fields_row(self.edits[Field.TIME_LIMIT], QLabel("s per spacing level")),
            2,
            1,
        )
        time = Row((Field.TIME_LIMIT,), None)
        settings.addWidget(time.message, 3, 1)
        self.rows.append(time)
        # On two lines: on one, the label column would widen the window and
        # wrap the captions beside it.
        cap_label = QLabel("Max\n&iterations")
        cap_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        cap_label.setBuddy(self.edits[Field.MAX_ITERATIONS])
        settings.addWidget(
            cap_label,
            4,
            0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        settings.addLayout(
            fields_row(self.edits[Field.MAX_ITERATIONS], QLabel("per spacing level")),
            4,
            1,
        )
        cap = Row((Field.MAX_ITERATIONS,), None)
        settings.addWidget(cap.message, 5, 1)
        self.rows.append(cap)
        settings.addWidget(self.weight_by_width, 6, 1)
        settings.addWidget(self.free_vias, 7, 1)
        self.free_vias_caption.setWordWrap(True)
        settings.addWidget(self.free_vias_caption, 8, 1)
        settings.addWidget(self.via_in_pad, 9, 1)
        settings.addWidget(self.via_in_pad_caption, 10, 1)
        settings.addWidget(self.move_footprints, 11, 1)
        settings.addWidget(self.move_caption, 12, 1)
        settings.addWidget(self.rotate_footprints, 13, 1)
        settings.addWidget(self.rotate_caption, 14, 1)
        # A gap, so the line does not read as the caption above it.
        settings.setRowMinimumHeight(15, SOURCE_GAP)
        settings.addWidget(self.source, 16, 1)
        smooth = self.smooth_card.body
        smooth.addLayout(settings)
        smooth.addWidget(self.disclosure, 0, Qt.AlignmentFlag.AlignLeft)
        advanced = QGridLayout(self.advanced)
        advanced.setContentsMargins(0, 0, 0, 4)
        advanced.setHorizontalSpacing(8)
        advanced.setVerticalSpacing(3)
        advanced.setColumnStretch(1, 1)
        line = 0
        for weight, reach, caption in (
            (
                Field.REPULSION,
                Field.RANGE,
                "Pushes tracks and vias away from other nets' copper.",
            ),
            (
                Field.ATTRACTION,
                Field.ATTRACTION_RANGE,
                "Pulls signal vias and ground vias toward each other.",
            ),
        ):
            title = group_title(weight.value, self.edits[weight])
            reach_label = QLabel("range")
            reach_label.setBuddy(self.edits[reach])
            advanced.addWidget(title, line, 0)
            advanced.addLayout(
                fields_row(
                    self.edits[weight],
                    spacer(8),
                    reach_label,
                    self.edits[reach],
                    QLabel("mm"),
                ),
                line,
                1,
            )
            line = self._caption_rows(advanced, line + 1, (weight, reach), caption)
        advanced.addWidget(group_title("Spacing", self.edits[Field.SPACING]), line, 0)
        advanced.addLayout(fields_row(self.edits[Field.SPACING], QLabel("mm")), line, 1)
        line = self._caption_rows(
            advanced,
            line + 1,
            (Field.SPACING,),
            "Distance between track points: coarse levels straighten long tracks "
            "fast, the last adds detail.",
        )
        advanced.addWidget(self.restore, line, 0, 1, 2, Qt.AlignmentFlag.AlignRight)
        smooth.addWidget(self.advanced)

        graph = QVBoxLayout(self.graph_box)
        graph.setContentsMargins(0, 0, 0, 0)
        graph.setSpacing(0)
        header = QHBoxLayout()
        header.addWidget(self.graph_title, 1)
        header.addWidget(self.graph_figure)
        self.captions += [self.graph_title, self.graph_figure]
        graph.addLayout(header)
        graph.addWidget(self.graph)
        self.smooth_card.add_below(self.graph_box)
        activity = QVBoxLayout(self.activity)
        # Clear of the graph's tick labels above it.
        activity.setContentsMargins(0, PART_GAP, 0, 0)
        activity.setSpacing(LINE_GAP)
        progress = QHBoxLayout()
        progress.addWidget(self.progress, 1)
        progress.addWidget(self.elapsed, 0, Qt.AlignmentFlag.AlignTop)
        activity.addLayout(progress)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.next_button)
        buttons.addWidget(self.stop_button)
        activity.addLayout(buttons)
        self.smooth_card.add_below(self.activity)

        description = QLabel(UNHOP_TEXT)
        description.setWordWrap(True)
        self.captions.append(description)
        self.unhop_card.body.addWidget(description)
        column.addWidget(rule())
        column.addWidget(self.report, 1)
        actions = (self.smooth_button, self.unhop_button, self.stop_button)
        width = max(
            BUTTON_WIDTH,
            *(b.sizeHint().width() for b in actions),
            self.stop_button.fontMetrics().horizontalAdvance(STOPPING) + STOPPING_PAD,
        )
        for button in actions:
            button.setMinimumWidth(width)
        # As wide as either of its labels needs, so that it keeps its width,
        # but no narrower than the others.
        metrics = self.next_button.fontMetrics()
        self.next_button.setMinimumWidth(
            max(
                width,
                *(
                    metrics.horizontalAdvance(t) + STOPPING_PAD
                    for t in (NEXT_LEVEL, MOVING_ON)
                ),
            )
        )
        for label in self.captions:
            label.setFont(small(label.font()))

        order: list[QWidget] = [
            self.smooth_card.fold,
            self.smooth_button,
            self.nets,
            self.use_detected,
            self.edits[Field.TIME_LIMIT],
            self.edits[Field.MAX_ITERATIONS],
            self.weight_by_width,
            self.free_vias,
            self.via_in_pad,
            self.move_footprints,
            self.rotate_footprints,
            self.disclosure,
            *(self.edits[f] for f in Field if f in ADVANCED and f is not Field.SPACING),
            self.edits[Field.SPACING],
            self.restore,
            self.next_button,
            self.stop_button,
            self.unhop_card.fold,
            self.unhop_button,
            self.report.detail,
            self.report.copy,
        ]
        for first, second in pairwise(order):
            QWidget.setTabOrder(first, second)

    def _caption_rows(
        self, grid: QGridLayout, line: int, fields: tuple[Field, ...], text: str
    ) -> int:
        """Lay out the message and the caption under a row of `fields`, from
        `line`; the next free line."""
        caption = QLabel(text)
        caption.setWordWrap(True)
        self.captions.append(caption)
        row = Row(fields, caption)
        self.rows.append(row)
        grid.addWidget(row.message, line, 0, 1, 2)
        grid.addWidget(caption, line + 1, 0, 1, 2)
        return line + 2

    def _describe(self) -> None:
        """Every input's accessible name and description."""
        for f, edit in self.edits.items():
            edit.setAccessibleName(f.value)
            edit.setToolTip(TIPS[f])
        self.nets.setAccessibleName(Field.GROUND_NETS.value)
        self.nets.setToolTip(TIPS[Field.GROUND_NETS])
        self.nets.setAccessibleDescription(TIPS[Field.GROUND_NETS])
        self.weight_by_width.setAccessibleName("Weight by width")
        self.weight_by_width.setToolTip(WEIGHT_BY_WIDTH_TIP)
        self.weight_by_width.setAccessibleDescription(WEIGHT_BY_WIDTH_TIP)
        self.free_vias.setAccessibleName("Add free vias")
        self.free_vias.setToolTip(FREE_VIAS_TIP)
        self.free_vias.setAccessibleDescription(FREE_VIAS_TIP)
        self.via_in_pad.setAccessibleName("Allow via in pad")
        self.via_in_pad.setToolTip(VIA_IN_PAD_TIP)
        self.via_in_pad.setAccessibleDescription(VIA_IN_PAD_TIP)
        self.move_footprints.setAccessibleName("Move footprints")
        self.move_footprints.setToolTip(MOVE_FOOTPRINTS_TIP)
        self.move_footprints.setAccessibleDescription(MOVE_FOOTPRINTS_TIP)
        self.rotate_footprints.setAccessibleName("Rotate footprints")
        self.rotate_footprints.setToolTip(ROTATE_FOOTPRINTS_TIP)
        self.rotate_footprints.setAccessibleDescription(ROTATE_FOOTPRINTS_TIP)

    def refresh(self) -> None:
        """Set the widgets from the controller."""
        c = self.controller
        self.setWindowTitle(c.title)
        self.scope.setText(rich(c.scope_line))
        editable = c.editable
        fields = c.fields
        shown = dict(c.shown_invalid)
        error = error_colour(self.palette()).name()
        for f, edit in self.edits.items():
            text = cast(str, getattr(fields, ATTRIBUTES[f]))
            if edit.text() != text:
                edit.setText(text)
            edit.setReadOnly(not editable)
            message = shown.get(f)
            style = f"QLineEdit {{ border: 2px solid {error}; border-radius: 3px; }}"
            edit.setStyleSheet(style if message else "")
            edit.setAccessibleDescription(message or TIPS[f])
        for row in self.rows:
            row.show(shown)
        ground = c.ground
        self.nets.set_text(ground.text)
        self.nets.setPlaceholderText(ground.placeholder)
        self.nets.setEnabled(ground.enabled)
        self.nets.setReadOnly(not editable)
        self.ground_caption.setText(ground.caption)
        self.ground_caption.setVisible(bool(ground.caption))
        self.use_detected.setVisible(ground.use_detected)
        self.use_detected.setEnabled(editable)
        self.weight_by_width.setChecked(fields.weight_by_width)
        self.weight_by_width.setEnabled(editable)
        self.via_in_pad.setChecked(fields.allow_via_in_pad)
        self.via_in_pad.setEnabled(editable)
        free = c.free_vias
        self.free_vias.setChecked(fields.add_free_vias)
        self.free_vias.setEnabled(editable and free.enabled)
        self.free_vias_caption.setText(free.caption)
        self.move_footprints.setChecked(fields.move_footprints)
        self.move_footprints.setEnabled(editable)
        rotate = c.rotate_footprints
        self.rotate_footprints.setChecked(fields.rotate_footprints)
        self.rotate_footprints.setEnabled(editable and rotate.enabled)
        self.rotate_caption.setText(rotate.caption)
        self.restore.setEnabled(editable)
        self._label_disclosure()
        self.smooth_card.set_fixes(len(c.invalid))
        source = c.settings_line
        self.source.set_full(source.text)
        self.source.setToolTip(source.tip)
        # Described anew only as the state changes, as the progress line is
        # named.
        if self.source.accessibleDescription() != source.text:
            self.source.setAccessibleDescription(source.text)
        self.smooth_card.set_unsaved(source.warn)
        self._show_status()
        if (
            c.state is State.RUNNING
            and c.operation is Operation.SMOOTH
            and self.graph_box.isHidden()
        ):
            self.graph_box.show()
            self._fit()

        line = c.progress_line
        self.progress.setText(rich(line))
        # Named anew only as the stage changes, not at every iteration.
        name = line.bold or line.rest
        if self.progress.accessibleName() != name:
            self.progress.setAccessibleName(name)
        self.elapsed.setText(c.elapsed)
        self.graph.set_graph(c.graph)
        self.graph_title.setText(c.graph_title)
        self.graph_figure.setText(c.graph_figure)
        if self.graph.accessibleDescription() != c.graph_description:
            self.graph.setAccessibleDescription(c.graph_description)
        self.report.set_outcome(c.report)
        self.report.mark(c.shown_place)
        self.report.set_click_failure(c.click_failure)
        label = c.stop_label
        self.stop_button.setText(f"&{label}" if label == STOP else label)
        self.stop_button.setToolTip(c.stop_tip)
        label = c.next_level_label
        self.next_button.setText(f"&{label}" if label == NEXT_LEVEL else label)
        self._enable_buttons(
            {
                self.smooth_button: c.smooth_enabled,
                self.unhop_button: c.unhop_enabled,
                self.stop_button: c.stop_enabled,
                self.next_button: c.next_level_enabled,
            },
            self.smooth_button
            if c.operation is Operation.SMOOTH
            else self.unhop_button,
        )
        self.smooth_button.setToolTip(c.smooth_tip)
        self._drop_question()

    def _drop_question(self) -> None:
        """Take the question on closing away once the run can no longer
        stop, so that the window stays open on its outcome."""
        box = self.confirm
        if box is not None and not self.controller.close_asks:
            self.confirm = None
            box.done(0)

    def _show_status(self) -> None:
        for card, operation in (
            (self.smooth_card, Operation.SMOOTH),
            (self.unhop_card, Operation.UNHOP),
        ):
            text = self.controller.status(operation)
            if card.status.text() != text:
                card.status.setText(text)

    def _enable_buttons(
        self, enabled: dict[QPushButton, bool], home: QPushButton
    ) -> None:
        """Enable the buttons as given. Focus on a button that turns off
        moves to Stop if it is on, else to `home`, the button of the latest
        run's operation, if that is on, else to the window, which takes Esc
        as well, and back to `home` once it is on; at launch it goes to
        Smooth once Smooth is first on."""
        focus = self.focusWidget()
        parked = focus is self or not self._focused
        if isinstance(focus, QPushButton) and not enabled.get(focus, True):
            if enabled[self.stop_button]:
                self.stop_button.setEnabled(True)
                self.stop_button.setFocus()
            else:
                parked = True
                self.setFocus()
        for button, on in enabled.items():
            button.setEnabled(on)
        if enabled[home] and parked:
            self._focused = True
            home.setFocus()

    def _label_disclosure(self) -> None:
        fixes = self.controller.advanced_fixes
        shown = self.advanced.isVisible()
        warn = fixes > 0 and not shown
        self.disclosure.setText("&Advanced" + (fixes_text(fixes) if warn else ""))
        self.disclosure.setIcon(fold_icon(self.disclosure, shown, warn))

    def _edited(self) -> None:
        texts = {ATTRIBUTES[f]: e.text() for f, e in self.edits.items()}
        self.controller.edit(
            PanelFields(
                **texts,
                weight_by_width=self.weight_by_width.isChecked(),
                allow_via_in_pad=self.via_in_pad.isChecked(),
                add_free_vias=self.free_vias.isChecked(),
                move_footprints=self.move_footprints.isChecked(),
                rotate_footprints=self.rotate_footprints.isChecked(),
            )
        )

    def _disclose(self, shown: bool) -> None:
        self.advanced.setVisible(shown)
        self._label_disclosure()
        self._fit()

    def _fit(self) -> None:
        """Fit the window's height to what it shows."""
        # The cards' own layouts update on posted events; the window's
        # minimum is stale until they have.
        QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        layout = self.layout()
        if isinstance(layout, QLayout):
            layout.activate()
        self.resize(self.width(), self.sizeHint().height())

    def attempt_run(self) -> None:
        """Smooth, after taking in the field that has focus."""
        focus = self.focusWidget()
        for f, edit in self.edits.items():
            if focus is edit:
                self.controller.leave(f)
        if focus is self.nets:
            self.controller.leave(Field.GROUND_NETS)
        self.controller.smooth()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            focus = self.focusWidget()
            # Never Stop or Next level: focus moves to Stop as a run starts,
            # and a second or held Return must not change the run; Esc stops.
            if isinstance(focus, QAbstractButton) and focus not in (
                self.stop_button,
                self.next_button,
            ):
                focus.click()
            event.accept()
        elif key == Qt.Key.Key_Escape:
            self.controller.stop()
            event.accept()
        else:
            super().keyPressEvent(event)

    def showEvent(self, event: QShowEvent) -> None:
        # Sized once shown, when the style's metrics apply.
        if not self._sized:
            self._sized = True
            self.resize(WIDTH, self.height())
            self._fit()
        super().showEvent(event)

    def _tick(self) -> None:
        self.controller.tick()
        self.elapsed.setText(self.controller.elapsed)
        self._show_status()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if (
            event.type()
            in (
                QEvent.Type.PaletteChange,
                QEvent.Type.ApplicationPaletteChange,
            )
            and self._built
        ):
            self._backdrop()
            self._recolour()
            self.refresh()

    def _backdrop(self) -> None:
        """Set the window's background from the application's palette:
        KiCad's panel grey under a light one, its own under a dark one.
        Setting it only when it differs ends the palette change it sends."""
        system = QApplication.palette()
        role = QPalette.ColorRole.Window
        colour = system.color(role) if is_dark(system) else KICAD_PANEL
        if self.palette().color(role) != colour:
            palette = QPalette()
            palette.setColor(role, colour)
            self.setPalette(palette)

    def _recolour(self) -> None:
        palette = self.palette()
        muted = secondary(palette)
        for label in self.captions:
            tinted(label, muted)
        error = error_colour(palette)
        for row in self.rows:
            tinted(row.message.text, error)
        link = self.use_detected.palette()
        link.setColor(
            QPalette.ColorRole.ButtonText, palette.color(QPalette.ColorRole.Link)
        )
        self.use_detected.setPalette(link)
        self.report.recolour()
        self.graph.update()

    def _closable(self) -> None:
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        c = self.controller
        if c.close_asks:
            event.ignore()
            self._ask_to_close()
            return
        if c.close():
            self._timer.stop()
            self.poster.close()
            event.accept()
        else:
            event.ignore()
            self.refresh()

    def _ask_to_close(self) -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("A run is in progress")
        box.setText("A run is in progress")
        box.setInformativeText(self.controller.close_question)
        stop = box.addButton("Stop and close", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Keep running", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(stop)
        box.setWindowModality(Qt.WindowModality.WindowModal)

        def answered(button: QAbstractButton) -> None:
            self.confirm = None
            c = self.controller
            if button is stop and c.close_asks and c.close():
                self.close()
            self.refresh()

        box.buttonClicked.connect(answered)
        self.confirm = box
        box.open()


def rule() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setFrameShadow(QFrame.Shadow.Sunken)
    return line


def spacer(width: int) -> QWidget:
    gap = QWidget()
    gap.setFixedWidth(width)
    return gap


def fields_row(*widgets: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(6)
    for widget in widgets:
        row.addWidget(widget)
    row.addStretch(1)
    return row


def group_title(text: str, buddy: QWidget) -> QLabel:
    title = QLabel(text)
    bold = QFont(title.font())
    bold.setBold(True)
    title.setFont(bold)
    title.setBuddy(buddy)
    return title


def start_thread(work: Callable[[], None], *, daemon: bool) -> None:
    threading.Thread(target=work, daemon=daemon).start()


def main() -> None:
    """Open the panel and run until it is closed, or, when a panel for the
    same KiCad is open, bring that one forward and return (`instance`)."""
    app = QApplication(sys.argv)
    app.setStyle(STYLE)
    outcome, server = claim(server_name(kicad_socket(), kicad_token()))
    if outcome == Claim.RAISED:
        return
    window = PanelWindow(
        Prober(),
        run_smooth,
        unhop=run_unhop,
        show=select_and_zoom,
        spawn=start_thread,
    )
    serve(server, partial(bring_forward, window))
    bring_forward(window)
    window.controller.tick()
    app.exec()
    server.close()
