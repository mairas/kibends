"""One operation's card in the panel, after kistitch's step cards: a header
line with a fold arrow and the card's title on the left and its action
button on the right, then the foldable content, then a status line and
whatever the card shows outside its fold (`add_below`).

A folded card whose content has fields to fix says how many in its header,
with a warning sign after the arrow, as the Advanced fold does
(`fold_icon`); one whose settings will not be saved says so the same way
when no field needs a fix.
"""

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStyle,
    QStyleOption,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

ARROW = 10
WARNING_ICON = 14
ICON_GAP = 4
"""px between the arrow and the warning sign."""
INDENT = 12
"""px from a card's left edge to its content. Any more and the Smooth
card's one-line captions no longer fit the window's least width."""
LINE_GAP = 2
PART_GAP = 4
"""px between a card's content, its status line and what follows it."""


UNSAVED = "settings not saved"


def fixes_count(fixes: int) -> str:
    return f"{fixes} field{' needs' if fixes == 1 else 's need'} a fix"


def fixes_text(fixes: int) -> str:
    return f" — {fixes_count(fixes)}"


def fold_icon(button: QToolButton, shown: bool, warn: bool) -> QIcon:
    """A fold's arrow, followed by a warning sign if `warn`; sets the
    button's icon size to fit it."""
    ratio = button.devicePixelRatioF()
    width = ARROW + (ICON_GAP + WARNING_ICON if warn else 0)
    pixmap = QPixmap(QSize(round(width * ratio), round(WARNING_ICON * ratio)))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    option = QStyleOption()
    option.initFrom(button)
    option.rect = QRect(0, (WARNING_ICON - ARROW) // 2, ARROW, ARROW)
    arrow = (
        QStyle.PrimitiveElement.PE_IndicatorArrowDown
        if shown
        else QStyle.PrimitiveElement.PE_IndicatorArrowRight
    )
    button.style().drawPrimitive(arrow, option, painter, button)
    if warn:
        sign = button.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning)
        sign.paint(painter, ARROW + ICON_GAP, 0, WARNING_ICON, WARNING_ICON)
    painter.end()
    button.setIconSize(QSize(width, WARNING_ICON))
    return QIcon(pixmap)


def fold_button() -> QToolButton:
    fold = QToolButton()
    fold.setAutoRaise(True)
    fold.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    return fold


class Card(QWidget):
    """An operation's card: lay its content out in `body`. `folded` hears
    each fold or unfold."""

    folded = Signal()

    def __init__(self, title: str, action: str) -> None:
        super().__init__()
        self.title = title
        self._fixes = 0
        self._unsaved = False
        self.fold = fold_button()
        bold = QFont(self.fold.font())
        bold.setBold(True)
        self.fold.setFont(bold)
        self.fold.setAccessibleName(f"{title} section")
        self.button = QPushButton(action)
        self.button.setAccessibleName(title)
        self.content = QWidget()
        self.status = QLabel()
        self.status.setWordWrap(True)

        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(LINE_GAP)
        header = QHBoxLayout()
        header.addWidget(self.fold, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addStretch(1)
        header.addWidget(self.button)
        column.addLayout(header)
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(INDENT, 0, 0, PART_GAP)
        self.body.setSpacing(LINE_GAP)
        column.addWidget(self.content)
        self.below = QVBoxLayout()
        self.below.setContentsMargins(INDENT, 0, 0, 0)
        self.below.setSpacing(PART_GAP)
        self.below.addWidget(self.status)
        column.addLayout(self.below)
        self.fold.clicked.connect(lambda: self.set_open(not self.is_open))
        self._show()

    @property
    def is_open(self) -> bool:
        return not self.content.isHidden()

    def set_open(self, shown: bool) -> None:
        if shown == self.is_open:
            return
        self.content.setVisible(shown)
        self._show()
        self.folded.emit()

    def add_below(self, widget: QWidget) -> None:
        """Show `widget` under the status line, outside the fold."""
        self.below.addWidget(widget)

    def set_fixes(self, fixes: int) -> None:
        """How many of the content's fields need a fix."""
        if fixes != self._fixes:
            self._fixes = fixes
            self._show()

    def set_unsaved(self, unsaved: bool) -> None:
        """Whether the content's settings will not be saved."""
        if unsaved != self._unsaved:
            self._unsaved = unsaved
            self._show()

    def _show(self) -> None:
        # A field to fix blocks the run, and so any save: it alone is named.
        if self._fixes > 0:
            note = fixes_count(self._fixes)
        elif self._unsaved:
            note = UNSAVED
        else:
            note = ""
        warn = bool(note) and not self.is_open
        self.fold.setText(self.title + (f" — {note}" if warn else ""))
        self.fold.setIcon(fold_icon(self.fold, self.is_open, warn))
