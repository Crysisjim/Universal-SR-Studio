"""Centred flow layout: lays widgets out left to right and wraps to the next line
when the width runs out (each line centred). A QHBoxLayout never wraps, so a long
row of options becomes the minimum width of the whole window."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QFrame, QLabel, QLayout, QWidgetItem


class FlowLayout(QLayout):
    def __init__(self, parent=None, spacing: int = 10, line_spacing: int = 6):
        super().__init__(parent)
        self._items = []
        self._h = spacing
        self._v = line_spacing
        self.setContentsMargins(0, 0, 0, 0)

    # QBoxLayout-compatible helpers used by the pages
    def setSpacing(self, spacing: int) -> None:  # noqa: N802 (Qt naming)
        self._h = spacing

    def addStretch(self, *_):  # noqa: N802 — lines are centred instead
        pass

    def addWidget(self, widget):  # noqa: N802
        self.addChildWidget(widget)
        self.addItem(QWidgetItem(widget))

    # QLayout interface
    def addItem(self, item):  # noqa: N802
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self):  # noqa: N802
        return True

    def heightForWidth(self, width):  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect):  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, apply=True)

    def sizeHint(self):  # noqa: N802
        return self.minimumSize()

    def minimumSize(self):  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    @staticmethod
    def _is_sep(item):
        w = item.widget()
        return isinstance(w, QFrame) and w.frameShape() == QFrame.VLine

    def _units(self):
        """Visible items grouped so a line never breaks between a label and the
        widget it names ("Quality:" + combo): a QLabel sticks to the next item."""
        units, cur = [], []
        for item in self._items:
            w = item.widget()
            if w is not None and not w.isVisibleTo(w.parentWidget()):
                continue
            cur.append(item)
            if not isinstance(w, QLabel):  # a label waits for the widget it names
                units.append(cur)
                cur = []
        if cur:
            units.append(cur)
        return units

    def _do_layout(self, rect, apply):
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())

        def unit_w(unit):
            return sum(i.sizeHint().width() for i in unit) + self._h * (len(unit) - 1)

        lines, line, line_w = [], [], 0
        for unit in self._units():
            w = unit_w(unit)
            extra = self._h if line else 0
            if line and line_w + extra + w > r.width():
                lines.append(line)
                line, line_w, extra = [], 0, 0
            line.append(unit)
            line_w += extra + w
        if line:
            lines.append(line)

        y = r.y()
        hidden = []
        for line in lines:
            # a separator has no meaning at the start or the end of a line
            while line and len(line[0]) == 1 and self._is_sep(line[0][0]):
                hidden.append(line.pop(0)[0])
            while line and len(line[-1]) == 1 and self._is_sep(line[-1][0]):
                hidden.append(line.pop()[0])
            if not line:
                continue
            items = [i for unit in line for i in unit]
            line_w = sum(i.sizeHint().width() for i in items) + self._h * (len(items) - 1)
            line_h = max(i.sizeHint().height() for i in items)
            x = r.x() + max(0, (r.width() - line_w) // 2)  # centred line
            for item in items:
                hint = item.sizeHint()
                if apply:
                    item.setGeometry(QRect(QPoint(x, y + (line_h - hint.height()) // 2), hint))
                x += hint.width() + self._h
            y += line_h + self._v
        if apply:
            for item in hidden:
                item.setGeometry(QRect())
        return max(0, y - r.y() - self._v) + m.top() + m.bottom()
