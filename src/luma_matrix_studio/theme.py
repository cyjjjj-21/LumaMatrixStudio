from __future__ import annotations

import math
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication


COLORS = {
    "canvas": "#0B1117",
    "surface": "#111820",
    "surface_raised": "#17212A",
    "border": "#2A3641",
    "text": "#E7EDF2",
    "muted": "#8FA0AD",
    "accent": "#65B7C8",
    "accent_hover": "#7CC6D5",
    "warning": "#E2B86B",
    "danger": "#DF7B78",
    "grid": "#2A3641",
}


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    families = set(QFontDatabase.families())
    preferred = (
        (".AppleSystemUIFont", "PingFang SC", "Arial Unicode MS")
        if sys.platform == "darwin"
        else ("Segoe UI", "Microsoft YaHei UI", "Noto Sans CJK SC", "DejaVu Sans")
    )
    family = next((name for name in preferred if name in families), sorted(families)[0])
    font = QFont(family)
    font.setPointSize(10)
    app.setFont(font)
    app.setStyleSheet(
        f"""
        QMainWindow, QWidget {{
            background: {COLORS['canvas']};
            color: {COLORS['text']};
        }}
        QLabel {{ background: transparent; }}
        QWidget#Header {{
            background: {COLORS['surface']};
            border-bottom: 1px solid {COLORS['border']};
        }}
        QWidget#ControlRail {{
            background: {COLORS['surface']};
            border-right: 1px solid {COLORS['border']};
        }}
        QWidget#PlotPanel {{
            background: {COLORS['surface']};
            border: 1px solid {COLORS['border']};
            border-radius: 6px;
        }}
        QLabel#Brand {{
            font-size: 20px;
            font-weight: 700;
            letter-spacing: 1px;
        }}
        QLabel#Eyebrow {{
            color: {COLORS['accent']};
            font-size: 9px;
            font-weight: 700;
            letter-spacing: 2px;
        }}
        QLabel#SectionTitle {{
            font-size: 12px;
            font-weight: 700;
        }}
        QLabel#Meta, QLabel#Caption {{
            color: {COLORS['muted']};
            font-size: 9px;
        }}
        QLabel#StatusGood {{ color: {COLORS['accent']}; font-weight: 600; }}
        QLabel#StatusWarn {{ color: {COLORS['warning']}; font-weight: 600; }}
        QLabel#StatusError {{ color: {COLORS['danger']}; font-weight: 600; }}
        QPushButton {{
            min-height: 34px;
            padding: 0 14px;
            border: 1px solid {COLORS['border']};
            border-radius: 5px;
            background: {COLORS['surface_raised']};
            color: {COLORS['text']};
            font-weight: 600;
        }}
        QPushButton:hover {{ border-color: {COLORS['accent']}; }}
        QPushButton:pressed {{ background: #1C2A34; }}
        QPushButton:disabled {{ color: #61717D; background: #121920; border-color: #202B34; }}
        QPushButton#PrimaryButton {{
            background: {COLORS['accent']};
            color: #071116;
            border: none;
        }}
        QPushButton#PrimaryButton:hover {{ background: {COLORS['accent_hover']}; }}
        QComboBox, QSpinBox {{
            min-height: 32px;
            padding: 0 8px;
            border: 1px solid {COLORS['border']};
            border-radius: 4px;
            background: #0E151C;
            selection-background-color: {COLORS['accent']};
        }}
        QComboBox:focus, QSpinBox:focus {{ border-color: {COLORS['accent']}; }}
        QComboBox::drop-down {{ border: none; width: 24px; }}
        QProgressBar {{
            border: none;
            border-radius: 2px;
            background: #1A242D;
            max-height: 3px;
        }}
        QProgressBar::chunk {{ background: {COLORS['accent']}; border-radius: 2px; }}
        QTableWidget {{
            background: {COLORS['surface']};
            alternate-background-color: #141D25;
            border: none;
            gridline-color: {COLORS['border']};
            selection-background-color: #24414A;
        }}
        QHeaderView::section {{
            background: #141D25;
            color: {COLORS['muted']};
            border: none;
            border-bottom: 1px solid {COLORS['border']};
            padding: 6px;
            font-size: 9px;
            font-weight: 600;
        }}
        QSplitter::handle {{ background: {COLORS['canvas']}; width: 7px; height: 7px; }}
        QToolTip {{
            background: {COLORS['surface_raised']};
            color: {COLORS['text']};
            border: 1px solid {COLORS['border']};
            padding: 5px;
        }}
        QScrollBar:vertical {{
            background: #0E151C;
            width: 10px;
            margin: 0;
        }}
        QScrollBar::handle:vertical {{
            background: #3A4854;
            min-height: 22px;
            border-radius: 4px;
            margin: 1px;
        }}
        QScrollBar::handle:vertical:hover {{ background: {COLORS['accent']}; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
        QScrollBar:horizontal {{
            background: #0E151C;
            height: 10px;
            margin: 0;
        }}
        QScrollBar::handle:horizontal {{
            background: #3A4854;
            min-width: 22px;
            border-radius: 4px;
            margin: 1px;
        }}
        QScrollBar::handle:horizontal:hover {{ background: {COLORS['accent']}; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}
        """
    )


def create_app_icon(size: int = 256) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(COLORS["surface_raised"]))
    painter.drawRoundedRect(4, 4, size - 8, size - 8, size * 0.18, size * 0.18)

    grid_pen = QPen(QColor(COLORS["border"]))
    grid_pen.setWidth(max(1, size // 96))
    painter.setPen(grid_pen)
    margin = size * 0.22
    span = size - 2 * margin
    for step in range(5):
        offset = margin + span * step / 4
        painter.drawLine(int(margin), int(offset), int(size - margin), int(offset))
        painter.drawLine(int(offset), int(margin), int(offset), int(size - margin))

    wave = QPainterPath()
    for point in range(81):
        x = margin + span * point / 80
        y = size * 0.5 + math.sin(point / 80 * 4.0 * math.pi) * size * 0.12
        if point == 0:
            wave.moveTo(x, y)
        else:
            wave.lineTo(x, y)
    wave_pen = QPen(QColor(COLORS["accent"]))
    wave_pen.setWidth(max(3, size // 24))
    wave_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(wave_pen)
    painter.drawPath(wave)
    painter.end()
    return QIcon(pixmap)
