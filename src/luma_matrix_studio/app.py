from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path
from threading import Event
from typing import Any, Callable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QRectF, QRunnable, QStandardPaths, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from luma_matrix_studio.analysis import (
    MAX_FFT_SAMPLES,
    MIN_FFT_SAMPLES,
    AnalysisError,
    FFTResult,
    analyze_fft,
    extract_linecut,
)
from luma_matrix_studio.csv_io import MatrixLoadError, display_levels, load_csv_matrix
from luma_matrix_studio.self_test import run_self_test
from luma_matrix_studio.theme import COLORS, apply_theme, create_app_icon


APP_NAME = "Luma Matrix Studio"
LOGGER = logging.getLogger("luma_matrix_studio")


class WorkerSignals(QObject):
    result = Signal(int, object)
    error = Signal(int, str)
    finished = Signal(int)


class FunctionTask(QRunnable):
    def __init__(
        self,
        generation: int,
        function: Callable[[Callable[[], bool]], Any],
    ) -> None:
        super().__init__()
        self.generation = generation
        self.function = function
        self.signals = WorkerSignals()
        self._cancel_event = Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            if self._cancel_event.is_set():
                return
            value = self.function(self._cancel_event.is_set)
        except (MatrixLoadError, AnalysisError, MemoryError) as exc:
            if not self._cancel_event.is_set():
                self.signals.error.emit(self.generation, str(exc))
        except Exception as exc:  # final worker boundary
            LOGGER.exception("Unexpected worker failure")
            if not self._cancel_event.is_set():
                self.signals.error.emit(self.generation, f"处理失败：{exc}")
        else:
            if not self._cancel_event.is_set():
                self.signals.result.emit(self.generation, value)
        finally:
            self.signals.finished.emit(self.generation)


class PlotPanel(QWidget):
    def __init__(self, title: str, caption: str = "") -> None:
        super().__init__()
        self.setObjectName("PlotPanel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(7)
        title_label = QLabel(title)
        title_label.setObjectName("SectionTitle")
        layout.addWidget(title_label)
        if caption:
            caption_label = QLabel(caption)
            caption_label.setObjectName("Caption")
            caption_label.setWordWrap(True)
            layout.addWidget(caption_label)
        self.content_layout = layout


class BoundedPixelAxis(pg.AxisItem):
    """Axis that hides padding coordinates outside the loaded image."""

    def __init__(self, orientation: str) -> None:
        super().__init__(orientation=orientation)
        self.maximum: float | None = None

    def tickStrings(self, values: list[float], scale: float, spacing: float) -> list[str]:
        labels = super().tickStrings(values, scale, spacing)
        if self.maximum is None:
            return labels
        return [
            label if 0.0 <= value <= self.maximum else ""
            for value, label in zip(values, labels, strict=True)
        ]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(create_app_icon())
        self.resize(1380, 860)
        self.setMinimumSize(900, 500)
        self.setAcceptDrops(True)

        self._matrix: np.ndarray | None = None
        self._current_path: Path | None = None
        self._load_generation = 0
        self._analysis_generation = 0
        self._active_tasks: set[FunctionTask] = set()
        self._peak_items: list[Any] = []
        self._has_current_result = False
        self._result_before_load = False
        self._closing = False
        self._build_ui()
        self._build_shortcuts()
        self._set_empty_state()

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._build_header())

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)
        body_layout.addWidget(self._build_controls())
        body_layout.addWidget(self._build_workspace(), 1)
        root_layout.addWidget(body, 1)
        self.setCentralWidget(root)

    def _build_header(self) -> QWidget:
        header = QWidget()
        header.setObjectName("Header")
        header.setFixedHeight(74)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(22, 11, 22, 11)
        layout.setSpacing(14)

        brand_column = QVBoxLayout()
        brand_column.setSpacing(1)
        eyebrow = QLabel("SPATIAL SIGNAL WORKBENCH")
        eyebrow.setObjectName("Eyebrow")
        brand = QLabel("LUMA MATRIX / 灰阶频域分析台")
        brand.setObjectName("Brand")
        brand_column.addWidget(eyebrow)
        brand_column.addWidget(brand)
        layout.addLayout(brand_column)
        layout.addStretch(1)

        self.header_status = QLabel("等待数据")
        self.header_status.setObjectName("StatusWarn")
        layout.addWidget(self.header_status)
        return header

    def _build_controls(self) -> QWidget:
        rail = QWidget()
        rail.setObjectName("ControlRail")
        rail.setMinimumWidth(286)
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(20, 20, 20, 18)
        layout.setSpacing(12)

        data_title = QLabel("数据源")
        data_title.setObjectName("SectionTitle")
        layout.addWidget(data_title)
        self.open_button = QPushButton("打开 CSV…")
        self.open_button.clicked.connect(self.open_file)
        self.demo_button = QPushButton("载入合成演示")
        self.demo_button.clicked.connect(self.load_demo)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.open_button, 1)
        row.addWidget(self.demo_button, 1)
        layout.addLayout(row)

        self.file_label = QLabel("尚未选择文件\n也可将 CSV 拖入窗口")
        self.file_label.setObjectName("Meta")
        self.file_label.setWordWrap(True)
        layout.addWidget(self.file_label)
        self.matrix_info = QLabel("—")
        self.matrix_info.setObjectName("Meta")
        self.matrix_info.setWordWrap(True)
        layout.addWidget(self.matrix_info)
        layout.addWidget(self._divider())

        linecut_title = QLabel("Linecut 范围")
        linecut_title.setObjectName("SectionTitle")
        layout.addWidget(linecut_title)
        hint = QLabel("界面编号从 1 开始，起止像素均包含。")
        hint.setObjectName("Caption")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(9)
        self.orientation_combo = QComboBox()
        self.orientation_combo.addItem("纵向 · 取一列", "vertical")
        self.orientation_combo.addItem("横向 · 取一行", "horizontal")
        self.orientation_combo.currentIndexChanged.connect(self._orientation_changed)
        form.addRow("方向", self.orientation_combo)

        self.index_label = QLabel("列号")
        self.index_spin = QSpinBox()
        self.index_spin.setRange(1, 1)
        self.index_spin.valueChanged.connect(self._selection_changed)
        form.addRow(self.index_label, self.index_spin)

        self.start_label = QLabel("起点 · 从上")
        self.start_spin = QSpinBox()
        self.start_spin.setRange(1, 1)
        self.start_spin.valueChanged.connect(self._selection_changed)
        form.addRow(self.start_label, self.start_spin)

        self.end_label = QLabel("终点 · 从上")
        self.end_spin = QSpinBox()
        self.end_spin.setRange(1, 1)
        self.end_spin.valueChanged.connect(self._selection_changed)
        form.addRow(self.end_label, self.end_spin)
        layout.addLayout(form)

        self.range_status = QLabel("载入矩阵后可设置范围。")
        self.range_status.setObjectName("Caption")
        self.range_status.setWordWrap(True)
        layout.addWidget(self.range_status)
        self.analyze_button = QPushButton("分析 FFT")
        self.analyze_button.setObjectName("PrimaryButton")
        self.analyze_button.clicked.connect(self.start_analysis)
        layout.addWidget(self.analyze_button)
        self.export_button = QPushButton("导出分析图 PNG…")
        self.export_button.clicked.connect(self.export_analysis_png)
        layout.addWidget(self.export_button)

        layout.addStretch(1)
        footer = QLabel("FFT：线性去趋势 · Hann 窗 · 4× 零填充\n频率：cycles/pixel · 周期：pixels/cycle")
        footer.setObjectName("Caption")
        footer.setWordWrap(True)
        layout.addWidget(footer)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        scroll = QScrollArea()
        scroll.setObjectName("ControlRail")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(300)
        scroll.setWidget(rail)
        return scroll

    @staticmethod
    def _divider() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet(f"color: {COLORS['border']};")
        return line

    def _build_workspace(self) -> QWidget:
        workspace = QWidget()
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.image_panel = self._build_image_panel()
        self.analysis_panel = self._build_analysis_panel()
        splitter.addWidget(self.image_panel)
        splitter.addWidget(self.analysis_panel)
        splitter.setStretchFactor(0, 6)
        splitter.setStretchFactor(1, 4)
        splitter.setSizes([650, 470])
        layout.addWidget(splitter)
        return workspace

    def _configure_plot(self, plot: pg.PlotWidget) -> None:
        plot.setBackground(COLORS["surface"])
        plot.showGrid(x=True, y=True, alpha=0.16)
        for axis_name in ("left", "bottom"):
            axis = plot.getAxis(axis_name)
            axis.setPen(pg.mkPen(COLORS["border"]))
            axis.setTextPen(pg.mkPen(COLORS["muted"]))
            axis.enableAutoSIPrefix(False)

    def _build_image_panel(self) -> QWidget:
        panel = PlotPanel("灰阶复原", "第一行在顶部，第一列在左侧；青色线段为当前 linecut。")
        self.image_x_axis = BoundedPixelAxis("bottom")
        self.image_y_axis = BoundedPixelAxis("left")
        self.image_plot = pg.PlotWidget(
            axisItems={"bottom": self.image_x_axis, "left": self.image_y_axis}
        )
        self._configure_plot(self.image_plot)
        self.image_plot.showGrid(x=False, y=False)
        self.image_plot.setLabel("bottom", "列像素")
        self.image_plot.setLabel("left", "行像素")
        view_box = self.image_plot.getViewBox()
        view_box.setAspectLocked(True)
        view_box.invertY(True)
        # PyQtGraph 0.14 can leave the horizontal AxisItem at its initial 0..1
        # range when aspect-lock changes X indirectly from a Y auto-range.
        view_box.sigXRangeChanged.connect(
            lambda _view, x_range: self.image_plot.getAxis("bottom").setRange(*x_range)
        )
        self.image_item = pg.ImageItem(axisOrder="row-major")
        self.image_plot.addItem(self.image_item)
        self.selection_line = pg.PlotDataItem(
            pen=pg.mkPen(COLORS["accent"], width=2.2),
            symbol="o",
            symbolSize=7,
            symbolBrush=pg.mkBrush(COLORS["accent"]),
            symbolPen=pg.mkPen(COLORS["canvas"], width=1),
        )
        self.image_plot.addItem(self.selection_line)
        panel.content_layout.addWidget(self.image_plot, 1)
        return panel

    def _build_analysis_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("AnalysisColumn")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(8)

        signal_panel = PlotPanel("Linecut", "原始 CSV 亮度值；显示归一化不会改变这里的数据。")
        self.signal_plot = pg.PlotWidget()
        self._configure_plot(self.signal_plot)
        self.signal_plot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.signal_plot.setLabel("bottom", "像素位置")
        self.signal_plot.setLabel("left", "亮度")
        signal_panel.content_layout.addWidget(self.signal_plot, 1)

        spectrum_panel = PlotPanel("单边 FFT 频谱", "仅标注通过显著性与主瓣去重规则的频点。")
        self.spectrum_plot = pg.PlotWidget()
        self._configure_plot(self.spectrum_plot)
        self.spectrum_plot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.spectrum_plot.setLabel("bottom", "空间频率 (cycles/pixel)")
        self.spectrum_plot.setLabel("left", "幅值")
        spectrum_panel.content_layout.addWidget(self.spectrum_plot, 1)

        peak_panel = PlotPanel("显著频点")
        self.periodicity_label = QLabel("等待分析")
        self.periodicity_label.setObjectName("StatusWarn")
        peak_panel.content_layout.addWidget(self.periodicity_label)
        self.peak_table = QTableWidget(0, 5)
        self.peak_table.setHorizontalHeaderLabels(["#", "频率", "周期", "幅值", "SNR"])
        self.peak_table.verticalHeader().hide()
        self.peak_table.setAlternatingRowColors(True)
        self.peak_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.peak_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        peak_header = self.peak_table.horizontalHeader()
        peak_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for column in range(1, 5):
            peak_header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        self.peak_table.setMaximumHeight(170)
        self.peak_table.setMinimumHeight(70)
        peak_panel.content_layout.addWidget(self.peak_table)
        peak_panel.setMinimumHeight(130)

        panel_layout.addWidget(signal_panel, 3)
        panel_layout.addWidget(spectrum_panel, 4)
        panel_layout.addWidget(peak_panel, 3)
        return panel

    def _build_shortcuts(self) -> None:
        open_action = QAction(self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.open_file)
        self.addAction(open_action)

        analyze_action = QAction(self)
        analyze_action.setShortcut(QKeySequence(Qt.Key.Key_Return))
        analyze_action.triggered.connect(self.start_analysis)
        self.addAction(analyze_action)

    def _set_empty_state(self) -> None:
        for widget in (self.orientation_combo, self.index_spin, self.start_spin, self.end_spin):
            widget.setEnabled(False)
        self.analyze_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.signal_plot.clear()
        self.spectrum_plot.clear()
        self.selection_line.setData([], [])

    def _set_busy(self, busy: bool, status: str = "") -> None:
        self.progress.setVisible(busy)
        self.open_button.setEnabled(not busy)
        self.demo_button.setEnabled(not busy)
        controls_enabled = not busy and self._matrix is not None
        for widget in (self.orientation_combo, self.index_spin, self.start_spin, self.end_spin):
            widget.setEnabled(controls_enabled)
        if status:
            self.header_status.setText(status)
            self.header_status.setObjectName("StatusWarn")
            self.header_status.style().unpolish(self.header_status)
            self.header_status.style().polish(self.header_status)
        self._validate_selection()

    @Slot()
    def open_file(self) -> None:
        if self.progress.isVisible():
            return
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "打开亮度矩阵",
            str(self._current_path.parent if self._current_path else Path.home()),
            "CSV 矩阵 (*.csv *.txt);;所有文件 (*)",
        )
        if selected:
            self.load_path(Path(selected))

    def load_path(self, path: Path) -> None:
        self._load_generation += 1
        generation = self._load_generation
        self._result_before_load = self._has_current_result
        self._has_current_result = False
        self.export_button.setEnabled(False)
        self._set_busy(True, "正在读取 CSV…")
        task = FunctionTask(generation, lambda cancelled: load_csv_matrix(path, cancelled))
        task.signals.result.connect(lambda job, matrix: self._load_succeeded(job, matrix, path))
        task.signals.error.connect(self._load_failed)
        task.signals.finished.connect(lambda _: self._task_finished(task))
        self._active_tasks.add(task)
        QThreadPool.globalInstance().start(task)

    def _load_succeeded(self, generation: int, matrix: object, path: Path) -> None:
        if generation != self._load_generation:
            return
        self._install_matrix(np.asarray(matrix, dtype=np.float64), path)

    def _load_failed(self, generation: int, message: str) -> None:
        if generation != self._load_generation:
            return
        self._set_busy(False)
        self._has_current_result = self._result_before_load
        self.export_button.setEnabled(self._has_current_result)
        self.header_status.setText("载入失败")
        self.header_status.setObjectName("StatusError")
        self.header_status.style().unpolish(self.header_status)
        self.header_status.style().polish(self.header_status)
        QMessageBox.warning(self, "无法载入矩阵", message)

    @Slot()
    def load_demo(self) -> None:
        self._has_current_result = False
        self.export_button.setEnabled(False)
        rows, columns = 192, 256
        y = np.arange(rows, dtype=np.float64)[:, None]
        x = np.arange(columns, dtype=np.float64)[None, :]
        rng = np.random.default_rng(20260804)
        matrix = (
            118.0
            + 42.0 * np.sin(2.0 * np.pi * y / 24.0)
            + 18.0 * np.sin(2.0 * np.pi * y / 9.0)
            + 24.0 * np.cos(2.0 * np.pi * x / 64.0)
            + 36.0 * np.exp(-(((x - 172.0) / 34.0) ** 2 + ((y - 88.0) / 28.0) ** 2))
            + rng.normal(0.0, 3.0, size=(rows, columns))
        )
        self._install_matrix(np.clip(matrix, 0.0, 255.0), None)

    def _install_matrix(self, matrix: np.ndarray, path: Path | None) -> None:
        self._matrix = np.ascontiguousarray(matrix, dtype=np.float64)
        self._has_current_result = False
        self._current_path = path
        rows, columns = self._matrix.shape
        minimum, maximum = float(np.min(self._matrix)), float(np.max(self._matrix))
        low, high, mapped = display_levels(self._matrix)

        self.file_label.setText(path.name if path else "合成演示矩阵")
        self.file_label.setToolTip(str(path) if path else "内置确定性合成数据")
        mapping_note = " · 预览自动映射" if mapped else " · 0–255 原尺度预览"
        self.matrix_info.setText(
            f"{rows:,} 行 × {columns:,} 列 · {self._matrix.size:,} 像素\n"
            f"数值范围 {minimum:.4g} … {maximum:.4g}{mapping_note}"
        )

        longest = max(rows, columns)
        step = max(1, int(np.ceil(longest / 2048)))
        preview = self._matrix[::step, ::step]
        self.image_item.setImage(preview, autoLevels=False, levels=(low, high))
        self.image_item.setRect(QRectF(0.0, 0.0, float(columns), float(rows)))
        self.image_x_axis.maximum = float(columns)
        self.image_y_axis.maximum = float(rows)
        view_box = self.image_plot.getViewBox()
        view_box.setLimits(xMin=None, xMax=None, yMin=None, yMax=None)
        view_box.setRange(
            rect=QRectF(0.0, 0.0, float(columns), float(rows)),
            padding=0.02,
        )

        for widget in (self.orientation_combo, self.index_spin, self.start_spin, self.end_spin):
            widget.setEnabled(True)
        self._orientation_changed(reset=True)
        self.index_spin.setValue(max(1, columns // 2))
        self._set_busy(False)
        self.header_status.setText("矩阵已载入")
        self.header_status.setObjectName("StatusGood")
        self.header_status.style().unpolish(self.header_status)
        self.header_status.style().polish(self.header_status)
        self.export_button.setEnabled(False)
        self.start_analysis()

    def _orientation_changed(self, _index: int = 0, reset: bool = False) -> None:
        orientation = self.orientation_combo.currentData()
        vertical = orientation == "vertical"
        self.index_label.setText("列号 · 从左" if vertical else "行号 · 从上")
        self.start_label.setText("起点 · 从上" if vertical else "起点 · 从左")
        self.end_label.setText("终点 · 从上" if vertical else "终点 · 从左")
        if self._matrix is None:
            return
        rows, columns = self._matrix.shape
        index_limit = columns if vertical else rows
        range_limit = rows if vertical else columns
        self.index_spin.setMaximum(index_limit)
        self.start_spin.setMaximum(range_limit)
        self.end_spin.setMaximum(range_limit)
        if reset or self.end_spin.value() == 1:
            self.start_spin.setValue(1)
            self.end_spin.setValue(range_limit)
        else:
            self.start_spin.setValue(min(self.start_spin.value(), range_limit))
            self.end_spin.setValue(min(self.end_spin.value(), range_limit))
        self._selection_changed()

    def _selection_changed(self, _value: int = 0) -> None:
        self._update_selection_overlay()
        if self._matrix is not None and self._has_current_result:
            self._has_current_result = False
            self.export_button.setEnabled(False)
            self.periodicity_label.setText("参数已变化，请重新分析 FFT")
            self.periodicity_label.setObjectName("StatusWarn")
            self.periodicity_label.style().unpolish(self.periodicity_label)
            self.periodicity_label.style().polish(self.periodicity_label)
        self._validate_selection()

    def _validate_selection(self) -> bool:
        if self._matrix is None or self.progress.isVisible():
            self.analyze_button.setEnabled(False)
            return False
        start, end = self.start_spin.value(), self.end_spin.value()
        if start > end:
            self.range_status.setText("起始像素不能大于终止像素。")
            self.range_status.setStyleSheet(f"color: {COLORS['danger']};")
            self.analyze_button.setEnabled(False)
            return False
        count = end - start + 1
        if count < MIN_FFT_SAMPLES:
            self.range_status.setText(
                f"已选 {count} 个像素；FFT 至少需要 {MIN_FFT_SAMPLES} 个。"
            )
            self.range_status.setStyleSheet(f"color: {COLORS['warning']};")
            self.analyze_button.setEnabled(False)
            return False
        if count > MAX_FFT_SAMPLES:
            self.range_status.setText(
                f"已选 {count:,} 个像素；FFT 上限为 {MAX_FFT_SAMPLES:,} 个。"
            )
            self.range_status.setStyleSheet(f"color: {COLORS['warning']};")
            self.analyze_button.setEnabled(False)
            return False
        note = "（短序列，低可信度）" if count < 32 else ""
        self.range_status.setText(f"已选 {count:,} 个连续像素 {note}")
        self.range_status.setStyleSheet(f"color: {COLORS['muted']};")
        self.analyze_button.setEnabled(True)
        return True

    def _update_selection_overlay(self) -> None:
        if self._matrix is None:
            return
        orientation = self.orientation_combo.currentData()
        index = self.index_spin.value() - 0.5
        start = self.start_spin.value() - 0.5
        end = self.end_spin.value() - 0.5
        if orientation == "vertical":
            self.selection_line.setData([index, index], [start, end])
        else:
            self.selection_line.setData([start, end], [index, index])

    @Slot()
    def start_analysis(self) -> None:
        if self._matrix is None or not self._validate_selection():
            return
        self._has_current_result = False
        self.export_button.setEnabled(False)
        try:
            linecut = extract_linecut(
                self._matrix,
                self.orientation_combo.currentData(),
                self.index_spin.value(),
                self.start_spin.value(),
                self.end_spin.value(),
            ).copy()
        except AnalysisError as exc:
            self.range_status.setText(str(exc))
            return

        positions = np.arange(self.start_spin.value(), self.end_spin.value() + 1)
        self.signal_plot.clear()
        self.signal_plot.plot(positions, linecut, pen=pg.mkPen(COLORS["accent"], width=1.6))
        self.signal_plot.getViewBox().autoRange()

        self._analysis_generation += 1
        generation = self._analysis_generation
        self._set_busy(True, "正在计算 FFT…")
        task = FunctionTask(
            generation,
            lambda cancelled: None if cancelled() else analyze_fft(linecut),
        )
        task.signals.result.connect(lambda job, result: self._analysis_succeeded(job, result, linecut.size))
        task.signals.error.connect(self._analysis_failed)
        task.signals.finished.connect(lambda _: self._task_finished(task))
        self._active_tasks.add(task)
        QThreadPool.globalInstance().start(task)

    def _analysis_succeeded(self, generation: int, result: object, sample_count: int) -> None:
        if generation != self._analysis_generation:
            return
        fft_result = result if isinstance(result, FFTResult) else None
        if fft_result is None:
            self._analysis_failed(generation, "FFT 返回了无效结果。")
            return
        self._render_spectrum(fft_result)
        self._has_current_result = True
        self._set_busy(False)
        self.header_status.setText(f"已分析 {sample_count:,} 个像素")
        self.header_status.setObjectName("StatusGood")
        self.header_status.style().unpolish(self.header_status)
        self.header_status.style().polish(self.header_status)
        self.export_button.setEnabled(True)

    def _analysis_failed(self, generation: int, message: str) -> None:
        if generation != self._analysis_generation:
            return
        self._set_busy(False)
        self.header_status.setText("分析失败")
        self.header_status.setObjectName("StatusError")
        self.header_status.style().unpolish(self.header_status)
        self.header_status.style().polish(self.header_status)
        self.range_status.setText(message)
        self.range_status.setStyleSheet(f"color: {COLORS['danger']};")
        self._has_current_result = False
        self.export_button.setEnabled(False)

    def _render_spectrum(self, result: FFTResult) -> None:
        self.spectrum_plot.clear()
        self._peak_items.clear()
        self.spectrum_plot.plot(
            result.frequencies,
            result.amplitudes,
            pen=pg.mkPen(COLORS["accent"], width=1.5),
            fillLevel=0,
            fillBrush=pg.mkBrush(101, 183, 200, 28),
        )
        self.spectrum_plot.setXRange(0.0, 0.5, padding=0.01)
        self.spectrum_plot.getViewBox().enableAutoRange(axis="y", enable=True)

        if result.peaks:
            peak_x = [peak.frequency for peak in result.peaks]
            peak_y = [peak.amplitude for peak in result.peaks]
            scatter = pg.ScatterPlotItem(
                peak_x,
                peak_y,
                size=8,
                brush=pg.mkBrush(COLORS["warning"]),
                pen=pg.mkPen(COLORS["canvas"], width=1),
            )
            self.spectrum_plot.addItem(scatter)
            self._peak_items.append(scatter)
            for rank, peak in enumerate(result.peaks, start=1):
                line = pg.InfiniteLine(
                    pos=peak.frequency,
                    angle=90,
                    pen=pg.mkPen(COLORS["warning"], width=1, style=Qt.PenStyle.DashLine),
                )
                self.spectrum_plot.addItem(line)
                self._peak_items.append(line)
                label = pg.TextItem(
                    text=f"#{rank}",
                    color=COLORS["warning"],
                    anchor=(0.5, 1.2),
                )
                label.setPos(peak.frequency, peak.amplitude)
                self.spectrum_plot.addItem(label)
                self._peak_items.append(label)

        self.peak_table.setRowCount(len(result.peaks))
        for row, peak in enumerate(result.peaks):
            values = (
                str(row + 1),
                f"{peak.frequency:.5f}",
                f"{peak.period:.2f}",
                f"{peak.amplitude:.3g}",
                f"{peak.snr_db:.1f}",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.peak_table.setItem(row, column, item)

        if result.is_periodic:
            strongest = result.peaks[0]
            self.periodicity_label.setText(
                f"检测到明显周期分量 · 主周期约 {strongest.period:.3f} 像素"
            )
            self.periodicity_label.setObjectName("StatusGood")
        else:
            self.periodicity_label.setText("未检测到通过阈值的明显周期分量")
            self.periodicity_label.setObjectName("StatusWarn")
        if result.warning:
            self.periodicity_label.setText(f"{self.periodicity_label.text()} · {result.warning}")
        self.periodicity_label.style().unpolish(self.periodicity_label)
        self.periodicity_label.style().polish(self.periodicity_label)

    def _task_finished(self, task: FunctionTask) -> None:
        self._active_tasks.discard(task)
        if self._closing and not self._active_tasks:
            QTimer.singleShot(0, self.close)

    @Slot()
    def export_analysis_png(self) -> None:
        if not self.export_button.isEnabled() or not self._has_current_result:
            return
        suggested = "luma_fft_analysis.png"
        if self._current_path:
            suggested = f"{self._current_path.stem}_fft.png"
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "导出分析图",
            str((self._current_path.parent if self._current_path else Path.home()) / suggested),
            "PNG 图像 (*.png)",
        )
        if not selected:
            return
        target = Path(selected)
        if target.suffix.lower() != ".png":
            target = target.with_suffix(".png")
        if not self.analysis_panel.grab().save(str(target), "PNG"):
            QMessageBox.warning(self, "导出失败", "无法写入所选位置。")
            return
        self.header_status.setText(f"已导出 {target.name}")

    def dragEnterEvent(self, event: Any) -> None:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if len(urls) == 1 and Path(urls[0].toLocalFile()).suffix.lower() in {".csv", ".txt"}:
            event.acceptProposedAction()

    def dropEvent(self, event: Any) -> None:
        urls = event.mimeData().urls()
        if urls and not self.progress.isVisible():
            self.load_path(Path(urls[0].toLocalFile()))
            event.acceptProposedAction()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._active_tasks:
            event.accept()
            return
        self._closing = True
        self._load_generation += 1
        self._analysis_generation += 1
        self.header_status.setText("正在停止后台任务…")
        for task in tuple(self._active_tasks):
            task.cancel()
        event.ignore()


def _configure_logging() -> Path:
    data_dir = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
    data_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / "luma_matrix_studio.log"
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    return log_path


def main() -> int:
    if "--self-test" in sys.argv:
        return run_self_test()

    gui_smoke_test = "--gui-smoke-test" in sys.argv
    qt_arguments = [argument for argument in sys.argv if argument != "--gui-smoke-test"]
    pg.setConfigOptions(antialias=True, imageAxisOrder="row-major")
    app = QApplication(qt_arguments)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("LumaTools")
    app.setApplicationVersion("0.1.0")
    app.setWindowIcon(create_app_icon())
    apply_theme(app)
    log_path = _configure_logging()

    def exception_hook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
        LOGGER.critical("Unhandled UI exception", exc_info=(exc_type, exc_value, exc_tb))
        message = "".join(traceback.format_exception_only(exc_type, exc_value)).strip()
        QMessageBox.critical(
            None,
            "应用遇到错误",
            f"发生了未预期错误，但日志已保存。\n\n{message}\n\n日志：{log_path}",
        )

    sys.excepthook = exception_hook
    window = MainWindow()
    window.show()
    if gui_smoke_test:
        window.load_demo()
        attempts = 0

        def finish_smoke_test() -> None:
            nonlocal attempts
            attempts += 1
            if not window.progress.isVisible() and window.export_button.isEnabled():
                print("LumaMatrixStudio GUI smoke-test: OK")
                app.exit(0)
                return
            if attempts >= 100:
                LOGGER.error("GUI smoke-test timed out")
                app.exit(2)
                return
            QTimer.singleShot(50, finish_smoke_test)

        QTimer.singleShot(50, finish_smoke_test)
    return app.exec()
