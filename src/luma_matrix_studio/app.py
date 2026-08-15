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
    QGraphicsRectItem,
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
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from luma_matrix_studio.analysis import (
    MAX_2D_ROI_CELLS,
    MAX_LOCAL_TILES,
    MIN_2D_SIDE,
    MAX_FFT_SAMPLES,
    MIN_FFT_SAMPLES,
    AnalysisError,
    Autocorrelation2DResult,
    FFTResult,
    FFT2DResult,
    LocalTextureResult,
    analyze_autocorrelation2d,
    analyze_fft,
    analyze_fft2d,
    analyze_local_texture,
    extract_linecut,
    extract_roi,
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
        except MemoryError:
            if not self._cancel_event.is_set():
                self.signals.error.emit(
                    self.generation,
                    "可用内存不足，分析已安全停止；请缩小 ROI 或增大局部纹理步长。",
                )
        except (MatrixLoadError, AnalysisError) as exc:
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
        if self.maximum is None:
            return super().tickStrings(values, scale, spacing)
        return [
            str(int(np.floor(value)) + 1) if 0.0 <= value < self.maximum else ""
            for value in values
        ]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(create_app_icon())
        self.resize(1380, 860)
        self.setMinimumSize(1100, 650)
        self.setAcceptDrops(True)

        self._matrix: np.ndarray | None = None
        self._current_path: Path | None = None
        self._load_generation = 0
        self._analysis_generation = 0
        self._active_tasks: set[FunctionTask] = set()
        self._peak_items: list[Any] = []
        self._analysis_controls: list[QWidget] = []
        self._roi_syncing = False
        self._last_local_result: LocalTextureResult | None = None
        self._result_mode: str | None = None
        self._result_roi: tuple[int, int, int, int] | None = None
        self._has_current_result = False
        self._result_before_load = False
        self._closing = False
        self._busy = False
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
        self.header_status.setContentsMargins(0, 0, 4, 0)
        self.header_status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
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

        mode_title = QLabel("分析模式")
        mode_title.setObjectName("SectionTitle")
        layout.addWidget(mode_title)
        self.analysis_mode_combo = QComboBox()
        self.analysis_mode_combo.addItem("Linecut · 一维 FFT", "linecut")
        self.analysis_mode_combo.addItem("2D FFT · 频率与方向", "fft2d")
        self.analysis_mode_combo.addItem("2D 自相关 · 重复位移", "autocorrelation")
        self.analysis_mode_combo.addItem("Local texture · 局部分布", "local_texture")
        self.analysis_mode_combo.currentIndexChanged.connect(self._mode_changed)
        layout.addWidget(self.analysis_mode_combo)
        layout.addWidget(self._divider())

        self.control_stack = QStackedWidget()
        linecut_page = QWidget()
        linecut_layout = QVBoxLayout(linecut_page)
        linecut_layout.setContentsMargins(0, 0, 0, 0)
        linecut_layout.setSpacing(10)
        linecut_title = QLabel("Linecut 范围")
        linecut_title.setObjectName("SectionTitle")
        linecut_layout.addWidget(linecut_title)
        hint = QLabel("界面编号从 1 开始，起止像素均包含。")
        hint.setObjectName("Caption")
        hint.setWordWrap(True)
        linecut_layout.addWidget(hint)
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
        linecut_layout.addLayout(form)
        self.range_status = QLabel("载入矩阵后可设置范围。")
        self.range_status.setObjectName("Caption")
        self.range_status.setWordWrap(True)
        linecut_layout.addWidget(self.range_status)
        self.control_stack.addWidget(linecut_page)

        roi_page = QWidget()
        roi_layout = QVBoxLayout(roi_page)
        roi_layout.setContentsMargins(0, 0, 0, 0)
        roi_layout.setSpacing(10)
        roi_title_row = QHBoxLayout()
        roi_title = QLabel("矩形 ROI")
        roi_title.setObjectName("SectionTitle")
        self.full_roi_button = QPushButton("全图")
        self.full_roi_button.clicked.connect(self._set_full_roi)
        roi_title_row.addWidget(roi_title)
        roi_title_row.addStretch(1)
        roi_title_row.addWidget(self.full_roi_button)
        roi_layout.addLayout(roi_title_row)
        roi_hint = QLabel("列/行均为 1-based、两端包含；也可拖动图中的琥珀色框。")
        roi_hint.setObjectName("Caption")
        roi_hint.setWordWrap(True)
        roi_layout.addWidget(roi_hint)
        roi_form = QFormLayout()
        roi_form.setContentsMargins(0, 0, 0, 0)
        roi_form.setHorizontalSpacing(10)
        roi_form.setVerticalSpacing(8)
        self.roi_left_spin = QSpinBox()
        self.roi_right_spin = QSpinBox()
        self.roi_top_spin = QSpinBox()
        self.roi_bottom_spin = QSpinBox()
        for spin in (self.roi_left_spin, self.roi_right_spin, self.roi_top_spin, self.roi_bottom_spin):
            spin.setRange(1, 1)
            spin.valueChanged.connect(self._roi_spin_changed)
        roi_form.addRow("左列", self.roi_left_spin)
        roi_form.addRow("右列", self.roi_right_spin)
        roi_form.addRow("上行", self.roi_top_spin)
        roi_form.addRow("下行", self.roi_bottom_spin)
        roi_layout.addLayout(roi_form)
        self.local_options = QWidget()
        local_form = QFormLayout(self.local_options)
        local_form.setContentsMargins(0, 0, 0, 0)
        local_form.setHorizontalSpacing(10)
        local_form.setVerticalSpacing(8)
        self.local_window_combo = QComboBox()
        for size in (32, 64, 128, 256):
            self.local_window_combo.addItem(f"{size} × {size}", size)
        self.local_window_combo.setCurrentIndex(2)
        self.local_window_combo.currentIndexChanged.connect(self._selection_changed)
        self.local_step_spin = QSpinBox()
        self.local_step_spin.setRange(1, 4096)
        self.local_step_spin.setValue(64)
        self.local_step_spin.valueChanged.connect(self._selection_changed)
        local_form.addRow("窗口", self.local_window_combo)
        local_form.addRow("步长", self.local_step_spin)
        roi_layout.addWidget(self.local_options)
        self.roi_status = QLabel("载入矩阵后可设置 ROI。")
        self.roi_status.setObjectName("Caption")
        self.roi_status.setWordWrap(True)
        roi_layout.addWidget(self.roi_status)
        self.control_stack.addWidget(roi_page)
        layout.addWidget(self.control_stack)

        self.analyze_button = QPushButton("分析 FFT")
        self.analyze_button.setObjectName("PrimaryButton")
        self.analyze_button.clicked.connect(self.start_analysis)
        layout.addWidget(self.analyze_button)
        self.cancel_button = QPushButton("取消当前任务")
        self.cancel_button.clicked.connect(self.cancel_analysis)
        self.cancel_button.hide()
        layout.addWidget(self.cancel_button)
        self.export_button = QPushButton("导出分析图 PNG…")
        self.export_button.clicked.connect(self.export_analysis_png)
        layout.addWidget(self.export_button)

        layout.addStretch(1)
        self.method_footer = QLabel("FFT：线性去趋势 · Hann 窗 · 4× 零填充\n频率：cycles/pixel · 周期：pixels/cycle")
        self.method_footer.setObjectName("Caption")
        self.method_footer.setWordWrap(True)
        layout.addWidget(self.method_footer)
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
        self._analysis_controls = [
            self.analysis_mode_combo,
            self.orientation_combo,
            self.index_spin,
            self.start_spin,
            self.end_spin,
            self.full_roi_button,
            self.roi_left_spin,
            self.roi_right_spin,
            self.roi_top_spin,
            self.roi_bottom_spin,
            self.local_window_combo,
            self.local_step_spin,
        ]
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
        panel = PlotPanel("灰阶复原", "第一行在顶部，第一列在左侧；青色线为 linecut，琥珀色框为二维 ROI。")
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
        self.roi_item = pg.RectROI(
            [0.0, 0.0],
            [1.0, 1.0],
            pen=pg.mkPen(COLORS["warning"], width=2.0),
            movable=True,
            rotatable=False,
            resizable=True,
            sideScalers=True,
            translateSnap=True,
            scaleSnap=True,
            snapSize=1.0,
        )
        self.roi_item.setZValue(20)
        self.roi_item.sigRegionChanged.connect(self._roi_dragging)
        self.roi_item.sigRegionChangeFinished.connect(self._roi_drag_finished)
        self.roi_item.hide()
        self.roi_fill_item = QGraphicsRectItem(QRectF(0.0, 0.0, 1.0, 1.0))
        self.roi_fill_item.setPen(pg.mkPen(None))
        self.roi_fill_item.setBrush(pg.mkBrush(226, 184, 107, 30))
        self.roi_fill_item.setZValue(19)
        self.roi_fill_item.hide()
        self.image_plot.addItem(self.roi_fill_item)
        self.image_plot.addItem(self.roi_item)
        panel.content_layout.addWidget(self.image_plot, 1)
        return panel

    def _build_analysis_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("AnalysisColumn")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(0)
        self.result_stack = QStackedWidget()

        linecut_results = QWidget()
        linecut_layout = QVBoxLayout(linecut_results)
        linecut_layout.setContentsMargins(0, 0, 0, 0)
        linecut_layout.setSpacing(8)
        signal_panel = PlotPanel("Linecut", "原始 CSV 亮度值；显示归一化不会改变这里的数据。")
        self.signal_plot = pg.PlotWidget()
        self._configure_plot(self.signal_plot)
        self.signal_plot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.signal_plot.setLabel("bottom", "像素位置")
        self.signal_plot.setLabel("left", "亮度")
        signal_panel.content_layout.addWidget(self.signal_plot, 1)

        spectrum_panel = PlotPanel(
            "单边 FFT 频谱",
            "琥珀色为严格确认峰；青色空心菱形为人眼可见候选峰。",
        )
        self.spectrum_plot = pg.PlotWidget()
        self._configure_plot(self.spectrum_plot)
        self.spectrum_plot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.spectrum_plot.setLabel("bottom", "空间频率 (cycles/pixel)")
        self.spectrum_plot.setLabel("left", "幅值")
        spectrum_panel.content_layout.addWidget(self.spectrum_plot, 1)

        peak_panel = PlotPanel("显著频点")
        self.periodicity_label = QLabel("等待分析")
        self.periodicity_label.setObjectName("StatusWarn")
        self.periodicity_label.setWordWrap(True)
        self.periodicity_label.setMinimumHeight(34)
        peak_panel.content_layout.addWidget(self.periodicity_label)
        self.peak_table = QTableWidget(0, 5)
        self.peak_table.setHorizontalHeaderLabels(["#", "频率", "周期", "幅值", "局部 SNR"])
        self.peak_table.setToolTip("# 表示严格确认峰；C 表示仅通过局部显著性规则的可见候选峰。")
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

        linecut_layout.addWidget(signal_panel, 3)
        linecut_layout.addWidget(spectrum_panel, 4)
        linecut_layout.addWidget(peak_panel, 3)
        self.result_stack.addWidget(linecut_results)

        two_d_results = QWidget()
        two_d_layout = QVBoxLayout(two_d_results)
        two_d_layout.setContentsMargins(0, 0, 0, 0)
        two_d_layout.setSpacing(8)
        map_panel = PlotPanel("二维结果", "坐标约定：列向右为 +x，行向下为 +y；方向角从图像右方顺时针。")
        map_header = QHBoxLayout()
        self.two_d_summary = QLabel("等待分析")
        self.two_d_summary.setObjectName("StatusWarn")
        self.two_d_summary.setWordWrap(True)
        self.local_layer_combo = QComboBox()
        self.local_layer_combo.addItem("主周期", "period")
        self.local_layer_combo.addItem("条纹方向", "angle")
        self.local_layer_combo.addItem("置信度", "confidence")
        self.local_layer_combo.currentIndexChanged.connect(self._render_local_layer)
        self.local_layer_combo.hide()
        map_header.addWidget(self.two_d_summary, 1)
        map_header.addWidget(self.local_layer_combo)
        map_panel.content_layout.addLayout(map_header)
        self.two_d_plot = pg.PlotWidget()
        self._configure_plot(self.two_d_plot)
        self.two_d_plot.showGrid(x=False, y=False)
        self.two_d_plot.getViewBox().setAspectLocked(True)
        self.two_d_plot.getViewBox().invertY(True)
        self.two_d_image = pg.ImageItem(axisOrder="row-major")
        self.two_d_plot.addItem(self.two_d_image)
        map_panel.content_layout.addWidget(self.two_d_plot, 1)
        self.two_d_range_label = QLabel("—")
        self.two_d_range_label.setObjectName("Caption")
        map_panel.content_layout.addWidget(self.two_d_range_label)

        result_panel = PlotPanel("主要特征")
        self.two_d_table = QTableWidget(0, 6)
        self.two_d_table.verticalHeader().hide()
        self.two_d_table.setAlternatingRowColors(True)
        self.two_d_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.two_d_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.two_d_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.two_d_table.setMinimumHeight(120)
        self.two_d_table.setMaximumHeight(220)
        result_panel.content_layout.addWidget(self.two_d_table)
        two_d_layout.addWidget(map_panel, 7)
        two_d_layout.addWidget(result_panel, 3)
        self.result_stack.addWidget(two_d_results)
        panel_layout.addWidget(self.result_stack)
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
        for widget in self._analysis_controls:
            widget.setEnabled(False)
        self.analyze_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.signal_plot.clear()
        self.spectrum_plot.clear()
        self.selection_line.setData([], [])
        self.roi_item.hide()
        self.roi_item.setEnabled(False)
        self.roi_fill_item.hide()

    def _set_busy(self, busy: bool, status: str = "") -> None:
        self._busy = busy
        self.progress.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)
        self.open_button.setEnabled(not busy)
        self.demo_button.setEnabled(not busy)
        controls_enabled = not busy and self._matrix is not None
        for widget in self._analysis_controls:
            widget.setEnabled(controls_enabled)
        roi_enabled = controls_enabled and self.analysis_mode_combo.currentData() != "linecut"
        self.roi_item.setEnabled(roi_enabled)
        if status:
            self.header_status.setText(status)
            self.header_status.setObjectName("StatusWarn")
            self.header_status.style().unpolish(self.header_status)
            self.header_status.style().polish(self.header_status)
        self._validate_selection()

    @Slot()
    def open_file(self) -> None:
        if self._busy:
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

        for widget in self._analysis_controls:
            widget.setEnabled(True)
        self._orientation_changed(reset=True)
        self.index_spin.setValue(max(1, columns // 2))
        self._roi_syncing = True
        for spin in (self.roi_left_spin, self.roi_right_spin):
            spin.setMaximum(columns)
        for spin in (self.roi_top_spin, self.roi_bottom_spin):
            spin.setMaximum(rows)
        self.roi_left_spin.setValue(1)
        self.roi_right_spin.setValue(columns)
        self.roi_top_spin.setValue(1)
        self.roi_bottom_spin.setValue(rows)
        self.roi_item.maxBounds = QRectF(0.0, 0.0, float(columns), float(rows))
        self.roi_item.setPos((0.0, 0.0), update=False)
        self.roi_item.setSize((float(columns), float(rows)), update=False)
        self.roi_fill_item.setRect(QRectF(0.0, 0.0, float(columns), float(rows)))
        self._roi_syncing = False
        self._mode_changed()
        self._set_busy(False)
        self.header_status.setText("矩阵已载入")
        self.header_status.setObjectName("StatusGood")
        self.header_status.style().unpolish(self.header_status)
        self.header_status.style().polish(self.header_status)
        self.export_button.setEnabled(False)
        if self.analysis_mode_combo.currentData() == "linecut":
            self.start_analysis()

    def _mode_changed(self, _index: int = 0) -> None:
        mode = self.analysis_mode_combo.currentData()
        is_linecut = mode == "linecut"
        self.control_stack.setCurrentIndex(0 if is_linecut else 1)
        self.result_stack.setCurrentIndex(0 if is_linecut else 1)
        self.selection_line.setVisible(is_linecut and self._matrix is not None)
        self.roi_item.setVisible(not is_linecut and self._matrix is not None)
        self.roi_item.setEnabled(not is_linecut and self._matrix is not None and not self._busy)
        self.roi_fill_item.setVisible(not is_linecut and self._matrix is not None)
        self.local_options.setVisible(mode == "local_texture")
        self.local_layer_combo.setVisible(mode == "local_texture" and self._last_local_result is not None)
        labels = {
            "linecut": "分析一维 FFT",
            "fft2d": "分析 2D FFT",
            "autocorrelation": "分析二维自相关",
            "local_texture": "分析局部纹理",
        }
        self.analyze_button.setText(labels.get(mode, "开始分析"))
        footers = {
            "linecut": "FFT：线性去趋势 · Hann 窗 · 4× 零填充\n频率：cycles/pixel · 周期：pixels/cycle",
            "fft2d": "2D FFT：平面去趋势 · 2D Hann 窗\nfx=列方向，fy=行方向 · 角度从右方顺时针",
            "autocorrelation": "归一化循环自相关 · (Δ列, Δ行)\n行正方向向下；适合检查重复位移",
            "local_texture": "重叠窗口 2D FFT · 无可靠峰区域透明\n输出主周期、条纹方向与置信度",
        }
        self.method_footer.setText(footers.get(mode, ""))
        self._invalidate_result("分析模式已变化，请重新分析。")
        self._update_selection_overlay()
        self._validate_selection()

    def _invalidate_result(self, message: str) -> None:
        if self._has_current_result:
            self._has_current_result = False
            self.export_button.setEnabled(False)
        mode = self.analysis_mode_combo.currentData()
        target = self.periodicity_label if mode == "linecut" else self.two_d_summary
        target.setText(message)
        target.setObjectName("StatusWarn")
        target.style().unpolish(target)
        target.style().polish(target)

    @Slot()
    def _set_full_roi(self) -> None:
        if self._matrix is None:
            return
        rows, columns = self._matrix.shape
        self._roi_syncing = True
        self.roi_left_spin.setValue(1)
        self.roi_right_spin.setValue(columns)
        self.roi_top_spin.setValue(1)
        self.roi_bottom_spin.setValue(rows)
        self.roi_item.setPos((0.0, 0.0), update=False)
        self.roi_item.setSize((float(columns), float(rows)), update=True)
        self.roi_fill_item.setRect(QRectF(0.0, 0.0, float(columns), float(rows)))
        self._roi_syncing = False
        self._selection_changed()

    def _roi_spin_changed(self, _value: int = 0) -> None:
        if self._roi_syncing or self._matrix is None:
            return
        left, right = self.roi_left_spin.value(), self.roi_right_spin.value()
        top, bottom = self.roi_top_spin.value(), self.roi_bottom_spin.value()
        if left <= right and top <= bottom:
            self._roi_syncing = True
            self.roi_item.setPos((float(left - 1), float(top - 1)), update=False)
            self.roi_item.setSize((float(right - left + 1), float(bottom - top + 1)), update=True)
            self.roi_fill_item.setRect(
                QRectF(float(left - 1), float(top - 1), float(right - left + 1), float(bottom - top + 1))
            )
            self._roi_syncing = False
        self._selection_changed()

    def _roi_dragging(self) -> None:
        if self._busy or self._roi_syncing or self._matrix is None:
            return
        pos, size = self.roi_item.pos(), self.roi_item.size()
        self.roi_fill_item.setRect(QRectF(pos.x(), pos.y(), size.x(), size.y()))
        width, height = max(1, round(size.x())), max(1, round(size.y()))
        self.roi_status.setText(
            f"拖动中 · 左上约 ({round(pos.x()) + 1}, {round(pos.y()) + 1}) · {width} × {height}"
        )

    def _roi_drag_finished(self) -> None:
        if self._busy or self._roi_syncing or self._matrix is None:
            return
        rows, columns = self._matrix.shape
        pos, size = self.roi_item.pos(), self.roi_item.size()
        left = int(np.clip(round(pos.x()) + 1, 1, columns))
        top = int(np.clip(round(pos.y()) + 1, 1, rows))
        width = max(1, round(size.x()))
        height = max(1, round(size.y()))
        right = min(columns, left + width - 1)
        bottom = min(rows, top + height - 1)
        left = max(1, right - width + 1)
        top = max(1, bottom - height + 1)
        self._roi_syncing = True
        self.roi_left_spin.setValue(left)
        self.roi_right_spin.setValue(right)
        self.roi_top_spin.setValue(top)
        self.roi_bottom_spin.setValue(bottom)
        self.roi_item.setPos((float(left - 1), float(top - 1)), update=False)
        self.roi_item.setSize((float(right - left + 1), float(bottom - top + 1)), update=True)
        self.roi_fill_item.setRect(
            QRectF(float(left - 1), float(top - 1), float(right - left + 1), float(bottom - top + 1))
        )
        self._roi_syncing = False
        self._selection_changed()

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
        if self._matrix is not None:
            self._invalidate_result("参数已变化，请重新分析。")
        self._validate_selection()

    def _validate_selection(self) -> bool:
        if self._matrix is None or self._busy:
            self.analyze_button.setEnabled(False)
            return False
        mode = self.analysis_mode_combo.currentData()
        if mode != "linecut":
            left, right = self.roi_left_spin.value(), self.roi_right_spin.value()
            top, bottom = self.roi_top_spin.value(), self.roi_bottom_spin.value()
            if left > right or top > bottom:
                self.roi_status.setText("ROI 的左边界不能大于右边界，上边界不能大于下边界。")
                self.roi_status.setStyleSheet(f"color: {COLORS['danger']};")
                self.analyze_button.setEnabled(False)
                return False
            width, height = right - left + 1, bottom - top + 1
            cells = width * height
            if width < MIN_2D_SIDE or height < MIN_2D_SIDE:
                self.roi_status.setText(f"当前 {width} × {height}；宽和高都至少需要 {MIN_2D_SIDE}。")
                self.roi_status.setStyleSheet(f"color: {COLORS['warning']};")
                self.analyze_button.setEnabled(False)
                return False
            if cells > MAX_2D_ROI_CELLS:
                estimate_mib = cells * 32 / (1024**2)
                self.roi_status.setText(
                    f"当前 {cells:,} 像素，超过 {MAX_2D_ROI_CELLS:,} 上限（估算峰值约 {estimate_mib:.0f} MiB）。"
                )
                self.roi_status.setStyleSheet(f"color: {COLORS['warning']};")
                self.analyze_button.setEnabled(False)
                return False
            if mode == "local_texture":
                window = int(self.local_window_combo.currentData())
                step = self.local_step_spin.value()
                if window > min(width, height):
                    self.roi_status.setText(f"局部窗口 {window} 不能大于 ROI 的宽或高。")
                    self.roi_status.setStyleSheet(f"color: {COLORS['warning']};")
                    self.analyze_button.setEnabled(False)
                    return False
                x_tiles = int(np.ceil(max(0, width - window) / step)) + 1
                y_tiles = int(np.ceil(max(0, height - window) / step)) + 1
                if x_tiles * y_tiles > MAX_LOCAL_TILES:
                    self.roi_status.setText(
                        f"将生成 {x_tiles * y_tiles:,} 个局部窗口，超过 {MAX_LOCAL_TILES:,} 上限；请增大步长。"
                    )
                    self.roi_status.setStyleSheet(f"color: {COLORS['warning']};")
                    self.analyze_button.setEnabled(False)
                    return False
            rows, columns = self._matrix.shape
            border_note = (
                " · 当前包含图像边缘，请按需内缩"
                if left == 1 or top == 1 or right == columns or bottom == rows
                else ""
            )
            self.roi_status.setText(f"{width:,} × {height:,} = {cells:,} 像素{border_note}")
            self.roi_status.setStyleSheet(f"color: {COLORS['muted']};")
            self.analyze_button.setEnabled(True)
            return True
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
        if self.analysis_mode_combo.currentData() != "linecut":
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
        mode = self.analysis_mode_combo.currentData()
        context: dict[str, Any] = {"mode": mode}
        try:
            if mode == "linecut":
                linecut = extract_linecut(
                    self._matrix,
                    self.orientation_combo.currentData(),
                    self.index_spin.value(),
                    self.start_spin.value(),
                    self.end_spin.value(),
                ).copy()
                positions = np.arange(self.start_spin.value(), self.end_spin.value() + 1)
                self.signal_plot.clear()
                self.signal_plot.plot(positions, linecut, pen=pg.mkPen(COLORS["accent"], width=1.6))
                self.signal_plot.getViewBox().autoRange()
                function = lambda cancelled: analyze_fft(linecut, cancelled=cancelled)
                status = "正在计算一维 FFT…"
                context["sample_count"] = linecut.size
            else:
                left, right = self.roi_left_spin.value(), self.roi_right_spin.value()
                top, bottom = self.roi_top_spin.value(), self.roi_bottom_spin.value()
                roi = extract_roi(self._matrix, left, top, right, bottom)
                context["roi"] = (left, top, right, bottom)
                context["sample_count"] = roi.size
                if mode == "fft2d":
                    function = lambda cancelled: analyze_fft2d(roi, cancelled=cancelled)
                    status = "正在计算二维 FFT…"
                elif mode == "autocorrelation":
                    function = lambda cancelled: analyze_autocorrelation2d(roi, cancelled=cancelled)
                    status = "正在计算二维自相关…"
                else:
                    window = int(self.local_window_combo.currentData())
                    step = self.local_step_spin.value()
                    function = lambda cancelled: analyze_local_texture(
                        roi, window_size=window, step=step, cancelled=cancelled
                    )
                    status = "正在扫描局部纹理…"
        except AnalysisError as exc:
            target = self.range_status if mode == "linecut" else self.roi_status
            target.setText(str(exc))
            return
        self._analysis_generation += 1
        generation = self._analysis_generation
        self._set_busy(True, status)
        task = FunctionTask(generation, function)
        task.signals.result.connect(lambda job, result: self._analysis_succeeded(job, result, context))
        task.signals.error.connect(self._analysis_failed)
        task.signals.finished.connect(lambda _: self._task_finished(task))
        self._active_tasks.add(task)
        QThreadPool.globalInstance().start(task)

    def _analysis_succeeded(self, generation: int, result: object, context: dict[str, Any]) -> None:
        if generation != self._analysis_generation:
            return
        mode = context["mode"]
        if mode == "linecut" and isinstance(result, FFTResult):
            self._render_spectrum(result)
        elif mode == "fft2d" and isinstance(result, FFT2DResult):
            self._render_fft2d(result, context["roi"])
        elif mode == "autocorrelation" and isinstance(result, Autocorrelation2DResult):
            self._render_autocorrelation(result, context["roi"])
        elif mode == "local_texture" and isinstance(result, LocalTextureResult):
            self._render_local_texture(result, context["roi"])
        else:
            self._analysis_failed(generation, "分析返回了无效结果。")
            return
        self._has_current_result = True
        self._result_mode = mode
        self._result_roi = context.get("roi")
        self._set_busy(False)
        self.header_status.setText(f"已分析 {context['sample_count']:,} 个像素")
        self.header_status.setObjectName("StatusGood")
        self.header_status.style().unpolish(self.header_status)
        self.header_status.style().polish(self.header_status)
        self.export_button.setEnabled(True)

    @Slot()
    def cancel_analysis(self) -> None:
        if not self._active_tasks:
            return
        self._analysis_generation += 1
        self._load_generation += 1
        self.header_status.setText("正在停止后台任务…")
        self.cancel_button.setEnabled(False)
        for task in tuple(self._active_tasks):
            task.cancel()

    def _analysis_failed(self, generation: int, message: str) -> None:
        if generation != self._analysis_generation:
            return
        self._set_busy(False)
        self.header_status.setText("分析失败")
        self.header_status.setObjectName("StatusError")
        self.header_status.style().unpolish(self.header_status)
        self.header_status.style().polish(self.header_status)
        target = self.range_status if self.analysis_mode_combo.currentData() == "linecut" else self.roi_status
        target.setText(message)
        target.setStyleSheet(f"color: {COLORS['danger']};")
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

        if result.candidates:
            candidate_x = [peak.frequency for peak in result.candidates]
            candidate_y = [peak.amplitude for peak in result.candidates]
            scatter = pg.ScatterPlotItem(
                candidate_x,
                candidate_y,
                symbol="d",
                size=10,
                brush=pg.mkBrush(0, 0, 0, 0),
                pen=pg.mkPen(COLORS["accent"], width=1.8),
            )
            self.spectrum_plot.addItem(scatter)
            self._peak_items.append(scatter)
            for rank, peak in enumerate(result.candidates, start=1):
                line = pg.InfiniteLine(
                    pos=peak.frequency,
                    angle=90,
                    pen=pg.mkPen(COLORS["accent"], width=1, style=Qt.PenStyle.DotLine),
                )
                self.spectrum_plot.addItem(line)
                self._peak_items.append(line)
                label = pg.TextItem(
                    text=f"C{rank}",
                    color=COLORS["accent"],
                    anchor=(0.5, 1.2),
                )
                label.setPos(peak.frequency, peak.amplitude)
                self.spectrum_plot.addItem(label)
                self._peak_items.append(label)

        rows = [
            *((f"#{rank}", peak) for rank, peak in enumerate(result.peaks, start=1)),
            *((f"C{rank}", peak) for rank, peak in enumerate(result.candidates, start=1)),
        ]
        self.peak_table.setRowCount(len(rows))
        for row, (label, peak) in enumerate(rows):
            values = (
                label,
                f"{peak.frequency:.5f}",
                f"{peak.period:.2f}",
                f"{peak.amplitude:.3g}",
                f"{peak.local_snr_db:.1f}",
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
        elif result.candidates:
            strongest = result.candidates[0]
            self.periodicity_label.setText(
                f"发现 {len(result.candidates)} 个可见候选峰 · 最强候选周期约 "
                f"{strongest.period:.3f} 像素 · 尚未达到严格周期门槛"
            )
            self.periodicity_label.setObjectName("StatusWarn")
        else:
            self.periodicity_label.setText("未检测到通过阈值的明显周期分量")
            self.periodicity_label.setObjectName("StatusWarn")
        if result.warning:
            self.periodicity_label.setText(f"{self.periodicity_label.text()} · {result.warning}")
        self.periodicity_label.style().unpolish(self.periodicity_label)
        self.periodicity_label.style().polish(self.periodicity_label)

    @staticmethod
    def _axis_rect(x_axis: np.ndarray, y_axis: np.ndarray) -> QRectF:
        x_step = float(abs(x_axis[1] - x_axis[0])) if x_axis.size > 1 else 1.0
        y_step = float(abs(y_axis[1] - y_axis[0])) if y_axis.size > 1 else 1.0
        return QRectF(
            float(x_axis[0]) - x_step / 2.0,
            float(y_axis[0]) - y_step / 2.0,
            float(x_axis[-1] - x_axis[0]) + x_step,
            float(y_axis[-1] - y_axis[0]) + y_step,
        )

    def _show_two_d_image(
        self,
        values: np.ndarray,
        x_axis: np.ndarray,
        y_axis: np.ndarray,
        *,
        x_label: str,
        y_label: str,
        palette: str = "thermal",
        levels: tuple[float, float] | None = None,
    ) -> None:
        self.two_d_plot.clear()
        self._peak_items.clear()
        self.two_d_image = pg.ImageItem(axisOrder="row-major")
        finite = values[np.isfinite(values)]
        if levels is None:
            if finite.size:
                low, high = float(np.min(finite)), float(np.max(finite))
                if low == high:
                    high = low + 1.0
                levels = (low, high)
            else:
                levels = (0.0, 1.0)
        colors = {
            "thermal": [(15, 24, 31), (31, 72, 89), (101, 183, 200), (226, 184, 107)],
            "angle": [(101, 183, 200), (226, 184, 107), (122, 161, 120), (101, 183, 200)],
        }[palette]
        color_map = pg.ColorMap(np.linspace(0.0, 1.0, len(colors)), colors)
        self.two_d_image.setLookupTable(color_map.getLookupTable(0.0, 1.0, 256))
        self.two_d_image.setImage(values, autoLevels=False, levels=levels)
        self.two_d_image.setRect(self._axis_rect(x_axis, y_axis))
        self.two_d_plot.addItem(self.two_d_image)
        self.two_d_plot.setLabel("bottom", x_label)
        self.two_d_plot.setLabel("left", y_label)
        self.two_d_plot.getViewBox().autoRange()
        self.two_d_range_label.setText(f"显示范围 {levels[0]:.4g} … {levels[1]:.4g}")

    def _set_two_d_summary(self, text: str, good: bool) -> None:
        self.two_d_summary.setText(text)
        self.two_d_summary.setObjectName("StatusGood" if good else "StatusWarn")
        self.two_d_summary.style().unpolish(self.two_d_summary)
        self.two_d_summary.style().polish(self.two_d_summary)

    def _render_fft2d(self, result: FFT2DResult, roi: tuple[int, int, int, int]) -> None:
        left, top, right, bottom = roi
        self._last_local_result = None
        self.local_layer_combo.hide()
        self._show_two_d_image(
            result.spectrum_db,
            result.fx,
            result.fy,
            x_label="fx · 列方向 (cycles/pixel)",
            y_label="fy · 行方向向下 (cycles/pixel)",
        )
        self.two_d_range_label.setText(f"对数功率谱 (dB) · {self.two_d_range_label.text()}")
        if result.peaks:
            scatter = pg.ScatterPlotItem(
                [peak.fx for peak in result.peaks],
                [peak.fy for peak in result.peaks],
                size=9,
                brush=pg.mkBrush(COLORS["warning"]),
                pen=pg.mkPen(COLORS["canvas"], width=1),
            )
            self.two_d_plot.addItem(scatter)
            self._peak_items.append(scatter)
            for rank, peak in enumerate(result.peaks, start=1):
                label = pg.TextItem(f"#{rank}", color=COLORS["warning"], anchor=(0.5, 1.3))
                label.setPos(peak.fx, peak.fy)
                self.two_d_plot.addItem(label)
                self._peak_items.append(label)
        self.two_d_table.setColumnCount(6)
        self.two_d_table.setHorizontalHeaderLabels(["#", "fx", "fy", "周期 px", "条纹方向 °", "SNR dB"])
        self.two_d_table.setRowCount(len(result.peaks))
        for row, peak in enumerate(result.peaks):
            values = (
                str(row + 1),
                f"{peak.fx:.5f}",
                f"{peak.fy:.5f}",
                f"{peak.period:.2f}",
                f"{peak.stripe_angle_deg:.1f}",
                f"{peak.snr_db:.1f}",
            )
            for column, value in enumerate(values):
                self.two_d_table.setItem(row, column, QTableWidgetItem(value))
        roi_text = f"ROI [行 {top}–{bottom}, 列 {left}–{right}] · {right-left+1}×{bottom-top+1}"
        detail = f" · 主周期 {result.peaks[0].period:.2f} px" if result.peaks else " · 未发现可靠频点"
        if result.warning:
            detail += f" · {result.warning}"
        self._set_two_d_summary(roi_text + detail, bool(result.peaks))

    def _render_autocorrelation(
        self, result: Autocorrelation2DResult, roi: tuple[int, int, int, int]
    ) -> None:
        left, top, right, bottom = roi
        self._last_local_result = None
        self.local_layer_combo.hide()
        self._show_two_d_image(
            result.correlation,
            result.dx,
            result.dy,
            x_label="Δ列 (pixels)",
            y_label="Δ行 · 正方向向下 (pixels)",
            levels=(-1.0, 1.0),
        )
        points_x = [0.0, *[float(peak.dx) for peak in result.peaks]]
        points_y = [0.0, *[float(peak.dy) for peak in result.peaks]]
        scatter = pg.ScatterPlotItem(
            points_x,
            points_y,
            size=9,
            brush=pg.mkBrush(COLORS["warning"]),
            pen=pg.mkPen(COLORS["canvas"], width=1),
        )
        self.two_d_plot.addItem(scatter)
        self._peak_items.append(scatter)
        origin_label = pg.TextItem("(0, 0)", color=COLORS["warning"], anchor=(0.5, 1.3))
        origin_label.setPos(0.0, 0.0)
        self.two_d_plot.addItem(origin_label)
        self._peak_items.append(origin_label)
        self.two_d_table.setColumnCount(6)
        self.two_d_table.setHorizontalHeaderLabels(["#", "Δ列", "Δ行", "距离 px", "方向 °", "相关系数"])
        self.two_d_table.setRowCount(len(result.peaks))
        for row, peak in enumerate(result.peaks):
            values = (
                str(row + 1), str(peak.dx), str(peak.dy), f"{peak.distance:.2f}",
                f"{peak.angle_deg:.1f}", f"{peak.correlation:.3f}",
            )
            for column, value in enumerate(values):
                self.two_d_table.setItem(row, column, QTableWidgetItem(value))
        roi_text = f"ROI [行 {top}–{bottom}, 列 {left}–{right}] · {right-left+1}×{bottom-top+1}"
        detail = f" · 首个重复位移 ({result.peaks[0].dx}, {result.peaks[0].dy})" if result.peaks else " · 未发现可靠重复位移"
        if result.warning:
            detail += f" · {result.warning}"
        self._set_two_d_summary(roi_text + detail, bool(result.peaks))

    def _render_local_texture(
        self, result: LocalTextureResult, roi: tuple[int, int, int, int]
    ) -> None:
        self._last_local_result = result
        self._last_local_roi = roi
        self.local_layer_combo.show()
        self._render_local_layer()
        valid = np.isfinite(result.periods)
        median_period = float(np.nanmedian(result.periods)) if np.any(valid) else float("nan")
        median_angle = float(np.nanmedian(result.stripe_angles_deg)) if np.any(valid) else float("nan")
        self.two_d_table.setColumnCount(6)
        self.two_d_table.setHorizontalHeaderLabels(
            ["有效窗口", "总窗口", "窗口 px", "步长 px", "中位周期 px", "中位方向 °"]
        )
        self.two_d_table.setRowCount(1)
        values = (
            str(int(np.count_nonzero(valid))),
            str(result.periods.size),
            str(result.window_size),
            str(result.step),
            "—" if not np.isfinite(median_period) else f"{median_period:.2f}",
            "—" if not np.isfinite(median_angle) else f"{median_angle:.1f}",
        )
        for column, value in enumerate(values):
            self.two_d_table.setItem(0, column, QTableWidgetItem(value))
        left, top, right, bottom = roi
        detail = f"有效 {result.valid_fraction:.0%}"
        if result.warning:
            detail += f" · {result.warning}"
        self._set_two_d_summary(
            f"ROI [行 {top}–{bottom}, 列 {left}–{right}] · {right-left+1}×{bottom-top+1} · {detail}",
            bool(np.any(valid)),
        )

    def _render_local_layer(self, _index: int = 0) -> None:
        result = self._last_local_result
        if result is None or not hasattr(self, "_last_local_roi"):
            return
        left, top, _, _ = self._last_local_roi
        x_axis = result.x_centers + left - 1
        y_axis = result.y_centers + top - 1
        layer = self.local_layer_combo.currentData()
        if layer == "angle":
            values = result.stripe_angles_deg
            levels = (0.0, 180.0)
            palette = "angle"
            label = "条纹方向 (°，从右方顺时针)"
        elif layer == "confidence":
            values = result.confidences.copy()
            values[~np.isfinite(result.periods)] = np.nan
            levels = (0.0, 1.0)
            palette = "thermal"
            label = "置信度 (0–1)"
        else:
            values = result.periods
            finite = values[np.isfinite(values)]
            levels = (float(np.min(finite)), float(np.max(finite))) if finite.size else (0.0, 1.0)
            if levels[0] == levels[1]:
                levels = (levels[0], levels[0] + 1.0)
            palette = "thermal"
            label = "主周期 (pixels/cycle)"
        self._show_two_d_image(
            values,
            x_axis,
            y_axis,
            x_label="原图列（1-based）",
            y_label="原图行（1-based，向下）",
            palette=palette,
            levels=levels,
        )
        self.two_d_range_label.setText(
            f"{label} · 显示范围 {levels[0]:.4g} … {levels[1]:.4g} · 无可靠峰窗口透明"
        )

    def _task_finished(self, task: FunctionTask) -> None:
        self._active_tasks.discard(task)
        if self._closing and not self._active_tasks:
            QTimer.singleShot(0, self.close)
        elif not self._active_tasks and self._busy:
            self._set_busy(False)
            self.header_status.setText("任务已取消")

    @Slot()
    def export_analysis_png(self) -> None:
        if not self.export_button.isEnabled() or not self._has_current_result:
            return
        stem = self._current_path.stem if self._current_path else "luma_matrix"
        mode = self._result_mode or "analysis"
        if mode == "linecut":
            suggested = f"{stem}_linecut_fft.png"
        else:
            left, top, right, bottom = self._result_roi or (
                self.roi_left_spin.value(),
                self.roi_top_spin.value(),
                self.roi_right_spin.value(),
                self.roi_bottom_spin.value(),
            )
            suggested = f"{stem}_{mode}_r{top}-{bottom}_c{left}-{right}.png"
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
        if urls and not self._busy:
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
    app.setApplicationVersion("0.2.1")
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
            if not window._busy and window.export_button.isEnabled():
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
