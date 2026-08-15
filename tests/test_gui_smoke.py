from __future__ import annotations

import time

import numpy as np
import pytest
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication

from luma_matrix_studio.app import FunctionTask, MainWindow


def _wait_for_worker(app: QApplication, window: MainWindow, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while window._busy and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert not window._busy


def test_window_can_load_demo_and_render_result() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    window.load_demo()
    _wait_for_worker(app, window)
    assert window._matrix is not None
    assert window.image_item.image is not None
    assert not window._busy
    assert window.export_button.isEnabled()
    assert window.periodicity_label.text() != "等待分析"

    next_index = 1 if window.index_spin.value() != 1 else 2
    window.index_spin.setValue(next_index)
    app.processEvents()
    assert not window.export_button.isEnabled()
    assert "重新分析" in window.periodicity_label.text()

    window.start_analysis()
    assert not window.export_button.isEnabled()
    _wait_for_worker(app, window)
    assert window.export_button.isEnabled()
    window.close()


def test_visible_candidate_peaks_are_rendered_without_claiming_periodicity() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    count = 1024
    pixels = np.arange(count)
    signal = (
        2.0 * np.sin(2.0 * np.pi * pixels / 17.0)
        + 1.5 * np.sin(2.0 * np.pi * pixels / 43.0)
        + np.sin(2.0 * np.pi * pixels / 9.0)
        + np.random.default_rng(36).normal(scale=5.0, size=count)
    )
    window._install_matrix(np.repeat(signal[:, None], 8, axis=1), None)
    _wait_for_worker(app, window)
    assert window.peak_table.rowCount() == 3
    assert all(window.peak_table.item(row, 0).text().startswith("C") for row in range(3))
    assert "可见候选峰" in window.periodicity_label.text()
    assert "尚未达到严格周期门槛" in window.periodicity_label.text()
    assert window.export_button.isEnabled()
    window.close()


def test_roi_controls_sync_exact_inclusive_rectangle() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    matrix = np.arange(80 * 100, dtype=np.float64).reshape(80, 100)
    window._install_matrix(matrix, None)
    _wait_for_worker(app, window)
    window.analysis_mode_combo.setCurrentIndex(window.analysis_mode_combo.findData("fft2d"))
    window.roi_left_spin.setValue(11)
    window.roi_right_spin.setValue(50)
    window.roi_top_spin.setValue(9)
    window.roi_bottom_spin.setValue(48)
    app.processEvents()
    assert window.roi_item.pos().x() == pytest.approx(10.0)
    assert window.roi_item.pos().y() == pytest.approx(8.0)
    assert window.roi_item.size().x() == pytest.approx(40.0)
    assert window.roi_item.size().y() == pytest.approx(40.0)
    assert "40 × 40 = 1,600" in window.roi_status.text()
    window.close()


def test_roi_drag_snaps_clamps_and_syncs_controls() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._install_matrix(np.ones((80, 100)), None)
    _wait_for_worker(app, window)
    window.analysis_mode_combo.setCurrentIndex(window.analysis_mode_combo.findData("fft2d"))
    window.roi_item.setPos((10.4, 7.6), update=False)
    window.roi_item.setSize((40.2, 35.7), update=False)
    window._roi_drag_finished()
    assert window.roi_left_spin.value() == 11
    assert window.roi_top_spin.value() == 9
    assert window.roi_right_spin.value() == 50
    assert window.roi_bottom_spin.value() == 44
    assert window.roi_item.pos().x() == pytest.approx(10.0)
    assert window.roi_item.size().y() == pytest.approx(36.0)
    window.close()


def test_roi_is_locked_while_background_analysis_is_busy() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._install_matrix(np.ones((80, 100)), None)
    _wait_for_worker(app, window)
    window.analysis_mode_combo.setCurrentIndex(window.analysis_mode_combo.findData("fft2d"))
    before = (
        window.roi_left_spin.value(), window.roi_top_spin.value(),
        window.roi_right_spin.value(), window.roi_bottom_spin.value(),
    )
    window._set_busy(True, "测试忙态")
    assert not window.roi_item.isEnabled()
    window.roi_item.setPos((10.0, 10.0), update=False)
    window.roi_item.setSize((40.0, 40.0), update=False)
    window._roi_drag_finished()
    after = (
        window.roi_left_spin.value(), window.roi_top_spin.value(),
        window.roi_right_spin.value(), window.roi_bottom_spin.value(),
    )
    assert after == before
    window._set_busy(False)
    assert window.roi_item.isEnabled()
    window.close()


@pytest.mark.parametrize("mode", ["fft2d", "autocorrelation", "local_texture"])
def test_each_2d_mode_renders_and_enables_export(mode: str) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    window.load_demo()
    _wait_for_worker(app, window)
    window.analysis_mode_combo.setCurrentIndex(window.analysis_mode_combo.findData(mode))
    app.processEvents()
    assert window.roi_item.isVisible() and not window.selection_line.isVisible()
    assert not window.export_button.isEnabled()
    window.start_analysis()
    _wait_for_worker(app, window)
    assert window.export_button.isEnabled()
    assert window.result_stack.currentIndex() == 1
    assert window.two_d_image.image is not None
    assert "ROI [行" in window.two_d_summary.text()
    window.close()


def test_mode_and_local_parameter_changes_mark_result_stale() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.load_demo()
    _wait_for_worker(app, window)
    window.analysis_mode_combo.setCurrentIndex(window.analysis_mode_combo.findData("local_texture"))
    window.start_analysis()
    _wait_for_worker(app, window)
    assert window.export_button.isEnabled()
    window.local_step_spin.setValue(window.local_step_spin.value() + 1)
    app.processEvents()
    assert not window.export_button.isEnabled()
    assert "重新分析" in window.two_d_summary.text()
    window.close()


def test_too_small_roi_and_new_shape_reset_do_not_crash() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._install_matrix(np.ones((96, 128)), None)
    _wait_for_worker(app, window)
    window.analysis_mode_combo.setCurrentIndex(window.analysis_mode_combo.findData("fft2d"))
    window.roi_right_spin.setValue(16)
    window.roi_bottom_spin.setValue(16)
    app.processEvents()
    assert not window.analyze_button.isEnabled()
    assert "至少需要" in window.roi_status.text()
    window._install_matrix(np.ones((64, 72)), None)
    app.processEvents()
    assert window.roi_left_spin.value() == 1
    assert window.roi_top_spin.value() == 1
    assert window.roi_right_spin.value() == 72
    assert window.roi_bottom_spin.value() == 64
    assert not window._busy  # 2D modes do not auto-run on load
    window.close()


@pytest.mark.parametrize("size", [(1380, 860), (1100, 650)])
def test_supported_window_sizes_keep_primary_controls_on_canvas(size: tuple[int, int]) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.resize(*size)
    window.show()
    window.load_demo()
    _wait_for_worker(app, window)
    window.analysis_mode_combo.setCurrentIndex(window.analysis_mode_combo.findData("fft2d"))
    app.processEvents()
    assert window.width() >= 1100 and window.height() >= 650
    assert window.analysis_mode_combo.width() > 180
    assert window.analyze_button.width() > 180
    assert window.two_d_plot.width() > 250
    assert window.two_d_table.horizontalHeader().height() > 0
    window.close()


def test_close_cooperatively_cancels_background_task() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()

    def wait_until_cancelled(cancelled: object) -> None:
        callback = cancelled  # keep the worker signature explicit for the test
        deadline = time.monotonic() + 2.0
        while not callback() and time.monotonic() < deadline:  # type: ignore[operator]
            time.sleep(0.01)

    task = FunctionTask(1, wait_until_cancelled)
    task.signals.finished.connect(lambda _: window._task_finished(task))
    window._active_tasks.add(task)
    QThreadPool.globalInstance().start(task)
    window.close()

    deadline = time.monotonic() + 3.0
    while (window.isVisible() or window._active_tasks) and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert not window.isVisible()
    assert not window._active_tasks
