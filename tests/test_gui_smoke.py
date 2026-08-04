from __future__ import annotations

import time

from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication

from luma_matrix_studio.app import FunctionTask, MainWindow


def test_window_can_load_demo_and_render_result() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    window.load_demo()
    deadline = time.monotonic() + 8.0
    while window.progress.isVisible() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert window._matrix is not None
    assert window.image_item.image is not None
    assert not window.progress.isVisible()
    assert window.export_button.isEnabled()
    assert window.periodicity_label.text() != "等待分析"

    next_index = 1 if window.index_spin.value() != 1 else 2
    window.index_spin.setValue(next_index)
    app.processEvents()
    assert not window.export_button.isEnabled()
    assert "重新分析" in window.periodicity_label.text()

    window.start_analysis()
    assert not window.export_button.isEnabled()
    deadline = time.monotonic() + 8.0
    while window.progress.isVisible() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert window.export_button.isEnabled()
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
