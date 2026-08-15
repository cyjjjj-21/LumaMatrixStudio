from __future__ import annotations

import os
import sys
from pathlib import Path


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from luma_matrix_studio.app import MainWindow
from luma_matrix_studio.theme import apply_theme


def main() -> int:
    app = QApplication(sys.argv)
    apply_theme(app)
    window = MainWindow()
    width = int(sys.argv[2]) if len(sys.argv) > 2 else 1380
    height = int(sys.argv[3]) if len(sys.argv) > 3 else 860
    mode = sys.argv[4] if len(sys.argv) > 4 else "linecut"
    window.resize(width, height)
    window.show()
    window.load_demo()

    output = Path(sys.argv[1] if len(sys.argv) > 1 else "build/ui-preview.png").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    def capture_final() -> None:
        app.processEvents()
        if not window.grab().save(str(output), "PNG"):
            app.exit(1)
            return
        print(output)
        window.close()
        app.exit(0)

    def capture_when_ready() -> None:
        if window._busy:
            QTimer.singleShot(50, capture_when_ready)
            return
        if window.analysis_mode_combo.currentData() != mode:
            index = window.analysis_mode_combo.findData(mode)
            if index < 0:
                app.exit(2)
                return
            window.analysis_mode_combo.setCurrentIndex(index)
            window.start_analysis()
            QTimer.singleShot(50, capture_when_ready)
            return
        QTimer.singleShot(300, capture_final)

    QTimer.singleShot(100, capture_when_ready)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
