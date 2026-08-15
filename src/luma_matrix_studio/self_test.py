from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from luma_matrix_studio.analysis import analyze_fft, analyze_fft2d, analyze_local_texture, extract_linecut
from luma_matrix_studio.csv_io import load_csv_matrix


def run_self_test() -> int:
    """Exercise parser, indexing, NumPy FFT, and packaged imports without a GUI."""
    y = np.arange(64, dtype=np.float64)
    matrix = np.column_stack(
        [
            120.0 + 40.0 * np.sin(2.0 * np.pi * y / 8.0),
            80.0 + y,
            np.full_like(y, 32.0),
        ]
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "self_test.csv"
        np.savetxt(path, matrix, delimiter=",", fmt="%.8f")
        loaded = load_csv_matrix(path)
    if loaded.shape != (64, 3):
        raise RuntimeError(f"CSV self-test shape mismatch: {loaded.shape}")
    vertical = extract_linecut(loaded, "vertical", 1, 1, 64)
    horizontal = extract_linecut(loaded, "horizontal", 1, 1, 3)
    if horizontal.size != 3:
        raise RuntimeError("Horizontal linecut self-test failed")
    result = analyze_fft(vertical)
    if not result.peaks or abs(result.peaks[0].frequency - 0.125) > 1.0 / vertical.size:
        raise RuntimeError("FFT self-test failed to recover 0.125 cycles/pixel")
    yy, xx = np.indices((64, 96))
    image = 100.0 + 30.0 * np.sin(2.0 * np.pi * xx / 12.0)
    result_2d = analyze_fft2d(image)
    if not result_2d.peaks or abs(result_2d.peaks[0].period - 12.0) > 0.6:
        raise RuntimeError("2D FFT self-test failed to recover a 12-pixel period")
    local = analyze_local_texture(image, window_size=32, step=16)
    if local.valid_fraction < 0.9:
        raise RuntimeError("Local texture self-test failed")
    print("LumaMatrixStudio self-test: OK")
    return 0
