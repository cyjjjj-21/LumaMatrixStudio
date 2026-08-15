from __future__ import annotations

import numpy as np
import pytest

from luma_matrix_studio.analysis import (
    MAX_2D_ROI_CELLS,
    AnalysisError,
    analyze_autocorrelation2d,
    analyze_fft2d,
    analyze_local_texture,
    extract_roi,
)


def _pattern(height: int, width: int, fx: float, fy: float) -> np.ndarray:
    y, x = np.indices((height, width))
    return 90.0 + 35.0 * np.sin(2.0 * np.pi * (fx * x + fy * y))


def test_roi_is_exactly_1_based_and_inclusive() -> None:
    matrix = np.arange(1, 43, dtype=np.float64).reshape(6, 7)
    roi = extract_roi(matrix, left=2, top=3, right=6, bottom=5)
    np.testing.assert_array_equal(roi, matrix[2:5, 1:6])
    assert roi[0, 0] == matrix[2, 1]
    assert roi[-1, -1] == matrix[4, 5]


@pytest.mark.parametrize("bounds", [(1, 1, 1, 6), (1, 1, 7, 1), (7, 6, 7, 6)])
def test_roi_supports_single_pixel_wide_edges(bounds: tuple[int, int, int, int]) -> None:
    matrix = np.arange(42, dtype=np.float64).reshape(6, 7)
    left, top, right, bottom = bounds
    roi = extract_roi(matrix, left, top, right, bottom)
    assert roi.size == (right - left + 1) * (bottom - top + 1)


@pytest.mark.parametrize(
    ("fx", "fy", "period", "stripe_angle"),
    [
        (1.0 / 16.0, 0.0, 16.0, 90.0),
        (0.0, 1.0 / 12.0, 12.0, 0.0),
        (1.0 / 16.0, 1.0 / 24.0, 13.3128, 123.69),
    ],
)
def test_fft2d_recovers_axis_and_diagonal_patterns(
    fx: float, fy: float, period: float, stripe_angle: float
) -> None:
    result = analyze_fft2d(_pattern(96, 128, fx, fy))
    assert result.is_periodic and result.peaks
    peak = result.peaks[0]
    assert peak.fx == pytest.approx(fx, abs=1.0 / 128.0)
    assert abs(peak.fy) == pytest.approx(abs(fy), abs=1.0 / 96.0)
    assert peak.period == pytest.approx(period, rel=0.05)
    assert peak.stripe_angle_deg == pytest.approx(stripe_angle, abs=2.0)


def test_fft2d_finds_two_distinct_patterns() -> None:
    image = _pattern(128, 128, 1.0 / 8.0, 0.0) + _pattern(128, 128, 0.0, 1.0 / 20.0)
    result = analyze_fft2d(image)
    periods = sorted(peak.period for peak in result.peaks)
    assert any(period == pytest.approx(8.0, rel=0.05) for period in periods)
    assert any(period == pytest.approx(20.0, rel=0.08) for period in periods)


def test_fft2d_roi_excludes_rounded_border_artifact() -> None:
    height, width = 160, 192
    image = _pattern(height, width, 1.0 / 16.0, 0.0)
    y, x = np.indices(image.shape)
    border = (x < 20) | (x >= width - 20) | (y < 20) | (y >= height - 20)
    image[border] = 250.0 * ((x[border] + y[border]) % 2)
    roi = extract_roi(image, 21, 21, width - 20, height - 20)
    result = analyze_fft2d(roi)
    assert result.peaks[0].period == pytest.approx(16.0, rel=0.05)


def test_fft2d_rejects_noise_ramp_and_constant() -> None:
    for shape in ((64, 64), (96, 128), (128, 128)):
        false_positives = sum(
            analyze_fft2d(np.random.default_rng(seed).normal(size=shape)).is_periodic
            for seed in range(100)
        )
        assert false_positives <= 1
    assert not analyze_fft2d(np.add.outer(np.arange(96), np.arange(128))).is_periodic
    constant = analyze_fft2d(np.full((64, 64), 7.0))
    assert not constant.is_periodic
    assert constant.warning is not None


def test_fft2d_handles_extreme_finite_scale_and_odd_shape() -> None:
    huge = 8.0e307 * (1.0 + 0.1 * _pattern(97, 131, 1.0 / 13.0, 0.0) / 125.0)
    result = analyze_fft2d(huge)
    assert result.is_periodic
    assert np.all(np.isfinite(result.spectrum_db))


@pytest.mark.parametrize(
    ("kind", "expected_fx", "expected_abs_fy"),
    [("x", 0.5, 0.0), ("y", 0.0, 0.5), ("xy", 0.5, 0.5)],
)
def test_fft2d_preserves_nyquist_bins(
    kind: str, expected_fx: float, expected_abs_fy: float
) -> None:
    y, x = np.indices((64, 96))
    if kind == "x":
        image = np.where(x % 2, 1.0, -1.0)
    elif kind == "y":
        image = np.where(y % 2, 1.0, -1.0)
    else:
        image = np.where((x + y) % 2, 1.0, -1.0)
    result = analyze_fft2d(image)
    peak = result.peaks[0]
    assert peak.fx == pytest.approx(expected_fx)
    assert abs(peak.fy) == pytest.approx(expected_abs_fy)
    assert not any(
        abs(other.fx - peak.fx) < 1.0 / 96 and abs(abs(other.fy) - 0.5) < 2.0 / 64
        for other in result.peaks[1:]
    )


def test_fft2d_negative_fy_diagonal_uses_clockwise_image_angle() -> None:
    result = analyze_fft2d(_pattern(96, 128, 1.0 / 16.0, -1.0 / 24.0))
    peak = result.peaks[0]
    assert peak.fy < 0.0
    assert peak.stripe_angle_deg == pytest.approx(56.31, abs=2.0)


def test_fft2d_display_is_bounded() -> None:
    result = analyze_fft2d(_pattern(1100, 1200, 1.0 / 20.0, 0.0))
    assert result.spectrum_db.shape[0] <= 1024
    assert result.spectrum_db.shape[1] <= 1024


def test_pinned_numpy_keeps_float32_fft_memory_class() -> None:
    spectrum = np.fft.rfft2(np.zeros((32, 32), dtype=np.float32))
    assert spectrum.dtype == np.complex64


def test_autocorrelation_reports_signed_pixel_lag() -> None:
    result = analyze_autocorrelation2d(_pattern(96, 128, 1.0 / 16.0, 0.0))
    assert result.peaks
    assert result.peaks[0].dx == pytest.approx(16, abs=1)
    assert result.peaks[0].dy == 0
    assert result.peaks[0].correlation > 0.5


def test_autocorrelation_rejects_zero_peaks_and_cancels_before_inverse_fft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = _pattern(64, 64, 1.0 / 8.0, 0.0)
    with pytest.raises(AnalysisError, match="至少为 1"):
        analyze_autocorrelation2d(image, max_peaks=0)

    checks = 0
    inverse_called = False

    def cancelled() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 4

    def forbidden_inverse(*args: object, **kwargs: object) -> np.ndarray:
        nonlocal inverse_called
        inverse_called = True
        return np.empty((1, 1))

    monkeypatch.setattr(np.fft, "irfft2", forbidden_inverse)
    with pytest.raises(AnalysisError, match="已取消"):
        analyze_autocorrelation2d(image, cancelled=cancelled)
    assert not inverse_called


def test_local_texture_separates_period_8_and_16_regions() -> None:
    y, x = np.indices((128, 256))
    image = np.where(x < 128, np.sin(2.0 * np.pi * x / 8.0), np.sin(2.0 * np.pi * x / 16.0))
    result = analyze_local_texture(image, window_size=64, step=32)
    assert result.valid_fraction == pytest.approx(1.0)
    assert np.nanmedian(result.periods[:, :3]) == pytest.approx(8.0, rel=0.05)
    assert np.nanmedian(result.periods[:, -3:]) == pytest.approx(16.0, rel=0.05)


def test_local_texture_marks_constant_tiles_invalid() -> None:
    image = np.zeros((128, 128), dtype=np.float64)
    result = analyze_local_texture(image, window_size=64)
    assert result.valid_fraction == 0.0
    assert np.all(np.isnan(result.periods))
    assert np.all(result.confidences == 0.0)


def test_local_texture_noise_is_transparent_and_parameters_are_bounded() -> None:
    noise = np.random.default_rng(33).normal(size=(128, 128))
    result = analyze_local_texture(noise, window_size=64, step=32)
    assert result.valid_fraction == 0.0
    assert np.all(np.isnan(result.periods))
    with pytest.raises(AnalysisError, match="步长"):
        analyze_local_texture(noise, window_size=64, step=0)
    with pytest.raises(AnalysisError, match="不能大于"):
        analyze_local_texture(noise, window_size=256)
    with pytest.raises(AnalysisError, match="窗口数量"):
        analyze_local_texture(np.ones((1024, 1024)), window_size=32, step=1)


def test_2d_limits_and_cancellation_fail_before_unbounded_work() -> None:
    with pytest.raises(AnalysisError, match="至少需要"):
        analyze_fft2d(np.zeros((31, 64)))
    with pytest.raises(AnalysisError, match="最多支持"):
        analyze_fft2d(np.zeros((2049, MAX_2D_ROI_CELLS // 2049 + 1)))
    with pytest.raises(AnalysisError, match="已取消"):
        analyze_local_texture(np.ones((128, 128)), window_size=64, cancelled=lambda: True)
