from __future__ import annotations

import numpy as np
import pytest

from luma_matrix_studio.analysis import (
    MAX_FFT_SAMPLES,
    MIN_FFT_SAMPLES,
    AnalysisError,
    analyze_fft,
    extract_linecut,
)


MATRIX = np.arange(1, 21, dtype=np.float64).reshape(4, 5)


def test_vertical_linecut_is_1_based_and_inclusive() -> None:
    np.testing.assert_array_equal(extract_linecut(MATRIX, "vertical", 2, 2, 4), [7, 12, 17])


def test_horizontal_linecut_is_1_based_and_inclusive() -> None:
    np.testing.assert_array_equal(extract_linecut(MATRIX, "horizontal", 3, 2, 5), [12, 13, 14, 15])


@pytest.mark.parametrize(
    "args",
    [
        ("vertical", 0, 1, 2),
        ("vertical", 6, 1, 2),
        ("horizontal", 1, 0, 2),
        ("horizontal", 1, 3, 2),
        ("horizontal", 1, 1, 6),
    ],
)
def test_linecut_bounds_are_rejected(args: tuple[str, int, int, int]) -> None:
    with pytest.raises(AnalysisError):
        extract_linecut(MATRIX, *args)  # type: ignore[arg-type]


def test_fft_finds_known_spatial_period() -> None:
    count = 256
    pixels = np.arange(count)
    signal = 120.0 + 35.0 * np.sin(2.0 * np.pi * pixels / 8.0)
    result = analyze_fft(signal)
    assert result.is_periodic
    assert result.peaks
    assert result.peaks[0].frequency == pytest.approx(0.125, abs=1.0 / count)
    assert result.peaks[0].period == pytest.approx(8.0, rel=0.03)


def test_fft_finds_non_bin_centered_signal() -> None:
    count = 150
    frequency = 0.073
    pixels = np.arange(count)
    result = analyze_fft(10.0 + np.sin(2.0 * np.pi * frequency * pixels))
    assert result.peaks[0].frequency == pytest.approx(frequency, abs=1.0 / count)


def test_fft_rejects_less_than_two_cycles_and_accepts_boundary() -> None:
    count = 128
    pixels = np.arange(count)
    one_cycle = np.sin(2.0 * np.pi * pixels / count)
    two_cycles = np.sin(2.0 * np.pi * 2.0 * pixels / count)
    just_above_boundary = np.sin(2.0 * np.pi * 2.2 * pixels / count)
    rejected = analyze_fft(one_cycle)
    accepted = analyze_fft(two_cycles)
    accepted_non_bin = analyze_fft(just_above_boundary)
    assert not rejected.is_periodic
    assert accepted.is_periodic
    assert accepted.peaks[0].frequency == pytest.approx(2.0 / count, abs=1.0 / count)
    assert accepted_non_bin.is_periodic
    assert accepted_non_bin.peaks[0].frequency == pytest.approx(2.2 / count, abs=1.0 / count)


def test_constant_and_linear_signals_do_not_report_periodicity() -> None:
    constant = analyze_fft(np.full(128, 42.0))
    ramp = analyze_fft(np.linspace(-3.0, 5.0, 128))
    assert not constant.is_periodic and not constant.peaks
    assert not ramp.is_periodic and not ramp.peaks
    assert np.all(np.isfinite(ramp.amplitudes))


def test_nyquist_alternating_signal_is_detected() -> None:
    signal = np.where(np.arange(128) % 2 == 0, 1.0, -1.0)
    result = analyze_fft(signal)
    assert result.peaks
    assert any(peak.frequency == pytest.approx(0.5) for peak in result.peaks)


def test_noise_does_not_force_five_peaks() -> None:
    rng = np.random.default_rng(12345)
    result = analyze_fft(rng.normal(size=512))
    assert not result.is_periodic
    assert not result.peaks


def test_white_noise_false_positive_rate_is_bounded() -> None:
    false_positives = 0
    for seed in range(100):
        result = analyze_fft(np.random.default_rng(seed).normal(size=512))
        false_positives += int(result.is_periodic)
    assert false_positives <= 1


def test_peak_count_is_capped() -> None:
    pixels = np.arange(512)
    signal = sum(
        np.sin(2.0 * np.pi * frequency * pixels)
        for frequency in (0.03, 0.06, 0.09, 0.13, 0.18, 0.24)
    )
    result = analyze_fft(signal)
    assert 1 <= len(result.peaks) <= 5


def test_short_signal_has_clear_boundary() -> None:
    with pytest.raises(AnalysisError, match="至少需要 16"):
        analyze_fft(np.arange(MIN_FFT_SAMPLES - 1, dtype=np.float64))
    pixels = np.arange(MIN_FFT_SAMPLES)
    result = analyze_fft(np.sin(2.0 * np.pi * pixels / 4.0))
    assert result.is_periodic
    assert result.warning is not None


def test_fft_sample_limit_prevents_unbounded_native_work() -> None:
    with pytest.raises(AnalysisError, match="最多支持"):
        analyze_fft(np.zeros(MAX_FFT_SAMPLES + 1, dtype=np.float64))


def test_reversing_signal_preserves_peak_frequency() -> None:
    pixels = np.arange(160)
    signal = np.sin(2.0 * np.pi * pixels / 20.0)
    forward = analyze_fft(signal)
    reverse = analyze_fft(signal[::-1])
    assert forward.peaks[0].frequency == pytest.approx(reverse.peaks[0].frequency)


def test_fft_handles_extreme_finite_scales() -> None:
    pixels = np.arange(128)
    huge = 8.0e307 * (1.0 + 0.2 * np.sin(2.0 * np.pi * pixels / 16.0))
    tiny = 1.0e-300 * np.sin(2.0 * np.pi * pixels / 16.0)
    huge_result = analyze_fft(huge)
    tiny_result = analyze_fft(tiny)
    constant_result = analyze_fft(np.full(128, np.finfo(np.float64).max))
    assert huge_result.is_periodic and tiny_result.is_periodic
    assert np.all(np.isfinite(huge_result.amplitudes))
    assert np.all(np.isfinite(tiny_result.amplitudes))
    assert np.all(np.isfinite(constant_result.amplitudes))
    assert not constant_result.is_periodic
