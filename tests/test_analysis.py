from __future__ import annotations

import numpy as np
import pytest

import luma_matrix_studio.analysis as analysis_module
from luma_matrix_studio.analysis import (
    MAX_FFT_SAMPLES,
    MAX_REGRESSION_CANDIDATES,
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
    assert not result.candidates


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


def test_subtle_multifrequency_peaks_are_exposed_as_visible_candidates() -> None:
    count = 1024
    pixels = np.arange(count)
    rng = np.random.default_rng(36)
    signal = (
        2.0 * np.sin(2.0 * np.pi * pixels / 17.0)
        + 1.5 * np.sin(2.0 * np.pi * pixels / 43.0)
        + 1.0 * np.sin(2.0 * np.pi * pixels / 9.0)
        + rng.normal(scale=5.0, size=count)
    )
    result = analyze_fft(signal)
    visible = (*result.peaks, *result.candidates)
    assert result.candidates
    for expected_period in (17.0, 43.0, 9.0):
        assert any(peak.period == pytest.approx(expected_period, rel=0.06) for peak in visible)


def test_total_visible_labels_have_bounded_white_noise_false_positive_rate() -> None:
    labeled_spectra = 0
    for count in (128, 512, 1024):
        for seed in range(100):
            result = analyze_fft(np.random.default_rng(seed).normal(size=count))
            labeled_spectra += int(bool(result.peaks or result.candidates))
    assert labeled_spectra <= 3


def test_short_noisy_linecuts_do_not_create_candidate_storms() -> None:
    labeled_spectra = 0
    for count in (16, 24, 31, 32, 64):
        for seed in range(100):
            result = analyze_fft(np.random.default_rng(seed).normal(size=count))
            labeled_spectra += int(bool(result.peaks or result.candidates))
    assert labeled_spectra <= 5


def test_colored_noise_does_not_claim_confirmed_periodicity() -> None:
    confirmed = 0
    candidate_labeled = 0
    for coefficient in (0.9, 0.98):
        for seed in range(100):
            rng = np.random.default_rng(seed)
            innovations = rng.normal(size=1024)
            signal = np.empty(1024)
            signal[0] = innovations[0]
            for index in range(1, signal.size):
                signal[index] = coefficient * signal[index - 1] + innovations[index]
            result = analyze_fft(signal)
            confirmed += int(bool(result.peaks))
            candidate_labeled += int(bool(result.candidates))
    assert confirmed == 0
    assert candidate_labeled <= 2


def test_regression_work_is_bounded_on_long_noisy_input(monkeypatch: pytest.MonkeyPatch) -> None:
    regression_calls = 0
    original = analysis_module._sinusoid_explained_variance

    def counted(signal: np.ndarray, frequency: float) -> float:
        nonlocal regression_calls
        regression_calls += 1
        return original(signal, frequency)

    monkeypatch.setattr(analysis_module, "_sinusoid_explained_variance", counted)
    analyze_fft(np.random.default_rng(11).normal(size=32_768))
    assert regression_calls <= MAX_REGRESSION_CANDIDATES


def test_linecut_analysis_honors_cancellation() -> None:
    checks = 0

    def cancelled() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 3

    with pytest.raises(AnalysisError, match="取消"):
        analyze_fft(np.random.default_rng(2).normal(size=32_768), cancelled=cancelled)


def test_local_quiet_band_peak_is_not_hidden_by_louder_spectral_regions() -> None:
    count = 2048
    rng = np.random.default_rng(0)
    frequencies = np.fft.rfftfreq(count)
    envelope = 0.35 + 9.65 / (1.0 + np.exp((frequencies - 0.28) / 0.02))
    coefficients = (rng.normal(size=frequencies.size) + 1j * rng.normal(size=frequencies.size))
    coefficients *= envelope
    coefficients[0] = 0.0
    background = np.fft.irfft(coefficients, n=count)
    target_frequency = 0.37
    pixels = np.arange(count)
    signal = background + 0.03 * np.sin(2.0 * np.pi * target_frequency * pixels)

    result = analyze_fft(signal)
    target = next(
        peak
        for peak in result.candidates
        if peak.frequency == pytest.approx(target_frequency, abs=2.0 / count)
    )
    assert target.local_snr_db > target.snr_db + 10.0
    assert not any(
        peak.frequency == pytest.approx(target_frequency, abs=2.0 / count)
        for peak in result.peaks
    )


def test_confirmed_and_candidate_layers_do_not_duplicate_main_lobes() -> None:
    count = 1024
    pixels = np.arange(count)
    signal = (
        12.0 * np.sin(2.0 * np.pi * pixels / 16.0)
        + 1.5 * np.sin(2.0 * np.pi * pixels / 41.0)
        + np.random.default_rng(4).normal(scale=4.0, size=count)
    )
    result = analyze_fft(signal)
    separation = 2.0 / count
    assert all(
        abs(confirmed.frequency - candidate.frequency) >= separation
        for confirmed in result.peaks
        for candidate in result.candidates
    )
    assert len(result.peaks) + len(result.candidates) <= 5


def test_max_peaks_caps_confirmed_and_candidate_layers_together() -> None:
    count = 1024
    pixels = np.arange(count)
    signal = (
        12.0 * np.sin(2.0 * np.pi * pixels / 16.0)
        + 1.5 * np.sin(2.0 * np.pi * pixels / 41.0)
        + np.random.default_rng(4).normal(scale=4.0, size=count)
    )
    result = analyze_fft(signal, max_peaks=1)
    assert len(result.peaks) + len(result.candidates) <= 1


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
