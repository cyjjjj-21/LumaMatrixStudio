from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray


Orientation = Literal["vertical", "horizontal"]
MIN_FFT_SAMPLES = 16
MAX_FFT_SAMPLES = 262_144


class AnalysisError(ValueError):
    """A user-correctable linecut or FFT error."""


@dataclass(frozen=True)
class SpectralPeak:
    frequency: float
    period: float
    amplitude: float
    snr_db: float
    band_power_share: float
    explained_variance: float


@dataclass(frozen=True)
class FFTResult:
    frequencies: NDArray[np.float64]
    amplitudes: NDArray[np.float64]
    peaks: tuple[SpectralPeak, ...]
    is_periodic: bool
    warning: str | None
    threshold_db: float


def extract_linecut(
    matrix: NDArray[np.float64],
    orientation: Orientation,
    index: int,
    start: int,
    end: int,
) -> NDArray[np.float64]:
    """Extract a 1-based, inclusive linecut without reordering invalid bounds."""
    if matrix.ndim != 2 or matrix.size == 0:
        raise AnalysisError("尚未载入有效的二维矩阵。")
    if orientation not in ("vertical", "horizontal"):
        raise AnalysisError("linecut 方向无效。")

    rows, columns = matrix.shape
    index_limit = columns if orientation == "vertical" else rows
    range_limit = rows if orientation == "vertical" else columns
    axis_name = "列" if orientation == "vertical" else "行"
    if not 1 <= index <= index_limit:
        raise AnalysisError(f"{axis_name}编号必须在 1 到 {index_limit} 之间。")
    if start < 1 or end < 1 or start > range_limit or end > range_limit:
        raise AnalysisError(f"起止像素必须在 1 到 {range_limit} 之间。")
    if start > end:
        raise AnalysisError("起始像素不能大于终止像素。")

    if orientation == "vertical":
        return np.asarray(matrix[start - 1 : end, index - 1], dtype=np.float64)
    return np.asarray(matrix[index - 1, start - 1 : end], dtype=np.float64)


def _next_power_of_two(value: int) -> int:
    return 1 << max(0, value - 1).bit_length()


def _linear_detrend(signal: NDArray[np.float64]) -> NDArray[np.float64]:
    centered_positions = np.arange(signal.size, dtype=np.float64)
    centered_positions -= (signal.size - 1) / 2.0
    centered_signal = signal - np.mean(signal)
    denominator = float(np.dot(centered_positions, centered_positions))
    slope = 0.0 if denominator == 0.0 else float(np.dot(centered_positions, centered_signal) / denominator)
    return centered_signal - slope * centered_positions


def _candidate_indices(amplitudes: NDArray[np.float64], start_index: int) -> list[int]:
    candidates: list[int] = []
    if start_index < amplitudes.size - 1 and amplitudes[start_index] >= amplitudes[start_index + 1]:
        candidates.append(start_index)
    for index in range(max(1, start_index + 1), amplitudes.size - 1):
        if amplitudes[index] > amplitudes[index - 1] and amplitudes[index] >= amplitudes[index + 1]:
            candidates.append(index)
    if amplitudes.size > 1 and amplitudes[-1] > amplitudes[-2] and amplitudes.size - 1 >= start_index:
        candidates.append(amplitudes.size - 1)
    return candidates


def _sinusoid_explained_variance(
    detrended: NDArray[np.float64], frequency: float
) -> float:
    positions = np.arange(detrended.size, dtype=np.float64)
    phase = 2.0 * np.pi * frequency * positions
    design = np.column_stack((np.sin(phase), np.cos(phase)))
    coefficients, *_ = np.linalg.lstsq(design, detrended, rcond=None)
    fitted = design @ coefficients
    total_power = float(np.dot(detrended, detrended))
    if total_power <= 0.0:
        return 0.0
    return float(np.clip(np.dot(fitted, fitted) / total_power, 0.0, 1.0))


def _rescale_amplitudes(
    normalized_amplitudes: NDArray[np.float64], input_scale: float
) -> NDArray[np.float64]:
    if input_scale == 0.0:
        return np.zeros_like(normalized_amplitudes)
    with np.errstate(over="ignore", invalid="ignore"):
        amplitudes = normalized_amplitudes * input_scale
    limit = np.finfo(np.float64).max
    return np.nan_to_num(amplitudes, nan=0.0, posinf=limit, neginf=0.0)


def analyze_fft(signal: NDArray[np.float64], max_peaks: int = 5) -> FFTResult:
    """Analyze a spatial linecut and return robust, heuristic prominent peaks."""
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1:
        raise AnalysisError("FFT 输入必须是一维 linecut。")
    if values.size < MIN_FFT_SAMPLES:
        raise AnalysisError(f"FFT 至少需要 {MIN_FFT_SAMPLES} 个连续像素。")
    if values.size > MAX_FFT_SAMPLES:
        raise AnalysisError(
            f"FFT 最多支持 {MAX_FFT_SAMPLES:,} 个连续像素；请缩小 linecut 范围。"
        )
    if not np.all(np.isfinite(values)):
        raise AnalysisError("linecut 中存在 NaN 或无穷值。")
    if max_peaks < 1:
        raise AnalysisError("频点数量必须至少为 1。")

    input_scale = float(np.max(np.abs(values)))
    normalized = values if input_scale == 0.0 else values / input_scale
    detrended = _linear_detrend(normalized)
    warning = "样本少于 32 个像素，频率判断可信度较低。" if values.size < 32 else None
    nfft = _next_power_of_two(4 * values.size)
    window = np.hanning(values.size)
    coherent_sum = float(np.sum(window))
    if coherent_sum <= 0.0:
        raise AnalysisError("无法为当前 linecut 构造 FFT 窗函数。")

    spectrum = np.fft.rfft(detrended * window, n=nfft)
    normalized_amplitudes = np.abs(spectrum) * (2.0 / coherent_sum)
    normalized_amplitudes[0] *= 0.5
    if nfft % 2 == 0:
        normalized_amplitudes[-1] *= 0.5
    frequencies = np.fft.rfftfreq(nfft, d=1.0)
    amplitudes = _rescale_amplitudes(normalized_amplitudes, input_scale)

    # The calibrated one-sided Nyquist amplitude is not doubled, but its Hann
    # main lobe overlaps the mirrored negative-frequency lobe. Restore that
    # factor only for peak geometry so the endpoint is not hidden by bin N-1.
    detection_amplitudes = normalized_amplitudes.copy()
    if nfft % 2 == 0:
        detection_amplitudes[-1] *= 2.0

    numerical_floor = np.finfo(np.float64).eps * 32.0
    if float(np.max(np.abs(detrended))) <= numerical_floor:
        return FFTResult(frequencies, np.zeros_like(amplitudes), (), False, warning, float("inf"))

    minimum_frequency = 2.0 / values.size
    start_index = int(np.searchsorted(frequencies, minimum_frequency, side="left"))
    valid_amplitudes = detection_amplitudes[start_index:]
    positive = valid_amplitudes[valid_amplitudes > numerical_floor]
    if positive.size == 0:
        return FFTResult(frequencies, amplitudes, (), False, warning, float("inf"))

    noise_floor = max(float(np.median(positive)), numerical_floor)
    threshold_db = 10.0
    separation = max(1, int(np.ceil(2.0 * nfft / values.size)))
    total_power = float(np.sum(valid_amplitudes**2))
    candidates = _candidate_indices(detection_amplitudes, start_index)
    independent_bins = max(2, values.size // 2)
    explained_variance_threshold = min(
        0.85,
        max(0.08, 2.0 * np.log(independent_bins / 0.01) / values.size),
    )

    ranked: list[tuple[float, int, SpectralPeak]] = []
    for index in candidates:
        detection_amplitude = float(detection_amplitudes[index])
        reported_amplitude = float(amplitudes[index])
        snr_db = 20.0 * np.log10(max(detection_amplitude, numerical_floor) / noise_floor)
        left = max(start_index, index - separation)
        right = min(detection_amplitudes.size, index + separation + 1)
        local = detection_amplitudes[left:right]
        local_power_share = 0.0 if total_power == 0.0 else float(np.sum(local**2) / total_power)

        wider_left = max(start_index, index - 3 * separation)
        wider_right = min(detection_amplitudes.size, index + 3 * separation + 1)
        near_lower_boundary = index < start_index + separation
        if near_lower_boundary:
            if index + 1 >= wider_right:
                continue
            prominence_base = max(
                float(np.min(detection_amplitudes[index + 1 : wider_right])),
                numerical_floor,
            )
        elif index == detection_amplitudes.size - 1:
            # Nyquist is an endpoint, so prominence has only a left-hand basin.
            prominence_base = max(
                float(np.min(detection_amplitudes[wider_left:index])), numerical_floor
            )
        else:
            left_base = float(np.min(detection_amplitudes[wider_left:index + 1]))
            right_base = float(np.min(detection_amplitudes[index:wider_right]))
            prominence_base = max(left_base, right_base, numerical_floor)
        prominence_db = 20.0 * np.log10(
            max(detection_amplitude, numerical_floor) / prominence_base
        )
        if (
            snr_db < threshold_db
            or prominence_db < 6.0
            or local_power_share < 0.04
        ):
            continue

        frequency = float(frequencies[index])
        explained_variance = _sinusoid_explained_variance(detrended, frequency)
        candidate_variance_threshold = (
            max(0.5, explained_variance_threshold)
            if near_lower_boundary
            else explained_variance_threshold
        )
        if explained_variance < candidate_variance_threshold:
            continue

        peak = SpectralPeak(
            frequency=frequency,
            period=1.0 / frequency,
            amplitude=reported_amplitude,
            snr_db=float(snr_db),
            band_power_share=local_power_share,
            explained_variance=explained_variance,
        )
        ranked.append((detection_amplitude, index, peak))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected: list[tuple[int, SpectralPeak]] = []
    for _, index, peak in ranked:
        if any(abs(index - chosen_index) < separation for chosen_index, _ in selected):
            continue
        selected.append((index, peak))
        if len(selected) >= max_peaks:
            break

    peaks = tuple(peak for _, peak in selected)
    return FFTResult(frequencies, amplitudes, peaks, bool(peaks), warning, threshold_db)
