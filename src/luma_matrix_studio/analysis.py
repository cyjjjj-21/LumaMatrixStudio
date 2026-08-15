from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import NDArray


Orientation = Literal["vertical", "horizontal"]
MIN_FFT_SAMPLES = 16
MAX_FFT_SAMPLES = 262_144
MAX_REGRESSION_CANDIDATES = 64
MIN_2D_SIDE = 32
MAX_2D_ROI_CELLS = 8_388_608
MAX_2D_DISPLAY_SIDE = 1024
MAX_LOCAL_TILES = 1024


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
    prominence_db: float = 0.0
    local_snr_db: float = 0.0


@dataclass(frozen=True)
class FFTResult:
    frequencies: NDArray[np.float64]
    amplitudes: NDArray[np.float64]
    peaks: tuple[SpectralPeak, ...]
    is_periodic: bool
    warning: str | None
    threshold_db: float
    candidates: tuple[SpectralPeak, ...] = ()


@dataclass(frozen=True)
class SpectralPeak2D:
    fx: float
    fy: float
    period: float
    frequency_angle_deg: float
    stripe_angle_deg: float
    snr_db: float
    band_power_share: float


@dataclass(frozen=True)
class FFT2DResult:
    spectrum_db: NDArray[np.float32]
    fx: NDArray[np.float64]
    fy: NDArray[np.float64]
    peaks: tuple[SpectralPeak2D, ...]
    is_periodic: bool
    warning: str | None


@dataclass(frozen=True)
class AutocorrelationPeak:
    dx: int
    dy: int
    distance: float
    angle_deg: float
    correlation: float


@dataclass(frozen=True)
class Autocorrelation2DResult:
    correlation: NDArray[np.float32]
    dx: NDArray[np.float64]
    dy: NDArray[np.float64]
    peaks: tuple[AutocorrelationPeak, ...]
    warning: str | None


@dataclass(frozen=True)
class LocalTextureResult:
    periods: NDArray[np.float32]
    stripe_angles_deg: NDArray[np.float32]
    confidences: NDArray[np.float32]
    x_centers: NDArray[np.float64]
    y_centers: NDArray[np.float64]
    window_size: int
    step: int
    valid_fraction: float
    warning: str | None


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


def _local_background(
    amplitudes: NDArray[np.float64],
    index: int,
    start_index: int,
    separation: int,
    fallback: float,
) -> float:
    """Estimate the nearby spectral floor without including the peak main lobe."""
    outer = 12 * separation
    inner = 2 * separation
    left = amplitudes[max(start_index, index - outer) : max(start_index, index - inner)]
    right = amplitudes[
        min(amplitudes.size, index + inner + 1) : min(amplitudes.size, index + outer + 1)
    ]
    left = left[np.isfinite(left) & (left > 0.0)]
    right = right[np.isfinite(right) & (right > 0.0)]
    estimates = [
        float(np.median(sideband))
        for sideband in (left, right)
        if sideband.size >= 3
    ]
    if not estimates:
        return fallback
    # The higher sideband follows a sloped colored-noise floor instead of
    # treating its quieter side as the baseline for a false narrow peak.
    return max(*estimates, np.finfo(np.float64).eps * 32.0)


def analyze_fft(
    signal: NDArray[np.float64],
    max_peaks: int = 5,
    cancelled: Callable[[], bool] | None = None,
) -> FFTResult:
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
    _check_cancelled(cancelled)

    input_scale = float(np.max(np.abs(values)))
    normalized = values if input_scale == 0.0 else values / input_scale
    detrended = _linear_detrend(normalized)
    lag_denominator = float(np.dot(detrended[:-1], detrended[:-1]))
    lag_one = (
        0.0
        if lag_denominator <= 0.0
        else float(np.dot(detrended[1:], detrended[:-1]) / lag_denominator)
    )
    lag_one = float(np.clip(lag_one, -0.9, 0.9))
    prewhitened = detrended[1:] - lag_one * detrended[:-1]
    warning = "样本少于 32 个像素，频率判断可信度较低。" if values.size < 32 else None
    nfft = _next_power_of_two(4 * values.size)
    window = np.hanning(values.size)
    coherent_sum = float(np.sum(window))
    if coherent_sum <= 0.0:
        raise AnalysisError("无法为当前 linecut 构造 FFT 窗函数。")

    spectrum = np.fft.rfft(detrended * window, n=nfft)
    _check_cancelled(cancelled)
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

    prewhitened_window = np.hanning(prewhitened.size)
    prewhitened_coherent_sum = float(np.sum(prewhitened_window))
    prewhitened_spectrum = np.fft.rfft(
        prewhitened * prewhitened_window,
        n=nfft,
    )
    prewhitened_detection = np.abs(prewhitened_spectrum) * (
        2.0 / prewhitened_coherent_sum
    )
    prewhitened_detection[0] *= 0.5
    if nfft % 2 == 0:
        prewhitened_detection[-1] *= 2.0
    _check_cancelled(cancelled)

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
    prewhitened_positive = prewhitened_detection[start_index:]
    prewhitened_positive = prewhitened_positive[
        prewhitened_positive > numerical_floor
    ]
    prewhitened_noise_floor = (
        noise_floor
        if prewhitened_positive.size == 0
        else max(float(np.median(prewhitened_positive)), numerical_floor)
    )
    threshold_db = 10.0
    separation = max(1, int(np.ceil(2.0 * nfft / values.size)))
    total_power = float(np.sum(valid_amplitudes**2))
    candidates = _candidate_indices(detection_amplitudes, start_index)
    independent_bins = max(2, values.size // 2)
    explained_variance_threshold = min(
        0.85,
        max(0.08, 2.0 * np.log(independent_bins / 0.01) / values.size),
    )

    # The confirmed layer retains the conservative historical gates. The
    # candidate layer is calibrated for narrow peaks that are visually clear
    # in the log spectrum but explain too little variance to prove periodicity.
    candidate_snr_threshold_db = max(
        10.0,
        10.0
        * np.log10(
            np.log(max(2, independent_bins) / 3.0e-5) / np.log(2.0)
        ),
    )
    candidate_leakage_floor = max(1.0e-8, 0.1 / values.size)
    strict_shortlist: list[tuple[float, int, SpectralPeak, float]] = []
    visible_ranked: list[tuple[float, int, SpectralPeak]] = []
    for candidate_position, index in enumerate(candidates):
        if candidate_position % 64 == 0:
            _check_cancelled(cancelled)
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
        frequency = float(frequencies[index])
        cycles_in_line = frequency * values.size
        local_floor = _local_background(
            detection_amplitudes,
            index,
            start_index,
            separation,
            noise_floor,
        )
        local_snr_db = 20.0 * np.log10(
            max(detection_amplitude, numerical_floor) / local_floor
        )
        prewhitened_amplitude = float(prewhitened_detection[index])
        prewhitened_floor = _local_background(
            prewhitened_detection,
            index,
            start_index,
            separation,
            prewhitened_noise_floor,
        )
        prewhitened_local_snr_db = 20.0 * np.log10(
            max(prewhitened_amplitude, numerical_floor) / prewhitened_floor
        )
        robust_local_snr_db = min(local_snr_db, prewhitened_local_snr_db)
        if near_lower_boundary:
            strict_variance_threshold = max(0.8, explained_variance_threshold)
        elif cycles_in_line < 8.0:
            strict_variance_threshold = max(0.5, explained_variance_threshold)
        else:
            strict_variance_threshold = explained_variance_threshold
        peak = SpectralPeak(
            frequency=frequency,
            period=1.0 / frequency,
            amplitude=reported_amplitude,
            snr_db=float(snr_db),
            band_power_share=local_power_share,
            explained_variance=0.0,
            prominence_db=float(prominence_db),
            local_snr_db=float(local_snr_db),
        )
        strict_local_threshold = candidate_snr_threshold_db + (
            3.0 if near_lower_boundary else 0.0
        )
        passes_cheap_strict_gates = (
            snr_db >= threshold_db
            and (values.size < 64 or robust_local_snr_db >= strict_local_threshold)
            and prominence_db >= 6.0
            and local_power_share >= 0.04
        )
        if passes_cheap_strict_gates:
            strict_shortlist.append(
                (detection_amplitude, index, peak, strict_variance_threshold)
            )

        boundary_penalty = 3.0 if near_lower_boundary else 0.0
        is_visible_candidate = (
            values.size >= 64
            and cycles_in_line >= 8.0
            and robust_local_snr_db >= candidate_snr_threshold_db + boundary_penalty
            and prominence_db >= 8.0
            and local_power_share >= candidate_leakage_floor
        )
        if is_visible_candidate:
            visibility_score = (
                min(max(snr_db, 0.0), 20.0)
                + 2.0 * min(robust_local_snr_db, 35.0)
                + min(prominence_db, 30.0)
            )
            visible_ranked.append((float(visibility_score), index, peak))

    # Regress only a bounded, main-lobe-deduplicated shortlist. This keeps the
    # worst case linearithmic in N instead of regressing every noise maximum.
    strict_shortlist.sort(key=lambda item: (-item[0], item[1]))
    regression_shortlist: list[tuple[int, SpectralPeak, float]] = []
    for _, index, peak, variance_threshold in strict_shortlist:
        if any(
            abs(index - chosen_index) < separation
            for chosen_index, _, _ in regression_shortlist
        ):
            continue
        regression_shortlist.append((index, peak, variance_threshold))
        if len(regression_shortlist) >= MAX_REGRESSION_CANDIDATES:
            break

    confirmed_ranked: list[tuple[float, int, SpectralPeak]] = []
    for index, peak, variance_threshold in regression_shortlist:
        _check_cancelled(cancelled)
        explained_variance = _sinusoid_explained_variance(
            prewhitened,
            peak.frequency,
        )
        if explained_variance < variance_threshold:
            continue
        confirmed_peak = SpectralPeak(
            frequency=peak.frequency,
            period=peak.period,
            amplitude=peak.amplitude,
            snr_db=peak.snr_db,
            band_power_share=peak.band_power_share,
            explained_variance=explained_variance,
            prominence_db=peak.prominence_db,
            local_snr_db=peak.local_snr_db,
        )
        confirmed_ranked.append((peak.amplitude, index, confirmed_peak))

    confirmed_ranked.sort(key=lambda item: (-item[0], item[1]))
    visible_ranked.sort(key=lambda item: (-item[0], item[1]))
    selected_confirmed: list[tuple[int, SpectralPeak]] = []
    for _, index, peak in confirmed_ranked:
        if any(
            abs(index - chosen_index) < separation
            for chosen_index, _ in selected_confirmed
        ):
            continue
        selected_confirmed.append((index, peak))
        if len(selected_confirmed) >= max_peaks:
            break

    selected_candidates: list[tuple[int, SpectralPeak]] = []
    remaining = max_peaks - len(selected_confirmed)
    if remaining > 0:
        for _, index, peak in visible_ranked:
            chosen = (*selected_confirmed, *selected_candidates)
            if any(abs(index - chosen_index) < 3 * separation for chosen_index, _ in chosen):
                continue
            selected_candidates.append((index, peak))
            if len(selected_candidates) >= remaining:
                break

    peaks = tuple(peak for _, peak in selected_confirmed)
    visible_candidates = tuple(peak for _, peak in selected_candidates)
    return FFTResult(
        frequencies,
        amplitudes,
        peaks,
        bool(peaks),
        warning,
        threshold_db,
        visible_candidates,
    )


def extract_roi(
    matrix: NDArray[np.float64], left: int, top: int, right: int, bottom: int
) -> NDArray[np.float64]:
    """Return a 1-based, inclusive rectangular view into the original matrix."""
    values = np.asarray(matrix)
    if values.ndim != 2 or values.size == 0:
        raise AnalysisError("尚未载入有效的二维矩阵。")
    rows, columns = values.shape
    if left > right or top > bottom:
        raise AnalysisError("ROI 的左边界不能大于右边界，上边界不能大于下边界。")
    if not (1 <= left <= right <= columns and 1 <= top <= bottom <= rows):
        raise AnalysisError(f"ROI 必须位于图像范围内（列 1–{columns}，行 1–{rows}）。")
    return values[top - 1 : bottom, left - 1 : right]


def _check_cancelled(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise AnalysisError("分析已取消。")


def _validate_2d(values: NDArray[np.float64], *, purpose: str) -> tuple[int, int]:
    if values.ndim != 2 or values.size == 0:
        raise AnalysisError(f"{purpose} 输入必须是非空二维 ROI。")
    height, width = values.shape
    if height < MIN_2D_SIDE or width < MIN_2D_SIDE:
        raise AnalysisError(
            f"{purpose} 的 ROI 宽和高都至少需要 {MIN_2D_SIDE} 个像素。"
        )
    if values.size > MAX_2D_ROI_CELLS:
        raise AnalysisError(
            f"二维 ROI 最多支持 {MAX_2D_ROI_CELLS:,} 个像素；请缩小分析范围。"
        )
    if not np.all(np.isfinite(values)):
        raise AnalysisError("ROI 中存在 NaN 或无穷值。")
    return height, width


def _prepare_2d(
    values: NDArray[np.float64], cancelled: Callable[[], bool] | None
) -> tuple[NDArray[np.float32], str | None]:
    """Scale, remove a fitted plane, and apply a separable Hann window."""
    _check_cancelled(cancelled)
    source = np.asarray(values, dtype=np.float64)
    height, width = source.shape
    input_scale = float(np.max(np.abs(source)))
    if input_scale == 0.0:
        return np.zeros(source.shape, dtype=np.float32), "ROI 为常量，无法识别周期。"

    work = np.asarray(source / input_scale, dtype=np.float32)
    mean = float(np.mean(work, dtype=np.float64))
    x = np.arange(width, dtype=np.float32) - np.float32((width - 1) / 2.0)
    y = np.arange(height, dtype=np.float32) - np.float32((height - 1) / 2.0)
    column_profile = np.mean(work, axis=0, dtype=np.float64) - mean
    row_profile = np.mean(work, axis=1, dtype=np.float64) - mean
    x_denominator = float(np.dot(x.astype(np.float64), x.astype(np.float64)))
    y_denominator = float(np.dot(y.astype(np.float64), y.astype(np.float64)))
    x_slope = 0.0 if x_denominator == 0.0 else float(np.dot(column_profile, x) / x_denominator)
    y_slope = 0.0 if y_denominator == 0.0 else float(np.dot(row_profile, y) / y_denominator)
    work -= np.float32(mean)
    work -= np.float32(y_slope) * y[:, None]
    work -= np.float32(x_slope) * x[None, :]
    _check_cancelled(cancelled)

    variation = float(np.max(np.abs(work)))
    if variation <= np.finfo(np.float32).eps * 64.0:
        return np.zeros(source.shape, dtype=np.float32), "ROI 为常量或近常量，无法识别周期。"
    work *= np.hanning(height).astype(np.float32)[:, None]
    work *= np.hanning(width).astype(np.float32)[None, :]
    return work, None


def _power_spectrum(
    prepared: NDArray[np.float32], cancelled: Callable[[], bool] | None
) -> NDArray[np.float32]:
    _check_cancelled(cancelled)
    spectrum = np.fft.rfft2(prepared)
    _check_cancelled(cancelled)
    power = np.asarray(spectrum.real * spectrum.real + spectrum.imag * spectrum.imag, dtype=np.float32)
    del spectrum
    return np.fft.fftshift(power, axes=0)


def _detect_spectral_peaks(
    power: NDArray[np.float32], image_shape: tuple[int, int], max_peaks: int
) -> tuple[SpectralPeak2D, ...]:
    height, width = image_shape
    fy_axis = np.fft.fftshift(np.fft.fftfreq(height))
    fx_axis = np.fft.rfftfreq(width)
    flat = power.ravel()
    if flat.size == 0 or float(np.max(flat)) <= np.finfo(np.float32).tiny:
        return ()

    sample_step = max(1, flat.size // 250_000)
    sample = flat[::sample_step]
    positive = sample[sample > np.finfo(np.float32).tiny]
    noise_floor = max(float(np.median(positive)) if positive.size else 0.0, np.finfo(np.float32).tiny)
    total_power = max(float(np.sum(power, dtype=np.float64)), np.finfo(np.float64).tiny)
    candidate_count = min(flat.size, max(512, max_peaks * 128))
    candidate_indices = np.argpartition(flat, flat.size - candidate_count)[-candidate_count:]
    candidate_indices = candidate_indices[np.argsort(flat[candidate_indices])[::-1]]
    min_share = max(0.008, 32.0 / max(1, power.size))
    independent_bins = max(2, power.size)
    # For exponential FFT-bin power, this family-wise threshold keeps the
    # chance that any independent noise bin crosses the gate near 1e-4.
    fap_ratio = np.log(independent_bins / 1.0e-4) / np.log(2.0)
    snr_threshold_db = max(12.0, 10.0 * np.log10(fap_ratio))

    ranked: list[tuple[float, int, int, SpectralPeak2D]] = []
    for flat_index in candidate_indices:
        iy, ix = np.unravel_index(int(flat_index), power.shape)
        fx = float(fx_axis[ix])
        fy = float(fy_axis[iy])
        cycles = np.hypot(fx * width, fy * height)
        if cycles < 2.0:
            continue
        # rfft already removes the general conjugate. On the self-conjugate
        # x axes, retain only one member of the +/-fy pair.
        is_self_conjugate_x = ix == 0 or (width % 2 == 0 and ix == power.shape[1] - 1)
        is_y_nyquist = height % 2 == 0 and iy == 0
        if is_self_conjugate_x and fy < 0.0 and not is_y_nyquist:
            continue
        y0, y1 = max(0, iy - 2), min(power.shape[0], iy + 3)
        x0, x1 = max(0, ix - 2), min(power.shape[1], ix + 3)
        local = power[y0:y1, x0:x1]
        peak_power = float(power[iy, ix])
        if peak_power < float(np.max(local)):
            continue
        band_share = float(np.sum(local, dtype=np.float64) / total_power)
        snr_db = 10.0 * np.log10(max(peak_power, np.finfo(np.float32).tiny) / noise_floor)
        if snr_db < snr_threshold_db or band_share < min_share:
            continue

        def parabolic_offset(lower: float, center: float, upper: float) -> float:
            lower_log = np.log(max(lower, np.finfo(np.float32).tiny))
            center_log = np.log(max(center, np.finfo(np.float32).tiny))
            upper_log = np.log(max(upper, np.finfo(np.float32).tiny))
            denominator = lower_log - 2.0 * center_log + upper_log
            if abs(denominator) <= np.finfo(np.float64).eps:
                return 0.0
            return float(np.clip(0.5 * (lower_log - upper_log) / denominator, -0.5, 0.5))

        refined_fx = fx
        refined_fy = fy
        if 0 < ix < power.shape[1] - 1:
            refined_fx += parabolic_offset(
                float(power[iy, ix - 1]), peak_power, float(power[iy, ix + 1])
            ) / width
        if 0 < iy < power.shape[0] - 1:
            refined_fy += parabolic_offset(
                float(power[iy - 1, ix]), peak_power, float(power[iy + 1, ix])
            ) / height

        frequency = float(np.hypot(refined_fx, refined_fy))
        if frequency <= 0.0:
            continue
        frequency_angle = float(np.degrees(np.arctan2(refined_fy, refined_fx)) % 180.0)
        peak = SpectralPeak2D(
            fx=refined_fx,
            fy=refined_fy,
            period=1.0 / frequency,
            frequency_angle_deg=frequency_angle,
            stripe_angle_deg=(frequency_angle + 90.0) % 180.0,
            snr_db=float(snr_db),
            band_power_share=band_share,
        )
        ranked.append((peak_power, iy, ix, peak))

    ranked.sort(key=lambda item: -item[0])
    selected: list[tuple[int, int, SpectralPeak2D]] = []
    for _, iy, ix, peak in ranked:
        if any(
            min(abs(iy - chosen_y), power.shape[0] - abs(iy - chosen_y)) <= 2
            and abs(ix - chosen_x) <= 2
            for chosen_y, chosen_x, _ in selected
        ):
            continue
        selected.append((iy, ix, peak))
        if len(selected) >= max_peaks:
            break
    return tuple(item[2] for item in selected)


def _display_view(
    values: NDArray[np.float32], x_axis: NDArray[np.float64], y_axis: NDArray[np.float64]
) -> tuple[NDArray[np.float32], NDArray[np.float64], NDArray[np.float64]]:
    y_step = max(1, int(np.ceil(values.shape[0] / MAX_2D_DISPLAY_SIDE)))
    x_step = max(1, int(np.ceil(values.shape[1] / MAX_2D_DISPLAY_SIDE)))
    return values[::y_step, ::x_step].copy(), x_axis[::x_step], y_axis[::y_step]


def analyze_fft2d(
    roi: NDArray[np.float64],
    max_peaks: int = 5,
    cancelled: Callable[[], bool] | None = None,
) -> FFT2DResult:
    """Analyze periodic structure inside one caller-selected rectangular ROI."""
    values = np.asarray(roi)
    height, width = _validate_2d(values, purpose="二维 FFT")
    if max_peaks < 1:
        raise AnalysisError("频点数量必须至少为 1。")
    prepared, warning = _prepare_2d(values, cancelled)
    if warning is not None:
        fx = np.fft.rfftfreq(width)
        fy = np.fft.fftshift(np.fft.fftfreq(height))
        empty = np.zeros((height, width // 2 + 1), dtype=np.float32)
        display, display_fx, display_fy = _display_view(empty, fx, fy)
        return FFT2DResult(display, display_fx, display_fy, (), False, warning)

    power = _power_spectrum(prepared, cancelled)
    del prepared
    _check_cancelled(cancelled)
    peaks = _detect_spectral_peaks(power, (height, width), max_peaks)
    _check_cancelled(cancelled)
    spectrum_db = np.asarray(10.0 * np.log10(power + np.finfo(np.float32).tiny), dtype=np.float32)
    del power
    finite = spectrum_db[np.isfinite(spectrum_db)]
    if finite.size:
        floor = float(np.percentile(finite, 5.0))
        ceiling = float(np.max(finite))
        spectrum_db = np.clip(spectrum_db, max(floor, ceiling - 80.0), ceiling)
    display, display_fx, display_fy = _display_view(
        spectrum_db, np.fft.rfftfreq(width), np.fft.fftshift(np.fft.fftfreq(height))
    )
    return FFT2DResult(display, display_fx, display_fy, peaks, bool(peaks), warning)


def analyze_autocorrelation2d(
    roi: NDArray[np.float64],
    max_peaks: int = 5,
    cancelled: Callable[[], bool] | None = None,
) -> Autocorrelation2DResult:
    """Return normalized circular 2D autocorrelation for the selected ROI."""
    values = np.asarray(roi)
    height, width = _validate_2d(values, purpose="二维自相关")
    if max_peaks < 1:
        raise AnalysisError("位移峰数量必须至少为 1。")
    prepared, warning = _prepare_2d(values, cancelled)
    if warning is not None:
        empty = np.zeros((height, width), dtype=np.float32)
        dx = np.fft.fftshift(np.fft.fftfreq(width) * width)
        dy = np.fft.fftshift(np.fft.fftfreq(height) * height)
        display, display_dx, display_dy = _display_view(empty, dx, dy)
        return Autocorrelation2DResult(display, display_dx, display_dy, (), warning)

    _check_cancelled(cancelled)
    spectrum = np.fft.rfft2(prepared)
    _check_cancelled(cancelled)
    power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
    del spectrum, prepared
    _check_cancelled(cancelled)
    correlation = np.asarray(np.fft.irfft2(power, s=(height, width)), dtype=np.float32)
    del power
    correlation = np.fft.fftshift(correlation)
    center_value = float(correlation[height // 2, width // 2])
    if center_value > np.finfo(np.float32).tiny:
        correlation /= center_value
    _check_cancelled(cancelled)

    dx_axis = np.fft.fftshift(np.fft.fftfreq(width) * width)
    dy_axis = np.fft.fftshift(np.fft.fftfreq(height) * height)
    flat = correlation.ravel()
    candidate_count = min(flat.size, max(1024, max_peaks * 256))
    candidate_indices = np.argpartition(flat, flat.size - candidate_count)[-candidate_count:]
    candidate_indices = candidate_indices[np.argsort(flat[candidate_indices])[::-1]]
    selected: list[tuple[int, int, AutocorrelationPeak]] = []
    for flat_index in candidate_indices:
        iy, ix = np.unravel_index(int(flat_index), correlation.shape)
        dx = int(round(float(dx_axis[ix])))
        dy = int(round(float(dy_axis[iy])))
        distance = float(np.hypot(dx, dy))
        if distance < 2.0 or dy < 0 or (dy == 0 and dx <= 0):
            continue
        value = float(correlation[iy, ix])
        if value < 0.15:
            continue
        y0, y1 = max(0, iy - 2), min(height, iy + 3)
        x0, x1 = max(0, ix - 2), min(width, ix + 3)
        if value < float(np.max(correlation[y0:y1, x0:x1])):
            continue
        if any(abs(dx - item.dx) <= 2 and abs(dy - item.dy) <= 2 for _, _, item in selected):
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)) % 360.0)
        selected.append((iy, ix, AutocorrelationPeak(dx, dy, distance, angle, value)))
        if len(selected) >= max_peaks:
            break

    display, display_dx, display_dy = _display_view(correlation, dx_axis, dy_axis)
    return Autocorrelation2DResult(
        display,
        display_dx,
        display_dy,
        tuple(item[2] for item in selected),
        warning,
    )


def analyze_local_texture(
    roi: NDArray[np.float64],
    window_size: int = 128,
    step: int | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> LocalTextureResult:
    """Estimate dominant local period, stripe direction, and confidence per tile."""
    values = np.asarray(roi)
    height, width = _validate_2d(values, purpose="局部纹理")
    if window_size < MIN_2D_SIDE:
        raise AnalysisError(f"局部窗口至少需要 {MIN_2D_SIDE}×{MIN_2D_SIDE} 像素。")
    if window_size > min(height, width):
        raise AnalysisError("局部窗口不能大于 ROI 的宽或高。")
    actual_step = window_size // 2 if step is None else step
    if actual_step < 1:
        raise AnalysisError("局部纹理步长必须大于 0。")

    def starts(length: int, stride: int) -> list[int]:
        result = list(range(0, length - window_size + 1, stride))
        last = length - window_size
        if not result or result[-1] != last:
            result.append(last)
        return result

    x_starts = starts(width, actual_step)
    y_starts = starts(height, actual_step)
    if len(x_starts) * len(y_starts) > MAX_LOCAL_TILES:
        raise AnalysisError(
            f"局部窗口数量超过 {MAX_LOCAL_TILES:,}；请增大窗口或步长。"
        )

    shape = (len(y_starts), len(x_starts))
    periods = np.full(shape, np.nan, dtype=np.float32)
    angles = np.full(shape, np.nan, dtype=np.float32)
    confidences = np.zeros(shape, dtype=np.float32)
    for row, y0 in enumerate(y_starts):
        _check_cancelled(cancelled)
        for column, x0 in enumerate(x_starts):
            _check_cancelled(cancelled)
            tile = values[y0 : y0 + window_size, x0 : x0 + window_size]
            prepared, warning = _prepare_2d(tile, cancelled)
            if warning is not None:
                continue
            power = _power_spectrum(prepared, cancelled)
            peaks = _detect_spectral_peaks(power, tile.shape, 1)
            if not peaks:
                continue
            peak = peaks[0]
            confidence = min(1.0, max(0.0, (peak.snr_db - 10.0) / 30.0))
            confidence *= min(1.0, peak.band_power_share / 0.2)
            if confidence < 0.15:
                continue
            periods[row, column] = np.float32(peak.period)
            angles[row, column] = np.float32(peak.stripe_angle_deg)
            confidences[row, column] = np.float32(confidence)

    valid = np.isfinite(periods)
    valid_fraction = float(np.mean(valid))
    warning = None if np.any(valid) else "没有局部窗口达到可靠性阈值；无效区域以透明显示。"
    x_centers = np.asarray(x_starts, dtype=np.float64) + window_size / 2.0
    y_centers = np.asarray(y_starts, dtype=np.float64) + window_size / 2.0
    return LocalTextureResult(
        periods,
        angles,
        confidences,
        x_centers,
        y_centers,
        window_size,
        actual_step,
        valid_fraction,
        warning,
    )
