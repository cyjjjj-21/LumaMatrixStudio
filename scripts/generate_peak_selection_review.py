from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from luma_matrix_studio.analysis import FFTResult, analyze_fft


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "build" / "peak-selection-review.png"
REPORT = ROOT / "build" / "peak-selection-review.json"
SCALE = 2

BG = "#0d151b"
PANEL = "#121e26"
GRID = "#2a3a44"
TEXT = "#e3eaed"
MUTED = "#8ea1aa"
TRACE = "#65b7c8"
CONFIRMED = "#e2b86b"
CANDIDATE = "#65b7c8"
REFERENCE = "#d6dde0"


@dataclass(frozen=True)
class ReviewCase:
    name: str
    note: str
    signal: np.ndarray
    expected_periods: tuple[float, ...]


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size * SCALE, index=1 if bold else 0)
        except OSError:
            pass
    return ImageFont.load_default(size=size * SCALE)


def _cases() -> list[ReviewCase]:
    n = 1024
    x = np.arange(n)
    multifrequency = (
        2.0 * np.sin(2.0 * np.pi * x / 17.0)
        + 1.5 * np.sin(2.0 * np.pi * x / 43.0)
        + 1.0 * np.sin(2.0 * np.pi * x / 9.0)
        + np.random.default_rng(36).normal(scale=5.0, size=n)
    )

    n_quiet = 2048
    quiet_frequency = np.fft.rfftfreq(n_quiet)
    quiet_rng = np.random.default_rng(0)
    envelope = 0.35 + 9.65 / (1.0 + np.exp((quiet_frequency - 0.28) / 0.02))
    coefficients = (
        quiet_rng.normal(size=quiet_frequency.size)
        + 1j * quiet_rng.normal(size=quiet_frequency.size)
    ) * envelope
    coefficients[0] = 0.0
    quiet_background = np.fft.irfft(coefficients, n=n_quiet)
    quiet_x = np.arange(n_quiet)
    quiet_band = quiet_background + 0.03 * np.sin(2.0 * np.pi * 0.37 * quiet_x)

    drift = (
        0.00002 * (x - n / 2.0) ** 2
        + 1.3 * np.sin(2.0 * np.pi * x / 27.3)
        + 1.5 * np.sin(2.0 * np.pi * x / 71.5)
        + np.random.default_rng(12).normal(scale=3.0, size=n)
    )

    ar_rng = np.random.default_rng(41)
    innovations = ar_rng.normal(size=n)
    colored = np.empty(n)
    colored[0] = innovations[0]
    for index in range(1, n):
        colored[index] = 0.92 * colored[index - 1] + innovations[index]
    colored_with_period = colored + 1.75 * np.sin(2.0 * np.pi * x / 31.0)

    white = np.random.default_rng(0).normal(size=n)
    return [
        ReviewCase(
            "A  Three weak periods",
            "Low-contrast components buried in white noise",
            multifrequency,
            (17.0, 43.0, 9.0),
        ),
        ReviewCase(
            "B  Small peak in a quiet band",
            "Absolute amplitude is small; local background is much lower",
            quiet_band,
            (1.0 / 0.37,),
        ),
        ReviewCase(
            "C  Drift and non-bin periods",
            "Slow boundary trend plus two weak off-bin components",
            drift,
            (27.3, 71.5),
        ),
        ReviewCase(
            "D  Colored background",
            "AR(1) texture with one narrow periodic component",
            colored_with_period,
            (31.0,),
        ),
        ReviewCase(
            "E  Colored-noise control",
            "Negative control: correlated background without a periodic component",
            colored,
            (),
        ),
        ReviewCase(
            "F  White-noise control",
            "Negative control: no reference periodic component",
            white,
            (),
        ),
    ]


def _box(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int]) -> None:
    draw.rounded_rectangle(tuple(value * SCALE for value in xy), radius=8 * SCALE, fill=PANEL)


def _polyline(
    draw: ImageDraw.ImageDraw,
    values: np.ndarray,
    box: tuple[int, int, int, int],
    color: str,
    width: int = 1,
    low: float | None = None,
    high: float | None = None,
) -> None:
    left, top, right, bottom = box
    if low is None or high is None:
        low, high = np.percentile(values, (1.0, 99.0))
    if high <= low:
        high = low + 1.0
    indices = np.linspace(0, values.size - 1, max(2, right - left)).astype(int)
    sampled = np.clip(values[indices], low, high)
    points = []
    for offset, value in enumerate(sampled):
        px = left + offset * (right - left - 1) / max(1, sampled.size - 1)
        py = bottom - (float(value) - low) * (bottom - top) / (high - low)
        points.append((int(px * SCALE), int(py * SCALE)))
    draw.line(points, fill=color, width=width * SCALE, joint="curve")


def _draw_texture(
    image: Image.Image,
    signal: np.ndarray,
    box: tuple[int, int, int, int],
    seed: int,
) -> None:
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    segment = signal[:width]
    scale = max(float(np.std(signal)), np.finfo(float).eps)
    base = 128.0 + 11.0 * (segment - float(np.mean(signal))) / scale
    rows = []
    rng = np.random.default_rng(seed)
    for row in range(height):
        shifted = np.roll(base, int(round(1.5 * np.sin(row / 11.0))))
        rows.append(shifted + rng.normal(scale=1.5, size=width))
    texture = np.clip(np.asarray(rows), 0, 255).astype(np.uint8)
    tile = Image.fromarray(texture, mode="L").convert("RGB").resize(
        (width * SCALE, height * SCALE), Image.Resampling.NEAREST
    )
    image.paste(tile, (left * SCALE, top * SCALE))


def _draw_spectrum(
    draw: ImageDraw.ImageDraw,
    result: FFTResult,
    expected_periods: tuple[float, ...],
    box: tuple[int, int, int, int],
) -> None:
    left, top, right, bottom = box
    amplitude = np.maximum(result.amplitudes, np.finfo(float).tiny)
    db = 20.0 * np.log10(amplitude / float(np.max(amplitude)))
    db = np.clip(db, -70.0, 0.0)
    for value in (-60, -40, -20, 0):
        y = bottom - (value + 70.0) / 70.0 * (bottom - top)
        draw.line(
            [(left * SCALE, int(y * SCALE)), (right * SCALE, int(y * SCALE))],
            fill=GRID,
            width=SCALE,
        )
        draw.text(
            ((left + 4) * SCALE, int((y - 13) * SCALE)),
            f"{value} dB",
            font=_font(9),
            fill=MUTED,
        )
    _polyline(draw, db, box, TRACE, width=1, low=-70.0, high=0.0)

    def point(frequency: float, peak_db: float) -> tuple[int, int]:
        x = left + frequency / 0.5 * (right - left)
        y = bottom - (peak_db + 70.0) / 70.0 * (bottom - top)
        return int(x * SCALE), int(y * SCALE)

    for period in expected_periods:
        frequency = 1.0 / period
        x, _ = point(frequency, -70.0)
        draw.line(
            [(x, top * SCALE), (x, bottom * SCALE)],
            fill=REFERENCE,
            width=SCALE,
        )

    peak_max = float(np.max(amplitude))
    for rank, peak in enumerate(result.peaks, start=1):
        peak_db = 20.0 * np.log10(max(peak.amplitude, np.finfo(float).tiny) / peak_max)
        x, y = point(peak.frequency, peak_db)
        draw.ellipse(
            (x - 5 * SCALE, y - 5 * SCALE, x + 5 * SCALE, y + 5 * SCALE),
            fill=CONFIRMED,
            outline=BG,
            width=SCALE,
        )
        draw.text((x + 6 * SCALE, y - 18 * SCALE), f"P{rank}", font=_font(9, True), fill=CONFIRMED)

    for rank, peak in enumerate(result.candidates, start=1):
        peak_db = 20.0 * np.log10(max(peak.amplitude, np.finfo(float).tiny) / peak_max)
        x, y = point(peak.frequency, peak_db)
        radius = 6 * SCALE
        diamond = [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)]
        draw.line([*diamond, diamond[0]], fill=CANDIDATE, width=2 * SCALE)
        draw.text((x + 7 * SCALE, y + 5 * SCALE), f"C{rank}", font=_font(9, True), fill=CANDIDATE)


def _covered(result: FFTResult, period: float) -> bool:
    return any(
        abs(peak.period - period) / period <= 0.07
        for peak in (*result.peaks, *result.candidates)
    )


def main() -> None:
    cases = _cases()
    width, header, row_height, footer = 1600, 120, 255, 70
    height = header + row_height * len(cases) + footer
    image = Image.new("RGB", (width * SCALE, height * SCALE), BG)
    draw = ImageDraw.Draw(image)
    draw.text((34 * SCALE, 22 * SCALE), "Weak-texture FFT peak-selection review", font=_font(27, True), fill=TEXT)
    draw.text(
        (34 * SCALE, 66 * SCALE),
        "White lines: injected references  ·  amber circles: confirmed  ·  cyan diamonds: visible candidates",
        font=_font(14),
        fill=MUTED,
    )

    records: list[dict[str, object]] = []
    for case_index, case in enumerate(cases):
        y0 = header + case_index * row_height
        draw.text((34 * SCALE, (y0 + 10) * SCALE), case.name, font=_font(17, True), fill=TEXT)
        draw.text((34 * SCALE, (y0 + 38) * SCALE), case.note, font=_font(12), fill=MUTED)
        texture_box = (34, y0 + 70, 384, y0 + 215)
        linecut_box = (412, y0 + 70, 880, y0 + 215)
        spectrum_box = (908, y0 + 70, 1566, y0 + 215)
        for box in (texture_box, linecut_box, spectrum_box):
            _box(draw, box)
        _draw_texture(image, case.signal, texture_box, case_index)
        _polyline(draw, case.signal, linecut_box, TRACE, width=1)
        result = analyze_fft(case.signal)
        _draw_spectrum(draw, result, case.expected_periods, spectrum_box)
        draw.text((34 * SCALE, (y0 + 225) * SCALE), "texture", font=_font(10), fill=MUTED)
        draw.text((412 * SCALE, (y0 + 225) * SCALE), "linecut", font=_font(10), fill=MUTED)
        draw.text((908 * SCALE, (y0 + 225) * SCALE), "one-sided FFT · relative dB", font=_font(10), fill=MUTED)
        records.append(
            {
                "case": case.name,
                "expected_periods": list(case.expected_periods),
                "covered": [_covered(result, period) for period in case.expected_periods],
                "confirmed_periods": [peak.period for peak in result.peaks],
                "candidate_periods": [peak.period for peak in result.candidates],
            }
        )

    draw.text(
        (34 * SCALE, (height - 47) * SCALE),
        "Review rule: reference peaks should be labeled when they stand above their local band; the noise control should remain unlabeled.",
        font=_font(12),
        fill=MUTED,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.resize((width, height), Image.Resampling.LANCZOS).save(OUTPUT)
    REPORT.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(OUTPUT)
    print(REPORT)
    failed = any(
        (record["expected_periods"] and not all(record["covered"]))
        or (
            not record["expected_periods"]
            and (record["confirmed_periods"] or record["candidate_periods"])
        )
        for record in records
    )
    if failed:
        raise SystemExit("Peak-selection review failed; inspect the generated PNG and JSON.")


if __name__ == "__main__":
    main()
