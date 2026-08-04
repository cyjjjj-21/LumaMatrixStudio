from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    size = 1024
    scale = 4
    canvas = Image.new("RGBA", (size * scale, size * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    box = tuple(value * scale for value in (20, 20, size - 20, size - 20))
    draw.rounded_rectangle(box, radius=180 * scale, fill="#17212A")

    margin = 218
    span = size - 2 * margin
    for step in range(5):
        offset = margin + span * step / 4
        draw.line(
            [(margin * scale, offset * scale), ((size - margin) * scale, offset * scale)],
            fill="#2A3641",
            width=7 * scale,
        )
        draw.line(
            [(offset * scale, margin * scale), (offset * scale, (size - margin) * scale)],
            fill="#2A3641",
            width=7 * scale,
        )

    points = []
    for point in range(241):
        x = margin + span * point / 240
        y = size / 2 + math.sin(point / 240 * math.tau * 2) * 118
        points.append((x * scale, y * scale))
    draw.line(points, fill="#65B7C8", width=34 * scale, joint="curve")

    target = Path(__file__).resolve().parents[1] / "assets" / "icon.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.resize((size, size), Image.Resampling.LANCZOS).save(target, optimize=True)
    print(target)


if __name__ == "__main__":
    main()

