from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from numpy.typing import NDArray


MAX_FILE_BYTES = 512 * 1024 * 1024
MAX_CELLS = 4096 * 4096
MAX_COLUMNS = 100_000
MAX_ROW_CHARACTERS = 8_000_000
CancelCheck = Callable[[], bool]


class MatrixLoadError(ValueError):
    """A user-correctable CSV matrix error."""


def _file_state(path: Path) -> tuple[int, int]:
    try:
        stat = path.stat()
    except OSError as exc:
        raise MatrixLoadError(f"无法读取文件信息：{exc}") from exc
    if stat.st_size == 0:
        raise MatrixLoadError("CSV 文件为空。")
    if stat.st_size > MAX_FILE_BYTES:
        raise MatrixLoadError(
            f"文件大小超过安全上限 {MAX_FILE_BYTES // (1024 * 1024)} MiB。"
        )
    return stat.st_size, stat.st_mtime_ns


def _detect_encoding(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            prefix = handle.read(4)
    except OSError as exc:
        raise MatrixLoadError(f"无法读取文件：{exc}") from exc
    return "utf-16" if prefix.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"


def _detect_delimiter(path: Path, encoding: str) -> str:
    try:
        with path.open("r", encoding=encoding, newline="") as handle:
            sample = handle.read(32768)
    except UnicodeDecodeError as exc:
        raise MatrixLoadError("文件编码无法识别；请使用 UTF-8 或带 BOM 的 UTF-16 CSV。") from exc
    except OSError as exc:
        raise MatrixLoadError(f"无法读取文件：{exc}") from exc
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        return ","


def _iter_rows(path: Path, encoding: str, delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """Yield physical CSV rows while rejecting pathological row width early."""
    try:
        with path.open("r", encoding=encoding, newline="") as handle:
            for line_number, line in enumerate(handle, start=1):
                if len(line) > MAX_ROW_CHARACTERS:
                    raise MatrixLoadError(
                        f"第 {line_number} 行过长；单行最多 {MAX_ROW_CHARACTERS:,} 个字符。"
                    )
                # Numeric matrix cells may be quoted, but embedded newlines are
                # deliberately unsupported so a row cannot grow without bound.
                if line.count(delimiter) + 1 > MAX_COLUMNS:
                    raise MatrixLoadError(
                        f"第 {line_number} 行超过 {MAX_COLUMNS:,} 列的安全上限。"
                    )
                try:
                    row = next(
                        csv.reader(
                            [line],
                            delimiter=delimiter,
                            skipinitialspace=True,
                            strict=True,
                        )
                    )
                except csv.Error as exc:
                    raise MatrixLoadError(f"第 {line_number} 行不是有效的 CSV：{exc}") from exc
                yield line_number, row
    except UnicodeDecodeError as exc:
        raise MatrixLoadError("文件编码无法识别；请使用 UTF-8 或带 BOM 的 UTF-16 CSV。") from exc
    except OSError as exc:
        raise MatrixLoadError(f"无法读取文件：{exc}") from exc


def _scan_matrix(
    path: Path,
    encoding: str,
    delimiter: str,
    destination: NDArray[np.float64] | None = None,
    cancelled: CancelCheck | None = None,
) -> tuple[int, int]:
    row_count = 0
    expected_columns: int | None = None
    pending_blank_line: int | None = None

    for line_number, row in _iter_rows(path, encoding, delimiter):
        if cancelled is not None and cancelled():
            raise MatrixLoadError("操作已取消。")
        if not row or all(not cell.strip() for cell in row):
            if row_count and pending_blank_line is None:
                pending_blank_line = line_number
            continue
        if pending_blank_line is not None:
            raise MatrixLoadError(
                f"第 {pending_blank_line} 行为空行；矩阵数据中间不能缺少整行。"
            )

        if expected_columns is None:
            expected_columns = len(row)
            if expected_columns > MAX_COLUMNS:
                raise MatrixLoadError(f"矩阵超过 {MAX_COLUMNS:,} 列的安全上限。")
        elif len(row) != expected_columns:
            raise MatrixLoadError(
                f"第 {line_number} 行有 {len(row)} 列，预期 {expected_columns} 列；矩阵必须为规则矩形。"
            )

        if destination is not None:
            if row_count >= destination.shape[0] or len(row) != destination.shape[1]:
                raise MatrixLoadError("文件在读取过程中发生变化，请重新载入。")

        for column_number, cell in enumerate(row, start=1):
            if column_number % 1024 == 0 and cancelled is not None and cancelled():
                raise MatrixLoadError("操作已取消。")
            value_text = cell.strip()
            if not value_text:
                raise MatrixLoadError(f"第 {line_number} 行第 {column_number} 列为空。")
            try:
                value = float(value_text)
            except ValueError as exc:
                raise MatrixLoadError(
                    f"第 {line_number} 行第 {column_number} 列不是数字：{value_text!r}。"
                ) from exc
            if not np.isfinite(value):
                raise MatrixLoadError(
                    f"第 {line_number} 行第 {column_number} 列不是有限数值。"
                )
            if destination is not None:
                destination[row_count, column_number - 1] = value

        row_count += 1
        if expected_columns and row_count * expected_columns > MAX_CELLS:
            raise MatrixLoadError(
                f"矩阵超过安全上限 {MAX_CELLS:,} 个像素；请先裁剪或拆分数据。"
            )
        pending_blank_line = None

    if row_count == 0 or expected_columns is None:
        raise MatrixLoadError("CSV 中没有可用的数值矩阵。")
    return row_count, expected_columns


def load_csv_matrix(
    path: str | Path, cancelled: CancelCheck | None = None
) -> NDArray[np.float64]:
    """Validate in one streaming pass, then fill one preallocated array."""
    csv_path = Path(path)
    if csv_path.suffix.lower() not in {".csv", ".txt"}:
        raise MatrixLoadError("请选择 .csv 文件（也接受逗号分隔的 .txt 文件）。")

    initial_state = _file_state(csv_path)
    if cancelled is not None and cancelled():
        raise MatrixLoadError("操作已取消。")
    encoding = _detect_encoding(csv_path)
    delimiter = _detect_delimiter(csv_path, encoding)
    rows, columns = _scan_matrix(csv_path, encoding, delimiter, cancelled=cancelled)
    if _file_state(csv_path) != initial_state:
        raise MatrixLoadError("文件在读取过程中发生变化，请重新载入。")
    if cancelled is not None and cancelled():
        raise MatrixLoadError("操作已取消。")

    try:
        matrix = np.empty((rows, columns), dtype=np.float64)
    except (MemoryError, ValueError) as exc:
        raise MatrixLoadError("内存不足，无法创建该尺寸的矩阵。") from exc
    filled_shape = _scan_matrix(
        csv_path,
        encoding,
        delimiter,
        matrix,
        cancelled=cancelled,
    )
    if filled_shape != (rows, columns) or _file_state(csv_path) != initial_state:
        raise MatrixLoadError("文件在读取过程中发生变化，请重新载入。")
    return matrix


def display_levels(matrix: NDArray[np.float64]) -> tuple[float, float, bool]:
    """Return finite display levels and whether a non-8-bit matrix was auto-mapped."""
    minimum = float(np.min(matrix))
    maximum = float(np.max(matrix))
    if minimum >= 0.0 and maximum <= 255.0:
        return 0.0, 255.0, False
    if minimum == maximum:
        if minimum == 0.0:
            return -1.0, 1.0, True
        if minimum > 0.0:
            lower = minimum * 0.99
            if lower == minimum:
                lower = np.nextafter(minimum, -np.inf)
            return float(lower), minimum, True
        upper = minimum * 0.99
        if upper == minimum:
            upper = np.nextafter(minimum, np.inf)
        return minimum, float(upper), True
    return minimum, maximum, True
