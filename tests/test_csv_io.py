from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import luma_matrix_studio.csv_io as csv_io
from luma_matrix_studio.csv_io import MatrixLoadError, display_levels, load_csv_matrix


def write_bytes(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"1,2\n3,4\n", [[1.0, 2.0], [3.0, 4.0]]),
        ("\ufeff1.5, 2e1\r\n3.25,4\r\n".encode("utf-8"), [[1.5, 20.0], [3.25, 4.0]]),
        (b'"1","2"\n"3","4"\n', [[1.0, 2.0], [3.0, 4.0]]),
        (b"1;2\n3;4\n", [[1.0, 2.0], [3.0, 4.0]]),
        ("1,2\n3,4\n".encode("utf-16"), [[1.0, 2.0], [3.0, 4.0]]),
    ],
)
def test_load_numeric_matrix(tmp_path: Path, content: bytes, expected: list[list[float]]) -> None:
    path = write_bytes(tmp_path / "matrix.csv", content)
    np.testing.assert_allclose(load_csv_matrix(path), expected)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "为空"),
        (b"a,b\n1,2\n", "不是数字"),
        (b"1,2\n3\n", "规则矩形"),
        (b"1,,2\n3,4,5\n", "为空"),
        (b"1,nan\n", "有限"),
        (b"1,inf\n", "有限"),
        (b"1,2\n\n3,4\n", "空行"),
    ],
)
def test_invalid_matrix_is_rejected(tmp_path: Path, content: bytes, message: str) -> None:
    path = write_bytes(tmp_path / "bad.csv", content)
    with pytest.raises(MatrixLoadError, match=message):
        load_csv_matrix(path)


def test_single_column_and_trailing_blank_lines(tmp_path: Path) -> None:
    path = write_bytes(tmp_path / "column.csv", b"1\n2\n3\n\n")
    matrix = load_csv_matrix(path)
    assert matrix.shape == (3, 1)


def test_non_8_bit_values_are_preserved_and_auto_mapped(tmp_path: Path) -> None:
    path = write_bytes(tmp_path / "raw.csv", b"-2,1000\n3.5,8\n")
    matrix = load_csv_matrix(path)
    assert matrix[0, 0] == -2.0
    assert matrix[0, 1] == 1000.0
    assert display_levels(matrix) == (-2.0, 1000.0, True)


def test_8_bit_values_keep_true_display_scale() -> None:
    matrix = np.array([[7.0, 127.5, 240.0]])
    assert display_levels(matrix) == (0.0, 255.0, False)


def test_default_limits_cover_a_4096_square_matrix() -> None:
    assert csv_io.MAX_CELLS >= 4096 * 4096
    assert csv_io.MAX_FILE_BYTES >= 512 * 1024 * 1024


def test_extreme_constant_has_finite_display_levels() -> None:
    matrix = np.full((2, 2), np.finfo(np.float64).max)
    low, high, mapped = display_levels(matrix)
    assert mapped
    assert np.isfinite(low) and np.isfinite(high)
    assert low < high


def test_cell_limit_is_enforced_before_allocation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(csv_io, "MAX_CELLS", 3)
    path = write_bytes(tmp_path / "too_many.csv", b"1,2\n3,4\n")
    with pytest.raises(MatrixLoadError, match="安全上限"):
        load_csv_matrix(path)


def test_column_limit_is_enforced_early(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(csv_io, "MAX_COLUMNS", 2)
    path = write_bytes(tmp_path / "too_wide.csv", b"1,2,3\n")
    with pytest.raises(MatrixLoadError, match="列的安全上限"):
        load_csv_matrix(path)


def test_streaming_load_honors_cancellation(tmp_path: Path) -> None:
    path = write_bytes(tmp_path / "cancel.csv", b"1,2\n3,4\n")
    with pytest.raises(MatrixLoadError, match="已取消"):
        load_csv_matrix(path, cancelled=lambda: True)
