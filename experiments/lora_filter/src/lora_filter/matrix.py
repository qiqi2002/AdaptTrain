from __future__ import annotations

import math
from typing import Iterable, Sequence


Number = int | float
Matrix = Sequence[Sequence[Number]]


def flatten_matrix(matrix: Matrix) -> list[float]:
    return [float(value) for row in matrix for value in row]


def frobenius_norm(matrix: Matrix) -> float:
    return math.sqrt(sum(value * value for value in flatten_matrix(matrix)))


def cosine_similarity(left: Sequence[Number], right: Sequence[Number]) -> float:
    if len(left) != len(right):
        raise ValueError("Vectors must have the same length")
    left_values = [float(value) for value in left]
    right_values = [float(value) for value in right]
    left_norm = math.sqrt(sum(value * value for value in left_values))
    right_norm = math.sqrt(sum(value * value for value in right_values))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    dot = sum(a * b for a, b in zip(left_values, right_values))
    return _clamp(dot / (left_norm * right_norm), -1.0, 1.0)


def matrix_rank(matrix: Matrix, tolerance: float = 1e-10) -> int:
    rows = _copy_rectangular_matrix(matrix)
    if not rows:
        return 0

    row_count = len(rows)
    column_count = len(rows[0])
    rank = 0
    pivot_row = 0

    for column in range(column_count):
        pivot = _find_pivot(rows, pivot_row, column, tolerance)
        if pivot is None:
            continue

        rows[pivot_row], rows[pivot] = rows[pivot], rows[pivot_row]
        pivot_value = rows[pivot_row][column]
        rows[pivot_row] = [value / pivot_value for value in rows[pivot_row]]

        for row_index in range(row_count):
            if row_index == pivot_row:
                continue
            scale = rows[row_index][column]
            if abs(scale) <= tolerance:
                continue
            rows[row_index] = [
                value - scale * pivot_value
                for value, pivot_value in zip(rows[row_index], rows[pivot_row])
            ]

        rank += 1
        pivot_row += 1
        if pivot_row == row_count:
            break

    return rank


def _copy_rectangular_matrix(matrix: Matrix) -> list[list[float]]:
    rows = [[float(value) for value in row] for row in matrix]
    if not rows:
        return []
    width = len(rows[0])
    if width == 0:
        return rows
    if any(len(row) != width for row in rows):
        raise ValueError("Matrix rows must have the same length")
    return rows


def _find_pivot(
    rows: Sequence[Sequence[float]],
    start_row: int,
    column: int,
    tolerance: float,
) -> int | None:
    pivot = None
    pivot_abs = tolerance
    for row_index in range(start_row, len(rows)):
        value_abs = abs(rows[row_index][column])
        if value_abs > pivot_abs:
            pivot = row_index
            pivot_abs = value_abs
    return pivot


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
