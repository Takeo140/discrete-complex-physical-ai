"""Convert continuous complex models learned outside into order parameters."""

from __future__ import annotations

import cmath
import math
from typing import List, Sequence, Tuple

from model import FAN_IN, Symbol, encode_weight


def _nearest_phase(value: complex) -> int:
    angle = cmath.phase(value)
    return int(math.floor(angle / (2.0 * math.pi) * 16.0 + 0.5)) % 16


def quantize_complex_symbol(value: complex, max_amplitude: float = 1.0) -> Symbol:
    if max_amplitude <= 0:
        raise ValueError("max_amplitude must be positive")
    # Thresholds follow SPEC 8.4 scaled to max_amplitude:
    # ratio < 1/8 -> 0, < 3/8 -> 1, < 5/8 -> 2, otherwise 3.
    ratio = abs(value) / max_amplitude
    if ratio < 0.125:
        return Symbol(0, 0)
    amplitude = 1 if ratio < 0.375 else 2 if ratio < 0.625 else 3
    return Symbol(_nearest_phase(value), amplitude)


def quantize_weight(value: complex, max_amplitude: float = 1.0, delay: int = 0) -> int:
    if max_amplitude <= 0:
        raise ValueError("max_amplitude must be positive")
    if abs(value) == 0:
        return 0
    amplitude = max(
        1,
        min(7, int(math.floor(abs(value) / max_amplitude * 7.0 + 0.5))),
    )
    return encode_weight(_nearest_phase(value), amplitude, delay)


def quantize_matrix(
    matrix: Sequence[Sequence[complex]],
    fan_in: int = FAN_IN,
    delay_matrix: Sequence[Sequence[bool]] | None = None,
    max_amplitude: float | None = None,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Select the strongest connections in each row and quantize them.

    The continuous matrix may be produced by any external training process.
    This function is the boundary between outside learning and the fixed
    discrete inference format.
    """

    if fan_in <= 0:
        raise ValueError("fan_in must be positive")
    rows = [list(row) for row in matrix]
    if not rows:
        return [], []
    width = len(rows[0])
    if width > 256:
        raise ValueError("source indices must fit in one byte")
    if any(len(row) != width for row in rows):
        raise ValueError("matrix rows must have the same width")
    if delay_matrix is not None:
        if len(delay_matrix) != len(rows) or any(
            len(row) != width for row in delay_matrix
        ):
            raise ValueError("delay_matrix must match matrix shape")
    if max_amplitude is None:
        max_amplitude = max((abs(value) for row in rows for value in row), default=0.0)
        if max_amplitude == 0:
            max_amplitude = 1.0

    all_sources: List[List[int]] = []
    all_weights: List[List[int]] = []
    for row_index, row in enumerate(rows):
        ranked = sorted(range(width), key=lambda index: (-abs(row[index]), index))
        selected = sorted(ranked[:fan_in])
        sources = list(selected)
        weights = [
            quantize_weight(
                row[source],
                max_amplitude=max_amplitude,
                delay=1 if delay_matrix is not None and delay_matrix[row_index][source] else 0,
            )
            for source in selected
        ]
        padding_source = row_index if row_index < 256 else 0
        while len(sources) < fan_in:
            sources.append(padding_source)
            weights.append(0)
        all_sources.append(sources[:fan_in])
        all_weights.append(weights[:fan_in])
    return all_sources, all_weights
