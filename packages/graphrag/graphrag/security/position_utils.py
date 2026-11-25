"""
Efficient text position utilities for SecurityGraphRAG.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import List


def build_line_index(text: str) -> List[int]:
    """
    Build an index containing the starting character position
    of every line in the text.

    The first line always starts at position 0.
    """

    line_starts = [0]

    for index, character in enumerate(text):
        if character == "\n":
            line_starts.append(index + 1)

    return line_starts


def get_position(
    position: int,
    line_starts: List[int],
) -> tuple[int, int]:
    """
    Convert a character offset into a 1-indexed line and column.

    Uses binary search over a precomputed line index rather than
    repeatedly scanning the entire text.
    """

    line_number = bisect_right(line_starts, position)

    line_start = line_starts[line_number - 1]

    column = position - line_start + 1

    return line_number, column