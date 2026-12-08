"""Small, dependency-free statistics for comparing eval runs.

wilson():         confidence interval for a rate (find rate, precision) from k of n.
mcnemar_exact():  paired comparison of two methods on the same items (here: the same planted
                  bug in the same bot), using only the items where they disagree.
"""
from __future__ import annotations

from math import comb, sqrt
from typing import Tuple


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval for k successes out of n. Behaves well at 0/n and n/n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value.

    only_a: items method A got right and B got wrong; only_b: the reverse. Items both got
    right or both got wrong carry no information about which method is better.
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)
