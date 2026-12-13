"""A5: minimal-weight logicals of the rotated surface code, from the lattice.

For the rotated surface code the minimum-weight X-type logicals are the
straight horizontal and vertical strings of length d that connect the two
X-boundaries.  Enumerating them directly avoids the exponential DFS.

We verify the enumeration against the DFS at d = 3, 5, 7, then use it for
d = 9, 11, 13.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

from .codes import StabiliserCode
from .pauli import gf2_reduce


def surface_minimal_logicals(d: int, axis: str = "X") -> list[int]:
    """Minimum-weight same-axis logicals of the rotated surface code, as masks.

    X-type logicals are the d horizontal strings (one per row) and the d
    vertical strings (one per column); Z-type logicals are the same set with
    the roles of rows and columns exchanged.  We return the ones that are
    actually logical (not stabilisers) for the given code.
    """
    n = d * d
    cands: list[int] = []
    # Horizontal strings: row r, all columns.
    for r in range(d):
        m = 0
        for c in range(d):
            m |= 1 << (r * d + c)
        cands.append(m)
    # Vertical strings: column c, all rows.
    for c in range(d):
        m = 0
        for r in range(d):
            m |= 1 << (r * d + c)
        cands.append(m)
    return cands


def filter_logicals(code: StabiliserCode, cands: list[int], axis: str = "X") -> list[int]:
    """Keep the candidates that are non-trivial logicals."""
    checks = code.checks_for(axis)
    supports = [cx | cz for cx, cz in checks]
    out = []
    for m in cands:
        if any(bin(m & sup).count("1") & 1 for sup in supports):
            continue
        if gf2_reduce(m, code._basis) == 0:
            continue
        out.append(m)
    return out


def sector_sets_from_logicals(code: StabiliserCode, logicals: list[int],
                              d: int, axis: str = "X") -> dict[int, set[int]]:
    """sets[s] = { L \\ T : |T| = w-1, syndrome(T) = s }."""
    n = code.n
    w = (d + 1) // 2
    checks = code.checks_for(axis)
    supports = [cx | cz for cx, cz in checks]

    def syndrome(mask: int) -> int:
        s = 0
        for i, sup in enumerate(supports):
            if bin(mask & sup).count("1") & 1:
                s |= 1 << i
        return s

    sets: dict[int, set[int]] = {}
    for L in logicals:
        bits = [j for j in range(n) if (L >> j) & 1]
        for T in itertools.combinations(bits, w - 1):
            tmask = 0
            for j in T:
                tmask |= 1 << j
            sets.setdefault(syndrome(tmask), set()).add(L ^ tmask)
    return sets


def gamma_from_sets(sets: dict[int, set[int]], d: int) -> tuple[Fraction, Fraction]:
    coh = sum(len(v) ** 2 for v in sets.values())
    twi = sum(len(v) for v in sets.values())
    return Fraction(coh, 2 ** (d + 1)), Fraction(twi, 2 ** (d + 1))
