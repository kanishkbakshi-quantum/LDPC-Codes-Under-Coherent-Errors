"""A5: scaling beyond d=7 by enumerating minimal-weight logicals.

For odd d_ax = d and even-weight same-axis stabilisers, the leading coefficient is

    gamma = 2^-(d+1) sum_s |sets[s]|^2,   sets[s] = { L \\ T : L in L, T subset L,
                                                     |T| = w-1, syndrome(T) = s }

where L is the set of weight-d same-axis logicals and w = (d+1)/2.

Lemma (S ∩ T = empty).  |S| + |T| = d is odd and stabilisers have even weight, so
if S and T overlapped, S ∩ T would be a nonempty normaliser element of weight
|S ∩ T| <= |T| = w-1 < d, hence a stabiliser of odd weight -- contradiction.
So S and T are disjoint and |S| = w.

This avoids enumerating all C(n, w) errors: we only enumerate weight-d logicals
and their (w-1)-subsets.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

from .codes import StabiliserCode
from .pauli import Pauli, commutes, gf2_basis, gf2_reduce, symplectic_vector


def minimal_logicals(code: StabiliserCode, axis: str = "X",
                     d: int | None = None) -> list[int]:
    """All weight-d same-axis logicals, as support masks.

    DFS over supports with incremental syndrome tracking.  A partial support is
    abandoned when the remaining qubits cannot fix the syndrome parity, which
    prunes far more than a plain weight bound.
    """
    n = code.n
    if d is None:
        d = code.axial_distance(axis, cap=n if n <= 30 else 12)
    checks = code.checks_for(axis)
    basis = code._basis
    supports = [cx | cz for cx, cz in checks]
    n_checks = len(supports)

    # For each qubit, the bitmask of checks it flips.
    flip = [0] * n
    for j in range(n):
        m = 0
        for i, sup in enumerate(supports):
            if (sup >> j) & 1:
                m |= 1 << i
        flip[j] = m

    out: list[int] = []

    # Precompute, for each qubit, the syndrome bitmask it flips.
    flip = [0] * n
    for j in range(n):
        m = 0
        for i, sup in enumerate(supports):
            if (sup >> j) & 1:
                m |= 1 << i
        flip[j] = m

    # For each syndrome bit, the qubits that flip it.
    flippers: dict[int, list[int]] = {}
    for j in range(n):
        f = flip[j]
        while f:
            b = f & -f
            flippers.setdefault(b.bit_length() - 1, []).append(j)
            f ^= b

    def dfs(start: int, chosen: int, count: int, syn: int) -> None:
        remaining = d - count
        if remaining == 0:
            if syn == 0 and gf2_reduce(chosen, basis) != 0:
                out.append(chosen)
            return
        if n - start < remaining:
            return
        # Prune: every set syndrome bit must be flippable by at least one
        # qubit at index >= start, and the number of set bits must not exceed
        # remaining * (max flips per qubit).
        s = syn
        while s:
            b = s & -s
            idx = b.bit_length() - 1
            if not any(j >= start for j in flippers.get(idx, ())):
                return
            s ^= b
        if bin(syn).count("1") > remaining * max_flip:
            return
        for j in range(start, n):
            dfs(j + 1, chosen | (1 << j), count + 1, syn ^ flip[j])

    max_flip = max((bin(f).count("1") for f in flip), default=0)
    dfs(0, 0, 0, 0)
    return out


def sector_sets(code: StabiliserCode, axis: str = "X", d: int | None = None
                ) -> dict[int, set[int]]:
    """For each syndrome, the set of S = L \\ T with |T| = w-1."""
    n = code.n
    if d is None:
        d = code.axial_distance(axis, cap=n if n <= 30 else 12)
    w = (d + 1) // 2
    checks = code.checks_for(axis)
    supports = [cx | cz for cx, cz in checks]

    def syndrome(mask: int) -> int:
        s = 0
        for i, sup in enumerate(supports):
            if bin(mask & sup).count("1") & 1:
                s |= 1 << i
        return s

    logicals = minimal_logicals(code, axis, d)
    sets: dict[int, set[int]] = {}
    for L in logicals:
        bits = [j for j in range(n) if (L >> j) & 1]
        for T in itertools.combinations(bits, w - 1):
            tmask = 0
            for j in T:
                tmask |= 1 << j
            S = L ^ tmask
            sets.setdefault(syndrome(tmask), set()).add(S)
    return sets


def gamma_from_sets(sets: dict[int, set[int]], d: int) -> tuple[Fraction, Fraction]:
    """gamma = 2^-(d+1) sum |sets[s]|^2, twirled = 2^-(d+1) sum |sets[s]|."""
    coh = sum(len(v) ** 2 for v in sets.values())
    twi = sum(len(v) for v in sets.values())
    return Fraction(coh, 2 ** (d + 1)), Fraction(twi, 2 ** (d + 1))
