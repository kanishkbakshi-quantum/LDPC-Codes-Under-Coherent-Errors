"""GF(2) linear algebra on integer bit-vectors.

Rows are Python ints; bit i of a row is column i.  All routines are exact.
"""
from __future__ import annotations

from typing import Iterable, Sequence


def row_reduce(rows: Iterable[int]) -> list[int]:
    """Row-reduced echelon basis (descending pivots) of the span of `rows`."""
    basis: list[int] = []
    for v in rows:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    return basis


def rank(rows: Iterable[int]) -> int:
    return len(row_reduce(rows))


def reduce_vec(v: int, basis: Sequence[int]) -> int:
    """Reduce `v` against a basis, returning the canonical coset representative.

    The basis is row-reduced first, so the result is independent of the order
    and of the particular spanning set passed in.
    """
    for b in row_reduce(basis):
        v = min(v, v ^ b)
    return v


def in_span(v: int, basis: Sequence[int]) -> bool:
    return reduce_vec(v, basis) == 0


def rref(rows: Sequence[int], ncols: int) -> tuple[list[int], list[int]]:
    """Reduced row echelon form over GF(2).

    Returns (basis, pivot_cols) where each basis row has a unique pivot bit and
    no other basis row has that bit set.
    """
    basis: list[int] = []
    pivots: list[int] = []
    for v in rows:
        for b, p in zip(basis, pivots):
            if (v >> p) & 1:
                v ^= b
        if not v:
            continue
        p = v.bit_length() - 1
        # Eliminate the new pivot from the existing rows.
        for i in range(len(basis)):
            if (basis[i] >> p) & 1:
                basis[i] ^= v
        basis.append(v)
        pivots.append(p)
    order = sorted(range(len(basis)), key=lambda i: -pivots[i])
    return [basis[i] for i in order], [pivots[i] for i in order]


def nullspace(rows: Sequence[int], ncols: int) -> list[int]:
    """A basis of {x in F_2^ncols : rows . x = 0} (bitwise dot = parity).

    Returns vectors as ints with bit j = x_j.  The basis is in reduced form
    with descending pivots, so `reduce_vec` works on it directly.
    """
    basis, pivots = rref(rows, ncols)
    pivset = set(pivots)
    free = [j for j in range(ncols) if j not in pivset]
    out: list[int] = []
    for f in free:
        v = 1 << f
        for b, p in zip(basis, pivots):
            if (b >> f) & 1:
                v |= 1 << p
        out.append(v)
    return row_reduce(out)


def complement_basis(rows: Sequence[int], ncols: int) -> list[int]:
    """Extend `rows` to a full basis of F_2^ncols (returns only the new rows)."""
    basis = row_reduce(rows)
    extra: list[int] = []
    for j in range(ncols):
        e = 1 << j
        if not in_span(e, basis + extra):
            extra.append(e)
    return row_reduce(extra)


def solve_linear(rows: Sequence[int], rhs: Sequence[int], ncols: int
                 ) -> int | None:
    """One solution x of rows . x = rhs (mod 2), or None if inconsistent."""
    mask = (1 << ncols) - 1
    # Augmented rows: coefficient bits 0..ncols-1, right-hand side in bit ncols.
    aug = [(r & mask) | ((b & 1) << ncols) for r, b in zip(rows, rhs)]
    pivots: dict[int, int] = {}
    for row in aug:
        v = row
        while True:
            coeff = v & mask
            if coeff == 0:
                if (v >> ncols) & 1:
                    return None  # 0 = 1: inconsistent
                break
            p = coeff.bit_length() - 1
            if p in pivots:
                v ^= pivots[p]
            else:
                pivots[p] = v
                break
    # Back-substitute from the lowest pivot upwards so that each pivot bit is
    # set exactly when its row's right-hand side demands it.
    x = 0
    for p in sorted(pivots):
        row = pivots[p]
        rest = (row & mask) & ~(1 << p)
        if (bin(rest & x).count("1") & 1) != ((row >> ncols) & 1):
            x |= 1 << p
    for r, b in zip(rows, rhs):
        if (bin((r & mask) & x).count("1") & 1) != (b & 1):
            return None
    return x


def parity(v: int) -> int:
    return bin(v).count("1") & 1


def dot(a: int, b: int) -> int:
    return bin(a & b).count("1") & 1


def weight(v: int) -> int:
    return bin(v).count("1")


def span(rows: Sequence[int]) -> list[int]:
    """All 2^rank elements of the span (small ranks only)."""
    basis = row_reduce(rows)
    elems = [0]
    for b in basis:
        elems = elems + [e ^ b for e in elems]
    return elems
