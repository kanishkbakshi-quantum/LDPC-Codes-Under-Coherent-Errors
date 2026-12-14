"""Core Pauli algebra over GF(2) symplectic representation.

A Pauli operator on n qubits is a pair (x, z) of n-bit integers, where bit i of x
records an X on qubit i and bit i of z records a Z on qubit i.  Y is (1, 1).
Signs are tracked separately where needed (see `PauliString` in `stim` for the
general case); the code-capacity sector law only needs the symplectic part.
"""
from __future__ import annotations

import itertools
from typing import Iterable, Sequence

Pauli = tuple[int, int]


def commutes(p: Pauli, q: Pauli) -> bool:
    """Symplectic inner product: True iff p and q commute."""
    x1, z1 = p
    x2, z2 = q
    return (bin(x1 & z2).count("1") ^ bin(z1 & x2).count("1")) & 1 == 0


def anticommutes_mask(p: Pauli, checks: Sequence[Pauli]) -> int:
    """Bitmask of which checks anticommute with p (bit i set iff check i does)."""
    x, z = p
    mask = 0
    for i, (cx, cz) in enumerate(checks):
        if (bin(x & cz).count("1") ^ bin(z & cx).count("1")) & 1:
            mask |= 1 << i
    return mask


def weight(p: Pauli) -> int:
    x, z = p
    return bin(x | z).count("1")


def multiply(p: Pauli, q: Pauli) -> Pauli:
    """Product of two Paulis, ignoring the phase."""
    return (p[0] ^ q[0], p[1] ^ q[1])


def gf2_reduce(v: int, basis: Sequence[int]) -> int:
    """Reduce v against a GF(2) basis (list of ints, descending pivots)."""
    for b in basis:
        v = min(v, v ^ b)
    return v


def gf2_basis(vecs: Iterable[int]) -> list[int]:
    """Row-reduced GF(2) basis of the span of `vecs`."""
    basis: list[int] = []
    for v in vecs:
        v = gf2_reduce(v, basis)
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    return basis


def in_span(v: int, basis: Sequence[int]) -> bool:
    return gf2_reduce(v, basis) == 0


def symplectic_vector(p: Pauli, n: int) -> int:
    """Pack (x, z) into a single 2n-bit integer for GF(2) linear algebra."""
    return p[0] | (p[1] << n)


def unpack_symplectic(v: int, n: int) -> Pauli:
    return (v & ((1 << n) - 1), v >> n)


def paulis_of_weight(n: int, w: int, axis: str = "X") -> list[Pauli]:
    """All weight-w Paulis of a single axis."""
    out = []
    for support in itertools.combinations(range(n), w):
        m = 0
        for i in support:
            m |= 1 << i
        if axis == "X":
            out.append((m, 0))
        elif axis == "Z":
            out.append((0, m))
        else:
            raise ValueError(f"axis must be X or Z, got {axis!r}")
    return out


def pauli_string(p: Pauli, n: int) -> str:
    """Human-readable form, e.g. 'XIIZI'."""
    x, z = p
    chars = []
    for i in range(n):
        xi = (x >> i) & 1
        zi = (z >> i) & 1
        chars.append("Y" if xi and zi else "X" if xi else "Z" if zi else "I")
    return "".join(chars)
