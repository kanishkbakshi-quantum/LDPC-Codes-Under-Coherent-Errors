"""Stabiliser codes: generators, syndrome sectors, axial distance, logicals."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Sequence

from .pauli import (
    Pauli,
    commutes,
    gf2_basis,
    gf2_reduce,
    in_span,
    multiply,
    paulis_of_weight,
    symplectic_vector,
    weight,
)


_MASK_CACHE: dict[tuple[int, int], "np.ndarray"] = {}


def _weight_masks_np(n: int, w: int) -> "np.ndarray":
    """All weight-w support masks as a uint64 array (cached)."""
    import numpy as np
    from itertools import combinations

    key = (n, w)
    if key not in _MASK_CACHE:
        _MASK_CACHE[key] = np.fromiter(
            (sum(1 << i for i in c) for c in combinations(range(n), w)),
            dtype=np.uint64)
    return _MASK_CACHE[key]


def _logical_flags_np(masks, checks, basis, n, axis="X"):
    """Vectorised logical test for same-axis Paulis given by support masks.

    A same-axis Pauli on `mask` is a logical iff it commutes with every
    generator and is not in the stabiliser span.  An X-type error anticommutes
    with the Z part of a generator and a Z-type error with the X part, so the
    commutation parity uses the matching component; using `cx | cz` is correct
    only for CSS codes and only for X-type errors.

    The span test needs the symplectic vector, which is (mask, 0) for X and
    (0, mask) for Z.  Two uint64 words cover 2n <= 128 bits, i.e. n <= 64.
    """
    import numpy as np

    M = np.uint64(0xFFFFFFFFFFFFFFFF)
    m = np.asarray(masks, dtype=np.uint64)
    m_lo = m & M
    m_hi = (m >> np.uint64(64)) & M
    if axis == "X":
        lo, hi = m_lo, m_hi
    else:
        lo = (m << np.uint64(n)) & M
        hi = (m >> np.uint64(64 - n)) & M if n < 64 else m & M

    ok = np.ones(len(m), dtype=bool)
    for cx, cz in checks:
        sup = cz if axis == "X" else cx
        s_lo = np.uint64(sup & 0xFFFFFFFFFFFFFFFF)
        s_hi = np.uint64((sup >> 64) & 0xFFFFFFFFFFFFFFFF)
        par = (np.bitwise_count(m_lo & s_lo) ^ np.bitwise_count(m_hi & s_hi)) & np.uint64(1)
        ok &= (par == np.uint64(0))
    for b in basis:
        lead = b.bit_length() - 1
        b_lo = np.uint64(b & 0xFFFFFFFFFFFFFFFF)
        b_hi = np.uint64((b >> 64) & 0xFFFFFFFFFFFFFFFF)
        if lead >= 64:
            sel = ok & (((hi >> np.uint64(lead - 64)) & np.uint64(1)) == np.uint64(1))
        else:
            sel = ok & (((lo >> np.uint64(lead)) & np.uint64(1)) == np.uint64(1))
        lo = np.where(sel, lo ^ b_lo, lo)
        hi = np.where(sel, hi ^ b_hi, hi)
    return ok & ((lo != np.uint64(0)) | (hi != np.uint64(0)))


@dataclass
class StabiliserCode:
    """A k=1 stabiliser code.

    Attributes
    ----------
    gens : list[Pauli]
        Stabiliser generators (need not be independent, but should be).
    logical_x, logical_z : Pauli
        Representative logical operators.
    n : int
        Number of physical qubits.
    name : str
        Label used in tables and reports.
    """

    gens: list[Pauli]
    logical_x: Pauli
    logical_z: Pauli
    n: int
    name: str = ""
    _basis: list[int] = field(default_factory=list, repr=False)
    _stab: set[Pauli] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._basis = gf2_basis(symplectic_vector(g, self.n) for g in self.gens)

    # ---------------------------------------------------------------- structure
    @property
    def rank(self) -> int:
        return len(self._basis)

    def is_stabiliser(self, p: Pauli) -> bool:
        return in_span(symplectic_vector(p, self.n), self._basis)

    def in_normaliser(self, p: Pauli) -> bool:
        return all(commutes(p, g) for g in self.gens)

    def is_logical(self, p: Pauli) -> bool:
        """Non-trivial logical: in the normaliser but not a stabiliser."""
        return self.in_normaliser(p) and not self.is_stabiliser(p)

    def validate(self) -> None:
        """Raise if the code is malformed."""
        for i, g in enumerate(self.gens):
            for h in self.gens[i + 1:]:
                if not commutes(g, h):
                    raise ValueError(f"generators {i} and {i+1} anticommute")
        if not self.in_normaliser(self.logical_x):
            raise ValueError("logical_x not in the normaliser")
        if not self.in_normaliser(self.logical_z):
            raise ValueError("logical_z not in the normaliser")
        if commutes(self.logical_x, self.logical_z):
            raise ValueError("logical_x and logical_z commute")
        if self.is_stabiliser(self.logical_x) or self.is_stabiliser(self.logical_z):
            raise ValueError("a logical operator is a stabiliser")

    # ---------------------------------------------------------------- syndromes
    def checks_for(self, axis: str) -> list[Pauli]:
        """Generators that detect errors of the given axis.

        An X-type error anticommutes with a generator iff that generator has a
        Z component, so X-noise is detected by the Z-type generators.
        """
        if axis == "X":
            return [g for g in self.gens if g[1] != 0]
        if axis == "Z":
            return [g for g in self.gens if g[0] != 0]
        raise ValueError(f"axis must be X or Z, got {axis!r}")

    def syndrome(self, p: Pauli, axis: str = "X") -> tuple[int, ...]:
        checks = self.checks_for(axis)
        return tuple(0 if commutes(p, g) else 1 for g in checks)

    # ---------------------------------------------------------------- distance
    def axial_distance(self, axis: str = "X", cap: int | None = None) -> int | None:
        """Minimum weight of a same-axis logical operator.

        Vectorised over all Paulis of each weight.  For large n the weight
        enumeration is expensive, so callers should pass a `cap` when the
        distance is already known to be small.
        """
        import numpy as np

        if cap is None:
            cap = self.n
        checks = self.checks_for(axis)
        basis = self._basis
        for w in range(1, cap + 1):
            masks = _weight_masks_np(self.n, w)
            if len(masks) == 0:
                continue
            flags = _logical_flags_np(masks, checks, basis, self.n, axis)
            if flags.any():
                return w
        return None

    def min_weight_logicals(self, axis: str = "X", cap: int | None = None) -> list[Pauli]:
        d = self.axial_distance(axis, cap)
        if d is None:
            return []
        return [p for p in paulis_of_weight(self.n, d, axis) if self.is_logical(p)]

    # ---------------------------------------------------------------- helpers
    def stabiliser_group(self, limit: int = 1 << 16) -> set[Pauli]:
        """Enumerate the full stabiliser group (small codes only)."""
        if self._stab is not None:
            return self._stab
        elems: set[Pauli] = {(0, 0)}
        for g in self.gens:
            elems |= {multiply(e, g) for e in elems}
            if len(elems) > limit:
                raise ValueError(f"stabiliser group exceeds {limit} elements")
        self._stab = elems
        return elems

    def __repr__(self) -> str:
        return (f"StabiliserCode({self.name!r}, n={self.n}, "
                f"rank={self.rank}, gens={len(self.gens)})")
