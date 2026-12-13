"""CSS stabiliser codes with exact GF(2) structure and canonical logicals.

A CSS code is given by two binary parity-check matrices H_X and H_Z (rows are
checks, bit j of a row is qubit j).  The code is valid iff H_X H_Z^T = 0 mod 2.

Everything is exact integer arithmetic.  Masks are Python ints, so n is not
limited to 64 (the [[72,12,6]] BB code needs 72 bits).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from . import gf2


def mat_inv_gf2(M: list[int], k: int) -> list[int]:
    """Inverse of a k x k GF(2) matrix given as k row-ints.  Raises if singular."""
    aug = [M[i] | (1 << (k + i)) for i in range(k)]
    for col in range(k):
        piv = None
        for r in range(col, k):
            if (aug[r] >> col) & 1:
                piv = r
                break
        if piv is None:
            raise ValueError("matrix is singular over GF(2)")
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(k):
            if r != col and ((aug[r] >> col) & 1):
                aug[r] ^= aug[col]
    mask = (1 << k) - 1
    return [(aug[i] >> k) & mask for i in range(k)]


def _coset_reps(kernel: list[int], span_rows: list[int], k: int) -> list[int]:
    """k independent representatives of kernel / span(span_rows)."""
    basis = list(gf2.row_reduce(span_rows))
    reps: list[int] = []
    for v in kernel:
        r = gf2.reduce_vec(v, basis)
        if r:
            reps.append(r)
            basis = gf2.row_reduce(basis + [r])
            if len(reps) == k:
                break
    return reps


def canonical_logicals(n: int, HX: list[int], HZ: list[int]
                       ) -> tuple[list[int], list[int], int]:
    """Canonical logical X/Z masks with X_i . Z_j = delta_ij (symplectic).

    X-type logicals live in ker(H_Z) modulo rowspace(H_X); Z-type in ker(H_X)
    modulo rowspace(H_Z).  The pairing matrix is inverted over GF(2) so the
    returned bases are canonically dual.
    """
    k = n - gf2.rank(HX) - gf2.rank(HZ)
    if k < 0:
        raise ValueError(f"n - rank(HX) - rank(HZ) = {k} < 0")
    if k == 0:
        return [], [], 0

    xreps = _coset_reps(gf2.nullspace(HZ, n), HX, k)
    zreps = _coset_reps(gf2.nullspace(HX, n), HZ, k)
    if len(xreps) != k or len(zreps) != k:
        raise ValueError(
            f"could not build {k} logical cosets (got {len(xreps)} X, "
            f"{len(zreps)} Z); H_X H_Z^T != 0?")

    P = [[gf2.parity(x & z) for z in zreps] for x in xreps]
    Prows = [sum(bit << j for j, bit in enumerate(row)) for row in P]
    Pinv = mat_inv_gf2(Prows, k)
    newX: list[int] = []
    for i in range(k):
        m = 0
        for j in range(k):
            if (Pinv[i] >> j) & 1:
                m ^= xreps[j]
        newX.append(m)
    # Assert the canonical pairing.
    for i in range(k):
        for j in range(k):
            want = 1 if i == j else 0
            got = gf2.parity(newX[i] & zreps[j])
            if got != want:
                raise AssertionError(
                    f"canonical pairing failed at ({i},{j}): {got} != {want}")
    return newX, zreps, k


@dataclass
class CSSCode:
    """A CSS code with exact structure and canonical logical generators."""

    n: int
    HX: list[int]
    HZ: list[int]
    name: str = ""
    LX: list[int] = field(default_factory=list)
    LZ: list[int] = field(default_factory=list)
    k: int = 0
    _flip_x: list[int] = field(default_factory=list, repr=False)
    _cls_x: list[int] = field(default_factory=list, repr=False)
    _flip_z: list[int] = field(default_factory=list, repr=False)
    _cls_z: list[int] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.HX = list(self.HX)
        self.HZ = list(self.HZ)
        self.LX, self.LZ, self.k = canonical_logicals(self.n, self.HX, self.HZ)
        self._build_tables()

    # ------------------------------------------------------------- structure
    def _build_tables(self) -> None:
        """Per-qubit syndrome and logical-class bitmasks for both axes."""
        n = self.n
        # X-type error on qubit j flips Z-checks that contain j.
        self._flip_x = [0] * n
        for j in range(n):
            m = 0
            for i, row in enumerate(self.HZ):
                if (row >> j) & 1:
                    m |= 1 << i
            self._flip_x[j] = m
        self._cls_x = [0] * n
        for j in range(n):
            m = 0
            for i, z in enumerate(self.LZ):
                if (z >> j) & 1:
                    m |= 1 << i
            self._cls_x[j] = m
        # Z-type error on qubit j flips X-checks that contain j.
        self._flip_z = [0] * n
        for j in range(n):
            m = 0
            for i, row in enumerate(self.HX):
                if (row >> j) & 1:
                    m |= 1 << i
            self._flip_z[j] = m
        self._cls_z = [0] * n
        for j in range(n):
            m = 0
            for i, x in enumerate(self.LX):
                if (x >> j) & 1:
                    m |= 1 << i
            self._cls_z[j] = m

    @property
    def rank_x(self) -> int:
        return gf2.rank(self.HX)

    @property
    def rank_z(self) -> int:
        return gf2.rank(self.HZ)

    def check_weights(self, axis: str) -> list[int]:
        rows = self.HZ if axis == "X" else self.HX
        return sorted(gf2.weight(r) for r in rows)

    def syndrome(self, mask: int, axis: str = "X") -> int:
        """Packed syndrome of a same-axis error mask."""
        flip = self._flip_x if axis == "X" else self._flip_z
        s = 0
        m = mask
        while m:
            b = m & -m
            s ^= flip[b.bit_length() - 1]
            m ^= b
        return s

    def logical_class(self, mask: int, axis: str = "X") -> int:
        """k-bit logical class of a same-axis error mask (parity with L_Z/L_X)."""
        cls = self._cls_x if axis == "X" else self._cls_z
        c = 0
        m = mask
        while m:
            b = m & -m
            c ^= cls[b.bit_length() - 1]
            m ^= b
        return c

    def is_logical(self, mask: int, axis: str = "X") -> bool:
        return self.syndrome(mask, axis) == 0 and self.logical_class(mask, axis) != 0

    # -------------------------------------------------------------- distance
    def distance(self, axis: str = "X", max_weight: int | None = None
                 ) -> int | None:
        """Minimum weight of a same-axis logical, or None if > max_weight."""
        n = self.n
        if max_weight is None:
            max_weight = n
        flip = self._flip_x if axis == "X" else self._flip_z
        cls = self._cls_x if axis == "X" else self._cls_z
        for w in range(1, max_weight + 1):
            if self._has_logical_of_weight(w, flip, cls):
                return w
        return None

    def _has_logical_of_weight(self, w: int, flip: list[int],
                               cls: list[int]) -> bool:
        """Exhaustive check for a weight-w logical (nested loops, incremental)."""
        n = self.n
        if w == 0:
            return False
        if w == 1:
            for j in range(n):
                if flip[j] == 0 and cls[j] != 0:
                    return True
            return False
        # Recursive incremental enumeration.
        def rec(start: int, depth: int, syn: int, cl: int) -> bool:
            if depth == w:
                return syn == 0 and cl != 0
            # Prune: need at least (w - depth) more qubits.
            for j in range(start, n - (w - depth) + 1):
                if rec(j + 1, depth + 1, syn ^ flip[j], cl ^ cls[j]):
                    return True
            return False
        return rec(0, 0, 0, 0)

    # ----------------------------------------------------------- corrections
    def min_weight_corrections(self, axis: str = "X", max_weight: int | None = None
                               ) -> dict[int, int]:
        """Minimum-weight same-axis correction mask per syndrome."""
        n = self.n
        flip = self._flip_x if axis == "X" else self._flip_z
        if max_weight is None:
            max_weight = n
        corr: dict[int, int] = {0: 0}
        for w in range(1, max_weight + 1):
            for combo in itertools.combinations(range(n), w):
                m = 0
                s = 0
                for j in combo:
                    m |= 1 << j
                    s ^= flip[j]
                if s not in corr:
                    corr[s] = m
        return corr

    # ------------------------------------------------------------ validation
    def validate(self, d_x: int | None = None, d_z: int | None = None,
                 check_weights: tuple[int, ...] | None = None) -> dict:
        """Structural assertions; returns a summary dict."""
        n = self.n
        # H_X H_Z^T = 0 (mod 2).
        for i, rx in enumerate(self.HX):
            for j, rz in enumerate(self.HZ):
                if gf2.parity(rx & rz):
                    raise AssertionError(
                        f"{self.name}: H_X[{i}] . H_Z[{j}] = 1 (not CSS-commuting)")
        # Exact k.
        k = n - gf2.rank(self.HX) - gf2.rank(self.HZ)
        if k != self.k:
            raise AssertionError(f"{self.name}: k {self.k} != {k}")
        # Logicals are in the normaliser and are not stabilisers.
        for i, x in enumerate(self.LX):
            if self.syndrome(x, "X") != 0:
                raise AssertionError(f"{self.name}: L_X[{i}] not in normaliser")
            if gf2.in_span(x, gf2.row_reduce(self.HX)):
                raise AssertionError(f"{self.name}: L_X[{i}] is a stabiliser")
        for i, z in enumerate(self.LZ):
            if self.syndrome(z, "Z") != 0:
                raise AssertionError(f"{self.name}: L_Z[{i}] not in normaliser")
            if gf2.in_span(z, gf2.row_reduce(self.HZ)):
                raise AssertionError(f"{self.name}: L_Z[{i}] is a stabiliser")
        # Canonical pairing.
        for i in range(self.k):
            for j in range(self.k):
                if gf2.parity(self.LX[i] & self.LZ[j]) != (1 if i == j else 0):
                    raise AssertionError(f"{self.name}: pairing ({i},{j}) wrong")
        # Distances.
        dx = self.distance("X") if d_x is None else d_x
        dz = self.distance("Z") if d_z is None else d_z
        if d_x is not None and self.distance("X", max_weight=d_x) != d_x:
            raise AssertionError(f"{self.name}: d_X != {d_x}")
        if d_z is not None and self.distance("Z", max_weight=d_z) != d_z:
            raise AssertionError(f"{self.name}: d_Z != {d_z}")
        # Check weights.
        wx = self.check_weights("X")
        wz = self.check_weights("Z")
        if check_weights is not None:
            allowed = set(check_weights)
            bad = [w for w in wx + wz if w not in allowed]
            if bad:
                raise AssertionError(
                    f"{self.name}: check weights {sorted(set(bad))} not in "
                    f"{sorted(allowed)}")
        return {
            "name": self.name, "n": n, "k": self.k,
            "rank_x": gf2.rank(self.HX), "rank_z": gf2.rank(self.HZ),
            "d_x": dx, "d_z": dz,
            "check_weights_x": sorted(set(wx)),
            "check_weights_z": sorted(set(wz)),
            "min_check_weight": min(wx + wz) if (wx or wz) else 0,
        }

    def __repr__(self) -> str:
        return (f"CSSCode({self.name!r}, n={self.n}, k={self.k}, "
                f"rank_x={self.rank_x}, rank_z={self.rank_z})")
