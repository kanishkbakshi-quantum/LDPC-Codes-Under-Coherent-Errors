"""Multi-logical sector decomposition and the sector-sum laws.

For a CSS code with k >= 1 logical qubits, all stabiliser signs +1, and a
uniform single-axis rotation, every same-axis error residual r = e XOR e_corr
maps to a k-bit logical class L in F_2^k.  Within a syndrome sector sigma the
occupancy n_{sigma,L} counts weight-w errors whose residual lies in class L.

Odd d_ax = 2w - 1 (no weight-w logical ties):

    gamma_coh   = 2^(-2w) sum_sigma sum_{L != 0} n_{sigma,L}^2
    gamma_tw    = 2^(-2w) sum_sigma sum_{L != 0} n_{sigma,L}
    gamma_naive = 2^(-2w) sum_sigma (sum_{L != 0} n_{sigma,L})^2
    rho_coh     = gamma_coh / gamma_tw

Even d_ax = 2w (exact Walsh-Hadamard calibration-blind CPTP optimum):

    gamma_opt   = 2^(-d_ax) sum_sigma [ sum_L n^2 - ((1/2^k) sum_z |n_hat(z)|)^2 ]
    gamma_Pauli = 2^(-d_ax) sum_sigma [ sum_L n^2 - max_L n^2 ]
    gamma_tw    = 2^(-d_ax) sum_sigma [ sum_L n   - max_L n   ]
    rho_opt     = gamma_opt / gamma_tw,   rho_Pauli = gamma_Pauli / gamma_tw

with n_hat(z) = sum_L (-1)^{z.L} n_{sigma,L} the Walsh-Hadamard transform.

The subspace identity used to make the even branch cheap for large k:

    (1/2^k) sum_{z in F_2^k} |n_hat(z)|
        = (1/2^r) sum_{u in F_2^r} |sum_L (-1)^{u.coord(L)} n_L|

where r = dim span{L : n_{sigma,L} > 0} <= k.  `assert_subspace_identity`
checks it against the full 2^k transform.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from fractions import Fraction

from . import gf2
from .css import CSSCode


# ------------------------------------------------------------------ occupancy
@dataclass
class SectorOccupancy:
    """Per-sector logical-class occupancy of the weight-w errors."""

    axis: str
    w: int
    d_ax: int
    # {syndrome: {logical_class: count}}
    counts: dict[int, dict[int, int]] = field(default_factory=dict)
    # Sectors reached by a weight-w error whose lightest error has weight w
    # (no weight-(w-1) anchor).  These contribute at order 2w+2, not 2w.
    unanchored: int = 0
    # Total weight-w errors enumerated.
    n_errors: int = 0
    # Sectors with at least one weight-w error.
    n_sectors: int = 0
    # The code's logical-qubit count (set by the caller).
    k: int = 0

    @property
    def active_cosets(self) -> dict[int, int]:
        """{syndrome: number of active logical cosets}."""
        return {s: len(v) for s, v in self.counts.items()}


def sector_occupancy(code: CSSCode, axis: str = "X", w: int | None = None,
                     d_ax: int | None = None,
                     require_anchor: bool = True) -> SectorOccupancy:
    """Enumerate weight-w same-axis errors and bucket them by (sector, class).

    The residual class is computed against the minimum-weight correction.

    Odd d_ax = 2w-1: the lightest error in a sector has weight w-1, so the
    correction table is built to weight w-1.  Under the even-weight-stabiliser
    hypothesis every sector reached by a weight-w error has such an anchor;
    `require_anchor` asserts that and raises otherwise.

    Even d_ax = 2w: the lightest error in a sector has weight w, so the
    correction table is built to weight w.  The reference is then itself a
    weight-w error, and the residual class of each weight-w error relative to
    it is exactly the logical coset label L in F_2^k.
    """
    n = code.n
    if d_ax is None:
        d_ax = code.distance(axis)
    if d_ax is None:
        raise ValueError(f"{code.name}: no same-axis logical found")
    if w is None:
        w = (d_ax + 1) // 2

    flip = code._flip_x if axis == "X" else code._flip_z
    cls = code._cls_x if axis == "X" else code._cls_z

    # Minimum-weight correction per syndrome.  Odd d_ax: up to w-1 (the
    # lightest error in a sector).  Even d_ax: up to w (the lightest error in a
    # sector is weight w).
    corr_max = w - 1 if d_ax % 2 == 1 else w
    corr: dict[int, int] = {0: 0}
    for wt in range(1, corr_max + 1):
        for combo in itertools.combinations(range(n), wt):
            m = 0
            s = 0
            for j in combo:
                m |= 1 << j
                s ^= flip[j]
            if s not in corr:
                corr[s] = m

    counts: dict[int, dict[int, int]] = {}
    unanchored = 0
    n_errors = 0
    for combo in itertools.combinations(range(n), w):
        m = 0
        s = 0
        c = 0
        for j in combo:
            m |= 1 << j
            s ^= flip[j]
            c ^= cls[j]
        n_errors += 1
        if s not in corr:
            unanchored += 1
            if require_anchor:
                raise AssertionError(
                    f"{code.name} axis={axis}: weight-{w} error {bin(m)} has "
                    f"syndrome {s} with no weight-<={corr_max} anchor.  The "
                    f"even-weight-stabiliser hypothesis fails here.")
            continue
        # Residual class = class(e) XOR class(correction).
        cm = corr[s]
        cc = 0
        mm = cm
        while mm:
            b = mm & -mm
            cc ^= cls[b.bit_length() - 1]
            mm ^= b
        L = c ^ cc
        counts.setdefault(s, {})
        counts[s][L] = counts[s].get(L, 0) + 1

    return SectorOccupancy(axis=axis, w=w, d_ax=d_ax, counts=counts,
                           unanchored=unanchored, n_errors=n_errors,
                           n_sectors=len(counts))


# ------------------------------------------------------------------- the laws
@dataclass
class LawResult:
    """The sector-sum law coefficients for one axis."""

    axis: str
    d_ax: int
    w: int
    gamma_coh: Fraction
    gamma_tw: Fraction
    gamma_naive: Fraction | None = None
    gamma_opt: Fraction | None = None
    gamma_pauli: Fraction | None = None
    n_sectors: int = 0
    max_active_cosets: int = 0
    active_coset_hist: dict[int, int] = field(default_factory=dict)

    @property
    def rho_coh(self) -> float:
        return float(self.gamma_coh / self.gamma_tw) if self.gamma_tw else float("nan")

    @property
    def rho_opt(self) -> float:
        if self.gamma_opt is None or not self.gamma_tw:
            return float("nan")
        return float(self.gamma_opt / self.gamma_tw)

    @property
    def rho_pauli(self) -> float:
        if self.gamma_pauli is None or not self.gamma_tw:
            return float("nan")
        return float(self.gamma_pauli / self.gamma_tw)


def odd_law(occ: SectorOccupancy) -> LawResult:
    """Odd d_ax = 2w-1 sector-sum law."""
    if occ.d_ax % 2 == 0:
        raise ValueError(f"odd_law called with even d_ax={occ.d_ax}")
    coh = 0
    tw = 0
    naive = 0
    for s, per in occ.counts.items():
        nz = [v for L, v in per.items() if L != 0]
        coh += sum(v * v for v in nz)
        tw += sum(nz)
        naive += sum(nz) ** 2
    denom = 2 ** (2 * occ.w)
    hist: dict[int, int] = {}
    for s, per in occ.counts.items():
        a = sum(1 for L in per if L != 0)
        hist[a] = hist.get(a, 0) + 1
    return LawResult(
        axis=occ.axis, d_ax=occ.d_ax, w=occ.w,
        gamma_coh=Fraction(coh, denom), gamma_tw=Fraction(tw, denom),
        gamma_naive=Fraction(naive, denom),
        n_sectors=len(occ.counts),
        max_active_cosets=max(hist) if hist else 0,
        active_coset_hist=hist)


def _fwht_abs_sum(n_L: dict[int, int], k: int) -> Fraction:
    """(1/2^k) sum_{z in F_2^k} |sum_L (-1)^{z.L} n_L|, exactly."""
    total = 0
    for z in range(1 << k):
        acc = 0
        for L, v in n_L.items():
            acc += -v if (bin(z & L).count("1") & 1) else v
        total += abs(acc)
    return Fraction(total, 1 << k)


def _subspace_abs_sum(n_L: dict[int, int]) -> Fraction:
    """The same average, restricted to the span of the active classes.

    Identically equal to `_fwht_abs_sum` (see the module docstring), but the
    transform is over 2^r instead of 2^k.
    """
    active = [L for L, v in n_L.items() if v]
    if not active:
        return Fraction(0)
    basis = gf2.row_reduce(active)
    r = len(basis)
    # Coordinates of each active class in the basis.  The basis has descending
    # pivots, so the pivot bit of b_i is set in b_i and in no b_j with j > i.
    pivots = [b.bit_length() - 1 for b in basis]
    coords: dict[int, int] = {}
    for L in active:
        rem = L
        c = 0
        for i, b in enumerate(basis):
            if (rem >> pivots[i]) & 1:
                rem ^= b
                c |= 1 << i
        if rem != 0:
            raise AssertionError(f"class {L} not in span of the active set")
        coords[L] = c
    total = 0
    for u in range(1 << r):
        acc = 0
        for L in active:
            acc += -n_L[L] if (bin(u & coords[L]).count("1") & 1) else n_L[L]
        total += abs(acc)
    return Fraction(total, 1 << r)


def assert_subspace_identity(occ: SectorOccupancy, tol: float = 1e-14) -> float:
    """Assert the subspace identity against the full 2^k FWHT.  Returns max dev."""
    k = occ_k(occ)
    worst = 0.0
    for s, per in occ.counts.items():
        full = _fwht_abs_sum(per, k)
        sub = _subspace_abs_sum(per)
        dev = abs(float(full) - float(sub))
        worst = max(worst, dev)
        if dev > tol:
            raise AssertionError(
                f"sector {s}: full FWHT {float(full)!r} != subspace "
                f"{float(sub)!r} (dev {dev:.3e} > {tol:.0e})")
    return worst


def occ_k(occ: SectorOccupancy) -> int:
    """The code's k, recovered from the occupancy's class labels.

    `sector_occupancy` does not know k, so it leaves `occ.k` at its default of
    0.  The class labels themselves live in F_2^k, so k is the smallest width
    that contains every label seen.
    """
    if occ.k:
        return occ.k
    top = 0
    for per in occ.counts.values():
        for L in per:
            top = max(top, L)
    return max(1, top.bit_length())


def even_law(occ: SectorOccupancy) -> LawResult:
    """Even d_ax = 2w sector-sum law (Walsh-Hadamard optimum)."""
    if occ.d_ax % 2 == 1:
        raise ValueError(f"even_law called with odd d_ax={occ.d_ax}")
    k = occ_k(occ)
    opt = Fraction(0)
    pauli = Fraction(0)
    tw = Fraction(0)
    hist: dict[int, int] = {}
    for s, per in occ.counts.items():
        sq = sum(v * v for v in per.values())
        mx = max(per.values())
        tot = sum(per.values())
        avg = _subspace_abs_sum(per)
        opt += Fraction(sq) - avg * avg
        pauli += Fraction(sq - mx * mx)
        tw += Fraction(tot - mx)
        a = len(per)
        hist[a] = hist.get(a, 0) + 1
    denom = 2 ** occ.d_ax
    return LawResult(
        axis=occ.axis, d_ax=occ.d_ax, w=occ.w,
        gamma_coh=opt / denom, gamma_tw=tw / denom,
        gamma_opt=opt / denom, gamma_pauli=pauli / denom,
        n_sectors=len(occ.counts),
        max_active_cosets=max(hist) if hist else 0,
        active_coset_hist=hist)


def sector_law(code: CSSCode, axis: str = "X", d_ax: int | None = None,
               w: int | None = None, require_anchor: bool = True) -> LawResult:
    """The sector-sum law for one axis, dispatching on the parity of d_ax.

    `require_anchor=False` drops sectors whose lightest error has weight w
    (they contribute at order 2w+2, not 2w).  This is needed for codes such as
    the toric code where a weight-w error can reach a syndrome that no
    weight-(w-1) error reaches; the leading coefficient is unaffected.
    """
    if d_ax is None:
        d_ax = code.distance(axis)
    if d_ax is None:
        raise ValueError(f"{code.name}: no same-axis logical found")
    if w is None:
        w = (d_ax + 1) // 2
    occ = sector_occupancy(code, axis, w=w, d_ax=d_ax,
                           require_anchor=require_anchor)
    occ.k = code.k
    if d_ax % 2 == 1:
        return odd_law(occ)
    return even_law(occ)
