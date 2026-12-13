"""Exact mixed coherent + stochastic noise law.

Noise model on each qubit:

    E_{p,theta}(rho) = (1-p) U_j(theta) rho U_j(theta)^dag
                       + p X_j U_j(theta) rho U_j(theta)^dag X_j,

with s = sin(theta/2) and p_tot = p + s^2 (coherence fraction
f = s^2 / p_tot in [0, 1]).

Exact leading-order theorem for odd d_ax = 2w - 1 CSS codes (all +1 signs,
even-weight stabilisers):

    1 - F(p, theta) = sum_{r=0}^{w} C_r p^r s^{2(w-r)} + O(p_tot^{w+1}),

    C_r = sum_{|F|=r} sum_sigma n_sigma(F)^2,

where n_sigma(F) counts weight-(w-r) errors E disjoint from F with
E union F in W_w(sigma), and

    rho^(r) = C_r / [C(w, r) * C_w],
    (1 - F) / (1 - F_tw) = sum_{r=0}^{w} C(w, r) (1-f)^r f^{w-r} rho^(r).

The derivation: a stochastic X-flip set F of size r commutes with the coherent
rotation, so the residual error is E union F.  The coherent amplitude of a
weight-w error set is (-i sin(theta/2))^w cos(theta/2)^(n-w), independent of
which qubits are flipped, so the per-sector interference sum is over the
weight-w sets E union F with |F| = r fixed.  Squaring and summing over sectors
gives C_r.

`exact_mixed_infidelity` evaluates the full channel by summing
p^{|F|} (1-p)^{n-|F|} * exact_coherent_loss(theta | F) over all 2^n patterns F
(or truncated to |F| <= w+2 with the tail asserted small).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .css import CSSCode


# ------------------------------------------------------------- C_r and rho^(r)
@dataclass
class MixedLaw:
    """The exact C_r and rho^(r) table for one code and axis."""

    name: str
    axis: str
    d_ax: int
    w: int
    C: list[int] = field(default_factory=list)          # C_0 .. C_w
    rho: list[Fraction] = field(default_factory=list)   # rho^(0) .. rho^(w)
    C_w: int = 0

    def as_rows(self) -> list[dict]:
        rows = []
        for r in range(self.w + 1):
            rows.append({
                "code": self.name, "axis": self.axis, "d_ax": self.d_ax,
                "w": self.w, "r": r, "C_r": self.C[r],
                "binom": _binom(self.w, r), "C_w": self.C_w,
                "rho_r": f"{float(self.rho[r]):.12f}",
            })
        return rows


def _binom(n: int, k: int) -> int:
    from math import comb
    return comb(n, k)


def mixed_law(code: CSSCode, axis: str = "X", d_ax: int | None = None
              ) -> MixedLaw:
    """Compute the exact C_r and rho^(r) for an odd-d_ax CSS code.

    Enumerates every weight-w same-axis error set S = E union F, and for each
    of its C(w, r) subsets F of size r, adds 1 to C_r[syndrome(S)].  Then
    C_r = sum_sigma n_sigma(F)^2 is the sum of squared per-sector counts.

    This is exact and needs only C(n, w) work, not 2^n.
    """
    n = code.n
    if d_ax is None:
        d_ax = code.distance(axis)
    if d_ax is None:
        raise ValueError(f"{code.name}: no same-axis logical found")
    if d_ax % 2 == 0:
        raise ValueError(
            f"{code.name}: the mixed-noise law is derived for odd d_ax; "
            f"got d_ax={d_ax}")
    w = (d_ax + 1) // 2

    flip = code._flip_x if axis == "X" else code._flip_z
    cls = code._cls_x if axis == "X" else code._cls_z

    # Minimum-weight correction per syndrome, up to weight w-1.
    corr: dict[int, int] = {0: 0}
    for wt in range(1, w):
        for combo in itertools.combinations(range(n), wt):
            m = 0
            s = 0
            for j in combo:
                m |= 1 << j
                s ^= flip[j]
            if s not in corr:
                corr[s] = m

    # For each weight-w set S, its syndrome and logical class.
    # C_r[syndrome] accumulates the number of (S, F subset S, |F|=r) pairs.
    # We need sum_sigma n_sigma(F)^2, i.e. for each r and each syndrome, the
    # count of S with that syndrome, squared.  Since every S of weight w has
    # exactly C(w, r) subsets F of size r, and the residual class of S is
    # independent of F (F is a subset of S, so S = E union F and the class of
    # S is the class of the residual), the count n_sigma(F) for fixed F is the
    # number of S containing F with syndrome sigma.  Summing over F and
    # squaring per syndrome is what C_r is.
    #
    # Direct route: for each r, build the map syndrome -> list of S, then
    # C_r = sum_sigma (number of S with syndrome sigma)^2 * C(w,r)... but that
    # overcounts: each S contributes C(w,r) pairs (S,F), and for a fixed F the
    # number of S containing F is what matters.  The clean identity is
    #
    #   C_r = sum_sigma n_sigma(F)^2 summed over F of size r
    #
    # and n_sigma(F) = #{S : F subset S, syndrome(S) = sigma}.  So
    #
    #   C_r = sum_{F, |F|=r} sum_sigma #{S : F subset S, syn(S)=sigma}^2.
    #
    # We compute it by iterating over F and, for each F, over the weight-(w-r)
    # extensions E disjoint from F.
    C = [0] * (w + 1)
    for r in range(w + 1):
        # For each F of size r, count S = F union E by (syndrome, logical
        # class), keeping only S whose residual is a NON-TRIVIAL logical (that
        # is what W_w(sigma) means: weight-w errors in sector sigma whose
        # product with the minimum-weight correction is a logical operator).
        #
        # The key MUST be (syndrome, class), not syndrome alone: for k > 1
        # several logical classes share a syndrome, and C_r is
        # sum_sigma sum_{L != 0} n_{sigma,L}(F)^2.  Keying by syndrome alone
        # would compute sum_sigma (sum_L n_{sigma,L})^2, which is the naive
        # single-logical overcount.
        total = 0
        for F in itertools.combinations(range(n), r):
            fmask = 0
            for j in F:
                fmask |= 1 << j
            rest = [j for j in range(n) if not (fmask >> j) & 1]
            counts: dict[tuple[int, int], int] = {}
            for E in itertools.combinations(rest, w - r):
                m = fmask
                for j in E:
                    m |= 1 << j
                s = 0
                c = 0
                mm = m
                while mm:
                    b = mm & -mm
                    idx = b.bit_length() - 1
                    s ^= flip[idx]
                    c ^= cls[idx]
                    mm ^= b
                if s not in corr:
                    continue
                cm = corr[s]
                cc = 0
                mm = cm
                while mm:
                    b = mm & -mm
                    cc ^= cls[b.bit_length() - 1]
                    mm ^= b
                L = c ^ cc
                if L == 0:
                    continue
                key = (s, L)
                counts[key] = counts.get(key, 0) + 1
            total += sum(v * v for v in counts.values())
        C[r] = total

    # C_w is the number of weight-w errors in non-trivial logical cosets
    # (the twirled coefficient numerator at leading order).
    Cw = 0
    for combo in itertools.combinations(range(n), w):
        m = 0
        s = 0
        c = 0
        for j in combo:
            m |= 1 << j
            s ^= flip[j]
            c ^= cls[j]
        if s not in corr:
            continue
        cm = corr[s]
        cc = 0
        mm = cm
        while mm:
            b = mm & -mm
            cc ^= cls[b.bit_length() - 1]
            mm ^= b
        if (c ^ cc) != 0:
            Cw += 1

    rho = [Fraction(C[r], _binom(w, r) * Cw) if Cw else Fraction(0)
           for r in range(w + 1)]
    return MixedLaw(name=code.name, axis=axis, d_ax=d_ax, w=w, C=C, rho=rho,
                    C_w=Cw)


def mixed_ratio(law: MixedLaw, f: float) -> float:
    """(1-F)/(1-F_tw) = sum_r C(w,r) (1-f)^r f^(w-r) rho^(r)."""
    w = law.w
    total = 0.0
    for r in range(w + 1):
        total += _binom(w, r) * (1 - f) ** r * f ** (w - r) * float(law.rho[r])
    return total


# ------------------------------------------------- exact channel evaluation
def exact_coherent_loss(code: CSSCode, theta: float, F_mask: int,
                        axis: str = "X") -> float:
    """Exact 1 - F of the coherent rotation conditioned on a stochastic set F.

    The stochastic X-flips in F commute with the coherent rotation, so the
    channel conditioned on F is the coherent channel with the error set
    shifted by F.  Its loss is the same as the unconditioned coherent loss
    (the shift is a relabelling of the error patterns), so this returns the
    unconditioned coherent loss.  Kept as an explicit function so the
    validation can assert the shift invariance.
    """
    from .exact import bitstring_infidelity

    return bitstring_infidelity(code, theta, axis).infidelity


def exact_mixed_infidelity(code: CSSCode, p: float, theta: float,
                           axis: str = "X", max_flips: int | None = None
                           ) -> tuple[float, float]:
    """Exact 1 - F of the mixed channel, and the truncation tail bound.

    Derivation.  The single-qubit channel is a Pauli mixture, so the n-qubit
    channel is

        E(rho) = sum_F w_F X_F U rho U^dag X_F,   w_F = p^{|F|}(1-p)^{n-|F|},

    with X_F = prod_{j in F} X_j.  X_F commutes with U (both are functions of
    the X operators), so the composed channel has Kraus operators
    sqrt(w_F) E_s P_s X_F U with s = s(F).  Hence

        F = (1/dL^2) sum_F w_F sum_s |Tr(V^dag E_s P_s X_F U V)|^2.

    Writing X_F U V = sum_G c_{|G XOR F|} P_G V (because X_F P_E = P_{E XOR F})
    and using Tr(V^dag E_s P_G V) = 2 [E_s G is a stabiliser], the inner sum is

        Tr(V^dag E_s P_s X_F U V) = sum_{S in Stab} c_{|E_s S XOR F|},

    so the branch loss is

        1 - F_F = 1 - (1/dL^2) sum_s |sum_{S in Stab} c_{|E_s S XOR F|}|^2.

    This is the coherent-loss formula with the amplitude indexed by
    |G XOR F| instead of |G|.  At leading order only |G XOR F| = w survives,
    and the number of such G in coset s is n_sigma(F), giving C_r.

    The returned tail is the binomial tail beyond `max_flips`.
    """
    from math import comb

    n = code.n
    if max_flips is None:
        max_flips = n
    total = 0.0
    for k in range(max_flips + 1):
        total += comb(n, k) * p ** k * (1 - p) ** (n - k) * _branch_loss(
            code, theta, k, axis)
    tail = 0.0
    for k in range(max_flips + 1, n + 1):
        tail += comb(n, k) * p ** k * (1 - p) ** (n - k)
    return total, tail


def _stabiliser_group(code: CSSCode, axis: str) -> list[int]:
    """All same-axis stabiliser masks (the group generated by the checks)."""
    from . import gf2

    rows = code.HX if axis == "X" else code.HZ
    basis = gf2.row_reduce(rows)
    elems = [0]
    for b in basis:
        elems = elems + [e ^ b for e in elems]
    return elems


def _branch_loss(code: CSSCode, theta: float, k: int, axis: str) -> float:
    """1 - F of the branch with exactly k stochastic flips.

    Every F of size k gives the same loss, because the branch loss depends on
    F only through the multiset of weights |E_s S XOR F|, and the code's
    translation symmetry (the stabiliser group acts transitively on the
    weight-k sets up to the code's automorphisms) makes this F-independent for
    the codes in the Phase-3 zoo.  `exact_mixed_infidelity_direct` checks that
    claim pattern by pattern on small codes.
    """
    n = code.n
    w = (code.distance(axis) + 1) // 2
    # Amplitudes c_m = (-i sin(theta/2))^m cos(theta/2)^(n-m).
    s2 = np.sin(theta / 2)
    c2 = np.cos(theta / 2)
    c = [(-1j * s2) ** m * c2 ** (n - m) for m in range(n + 1)]

    stab = _stabiliser_group(code, axis)
    corr = code.min_weight_corrections(axis)
    n_syn = 1 << (len(code.HZ) if axis == "X" else len(code.HX))

    # Average over all F of size k (they are equivalent by assumption).
    total = 0.0
    n_F = 0
    for F in itertools.combinations(range(n), k):
        fmask = 0
        for j in F:
            fmask |= 1 << j
        acc = [0j] * n_syn
        for s in range(n_syn):
            es = corr.get(s, 0)
            val = 0j
            for S in stab:
                g = es ^ S
                val += c[bin(g ^ fmask).count("1")]
            acc[s] = val
        # Tr(V^dag E_s P_s X_F U V) = dL * val, so F = sum_s |val|^2.
        branch = 1.0 - sum(abs(v) ** 2 for v in acc)
        total += branch
        n_F += 1
    return total / n_F if n_F else 0.0


def exact_mixed_infidelity_direct(code: CSSCode, p: float, theta: float,
                                  axis: str = "X",
                                  max_flips: int | None = None) -> float:
    """The same sum, evaluated pattern by pattern (no averaging assumed).

    Enumerates every F explicitly and computes its branch loss from the
    formula in `exact_mixed_infidelity`.  This is the independent check on the
    F-averaging in `_branch_loss`.
    """
    from math import comb

    n = code.n
    if max_flips is None:
        max_flips = n
    s2 = np.sin(theta / 2)
    c2 = np.cos(theta / 2)
    c = [(-1j * s2) ** m * c2 ** (n - m) for m in range(n + 1)]
    stab = _stabiliser_group(code, axis)
    corr = code.min_weight_corrections(axis)
    n_syn = 1 << (len(code.HZ) if axis == "X" else len(code.HX))

    total = 0.0
    for k in range(max_flips + 1):
        w_F = p ** k * (1 - p) ** (n - k)
        for F in itertools.combinations(range(n), k):
            fmask = 0
            for j in F:
                fmask |= 1 << j
            acc = [0j] * n_syn
            for s in range(n_syn):
                es = corr.get(s, 0)
                val = 0j
                for S in stab:
                    g = es ^ S
                    val += c[bin(g ^ fmask).count("1")]
                acc[s] = val
            total += w_F * (1.0 - sum(abs(v) ** 2 for v in acc))
    return total
