"""The sector-sum law and the exact decoder infidelity.

Two independent routes to the leading coefficient:

  `sector_law`      -- the closed form, from syndrome-sector occupancy.
  `decoder_infidelity` -- the exact 1 - F_ent of the minimum-weight decoder,
                           evaluated at finite theta with no Taylor truncation.

They must agree as theta -> 0.  `reconcile` checks that.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .codes import StabiliserCode
from .pauli import (
    Pauli,
    anticommutes_mask,
    commutes,
    gf2_reduce,
    multiply,
    paulis_of_weight,
    symplectic_vector,
)


@dataclass
class SectorLawResult:
    """Output of the sector-sum law."""

    d_ax: int
    w: int
    order: int
    coherent: Fraction
    twirled: Fraction
    sectors: dict[tuple[int, ...], int]
    # True when every same-axis stabiliser has even weight, which is the
    # hypothesis the law is derived under.  When False the law is not valid:
    # weight-w errors can produce syndromes that no weight-(w-1) error reaches,
    # so the anchor construction silently drops sectors.
    even_weight_hypothesis: bool = True
    # Syndromes that a weight-w error produces but that have no weight-(w-1)
    # anchor.  Non-empty only when the hypothesis fails.
    dropped_sectors: int = 0

    @property
    def ratio(self) -> float:
        return float(self.coherent / self.twirled) if self.twirled else float("nan")

    @property
    def excess(self) -> Fraction:
        return self.coherent - self.twirled


def same_axis_stabiliser_weights(code: StabiliserCode, axis: str) -> list[int]:
    """Weights of the same-axis stabilisers, i.e. the ones that detect `axis`.

    The sector-sum law is derived under the hypothesis that every one of these
    has EVEN weight.  With an odd-weight same-axis stabiliser the law's anchor
    construction fails: a weight-w error can produce a syndrome that no
    weight-(w-1) error reaches, so the sector is silently dropped and the
    coefficient comes out too small.
    """
    return sorted(bin(cx | cz).count("1") for cx, cz in code.checks_for(axis))


def even_weight_hypothesis_holds(code: StabiliserCode, axis: str) -> bool:
    """Whether every same-axis stabiliser has even weight."""
    return all(w % 2 == 0 for w in same_axis_stabiliser_weights(code, axis))


def _logical_flags_vec(residuals: list[int], checks: list[Pauli],
                       basis: list[int], n: int) -> list[bool]:
    """Logical test for a list of residuals (Python ints, arbitrary precision).

    True where the residual commutes with all checks and is not a stabiliser.
    """
    supports = [cx | cz for cx, cz in checks]
    out: list[bool] = []
    for r in residuals:
        ok = True
        for sup in supports:
            if bin(r & sup).count("1") & 1:
                ok = False
                break
        if ok:
            ok = gf2_reduce(r, basis) != 0
        out.append(ok)
    return out


def _logical_flags_np(masks: np.ndarray, checks: list[Pauli],
                      basis: list[int], n: int, axis: str = "X") -> np.ndarray:
    """Vectorised logical test for same-axis Paulis given by support masks.

    The symplectic vector is (mask, 0) for an X-type Pauli and (0, mask) for a
    Z-type one, i.e. `mask << n` for Z.  That shift must NOT be done in uint64:
    for n = 49 it discards the top 49 bits, which silently breaks the Z-axis
    logical test for the d = 7 rotated surface code.  The two words are built
    directly instead: lo = (mask << n) mod 2^64 and hi = mask >> (64 - n).

    An X-type error anticommutes with the Z part of a generator and a Z-type
    error with the X part, so the commutation test uses the matching component.
    """
    M = np.uint64(0xFFFFFFFFFFFFFFFF)
    m = np.asarray(masks, dtype=np.uint64)
    m_lo = m & M
    m_hi = (m >> np.uint64(64)) & M
    if axis == "X":
        lo, hi = m_lo, m_hi
    elif n < 64:
        lo = (m << np.uint64(n)) & M
        hi = (m >> np.uint64(64 - n)) & M
    else:
        lo = np.zeros_like(m)
        hi = m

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


def _weight_masks(n: int, w: int, axis: str) -> np.ndarray:
    """All weight-w same-axis Paulis as a uint64 array of support masks."""
    from itertools import combinations

    if n > 64:
        raise ValueError(f"n={n} exceeds the 64-bit mask limit")
    return np.fromiter(
        (sum(1 << i for i in c) for c in combinations(range(n), w)),
        dtype=np.uint64,
    )


def _syndromes_vec(masks: np.ndarray, checks: list[Pauli],
                   axis: str = "X") -> np.ndarray:
    """Syndrome of each same-axis mask as a packed integer.

    An X-type error anticommutes with a generator iff the generator has a Z
    component, so the support is the Z part for axis="X" and the X part for
    axis="Z".  Using `cx | cz` is correct only for CSS codes, where each
    generator has one part; for a non-CSS code it over-counts and leaves some
    syndromes unreachable.
    """
    syn = np.zeros(len(masks), dtype=np.int64)
    for i, (cx, cz) in enumerate(checks):
        support = np.uint64(cz if axis == "X" else cx)
        par = np.bitwise_count(masks & support) & np.uint64(1)
        syn |= par.astype(np.int64) << i
    return syn


def sector_law(code: StabiliserCode, axis: str = "X",
               d_ax: int | None = None) -> SectorLawResult:
    """Evaluate the sector-sum law for one axis.

    Odd d_ax = 2w-1:  gamma = 2^-(d_ax+1) sum_s |W_w(s)|^2
    Even d_ax = 2w:   gamma = 2^-d_ax     sum_s min(n_A, n_B)^2

    Pass `d_ax` when it is already known (e.g. from the lattice), to skip the
    distance search.
    """
    if d_ax is None:
        d_ax = code.axial_distance(axis, cap=code.n if code.n <= 30 else 9)
    if d_ax is None:
        raise ValueError(f"{code.name}: no same-axis logical found")
    w = (d_ax + 1) // 2

    checks = code.checks_for(axis)
    basis = code._basis

    # Vectorised syndrome computation for the two relevant weights.
    masks_prev = _weight_masks(code.n, w - 1, axis) if w > 1 else np.zeros(0, dtype=np.int64)
    masks_w = _weight_masks(code.n, w, axis)
    syn_prev = _syndromes_vec(masks_prev, checks, axis) if len(masks_prev) else np.zeros(0, dtype=np.int64)
    syn_w = _syndromes_vec(masks_w, checks, axis)

    coherent = Fraction(0)
    twirled = Fraction(0)
    sectors: dict[int, int] = {}
    dropped = 0

    if d_ax % 2 == 1:
        order = np.argsort(syn_w, kind="stable")
        syn_sorted = syn_w[order]
        masks_sorted = masks_w[order]
        boundaries = np.flatnonzero(np.diff(syn_sorted)) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(syn_sorted)]))

        # Anchor lookup: first weight-(w-1) error per syndrome, as a sorted
        # array so we can join with searchsorted instead of scanning.
        if len(syn_prev):
            prev_order = np.argsort(syn_prev, kind="stable")
            prev_syn = syn_prev[prev_order]
            prev_masks = masks_prev[prev_order]
            first = np.concatenate(([True], np.diff(prev_syn) != 0))
            uniq_prev = prev_syn[first]
            anchor_vals = prev_masks[first]
            pos = np.searchsorted(uniq_prev, syn_sorted)
            pos_clipped = np.clip(pos, 0, len(uniq_prev) - 1)
            has_anchor = uniq_prev[pos_clipped] == syn_sorted
            anchor_arr = anchor_vals[pos_clipped]
        else:
            has_anchor = np.zeros(len(syn_sorted), dtype=bool)
            anchor_arr = np.zeros(len(syn_sorted), dtype=np.uint64)

        if has_anchor.any():
            residuals = (anchor_arr[has_anchor].astype(np.uint64)
                         ^ masks_sorted[has_anchor].astype(np.uint64))
            sec_ids = syn_sorted[has_anchor]
            flags = _logical_flags_np(residuals, checks, basis, code.n, axis)
            uniq, inv = np.unique(sec_ids, return_inverse=True)
            counts = np.bincount(inv, weights=flags.astype(np.int64))
            for s, k in zip(uniq, counts):
                ki = int(k)
                if ki:
                    sectors[int(s)] = ki
                    coherent += Fraction(ki * ki)
                    twirled += Fraction(ki)
        # Sectors that a weight-w error reaches but that have no weight-(w-1)
        # anchor are silently dropped by the construction above.  Count them so
        # the caller can see the hypothesis fail.
        dropped = int(np.sum(~has_anchor))
        coherent /= Fraction(2 ** (d_ax + 1))
        twirled /= Fraction(2 ** (d_ax + 1))
        if dropped:
            # The anchor construction dropped sectors, so the coefficient is
            # not the law's.  Recompute with the DECODER's correction, which is
            # the minimum-weight same-axis Pauli per syndrome and exists for
            # every syndrome a weight-w error can reach.
            coherent, twirled, sectors = _sector_sum_by_decoder(
                code, axis, w, d_ax)
    else:
        order = np.argsort(syn_w, kind="stable")
        syn_sorted = syn_w[order]
        masks_sorted = masks_w[order]
        boundaries = np.flatnonzero(np.diff(syn_sorted)) + 1
        groups = np.split(np.arange(len(syn_sorted)), boundaries)
        for idx in groups:
            if len(idx) < 2:
                continue
            s = int(syn_sorted[idx[0]])
            anchor = int(masks_sorted[idx[0]])
            residuals = (anchor ^ masks_sorted[idx]).astype(np.uint64)
            flags = _logical_flags_np(residuals, checks, basis, code.n, axis)
            n_b = int(flags.sum())
            n_a = len(idx) - n_b
            m = min(n_a, n_b)
            if m:
                sectors[s] = m
                coherent += Fraction(m * m)
                twirled += Fraction(m)
        coherent /= Fraction(2 ** d_ax)
        twirled /= Fraction(2 ** d_ax)
        if not even_weight_hypothesis_holds(code, axis):
            # The even-d_ax branch also assumes the anchor is a valid
            # correction.  With odd-weight same-axis stabilisers it is not, so
            # fall back to the decoder-based sum.
            coherent, twirled, sectors = _sector_sum_by_decoder_even(
                code, axis, w, d_ax)

    return SectorLawResult(d_ax=d_ax, w=w, order=2 * w,
                           coherent=coherent, twirled=twirled, sectors=sectors,
                           even_weight_hypothesis=even_weight_hypothesis_holds(
                               code, axis),
                           dropped_sectors=dropped)


def _correction_table(n: int, w: int, axis: str,
                      checks) -> dict[int, int]:
    """Minimum-weight same-axis correction per syndrome, up to weight w.

    The enumeration stops at `w`, not at `w + 2`.  Every syndrome produced by a
    weight-`w` error is reachable at weight <= w by construction, so the table
    is complete for the errors it is used on.  The construction asserts that,
    rather than silently defaulting an uncovered syndrome to the identity.
    """
    corr_of: dict[int, int] = {}
    for wt in range(0, w + 1):
        m_wt = _weight_masks(n, wt, axis) if wt else np.zeros(1, dtype=np.uint64)
        s_wt = _syndromes_vec(m_wt, checks, axis)
        for m, s in zip(m_wt, s_wt):
            si = int(s)
            if si not in corr_of:
                corr_of[si] = int(m)
    return corr_of


def _sector_sum_by_decoder(code: StabiliserCode, axis: str, w: int,
                           d_ax: int) -> tuple[Fraction, Fraction, dict]:
    """Sector sum using the decoder's minimum-weight correction per syndrome.

    The anchor construction in `sector_law` assumes every syndrome a weight-w
    error reaches also has a weight-(w-1) anchor.  That holds when every
    same-axis stabiliser has even weight, but fails otherwise: with an
    odd-weight stabiliser a weight-w error can produce a syndrome that no
    weight-(w-1) error reaches, and the sector is silently dropped.

    This routine uses the decoder's correction instead, which is defined for
    every syndrome, so it is valid for both parities.  It is slower (it
    enumerates the weight-w errors and looks each syndrome up), so it is only
    called when the anchor construction has dropped sectors.
    """
    from .direct import check_matrix

    n = code.n
    H = check_matrix(code, axis)
    checks = code.checks_for(axis)
    basis = code._basis

    masks = _weight_masks(n, w, axis)
    syn = _syndromes_vec(masks, checks, axis)

    # The decoder's correction is the minimum-weight same-axis Pauli with the
    # given syndrome.  Build it by enumerating weights upward and taking the
    # first hit per syndrome, which is much cheaper than `decoder_lookup`
    # (that routine enumerates every weight up to n).
    corr_of = _correction_table(n, w, axis, checks)

    corr = np.fromiter((corr_of[int(s)] for s in syn),
                       dtype=np.uint64, count=len(syn))
    residuals = masks ^ corr
    flags = _logical_flags_np(residuals, checks, basis, n, axis)

    per: dict[int, int] = {}
    for s, f in zip(syn, flags):
        if f:
            si = int(s)
            per[si] = per.get(si, 0) + 1

    coherent = Fraction(sum(v * v for v in per.values()), 2 ** (d_ax + 1))
    twirled = Fraction(sum(per.values()), 2 ** (d_ax + 1))
    return coherent, twirled, per


def _sector_sum_by_decoder_even(code: StabiliserCode, axis: str, w: int,
                                d_ax: int) -> tuple[Fraction, Fraction, dict]:
    """Even-d_ax sector sum using the decoder's minimum-weight correction.

    For even d_ax = 2w the loss is min(n_A, n_B)^2 per sector, where n_A and
    n_B count the weight-w errors whose residual after decoding is a
    stabiliser and a logical respectively.  Using the decoder's correction
    instead of an anchor makes this valid for odd-weight stabilisers too.
    """
    from .direct import check_matrix

    n = code.n
    checks = code.checks_for(axis)
    basis = code._basis

    masks = _weight_masks(n, w, axis)
    syn = _syndromes_vec(masks, checks, axis)

    corr_of = _correction_table(n, w, axis, checks)

    corr = np.fromiter((corr_of[int(s)] for s in syn),
                       dtype=np.uint64, count=len(syn))
    residuals = masks ^ corr
    flags = _logical_flags_np(residuals, checks, basis, n, axis)

    per_a: dict[int, int] = {}
    per_b: dict[int, int] = {}
    for s, f in zip(syn, flags):
        si = int(s)
        if f:
            per_b[si] = per_b.get(si, 0) + 1
        else:
            per_a[si] = per_a.get(si, 0) + 1

    coherent = Fraction(0)
    twirled = Fraction(0)
    sectors: dict[int, int] = {}
    for si in set(per_a) | set(per_b):
        m = min(per_a.get(si, 0), per_b.get(si, 0))
        if m:
            sectors[si] = m
            coherent += Fraction(m * m)
            twirled += Fraction(m)
    coherent /= Fraction(2 ** d_ax)
    twirled /= Fraction(2 ** d_ax)
    return coherent, twirled, sectors


def law_sector_terms(code: StabiliserCode, axis: str = "X",
                     d_ax: int | None = None) -> dict[int, Fraction]:
    """The law's per-sector terms, summing to `sector_law(...).coherent`.

    L1 needs the per-sector decomposition of the law, not just its total.  The
    decomposition is already inside `sector_law` (the `sectors` dict holds the
    per-sector count), so this only re-expresses it; it does not change any
    total.  The assertion below is the guard: if the per-sector terms do not
    sum to `coherent`, this raises rather than returning a different law.

    Odd d_ax:  term_s = n_s^2 / 2^(d_ax+1)
    Even d_ax: term_s = min(n_A, n_B)^2 / 2^d_ax
    """
    law = sector_law(code, axis, d_ax=d_ax)
    denom = Fraction(2 ** (law.d_ax + 1) if law.d_ax % 2 == 1
                     else 2 ** law.d_ax)
    terms = {int(s): Fraction(v * v) / denom for s, v in law.sectors.items()}
    total = sum(terms.values(), Fraction(0))
    if total != law.coherent:
        raise AssertionError(
            f"{code.name} {axis}: per-sector terms sum to {total} but "
            f"sector_law gives {law.coherent}")
    return terms


def decoder_infidelity(code: StabiliserCode, theta: float, axis: str = "X",
                       max_weight: int | None = None) -> float:
    """Exact 1 - F_ent of the minimum-weight syndrome decoder.

    All same-axis Paulis commute, so the branch coefficient of P_B is
    (-i)^|B| sin^|B|(theta/2) cos^(n-|B|)(theta/2) with no phase bookkeeping.
    `max_weight` truncates the sum; the default includes every weight that can
    contribute at the leading order.
    """
    d_ax = code.axial_distance(axis)
    w = (d_ax + 1) // 2
    if max_weight is None:
        max_weight = w

    # Minimum-weight correction per syndrome.  The trivial syndrome maps to the
    # identity (weight 0), which matters for d_ax = 1 where no check exists.
    corr: dict[tuple[int, ...], Pauli] = {code.syndrome((0, 0), axis): (0, 0)}
    for wt in range(1, w + 1):
        for p in paulis_of_weight(code.n, wt, axis):
            s = code.syndrome(p, axis)
            if s not in corr:
                corr[s] = p

    c = [(-1j) ** k * np.sin(theta / 2) ** k * np.cos(theta / 2) ** (code.n - k)
         for k in range(code.n + 1)]

    b: dict[tuple[int, ...], complex] = {}
    for wt in range(0, max_weight + 1):
        for p in paulis_of_weight(code.n, wt, axis):
            s = code.syndrome(p, axis)
            if s not in corr:
                continue
            residual = multiply(corr[s], p)
            if not code.in_normaliser(residual):
                continue
            if code.is_stabiliser(residual):
                continue
            b[s] = b.get(s, 0) + c[wt]
    return float(sum(abs(v) ** 2 for v in b.values()))


def reconcile(code: StabiliserCode, axis: str = "X",
              thetas: tuple[float, ...] = (0.05, 0.02, 0.01)) -> dict:
    """Compare the sector law with the exact decoder infidelity."""
    law = sector_law(code, axis)
    rows = []
    for t in thetas:
        inf = decoder_infidelity(code, t, axis)
        rows.append((t, inf, inf / t ** law.order))
    return {
        "code": code.name,
        "axis": axis,
        "d_ax": law.d_ax,
        "order": law.order,
        "law_coherent": law.coherent,
        "law_twirled": law.twirled,
        "rows": rows,
        "agrees": all(abs(r[2] - float(law.coherent)) < 0.05 * float(law.coherent)
                      for r in rows),
    }
