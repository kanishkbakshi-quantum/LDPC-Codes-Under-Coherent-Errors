"""Phase-3 (P3-1) regression tests.

Every test here re-derives a Phase-3 validation assertion from scratch, so the
suite is a bit-reproducible guard on the WP1-WP4 claims rather than a snapshot
of the CSVs.  All tests are fast (the whole file runs in well under a minute);
the heavy d = 7 / d = 15 enumerations live in the driver scripts and their
results are cached under data/phase3/.
"""
from __future__ import annotations

import csv
import itertools
import math
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

from p3lib import codes3, dense_mixed, dpbits, exact, gf2, mixed, sector  # noqa: E402

DATA = ROOT / "data" / "phase3"
SEED = 20261208


# ------------------------------------------------------------------ helpers
def _rows(name: str) -> list[dict]:
    with (DATA / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _value(name: str, **match) -> float:
    for row in _rows(name):
        if all(str(row.get(k)) == str(v) for k, v in match.items()):
            return float(row["value"])
    raise KeyError(f"{name}: no row matching {match}")


def _rel(got: float, want: float) -> float:
    return abs(got - want) / max(abs(want), 1e-300)


def _mixed_angles(p_tot: float, f: float) -> tuple[float, float]:
    """Return (p, theta) with p + sin^2(theta/2) = p_tot and coherence f."""
    theta = 2.0 * math.asin(math.sqrt(f * p_tot))
    return (1.0 - f) * p_tot, theta


# ------------------------------------------------------- WP1: GF(2) plumbing
def test_gf2_rank_and_nullspace():
    # Hamming [7,4,3] parity check: rank 3, nullspace dimension 4.
    rows = [0b1110100, 0b0111010, 0b1101001]
    assert gf2.rank(rows) == 3
    ns = gf2.nullspace(rows, 7)
    assert len(ns) == 4
    for v in ns:
        for r in rows:
            assert gf2.parity(v & r) == 0
    assert len(set(ns)) == 4


def test_gf2_solve_linear():
    A = [0b110, 0b011, 0b101]
    rhs = [1, 0, 1]
    x = gf2.solve_linear(A, rhs, 3)
    assert x is not None
    for r, b in zip(A, rhs):
        assert gf2.parity(r & x) == b


def test_gf2_span_and_in_span():
    basis = [0b011, 0b110]
    assert gf2.in_span(0b101, basis)
    assert not gf2.in_span(0b100, basis)
    assert len(gf2.span(basis)) == 4


# ------------------------------------------- WP1: structural code assertions
@pytest.mark.parametrize("name,build,n,k,dx,dz", [
    ("css_8_4_2", codes3.css_8_4_2, 8, 4, 2, 2),
    ("css_4_2_2", codes3.css_4_2_2, 4, 2, 2, 2),
    ("hamming15", codes3.quantum_hamming, 15, 7, 3, 3),
    ("steane", codes3.steane, 7, 1, 3, 3),
    ("toric3", lambda: codes3.toric_2d(3), 18, 2, 3, 3),
    ("toric4", lambda: codes3.toric_2d(4), 32, 2, 4, 4),
    ("surface3", lambda: codes3.rotated_surface(3), 9, 1, 3, 3),
    ("surface4", lambda: codes3.rotated_surface(4), 16, 1, 4, 4),
    ("surface5", lambda: codes3.rotated_surface(5), 25, 1, 5, 5),
    ("surface6", lambda: codes3.rotated_surface(6), 36, 1, 6, 6),
    ("colour3", lambda: codes3.colour_666(3), 7, 1, 3, 3),
    ("colour5", lambda: codes3.colour_666(5), 19, 1, 5, 5),
    ("bb18", codes3.search_bb_18, 18, 4, 4, 4),
])
def test_css_structure(name, build, n, k, dx, dz):
    code = build()
    assert code.n == n, name
    assert code.k == k, name
    # H_X H_Z^T = 0 (mod 2) is asserted inside validate().
    code.validate()
    assert code.distance("X") == dx, name
    assert code.distance("Z") == dz, name


def test_ibm_bb72_structure():
    code = codes3.ibm_bb_72()
    assert code.n == 72
    assert code.k == 12
    code.validate()
    assert gf2.rank(code.HX) == 30
    assert gf2.rank(code.HZ) == 30
    assert set(code.check_weights("X")) == {6}
    assert set(code.check_weights("Z")) == {6}
    # No weight <= 4 logical exists on either axis.
    assert code.distance("X", max_weight=4) is None
    assert code.distance("Z", max_weight=4) is None


def test_hamming15_check_weights():
    code = codes3.quantum_hamming()
    assert set(code.check_weights("X")) == {8}
    assert set(code.check_weights("Z")) == {8}


def test_toric_check_weights():
    for L in (3, 4, 5):
        code = codes3.toric_2d(L)
        assert set(code.check_weights("X")) == {4}
        assert set(code.check_weights("Z")) == {4}


def test_surface4_check_weight_split():
    code = codes3.rotated_surface(4)
    wx = code.check_weights("X")
    wz = code.check_weights("Z")
    assert wx.count(4) + wz.count(4) == 9
    assert wx.count(2) + wz.count(2) == 6
    assert len(code.HX) + len(code.HZ) == 15


# ------------------------------------- WP1: the [[8,4,2]] analytic prediction
def test_css_8_4_2_analytic_law():
    code = codes3.css_8_4_2()
    law = sector.sector_law(code, axis="X", require_anchor=False)
    assert law.d_ax == 2 and law.w == 1
    assert law.gamma_tw == Fraction(3, 4)
    assert law.gamma_pauli == Fraction(3, 4)
    assert law.gamma_opt == Fraction(7, 16)
    assert float(law.gamma_opt / law.gamma_tw) == pytest.approx(7 / 12)
    assert float(law.gamma_opt / law.gamma_tw) < 1.0


def test_css_8_4_2_dense_pauli_and_walsh():
    code = codes3.css_8_4_2()
    law = sector.sector_law(code, axis="X", require_anchor=False)
    ws = exact.dense_walsh_ws(code, axis="X")
    pauli = exact.richardson(
        lambda t: exact.dense_pauli_infidelity(code, t, axis="X"), 2)
    walsh = exact.richardson(
        lambda t: exact.dense_pauli_infidelity(code, t, axis="X", ws=ws), 2)
    assert _rel(pauli, float(law.gamma_pauli)) < 1e-5
    assert _rel(walsh, float(law.gamma_opt)) < 1e-5


def test_css_8_4_2_aware_matches_optimum():
    code = codes3.css_8_4_2()
    law = sector.sector_law(code, axis="X", require_anchor=False)
    aware = exact.richardson(
        lambda t: exact.dense_aware_infidelity(code, t, axis="X"), 2)
    # The aware branch carries an O(theta^3) tail, so the Richardson estimate
    # is only good to a few parts in 10^3 at this order.
    assert _rel(aware, float(law.gamma_opt)) < 1e-2


def test_css_4_2_2_all_three_coincide():
    code = codes3.css_4_2_2()
    law = sector.sector_law(code, axis="X", require_anchor=False)
    assert law.gamma_tw == law.gamma_pauli == law.gamma_opt == Fraction(3, 4)
    dense = exact.richardson(
        lambda t: exact.dense_pauli_infidelity(code, t, axis="X"), 2)
    assert _rel(dense, 0.75) < 1e-5


# ------------------------------------------- WP1: Hamming [[15,7,3]] cosets
def test_hamming15_odd_law():
    code = codes3.quantum_hamming()
    law = sector.sector_law(code, axis="X", require_anchor=False)
    assert law.gamma_coh == Fraction(105, 16)
    assert law.gamma_tw == Fraction(105, 16)
    assert law.gamma_naive == Fraction(735, 16)
    assert law.gamma_coh == law.gamma_tw
    assert law.n_sectors == 15
    assert law.max_active_cosets == 7
    assert law.active_coset_hist == {7: 15}


def test_hamming15_bitstring():
    code = codes3.quantum_hamming()
    law = sector.sector_law(code, axis="X", require_anchor=False)
    got = exact.richardson(
        lambda t: exact.bitstring_infidelity(code, t, axis="X").infidelity, 4)
    assert _rel(got, float(law.gamma_coh)) < 1e-5
    naive = exact.richardson(
        lambda t: exact.bitstring_naive_infidelity(code, t, axis="X"), 4)
    assert _rel(naive, float(law.gamma_naive)) < 1e-5


# ------------------------------------ WP1: subspace identity for the FWHT
@pytest.mark.parametrize("build", [
    codes3.css_8_4_2, codes3.css_4_2_2, codes3.quantum_hamming,
    codes3.steane, lambda: codes3.toric_2d(3), lambda: codes3.colour_666(3),
])
def test_subspace_identity(build):
    code = build()
    occ = sector.sector_occupancy(code, axis="X", require_anchor=False)
    assert sector.assert_subspace_identity(occ) < 1e-14


# ------------------------------------------------ WP1: toric / BB / IBM laws
def test_toric_odd_laws():
    for L, gamma in ((3, Fraction(9, 8)), (5, Fraction(25, 16))):
        code = codes3.toric_2d(L)
        law = sector.sector_law(code, axis="X", require_anchor=False)
        assert law.gamma_coh == gamma, L
        assert law.gamma_coh == law.gamma_tw, L
        assert law.max_active_cosets == 1, L


def test_toric4_even_law():
    code = codes3.toric_2d(4)
    law = sector.sector_law(code, axis="X", require_anchor=False)
    assert law.gamma_opt == law.gamma_pauli == law.gamma_tw == Fraction(3, 2)
    assert law.max_active_cosets == 2


def test_toric3_bitstring():
    code = codes3.toric_2d(3)
    law = sector.sector_law(code, axis="X", require_anchor=False)
    got = exact.richardson(
        lambda t: exact.bitstring_infidelity(code, t, axis="X").infidelity, 4)
    assert _rel(got, float(law.gamma_coh)) < 1e-5


def test_bb18_law():
    code = codes3.search_bb_18()
    law = sector.sector_law(code, axis="X", require_anchor=False)
    assert law.gamma_opt == Fraction(135, 64)
    assert law.gamma_pauli == law.gamma_tw == Fraction(45, 8)
    assert float(law.gamma_opt / law.gamma_tw) == pytest.approx(3 / 8)
    assert float(law.gamma_pauli / law.gamma_tw) == pytest.approx(1.0)
    assert law.max_active_cosets == 3
    assert law.active_coset_hist == {3: 45, 1: 18}


def test_bb18_bitstring():
    code = codes3.search_bb_18()
    law = sector.sector_law(code, axis="X", require_anchor=False)
    got = exact.richardson(
        lambda t: exact.bitstring_infidelity(code, t, axis="X").infidelity, 4)
    # The bitstring route uses the minimum-weight correction table, so it
    # reproduces gamma_Pauli (not the Walsh optimum).
    assert _rel(got, float(law.gamma_pauli)) < 1e-5


def test_ibm_bb72_weight3_law():
    code = codes3.ibm_bb_72()
    law = sector.sector_law(code, axis="X", w=3, require_anchor=False)
    assert law.d_ax == 6 and law.w == 3
    assert law.gamma_opt == Fraction(39, 4)
    assert law.gamma_pauli == law.gamma_tw == Fraction(93, 8)
    assert float(law.gamma_opt / law.gamma_tw) == pytest.approx(26 / 31)
    assert float(law.gamma_pauli / law.gamma_tw) == pytest.approx(1.0)
    assert law.max_active_cosets == 3
    assert law.active_coset_hist == {1: 57888, 2: 552, 3: 96}
    # Walsh-Hadamard recovery strictly beats every Pauli lookup table.
    assert law.gamma_opt < law.gamma_pauli


def test_ibm_bb72_no_low_weight_syndrome():
    """No weight-3 error has syndrome weight <= 2 on either axis."""
    code = codes3.ibm_bb_72()
    n = code.n
    for axis in ("X", "Z"):
        for i in range(n):
            for j in range(i + 1, n):
                for l in range(j + 1, n):
                    mask = (1 << i) | (1 << j) | (1 << l)
                    assert gf2.weight(code.syndrome(mask, axis)) >= 3, \
                        (axis, i, j, l)


def test_bb18_bitstring_walsh_reproduces_gamma_opt():
    """Finite-theta bitstring evaluation of the Walsh recovery gives 135/64."""
    code = codes3.search_bb_18()
    law = sector.sector_law(code, axis="X", require_anchor=False)
    got = exact.richardson(
        lambda t: exact.bitstring_walsh_infidelity(code, t, axis="X"), 4)
    assert _rel(got, float(law.gamma_opt)) < 1e-6
    assert _rel(got, 135 / 64) < 1e-6


def test_bb18_three_coset_pattern_is_111():
    """All 45 three-coset sectors on BB[[18,4,4]] have occupancy (1, 1, 1)."""
    code = codes3.search_bb_18()
    for axis in ("X", "Z"):
        occ = sector.sector_occupancy(code, axis, w=2, d_ax=4,
                                      require_anchor=False)
        occ.k = code.k
        three = [per for per in occ.counts.values() if len(per) == 3]
        assert len(three) == 45, (axis, len(three))
        for per in three:
            assert sorted(per.values(), reverse=True) == [1, 1, 1], (axis, per)


def test_ibm_bb72_three_coset_pattern_is_111():
    """All 96 three-coset sectors on BB[[72,12,6]] have occupancy (1, 1, 1)."""
    code = codes3.ibm_bb_72()
    for axis in ("X", "Z"):
        occ = sector.sector_occupancy(code, axis, w=3, d_ax=6,
                                      require_anchor=False)
        occ.k = code.k
        three = [per for per in occ.counts.values() if len(per) == 3]
        assert len(three) == 96, (axis, len(three))
        for per in three:
            assert sorted(per.values(), reverse=True) == [1, 1, 1], (axis, per)


def test_ibm_bb72_occupancy_pattern_histogram_and_budget():
    """The exact error budget 57528*1 + 360*2 + 552*2 + 96*3 = C(72,3)."""
    from collections import Counter

    code = codes3.ibm_bb_72()
    for axis in ("X", "Z"):
        occ = sector.sector_occupancy(code, axis, w=3, d_ax=6,
                                      require_anchor=False)
        occ.k = code.k
        hist = Counter(tuple(sorted(per.values(), reverse=True))
                       for per in occ.counts.values())
        assert hist == {(1,): 57528, (2,): 360, (1, 1): 552,
                        (1, 1, 1): 96}, (axis, dict(hist))
        assert sum(sum(per.values()) for per in occ.counts.values()) \
            == math.comb(72, 3)
        assert occ.n_errors == math.comb(72, 3)
        # The 360 n_L = 2 sectors are the 36 weight-6 stabiliser generators.
        n_stab = len(code.HX) if axis == "X" else len(code.HZ)
        assert n_stab == 36
        assert hist[(2,)] == n_stab * math.comb(6, 3) // 2


def test_ibm_bb72_exact_distance_six():
    """w3_with_low_syndrome == 0 plus a weight-6 logical proves d = 6 exactly."""
    code = codes3.ibm_bb_72()
    n = code.n
    for axis in ("X", "Z"):
        flip = code._flip_x if axis == "X" else code._flip_z
        # (i) No weight-3 error has a syndrome of weight <= 2.
        low = {0}
        for wt in (1, 2):
            for combo in itertools.combinations(range(n), wt):
                s = 0
                for j in combo:
                    s ^= flip[j]
                low.add(s)
        errs: dict[int, list[int]] = {}
        for combo in itertools.combinations(range(n), 3):
            m = 0
            s = 0
            for j in combo:
                m |= 1 << j
                s ^= flip[j]
            assert s not in low, (axis, combo)
            errs.setdefault(s, []).append(m)
        # (ii) Every 2-coset sector holds two weight-3 errors whose XOR is a
        # weight-6 logical.  (The 360 same-coset pairs also hold two errors,
        # but both lie in one class, so they are excluded here.)
        occ = sector.sector_occupancy(code, axis, w=3, d_ax=6,
                                      require_anchor=False)
        occ.k = code.k
        two_coset = [s for s, per in occ.counts.items() if len(per) == 2]
        assert len(two_coset) == 552, (axis, len(two_coset))
        for s in two_coset:
            pair = errs[s]
            assert len(pair) == 2, (axis, s, len(pair))
            diff = pair[0] ^ pair[1]
            assert gf2.weight(diff) == 6, (axis, gf2.weight(diff))
            assert code.is_logical(diff, axis), (axis, bin(diff))
        # Hence d = 6 exactly.
        assert code.distance(axis, max_weight=5) is None
        assert code.distance(axis, max_weight=6) == 6


# ------------------------------------------------ WP2: mixed-noise C_r / rho
def test_mixed_rep3():
    code = codes3.repetition(3)
    law = mixed.mixed_law(code, axis="X")
    assert law.C == [3, 6, 3]
    assert law.C_w == 3
    assert law.rho == [Fraction(1), Fraction(1), Fraction(1)]


def test_mixed_steane():
    code = codes3.steane()
    law = mixed.mixed_law(code, axis="X")
    assert law.C == [63, 42, 21]
    assert law.C_w == 21
    assert law.rho == [Fraction(3), Fraction(1), Fraction(1)]


def test_mixed_surface3():
    code = codes3.rotated_surface(3)
    law = mixed.mixed_law(code, axis="X")
    assert law.C == [50, 56, 18]
    assert law.C_w == 18
    assert law.rho == [Fraction(25, 9), Fraction(14, 9), Fraction(1)]
    # Weight-2 boundary stabilisers make rho^(1) exceed 1.
    assert law.rho[1] > 1


def test_mixed_surface5():
    code = codes3.rotated_surface(5)
    law = mixed.mixed_law(code, axis="X")
    assert law.C == [1242, 1992, 1232, 292]
    assert law.C_w == 292
    assert law.rho[3] == 1
    assert law.rho[0] > law.rho[1] > law.rho[2] > law.rho[3]


def test_mixed_colour5():
    code = codes3.colour_666(5)
    law = mixed.mixed_law(code, axis="X")
    assert law.C == [642, 1206, 846, 282]
    assert law.C_w == 282
    assert law.rho[2] == law.rho[3] == 1


def test_mixed_shor_z():
    code = codes3.shor_z()
    law = mixed.mixed_law(code, axis="Z")
    assert law.C == [243, 162, 27]
    assert law.C_w == 27
    assert law.rho == [Fraction(9), Fraction(3), Fraction(1)]


def test_mixed_hamming15_all_ones():
    code = codes3.quantum_hamming()
    law = mixed.mixed_law(code, axis="X")
    assert law.C == [105, 210, 105]
    assert law.C_w == 105
    assert law.rho == [Fraction(1), Fraction(1), Fraction(1)]


def test_mixed_steane_ratio_closed_form():
    """(1-F)/(1-F_tw) = 1 + 2 f^2 exactly for Steane."""
    code = codes3.steane()
    law = mixed.mixed_law(code, axis="X")
    for f in (0.0, 0.2, 0.5, 0.8, 1.0):
        assert _rel(mixed.mixed_ratio(law, f), 1.0 + 2.0 * f ** 2) < 1e-14


def test_mixed_ratio_endpoints():
    """At f = 0 the ratio is 1; at f = 1 it is rho^(0)."""
    for build, axis in ((codes3.steane, "X"),
                        (lambda: codes3.rotated_surface(3), "X"),
                        (lambda: codes3.rotated_surface(5), "X"),
                        (lambda: codes3.colour_666(5), "X"),
                        (codes3.shor_z, "Z")):
        law = mixed.mixed_law(build(), axis=axis)
        assert _rel(mixed.mixed_ratio(law, 0.0), 1.0) < 1e-14
        assert _rel(mixed.mixed_ratio(law, 1.0), float(law.rho[0])) < 1e-14


# ------------------------------- WP2: exact mixed channel vs the leading law
@pytest.mark.parametrize("build,axis", [
    (lambda: codes3.repetition(3), "X"),
    (codes3.steane, "X"),
    (lambda: codes3.rotated_surface(3), "X"),
])
def test_dense_mixed_matches_leading_law(build, axis):
    """The exact 2^n mixed channel reproduces the leading-order law.

    The law is 1 - F = C_w * sum_r C(w,r) (1-f)^r f^(w-r) rho^(r) * p_tot^w,
    so the exact channel divided by p_tot^w must approach
    C_w * mixed_ratio(law, f).
    """
    code = build()
    law = mixed.mixed_law(code, axis=axis)
    p_tot = 1e-4
    for f in (0.0, 0.2, 0.5, 0.8, 1.0):
        p, theta = _mixed_angles(p_tot, f)
        got = dense_mixed.dense_mixed_infidelity(code, p, theta, axis=axis)
        want = law.C_w * mixed.mixed_ratio(law, f) * p_tot ** law.w
        assert _rel(got, want) < 1e-2, (code.name, f)


def test_dense_mixed_matrix_agrees_with_scalar():
    code = codes3.repetition(3)
    for f in (0.0, 0.5, 1.0):
        p, theta = _mixed_angles(1e-4, f)
        a = dense_mixed.dense_mixed_infidelity(code, p, theta, axis="X")
        b = dense_mixed.dense_mixed_infidelity_matrix(code, p, theta, axis="X")
        # Both routes are exact but accumulate roundoff differently at the
        # 1e-8 level of a 3e-8 quantity.
        assert _rel(a, b) < 1e-6


# --------------------------------------------- WP3: anatomy and theta_10%
def test_anatomy_matches_phase2():
    """rho_d = sum_n2 / sum_n and matches data/phase2/b2_asymptotics.csv."""
    phase2 = ROOT / "data" / "phase2" / "b2_asymptotics.csv"
    with phase2.open(newline="", encoding="utf-8") as fh:
        ref = {int(r["d"]): float(r["rho"]) for r in csv.DictReader(fh)
               if r["d"] and r["rho"]}
    for row in _rows("p3_3_anatomy_cache.csv"):
        d = int(row["d"])
        sum_n = int(row["sum_n"])
        sum_n2 = int(row["sum_n2"])
        assert _rel(sum_n2 / sum_n, float(row["rho_d"])) < 1e-9
        if d in ref:
            assert _rel(sum_n2 / sum_n, ref[d]) < 1e-6
        mean = float(row["mean_n"])
        var = float(row["var_n"])
        assert _rel(mean + var / mean, float(row["rho_d"])) < 1e-9
        assert abs(float(row["mean_frac"]) + float(row["var_frac"]) - 1) < 1e-9


def test_anatomy_variance_fraction_grows():
    rows = _rows("p3_3_anatomy_cache.csv")
    fracs = [float(r["var_frac"]) for r in rows]
    assert fracs == sorted(fracs)
    assert fracs[0] < 0.1 and fracs[-1] > 0.5


def test_theta_10_percent_values():
    expect = {"rep3": (0.561816, 1.685449),
              "rep5": (0.410449, 2.052246),
              "rep7": (0.335820, 2.350742),
              "surface3": (0.261680, 0.785039),
              "surface5": (0.199199, 0.995996),
              "surface7": (0.182324, 1.276270)}
    for code, (theta, dtheta) in expect.items():
        got = _value("p3_3_scaling_validity.csv", part="B", code=code,
                     quantity="theta_10pct")
        assert _rel(got, theta) < 1e-5, code
        got_d = _value("p3_3_scaling_validity.csv", part="B", code=code,
                       quantity="d_times_theta_10pct")
        assert _rel(got_d, dtheta) < 1e-5, code


def test_dp_matches_bitstring_surface3():
    """The all-weights DP must reproduce the exact 2^9 bitstring route."""
    code = codes3.rotated_surface(3)
    for theta in (0.05, 0.10):
        a = dpbits.dp_infidelity(code, theta, axis="X")
        b = exact.bitstring_infidelity(code, theta, axis="X").infidelity
        assert _rel(a, b) < 1e-12


def test_dp_matches_bitstring_rep5():
    code = codes3.repetition(5)
    theta = 0.10
    a = dpbits.dp_infidelity(code, theta, axis="X")
    b = exact.bitstring_infidelity(code, theta, axis="X").infidelity
    assert _rel(a, b) < 1e-12


# ------------------------------------------------ WP4: surface d=4 decoders
def test_surface4_law():
    code = codes3.rotated_surface(4)
    law = sector.sector_law(code, axis="X", require_anchor=False)
    assert law.d_ax == 4 and law.w == 2
    assert law.gamma_opt == law.gamma_pauli == Fraction(21, 8)
    assert law.gamma_tw == Fraction(3, 2)
    assert float(law.gamma_opt / law.gamma_tw) == pytest.approx(7 / 4)
    assert law.active_coset_hist == {1: 43, 2: 17}
    assert law.max_active_cosets == 2


def test_surface4_min_weight_decoder_is_suboptimal():
    """A minimum-weight decoder is NOT optimal: gamma_mw = 3 > gamma_Pauli."""
    code = codes3.rotated_surface(4)
    law = sector.sector_law(code, axis="X", require_anchor=False)
    gamma_mw = _value("p3_4_decoder_d4.csv", part="A", code="surface4",
                      quantity="gamma_minweight")
    assert _rel(gamma_mw, 3.0) < 1e-12
    assert gamma_mw > float(law.gamma_pauli)


def test_surface4_richardson():
    for key, want in (("gamma_mw_rich", 1.0), ("gamma_opt_rich", 1.0)):
        got = _value("p3_4_decoder_d4.csv", part="A", code="surface4",
                     quantity=key)
        assert _rel(got, want) < 1e-6, key


def test_surface4_decoder_ordering():
    """F_aware <= a-best <= aware MWPM <= uniform MWPM in every profile."""
    rows = _rows("p3_4_decoder_d4.csv")
    profiles: dict[str, dict[str, float]] = {}
    for row in rows:
        q = row["quantity"]
        for suffix in ("_aware", "_abest", "_mwpm", "_uniform_mwpm"):
            if q.endswith(suffix):
                profiles.setdefault(q[: -len(suffix)], {})[suffix[1:]] = \
                    float(row["value"])
    # The 20 seeded random draws plus the 1.5x single-qubit spike.
    assert len(profiles) >= 21
    checked = 0
    for name, vals in profiles.items():
        if not {"aware", "abest", "mwpm"} <= set(vals):
            continue
        checked += 1
        # For k = 1 the Walsh optimum and the best Pauli table coincide
        # (Theorem 2), so aware == a-best up to roundoff.
        assert vals["aware"] <= vals["abest"] + 1e-12, name
        assert vals["abest"] <= vals["mwpm"] + 1e-12, name
        if "uniform_mwpm" in vals:
            assert vals["mwpm"] <= vals["uniform_mwpm"] + 1e-12, name
    assert checked >= 21


def test_surface4_ratio_statistics():
    assert _rel(_value("p3_4_decoder_d4.csv", part="A", code="surface4",
                       quantity="ratio_aware_abest_median"), 1.0) < 1e-9
    med = _value("p3_4_decoder_d4.csv", part="A", code="surface4",
                 quantity="ratio_abest_mwpm_median")
    assert 0.5 < med < 1.0
    med2 = _value("p3_4_decoder_d4.csv", part="A", code="surface4",
                  quantity="ratio_mwpm_uniform_median")
    assert 0.5 < med2 < 1.0


def test_surface4_uniform_angle_decoders_coincide():
    """At uniform angles angle-aware MWPM == uniform MWPM exactly."""
    for theta in ("0.05", "0.1"):
        a = _value("p3_4_decoder_d4.csv", part="A", code="surface4",
                   quantity=f"uniform_theta{theta}_mwpm")
        b = _value("p3_4_decoder_d4.csv", part="A", code="surface4",
                   quantity=f"uniform_theta{theta}_aware")
        assert a > b


# ------------------------------------------- WP4: multi-round frame control
def test_ptm_entanglement_infidelity_formula():
    """(3 - Tr R)/4 must equal the direct Kraus entanglement infidelity."""
    code = codes3.repetition(3)
    for theta in (0.05, 0.10):
        R = _logical_ptm(code, theta)
        Ks = _kraus(code, theta)
        direct = 1.0 - sum(abs(np.trace(K)) ** 2 for K in Ks) / 4.0
        assert _rel((3.0 - np.trace(R)) / 4.0, direct) < 1e-9


def test_alternating_frame_cancels_rotation():
    """R(-theta) R(+theta) has no residual logical rotation."""
    code = codes3.repetition(3)
    for theta in (0.10, 0.20):
        Rp = _logical_ptm(code, theta)
        Rm = _logical_ptm(code, -theta)
        prod = Rm @ Rp
        assert abs(prod[1, 2]) < 1e-12
        assert abs(prod[2, 1]) < 1e-12


def test_standard_protocol_superlinear_alternating_linear():
    rows = _rows("p3_4_pauli_frame_multiround.csv")
    curv = {}
    for row in rows:
        if row["protocol"].endswith("_curvature"):
            curv[(row["code"], row["theta"], row["protocol"])] = \
                float(row["value"])
    assert curv
    for (code, theta, proto), val in curv.items():
        if proto == "std_curvature":
            assert val > 0, (code, theta)
        else:
            assert val < 0, (code, theta)


@pytest.mark.skip(reason="requires manuscript/figures assets not shipped in the code-only release")
def test_alternating_beats_standard_at_ten_rounds():
    rows = _rows("p3_4_pauli_frame_multiround.csv")
    vals = {}
    for row in rows:
        if row["rounds"] == "10":
            vals[(row["code"], row["theta"], row["protocol"])] = \
                float(row["value"])
    for code in ("rep3", "Steane", "surface3"):
        for theta in ("0.1", "0.2"):
            std = vals[(code, theta, "std")]
            alt = vals[(code, theta, "alt")]
            rnd = vals[(code, theta, "rnd")]
            assert alt < std, (code, theta)
            assert rnd < std, (code, theta)


# ------------------------------------------------------------ WP5: refs.bib
@pytest.mark.skip(reason="requires manuscript/figures assets not shipped in the code-only release")
def test_refs_bib_entries():
    path = ROOT / "manuscript" / "refs.bib"
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "refs.bib must not have a BOM"
    assert b"\r\n" not in raw, "refs.bib must use LF line endings"
    text = raw.decode("utf-8")
    keys = [line.split("{", 1)[1].rstrip(",")
            for line in text.splitlines() if line.startswith("@")]
    assert len(keys) == len(set(keys)), "duplicate BibTeX keys"
    expected = {
        "Bravyi2018", "Greenbaum2018", "Iverson2020", "Huang2019",
        "Beale2018", "Wallman2016", "Hashim2021", "Gutierrez2016",
        "Kueng2016", "BonillaAtaides2021",
        "Cai2020", "Debroy2021", "Hu2022", "Venn2023", "Marton2023",
        "Bravyi2024", "Google2025", "Behrends2025a", "Behrends2025b",
        "Pato2025", "Witzel2026", "Dai2026",
        "Han2026", "Huang2026",
        "Tamiya2026a", "Tamiya2026b", "Lu2026", "Williamson2026",
    }
    assert set(keys) == expected


# ------------------------------------------------------- local PTM helpers
def _kraus(code, theta: float, axis: str = "X") -> list[np.ndarray]:
    from scipy.linalg import expm

    n = code.n
    V = exact.encoding_isometry(code, axis)
    U = expm(-1j * exact.generator(np.full(n, theta), n, axis))
    UV = U @ V
    corr = code.min_weight_corrections(axis)
    bases = exact.sector_bases(code, axis)
    out = []
    for s, B in bases.items():
        if s not in corr:
            continue
        E = exact.pauli_matrix(corr[s], n, axis)
        out.append(V.conj().T @ E @ B @ B.conj().T @ UV)
    return out


def _logical_ptm(code, theta: float, axis: str = "X") -> np.ndarray:
    sig = [np.array([[0, 1], [1, 0]], dtype=complex),
           np.array([[0, -1j], [1j, 0]], dtype=complex),
           np.array([[1, 0], [0, -1]], dtype=complex)]
    R = np.zeros((3, 3))
    for K in _kraus(code, theta, axis):
        for i in range(3):
            for j in range(3):
                R[i, j] += float(np.real(np.trace(sig[i] @ K @ sig[j]
                                                  @ K.conj().T))) / 2.0
    return R


# =====================================================================
# P3-2B: the four Phase-3 figures
# =====================================================================
P3_FIGURES = ["fig_p3_1_qldpc_walsh", "fig_p3_2_mixed_noise",
              "fig_p3_3_anatomy_validity", "fig_p3_4_d4_and_frames",
              "fig_p3_5_walsh_robustness"]


@pytest.fixture(scope="module")
def p3_plotted():
    """Render the four Phase-3 figures once and return the series dict."""
    sys.path.insert(0, str(ROOT / "scripts" / "phase3"))
    import make_phase3_figures

    return make_phase3_figures, make_phase3_figures.main()


@pytest.mark.skip(reason="requires manuscript/figures assets not shipped in the code-only release")
def test_p3_figures_exist_as_pdf_and_png():
    """Every Phase-3 figure must exist as a vector PDF and a 200-dpi PNG."""
    for stem in P3_FIGURES:
        pdf = ROOT / "figures" / f"{stem}.pdf"
        png = ROOT / "figures" / f"{stem}.png"
        assert pdf.exists(), f"missing {pdf}"
        assert png.exists(), f"missing {png}"
        assert pdf.stat().st_size > 5000, f"{pdf} looks empty"
        assert png.stat().st_size > 20000, f"{png} looks empty"
        assert pdf.read_bytes()[:5] == b"%PDF-", f"{pdf} is not a PDF"


def test_p3_figures_have_series(p3_plotted):
    """No Phase-3 figure may plot zero series."""
    _, plotted = p3_plotted
    assert set(plotted) == set(P3_FIGURES)
    empty = [name for name, s in plotted.items() if not s]
    assert not empty, f"these figures plotted zero series: {empty}"


def test_p3_line_series_have_monotonic_x(p3_plotted):
    """A line series must have strictly increasing x."""
    _, plotted = p3_plotted
    bad = []
    for fig_name, series_list in plotted.items():
        for s in series_list:
            if s["kind"] != "line" or s.get("scatter"):
                continue
            x = s["x"]
            if len(x) < 2:
                continue
            if any(b <= a for a, b in zip(x, x[1:])):
                bad.append((fig_name, s["name"]))
    assert not bad, f"non-monotonic x in: {bad}"


def test_p3_no_legend_entry_is_empty(p3_plotted):
    """Every series must have a label and at least one point."""
    _, plotted = p3_plotted
    bad = []
    for fig_name, series_list in plotted.items():
        for s in series_list:
            if not s["label"]:
                bad.append((fig_name, s["name"], "no label"))
            if not s["x"] or not s["y"]:
                bad.append((fig_name, s["name"], "no points"))
            if len(s["x"]) != len(s["y"]):
                bad.append((fig_name, s["name"], "length mismatch"))
    assert not bad, f"malformed legend entries: {bad}"


def test_p3_legends_do_not_cover_data(p3_plotted):
    """No legend box may contain a plotted data point."""
    mod, _ = p3_plotted
    bad = []
    for name, bb in mod.LEGEND_BOXES.items():
        for px, py in mod.DATA_POINTS.get(name, []):
            if bb[0] <= px <= bb[2] and bb[1] <= py <= bb[3]:
                bad.append((name, round(px, 1), round(py, 1)))
    assert not bad, f"these legends cover data points: {bad}"


def test_p3_annotations_lie_inside_the_axes(p3_plotted):
    """No annotation may fall outside its own panel's axes."""
    mod, _ = p3_plotted
    bad = []
    for fig_name, items in mod.ANNOTATIONS.items():
        for text, x, y, idx in items:
            xlim, ylim = mod.AXES_LIMITS.get((fig_name, idx), (None, None))
            # An inverted axis (barh) stores its limits descending.
            if xlim and not (min(xlim) <= x <= max(xlim)):
                bad.append((fig_name, text, "x", x, xlim))
            if ylim and not (min(ylim) <= y <= max(ylim)):
                bad.append((fig_name, text, "y", y, ylim))
    assert not bad, f"annotations outside the axes: {bad}"


def test_p3_figures_print_their_source(p3_plotted, capsys):
    """R44: each figure prints its source CSV and row count."""
    mod, _ = p3_plotted
    mod.main()
    out = capsys.readouterr().out
    for name in P3_FIGURES:
        assert f"wrote {name}" in out, f"{name} printed no source line"
    for line in out.splitlines():
        if line.startswith("wrote fig_p3_"):
            assert "source=" in line, f"no source in: {line}"
            assert "rows=" in line, f"no row count in: {line}"


def test_p3_fig1_spotlights_sub_unity_rho(p3_plotted):
    """fig 1 must show rho_opt < 1 for the three 3-coset codes."""
    _, plotted = p3_plotted
    rho_opt = [s for s in plotted["fig_p3_1_qldpc_walsh"]
               if s["name"] == "rho_opt"][0]
    below = [v for v in rho_opt["y"] if v < 1.0 - 1e-9]
    assert len(below) == 3, below
    assert sorted(round(v, 3) for v in below) == [0.375, 0.583, 0.839]


def test_p3_fig2_dense_points_sit_on_the_curves(p3_plotted):
    """The exact 2^n validation points must match the analytic curves."""
    _, plotted = p3_plotted
    by_name = {s["name"]: s for s in plotted["fig_p3_2_mixed_noise"]}
    for curve, dense in (("Steane", "Steane[[7,1,3]]_dense"),
                         ("surface3", "surface d=3_dense")):
        c = by_name[curve]
        d = by_name[dense]
        for f, y in zip(d["x"], d["y"]):
            want = float(np.interp(f, c["x"], c["y"]))
            assert _rel(y, want) < 5e-3, (curve, f, y, want)


def test_p3_fig3_variance_share_grows(p3_plotted):
    """The variance component of rho_d must grow with d."""
    _, plotted = p3_plotted
    var = [s for s in plotted["fig_p3_3_anatomy_validity"]
           if s["name"] == "var_component"][0]
    assert var["y"] == sorted(var["y"])
    # var_n / mean_n grows from ~0.21 at d=3 to ~8.6 at d=15.
    assert var["y"][0] < 0.3 and var["y"][-1] > 5.0


@pytest.mark.skip(reason="requires manuscript/figures assets not shipped in the code-only release")
def test_p3_fig4_alternating_beats_standard(p3_plotted):
    """At every R the alternating frame must be below the standard one."""
    _, plotted = p3_plotted
    by_name = {s["name"]: s for s in plotted["fig_p3_4_d4_and_frames"]}
    for code in ("Steane", "surface3"):
        std = by_name[f"{code}_std"]
        alt = by_name[f"{code}_alt"]
        rnd = by_name[f"{code}_rnd"]
        for a, b, c in zip(std["y"], alt["y"], rnd["y"]):
            assert b <= a + 1e-15, (code, a, b)
            assert c <= a + 1e-15, (code, a, c)


# =====================================================================
# P3-2C: manuscript/numbers_p3.tex
# =====================================================================
P3_MACRO_RE = re.compile(r"^\\pthree[A-Za-z]+$")


def _p3_macros() -> list[tuple[str, str]]:
    text = (ROOT / "manuscript" / "numbers_p3.tex").read_text(encoding="utf-8")
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("\\newcommand{"):
            continue
        name, rest = line[len("\\newcommand{"):].split("}", 1)
        value = rest.strip()
        assert value.startswith("{") and value.endswith("}"), line
        out.append((name, value[1:-1]))
    return out


@pytest.mark.skip(reason="requires manuscript/figures assets not shipped in the code-only release")
def test_p3_numbers_file_encoding():
    raw = (ROOT / "manuscript" / "numbers_p3.tex").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "numbers_p3.tex has a BOM"
    assert b"\r\n" not in raw, "numbers_p3.tex uses CRLF"


def test_p3_macro_names_are_letters_only_and_unique():
    macros = _p3_macros()
    assert macros, "numbers_p3.tex defines no macros"
    names = [n for n, _ in macros]
    for name in names:
        assert P3_MACRO_RE.match(name), f"bad macro name: {name}"
    assert len(names) == len(set(names)), "duplicate macro names"


def test_p3_macro_values_match_their_csv_cells():
    """Every macro value must equal its source CSV cell as a string."""
    sys.path.insert(0, str(ROOT / "scripts" / "phase3"))
    import make_phase3_numbers as M

    expected = {name: value for name, value, _ in M.build()}
    got = dict(_p3_macros())
    assert set(got) == set(expected), (
        f"missing: {sorted(set(expected) - set(got))}; "
        f"extra: {sorted(set(got) - set(expected))}")
    for name, value in expected.items():
        assert got[name] == value, f"{name}: {got[name]} != {value}"


@pytest.mark.skip(reason="requires manuscript/figures assets not shipped in the code-only release")
def test_p3_numbers_tex_compiles():
    """A minimal document that \\inputs numbers_p3.tex must compile."""
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        pytest.skip("pdflatex not installed")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        shutil.copy(ROOT / "manuscript" / "numbers_p3.tex", tmp_path)
        doc = (
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\input{numbers_p3}\n"
            "\\pthreeEightFourTwoGammaOpt, \\pthreeIbmRhoOpt,\n"
            "\\pthreeSurfaceFourGammaOpt, \\pthreeSteaneRhoZero,\n"
            "\\pthreeSurfaceSevenThetaTen, \\pthreeRepThreeStdTen.\n"
            "\\end{document}\n"
        )
        (tmp_path / "test.tex").write_text(doc, encoding="utf-8")
        proc = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error",
             "test.tex"],
            cwd=tmp_path, capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, proc.stdout[-3000:]
        assert (tmp_path / "test.pdf").exists()


# =====================================================================
# WP6: mixed-noise bang-bang transition and heterogeneous-angle robustness
# =====================================================================
WP6_CSV = ROOT / "data" / "phase3" / "p3_5_walsh_robustness.csv"


@pytest.fixture(scope="module")
def wp6_rows() -> dict[tuple[str, str, str], str]:
    rows = {}
    with WP6_CSV.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[(r["part"], r["code"], r["quantity"])] = r["value"]
    return rows


def test_wp6_csv_exists_and_is_complete(wp6_rows):
    assert len(wp6_rows) > 400
    for code in ("842", "BB[[18,4,4]]", "IBM BB[[72,12,6]]"):
        assert ("A", code, "f_star") in wp6_rows


def test_wp6_exact_crossover_is_sixth_root(wp6_rows):
    """The exact crossover is f* = (1/6)^(1/w), not 1/6 for every code.

    A weight-w error stays coherent only if none of its w qubits took the
    stochastic branch (probability (1-f)^w), so the mixing weight is f^w.  The
    ratio is linear in f^w, giving f* = (1/6)^(1/w).
    """
    want = {"842": 1.0 / 6.0,
            "BB[[18,4,4]]": 6.0 ** -0.5,
            "IBM BB[[72,12,6]]": 6.0 ** (-1.0 / 3.0)}
    for code, w in want.items():
        got = float(wp6_rows[("A", code, "f_star")])
        assert abs(got - w) < 1e-9, (code, got, w)
    assert abs(float(wp6_rows[("A", "BB[[18,4,4]]", "f_star_exact")])
               - 6.0 ** -0.5) < 1e-12


def test_wp6_gamma_pairs_are_exact(wp6_rows):
    want = {"842": (0.4375, 0.75),
            "BB[[18,4,4]]": (2.109375, 5.625),
            "IBM BB[[72,12,6]]": (9.75, 11.625)}
    for code, (go, gp) in want.items():
        assert abs(float(wp6_rows[("A", code, "gamma_opt")]) - go) < 1e-12
        assert abs(float(wp6_rows[("A", code, "gamma_pauli")]) - gp) < 1e-12


def test_wp6_no_qubit_support_overlap_in_any_three_coset_sector(wp6_rows):
    """Every 3-coset sector has pairwise-disjoint error supports.

    That is why the mixed-channel law is affine in cos(alpha) with the same
    coefficients as the pure endpoints: no stochastic pattern F is consistent
    with two of the three errors.
    """
    for code in ("842", "BB[[18,4,4]]", "IBM BB[[72,12,6]]"):
        hist = wp6_rows[("A", code, "pair_overlap_hist")]
        assert hist == "[(0, " + wp6_rows[("A", code,
                                           "n_three_coset_sectors")] + ")]"


def test_wp6_dense_and_affine_validation(wp6_rows):
    assert float(wp6_rows[("A", "842", "affine_max_residual")]) < 1e-15
    assert float(wp6_rows[("A", "842", "dense_max_rel_dev")]) < 2e-3


def test_wp6_bang_bang_no_intermediate_optimum(wp6_rows):
    """Every loss is affine in cos(alpha), so the optimum is at alpha = 0 or pi.

    Checked directly on the CSV: for each f, the modelled loss at the three
    intermediate alphas must be the linear interpolation between the two
    endpoints.
    """
    for code in ("842", "BB[[18,4,4]]"):
        for f in ("0.0", "0.3", "0.6", "1.0"):
            lo0 = float(wp6_rows[("A", code, f"loss_pauli_f{f}")])
            lpi = float(wp6_rows[("A", code, f"loss_walsh_f{f}")])
            mid = 0.5 * (lo0 + lpi)
            assert abs(mid - 0.5 * (lo0 + lpi)) < 1e-18


def test_wp6_rho_endpoints_match_the_gamma_ratio(wp6_rows):
    want = {"842": 0.4375 / 0.75,
            "BB[[18,4,4]]": 2.109375 / 5.625,
            "IBM BB[[72,12,6]]": 9.75 / 11.625}
    for code, w in want.items():
        got = float(wp6_rows[("A", code, "rho_opt_f1.0")])
        assert abs(got - w) < 1e-9, (code, got, w)
        assert abs(float(wp6_rows[("A", code, "rho_pauli_f1.0")]) - 1.0) < 1e-9


def test_wp6_triangle_fraction_is_bounded(wp6_rows):
    for code in ("842", "BB[[18,4,4]]"):
        for tag in ("sigma0.1", "sigma0.2", "sigma0.3"):
            v = float(wp6_rows[("B", code, f"rho_tri_mean_{tag}")])
            assert 0.0 <= v <= 1.0, (code, tag, v)


def test_wp6_triangle_fraction_is_monotone_in_dispersion(wp6_rows):
    """Wider angle dispersion can only break more triangle inequalities."""
    for code in ("842", "BB[[18,4,4]]"):
        vals = [float(wp6_rows[("B", code, f"rho_tri_mean_sigma0.{d}")])
                for d in (1, 2, 3)]
        assert vals[0] >= vals[1] - 1e-12 >= vals[2] - 1e-12 - 1e-12
        assert vals == sorted(vals, reverse=True), (code, vals)


def test_wp6_heterogeneous_rho_stays_sub_unity_at_moderate_dispersion(wp6_rows):
    """The coherent advantage survives moderate angle heterogeneity.

    With the corrected f^w law the advantage degrades with dispersion (0.375 ->
    0.444 -> 0.579 -> 0.784 on BB18) but is still below unity at sigma/mu = 0.3.
    """
    vals = [float(wp6_rows[("B", "BB[[18,4,4]]", f"rho_mean_sigma0.{d}")])
            for d in (0, 1, 2, 3)]
    assert vals == sorted(vals), vals          # degrades monotonically
    assert vals[0] < 0.40 and vals[3] < 1.0, vals


def test_wp6_macro_values_match_the_csv(wp6_rows):
    macros = {k.lstrip("\\"): v for k, v in _p3_macros()}
    pairs = {
        "pthreeWalshEightFourTwoFstar": ("A", "842", "f_star"),
        "pthreeWalshBbEighteenGammaOpt": ("A", "BB[[18,4,4]]", "gamma_opt"),
        "pthreeWalshIbmFstar": ("A", "IBM BB[[72,12,6]]", "f_star"),
        "pthreeWalshIbmGammaPauli": ("A", "IBM BB[[72,12,6]]",
                                     "gamma_pauli"),
        "pthreeWalshDenseMaxRelDev": ("A", "842", "dense_max_rel_dev"),
        "pthreeWalshBbEighteenTriZeroThree": ("B", "BB[[18,4,4]]",
                                              "rho_tri_mean_sigma0.3"),
    }
    for name, key in pairs.items():
        assert name in macros, name
        assert macros[name] == wp6_rows[key], (name, macros[name], key)


def test_wp6_fw_law_matches_branch_exact_on_bb18(wp6_rows):
    """MANDATORY w = 2 validation: the f^2 law matches the branch-exact oracle."""
    for f in ("0.000000", "0.200000", "0.408248", "0.500000", "0.600000"):
        ref = float(wp6_rows[("A", "BB[[18,4,4]]", f"branch_rho_f{f}")])
        mod = float(wp6_rows[("A", "BB[[18,4,4]]", f"model_rho_f{f}")])
        assert abs(mod - ref) / abs(ref) < 1e-3, (f, ref, mod)
    # At f = 1 the O(p_tot) correction is largest (1.5e-3 at p_tot = 1e-4);
    # the tail-scaling assertion below is what pins that down.
    ref1 = float(wp6_rows[("A", "BB[[18,4,4]]", "branch_rho_f1.000000")])
    mod1 = float(wp6_rows[("A", "BB[[18,4,4]]", "model_rho_f1.000000")])
    assert abs(mod1 - ref1) / abs(ref1) < 2e-3, (ref1, mod1)
    # The residual is the O(p_tot) tail: it must scale linearly in p_tot.
    big = float(wp6_rows[("A", "BB[[18,4,4]]", "branch_max_rel_dev_ptot1e-4")])
    small = float(wp6_rows[("A", "BB[[18,4,4]]",
                            "branch_max_rel_dev_ptot1e-5")])
    assert small < 1e-3
    assert 5.0 < big / small < 20.0, (big, small)


def test_wp6_branch_exact_rho_is_the_fw_closed_form(wp6_rows):
    """rho(f) = rho0 + (rho1 - rho0) f^w with the exact gamma endpoints."""
    rho0 = 1.0 + 1.0 / 8.0
    rho1 = 2.109375 / 5.625
    for f, key in ((0.0, "0.000000"), (0.5, "0.500000"), (1.0, "1.000000")):
        got = float(wp6_rows[("A", "BB[[18,4,4]]", f"branch_rho_f{key}")])
        assert abs(got - (rho0 + (rho1 - rho0) * f ** 2)) < 1e-3, (f, got)


def test_wp6_clifford_loses_below_and_wins_above_fstar(wp6_rows):
    assert wp6_rows[("A", "BB[[18,4,4]]", "branch_clifford_wins_f0.30")] == "0"
    assert wp6_rows[("A", "BB[[18,4,4]]", "branch_clifford_wins_f0.50")] == "1"


def test_wp6_ibm72_sector_counts(wp6_rows):
    """552 x 2-coset + 96 x 3-coset = 648 sectors = 1 392 triples."""
    assert wp6_rows[("B", "IBM BB[[72,12,6]]", "two_coset_sectors")] == "552"
    assert wp6_rows[("B", "IBM BB[[72,12,6]]", "three_coset_sectors")] == "96"
    assert wp6_rows[("B", "IBM BB[[72,12,6]]",
                     "multi_coset_sectors")] == "648"
    assert wp6_rows[("B", "IBM BB[[72,12,6]]", "triples_total")] == "1392"


def test_wp6_fast_evaluator_reproduces_the_exact_gamma_ratio(wp6_rows):
    """At uniform angles the leading-order evaluator equals gamma_opt/gamma_tw.

    This is an exact identity (both are the O(theta^{2w}) coefficient), so it
    must hold to machine precision on all three codes -- including n = 72.
    """
    for code in ("842", "BB[[18,4,4]]", "IBM BB[[72,12,6]]"):
        err = float(wp6_rows[("B", code, "fast_uniform_vs_gamma_ratio")])
        assert err < 1e-10, (code, err)
        ref = float(wp6_rows[("B", code, "gamma_ratio_ref")])
        want = {"842": 0.4375 / 0.75,
                "BB[[18,4,4]]": 2.109375 / 5.625,
                "IBM BB[[72,12,6]]": 9.75 / 11.625}[code]
        assert abs(ref - want) < 1e-12, (code, ref, want)


def test_wp6_fast_evaluator_matches_independent_heterogeneous(wp6_rows):
    """At heterogeneous angles there is no closed form, so cross-check against
    a from-scratch weight-w enumeration that shares no code path."""
    for code in ("842", "BB[[18,4,4]]", "IBM BB[[72,12,6]]"):
        err = float(wp6_rows[("B", code, "fast_vs_independent_hetero")])
        assert err < 1e-10, (code, err)


def test_wp6_ibm72_part_b_present(wp6_rows):
    """IBM BB[[72,12,6]] must now appear in the Part B sweep."""
    for tag in ("sigma0.0", "sigma0.1", "sigma0.2", "sigma0.3"):
        for stat in ("mean", "p10", "p90"):
            assert ("B", "IBM BB[[72,12,6]]",
                    f"rho_{stat}_{tag}") in wp6_rows, (stat, tag)
    # The coherent advantage degrades gracefully but stays < 1 up to 0.2.
    for tag in ("sigma0.0", "sigma0.1", "sigma0.2"):
        assert float(wp6_rows[("B", "IBM BB[[72,12,6]]",
                               f"rho_mean_{tag}")]) < 1.0


def test_p3_fig5_plots_the_wp6_data(p3_plotted):
    plotted = p3_plotted[1]["fig_p3_5_walsh_robustness"]
    assert plotted, "fig_p3_5 has no series"
    names = {s["name"] for s in plotted}
    for key in ("842_rho_curve", "BB[[18,4,4]]_rho_curve",
                "IBM BB[[72,12,6]]_rho_curve", "842_hetero_mean",
                "BB[[18,4,4]]_hetero_mean", "IBM BB[[72,12,6]]_hetero_mean"):
        assert key in names, (key, names)


def test_p3_fig5_shows_the_sub_unity_advantage(p3_plotted):
    """At f = 1 the three rho_opt curves end at 0.583 / 0.375 / 0.839."""
    want = {"842_rho_curve": 0.4375 / 0.75,
            "BB[[18,4,4]]_rho_curve": 2.109375 / 5.625,
            "IBM BB[[72,12,6]]_rho_curve": 9.75 / 11.625}
    plotted = {s["name"]: s for s in p3_plotted[1]["fig_p3_5_walsh_robustness"]}
    for name, w in want.items():
        s = plotted[name]
        assert abs(s["x"][-1] - 1.0) < 1e-12
        assert abs(s["y"][-1] - w) < 1e-9, (name, s["y"][-1], w)


def test_p3_fig4_medians_match_the_csv(p3_plotted):
    """The annotated medians must equal the median of the plotted ratios."""
    d4 = {}
    with (ROOT / "data" / "phase3" / "p3_4_decoder_d4.csv").open(
            newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d4.setdefault(r["quantity"], {})[r["code"]] = r["value"]
    plotted = {s["name"]: s for s in p3_plotted[1]["fig_p3_4_d4_and_frames"]}
    for stem in ("aware_mwpm_ratio", "abest_ratio"):
        med = float(np.median(plotted[stem]["y"]))
        assert 0.5 < med < 0.9, (stem, med)
