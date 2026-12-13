"""P3-1 WP1: multi-logical sector-sum law, Walsh-Hadamard optimality, qLDPC.

Runs the mandatory independent validations FIRST (dense 2^n and exact
bitstring), then the multi-logical code zoo.

Outputs data/phase3/p3_1_multilogical.csv.

Every individual run is under 5 minutes; the heaviest is the [[72,12,6]]
weight-3 decomposition (C(72,3) = 59,640 errors, ~1 s).
"""
from __future__ import annotations

import csv
import itertools
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

from p3lib import codes3, exact, gf2, sector  # noqa: E402

SEED = 20261208
OUT = ROOT / "data" / "phase3" / "p3_1_multilogical.csv"

ROWS: list[dict] = []
FAILS: list[str] = []


def emit(**kw) -> None:
    ROWS.append({k: (f"{v:.12g}" if isinstance(v, float) else v)
                 for k, v in kw.items()})


def check(label: str, got: float, want: float, tol: float = 1e-6,
          rel: bool = True) -> None:
    if rel:
        err = abs(got - want) / abs(want) if want else abs(got)
    else:
        err = abs(got - want)
    ok = err <= tol
    print(f"  {'OK  ' if ok else 'FAIL'} {label}: got {got:.12g} want "
          f"{want:.12g} ({'rel' if rel else 'abs'} err {err:.2e})")
    if not ok:
        FAILS.append(f"{label}: got {got!r} want {want!r} err {err:.2e}")


def richardson(fn, order: int, theta: float = 0.02) -> float:
    return (4 * 2 ** order * fn(theta / 2) - fn(theta)) / (3 * theta ** order)


# =====================================================================
# STEP 1A.1  [[8,4,2]]
# =====================================================================
def step_1a_1() -> None:
    print("\n=== STEP 1A.1: [[8,4,2]] CSS code ===")
    c = codes3.css_8_4_2()
    v = c.validate(d_x=2, d_z=2)
    print(f"  {c}: n={v['n']} k={v['k']} d_X={v['d_x']} d_Z={v['d_z']} "
          f"check weights X={v['check_weights_x']} Z={v['check_weights_z']}")
    assert v["n"] == 8 and v["k"] == 4 and v["d_x"] == 2
    assert all(w % 2 == 0 for w in v["check_weights_x"] + v["check_weights_z"])

    law = sector.sector_law(c, "X")
    print(f"  law: gamma_tw={law.gamma_tw} gamma_Pauli={law.gamma_pauli} "
          f"gamma_opt={law.gamma_opt} rho_opt={law.rho_opt:.9f}")
    check("8,4,2 gamma_tw", float(law.gamma_tw), 0.75)
    check("8,4,2 gamma_Pauli", float(law.gamma_pauli), 0.75)
    check("8,4,2 gamma_opt", float(law.gamma_opt), 0.4375)
    check("8,4,2 rho_opt", law.rho_opt, 7 / 12)
    emit(wp="1A.1", code="[[8,4,2]]", axis="X", quantity="gamma_tw",
         value=float(law.gamma_tw))
    emit(wp="1A.1", code="[[8,4,2]]", axis="X", quantity="gamma_Pauli",
         value=float(law.gamma_pauli))
    emit(wp="1A.1", code="[[8,4,2]]", axis="X", quantity="gamma_opt",
         value=float(law.gamma_opt))
    emit(wp="1A.1", code="[[8,4,2]]", axis="X", quantity="rho_opt",
         value=law.rho_opt)

    # (i)(a) dense, optimal Pauli table W_sigma = I.
    print("  (i)(a) dense 2^8, Pauli table W=I:")
    g_pauli = richardson(lambda t: exact.dense_pauli_infidelity(c, t, "X"), 2)
    check("8,4,2 dense Pauli gamma", g_pauli, 0.75, tol=1e-5)
    emit(wp="1A.1", code="[[8,4,2]]", axis="X", quantity="dense_gamma_Pauli",
         value=g_pauli)

    # (i)(b) dense, explicit theta-independent Walsh-Hadamard polar unitaries.
    print("  (i)(b) dense 2^8, Walsh-Hadamard W_sigma:")
    ws = exact.dense_walsh_ws(c, "X")
    for s, W in ws.items():
        dev = float(np.max(np.abs(W.conj().T @ W - np.eye(W.shape[0]))))
        assert dev < 1e-12, f"sector {s}: W not unitary ({dev:.2e})"
    g_walsh = richardson(
        lambda t: exact.dense_pauli_infidelity(c, t, "X", ws=ws), 2)
    check("8,4,2 dense Walsh gamma", g_walsh, 0.4375, tol=1e-5)
    emit(wp="1A.1", code="[[8,4,2]]", axis="X", quantity="dense_gamma_Walsh",
         value=g_walsh)

    # (ii) exact calibration-aware F_aware(theta).
    print("  (ii) dense 2^8, calibration-aware F_aware:")
    g_aware = exact.richardson_odd_tail(
        lambda t: exact.dense_aware_infidelity(c, t, "X"), 2, theta=0.005)
    check("8,4,2 dense aware gamma", g_aware, 0.4375, tol=1e-5)
    emit(wp="1A.1", code="[[8,4,2]]", axis="X", quantity="dense_gamma_aware",
         value=g_aware)

    # (iii) the non-Pauli unitary on sector (1,0,0): unitarity + entangling.
    print("  (iii) W_sigma on sector 1:")
    W = ws[1]
    dev = float(np.max(np.abs(W.conj().T @ W - np.eye(W.shape[0]))))
    print(f"    ||W^dag W - I|| = {dev:.2e} (dL = {W.shape[0]})")
    assert dev < 1e-12
    # Entangling iff W is not a product unitary.  A 2-qubit Clifford is a
    # product iff its image of the Pauli group has no non-local element.
    ent = _is_entangling(W)
    print(f"    entangling 2-qubit logical Clifford: {ent}")
    emit(wp="1A.1", code="[[8,4,2]]", axis="X", quantity="W_unitarity_dev",
         value=dev)
    emit(wp="1A.1", code="[[8,4,2]]", axis="X", quantity="W_entangling",
         value=str(ent))


def _is_entangling(W: np.ndarray) -> bool:
    """True iff the dL x dL unitary W is an entangling Clifford.

    A Clifford is entangling iff it maps some single-qubit Pauli to a Pauli of
    weight >= 2.  For dL = 2^k with k >= 2 we test every single-qubit X_i and
    Z_i; for k = 1 the gate is a single-qubit unitary and cannot entangle.
    """
    dL = W.shape[0]
    k = int(round(np.log2(dL)))
    if 2 ** k != dL or k < 2:
        return False
    I2 = np.eye(2, dtype=complex)
    X2 = np.array([[0, 1], [1, 0]], dtype=complex)
    Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
    Y2 = 1j * X2 @ Z2

    def kron(ops):
        m = ops[0]
        for o in ops[1:]:
            m = np.kron(m, o)
        return m

    for i in range(k):
        for base in (X2, Z2):
            ops = [I2] * k
            ops[i] = base
            Q = W @ kron(ops) @ W.conj().T
            # Find the Pauli it maps to and its weight.
            for combo in itertools.product(range(4), repeat=k):
                T = kron([[I2, X2, Z2, Y2][c] for c in combo])
                if any(np.max(np.abs(Q - ph * T)) < 1e-8
                       for ph in (1, -1, 1j, -1j)):
                    if sum(1 for c in combo if c != 0) >= 2:
                        return True
                    break
    return False


# =====================================================================
# STEP 1A.2  [[4,2,2]]
# =====================================================================
def step_1a_2() -> None:
    print("\n=== STEP 1A.2: [[4,2,2]] CSS code ===")
    c = codes3.css_4_2_2()
    v = c.validate(d_x=2, d_z=2)
    print(f"  {c}: n={v['n']} k={v['k']} d_X={v['d_x']} d_Z={v['d_z']}")
    law = sector.sector_law(c, "X")
    print(f"  law: tw={law.gamma_tw} Pauli={law.gamma_pauli} opt={law.gamma_opt}")
    check("4,2,2 gamma_tw", float(law.gamma_tw), 0.75)
    check("4,2,2 gamma_Pauli", float(law.gamma_pauli), 0.75)
    check("4,2,2 gamma_opt", float(law.gamma_opt), 0.75)
    g = richardson(lambda t: exact.dense_pauli_infidelity(c, t, "X"), 2)
    check("4,2,2 dense Pauli gamma", g, 0.75, tol=1e-5)
    ga = richardson(lambda t: exact.dense_aware_infidelity(c, t, "X"), 2)
    check("4,2,2 dense aware gamma", ga, 0.75, tol=1e-5)
    for q, val in (("gamma_tw", float(law.gamma_tw)),
                   ("gamma_Pauli", float(law.gamma_pauli)),
                   ("gamma_opt", float(law.gamma_opt)),
                   ("dense_gamma_Pauli", g), ("dense_gamma_aware", ga)):
        emit(wp="1A.2", code="[[4,2,2]]", axis="X", quantity=q, value=val)


# =====================================================================
# STEP 1A.3  [[15,7,3]] quantum Hamming
# =====================================================================
def step_1a_3() -> None:
    print("\n=== STEP 1A.3: [[15,7,3]] quantum Hamming ===")
    c = codes3.quantum_hamming(4)
    v = c.validate(d_x=3, d_z=3, check_weights=(8,))
    print(f"  {c}: n={v['n']} k={v['k']} d_X={v['d_x']} d_Z={v['d_z']} "
          f"min check weight={v['min_check_weight']}")
    assert v["n"] == 15 and v["k"] == 7 and v["d_x"] == 3 and v["d_z"] == 3
    assert v["min_check_weight"] == 8 > 4

    law = sector.sector_law(c, "X")
    print(f"  law: coh={law.gamma_coh} tw={law.gamma_tw} naive={law.gamma_naive} "
          f"rho={law.rho_coh:.9f} sectors={law.n_sectors} "
          f"max active cosets={law.max_active_cosets}")
    check("Hamming gamma_coh", float(law.gamma_coh), 105 / 16)
    check("Hamming gamma_tw", float(law.gamma_tw), 105 / 16)
    check("Hamming gamma_naive", float(law.gamma_naive), 735 / 16)
    check("Hamming rho", law.rho_coh, 1.0)
    assert law.n_sectors == 15 and law.max_active_cosets == 7
    for q, val in (("gamma_coh", float(law.gamma_coh)),
                   ("gamma_tw", float(law.gamma_tw)),
                   ("gamma_naive", float(law.gamma_naive)),
                   ("rho", law.rho_coh), ("n_sectors", law.n_sectors),
                   ("max_active_cosets", law.max_active_cosets)):
        emit(wp="1A.3", code="[[15,7,3]]", axis="X", quantity=q, value=val)

    # Exact pure-X bitstring over all 2^15 = 32768 errors.
    print("  exact bitstring over 2^15 = 32768 X-errors:")
    g_coh = richardson(lambda t: exact.bitstring_infidelity(c, t, "X").infidelity, 4)
    g_naive = richardson(
        lambda t: exact.bitstring_naive_infidelity(c, t, "X"), 4)
    check("Hamming bitstring gamma_coh", g_coh, 105 / 16, tol=1e-5)
    check("Hamming bitstring gamma_naive", g_naive, 735 / 16, tol=1e-5)
    emit(wp="1A.3", code="[[15,7,3]]", axis="X",
         quantity="bitstring_gamma_coh", value=g_coh)
    emit(wp="1A.3", code="[[15,7,3]]", axis="X",
         quantity="bitstring_gamma_naive", value=g_naive)


# =====================================================================
# STEP 1B.4  toric codes
# =====================================================================
def step_1b_4() -> None:
    print("\n=== STEP 1B.4: 2D toric codes ===")
    for L in (3, 4, 5):
        c = codes3.toric_2d(L)
        v = c.validate(d_x=L, d_z=L, check_weights=(4,))
        print(f"  {c}: n={v['n']} k={v['k']} d={v['d_x']} "
              f"check weights={v['check_weights_x']}")
        assert v["n"] == 2 * L * L and v["k"] == 2
        assert v["d_x"] == L and v["d_z"] == L
        assert v["check_weights_x"] == [4] and v["check_weights_z"] == [4]
        for axis in ("X", "Z"):
            law = sector.sector_law(c, axis, require_anchor=False)
            if law.d_ax % 2 == 1:
                print(f"    {axis}: coh={float(law.gamma_coh):.9f} "
                      f"tw={float(law.gamma_tw):.9f} "
                      f"naive={float(law.gamma_naive):.9f} "
                      f"rho={law.rho_coh:.6f} "
                      f"max active cosets={law.max_active_cosets}")
                for q, val in (("gamma_coh", float(law.gamma_coh)),
                               ("gamma_tw", float(law.gamma_tw)),
                               ("gamma_naive", float(law.gamma_naive)),
                               ("rho", law.rho_coh),
                               ("max_active_cosets", law.max_active_cosets)):
                    emit(wp="1B.4", code=f"toric[[{2*L*L},2,{L}]]", axis=axis,
                         quantity=q, value=val)
            else:
                print(f"    {axis}: opt={float(law.gamma_opt):.9f} "
                      f"Pauli={float(law.gamma_pauli):.9f} "
                      f"tw={float(law.gamma_tw):.9f} rho_opt={law.rho_opt:.6f} "
                      f"rho_Pauli={law.rho_pauli:.6f} "
                      f"max active cosets={law.max_active_cosets}")
                for q, val in (("gamma_opt", float(law.gamma_opt)),
                               ("gamma_Pauli", float(law.gamma_pauli)),
                               ("gamma_tw", float(law.gamma_tw)),
                               ("rho_opt", law.rho_opt),
                               ("rho_Pauli", law.rho_pauli),
                               ("max_active_cosets", law.max_active_cosets)):
                    emit(wp="1B.4", code=f"toric[[{2*L*L},2,{L}]]", axis=axis,
                         quantity=q, value=val)
        # Validate L=3 against the exact bitstring over 2^18.
        if L == 3:
            print("    exact bitstring over 2^18 = 262144 X-errors:")
            g = richardson(
                lambda t: exact.bitstring_infidelity(c, t, "X").infidelity, 4)
            law = sector.sector_law(c, "X", require_anchor=False)
            check("toric L=3 bitstring gamma", g, float(law.gamma_coh),
                  tol=1e-5)
            emit(wp="1B.4", code="toric[[18,2,3]]", axis="X",
                 quantity="bitstring_gamma", value=g)


# =====================================================================
# STEP 1B.5  [[18,4,4]] bivariate bicycle
# =====================================================================
def step_1b_5() -> None:
    print("\n=== STEP 1B.5: [[18,4,4]] bivariate bicycle ===")
    c = codes3.search_bb_18()
    v = c.validate(d_x=4, d_z=4, check_weights=(6,))
    print(f"  {c}: n={v['n']} k={v['k']} d_X={v['d_x']} d_Z={v['d_z']} "
          f"check weights={v['check_weights_x']}")
    assert v["n"] == 18 and v["k"] == 4 and v["d_x"] == 4 and v["d_z"] == 4
    for axis in ("X", "Z"):
        law = sector.sector_law(c, axis)
        print(f"    {axis}: opt={float(law.gamma_opt):.9f} "
              f"Pauli={float(law.gamma_pauli):.9f} tw={float(law.gamma_tw):.9f} "
              f"rho_opt={law.rho_opt:.6f} rho_Pauli={law.rho_pauli:.6f} "
              f"hist={law.active_coset_hist}")
        for q, val in (("gamma_opt", float(law.gamma_opt)),
                       ("gamma_Pauli", float(law.gamma_pauli)),
                       ("gamma_tw", float(law.gamma_tw)),
                       ("rho_opt", law.rho_opt),
                       ("rho_Pauli", law.rho_pauli),
                       ("max_active_cosets", law.max_active_cosets)):
            emit(wp="1B.5", code="BB[[18,4,4]]", axis=axis, quantity=q,
                 value=val)
        # How many weight-2 sectors carry >= 3 active logical cosets?
        n3 = sum(cnt for a, cnt in law.active_coset_hist.items() if a >= 3)
        print(f"    sectors with >= 3 active cosets: {n3} "
              f"(rho_opt < rho_Pauli: {law.rho_opt < law.rho_pauli})")
        emit(wp="1B.5", code="BB[[18,4,4]]", axis=axis,
             quantity="sectors_ge3_cosets", value=n3)
        # Every 3-coset sector must have occupancy pattern (1, 1, 1), so the
        # Walsh unitary acts on the 2-qubit logical subspace as a pure Clifford.
        occ = sector.sector_occupancy(c, axis, w=2, d_ax=4,
                                      require_anchor=False)
        occ.k = c.k
        pats = {tuple(sorted(per.values(), reverse=True))
                for per in occ.counts.values() if len(per) == 3}
        print(f"    occupancy patterns of the 3-coset sectors: {pats}")
        assert pats == {(1, 1, 1)}, f"{axis}: 3-coset pattern {pats}"
        emit(wp="1B.5", code="BB[[18,4,4]]", axis=axis,
             quantity="three_coset_pattern_111", value=str(pats == {(1, 1, 1)}))
    # Exact bitstring over 2^18.
    print("  exact bitstring over 2^18 = 262144 X-errors:")
    g = richardson(lambda t: exact.bitstring_infidelity(c, t, "X").infidelity, 4)
    law = sector.sector_law(c, "X")
    check("BB18 bitstring gamma_Pauli", g, float(law.gamma_pauli), tol=1e-5)
    emit(wp="1B.5", code="BB[[18,4,4]]", axis="X",
         quantity="bitstring_gamma", value=g)
    # Direct finite-theta bitstring validation of the Walsh-Hadamard recovery.
    print("  exact bitstring Walsh-Hadamard recovery over 2^18:")
    g_w = richardson(lambda t: exact.bitstring_walsh_infidelity(c, t, "X"), 4)
    check("BB18 bitstring gamma_opt (Walsh)", g_w, float(law.gamma_opt),
          tol=1e-6)
    emit(wp="1B.5", code="BB[[18,4,4]]", axis="X",
         quantity="bitstring_gamma_opt_walsh", value=g_w)


# =====================================================================
# STEP 1B.6  IBM [[72,12,6]]
# =====================================================================
def step_1b_6() -> None:
    print("\n=== STEP 1B.6: IBM [[72,12,6]] bivariate bicycle ===")
    t0 = time.time()
    c = codes3.ibm_bb_72()
    print(f"  {c}: n={c.n} k={c.k} rank_X={c.rank_x} rank_Z={c.rank_z}")
    assert c.n == 72 and c.k == 12
    assert c.rank_x == 30 and c.rank_z == 30
    assert set(c.check_weights("X")) == {6}
    assert set(c.check_weights("Z")) == {6}
    # H_X H_Z^T = 0.
    from p3lib import gf2
    for i, rx in enumerate(c.HX):
        for j, rz in enumerate(c.HZ):
            assert gf2.parity(rx & rz) == 0, f"H_X[{i}].H_Z[{j}] != 0"
    print("  H_X H_Z^T = 0 (mod 2): OK")

    # No weight <= 4 logical; C(72,3) = 59640 runs in < 5 s.
    print("  distance check (no weight <= 4 logical):")
    for axis in ("X", "Z"):
        d = c.distance(axis, max_weight=4)
        print(f"    d_{axis} > 4: {d is None}")
        assert d is None, f"d_{axis} = {d} <= 4"
        emit(wp="1B.6", code="BB[[72,12,6]]", axis=axis,
             quantity="d_gt_4", value=str(d is None))
    # No weight-3 error has the syndrome of a weight-0,1,2 error.
    print("  no weight-3 error has a weight<=2 syndrome:")
    for axis in ("X", "Z"):
        flip = c._flip_x if axis == "X" else c._flip_z
        low = {0}
        for wt in (1, 2):
            for combo in __import__("itertools").combinations(range(c.n), wt):
                s = 0
                for j in combo:
                    s ^= flip[j]
                low.add(s)
        bad = 0
        for combo in __import__("itertools").combinations(range(c.n), 3):
            s = 0
            for j in combo:
                s ^= flip[j]
            if s in low:
                bad += 1
        print(f"    {axis}: {bad} weight-3 errors with a weight<=2 syndrome")
        assert bad == 0
        emit(wp="1B.6", code="BB[[72,12,6]]", axis=axis,
             quantity="w3_with_low_syndrome", value=bad)

    # Exact weight-3 sector decomposition.
    print("  exact weight-3 sector decomposition:")
    for axis in ("X", "Z"):
        law = sector.sector_law(c, axis, d_ax=6, w=3)
        print(f"    {axis}: opt={float(law.gamma_opt):.9f} "
              f"Pauli={float(law.gamma_pauli):.9f} tw={float(law.gamma_tw):.9f} "
              f"rho_opt={law.rho_opt:.6f} rho_Pauli={law.rho_pauli:.6f}")
        print(f"      sectors={law.n_sectors} "
              f"hist(active cosets)={law.active_coset_hist}")
        for q, val in (("gamma_opt", float(law.gamma_opt)),
                       ("gamma_Pauli", float(law.gamma_pauli)),
                       ("gamma_tw", float(law.gamma_tw)),
                       ("rho_opt", law.rho_opt),
                       ("rho_Pauli", law.rho_pauli),
                       ("n_sectors", law.n_sectors),
                       ("max_active_cosets", law.max_active_cosets)):
            emit(wp="1B.6", code="BB[[72,12,6]]", axis=axis, quantity=q,
                 value=val)
        for a, cnt in sorted(law.active_coset_hist.items()):
            emit(wp="1B.6", code="BB[[72,12,6]]", axis=axis,
                 quantity=f"sectors_with_{a}_cosets", value=cnt)
        print(f"      Walsh-Hadamard beats Pauli: {law.rho_opt < law.rho_pauli}")

        # Every 3-coset sector must have occupancy pattern (1, 1, 1): the
        # Walsh unitary then acts on the 2-qubit logical subspace spanned by
        # {L_2 XOR L_1, L_3 XOR L_1} with X-basis diagonal (+1,+1,+1,-1),
        # i.e. H^{x2} CZ H^{x2} -- a pure 2-qubit logical Clifford.
        occ = sector.sector_occupancy(c, axis, w=3, d_ax=6,
                                      require_anchor=False)
        occ.k = c.k
        pats = {tuple(sorted(per.values(), reverse=True))
                for per in occ.counts.values() if len(per) == 3}
        print(f"      3-coset occupancy patterns: {pats}")
        assert pats == {(1, 1, 1)}, f"{axis}: 3-coset pattern {pats}"
        emit(wp="1B.6", code="BB[[72,12,6]]", axis=axis,
             quantity="three_coset_pattern_111", value=str(pats == {(1, 1, 1)}))

        # The 360 extra weight-3 errors come from the 36 weight-6 X-stabiliser
        # generators: 36 * C(6,3)/2 = 360 sectors whose single active coset
        # carries n_L = 2.  Check the exact error budget
        #   57528*1 + 360*2 + 552*2 + 96*3 = 59640 = C(72,3).
        from collections import Counter
        pat_hist = Counter(tuple(sorted(per.values(), reverse=True))
                           for per in occ.counts.values())
        print(f"      occupancy-pattern histogram: {dict(pat_hist)}")
        assert pat_hist == {(1,): 57528, (2,): 360, (1, 1): 552,
                            (1, 1, 1): 96}, dict(pat_hist)
        two_coset_sectors = [s for s, per in occ.counts.items()
                             if len(per) == 2]
        budget = sum(sum(per.values()) for per in occ.counts.values())
        print(f"      error budget sum_sigma sum_L n = {budget} "
              f"(C(72,3) = {math.comb(72, 3)})")
        assert budget == math.comb(72, 3)
        assert occ.n_errors == math.comb(72, 3)
        emit(wp="1B.6", code="BB[[72,12,6]]", axis=axis,
             quantity="error_budget_total", value=budget)
        n_stab = len(c.HX) if axis == "X" else len(c.HZ)
        assert n_stab == 36
        assert pat_hist[(2,)] == n_stab * math.comb(6, 3) // 2, pat_hist[(2,)]
        print(f"      {pat_hist[(2,)]} n_L=2 sectors = {n_stab} stabilisers * "
              f"C(6,3)/2 = {n_stab * math.comb(6, 3) // 2}")
        emit(wp="1B.6", code="BB[[72,12,6]]", axis=axis,
             quantity="stabiliser_pair_sectors", value=pat_hist[(2,)])

        # Exact d = 6 proof.  (i) No weight-3 error has a syndrome of weight
        # <= 2, so no weight-3 error is degenerate with a weight <= 2 error.
        # (ii) Every 2-coset sector holds exactly two weight-3 errors whose XOR
        # is a weight-6 logical.  Together these rule out d <= 5 and exhibit a
        # weight-6 logical, so d = 6 exactly.
        errs: dict[int, list[int]] = {}
        for combo in itertools.combinations(range(c.n), 3):
            m = 0
            for j in combo:
                m |= 1 << j
            errs.setdefault(c.syndrome(m, axis), []).append(m)
        w6 = 0
        for s in two_coset_sectors:
            pair = errs[s]
            assert len(pair) == 2, (axis, s, len(pair))
            diff = pair[0] ^ pair[1]
            assert gf2.weight(diff) == 6, (axis, s, gf2.weight(diff))
            assert c.is_logical(diff, axis), (axis, s)
            w6 += 1
        print(f"      exact d=6 proof: {w6} weight-6 logicals from 2-coset "
              f"sectors, 0 weight-3 errors with a weight<=2 syndrome")
        emit(wp="1B.6", code="BB[[72,12,6]]", axis=axis,
             quantity="weight6_logicals_from_pairs", value=w6)
    print(f"  elapsed {time.time() - t0:.1f} s")


# =====================================================================
# Subspace identity (all k <= 8 codes)
# =====================================================================
def step_subspace() -> None:
    print("\n=== Subspace identity vs full 2^k FWHT (all k <= 8 codes) ===")
    for nm, fn in (("[[8,4,2]]", codes3.css_8_4_2),
                   ("[[4,2,2]]", codes3.css_4_2_2),
                   ("BB[[18,4,4]]", codes3.search_bb_18),
                   ("toric[[18,2,3]]", lambda: codes3.toric_2d(3))):
        c = fn()
        for axis in ("X", "Z"):
            d = c.distance(axis)
            w = (d + 1) // 2
            occ = sector.sector_occupancy(c, axis, w=w, d_ax=d,
                                          require_anchor=False)
            occ.k = c.k
            dev = sector.assert_subspace_identity(occ)
            print(f"  {nm} {axis}: max dev {dev:.3e}")
            assert dev <= 1e-14
            emit(wp="subspace", code=nm, axis=axis,
                 quantity="fwht_subspace_dev", value=dev)


def main() -> int:
    t0 = time.time()
    np.random.default_rng(SEED)
    step_1a_1()
    step_1a_2()
    step_1a_3()
    step_subspace()
    step_1b_4()
    step_1b_5()
    step_1b_6()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    keys = ["wp", "code", "axis", "quantity", "value"]
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in ROWS:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"\nwrote {OUT} ({len(ROWS)} rows) in {time.time() - t0:.1f} s")
    if FAILS:
        print(f"\n{len(FAILS)} FAILURES:")
        for f_ in FAILS:
            print("  ", f_)
        return 1
    print("all WP1 validations passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
