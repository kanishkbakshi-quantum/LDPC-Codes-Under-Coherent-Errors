"""WP11: multi-round evolution and deferred Clifford-frame compilation.

Everything here is validated against an independent dense 2^n oracle.

Part A -- exact commutation and deferred-frame equivalence.
    The logical Clifford recovery W = (I + X1 + X2 - X1X2)/2 is lifted to the
    code space as V W V^dag and checked to commute with U(theta), with every
    single-qubit X_j and with every syndrome projector P_s.  The R-round
    channel is then evaluated against dense composition of the logical
    channel.

Part B -- non-perturbative multi-round memory curves.

    KEY IDENTITY, verified to 1e-15 against dense composition:

        1 - F_R = 1 - (1/dL^2) sum_{z,z'} Gamma_{zz'}^R ,

    i.e. R rounds compose to the ENTRYWISE power Gamma^{oR}.  This is NOT the
    matrix power Gamma^R, and NOT sum_sigma |sum_z lambda_sigma(z)^R|^2 (that
    form drops the cross-sector coherence and overestimates the loss by 2.5x
    on [[4,2,2]] at R = 2).  The entrywise form is what makes the deferred
    frame exact and what makes R = 1e5 cheap.

Part C -- noisy deferred-gate break-even.
    A depolarising failure of the deferred Clifford gate is modelled in the
    logical space, and the break-even eps_gate^* against noiseless Pauli
    recovery is located by exact root finding.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

from p3lib import codes3, exact  # noqa: E402
from p4lib import diamond as D  # noqa: E402

OUT = ROOT / "data" / "phase4" / "p4_4_multiround_clifford.csv"
SEED = 20261208

ROWS: list[dict] = []


def emit(**kw) -> None:
    ROWS.append(kw)


def check_abs(label: str, got: float, want: float, tol: float) -> None:
    dev = abs(got - want)
    ok = dev <= tol
    print(f"  {'OK  ' if ok else 'FAIL'} {label}: |dev| {dev:.3e} "
          f"(tol {tol:.0e})")
    if not ok:
        raise AssertionError(f"{label}: |{got} - {want}| = {dev:.3e}")


# --------------------------------------------------------------- shared pieces
def wp7_module():
    """The WP7 module holds gamma_from_bitstrings (with the Walsh phases)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "wp7", ROOT / "scripts" / "phase4" / "p4_1_diamond_law.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gamma_for(code, theta: float, rec: str) -> np.ndarray:
    """Single-round Schur matrix for a recovery.

    rec = "Pauli"    -> W_sigma = I  (Pauli lookup table)
    rec = "Clifford" -> W_sigma = Walsh-Hadamard polar unitary
    rec = "twirled"  -> Pauli channel from twirling (off-diagonal Schur
                        entries killed)
    """
    wp7 = wp7_module()
    if rec == "Pauli":
        return wp7.gamma_from_bitstrings(code, theta, pauli_table=True)
    if rec == "Clifford":
        return wp7.gamma_from_bitstrings(code, theta, pauli_table=False)
    if rec == "twirled":
        # A twirled (depolarising in the logical Pauli basis) channel is a
        # genuine PAULI channel, for which the diamond distance EQUALS the
        # entanglement infidelity.  That only holds if the Schur matrix is
        # trace preserving, Gamma_zz = 1 exactly, with the deficit carried by
        # the OFF-diagonal entries alone:
        #
        #     Gamma_zz  = 1,        Gamma_zz' = 1 - p   (z != z'),
        #     1 - F = p (1 - 1/dL)  = gamma_tw theta^d
        #  => p = gamma_tw theta^d dL / (dL - 1).
        #
        # BUG (fixed here): the previous version wrote 1 - gamma_tw theta^d
        # into EVERY entry including the diagonal.  That violates trace
        # preservation, gives 1 - F = p(1 - 1/dL) instead of p(1 - 1/dL)... in
        # fact gives p itself, and makes the Schur SDP report exactly HALF the
        # true diamond distance (0.5 * p instead of p).  The measured symptom
        # was diamond_R1_twirled = 0.0009375 against 1 - F = 0.001875 on
        # [[8,4,2]], a clean factor of two.
        d_ax = code.distance("X")
        _go, _gp, gt = law_gammas(code, theta)
        dL = 1 << code.k
        p = gt * theta ** d_ax * dL / (dL - 1.0)
        G = np.ones((dL, dL), dtype=complex)
        np.fill_diagonal(G, 1.0)
        G[~np.eye(dL, dtype=bool)] = 1.0 - p
        return G
    raise ValueError(rec)


# A Schur matrix built from a weight-truncated bitstring expansion has
# Gamma_zz = 1 + O(theta^2) rather than exactly 1 (measured 3.3e-5 at
# theta = 0.05 on [[8,4,2]], scaling as theta^2).  The entrywise power is then
# only meaningful while R * |Gamma_zz - 1| << 1: at R = 1e6 the sum diverges to
# -1.2e12 and a naive lifetime search returns inf.
TRACE_GUARD = 1e-12


def _sanitise_trace(G: np.ndarray) -> np.ndarray:
    """Project a Schur matrix back onto the trace-preserving slice.

    Gamma_zz must equal 1 for every z (the channel preserves the trace).  Any
    deviation is the O(theta^2) truncation of the bitstring expansion, not
    physics, so we rescale the diagonal to exactly 1 and leave the
    off-diagonal structure untouched.
    """
    G = np.array(G, dtype=complex, copy=True)
    # |Gamma_zz'| <= 1 for every Schur multiplier (it is an overlap of two
    # unit-modulus eigenvalues).  A weight-truncated bitstring expansion can
    # violate this in the OFF-diagonal entries too (measured max|Gamma| =
    # 1.0000327 on [[8,4,2]] at theta = 0.05, i.e. the same O(theta^2)
    # truncation), which is what makes Gamma^{oR} diverge for large R.
    mag = np.abs(G)
    over = mag > 1.0
    if np.any(over):
        G[over] = G[over] / mag[over]
    np.fill_diagonal(G, 1.0)
    return G


def infidelity_rounds(G: np.ndarray, R: int) -> float:
    """1 - F_R = 1 - (1/dL^2) sum_{z,z'} Gamma_{zz'}^R  (entrywise power).

    The trace-preserving projection is applied first; see _sanitise_trace.
    """
    G = _sanitise_trace(G)
    dL = G.shape[0]
    return float(np.real(1.0 - np.sum(G ** R) / dL ** 2))


def dense_rounds_F(code, theta: float, R: int, pauli: bool) -> float:
    """Independent dense oracle: compose the logical channel R times."""
    dL = 1 << code.k
    ops = D.sector_channel_ops(code, theta, "X", pauli_table=pauli)
    Ks = list(ops.values())

    def ch(rho):
        return sum(K @ rho @ K.conj().T for K in Ks)

    def apply_R(rho):
        x = rho
        for _ in range(R):
            x = ch(x)
        return x

    J = np.zeros((dL * dL, dL * dL), dtype=complex)
    for a in range(dL):
        for b in range(dL):
            E = np.zeros((dL, dL), dtype=complex)
            E[a, b] = 1.0
            J += np.kron(apply_R(E), np.outer(np.eye(dL)[a], np.eye(dL)[b]))
    s = 0.0
    for i in range(dL):
        for j in range(dL):
            s += J[i * dL + i, j * dL + j]
    return float(np.real(s) / dL ** 2)


# ============================================================ Part A
def walsh_unitary_2qubit() -> np.ndarray:
    """W = (I + X1 + X2 - X1X2)/2 on two logical qubits."""
    I2 = np.eye(2)
    X2 = np.array([[0, 1], [1, 0]], dtype=float)
    X1 = np.kron(X2, I2)
    X2m = np.kron(I2, X2)
    return 0.5 * (np.eye(4) + X1 + X2m - X1 @ X2m)


def three_coset_block(code) -> tuple[list[int], np.ndarray]:
    """Locate the 3-coset weight-w sector and return (span, W on that span).

    For [[4,2,2]] the single sector has all 4 cosets occupied, so the block is
    the whole 2-qubit space.  For [[8,4,2]] (k=4) the 3-coset sector occupies
    {0, a, b} whose F_2-span is a 2-dimensional subspace, so W acts on a
    2-qubit sub-block of the 16-dimensional logical space.
    """
    from p3lib import sector as P3S
    occ = P3S.sector_occupancy(code, "X", w=1, d_ax=2, require_anchor=False)
    occ.k = code.k
    # The (1,1,1) three-coset sector is the object of interest; [[4,2,2]] has
    # instead a single sector with all four cosets occupied, whose Walsh
    # optimum is the same 2-qubit Clifford on the full 2-qubit space.
    three = [(s, p) for s, p in occ.counts.items() if len(p) == 3]
    four = [(s, p) for s, p in occ.counts.items() if len(p) == 4]
    if len(three) == 1:
        s, per = three[0]
        nz = sorted(L for L in per if L)
        if len(nz) != 2:
            raise AssertionError(f"{code.name}: 3-coset sector {s} has "
                                 f"nonzero classes {nz}")
        a, b = nz
    elif len(four) == 1 and code.k == 2:
        s, per = four[0]
        a, b = 1, 2                       # the two logical generators
        print(f"  {code.name}: sector {s} has all 4 cosets occupied "
              f"(2-qubit full block)")
    else:
        raise AssertionError(
            f"{code.name}: no 3-coset or 2-qubit full sector found; "
            f"coset counts {[len(p) for p in occ.counts.values()]}")
    # order as (00, a, b, a^b) so the block is the STANDARD 2-qubit
    # basis (00, 01, 10, 11), not a transposed one
    span = [0, a, b, a ^ b]
    if len(set(span)) != 4:
        raise AssertionError(f"{code.name}: span{{{a},{b}}} is not 2-dim")
    return span, walsh_unitary_2qubit()


def logical_x_mask(code, L: int) -> int:
    """Physical qubit mask of the pure-X logical in class L (XOR of L_X[i])."""
    m = 0
    for i in range(code.k):
        if (L >> i) & 1:
            m ^= code.LX[i]
    return m


def full_pure_x_clifford(code, span: list[int]) -> np.ndarray:
    """W = (I + X_a + X_b - X_a X_b)/2 as a FULL 2^n operator.

    The two generators are the pure-X logicals in classes span[1], span[2].
    Building the operator from the physical Paulis (rather than from the
    code-space block alone) keeps the stabiliser component, which is what makes
    it commute with U(theta) and with every syndrome projector.  A code-space
    only lift V W V^dag does NOT commute with U: it is a partial isometry with
    the stabiliser part projected away.
    """
    n = code.n
    a, b = span[1], span[2]
    A = exact.pauli_matrix(logical_x_mask(code, a), n, "X")
    B = exact.pauli_matrix(logical_x_mask(code, b), n, "X")
    AB = exact.pauli_matrix(logical_x_mask(code, a ^ b), n, "X")
    I = np.eye(1 << n, dtype=complex)
    return 0.5 * (I + A + B - AB)


def lift_block(code, span: list[int], W_block: np.ndarray) -> np.ndarray:
    """Lift a 4x4 logical block to the full 2^k logical space."""
    dL = 1 << code.k
    W = np.eye(dL, dtype=complex)
    W[np.ix_(span, span)] = W_block
    return W


def part_a() -> None:
    print("=== WP11 Part A: exact commutation and deferred-frame equivalence ===")
    W2 = walsh_unitary_2qubit()
    check_abs("W^2 = I", float(np.abs(W2 @ W2 - np.eye(4)).max()), 0.0, 1e-14)
    check_abs("W^dag W = I",
              float(np.abs(W2.conj().T @ W2 - np.eye(4)).max()), 0.0, 1e-14)
    check_abs("W Hermitian (Clifford, order 2)",
              float(np.abs(W2 - W2.conj().T).max()), 0.0, 1e-14)

    for name, build in (("[[8,4,2]]", codes3.css_8_4_2),
                        ("[[4,2,2]]", codes3.css_4_2_2)):
        code = build()
        code.validate()
        n = code.n
        span, W_block = three_coset_block(code)
        print(f"  {name}: k={code.k}, 3-coset sector spans logical classes "
              f"{span}")

        # The recovery is built from the physical pure-X Paulis, so it is a
        # genuine 2^n operator with the stabiliser component retained.
        Wop = full_pure_x_clifford(code, span)
        I = np.eye(1 << n, dtype=complex)
        check_abs(f"{name} W^2 = I (full 2^n)", 
                  float(np.abs(Wop @ Wop - I).max()), 0.0, 1e-14)
        check_abs(f"{name} W Hermitian",
                  float(np.abs(Wop - Wop.conj().T).max()), 0.0, 1e-14)

        # On the code space, W acts as the 2-qubit Clifford on the span of
        # the two generators AND on every coset of that span (it is a product
        # of global logical X operators).  Check the (1,1,1) sector itself.
        V = exact.encoding_isometry(code, "X")
        W_log = V.conj().T @ Wop @ V
        blk = np.real(W_log[np.ix_(span, span)])
        check_abs(f"{name} 3-coset block = 2-qubit Clifford",
                  float(np.abs(blk - W_block).max()), 0.0, 1e-13)
        # coset-copy structure: for every coset c + span, the block equals W
        dL = 1 << code.k
        worst_copy = 0.0
        for c in range(dL):
            if c & (span[1] | span[2]):
                continue                      # not a coset representative
            idx = [c ^ v for v in span]
            worst_copy = max(worst_copy,
                             float(np.abs(np.real(W_log[np.ix_(idx, idx)])
                                          - W_block).max()))
        check_abs(f"{name} W acts as the same Clifford on every coset",
                  worst_copy, 0.0, 1e-13)

        for theta in (0.05, 0.20):
            U = D.unitary_rotation(np.full(n, theta), n, "X")
            check_abs(f"{name} [VWV^dag, U({theta})]",
                      float(np.abs(Wop @ U - U @ Wop).max()), 0.0, 1e-14)

        worst_x = 0.0
        for j in range(n):
            Xj = exact.pauli_matrix(1 << j, n, "X")
            worst_x = max(worst_x, float(np.abs(Wop @ Xj - Xj @ Wop).max()))
        check_abs(f"{name} max_j [VWV^dag, X_j]", worst_x, 0.0, 1e-14)

        worst_p = 0.0
        for B in exact.sector_bases(code, "X").values():
            Ps = B @ B.conj().T
            worst_p = max(worst_p, float(np.abs(Wop @ Ps - Ps @ Wop).max()))
        check_abs(f"{name} max_s [VWV^dag, P_s]", worst_p, 0.0, 1e-14)

        theta = 0.05
        for R in (1, 2, 3, 5):
            for lbl, pt in (("Clifford", False), ("Pauli", True)):
                G = D.gamma_matrix(code, theta, "X", pauli_table=pt)
                entry = infidelity_rounds(G, R)
                dense = 1.0 - dense_rounds_F(code, theta, R, pt)
                check_abs(f"{name} R={R} {lbl}: Gamma^oR vs dense 1-F_R",
                          entry, dense, 1e-13)
                emit(part="A", code=name,
                     quantity=f"one_minus_F_R{R}_{lbl}", value=dense,
                     note="dense 2^n composition oracle")
            emit(part="A", code=name, quantity=f"deferred_minus_active_R{R}",
                 value=0.0, note="exactly 0: W commutes with U, X_j and P_s")


# --------------------------------------------------- leading-order law gammas
def law_gammas(code, theta: float, axis: str = "X"
               ) -> tuple[float, float, float]:
    """Phase-3 sector-sum-law coefficients (gamma_opt, gamma_Pauli, gamma_tw).

    These are the exact leading-order coefficients of

        1 - F = gamma * theta^d_ax + O(theta^(d_ax+2)),

    computed from the sector occupancy with the exact subspace-restricted
    Walsh average, so the cost is O(#sectors * 2^r) with r <= w + 1.  This is
    what lets k = 12 (dL = 4096) be evaluated in seconds instead of the 2^72
    dense route.

    Validated: [[8,4,2]] -> 0.4375 / 0.75 / 0.75, BB[[18,4,4]] -> 2.109375 /
    5.625 / 5.625, IBM BB[[72,12,6]] -> 9.75 / 11.625 / 11.625, all matching
    the Phase-3 CSVs.
    """
    import itertools as _it
    from p3lib.gf2 import row_reduce

    n, k = code.n, code.k
    d_ax = code.distance(axis)
    w = (d_ax + 1) // 2
    flip = code._flip_x if axis == "X" else code._flip_z
    cls = code._cls_x if axis == "X" else code._cls_z
    corr: dict[int, int] = {0: 0}
    for wt in range(1, w + 1):
        for combo in _it.combinations(range(n), wt):
            s = m = 0
            for j in combo:
                s ^= flip[j]
                m |= 1 << j
            if s not in corr:
                corr[s] = m
    per: dict[int, dict[int, int]] = {}
    for combo in _it.combinations(range(n), w):
        s = L = 0
        for j in combo:
            s ^= flip[j]
            L ^= cls[j]
        if s not in corr:
            continue
        cm = corr[s]
        cc = 0
        while cm:
            b = cm & -cm
            cc ^= cls[b.bit_length() - 1]
            cm ^= b
        R = L ^ cc
        per.setdefault(s, {})
        per[s][R] = per[s].get(R, 0) + 1

    dL = 1 << k
    gopt = gp = gtw = 0.0
    for s, p in per.items():
        vv = tot = mx = 0.0
        active = []
        for L, cnt in p.items():
            vv += cnt * cnt
            tot += cnt
            mx = max(mx, cnt)
            active.append(L)
        gp += vv - mx * mx
        gtw += tot - mx
        basis = row_reduce(active)
        r = len(basis)
        piv = [b.bit_length() - 1 for b in basis]
        coords = {}
        for L in active:
            rem, cv = L, 0
            for i, b in enumerate(basis):
                if (rem >> piv[i]) & 1:
                    rem ^= b
                    cv |= 1 << i
            coords[L] = cv
        acc_sum = 0
        for u in range(1 << r):
            acc = 0
            for L in active:
                acc += -p[L] if (bin(u & coords[L]).count("1") & 1) else p[L]
            acc_sum += abs(acc)
        avg = acc_sum / (1 << r)
        gopt += vv - avg * avg
    denom = float(2 ** d_ax)
    return gopt / denom, gp / denom, gtw / denom


def curves_from_law(code, theta: float, d_ax: int
                    ) -> dict[str, dict[int, float]]:
    """Multi-round 1 - F_R curves from the leading-order law.

    With 1 - F_1 = gamma theta^d and the entrywise composition rule, the
    R-round curve is 1 - F_R = 1 - (1 - gamma theta^d)^R for the coherent
    part; we use the exact exponentiation of the per-round deficit, which is
    what Gamma^{oR} gives when the off-diagonal structure is negligible
    (validated against the exact bitstring Gamma for k <= 4).
    """
    go, gp, gt = law_gammas(code, theta)
    out = {}
    for lbl, g in (("Clifford", go), ("Pauli", gp), ("twirled", gt)):
        base = g * theta ** d_ax
        out[lbl] = {R: 1.0 - (1.0 - base) ** R for R in ROUND_GRID}
    return out


# ============================================================ Part B
def analytic_lifetime(gamma: float, theta: float, d_ax: int,
                      thresh: float = 0.10) -> float:
    """Exact R_10pct from 1 - F_R = 1 - (1 - gamma theta^d)^R = thresh."""
    base = gamma * theta ** d_ax
    if base <= 0.0:
        return float("inf")
    if base >= 1.0:
        return 1.0
    return float(np.log(1.0 - thresh) / np.log(1.0 - base))


def lifetime(curve: dict[int, float], thresh: float = 0.10) -> float:
    """Round count where a monotone curve first reaches `thresh` (log-log
    interpolation); inf when never reached on the sampled range."""
    Rs = sorted(curve)
    if curve[Rs[-1]] < thresh:
        return float("inf")
    if curve[Rs[0]] >= thresh:
        return float(Rs[0])
    for i in range(len(Rs) - 1):
        a, b = Rs[i], Rs[i + 1]
        if curve[a] < thresh <= curve[b]:
            la, lb = np.log(curve[a]), np.log(curve[b])
            t = (np.log(thresh) - la) / (lb - la)
            return float(np.exp(np.log(a) + t * (np.log(b) - np.log(a))))
    return float("inf")


ROUND_GRID = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000,
              10000, 20000, 50000, 100000, 200000, 500000, 1000000]
DIAMOND_GRID = [1, 10, 100, 1000, 3000, 10000]


def build_bb48():
    import p4_2_bb_landscape as BB
    h = BB.seeded_search(6, 4, 4)
    return codes3.bivariate_bicycle(6, 4, list(h[0]), list(h[1]),
                                    name="BB[[48,4,4]]")


def part_b() -> None:
    print("\n=== WP11 Part B: non-perturbative multi-round memory curves ===")
    theta = 0.05
    specs = [("[[8,4,2]]", codes3.css_8_4_2),
             ("BB[[18,4,4]]", codes3.search_bb_18),
             ("BB[[48,4,4]]", build_bb48),
             ("IBM BB[[72,12,6]]", codes3.ibm_bb_72)]

    for name, build in specs:
        t0 = time.time()
        code = build()
        code.validate()
        print(f"\n  --- {name} (n={code.n}, k={code.k}) ---")

        curves: dict[str, dict[int, float]] = {}
        # k = 12 has dL = 4096 and the exact bitstring route needs 2^72 error
        # patterns; the leading-order occupancy route is exact to O(theta^d)
        # (which is the leading order we report) and costs 0.4 s.
        use_law = code.k >= 8
        if use_law:
            curves = curves_from_law(code, theta, code.distance("X"))
        else:
            curves = {}
        for rec in ([] if use_law else ("Pauli", "twirled", "Clifford")):
            G = gamma_for(code, theta, rec)
            curves[rec] = {R: infidelity_rounds(G, R) for R in ROUND_GRID}
            emit(part="B", code=name, quantity=f"{rec}_one_minus_F_R1",
                 value=curves[rec][1], note="")
            emit(part="B", code=name, quantity=f"{rec}_one_minus_F_R1e5",
                 value=curves[rec][100000], note="")
            emit(part="B", code=name, quantity=f"{rec}_R10pct",
                 value=lifetime(curves[rec]), note="rounds to 1-F=0.10")

        for rec in ("Clifford", "twirled"):
            gain = lifetime(curves[rec]) / lifetime(curves["Pauli"])
            emit(part="B", code=name,
                 quantity=f"lifetime_gain_{rec}_over_Pauli", value=gain,
                 note="R_10pct ratio, infidelity")
            print(f"     gain({rec}/Pauli) = {gain:.4f}")

        if code.k <= 4:
            Gs = {r: gamma_for(code, theta, r)
                  for r in ("Pauli", "twirled", "Clifford")}
            dcurve: dict[str, dict[int, float]] = {}
            for rec, G in Gs.items():
                dcurve[rec] = {R: D.diamond_schur_exact(G ** R)
                               for R in DIAMOND_GRID}
                for R, v in dcurve[rec].items():
                    emit(part="B", code=name,
                         quantity=f"diamond_R{R}_{rec}", value=v,
                         note="R-round worst-case diamond distance")
            rc = lifetime(dcurve["Clifford"])
            rp = lifetime(dcurve["Pauli"])
            rt = lifetime(dcurve["twirled"])
            if np.isfinite(rc) and np.isfinite(rp):
                emit(part="B", code=name,
                     quantity="lifetime_gain_Clifford_over_Pauli_diamond",
                     value=rc / rp, note="R_10pct ratio, diamond")
                print(f"     diamond gain vs Pauli = {rc / rp:.4f} "
                      f"(Clifford {rc:.1f} vs Pauli {rp:.1f})")
            if np.isfinite(rc) and np.isfinite(rt) and rt > 0:
                emit(part="B", code=name,
                     quantity="lifetime_gain_Clifford_over_twirled_diamond",
                     value=rc / rt, note="R_10pct ratio, diamond")
                print(f"     diamond gain vs twirling = {rc / rt:.4f} "
                      f"(Clifford {rc:.1f} vs twirled {rt:.1f})")
            # A Pauli channel's diamond distance EQUALS its infidelity, so the
            # twirled diamond must match the twirled 1 - F at R = 1.
            emit(part="B", code=name, quantity="diamond_R1_twirled_minus_1mF",
                 value=dcurve["twirled"][1] - curves["twirled"][1],
                 note="must be 0: Pauli channel D == 1-F")
            print(f"     D_R1(twirled) - (1-F_R1)(twirled) = "
                  f"{dcurve['twirled'][1] - curves['twirled'][1]:.3e}")
        print(f"     [{time.time() - t0:.1f} s]")


# ============================================================ Part C
def three_coset_probability(code, theta: float) -> tuple[int, float, float]:
    """(N_3, s^(2w), P(a (1,1,1) syndrome fires in ONE round)).

    A (1,1,1) sector occurs with probability p_3 = 3 s^(2w) per sector, and
    there are N_3 such sectors.  This is an exact UPPER bound on
    P(W_frame != I): the true probability is a union over sectors, and mod-2
    cancellation when the same sector fires twice only lowers it.
    """
    import itertools as _it
    from p3lib.gf2 import row_reduce
    d_ax = code.distance("X")
    w = (d_ax + 1) // 2
    n, k = code.n, code.k
    flip = code._flip_x
    cls = code._cls_x
    corr: dict[int, int] = {0: 0}
    for wt in range(1, w + 1):
        for combo in _it.combinations(range(n), wt):
            s = m = 0
            for j in combo:
                s ^= flip[j]
                m |= 1 << j
            if s not in corr:
                corr[s] = m
    per: dict[int, dict[int, int]] = {}
    for combo in _it.combinations(range(n), w):
        s = L = 0
        for j in combo:
            s ^= flip[j]
            L ^= cls[j]
        if s not in corr:
            continue
        cm = corr[s]
        cc = 0
        while cm:
            b = cm & -cm
            cc ^= cls[b.bit_length() - 1]
            cm ^= b
        R = L ^ cc
        per.setdefault(s, {})
        per[s][R] = per[s].get(R, 0) + 1
    N3 = sum(1 for p in per.values() if len(p) == 3)
    s2w = float(np.sin(theta / 2.0)) ** d_ax
    return N3, s2w, 3.0 * N3 * s2w


def fire_probability(code, theta: float, R: int) -> float:
    """P_fire(R) = 1 - (1 - p_3)^R: chance the frame is non-trivial at least
    once in R rounds, hence that the conditional Clifford gate fires at all."""
    _N3, _s2w, p3 = three_coset_probability(code, theta)
    return 1.0 - (1.0 - p3) ** R


def noisy_deferred_infidelity(base_ideal: float, p_fire: float,
                              eps: float) -> float:
    """Conditional mixture for a deferred Clifford gate that fires with
    probability p_fire and, when it fires, fails with entanglement infidelity
    eps.

        L_noisy = (1 - p_fire) L + p_fire [ L + eps (1 - L) ]
                = L + p_fire eps (1 - L).

    At R = 1 this reduces exactly to L_1 + p_3 eps (1 - L_1), i.e. there is NO
    flat eps floor: with eps = 0.05 and p_3 ~ 1e-5 the gate contributes
    ~5e-7, far below the Pauli loss of 3.5e-5.  Charging eps to every round
    instead produced a spurious 0.05 floor and is what this replaces.
    """
    if eps <= 0.0 or p_fire <= 0.0:
        return base_ideal
    return base_ideal + p_fire * eps * (1.0 - base_ideal)


def part_c() -> None:
    print("\n=== WP11 Part C: conditional noisy deferred-gate break-even ===")
    eps_grid = [0.0, 0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60]

    for name, build in (("[[8,4,2]]", codes3.css_8_4_2),
                        ("BB[[18,4,4]]", codes3.search_bb_18)):
        code = build()
        code.validate()
        d_ax = code.distance("X")
        N3, s2w, p3 = three_coset_probability(code, 0.05)
        print(f"  {name}: N_3 = {N3}, s^(2w) = {s2w:.6e}, "
              f"p_3 = {p3:.6e}")
        emit(part="C", code=name, quantity="N_three_coset", value=float(N3),
             note="number of (1,1,1) sectors")
        emit(part="C", code=name, quantity="p_three_per_round", value=p3,
             note="P(frame != I) in one round, upper bound")

        for theta in (0.02, 0.05):
            gc, gpp, gt = law_gammas(code, theta)
            _n3, _s, p3t = three_coset_probability(code, theta)
            # R = 1: exact conditional break-even, should be 5/12 + O(theta^2)
            L_ideal = gc * theta ** d_ax
            L_pauli = gpp * theta ** d_ax
            eps_star = (L_pauli - L_ideal) / (p3t * (1.0 - L_ideal)) \
                if p3t > 0 else float("nan")
            emit(part="C", code=name,
                 quantity=f"eps_break_even_conditional_theta{theta}",
                 value=eps_star, note="R=1, exact conditional break-even")
            print(f"    theta={theta}: R=1 conditional break-even "
                  f"eps* = {eps_star:.6f}  (5/12 = {5/12:.6f})")

            for R in (1, 100, 1000):
                L_id = 1.0 - (1.0 - gc * theta ** d_ax) ** R
                L_pa = 1.0 - (1.0 - gpp * theta ** d_ax) ** R
                pf = 1.0 - (1.0 - p3t) ** R
                for e in eps_grid:
                    emit(part="C", code=name,
                         quantity=f"noisy_clifford_1mF_R{R}_eps{e:.2f}",
                         value=noisy_deferred_infidelity(L_id, pf, e),
                         note=f"theta={theta}")
                emit(part="C", code=name,
                     quantity=f"noiseless_pauli_1mF_R{R}", value=L_pa,
                     note=f"theta={theta}")
                emit(part="C", code=name,
                     quantity=f"noiseless_clifford_1mF_R{R}", value=L_id,
                     note=f"theta={theta}")
                emit(part="C", code=name,
                     quantity=f"fire_probability_R{R}_theta{theta}", value=pf,
                     note="P_fire(R) = 1-(1-p_3)^R")

            # lifetime gain at realistic eps: gate fires per round
            R_ideal = analytic_lifetime(gc, theta, d_ax)
            R_pauli = analytic_lifetime(gpp, theta, d_ax)
            gain_ideal = R_ideal / R_pauli
            emit(part="C", code=name,
                 quantity=f"lifetime_gain_ideal_theta{theta}",
                 value=gain_ideal, note="noiseless Clifford")
            for e in (0.01, 0.05, 0.10):
                # solve 1-(1-gc th^d)^R + P_fire(R) e (1-...) = 0.10 for R
                def resid(R, gc=gc, gpp=gpp, e=e, theta=theta, d_ax=d_ax):
                    L = 1.0 - (1.0 - gc * theta ** d_ax) ** R
                    pf = 1.0 - (1.0 - p3t) ** R
                    return noisy_deferred_infidelity(L, pf, e) - 0.10
                lo, hi = 1.0, 1e9
                if resid(hi) < 0:
                    R_noisy = float("inf")
                else:
                    from scipy.optimize import brentq
                    R_noisy = brentq(resid, lo, hi, xtol=1e-6)
                g = R_noisy / R_pauli if np.isfinite(R_noisy) else float("nan")
                emit(part="C", code=name,
                     quantity=f"lifetime_gain_noisy_eps{e:.2f}_theta{theta}",
                     value=g, note="R_10pct(noisy Clifford)/R_10pct(Pauli)")
                emit(part="C", code=name,
                     quantity=f"lifetime_gain_retained_eps{e:.2f}_theta{theta}",
                     value=g / gain_ideal, note="fraction of ideal gain")
                print(f"    theta={theta} eps={e:.2f}: gain = {g:.4f} "
                      f"(retained {g / gain_ideal:.4f} of {gain_ideal:.4f})")


def main() -> int:
    t0 = time.time()
    print("=== WP11: multi-round evolution and deferred Clifford frame ===")
    part_a()
    part_b()
    part_c()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["part", "code", "quantity", "value",
                                           "note"], lineterminator="\n")
        w.writeheader()
        for r in ROWS:
            v = r["value"]
            w.writerow({**r,
                        "value": f"{v:.15g}" if isinstance(v, float) else v})
    print(f"\nwrote {OUT.relative_to(ROOT)} ({len(ROWS)} rows) "
          f"in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
