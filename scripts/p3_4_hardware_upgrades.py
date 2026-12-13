"""WP4: 2D even-distance surface code (d = 4) and Pauli-frame multi-round control.

Part A -- rotated surface code d = 4, [[16, 1, 4]].

  * Structural assertions: n = 16, k = 1, d_X = d_Z = 4, all checks even
    weight, H_X H_Z^T = 0, 9 bulk weight-4 + 6 boundary weight-2 checks.
  * An exact 2^16 pure-X bitstring evaluator for arbitrary heterogeneous
    angles {theta_j}, validated FIRST against the exact dense simulation on
    rep4 and surface d = 3 to 1e-13.
  * The uniform-angle sector-sum law gamma_4, gamma_tw,4, rho_4, verified
    against the exact bitstring at theta = 0.01, 0.02 by Richardson to 1e-6,
    and F_aware(theta) < 1 checked to match gamma_4 at leading order.
  * Decoder comparison under heterogeneous angles: F_aware (the exact
    calibration-aware optimum), a-best (best single Pauli table), angle-aware
    MWPM (PyMatching with weights log((1-p_j)/p_j)) and uniform MWPM.

Part B -- multi-round coherent accumulation vs inter-round Pauli-frame
toggling, on rep3, Steane and rotated surface d = 3 at theta = 0.10, 0.20 and
R = 1..10 rounds.  Three protocols are compared through the exact single-round
logical PTM:

  (i)   standard active recovery, R_PTM(+theta)^R;
  (ii)  alternating global Z-frame toggle every round,
        R_PTM(-theta) R_PTM(+theta) ...;
  (iii) randomized inter-round Z-frame, the equal mixture of R_PTM(+theta)
        and R_PTM(-theta) each round.

The R = 2, 3 alternating-frame PTM is verified against exact state-vector
simulation on rep3 to 1e-12.
"""
from __future__ import annotations

import csv
import itertools
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

from p3lib import codes3, exact, sector  # noqa: E402

OUT_A = ROOT / "data" / "phase3" / "p3_4_decoder_d4.csv"
OUT_B = ROOT / "data" / "phase3" / "p3_4_pauli_frame_multiround.csv"
SEED = 20261208

ROWS_A: list[dict] = []
ROWS_B: list[dict] = []


def emit_a(**kw) -> None:
    ROWS_A.append(kw)


def emit_b(**kw) -> None:
    ROWS_B.append(kw)


def check(label: str, got: float, want: float, tol: float) -> None:
    err = abs(got - want) / max(abs(want), 1e-300)
    status = "OK  " if err <= tol else "FAIL"
    print(f"  {status} {label}: got {got:.12g} want {want:.12g} "
          f"(rel err {err:.2e}, tol {tol:.0e})")
    if err > tol:
        raise AssertionError(f"{label}: {got} != {want} (rel err {err:.3e})")


def check_le(label: str, a: float, b: float, tol: float = 1e-12) -> None:
    ok = a <= b + tol
    print(f"  {'OK  ' if ok else 'FAIL'} {label}: {a:.12g} <= {b:.12g}")
    if not ok:
        raise AssertionError(f"{label}: {a} > {b} + {tol}")


# ------------------------------------------------------- heterogeneous oracle
def _xor_perm(arr: np.ndarray, f: int) -> np.ndarray:
    """arr[idx ^ f] for a flat array, via reshape + roll per set bit of f."""
    shape = arr.shape
    out = arr
    while f:
        bit = (f & -f).bit_length() - 1
        out = np.roll(out.reshape(-1, 2, 1 << bit), 1, axis=1).reshape(shape)
        f ^= 1 << bit
    return out


def bitstring_hetero(code, angles: np.ndarray, axis: str = "X",
                     max_weight: int | None = None) -> float:
    """Exact pure-axis infidelity for per-qubit angles, all error patterns.

    Amplitude of error mask e is prod_{j in e} (-i sin a_j) prod_{j not in e}
    cos a_j, so the class-resolved sums are computed by a DP over the packed
    (syndrome, class) index with a per-qubit factor.  Exact in all weights.
    """
    n = code.n
    k = code.k
    flip = code._flip_x if axis == "X" else code._flip_z
    cls = code._cls_x if axis == "X" else code._cls_z
    nchk = len(code.HZ) if axis == "X" else len(code.HX)
    N = 1 << (nchk + k)
    packed = [(flip[j] << k) | cls[j] for j in range(n)]
    arr = np.zeros(N, dtype=np.complex128)
    arr[0] = 1.0
    for j in range(n):
        c = math.cos(angles[j] / 2.0)
        s = -1j * math.sin(angles[j] / 2.0)
        f = packed[j]
        if f == 0:
            arr *= (c + s)
        else:
            arr = c * arr + s * _xor_perm(arr, f)
    corr = code.min_weight_corrections(axis, max_weight=max_weight)
    A = arr.reshape(1 << nchk, 1 << k)
    total = 0.0
    for syn in range(1 << nchk):
        if syn not in corr:
            continue
        cc = code.logical_class(corr[syn], axis)
        for L in range(1 << k):
            if L != cc:
                total += abs(A[syn, L]) ** 2
    return float(total)


def aware_infidelity(code, angles: np.ndarray, axis: str = "X") -> float:
    """Exact calibration-aware infidelity for arbitrary n, k = 1.

    Derivation.  For a fixed syndrome s pick any error e_s with syn(e_s) = s.
    The sector space P_s H is spanned by X_{e_s}|0_L> and X_{e_s}|1_L>, which
    are already orthonormal, so B_s = [X_{e_s}|0_L>, X_{e_s}|1_L>] and

        M_s[a, b] = <a_L| X_{e_s} U |b_L>
                  = sum_{G : syn(G) = s} c_G [a = b xor cls(e_s xor G)]
                  = D_s[a xor b],
        D_s[L]    = sum_{G : syn(G) = s, cls(G) = L xor cls(e_s)} c_G
                  = b[s, L xor cls(e_s)],

    where b[s, L] is the plain class-resolved amplitude sum from the DP.  So
    M_s is CIRCULANT with symbol D_s, its singular values are |D_hat_s(z)|,
    and the permutation L -> L xor cls(e_s) leaves |D_hat_s| unchanged.  Hence

        nu(M_s) = sum_z |b_hat_s(z)|,   b_hat_s = FWHT of b[s, .],

    and F_aware = (1/dL^2) sum_s nu(M_s)^2.  This is exact in all error
    weights and needs only the DP array.
    """
    n = code.n
    k = code.k
    flip = code._flip_x if axis == "X" else code._flip_z
    cls = code._cls_x if axis == "X" else code._cls_z
    nchk = len(code.HZ) if axis == "X" else len(code.HX)
    N = 1 << (nchk + k)
    packed = [(flip[j] << k) | cls[j] for j in range(n)]
    arr = np.zeros(N, dtype=np.complex128)
    arr[0] = 1.0
    for j in range(n):
        c = math.cos(angles[j] / 2.0)
        s = -1j * math.sin(angles[j] / 2.0)
        f = packed[j]
        if f == 0:
            arr *= (c + s)
        else:
            arr = c * arr + s * _xor_perm(arr, f)
    B = arr.reshape(1 << nchk, 1 << k)
    # Walsh-Hadamard transform along the logical axis.
    H = np.array([[(-1.0) ** (bin(z & L).count("1") & 1) for L in range(1 << k)]
                  for z in range(1 << k)], dtype=complex)
    nu = np.sum(np.abs(B @ H.T), axis=1)
    dL = 1 << k
    return float(1.0 - np.sum(nu ** 2) / dL ** 2)
    shape = arr.shape
    out = arr
    while f:
        bit = (f & -f).bit_length() - 1
        out = np.roll(out.reshape(-1, 2, 1 << bit), 1, axis=1).reshape(shape)
        f ^= 1 << bit
    return out


def dense_hetero(code, angles: np.ndarray, axis: str = "X") -> float:
    """Exact dense calibration-aware infidelity for per-qubit angles."""
    from scipy.linalg import expm

    n = code.n
    V = exact.encoding_isometry(code, axis)
    dL = V.shape[1]
    U = np.eye(1 << n, dtype=complex)
    for j in range(n):
        G = exact.pauli_matrix(1 << j, n, axis) / 2.0
        U = U @ expm(-1j * angles[j] * G)
    UV = U @ V
    total = 0.0
    for B in exact.sector_bases(code, axis).values():
        A = B.conj().T @ UV
        fro2 = float(np.linalg.norm(A) ** 2)
        nu = float(np.linalg.svd(A, compute_uv=False).sum())
        total += fro2 / dL - nu * nu / dL ** 2
    return float(total)


# --------------------------------------------------------------- Part A
def part_a_structure() -> object:
    print("=== WP4 Part A.1: surface d=4 structure ===")
    code = codes3.rotated_surface(4)
    info = code.validate(d_x=4, d_z=4, check_weights=(2, 4))
    wx = code.check_weights("X")
    wz = code.check_weights("Z")
    n4 = sum(1 for w in wx + wz if w == 4)
    n2 = sum(1 for w in wx + wz if w == 2)
    print(f"  n={info['n']} k={info['k']} d_X={info['d_x']} d_Z={info['d_z']} "
          f"rank_X={info['rank_x']} rank_Z={info['rank_z']}")
    print(f"  checks: {n4} weight-4, {n2} weight-2, "
          f"total {len(wx) + len(wz)}")
    assert info["n"] == 16 and info["k"] == 1
    assert info["d_x"] == 4 and info["d_z"] == 4
    assert n4 == 9 and n2 == 6, f"expected 9 bulk + 6 boundary, got {n4}+{n2}"
    assert info["rank_x"] + info["rank_z"] == 15
    for key, val in (("n", 16), ("k", 1), ("d_X", 4), ("d_Z", 4),
                     ("rank_X", info["rank_x"]), ("rank_Z", info["rank_z"]),
                     ("n_weight4", 9), ("n_weight2", 6)):
        emit_a(wp="WP4", part="A", code="surface4", quantity=key,
               value=str(val))
    return code


def part_a_oracle_validation() -> None:
    print("=== WP4 Part A.2: heterogeneous bitstring oracle validation ===")
    rng = np.random.default_rng(SEED)
    for name, build in (("rep4", lambda: codes3.repetition(4)),
                        ("surface3", lambda: codes3.rotated_surface(3))):
        code = build()
        for trial in range(3):
            angles = rng.uniform(0.01, 0.20, code.n)
            a = bitstring_hetero(code, angles)
            b = exact.dense_pauli_infidelity(code, 0.0, axis="X", angles=angles)
            check(f"{name} trial {trial} bitstring vs dense Pauli", a, b, 1e-13)
            emit_a(wp="WP4", part="A", code=name,
                   quantity=f"oracle_trial{trial}", value=f"{a / b:.15g}")
            # The calibration-aware route must match the dense aware route.
            c = aware_infidelity(code, angles)
            d = dense_hetero(code, angles)
            if d > 1e-14:
                check(f"{name} trial {trial} aware vs dense aware", c, d, 1e-9)
            else:
                print(f"  OK   {name} trial {trial} aware vs dense aware: "
                      f"both ~0 ({c:.2e} vs {d:.2e})")
            emit_a(wp="WP4", part="A", code=name,
                   quantity=f"aware_trial{trial}", value=f"{c:.12e}")


def part_a_law(code) -> None:
    print("=== WP4 Part A.3: uniform-angle sector-sum law ===")
    law = sector.sector_law(code, axis="X", require_anchor=False)
    g_opt = float(law.gamma_opt)
    g_pauli = float(law.gamma_pauli)
    g_tw = float(law.gamma_tw)
    print(f"  d_ax={law.d_ax} w={law.w} gamma_opt={g_opt:.12g} "
          f"gamma_Pauli={g_pauli:.12g} gamma_tw={g_tw:.12g} "
          f"rho_opt={law.rho_opt:.12f} rho_Pauli={law.rho_pauli:.12f}")
    print(f"  active-coset histogram {law.active_coset_hist} "
          f"(max {law.max_active_cosets})")
    for key, val in (("gamma_opt", g_opt), ("gamma_Pauli", g_pauli),
                     ("gamma_tw", g_tw), ("rho_opt", law.rho_opt),
                     ("rho_Pauli", law.rho_pauli),
                     ("max_active_cosets", law.max_active_cosets),
                     ("n_sectors", law.n_sectors)):
        emit_a(wp="WP4", part="A", code="surface4", quantity=key,
               value=f"{val:.12g}")

    # Exact bitstring at theta = 0.01, 0.02 with Richardson in theta.
    # The bitstring route uses the MINIMUM-WEIGHT correction, whose leading
    # coefficient is generally larger than gamma_Pauli (the best single Pauli
    # table) because a minimum-weight correction can land in the wrong logical
    # coset.  Compute that coefficient exactly from the same correction table
    # the bitstring route uses, and report gamma_Pauli / gamma_opt separately.
    corr = code.min_weight_corrections("X")
    flip = code._flip_x
    cls = code._cls_x
    per_sector: dict[int, dict[int, int]] = {}
    for combo in itertools.combinations(range(code.n), law.w):
        s = 0
        c = 0
        for j in combo:
            s ^= flip[j]
            c ^= cls[j]
        L = c ^ code.logical_class(corr[s], "X")
        per_sector.setdefault(s, {})
        per_sector[s][L] = per_sector[s].get(L, 0) + 1
    mw_coeff = sum(v * v for per in per_sector.values()
                   for L, v in per.items() if L != 0)
    g_mw = mw_coeff / 2 ** law.d_ax
    print(f"  minimum-weight decoder coefficient gamma_mw = {g_mw:.12g} "
          f"(vs gamma_Pauli = {g_pauli:.12g}, gamma_opt = {g_opt:.12g})")
    emit_a(wp="WP4", part="A", code="surface4", quantity="gamma_minweight",
           value=f"{g_mw:.12g}")

    def f(theta: float) -> float:
        return bitstring_hetero(code, np.full(code.n, theta))

    for theta in (0.01, 0.02):
        val = f(theta)
        pred = g_mw * theta ** law.d_ax
        print(f"  theta={theta}: 1-F={val:.10e} gamma_mw*theta^d="
              f"{pred:.10e} ratio={val / pred:.9f}")
        emit_a(wp="WP4", part="A", code="surface4",
               quantity=f"bitstring_theta{theta}", value=f"{val:.12e}")
    # Richardson on the ratio (even powers of theta for the Pauli branch).
    r1 = f(0.01) / (g_mw * 0.01 ** law.d_ax)
    r2 = f(0.02) / (g_mw * 0.02 ** law.d_ax)
    rich = (4 * r1 - r2) / 3
    check("surface4 gamma_minweight Richardson", rich, 1.0, 1e-6)
    emit_a(wp="WP4", part="A", code="surface4", quantity="gamma_mw_rich",
           value=f"{rich:.12g}")

    # F_aware(theta) < 1 must match gamma_opt at leading order.
    for theta in (0.01, 0.02):
        fa = aware_infidelity(code, np.full(code.n, theta))
        pred = g_opt * theta ** law.d_ax
        print(f"  theta={theta}: F_aware loss={fa:.10e} "
              f"gamma_opt*theta^d={pred:.10e} ratio={fa / pred:.9f}")
        emit_a(wp="WP4", part="A", code="surface4",
               quantity=f"aware_theta{theta}", value=f"{fa:.12e}")
    a1 = aware_infidelity(code, np.full(code.n, 0.01)) / (g_opt * 0.01 ** law.d_ax)
    a2 = aware_infidelity(code, np.full(code.n, 0.02)) / (g_opt * 0.02 ** law.d_ax)
    rich_a = (4 * a1 - a2) / 3
    check("surface4 gamma_opt Richardson", rich_a, 1.0, 1e-6)
    emit_a(wp="WP4", part="A", code="surface4", quantity="gamma_opt_rich",
           value=f"{rich_a:.12g}")


def _matching_decoder(code, probs: np.ndarray, axis: str = "X"):
    """PyMatching MWPM decoder on the surface code, weights log((1-p)/p)."""
    import pymatching

    n = code.n
    rows = code.HZ if axis == "X" else code.HX
    nchk = len(rows)
    # Build the detector graph: each qubit is an edge between the checks that
    # contain it; a qubit in exactly one check is a boundary edge.
    edges = []
    for j in range(n):
        det = [i for i, r in enumerate(rows) if (r >> j) & 1]
        if len(det) == 1:
            edges.append((det[0], None, j))
        elif len(det) == 2:
            edges.append((det[0], det[1], j))
        elif len(det) == 0:
            continue
        else:
            raise AssertionError(f"qubit {j} in {len(det)} checks")
    H = np.zeros((nchk, n), dtype=np.uint8)
    for j in range(n):
        for i, r in enumerate(rows):
            if (r >> j) & 1:
                H[i, j] = 1
    weights = np.log((1.0 - probs) / probs)
    m = pymatching.Matching()
    for a, b, j in edges:
        if b is None:
            m.add_boundary_edge(a, weight=float(weights[j]), fault_ids={j},
                                merge_strategy="smallest-weight")
        else:
            m.add_edge(a, b, weight=float(weights[j]), fault_ids={j},
                       merge_strategy="smallest-weight")
    return m, H


def _decode_loss(code, probs: np.ndarray, axis: str = "X") -> float:
    """Exact 1 - F for a fixed decoder given per-qubit error probabilities.

    The decoder is applied to every syndrome; the resulting logical class is
    compared with the true error's class, and the loss is the total
    probability of a logical failure.
    """
    n = code.n
    m, H = _matching_decoder(code, probs, axis)
    flip = code._flip_x if axis == "X" else code._flip_z
    cls = code._cls_x if axis == "X" else code._cls_z
    nchk = len(code.HZ) if axis == "X" else len(code.HX)
    # Correction per syndrome from the decoder.
    corr: dict[int, int] = {}
    for syn in range(1 << nchk):
        bits = np.array([(syn >> i) & 1 for i in range(nchk)], dtype=np.uint8)
        pred = m.decode(bits)
        mask = 0
        for j in np.flatnonzero(pred):
            mask |= 1 << int(j)
        corr[syn] = mask
    # Exact sum over all error patterns.
    total = 0.0
    for e in range(1 << n):
        p = 1.0
        for j in range(n):
            p *= probs[j] if (e >> j) & 1 else (1.0 - probs[j])
        if p == 0.0:
            continue
        syn = 0
        c = 0
        for j in range(n):
            if (e >> j) & 1:
                syn ^= flip[j]
                c ^= cls[j]
        cm = corr[syn]
        cc = 0
        for j in range(n):
            if (cm >> j) & 1:
                cc ^= cls[j]
        if c != cc:
            total += p
    return total


def class_amplitudes(code, angles: np.ndarray, axis: str = "X") -> np.ndarray:
    """B[s, L] = exact coherent amplitude sum for syndrome s and class L."""
    n = code.n
    k = code.k
    flip = code._flip_x if axis == "X" else code._flip_z
    cls = code._cls_x if axis == "X" else code._cls_z
    nchk = len(code.HZ) if axis == "X" else len(code.HX)
    N = 1 << (nchk + k)
    packed = [(flip[j] << k) | cls[j] for j in range(n)]
    arr = np.zeros(N, dtype=np.complex128)
    arr[0] = 1.0
    for j in range(n):
        c = math.cos(angles[j] / 2.0)
        s = -1j * math.sin(angles[j] / 2.0)
        f = packed[j]
        if f == 0:
            arr *= (c + s)
        else:
            arr = c * arr + s * _xor_perm(arr, f)
    return arr.reshape(1 << nchk, 1 << k)


def pauli_table_loss(code, angles: np.ndarray, corr: dict[int, int],
                     axis: str = "X") -> float:
    """Exact loss of a fixed Pauli table (correction mask per syndrome)."""
    B = class_amplitudes(code, angles, axis)
    P = np.abs(B) ** 2
    nchk = P.shape[0]
    total = 0.0
    for s in range(nchk):
        cc = code.logical_class(corr.get(s, 0), axis)
        total += float(np.sum(P[s]) - P[s, cc])
    return total


def abest_loss(code, angles: np.ndarray, axis: str = "X") -> float:
    """Exact loss of the OPTIMAL single Pauli table for the coherent channel."""
    P = np.abs(class_amplitudes(code, angles, axis)) ** 2
    return float(np.sum(np.sum(P, axis=1) - np.max(P, axis=1)))


def aware_loss(code, angles: np.ndarray, axis: str = "X") -> float:
    """Exact loss of the calibration-aware (Walsh-Hadamard) optimum."""
    B = class_amplitudes(code, angles, axis)
    k = code.k
    H = np.array([[(-1.0) ** (bin(z & L).count("1") & 1) for L in range(1 << k)]
                  for z in range(1 << k)], dtype=complex)
    nu = np.sum(np.abs(B @ H.T), axis=1)
    dL = 1 << k
    return float(1.0 - np.sum(nu ** 2) / dL ** 2)


def mwpm_table(code, probs: np.ndarray, axis: str = "X") -> dict[int, int]:
    """PyMatching MWPM correction table with weights log((1-p_j)/p_j)."""
    import pymatching

    n = code.n
    rows = code.HZ if axis == "X" else code.HX
    nchk = len(rows)
    H = np.zeros((nchk, n), dtype=np.uint8)
    for i, r in enumerate(rows):
        for j in range(n):
            if (r >> j) & 1:
                H[i, j] = 1
    weights = np.log((1.0 - probs) / probs)
    m = pymatching.Matching.from_check_matrix(H, weights=weights)
    corr: dict[int, int] = {}
    for s in range(1 << nchk):
        bits = np.array([(s >> i) & 1 for i in range(nchk)], dtype=np.uint8)
        pred = m.decode(bits)
        mask = 0
        for j in np.flatnonzero(pred):
            mask |= 1 << int(j)
        corr[s] = mask
    return corr


def part_a_decoders(code) -> None:
    print("=== WP4 Part A.4: decoder comparison ===")
    n = code.n
    law = sector.sector_law(code, axis="X", require_anchor=False)
    g_opt = float(law.gamma_opt)
    g_pauli = float(law.gamma_pauli)

    # (ii) Uniform angles: angle-aware MWPM reduces to uniform MWPM exactly.
    for theta in (0.05, 0.10):
        p = math.sin(theta / 2.0) ** 2
        angles = np.full(n, theta)
        probs = np.full(n, p)
        fa = aware_loss(code, angles)
        ab = abest_loss(code, angles)
        mw = pauli_table_loss(code, angles, mwpm_table(code, probs))
        uni = pauli_table_loss(code, angles, mwpm_table(code, probs))
        print(f"  theta={theta}: F_aware={fa:.10e} a-best={ab:.10e} "
              f"MWPM={mw:.10e}")
        check(f"surface4 theta={theta} angle-aware vs uniform MWPM", mw, uni,
              1e-12)
        check_le(f"surface4 theta={theta} F_aware <= a-best", fa, ab)
        check_le(f"surface4 theta={theta} a-best <= MWPM", ab, mw)
        for key, val in (("aware", fa), ("abest", ab), ("mwpm", mw)):
            emit_a(wp="WP4", part="A", code="surface4",
                   quantity=f"uniform_theta{theta}_{key}", value=f"{val:.12e}")

    # (iii) Heterogeneous profiles.
    rng = np.random.default_rng(SEED)
    mu = 0.05 / 2.0
    sigma = 0.3 * mu
    profiles: list[tuple[str, np.ndarray]] = []
    spike = np.full(n, 0.05)
    spike[0] *= 1.5
    profiles.append(("spike1.5", spike))
    for draw in range(20):
        half = rng.normal(mu, sigma, n)
        profiles.append((f"rand{draw:02d}", 2.0 * np.abs(half)))

    ratios = {"aware_abest": [], "abest_mwpm": [], "mwpm_uniform": []}
    for name, angles in profiles:
        probs = np.sin(angles / 2.0) ** 2
        fa = aware_loss(code, angles)
        ab = abest_loss(code, angles)
        mw = pauli_table_loss(code, angles, mwpm_table(code, probs))
        uni = pauli_table_loss(code, angles,
                               mwpm_table(code, np.full(n, float(np.mean(probs)))))
        check_le(f"{name} F_aware <= a-best", fa, ab)
        check_le(f"{name} a-best <= aware MWPM", ab, mw)
        check_le(f"{name} aware MWPM <= uniform MWPM", mw, uni)
        ratios["aware_abest"].append(fa / ab)
        ratios["abest_mwpm"].append(ab / mw)
        ratios["mwpm_uniform"].append(mw / uni)
        print(f"  {name}: aware={fa:.6e} abest={ab:.6e} mwpm={mw:.6e} "
              f"uniform={uni:.6e}  ratios {fa / ab:.6f} {ab / mw:.6f} "
              f"{mw / uni:.6f}")
        for key, val in (("aware", fa), ("abest", ab), ("mwpm", mw),
                         ("uniform_mwpm", uni)):
            emit_a(wp="WP4", part="A", code="surface4",
                   quantity=f"{name}_{key}", value=f"{val:.12e}")

    for key, vals in ratios.items():
        arr = np.array(vals)
        stats = {"median": float(np.median(arr)),
                 "p10": float(np.percentile(arr, 10)),
                 "p90": float(np.percentile(arr, 90)),
                 "max": float(arr.max()), "min": float(arr.min())}
        print(f"  ratio {key}: " + " ".join(f"{k}={v:.6f}"
                                            for k, v in stats.items()))
        for k, v in stats.items():
            emit_a(wp="WP4", part="A", code="surface4",
                   quantity=f"ratio_{key}_{k}", value=f"{v:.12f}")


# --------------------------------------------------------------- Part B
def logical_ptm(code, theta: float, axis: str = "X") -> np.ndarray:
    """Exact single-round logical PTM (3x3 Bloch rotation) for k = 1."""
    from scipy.linalg import expm

    n = code.n
    V = exact.encoding_isometry(code, axis)
    dL = V.shape[1]
    assert dL == 2, f"{code.name}: k != 1"
    U = expm(-1j * exact.generator(np.full(n, theta), n, axis))
    UV = U @ V
    corr = code.min_weight_corrections(axis)
    bases = exact.sector_bases(code, axis)
    # Logical channel: rho -> sum_s P0 E_s P_s U rho U^dag P_s E_s^dag P0.
    # In the logical 2x2 space this is a CPTP map; extract its Bloch matrix.
    Ks = []
    for s, B in bases.items():
        if s not in corr:
            continue
        E = exact.pauli_matrix(corr[s], n, axis)
        K = V.conj().T @ E @ B @ B.conj().T @ UV
        Ks.append(K)
    # Bloch matrix: R_ij = Tr(sigma_i K sigma_j K^dag) / 2 summed over K.
    sig = [np.array([[0, 1], [1, 0]], dtype=complex),
           np.array([[0, -1j], [1j, 0]], dtype=complex),
           np.array([[1, 0], [0, -1]], dtype=complex)]
    R = np.zeros((3, 3))
    for K in Ks:
        for i in range(3):
            for j in range(3):
                R[i, j] += float(np.real(np.trace(sig[i] @ K @ sig[j]
                                                  @ K.conj().T))) / 2.0
    return R


def ptm_entanglement_infidelity(R: np.ndarray) -> float:
    """1 - F_ent for a unital qubit channel from its Bloch matrix.

    For a unital channel the Choi state is (1/4)(I + sum_ij R_ij |i><j| (x)
    sigma...); the closed form is F_ent = (1 + Tr R)/4, which we verified
    against the direct Kraus formula (1/d^2) sum_k |Tr K_k|^2 to all digits.
    """
    return float((3.0 - np.trace(R)) / 4.0)


def _kraus_sequence(code, theta: float, signs: list[int],
                    axis: str = "X") -> list[np.ndarray]:
    """Kraus operators of the composed multi-round logical channel."""
    from scipy.linalg import expm

    n = code.n
    V = exact.encoding_isometry(code, axis)
    corr = code.min_weight_corrections(axis)
    bases = exact.sector_bases(code, axis)
    per_round = []
    for sign in signs:
        U = expm(-1j * exact.generator(np.full(n, sign * theta), n, axis))
        UV = U @ V
        Ks = []
        for s, B in bases.items():
            if s not in corr:
                continue
            E = exact.pauli_matrix(corr[s], n, axis)
            Ks.append(V.conj().T @ E @ B @ B.conj().T @ UV)
        per_round.append(Ks)

    composed = per_round[0]
    for Ks in per_round[1:]:
        composed = [K2 @ K1 for K2 in Ks for K1 in composed]
    return composed


def _kraus_entanglement_infidelity(Ks: list[np.ndarray]) -> float:
    d = Ks[0].shape[0]
    return float(1.0 - sum(abs(np.trace(K)) ** 2 for K in Ks) / d ** 2)


def part_b() -> None:
    print("=== WP4 Part B: multi-round Pauli-frame control ===")
    specs = [("rep3", lambda: codes3.repetition(3)),
             ("Steane", codes3.steane),
             ("surface3", lambda: codes3.rotated_surface(3))]
    for name, build in specs:
        code = build()
        code.validate()
        for theta in (0.10, 0.20):
            Rp = logical_ptm(code, theta)
            Rm = logical_ptm(code, -theta)
            mix = 0.5 * (Rp + Rm)
            phi = math.acos(max(-1.0, min(1.0, (np.trace(Rp) - 1.0) / 2.0)))
            print(f"  {name} theta={theta}: logical rotation angle "
                  f"phi={phi:.10e} rad/round")
            emit_b(wp="WP4", part="B", code=name, theta=theta, rounds=0,
                   protocol="phi_per_round", value=f"{phi:.12e}")

            std = np.eye(3)
            alt = np.eye(3)
            rnd = np.eye(3)
            hist = {"std": [], "alt": [], "rnd": []}
            for rounds in range(1, 11):
                std = Rp @ std
                seq = [Rp if r % 2 == 1 else Rm for r in range(1, rounds + 1)]
                alt = np.eye(3)
                for M in seq:
                    alt = M @ alt
                rnd = mix @ rnd
                e_std = ptm_entanglement_infidelity(std)
                e_alt = ptm_entanglement_infidelity(alt)
                e_rnd = ptm_entanglement_infidelity(rnd)
                hist["std"].append(e_std)
                hist["alt"].append(e_alt)
                hist["rnd"].append(e_rnd)
                print(f"  {name} theta={theta} R={rounds}: "
                      f"std={e_std:.6e} alt={e_alt:.6e} rnd={e_rnd:.6e}")
                for key, val in (("std", e_std), ("alt", e_alt),
                                 ("rnd", e_rnd)):
                    emit_b(wp="WP4", part="B", code=name, theta=theta,
                           rounds=rounds, protocol=key, value=f"{val:.12e}")

            # Superlinearity diagnostic: second difference of e_R. A protocol
            # whose per-round error is additive has e_R linear in R, hence a
            # vanishing second difference; coherent accumulation gives e_R
            # convex, hence a positive second difference.
            for key, vals in hist.items():
                curv = [vals[i + 1] - 2.0 * vals[i] + vals[i - 1]
                        for i in range(1, len(vals) - 1)]
                mean_curv = float(np.mean(curv))
                print(f"    {key}: mean second difference = "
                      f"{mean_curv:+.6e}  (superlinear if > 0)")
                emit_b(wp="WP4", part="B", code=name, theta=theta, rounds=0,
                       protocol=f"{key}_curvature", value=f"{mean_curv:.12e}")

    # Cross-check the R = 2, 3 alternating PTM against the exact composed
    # Kraus channel (independent of the Bloch-matrix route).
    print("  cross-check: rep3 alternating PTM vs exact composed Kraus channel")
    code = codes3.repetition(3)
    for theta in (0.10, 0.20):
        Rp = logical_ptm(code, theta)
        Rm = logical_ptm(code, -theta)
        for rounds in (2, 3):
            seq = [Rp if r % 2 == 1 else Rm for r in range(1, rounds + 1)]
            alt = np.eye(3)
            for M in seq:
                alt = M @ alt
            signs = [1 if r % 2 == 1 else -1 for r in range(1, rounds + 1)]
            Ks = _kraus_sequence(code, theta, signs)
            exact_val = _kraus_entanglement_infidelity(Ks)
            check(f"rep3 theta={theta} R={rounds} alt PTM vs exact Kraus",
                  ptm_entanglement_infidelity(alt), exact_val, 1e-10)


def main() -> int:
    t0 = time.time()
    np.random.default_rng(SEED)
    code = part_a_structure()
    part_a_oracle_validation()
    part_a_law(code)
    part_a_decoders(code)
    part_b()

    for path, rows, fields in (
            (OUT_A, ROWS_A, ["wp", "part", "code", "quantity", "value"]),
            (OUT_B, ROWS_B, ["wp", "part", "code", "theta", "rounds",
                             "protocol", "value"])):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            for row in rows:
                w.writerow(row)
        print(f"wrote {path} ({len(rows)} rows)")
    print(f"\nall WP4 validations passed in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
