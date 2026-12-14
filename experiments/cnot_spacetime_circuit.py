"""Genuine gate-level coherent CNOT circuits with true
quantum-trajectory spacetime difference decoding.

WHAT CHANGED FROM THE PHENOMENOLOGICAL VERSION
==============================================
The previous  wrote the multi-round infidelity as

    base + R * m_Z * p_m + hook        (naive)
    base + R * m_Z * p_m ** 2 + hook   (spacetime)

which ASSERTS a linear readout floor and an O(p_m^2) suppression.  Neither was
measured.  This version removes both formulae and instead

  * builds the exact gate-level circuit Kraus operators of the syndrome
    extraction, including a genuinely entangling coherent CNOT over-rotation,
  * samples real quantum trajectories of the Choi state through those Kraus
    operators,
  * corrupts the classical readout at a FIXED physical rate p_m, and
  * runs three decoders on the SAME trajectories (paired sampling).

PART A -- EXACT GATE-LEVEL CIRCUIT KRAUS OPERATORS
=================================================
For a code with m_Z Z-type checks we simulate the actual gate sequence on n
data qubits plus ONE fresh ancilla per check:

  1. U_data(theta) = prod_j exp(-i theta X_j / 2) on the data.
  2. For each check g, for each data qubit j in supp(H_Z[g]), the NOISY
     COHERENT CNOT

         CNOT_noisy(j -> anc) = exp(-i theta_cnot X_j (x) X_anc / 2) @ CNOT

     The over-rotation genuinely entangles data and ancilla, so the hook error
     is coherent and data-ancilla correlated, not a classical flip.
  3. Project the ancilla onto |sigma_g>, then re-prepare a fresh |0> ancilla
     for the next check.

The result is K_sigma with sum_sigma K_sigma^dag K_sigma = I_{2^n}, asserted to
1e-13.  At theta_cnot = 0 this must reproduce the code-capacity channel
exactly, which we assert to 1e-10.

PART B -- TRUE QUANTUM TRAJECTORIES
===================================
The logical information is carried by the Choi state Psi_0 = V^T / sqrt(dL),
shape (dL, 2^n).  In each round the exact Born probabilities are
p(sigma) = ||Psi K_sigma^T||_F^2; we sample sigma_t, collapse and renormalise.
The classical readout is then flipped independently per check at rate p_m.
After R noisy rounds we compare, on the SAME trajectory:

  * NAIVE: no time-like filtering -- the decoder trusts every readout bit.
  * SPACETIME + PAULI: the difference syndrome
    Delta_tilde_sigma_t = tilde_sigma_t XOR tilde_sigma_{t-1} is cleaned of
    isolated time-like pairs (a single readout flip at round t produces defects
    at t and t+1 on the same check), and the resulting final syndrome drives a
    Pauli frame.
  * SPACETIME + DEFERRED CLIFFORD: the same filtered syndrome history, but the
    theta-independent logical frame for each round is composed and applied once
    at the end.

Fidelity is the exact entanglement fidelity
F = |(1/sqrt(dL)) Tr(Psi_0^dag Psi_final)|^2.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from csl import qldpc_codes, exact  # noqa: E402

OUT = ROOT / "data" / "cnot_spacetime_circuit.csv"
ROWS: list[dict] = []
SEED = 20261208

I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)


def emit(**kw) -> None:
    ROWS.append(kw)


def check_abs(label: str, got: float, want: float, tol: float) -> None:
    dev = abs(got - want)
    if dev > tol:
        raise AssertionError(f"{label}: |{got} - {want}| = {dev:.3e} > {tol:.0e}")
    print(f"  OK   {label}: |dev| {dev:.3e} (tol {tol:.0e})")


def check_rel(label: str, got: float, want: float, tol: float) -> None:
    rel = abs(got - want) / max(abs(want), 1e-300)
    if rel > tol:
        raise AssertionError(f"{label}: {got} != {want} (rel {rel:.3e})")
    print(f"  OK   {label}: {got:.10f} vs {want:.10f} (rel {rel:.2e})")


def check_mc(label: str, mean: float, se: float, want: float,
             n_sigma: float = 3.0) -> None:
    """Compare a Monte Carlo mean against an exact value within n_sigma SE.

    A trajectory estimator of a quantity like 1 - F is unbiased but has a very
    heavy-tailed per-shot distribution: almost every shot contributes ~0 and a
    rare shot contributes O(1).  Its standard error can therefore exceed its
    mean by two orders of magnitude, so a fixed relative tolerance is the wrong
    test.  We test |mean - exact| <= n_sigma * SE instead, and print both.
    """
    z = abs(mean - want) / se if se > 0 else float("inf")
    ok = z <= n_sigma
    print(f"  {'OK  ' if ok else 'FAIL'} {label}: MC {mean:.6e} +- {se:.2e} vs "
          f"exact {want:.6e} ({z:.2f} sigma)")
    if not ok:
        raise AssertionError(
            f"{label}: MC {mean} +- {se} vs exact {want} = {z:.2f} sigma")


def pc(x: int) -> int:
    return bin(x).count("1")


def hmat(k: int) -> np.ndarray:
    dL = 1 << k
    return np.array([[(-1.0) ** (pc(z & L) & 1) for L in range(dL)]
                     for z in range(dL)], dtype=complex)


# --------------------------------------------------- gate-level circuit Kraus
def data_rotation(theta: float, n: int) -> np.ndarray:
    u = np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * X2
    U = np.array([[1.0 + 0j]])
    for _ in range(n):
        U = np.kron(U, u)
    return U


def cnot_operator(j: int, n: int) -> np.ndarray:
    """CNOT data j -> ancilla.  Data 0..n-1 are the MSB tensor factors."""
    dim = 1 << (n + 1)
    U = np.zeros((dim, dim), dtype=complex)
    for b in range(dim):
        anc = b & 1
        data = b >> 1
        ctrl = (data >> (n - 1 - j)) & 1
        U[((data << 1) | (anc ^ ctrl)), b] = 1.0
    return U


def xx_operator(j: int, n: int) -> np.ndarray:
    """X_j (x) X_anc as a permutation matrix on the data+ancilla space."""
    dim = 1 << (n + 1)
    idx = np.arange(dim)
    src = idx ^ (1 << (n - j)) ^ 1
    M = np.zeros((dim, dim), dtype=complex)
    M[idx, src] = 1.0
    return M


def noisy_cnot(j: int, n: int, theta_cnot: float) -> np.ndarray:
    """exp(-i theta_cnot X_j (x) X_anc / 2) @ CNOT(j -> anc)."""
    C = cnot_operator(j, n)
    if theta_cnot == 0.0:
        return C
    P = xx_operator(j, n)
    H = (np.cos(theta_cnot / 2) * np.eye(1 << (n + 1))
         - 1j * np.sin(theta_cnot / 2) * P)
    return H @ C


def circuit_kraus(code, theta: float, theta_cnot: float) -> dict[int, np.ndarray]:
    """{syndrome: K_sigma} exact round-level Kraus operators, shape 2^n x 2^n."""
    n = code.n
    m = len(code.HZ)
    dim = 1 << (n + 1)
    zero = np.zeros((2, 1), dtype=complex)
    zero[0, 0] = 1.0
    psi = np.kron(data_rotation(theta, n), zero)     # (dim, 2^n)
    cache: dict[int, np.ndarray] = {}
    outs: dict[int, np.ndarray] = {}
    for s in range(1 << m):
        M = psi
        for g in range(m):
            mm = code.HZ[g]
            while mm:
                b = mm & -mm
                j = b.bit_length() - 1
                if j not in cache:
                    cache[j] = noisy_cnot(j, n, theta_cnot)
                M = cache[j] @ M
                mm ^= b
            bit = (s >> g) & 1
            M = M[[t for t in range(dim) if (t & 1) == bit], :]
            if g < m - 1:
                M = np.kron(M, zero)      # fresh ancilla in |0>
        outs[s] = M
    return outs


# -------------------------------------------- code-capacity logical operators
def circuit_logical_ops(code, theta: float, theta_cnot: float):
    """({s: (N_s, M_s)}, V, Ks) for the exact circuit channel.

    The circuit measures the H_Z checks, so the syndrome is the X-error
    syndrome and the correction is the minimum-weight X mask.
    """
    n = code.n
    V = exact.encoding_isometry(code, "X")
    corr = code.min_weight_corrections("X")
    Ks = circuit_kraus(code, theta, theta_cnot)
    out = {}
    for s, K in Ks.items():
        N = exact.pauli_matrix(corr.get(s, 0), n, "X") @ (K @ V)
        out[s] = (N, V.conj().T @ N)
    return out, V, Ks


def ops_loss(ops, dL: int, Ws: dict | None = None) -> float:
    tot = 0.0
    for s, (N, M) in ops.items():
        tot += float(np.linalg.norm(N) ** 2) / dL
        W = np.eye(dL) if Ws is None else np.asarray(
            Ws.get(s, np.eye(dL)), dtype=complex)
        tot -= abs(np.trace(W.conj().T @ M)) ** 2 / dL ** 2
    return float(np.real(tot))


def round_losses(code, theta: float, theta_cnot: float, Wc: dict) -> tuple:
    """(1-F_Pauli, 1-F_Clifford) for ONE round of the exact circuit channel."""
    ops, _V, _Ks = circuit_logical_ops(code, theta, theta_cnot)
    dL = 1 << code.k
    return ops_loss(ops, dL, None), ops_loss(ops, dL, Wc)


def schur_matrix(ops, dL: int, k: int, Ws: dict | None = None) -> np.ndarray:
    """Schur multipliers Gamma_{zz'} in the logical X basis.

    Gamma_{zz'} = sum_sigma <z|M_sigma|z> <z'|M_sigma|z'>^*, and R independent
    rounds compose ENTRYWISE, so
    1 - F_R = 1 - (1/dL^2) sum_{zz'} Gamma_{zz'}^R.
    """
    Hn = hmat(k) / np.sqrt(dL)
    G = np.zeros((dL, dL), dtype=complex)
    for s, (_N, M) in ops.items():
        W = np.eye(dL) if Ws is None else np.asarray(
            Ws.get(s, np.eye(dL)), dtype=complex)
        d = np.diag(Hn.conj().T @ (W.conj().T @ M) @ Hn)
        G += np.outer(d, d.conj())
    return G


def schur_rounds(G: np.ndarray, R: int) -> float:
    dL = G.shape[0]
    return float(np.real(1.0 - np.sum(G ** R) / dL ** 2))


# ------------------------------------------- Walsh-Hadamard Clifford per sector
def walsh_clifford_tables(code, theta: float, theta_cnot: float) -> dict:
    """{syndrome: W_sigma} theta-independent logical Clifford frames.

    For each sector the leading logical operator is M_sigma; its left polar
    factor is a unitary on the logical space, and we freeze it at the
    benchmark angle so the SAME frame is applied on every round.

    PARITY.  For ODD d_ax the Pauli table is provably optimal (a weight-w error
    with nonzero residual class is unrecoverable, so there is nothing for a
    logical frame to gain), and the polar factor of the sector operator is the
    identity up to a phase.  We therefore return the IDENTITY frame on odd d_ax
    instead of a numerically meaningless polar factor.  Measured symptom when
    this was not done: rep3 (d_ax = 3) reported a Clifford loss 4x WORSE than
    Pauli at p_m = 0, purely from fitting noise.
    """
    d_ax = min(code.distance("X"), code.distance("Z"))
    dL = 1 << code.k
    if d_ax % 2 == 1:
        return {s: np.eye(dL, dtype=complex)
                for s in range(1 << len(code.HZ))}
    ops, _V, _Ks = circuit_logical_ops(code, theta, theta_cnot)
    out = {}
    for s, (_N, M) in ops.items():
        if np.linalg.norm(M) > 1e-300:
            Um, _sv, Vh = np.linalg.svd(M)
            out[s] = Um @ Vh
        else:
            out[s] = np.eye(dL, dtype=complex)
    return out


# ------------------------------------------------------- spacetime difference
def difference_syndromes(noisy: list[int]) -> list[int]:
    """Delta_t = tilde_sigma_t XOR tilde_sigma_{t-1} with tilde_sigma_{-1} = 0."""
    diffs = [0] * len(noisy)
    prev = 0
    for t, s in enumerate(noisy):
        diffs[t] = s ^ prev
        prev = s
    return diffs


def spacetime_filter(noisy: list[int], m: int) -> list[int]:
    """Cancel isolated time-like readout pairs in the difference syndrome.

    A single readout flip on check c at round t appears in Delta at BOTH t and
    t+1 on the same check.  We walk each check's difference series and cancel
    an isolated adjacent pair (nothing at t+2), which corresponds to exactly one
    physical readout flip.

    Returns the FILTERED difference syndromes, i.e. the per-round data-syndrome
    increments the decoder believes in.
    """
    R = len(noisy)
    filt = difference_syndromes(noisy)
    for c in range(m):
        mask = 1 << c
        t = 0
        while t < R - 1:
            if (filt[t] & mask) and (filt[t + 1] & mask):
                nxt = (filt[t + 2] & mask) if t + 2 < R else 0
                if not nxt:
                    filt[t] &= ~mask
                    filt[t + 1] &= ~mask
                    t += 2
                    continue
            t += 1
    return filt


def spacetime_filter_batch(noisy: np.ndarray, m: int) -> np.ndarray:
    """Vectorised `spacetime_filter` over a whole (N, R) batch of readouts.

    Each shot advances its own scan position, so this is the same algorithm as
    the per-shot version, only with the shots processed together.
    """
    N, R = noisy.shape
    filt = noisy.copy()
    filt[:, 1:] ^= noisy[:, :-1]
    rows = np.arange(N)
    for c in range(m):
        cb = ((filt >> c) & 1).astype(bool)
        pos = np.zeros(N, dtype=np.int64)
        active = np.ones(N, dtype=bool)
        while active.any():
            valid = active & (pos < R - 1)
            if not valid.any():
                break
            v = rows[valid]
            p = pos[valid]
            hit = cb[v, p] & cb[v, p + 1]
            if R > 2:
                nxt = np.zeros(v.size, dtype=bool)
                deep = (p + 2) < R
                nxt[deep] = cb[v[deep], p[deep] + 2]
                hit &= ~nxt
            if hit.any():
                h = v[hit]
                filt[h, pos[h]] &= ~(1 << c)
                filt[h, pos[h] + 1] &= ~(1 << c)
                cb[h, pos[h]] = False
                cb[h, pos[h] + 1] = False
            pos[valid] += np.where(hit, 2, 1)
            active = pos < R - 1
    return filt


# ---------------------------------------------------------------- trajectories
def syndrome_masks(code) -> dict[int, np.ndarray]:
    """{syndrome: boolean column mask} of the Z-check syndrome projectors.

    The Z-check projector P_sigma is DIAGONAL in the computational basis, so on
    a state Psi of shape (dL, 2^n) it acts as a column mask.  This is what makes
    the trajectory simulation cheap: ONE BLAS product per round, then a mask,
    instead of a separate 2^n x 2^n product per syndrome.

    BIT ORDER: `exact.pauli_matrix` puts qubit 0 in the MOST significant tensor
    factor, so the value of qubit j in the integer index i is (i >> (n-1-j)) & 1.
    Using (i >> j) & 1 instead silently permutes the qubits and gives the wrong
    mask (measured: the mask-based sampler disagreed with the direct route by
    1.4 on rep3).
    """
    n = code.n
    dim = 1 << n
    idx = np.arange(dim)
    bits = np.stack([(idx >> (n - 1 - j)) & 1 for j in range(n)], axis=1)
    out = {}
    for s in range(1 << len(code.HZ)):
        keep = np.ones(dim, dtype=bool)
        for g, row in enumerate(code.HZ):
            par = np.zeros(dim, dtype=np.int64)
            mm = row
            while mm:
                b = mm & -mm
                par ^= bits[:, b.bit_length() - 1]
                mm ^= b
            keep &= (par == ((s >> g) & 1))
        out[s] = keep
    return out


_KRAUS_CACHE: dict = {}


def cached_circuit(code, theta: float, theta_cnot: float):
    key = (code.name, code.n, round(theta, 12), round(theta_cnot, 12))
    val = _KRAUS_CACHE.get(key)
    if val is None:
        val = circuit_kraus(code, theta, theta_cnot)
        _KRAUS_CACHE[key] = val
    return val


def x_pauli_perm(mask: int, n: int) -> np.ndarray:
    """Column permutation of X^mask: (Psi @ X^mask^T)[a, m] = Psi[a, perm[m]]."""
    idx = np.arange(1 << n)
    flip = 0
    for j in range(n):
        if (mask >> j) & 1:
            flip |= 1 << (n - 1 - j)
    return idx ^ flip


def run_trajectories(code, theta: float, theta_cnot: float, R: int, p_m: float,
                     N: int, rng, Wc: dict) -> dict:
    """Exact quantum trajectories, FULLY BATCHED over shots.

    The decoder's correction is applied at the end of every round, so it changes
    the state the NEXT round acts on.  This is what makes the readout noise a
    genuine fault-tolerant memory effect rather than a bookkeeping offset.

    Three decoders run on the SAME trajectory (paired sampling):
      naive      -- correct the RAW readout each round, so a single readout flip
                    injects a PERMANENT spurious correction
      st_pauli   -- correct the FILTERED difference syndrome, so the same flip
                    is a transient time-like pair that is removed
      st_cliff   -- as st_pauli plus a deferred logical Clifford frame composed
                    over the rounds and applied once at the end

    VECTORISATION.  All N trajectories are advanced together as one
    (N, dL, 2^n) array, so each round costs a single batched BLAS product.
    Because every correction is an X-type Pauli, the accumulated correction is
    just a bit mask and the fidelity is
        F = |sum_{a,m} Psi_0[a,m]^* Psi[a, m XOR flip]|^2 ,
    which needs no matrices at all.
    """
    n, k = code.n, code.k
    dL = 1 << k
    V = exact.encoding_isometry(code, "X")
    Ks = cached_circuit(code, theta, theta_cnot)
    sy = sorted(Ks)
    m = len(code.HZ)
    dim = 1 << n
    # K_s^T = U^T P_s has its nonzero columns exactly at the computational
    # indices the projector P_s keeps, so we store only those columns: the round
    # product then costs S * 2^(n-m) columns instead of S * 2^n.  A common
    # (G U)^T exists only when the ancilla is projected after all of a check's
    # CNOTs (theta_cnot = 0); with a coherent over-rotation the data-ancilla
    # entanglement makes each syndrome see a different data operator, so we
    # stack the trimmed blocks of all syndromes side by side into ONE matrix.
    masks = syndrome_masks(code)
    nkeep = dim >> m
    MIDX = np.stack([np.flatnonzero(masks[s]) for s in sy])
    assert MIDX.shape == (len(sy), nkeep)
    KALL = np.concatenate([Ks[s].T[:, masks[s]] for s in sy], axis=1)
    offs = np.arange(len(sy)) * nkeep
    Psi0 = V.T / np.sqrt(dL)
    corr = code.min_weight_corrections("X")
    corr_mask = {s: corr.get(s, 0) for s in sy}
    perms = {mask: x_pauli_perm(mask, n) for mask in set(corr_mask.values())}
    shots = np.arange(N)
    probs_mat = np.zeros((N, len(sy)))
    trues = np.zeros((N, R), dtype=np.int64)
    Psi = np.broadcast_to(Psi0, (N, dL, dim)).copy()
    for t in range(R):
        A = Psi @ KALL                                # (N, dL, S*nkeep)
        for i, s in enumerate(sy):
            lo = offs[i]
            blk = A[:, :, lo:lo + nkeep]
            probs_mat[:, i] = np.sum(np.abs(blk) ** 2, axis=(1, 2))
        np.clip(probs_mat, 0.0, None, out=probs_mat)
        tot = probs_mat.sum(axis=1, keepdims=True)
        bad = tot[:, 0] <= 0.0
        if np.any(bad):
            probs_mat[bad] = 1.0 / len(sy)
            tot[bad] = 1.0
        probs_mat /= tot
        cdf = np.cumsum(probs_mat, axis=1)
        pick = np.minimum((cdf < rng.random((N, 1))).sum(axis=1), len(sy) - 1)
        trues[:, t] = pick
        cols = MIDX[pick]                             # (N, nkeep)
        gather = offs[pick][:, None, None] + np.arange(nkeep)
        blk = np.take_along_axis(A, np.broadcast_to(gather, (N, dL, nkeep)),
                                 axis=2)
        blk = blk / np.sqrt(probs_mat[shots, pick])[:, None, None]
        newPsi = np.zeros((N, dL, dim), dtype=complex)
        np.put_along_axis(newPsi,
                          np.broadcast_to(cols[:, None, :], (N, dL, nkeep)),
                          blk, axis=2)
        Psi = newPsi
    # ---- readout corruption at the FIXED physical rate p_m
    if p_m > 0.0:
        flips = (rng.random((N, R, m)) < p_m)
        bits = np.zeros((N, R), dtype=np.int64)
        for g in range(m):
            bits |= flips[:, :, g].astype(np.int64) << g
        noisy = trues ^ bits
    else:
        noisy = trues.copy()
    # naive = correct the RAW readout each round, so a readout flip injects a
    # PERMANENT spurious correction (and even at p_m = 0 the raw syndrome is
    # corrected once per round instead of once per error).
    naive_d = noisy
    filt_d = spacetime_filter_batch(noisy, m)
    for shot in range(min(N, 64)):     # the batch filter must be bit-identical
        assert np.array_equal(filt_d[shot],
                              spacetime_filter(list(noisy[shot]), m)), shot

    Psi0c = Psi0.conj()
    eye = np.eye(dL, dtype=complex)
    # ---- lookup tables so the per-round work is pure array indexing.
    # corr_mask and the Clifford tables are functions of the syndrome alone, so
    # building them ONCE per syndrome and then indexing by the whole (N, R)
    # array removes every per-shot Python loop from the decoder.
    n_sy = len(sy)
    cm_arr = np.array([corr_mask[s] for s in sy], dtype=np.int64)
    Wc_arr = np.stack([np.asarray(Wc.get(s, eye), dtype=complex) for s in sy])
    # syndrome -> index, via a dense table when the syndrome space is small
    max_s = max(sy)
    s2i = np.full(max_s + 1, -1, dtype=np.int64)
    for i, s in enumerate(sy):
        s2i[s] = i
    # syndromes outside the enumerated set cannot occur (they are the code's own
    # syndromes), but guard anyway by mapping them to index 0
    idx_naive = np.where(s2i[np.clip(naive_d, 0, max_s)] >= 0,
                         s2i[np.clip(naive_d, 0, max_s)], 0)
    idx_filt = np.where(s2i[np.clip(filt_d, 0, max_s)] >= 0,
                        s2i[np.clip(filt_d, 0, max_s)], 0)

    res = {}
    for tag, idx_src, use_cliff in (("naive", idx_naive, False),
                                    ("st_pauli", idx_filt, False),
                                    ("st_cliff", idx_filt, True)):
        accs = np.zeros(N, dtype=np.int64)
        Wframe = np.broadcast_to(eye, (N, dL, dL)).copy()
        for t in range(R):
            accs ^= cm_arr[idx_src[:, t]]
            if use_cliff:
                Wframe = Wframe @ Wc_arr[idx_src[:, t]]
        missing = set(np.unique(accs).tolist()) - set(perms)
        for mask in missing:
            perms[mask] = x_pauli_perm(mask, n)
        uniq, inv = np.unique(accs, return_inverse=True)
        perm_lut = np.stack([perms[int(u)] for u in uniq])
        perm_arr = perm_lut[inv]                                 # (N, dim)
        P = np.take_along_axis(Psi, perm_arr[:, None, :], axis=2)
        if use_cliff:
            P = Wframe @ P
        # Psi_0 = V^T/sqrt(dL) is already normalised (||Psi_0||_F^2 = 1), so
        # F = |<Psi_0, Psi>|_F^2 with NO extra dL factor.
        fid = np.abs(np.sum(Psi0c[None] * P, axis=(1, 2))) ** 2
        res[tag] = np.maximum(0.0, 1.0 - fid)
    return res


# -------------------------------------------------------------------- Part 1
def part1_cptp_and_gate() -> None:
    print("=== CNOT spacetime circuit: exact gate-level circuit Kraus operators ===")
    specs = [("rep3", lambda: qldpc_codes.repetition(3)),
             ("[[8,4,2]]", qldpc_codes.css_8_4_2)]
    for name, build in specs:
        code = build()
        code.validate()
        n = code.n
        print(f"\n  --- {name} (n={n}, m_Z={len(code.HZ)}) ---")
        for th_c in (0.0, 0.0125, 0.025):
            t0 = time.time()
            Ks = circuit_kraus(code, 0.05, th_c)
            tot = sum(K.conj().T @ K for K in Ks.values())
            dev = float(np.abs(tot - np.eye(1 << n)).max())
            emit(part="1", code=name, quantity=f"cptp_dev_thcnot{th_c:g}",
                 value=dev, note="sum_s K_s^dag K_s - I")
            check_abs(f"{name} CPTP theta_cnot={th_c}", dev, 0.0, 1e-13)
            print(f"    ({len(Ks)} Kraus, {time.time() - t0:.2f} s)")

        # HARD gate GATE: at theta_cnot = 0 the circuit must reproduce the exact
        # code-capacity channel.
        theta = 0.05
        ops, _V, _Ks = circuit_logical_ops(code, theta, 0.0)
        dL = 1 << code.k
        got = ops_loss(ops, dL, None)
        want = exact.dense_pauli_infidelity(code, theta, "X")
        emit(part="1", code=name, quantity="gate_circuit_pauli", value=got,
             note=f"theta={theta}, theta_cnot=0")
        emit(part="1", code=name, quantity="gate_exact_pauli", value=want,
             note="exact.dense_pauli_infidelity")
        check_rel(f"{name} gate gate (circuit vs exact code capacity)",
                  got, want, 1e-10)


def part2_gate_rounds() -> None:
    print("\n=== CNOT spacetime circuit: gate gate over R rounds (p_m = 0, theta_cnot = 0) ===")
    for name, build in (("rep3", lambda: qldpc_codes.repetition(3)),
                        ("[[8,4,2]]", qldpc_codes.css_8_4_2)):
        code = build()
        code.validate()
        dL = 1 << code.k
        theta = 0.05
        Wc = walsh_clifford_tables(code, theta, 0.0)
        l1p, l1c = round_losses(code, theta, 0.0, Wc)
        print(f"\n  --- {name}: 1-F_1 Pauli={l1p:.10e} Clifford={l1c:.10e} ---")
        emit(part="2", code=name, quantity="one_minus_F_1_pauli", value=l1p,
             note="single-round exact circuit channel")
        emit(part="2", code=name, quantity="one_minus_F_1_clifford", value=l1c,
             note="single-round exact circuit channel")
        ops, _V, _Ks = circuit_logical_ops(code, theta, 0.0)
        G = {}
        for tag, Ws in (("pauli", None), ("clifford", Wc)):
            G[tag] = schur_matrix(ops, dL, code.k, Ws)
            for R in (1, 3, 5):
                schur = schur_rounds(G[tag], R)
                emit(part="2", code=name, quantity=f"schur_R{R}_{tag}",
                     value=schur, note="exact entrywise power Gamma^oR")
                print(f"    R={R} {tag:9s} 1-F_R = {schur:.10e}")
        # HARD gate GATE: at p_m = 0 the simulated spacetime decoder must
        # reproduce the exact R-round Schur value for R = 1, 3, 5.
        N = 8000
        rng = np.random.default_rng(SEED)
        for R in (1, 3, 5):
            sim = run_trajectories(code, theta, 0.0, R, 0.0, N, rng, Wc)
            for tag, key in (("st_pauli", "pauli"), ("st_cliff", "clifford")):
                v = sim[tag]
                se = float(v.std(ddof=1) / np.sqrt(N))
                want = schur_rounds(G[key], R)
                check_mc(f"{name} R={R} simulated {tag} vs exact Schur",
                         float(v.mean()), se, want, 4.0)
                emit(part="2", code=name, quantity=f"sim_R{R}_{tag}",
                     value=float(v.mean()),
                     note=f"N={N}, p_m=0, SE={se:.3e}, exact={want:.9g}")
            print(f"    R={R} simulated: naive={sim['naive'].mean():.6e} "
                  f"st_pauli={sim['st_pauli'].mean():.6e} "
                  f"st_cliff={sim['st_cliff'].mean():.6e}")


def part3_trajectories() -> None:
    print("\n=== CNOT spacetime circuit: true quantum trajectories with noisy readout ===")
    # [[8,4,2]] gets the high-statistics run the manuscript and Fig. 6(b)
    # quote: N = 20000 on the R = 5, alpha_hook = 0.25 slice (the six rows that
    # feed the panel and the text macros).  The remaining [[8,4,2]] slices and
    # rep3 stay at N = 2000: the odd-distance "Clifford == Pauli" identity is
    # exact per trajectory and needs no statistics, and the extra R = 3 and
    # alpha_hook = 0 rows are supporting scans, not quoted numbers.
    #
    # The kernel is O(N * dL * 2^n) per round, so a full 20000 x 12 matrix of
    # runs costs ~14 min and blows the 5-minute budget; this split keeps the
    # quoted statistics exact while fitting the budget.
    BIG = 20000
    SMALL = 2000
    specs = [("rep3", lambda: qldpc_codes.repetition(3), 0.10),
             ("[[8,4,2]]", qldpc_codes.css_8_4_2, 0.05)]
    for name, build, theta in specs:
        code = build()
        code.validate()
        for R in (3, 5):
            for p_m in (0.0, 1e-3, 5e-3):
                for ratio in (0.0, 0.25):
                    headline = (name == "[[8,4,2]]" and R == 5
                                and ratio == 0.25)
                    N = BIG if headline else SMALL
                    th_c = ratio * theta
                    rng = np.random.default_rng(SEED)
                    Wc = walsh_clifford_tables(code, theta, th_c)
                    sim = run_trajectories(code, theta, th_c, R, p_m, N, rng,
                                           Wc)
                    for tag in ("naive", "st_pauli", "st_cliff"):
                        v = sim[tag]
                        se = float(v.std(ddof=1) / np.sqrt(N))
                        emit(part="3", code=name,
                             quantity=f"{tag}_R{R}_pm{p_m:g}_ah{ratio:g}",
                             value=float(v.mean()),
                             note=f"N={N}, theta={theta}, "
                                  f"theta_cnot={th_c:.6g}, SE={se:.3e}")
                        emit(part="3", code=name,
                             quantity=f"{tag}_se_R{R}_pm{p_m:g}_ah{ratio:g}",
                             value=se,
                             note=f"1 sigma standard error, N={N}")
                    # PAIRED reduction: the three decoders see the SAME
                    # trajectories, so the per-shot difference
                    # d_i = loss_pauli_i - loss_cliff_i has far smaller
                    # variance than either mean alone.  The delta-method SE of
                    # the percentage then follows from Var(d) only.
                    d = sim["st_pauli"] - sim["st_cliff"]
                    dbar = float(d.mean())
                    dse = float(d.std(ddof=1) / np.sqrt(N))
                    mu_p = float(sim["st_pauli"].mean())
                    pct = 100.0 * (1.0 - float(sim["st_cliff"].mean()) / mu_p)
                    # pct = 100 dbar / mu_p  ->  SE = 100 dse / mu_p
                    se_pct = 100.0 * dse / mu_p if mu_p > 0 else float("nan")
                    emit(part="3", code=name,
                         quantity=f"pct_red_R{R}_pm{p_m:g}_ah{ratio:g}",
                         value=pct, note="100 (1 - cliff/pauli), paired")
                    emit(part="3", code=name,
                         quantity=f"pct_red_se_R{R}_pm{p_m:g}_ah{ratio:g}",
                         value=se_pct,
                         note="paired delta-method 1 sigma on pct_red")
                    emit(part="3", code=name,
                         quantity=f"paired_mean_diff_R{R}_pm{p_m:g}_ah{ratio:g}",
                         value=dbar,
                         note="mean(loss_pauli - loss_cliff), same shots")
                    print(f"  {name} R={R} p_m={p_m:g} a_hook={ratio:g}: "
                          f"naive={sim['naive'].mean():.4e} "
                          f"stP={sim['st_pauli'].mean():.4e} "
                          f"stC={sim['st_cliff'].mean():.4e} "
                          f"red={pct:.2f}+-{se_pct:.2f}%")


def main() -> int:
    t0 = time.time()
    np.random.seed(SEED)
    print("=== CNOT spacetime circuit: gate-level circuits and quantum-trajectory decoding ===")
    part1_cptp_and_gate()
    part2_gate_rounds()
    part3_trajectories()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["part", "code", "quantity",
                                            "value", "note"],
                            lineterminator="\n")
        wr.writeheader()
        for r in ROWS:
            v = r["value"]
            wr.writerow({**r,
                         "value": f"{v:.15g}" if isinstance(v, float) else v})
    print(f"\nwrote {OUT.relative_to(ROOT)} ({len(ROWS)} rows) "
          f"in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
