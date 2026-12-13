"""Independent direct decoder infidelity.

This module deliberately shares no code with `sector.py`.  It builds the decoder
lookup from the check matrix by BFS over weights, and computes the infidelity
from the full branch amplitudes with no leading-order truncation.

Two routes:

  truncated_infidelity  -- sum over all same-axis error sets up to a weight cap W,
                           with exact amplitudes prod(-i sin a_j) prod(cos a_j).
  dense_infidelity      -- for n <= 14, build U as a Kronecker product and
                           compute K_s = Pi_s U V directly.

The two must agree to 1e-9 for n <= 14.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .codes import StabiliserCode
from .pauli import Pauli


# ---------------------------------------------------------------- check matrix
def check_matrix(code: StabiliserCode, axis: str = "X") -> np.ndarray:
    """Binary check matrix H (rows = checks, columns = qubits) for the axis.

    An X-type error on qubit j flips check i iff the check has a Z component on
    qubit j.  For a mixed-type check (non-CSS code) only the Z part matters, so
    we use cz for X-noise and cx for Z-noise.
    """
    checks = code.checks_for(axis)
    H = np.zeros((len(checks), code.n), dtype=np.uint8)
    for i, (cx, cz) in enumerate(checks):
        support = cz if axis == "X" else cx
        for j in range(code.n):
            if (support >> j) & 1:
                H[i, j] = 1
    return H


def _row_masks(H: np.ndarray) -> list[int]:
    """Each check row as a support mask."""
    rows = []
    for i in range(H.shape[0]):
        row = 0
        for j in range(H.shape[1]):
            if H[i, j]:
                row |= 1 << j
        rows.append(row)
    return rows


def syndrome_of(H: np.ndarray, support: int) -> int:
    """Syndrome of a support mask, as a packed integer."""
    s = 0
    for i, row in enumerate(_row_masks(H)):
        s |= (bin(support & row).count("1") & 1) << i
    return s


def _syndromes_vec(rows: list[int], masks: np.ndarray) -> np.ndarray:
    """Packed syndromes of many support masks at once (n <= 128)."""
    lo = masks & np.uint64(0xFFFFFFFFFFFFFFFF)
    hi = (masks >> np.uint64(64)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    s = np.zeros(len(masks), dtype=np.int64)
    for i, row in enumerate(rows):
        r_lo = np.uint64(row & 0xFFFFFFFFFFFFFFFF)
        r_hi = np.uint64((row >> 64) & 0xFFFFFFFFFFFFFFFF)
        par = (np.bitwise_count(lo & r_lo) ^ np.bitwise_count(hi & r_hi)) & np.uint64(1)
        s |= par.astype(np.int64) << i
    return s


def _masks_of_weight(n: int, w: int) -> np.ndarray:
    """All weight-w support masks as a uint64 array (cached)."""
    key = (n, w)
    if key not in _MASK_CACHE:
        _MASK_CACHE[key] = np.fromiter(
            (sum(1 << i for i in c) for c in itertools.combinations(range(n), w)),
            dtype=np.uint64, count=_binom(n, w))
    return _MASK_CACHE[key]


def _binom(n: int, k: int) -> int:
    from math import comb
    return comb(n, k)


_MASK_CACHE: dict[tuple[int, int], np.ndarray] = {}


def decoder_lookup(H: np.ndarray, n: int, max_weight: int) -> dict[int, int]:
    """Minimum-weight correction per syndrome, by BFS over weights.

    Built from the check matrix alone; no reference to the sector law.
    """
    rows = _row_masks(H)
    lookup: dict[int, int] = {0: 0}
    for w in range(1, max_weight + 1):
        masks = _masks_of_weight(n, w)
        if len(masks) == 0:
            continue
        syn = _syndromes_vec(rows, masks)
        for s, m in zip(syn.tolist(), masks.tolist()):
            if s not in lookup:
                lookup[s] = m
    return lookup


# ---------------------------------------------------------------- amplitudes
def branch_amplitudes(n: int, alphas: np.ndarray, weight: int) -> complex:
    """Amplitude of a weight-`weight` error set: prod(-i sin a) prod(cos a)."""
    amp = 1.0 + 0j
    for j in range(n):
        amp *= -1j * np.sin(alphas[j]) if j < weight else np.cos(alphas[j])
    return amp


def _amp_for_support(support: int, alphas: np.ndarray, n: int) -> complex:
    amp = 1.0 + 0j
    for j in range(n):
        if (support >> j) & 1:
            amp *= -1j * np.sin(alphas[j])
        else:
            amp *= np.cos(alphas[j])
    return amp


def _logical_mask_vec(code: StabiliserCode, residuals: np.ndarray,
                      axis: str) -> np.ndarray:
    """Vectorised `is_logical` for same-axis Paulis given by support masks.

    A same-axis Pauli on `support` is a logical iff it commutes with every
    generator and is not in the stabiliser span.  Both tests are GF(2) parity
    checks, so they vectorise over the whole weight class at once.
    """
    n = code.n
    # Commutation: an X-type error anticommutes with the Z part of a generator,
    # a Z-type error with the X part.
    detect = [cz for _, cz in code.gens] if axis == "X" else [cx for cx, _ in code.gens]

    lo = residuals & np.uint64(0xFFFFFFFFFFFFFFFF)
    hi = (residuals >> np.uint64(64)) & np.uint64(0xFFFFFFFFFFFFFFFF)

    ok = np.ones(len(residuals), dtype=bool)
    for sup in detect:
        s_lo = np.uint64(sup & 0xFFFFFFFFFFFFFFFF)
        s_hi = np.uint64((sup >> 64) & 0xFFFFFFFFFFFFFFFF)
        par = (np.bitwise_count(lo & s_lo) ^ np.bitwise_count(hi & s_hi)) & np.uint64(1)
        ok &= par == np.uint64(0)

    # Stabiliser span: reduce the symplectic vector (support, 0) for X or
    # (0, support) for Z against the row-reduced GF(2) basis.
    if axis == "X":
        r_lo, r_hi = lo.copy(), hi.copy()
    elif n < 64:
        # (mask << n) must be split across two words: a uint64 shift by n
        # discards the top n bits, which silently breaks the Z-axis logical
        # test for n > 32 (e.g. the d = 7 rotated surface code, n = 49).
        r_lo = (residuals << np.uint64(n)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        r_hi = (residuals >> np.uint64(64 - n)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    else:
        r_lo = np.zeros_like(lo)
        r_hi = residuals

    for b in code._basis:
        lead = b.bit_length() - 1
        if lead >= 64:
            sel = ((r_hi >> np.uint64(lead - 64)) & np.uint64(1)) == np.uint64(1)
        else:
            sel = ((r_lo >> np.uint64(lead)) & np.uint64(1)) == np.uint64(1)
        if not sel.any():
            continue
        r_lo[sel] ^= np.uint64(b & 0xFFFFFFFFFFFFFFFF)
        r_hi[sel] ^= np.uint64((b >> 64) & 0xFFFFFFFFFFFFFFFF)
    ok &= (r_lo != np.uint64(0)) | (r_hi != np.uint64(0))
    return ok


def _amps_vec(masks: np.ndarray, alphas: np.ndarray, n: int) -> np.ndarray:
    """Amplitudes of many support masks at once.

    amp(S) = prod_{j in S} (-i sin a_j) * prod_{j not in S} cos a_j
           = (prod_j cos a_j) * prod_{j in S} (-i tan a_j).
    """
    base = np.prod(np.cos(alphas))
    t = -1j * np.tan(alphas)
    amp = np.full(len(masks), base, dtype=complex)
    for j in range(n):
        sel = ((masks >> np.uint64(j)) & np.uint64(1)).astype(bool)
        amp[sel] *= t[j]
    return amp


def truncated_infidelity(code: StabiliserCode, theta: float, axis: str = "X",
                         max_weight: int | None = None) -> float:
    """1 - F_ent of the minimum-weight decoder, summing error sets up to max_weight.

    No leading-order truncation: the amplitudes are the exact finite-theta ones.
    The default cap is the code's axial distance, which is where the leading
    contribution lives; raise it to see the remainder.
    """
    n = code.n
    alphas = np.full(n, theta / 2)
    H = check_matrix(code, axis)
    if max_weight is None:
        # Include enough weights that the truncation error is below the
        # comparison tolerance.  For small codes we can afford the full sum.
        d = code.axial_distance(axis, cap=n if n <= 30 else 9)
        max_weight = n if n <= 10 else min(n, d + 2)
    lookup = decoder_lookup(H, n, max_weight)

    # Correction mask per syndrome, as a dense array for vectorised lookup.
    n_syn = 1 << H.shape[0]
    corr = np.zeros(n_syn, dtype=np.uint64)
    have = np.zeros(n_syn, dtype=bool)
    for s, m in lookup.items():
        corr[s] = np.uint64(m)
        have[s] = True

    # Accumulate b_s = sum over error sets whose residual is logical.
    b: dict[int, complex] = {}
    rows = _row_masks(H)
    for w in range(0, max_weight + 1):
        masks = _masks_of_weight(n, w)
        if len(masks) == 0:
            continue
        syn = _syndromes_vec(rows, masks)
        keep = have[syn]
        if not keep.any():
            continue
        masks = masks[keep]
        syn = syn[keep]
        residual = corr[syn] ^ masks
        is_log = _logical_mask_vec(code, residual, axis)
        if not is_log.any():
            continue
        masks = masks[is_log]
        syn = syn[is_log]
        amps = _amps_vec(masks, alphas, n)
        for s, a in zip(syn.tolist(), amps.tolist()):
            b[s] = b.get(s, 0) + a
    return float(sum(abs(v) ** 2 for v in b.values()))


def _is_logical_support(code: StabiliserCode, support: int, axis: str) -> bool:
    """True iff the same-axis Pauli on `support` is a non-trivial logical."""
    p: Pauli = (support, 0) if axis == "X" else (0, support)
    return code.is_logical(p)


# ---------------------------------------------------------------- dense
def _pauli_matrix(p: Pauli, n: int) -> np.ndarray:
    I2 = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)

    def kron_all(ops):
        out = ops[0]
        for o in ops[1:]:
            out = np.kron(out, o)
        return out

    ops = []
    x, z = p
    for i in range(n):
        xi, zi = (x >> i) & 1, (z >> i) & 1
        if xi and zi:
            ops.append(1j * X @ Z)
        elif xi:
            ops.append(X)
        elif zi:
            ops.append(Z)
        else:
            ops.append(I2)
    return kron_all(ops)


def dense_infidelity(code: StabiliserCode, theta: float, axis: str = "X") -> float:
    """1 - F_ent computed with the full unitary U and projectors.  n <= 14."""
    import scipy.linalg

    n = code.n
    if n > 14:
        raise ValueError(f"dense route limited to n <= 14, got {n}")
    dimP = 2 ** n

    # Encoding isometry.
    v = np.zeros(dimP, dtype=complex)
    v[0] = 1.0
    for g in code.gens:
        v = 0.5 * (v + _apply(g, v, n))
    v0 = v / np.linalg.norm(v)
    v1 = _apply(code.logical_x, v0, n)
    V = np.column_stack([v0, v1])

    # Generator.
    G = np.zeros((dimP, dimP), dtype=complex)
    for j in range(n):
        p = (1 << j, 0) if axis == "X" else (0, 1 << j)
        G += _pauli_matrix(p, n) / 2
    U = scipy.linalg.expm(-1j * theta * G)

    # Decoder lookup from the check matrix.
    H = check_matrix(code, axis)
    lookup = decoder_lookup(H, n, n)

    # Projectors onto each syndrome sector.
    checks = code.checks_for(axis)
    F = 0.0
    for s, corr in lookup.items():
        Ps = np.eye(dimP, dtype=complex)
        for i, (cx, cz) in enumerate(checks):
            g = _pauli_matrix((cx, cz), n)
            # The correction `corr` has syndrome s, so the projector onto
            # sector s is (I + (-1)^{s_i} g_i)/2 only when g_i commutes with
            # corr on that bit.  Use the sign that makes corr's own syndrome
            # project to +1.
            bit = (s >> i) & 1
            sign = -1.0 if bit else 1.0
            Ps = Ps @ ((np.eye(dimP) + sign * g) / 2)
        C = _pauli_matrix((corr, 0) if axis == "X" else (0, corr), n)
        K = V.conj().T @ C @ Ps @ U @ V
        F += abs(np.trace(K)) ** 2
    F /= 4.0
    return float(1 - F)


def _apply(p: Pauli, vec: np.ndarray, n: int) -> np.ndarray:
    """Apply a Pauli to a state vector without forming the matrix.

    Bit convention matches `_pauli_matrix`: qubit 0 is the most significant
    tensor factor, so the basis index has qubit j at bit (n-1-j).
    """
    x, z = p
    out = vec.copy()
    idx = np.arange(2 ** n)

    def bit_of(j: int) -> int:
        return n - 1 - j

    # Z part: sign flip where z has a 1.
    if z:
        par = np.zeros(2 ** n, dtype=np.int64)
        for j in range(n):
            if (z >> j) & 1:
                par ^= (idx >> bit_of(j)) & 1
        out = out * np.where(par == 1, -1.0, 1.0)

    # X part: permute basis states by XOR with x.
    if x:
        flip = 0
        for j in range(n):
            if (x >> j) & 1:
                flip |= 1 << bit_of(j)
        out = out[idx ^ flip]

    # Y = iXZ: one factor of i per qubit where both x and z are set.
    overlap = x & z
    if overlap:
        out = out * (1j ** bin(overlap).count("1"))
    return out


# ---------------------------------------------------------------- convergence
@dataclass
class ConvergenceRow:
    code: str
    theta: float
    max_weight: int
    infidelity: float


def convergence(code: StabiliserCode, theta: float, axis: str = "X",
                weights: list[int] | None = None) -> list[ConvergenceRow]:
    """Infidelity as a function of the weight cap."""
    if weights is None:
        weights = list(range(1, min(code.n, 8) + 1))
    return [ConvergenceRow(code.name, theta, w,
                           truncated_infidelity(code, theta, axis, w))
            for w in weights]
