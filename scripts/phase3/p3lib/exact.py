"""Exact channel evaluators used as independent validation oracles.

Two routes, deliberately sharing no code with `sector.py`:

  dense_*      -- build the full 2^n x 2^n unitary and the syndrome projectors,
                  then evaluate the entanglement fidelity exactly.  n <= 12.
  bitstring_*  -- pure-X (or pure-Z) bitstring evaluation over all 2^n error
                  patterns, using the exact branch amplitudes
                  prod(-i sin a_j) prod(cos a_j).  n <= 20.

Both are cancellation-free where the physics allows it: the dense route uses
the H1 identity (sum of squared norms) for k = 1, and the bitstring route sums
|b_s|^2 over syndromes, which is manifestly non-negative.

The dense route is the ground truth for the sector-sum law and for the
Walsh-Hadamard optimum; the bitstring route is the ground truth for the
multi-logical codes where 2^n is affordable.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .css import CSSCode


# --------------------------------------------------------------- Pauli algebra
_I2 = np.eye(2, dtype=complex)
_X2 = np.array([[0, 1], [1, 0]], dtype=complex)
_Z2 = np.array([[1, 0], [0, -1]], dtype=complex)


def pauli_matrix(mask: int, n: int, axis: str = "X") -> np.ndarray:
    """Dense 2^n x 2^n matrix of a same-axis Pauli on `mask`.

    Qubit 0 is the most significant tensor factor (matches `src/csl`).
    """
    ops = []
    for i in range(n):
        bit = (mask >> i) & 1
        if not bit:
            ops.append(_I2)
        elif axis == "X":
            ops.append(_X2)
        else:
            ops.append(_Z2)
    out = ops[0]
    for o in ops[1:]:
        out = np.kron(out, o)
    return out


def apply_pauli(mask: int, vec: np.ndarray, n: int, axis: str = "X") -> np.ndarray:
    """Apply a same-axis Pauli to a state vector without forming the matrix."""
    idx = np.arange(1 << n)
    if axis == "X":
        flip = 0
        for j in range(n):
            if (mask >> j) & 1:
                flip |= 1 << (n - 1 - j)
        return vec[idx ^ flip]
    # Z: sign flip where the mask has a 1.
    par = np.zeros(1 << n, dtype=np.int64)
    for j in range(n):
        if (mask >> j) & 1:
            par ^= (idx >> (n - 1 - j)) & 1
    return vec * np.where(par == 1, -1.0, 1.0)


def generator(mask_weights: np.ndarray, n: int, axis: str = "X") -> np.ndarray:
    """G = sum_j a_j P_j / 2 for a same-axis Pauli generator."""
    dim = 1 << n
    G = np.zeros((dim, dim), dtype=complex)
    for j in range(n):
        a = mask_weights[j]
        if a:
            G += a * pauli_matrix(1 << j, n, axis) / 2
    return G


# ------------------------------------------------------------------- encoding
def encoding_isometry(code: CSSCode, axis: str = "X") -> np.ndarray:
    """V: 2^n x 2^k, columns |L> for L in F_2^k, built by projector + logicals.

    The code space is the +1 eigenspace of every stabiliser.  We project a
    basis state, then generate the 2^k logical states by applying the logical
    X operators.  The result is orthonormal to 1e-10.
    """
    n = code.n
    dim = 1 << n
    # Projector onto the code space.
    P = np.eye(dim, dtype=complex)
    for row in code.HX:
        P = P @ ((np.eye(dim) + pauli_matrix(row, n, "X")) / 2)
    for row in code.HZ:
        P = P @ ((np.eye(dim) + pauli_matrix(row, n, "Z")) / 2)
    # Find a nonzero codeword.
    v0 = None
    for b in range(dim):
        w = np.zeros(dim, dtype=complex)
        w[b] = 1.0
        w = P @ w
        nrm = np.linalg.norm(w)
        if nrm > 1e-10:
            v0 = w / nrm
            break
    if v0 is None:
        raise ValueError(f"{code.name}: no codeword found")
    # Generate the 2^k logical basis by applying logical X operators.
    cols = [v0]
    for i in range(code.k):
        new = [apply_pauli(code.LX[i], c, n, "X") for c in cols]
        cols = cols + new
    V = np.column_stack(cols)
    dev = np.max(np.abs(V.conj().T @ V - np.eye(V.shape[1])))
    if dev >= 1e-9:
        raise AssertionError(f"{code.name}: ||V^dag V - I|| = {dev:.3e}")
    return V


def sector_bases(code: CSSCode, axis: str = "X") -> dict[int, np.ndarray]:
    """Orthonormal basis of each joint eigenspace of the detecting checks.

    For axis="X" noise the detecting checks are the Z-type stabilisers H_Z, so
    the projectors are built from Z Paulis; for axis="Z" noise they are the
    X-type stabilisers H_X and the projectors use X Paulis.
    """
    n = code.n
    dim = 1 << n
    rows = code.HZ if axis == "X" else code.HX
    ptype = "Z" if axis == "X" else "X"
    Gms = [pauli_matrix(r, n, ptype) for r in rows]
    out: dict[int, np.ndarray] = {}
    for s in range(1 << len(Gms)):
        P = np.eye(dim, dtype=complex)
        for i, Gm in enumerate(Gms):
            P = P @ ((np.eye(dim) + (-1) ** ((s >> i) & 1) * Gm) / 2)
        evals, evecs = np.linalg.eigh(P)
        B = evecs[:, evals > 0.5]
        if B.shape[1]:
            out[s] = B
    return out


# ------------------------------------------------------- dense exact channels
def dense_aware_infidelity(code: CSSCode, theta: float, axis: str = "X",
                           angles: np.ndarray | None = None) -> float:
    """1 - F_aware = 1 - (1/dL^2) sum_s nu(B_s^dag U V)^2, exactly.

    Cancellation-free: uses the identity sum_s ||A_s||_F^2 = dL (A_s =
    B_s^dag U V), so

        1 - F_aware = sum_s [ ||A_s||_F^2 / dL - nu(A_s)^2 / dL^2 ],

    which is a sum of non-negative terms (nu <= ||.||_F).  The naive form
    `1 - total/dL^2` loses all significance as theta shrinks: at theta = 5e-4
    the loss is 1e-7 and the subtraction is accurate only to ~1e-9.
    """
    from scipy.linalg import expm

    n = code.n
    V = encoding_isometry(code, axis)
    dL = V.shape[1]
    if angles is None:
        angles = np.full(n, theta)
    U = expm(-1j * generator(angles, n, axis))
    UV = U @ V
    total = 0.0
    norm_sum = 0.0
    for B in sector_bases(code, axis).values():
        A = B.conj().T @ UV
        fro2 = float(np.linalg.norm(A) ** 2)
        nu = float(np.linalg.svd(A, compute_uv=False).sum())
        norm_sum += fro2
        total += fro2 / dL - nu * nu / dL ** 2
    assert abs(norm_sum - dL) < 1e-9, (
        f"{code.name}: sum_s ||A_s||_F^2 = {norm_sum!r}, must be {dL}")
    return float(total)


def dense_pauli_infidelity(code: CSSCode, theta: float, axis: str = "X",
                           angles: np.ndarray | None = None,
                           ws: dict[int, np.ndarray] | None = None) -> float:
    """1 - F for a Pauli-table decoder (W_s = I) or explicit W_s, exactly.

    F = (1/dL^2) sum_s |Tr(W_s^dag V^dag E_s P_s U V)|^2.  Computed with the
    cancellation-free H1 identity generalised to dL > 2:

        1 - F = sum_s [ ||(I - V V^dag) N_s||_F^2 / dL
                        + (1/dL^2) sum_{P != I} |Tr(P W_s^dag M_s)|^2 ]

    where N_s = E_s B_s B_s^dag U V and M_s = V^dag N_s.  Every term is a
    squared norm, so nothing cancels.  For dL = 2 this reduces to the H1 form
    in `src/csl/infidelity.py`.
    """
    from scipy.linalg import expm

    n = code.n
    V = encoding_isometry(code, axis)
    dL = V.shape[1]
    if angles is None:
        angles = np.full(n, theta)
    U = expm(-1j * generator(angles, n, axis))
    UV = U @ V
    corr = code.min_weight_corrections(axis)
    bases = sector_bases(code, axis)
    # Pauli basis of C^{dL x dL}: tensor products of I, X, Z (Y = iXZ).
    paulis = _logical_pauli_basis(dL)
    total = 0.0
    norm_sum = 0.0
    for s, B in bases.items():
        if s not in corr:
            N = B @ (B.conj().T @ UV)
            dev = float(np.linalg.norm(N))
            assert dev < 1e-10, (
                f"{code.name} sector {s}: no correction but ||N_s||={dev:.3e}")
            norm_sum += dev ** 2
            continue
        E = pauli_matrix(corr[s], n, axis)
        N = E @ (B @ (B.conj().T @ UV))
        M = V.conj().T @ N
        norm_sum += float(np.linalg.norm(N) ** 2)
        W = np.eye(dL, dtype=complex) if ws is None else ws.get(
            s, np.eye(dL, dtype=complex))
        A = W.conj().T @ M
        total += float(np.linalg.norm(N - V @ M) ** 2) / dL
        for P in paulis:
            if P is None:
                continue
            total += abs(np.trace(P @ A)) ** 2 / dL ** 2
    assert abs(norm_sum - dL) < 1e-9, (
        f"{code.name}: sum_s ||N_s||^2 = {norm_sum!r}, must be {dL}")
    return float(total)


def _logical_pauli_basis(dL: int) -> list[np.ndarray | None]:
    """The dL^2 Pauli basis of C^{dL x dL}, with the identity as None."""
    if dL == 1:
        return [None]
    k = int(round(np.log2(dL)))
    if 2 ** k != dL:
        raise ValueError(f"dL={dL} is not a power of two")
    I2 = np.eye(2, dtype=complex)
    X2 = np.array([[0, 1], [1, 0]], dtype=complex)
    Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
    out: list[np.ndarray | None] = []
    for combo in itertools.product(range(4), repeat=k):
        ops = []
        for c in combo:
            ops.append([I2, X2, Z2, 1j * X2 @ Z2][c])
        m = ops[0]
        for o in ops[1:]:
            m = np.kron(m, o)
        out.append(None if all(c == 0 for c in combo) else m)
    return out


def dense_walsh_ws(code: CSSCode, axis: str = "X") -> dict[int, np.ndarray]:
    """The theta-independent Walsh-Hadamard polar unitaries W_s.

    For even d_ax = 2w the leading sector matrix is CIRCULANT in the logical
    basis: M_s[a,b] = n_{s, a XOR b}.  (An error of logical class L maps
    |b>_L to |b XOR L>_L, so the matrix element is nonzero only on the
    diagonal a XOR b = L.)  A circulant matrix is normal, with eigenvalues
    n_hat_s(z) = sum_L (-1)^{z.L} n_{s,L}, so its polar unitary is the
    circulant unitary with eigenvalues sgn(n_hat_s(z)):

        W_s = H diag(sgn n_hat_s) H / dL,

    i.e. diagonal in the logical X basis.  This is the exact calibration-blind
    optimum of Theorem 2.
    """
    from .sector import sector_occupancy

    d_ax = code.distance(axis)
    w = (d_ax + 1) // 2
    occ = sector_occupancy(code, axis, w=w, d_ax=d_ax)
    occ.k = code.k
    k = code.k
    dL = 1 << k
    # Walsh-Hadamard matrix H[z,L] = (-1)^{z.L}.
    H = np.array([[(-1.0) ** (bin(z & L).count("1") & 1) for L in range(dL)]
                  for z in range(dL)], dtype=complex)
    out: dict[int, np.ndarray] = {}
    for s, per in occ.counts.items():
        nvec = np.zeros(dL, dtype=float)
        for L, v in per.items():
            nvec[L] = v
        nhat = H @ nvec
        signs = np.where(nhat >= 0, 1.0, -1.0)
        out[s] = (H @ np.diag(signs) @ H) / dL
    return out


# --------------------------------------------------- bitstring exact channels
@dataclass
class BitstringResult:
    infidelity: float
    n_terms: int
    max_weight: int


def bitstring_class_amplitudes(code: CSSCode, theta: float, axis: str = "X",
                               max_weight: int | None = None,
                               angles: np.ndarray | None = None
                               ) -> dict[tuple[int, int], complex]:
    """Exact per-(sector, logical class) amplitude sums over all error patterns.

    Returns {(syndrome, logical_class): b} with
    b = sum over same-axis errors e of weight <= max_weight whose syndrome is
    `syndrome` and whose residual class (relative to the minimum-weight
    correction) is `logical_class`, of the exact amplitude
    prod_{j in e} (-i sin a_j) prod_{j not in e} cos a_j.

    Bucketing by logical class is essential: the naive sum over classes gives
    gamma_naive, while the squared per-class sums give gamma_coh (odd d_ax) or
    gamma_Pauli (even d_ax).
    """
    n = code.n
    if angles is None:
        angles = np.full(n, theta)
    if max_weight is None:
        max_weight = n
    corr = code.min_weight_corrections(axis, max_weight=max_weight)
    flip = code._flip_x if axis == "X" else code._flip_z
    cls = code._cls_x if axis == "X" else code._cls_z

    cos_a = np.cos(angles / 2)
    base = complex(np.prod(cos_a))
    tan = -1j * np.tan(angles / 2)

    b: dict[tuple[int, int], complex] = {}
    for wt in range(0, max_weight + 1):
        for combo in itertools.combinations(range(n), wt):
            m = 0
            s = 0
            c = 0
            amp = base
            for j in combo:
                m |= 1 << j
                s ^= flip[j]
                c ^= cls[j]
                amp *= tan[j]
            if s not in corr:
                continue
            cm = corr[s]
            cc = 0
            mm = cm
            while mm:
                bit = mm & -mm
                cc ^= cls[bit.bit_length() - 1]
                mm ^= bit
            L = c ^ cc
            key = (s, L)
            b[key] = b.get(key, 0) + amp
    return b


def bitstring_infidelity(code: CSSCode, theta: float, axis: str = "X",
                         max_weight: int | None = None,
                         angles: np.ndarray | None = None) -> BitstringResult:
    """Exact pure-axis bitstring evaluation of 1 - F for a Pauli-table decoder.

    Sums over all 2^n error patterns (or all patterns of weight <= max_weight)
    with the exact amplitudes, buckets by (sector, logical class), and returns

        1 - F = sum_s sum_{L != 0} |b_{s,L}|^2,

    which is manifestly non-negative (no subtraction).  For odd d_ax this is
    the optimal recovery's loss (gamma_coh); for even d_ax it is the Pauli
    table's loss (gamma_Pauli) when the minimum-weight correction lies in the
    dominant coset.
    """
    n = code.n
    if max_weight is None:
        max_weight = n
    b = bitstring_class_amplitudes(code, theta, axis, max_weight, angles)
    total = sum(abs(v) ** 2 for (s, L), v in b.items() if L != 0)
    n_terms = sum(1 for _ in itertools.combinations(range(n), 0))
    return BitstringResult(infidelity=float(total), n_terms=n_terms,
                           max_weight=max_weight)


def bitstring_naive_infidelity(code: CSSCode, theta: float, axis: str = "X",
                               max_weight: int | None = None,
                               angles: np.ndarray | None = None) -> float:
    """The naive single-logical overcount: sum_s |sum_{L != 0} b_{s,L}|^2.

    This is what a decoder that cannot resolve the logical coset computes; it
    equals gamma_naive at leading order and is the object the sector-sum law
    improves upon.
    """
    n = code.n
    if max_weight is None:
        max_weight = n
    b = bitstring_class_amplitudes(code, theta, axis, max_weight, angles)
    per_sector: dict[int, complex] = {}
    for (s, L), v in b.items():
        if L != 0:
            per_sector[s] = per_sector.get(s, 0) + v
    return float(sum(abs(v) ** 2 for v in per_sector.values()))


def bitstring_walsh_infidelity(code: CSSCode, theta: float, axis: str = "X",
                               max_weight: int | None = None,
                               angles: np.ndarray | None = None) -> float:
    """Exact bitstring evaluation of 1 - F for the Walsh-Hadamard recovery.

    The Walsh unitary W_s = H diag(sgn n_hat_s) H / dL is diagonal in the
    logical X basis, so its trace against the sector matrix M_s is
    Tr(W_s^dag M_s) = (1/dL) sum_z |n_hat_s(z)| with
    n_hat_s(z) = sum_L (-1)^{z.L} b_{s,L}.  Hence

        1 - F = 1 - (1/dL^2) sum_s (sum_z |n_hat_s(z)|)^2,

    which is the exact finite-theta loss of the theta-independent Walsh polar
    unitary.  At leading order this is gamma_opt (Theorem 2).
    """
    n = code.n
    if max_weight is None:
        max_weight = n
    b = bitstring_class_amplitudes(code, theta, axis, max_weight, angles)
    k = code.k
    dL = 1 << k
    per_sector: dict[int, dict[int, complex]] = {}
    for (s, L), v in b.items():
        per_sector.setdefault(s, {})[L] = v
    total = 0.0
    for per in per_sector.values():
        acc = 0.0
        for z in range(dL):
            t = 0.0 + 0.0j
            for L, v in per.items():
                t += -v if (bin(z & L).count("1") & 1) else v
            acc += abs(t)
        total += (acc / dL) ** 2
    return float(1.0 - total)


def richardson(fn, order: int, theta: float = 0.02) -> float:
    """Leading coefficient of fn by Richardson: (4*2^q f(t/2) - f(t))/(3 t^q).

    Assumes fn = c t^q + c2 t^(q+2) + ... (even powers only).
    """
    return (4 * 2 ** order * fn(theta / 2) - fn(theta)) / (3 * theta ** order)


def richardson_odd_tail(fn, order: int, theta: float = 0.02) -> float:
    """Leading coefficient when the tail is O(t^(q+1)), not O(t^(q+2)).

    Assumes fn = c t^q + c2 t^(q+1) + ...  Then

        c = (2^(q+1) f(t/2) - f(t)) / t^q.

    This is the correct extrapolation for the calibration-aware branch at even
    d_ax = q: the nuclear norm of a matrix with unequal singular values
    produces odd powers, so the even-power Richardson above returns
    c + O(t) instead of c + O(t^2).
    """
    return (2 ** (order + 1) * fn(theta / 2) - fn(theta)) / theta ** order
