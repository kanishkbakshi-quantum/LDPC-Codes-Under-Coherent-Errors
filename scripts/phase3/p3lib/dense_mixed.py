"""Fully independent dense oracle for the mixed coherent + stochastic channel.

Shares no code with `mixed.py`.  Two routes are provided and cross-checked:

  dense_mixed_infidelity         -- scalar amplitude route, O(2^(2n-k))
  dense_mixed_infidelity_matrix  -- explicit 2^n x 2^n matrix route, n <= 9

Derivation
----------
Single-qubit channel  E_j(rho) = (1-p) U rho U^dag + p X U rho U^dag X, so the
n-qubit channel is E(rho) = sum_F w_F X_F U^{tensor n} rho U^{tensor n}^dag X_F
with w_F = p^{|F|} (1-p)^{n-|F|}.  The recovery is
R(sigma) = sum_s P_0 E_s P_s sigma P_s E_s^dag P_0 with E_s = X_{e_s}.

Using P_s X_F = X_F P_{s xor syn(F)} and P_0 X_{e_s xor F} P_{s xor syn(F)} =
X_{e_s xor F} P_{s xor syn(F)}, the Kraus operator of the (s, F) branch is

    K_{s,F} = V^dag X_{e_s xor F} P_{s xor syn(F)} U^{tensor n} V,

and the entanglement fidelity is F = (1/dL^2) sum_{s,F} w_F |Tr K_{s,F}|^2.

Now Tr K_{s,F} = Tr(X_{e_s xor F} P_{s xor syn(F)} U^{tensor n} P_0).  Writing
U^{tensor n} = sum_G c_G X_G with c_G = cos(theta/2)^{n-|G|}
(-i sin(theta/2))^{|G|}, and using P_t X_G P_0 = delta_{syn(G),t} X_G P_0 and
Tr(X_M P_0) = dL [M in Stab_X] (the X-TYPE stabiliser group only -- Z-type
stabilisers are different operators and do not contribute), we get

    Tr K_{s,F} = dL * S(m),   m = e_{s xor syn(F)} xor F,
    S(m)       = sum_{H in Stab_X} c_{m xor H}.

The map (s, F) -> m is 2^(n-k)-to-one: for fixed m the preimages are
s = syn(m) and F = m xor e_t for every syndrome t.  Hence

    F = sum_m |S(m)|^2 * W(m),   W(m) = sum_t w_{m xor e_t}.

Sanity checks: at theta = 0, S(m) = [m in Stab_X] and the formula reduces to
the exact Pauli-table decoder fidelity sum_F w_F [class(F xor e_syn(F)) = 0];
at p = 0 it reduces to the exact coherent-error fidelity
sum_t |S(e_t)|^2.
"""
from __future__ import annotations

import math

import numpy as np

from . import gf2
from .css import CSSCode

_I2 = np.eye(2, dtype=complex)
_X2 = np.array([[0, 1], [1, 0]], dtype=complex)
_Z2 = np.array([[1, 0], [0, -1]], dtype=complex)


def _kron(ops: list[np.ndarray]) -> np.ndarray:
    m = ops[0]
    for o in ops[1:]:
        m = np.kron(m, o)
    return m


def _pauli_matrix(mask: int, n: int, axis: str) -> np.ndarray:
    base = _X2 if axis == "X" else _Z2
    return _kron([base if (mask >> j) & 1 else _I2 for j in range(n)])


def _bit_reverse(mask: int, n: int) -> int:
    """Qubit 0 is the most significant tensor factor (matches src/csl)."""
    out = 0
    for j in range(n):
        if (mask >> j) & 1:
            out |= 1 << (n - 1 - j)
    return out


def stabiliser_masks(code: CSSCode, axis: str = "X") -> list[int]:
    """The same-axis stabiliser group: row space of H_X (axis X) or H_Z."""
    rows = code.HX if axis == "X" else code.HZ
    basis = gf2.row_reduce(rows)
    elems = [0]
    for b in basis:
        elems = elems + [e ^ b for e in elems]
    return elems


def _amplitudes(n: int, theta: float) -> list[complex]:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return [c ** (n - m) * (-1j * s) ** m for m in range(n + 1)]


def dense_mixed_infidelity(code: CSSCode, p: float, theta: float,
                           axis: str = "X") -> float:
    """Exact 1 - F_ent of the mixed channel + syndrome recovery."""
    n = code.n
    dim = 1 << n
    amp = _amplitudes(n, theta)
    stab = stabiliser_masks(code, axis)

    S = np.zeros(dim, dtype=complex)
    for m in range(dim):
        S[m] = sum(amp[bin(m ^ H).count("1")] for H in stab)

    corr = code.min_weight_corrections(axis)
    wts = np.array([p ** bin(m).count("1") * (1.0 - p) ** (n - bin(m).count("1"))
                    for m in range(dim)], dtype=float)
    idx = np.arange(dim)
    W = np.zeros(dim, dtype=float)
    for es in corr.values():
        W += wts[idx ^ es]

    return float(1.0 - np.sum(np.abs(S) ** 2 * W))


def dense_mixed_infidelity_matrix(code: CSSCode, p: float, theta: float,
                                  axis: str = "X") -> float:
    """Same quantity via explicit 2^n x 2^n matrices (independent route)."""
    n = code.n
    dim = 1 << n
    # Codespace projector P_0 = P_X P_Z, each a normalised stabiliser average.
    P0 = np.eye(dim, dtype=complex)
    for rows, ptype in ((code.HX, "X"), (code.HZ, "Z")):
        basis = gf2.row_reduce(rows)
        elems = [0]
        for b in basis:
            elems = elems + [e ^ b for e in elems]
        P = np.zeros((dim, dim), dtype=complex)
        for e in elems:
            P += _pauli_matrix(e, n, ptype)
        P0 = P0 @ (P / len(elems))
    # U^{tensor n} = prod_j exp(-i theta P_j / 2).
    base = _X2 if axis == "X" else _Z2
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    rot = c * _I2 - 1j * s * base
    U = _kron([rot] * n)

    corr = code.min_weight_corrections(axis)
    syn = np.array([code.syndrome(m, axis) for m in range(dim)])
    wts = np.array([p ** bin(m).count("1") * (1.0 - p) ** (n - bin(m).count("1"))
                    for m in range(dim)], dtype=float)
    idx = np.arange(dim)

    # D[t][m] = Tr(X_m P_t U P_0)
    total = 0.0
    for t in range(1 << (len(code.HZ) if axis == "X" else len(code.HX))):
        Pt = np.eye(dim, dtype=complex)
        rows = code.HZ if axis == "X" else code.HX
        ptype = "Z" if axis == "X" else "X"
        for i, r in enumerate(rows):
            Pt = Pt @ ((np.eye(dim) + (-1) ** ((t >> i) & 1)
                        * _pauli_matrix(r, n, ptype)) / 2)
        M = Pt @ U @ P0
        # Tr(X_m M) = sum_i M[i ^ rev(m), i]  (X axis) or signed diagonal (Z).
        if axis == "X":
            D = np.array([M[idx ^ _bit_reverse(m, n), idx].sum()
                          for m in range(dim)], dtype=complex)
        else:
            par = np.array([bin(i).count("1") for i in range(dim)])
            D = np.array([np.sum(np.where(par & _bit_reverse(m, n),
                                          -1.0, 1.0) * np.diag(M))
                          for m in range(dim)], dtype=complex)
        for F in range(dim):
            if not wts[F]:
                continue
            es = corr[t ^ int(syn[F])]
            total += wts[F] * abs(D[int(es) ^ F]) ** 2
    dL = 1 << code.k
    return float(1.0 - total / dL ** 2)
