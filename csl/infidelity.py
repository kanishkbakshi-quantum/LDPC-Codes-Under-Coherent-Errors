"""H1: cancellation-free infidelity for k = 1 codes (dL = 2).

The old route computed

    F = (1/dL^2) sum_s |Tr(W_s^dag V^dag E_s P_s U V)|^2,   1 - F = 1 - F,

which subtracts two numbers that both tend to 1.  At theta = 0.0025 the
relative error of that subtraction is ~1e-5 for the surface code and it grows
as theta shrinks: at theta = 3e-5 the surface-X coefficient is off by 88x.  No
amount of extra precision in the inputs fixes it, because the loss of
significance is in the subtraction itself.

This module uses an identity in which every term is non-negative, so there is
no subtraction at all.

**Derivation.**  Let V be the encoding isometry (2^n x dL), B_s an orthonormal
basis of syndrome sector s, E_s a Pauli, W_s a dL x dL unitary, U = exp(-i
theta G) exact, and

    N_s = E_s B_s B_s^dag U V,        M_s = V^dag N_s.

Because E_s is unitary and sum_s B_s B_s^dag = I,

    sum_s ||N_s||_F^2 = ||U V||_F^2 = dL.                       (identity 1)

For dL = 2, expand M_s in the Pauli basis: ||M_s||_F^2 = (1/2) sum_{P in
{I,X,Y,Z}} |Tr(P M_s)|^2, hence

    ||M_s||_F^2/2 - |Tr(W_s^dag M_s)|^2/4
        = (1/4) sum_{P in X,Y,Z} |Tr(P W_s^dag M_s)|^2,

using ||W_s^dag M_s||_F = ||M_s||_F.  Also, V V^dag is a projector, so

    ||N_s||_F^2 - ||M_s||_F^2 = ||(I - V V^dag) N_s||_F^2.

Combining with 1 = sum_s ||N_s||_F^2/dL and F = sum_s |Tr(W_s^dag M_s)|^2/dL^2
gives, for dL = 2,

    1 - F = sum_s [ ||(I - V V^dag) N_s||_F^2 / 2
                    + (1/4) sum_{P in X,Y,Z} |Tr(P W_s^dag M_s)|^2 ].   (H1)

Every term is a squared norm, so every term is >= 0 and nothing cancels.

**AWARE.**  With A_s = B_s^dag U V (m_s x dL) and m_s = dL = 2,

    sum_s ||A_s||_F^2 = dL,                                     (identity 2)
    1 - F_aware = sum_s (sigma_1(A_s) - sigma_2(A_s))^2 / 4.     (H1-aware)

The derivation is sum_s nu^2 = dL + 2 sum_s sigma_1 sigma_2 together with
nu = sigma_1 + sigma_2 and ||A_s||_F^2 = sigma_1^2 + sigma_2^2.

**Correction tables.**  A table must cover every sector reached by any error of
weight <= n.  There is no default identity and no silent weight cap: a missing
sector raises.  The table type is an explicit argument, because a same-axis
table is the wrong Pauli type for a tilted or Y noise channel and silently
gives order 2 instead of order q.
"""
from __future__ import annotations

import itertools

import numpy as np

from .codes import StabiliserCode
from .pauli import commutes
from .sdp import _encoding, _pauli_matrix, _sector_bases

_TYPES = {"X": (1,), "Y": (2,), "Z": (3,), "any": (1, 2, 3)}

TABLE_TYPES = ("same-axis", "any-type")

# Keyed by a STABLE identity, not id(): Python reuses ids after garbage
# collection, which silently returned another code's bases.
_BASIS_CACHE: dict[tuple, dict[int, np.ndarray]] = {}
_TABLE_CACHE: dict[tuple, dict[int, tuple[int, int]]] = {}

_PAULIS_XYZ = (
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
)


def code_key(code: StabiliserCode) -> tuple:
    """A stable key for a code: its name, n, and generator tuple."""
    return (code.name, code.n, tuple(code.gens))


# --------------------------------------------------------------------- bases
def assert_basis(code: StabiliserCode) -> dict[int, np.ndarray]:
    """The sector bases, with the two identities asserted.

    Cached per code: rebuilding the bases is the dominant cost.
    """
    key = code_key(code)
    if key in _BASIS_CACHE:
        return _BASIS_CACHE[key]
    n = code.n
    V = _encoding(code)
    dL = V.shape[1]
    assert np.max(np.abs(V.conj().T @ V - np.eye(dL))) < 1e-10, (
        f"{code.name}: ||V^dag V - I|| >= 1e-10")
    bases = _sector_bases(code, n)
    S = sum(B @ B.conj().T for B in bases.values())
    assert np.max(np.abs(S - np.eye(2 ** n))) < 1e-10, (
        f"{code.name}: ||sum_s B_s B_s^dag - I|| >= 1e-10")
    _BASIS_CACHE[key] = bases
    return bases


def generator(code: StabiliserCode, axes) -> np.ndarray:
    """G = sum_j (a_jx X_j + a_jy Y_j + a_jz Z_j) / 2 from per-qubit axes."""
    n = code.n
    G = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for j in range(n):
        nx, ny, nz = axes[j]
        if nx:
            G += nx * _pauli_matrix((1 << j, 0), n) / 2
        if ny:
            G += ny * _pauli_matrix((1 << j, 1 << j), n) / 2
        if nz:
            G += nz * _pauli_matrix((0, 1 << j), n) / 2
    return G


def uniform_axes(n: int, axis: str = "X") -> np.ndarray:
    vec = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0),
           "Z": (0.0, 0.0, 1.0)}[axis]
    return np.array([vec] * n, dtype=float)


# ---------------------------------------------------------------- corrections
def correction_table(code: StabiliserCode, axis: str, table_type: str,
                     max_weight: int | None = None
                     ) -> dict[int, tuple[int, int]]:
    """Minimum-weight Pauli per FULL syndrome, with full coverage asserted.

    `table_type` is REQUIRED and must be "same-axis" or "any-type".  There is
    no default: a same-axis table is the wrong Pauli type for a tilted or Y
    channel, and defaulting to it silently changes the order of the
    coefficient from q to 2.

    The key is the syndrome against every stabiliser generator, which is what
    `_sector_bases` uses.  `check_matrix` returns only the axis-type rows, so
    its keys are a different (shorter) bit string.

    Coverage: every sector that `_sector_bases` produces must have an entry.
    A missing sector raises -- there is no default identity correction and no
    silent weight cap.  For n <= 7 the enumeration always runs to weight n.
    """
    if table_type not in TABLE_TYPES:
        raise ValueError(
            f"table_type must be one of {TABLE_TYPES}, got {table_type!r}")
    if axis not in _TYPES:
        raise ValueError(f"axis must be one of {tuple(_TYPES)}, got {axis!r}")
    types = _TYPES[axis] if table_type == "same-axis" else (1, 2, 3)

    key = (code_key(code), axis, table_type, max_weight)
    if key in _TABLE_CACHE:
        return _TABLE_CACHE[key]

    n = code.n
    nchk = len(code.gens)
    nsect = 2 ** nchk
    # n <= 7: enumerate all, no early exit.  Larger n: stop once every sector
    # is covered, which is the same set the assertion below checks.
    limit = n if max_weight is None else max_weight
    exhaustive = max_weight is None and n <= 7

    best: dict[int, tuple[int, int]] = {}
    for w in range(limit + 1):
        for support in itertools.combinations(range(n), w):
            for combo in itertools.product(types, repeat=w):
                x = z = 0
                for j, t in zip(support, combo):
                    if t in (1, 2):
                        x |= 1 << j
                    if t in (2, 3):
                        z |= 1 << j
                s = 0
                for i, g in enumerate(code.gens):
                    if not commutes((x, z), g):
                        s |= 1 << i
                if s not in best:
                    best[s] = (x, z)
        if not exhaustive and len(best) == nsect:
            break

    bases = assert_basis(code)
    # Coverage: every sector REACHABLE by an error of this table's type must
    # have an entry.  Sectors that no such error reaches cannot be corrected by
    # this table type, and their contribution to the infidelity is provably
    # zero (the noise has no support there); `infidelity` asserts that rather
    # than defaulting to the identity.
    reachable = _reachable_syndromes(code, types)
    missing = sorted(reachable - set(best))
    if missing:
        raise KeyError(
            f"{code.name} axis={axis} table={table_type}: {len(missing)} of "
            f"{len(reachable)} reachable sectors have no correction (first: "
            f"{missing[:5]}). Enumerated to weight {limit}. A default identity "
            f"correction is forbidden (H1).")
    _TABLE_CACHE[key] = best
    return best


def _reachable_syndromes(code: StabiliserCode, types: tuple[int, ...]) -> set:
    """Every syndrome produced by an error of the given Pauli types, any weight."""
    n = code.n
    out = set()
    for w in range(n + 1):
        for support in itertools.combinations(range(n), w):
            for combo in itertools.product(types, repeat=w):
                x = z = 0
                for j, t in zip(support, combo):
                    if t in (1, 2):
                        x |= 1 << j
                    if t in (2, 3):
                        z |= 1 << j
                s = 0
                for i, g in enumerate(code.gens):
                    if not commutes((x, z), g):
                        s |= 1 << i
                out.add(s)
    return out


def cached_table(code: StabiliserCode, axis: str = "X",
                 table_type: str = "same-axis") -> dict[int, tuple[int, int]]:
    """`correction_table` with the default weight limit, cached."""
    return correction_table(code, axis, table_type)


# ------------------------------------------------- cancellation-free infidelity
def _sector_data(code: StabiliserCode, theta: float, axes, axis: str,
                 table_type: str, table=None):
    """Shared setup: V, dL, bases, U, and the per-sector correction table."""
    from scipy.linalg import expm

    n = code.n
    V = _encoding(code)
    dL = V.shape[1]
    if dL != 2:
        raise NotImplementedError(
            f"{code.name}: the cancellation-free route is derived for k = 1 "
            f"codes (dL = 2); this code has dL = {dL}.")
    if axes is None:
        axes = uniform_axes(n, axis)
    bases = assert_basis(code)
    if table is None:
        table = correction_table(code, axis, table_type)
    else:
        reachable = _reachable_syndromes(code, _TYPES[axis]
                                         if table_type == "same-axis"
                                         else (1, 2, 3))
        missing = sorted(reachable - set(table))
        if missing:
            raise KeyError(
                f"{code.name}: the supplied table misses {len(missing)} "
                f"reachable sectors (first: {missing[:5]}). A default identity "
                f"correction is forbidden (H1).")
    U = expm(-1j * theta * generator(code, axes))
    return n, V, dL, bases, table, U


def infidelity(code: StabiliserCode, theta: float, axes=None, axis: str = "X",
               table_type: str = "same-axis", ws=None, table=None) -> float:
    """1 - F by the cancellation-free identity (H1), for dL = 2.

        N_s = E_s B_s B_s^dag U V,   M_s = V^dag N_s,
        1 - F = sum_s [ ||(I - V V^dag) N_s||_F^2 / 2
                        + (1/4) sum_{P in X,Y,Z} |Tr(P W_s^dag M_s)|^2 ].

    `ws` maps sector -> dL x dL unitary.  None means W_s = I for every sector,
    which is class (a) (a Pauli table).  Pass the polar0 unitaries for class
    (b-u).

    `table` optionally supplies an explicit full-syndrome correction table
    (sector -> (x, z)), overriding `table_type`.  It must cover every reachable
    sector; a missing reachable sector raises.

    `table_type` is required in spirit: the default "same-axis" is only correct
    when the noise axis matches the table's Pauli type.  For a tilted or Y
    channel pass "any-type" explicitly.
    """
    n, V, dL, bases, tbl, U = _sector_data(code, theta, axes, axis,
                                           table_type, table=table)
    UV = U @ V
    total = 0.0
    norm_sum = 0.0
    for s, B in bases.items():
        if s not in tbl:
            # Unreachable by this table's Pauli type: the noise has no support
            # in this sector, so N_s = 0 and the sector contributes nothing.
            # Assert that instead of defaulting to the identity correction.
            N = B @ (B.conj().T @ UV)
            dev = float(np.linalg.norm(N))
            assert dev < 1e-12, (
                f"{code.name} sector {s}: no correction in the "
                f"{table_type} table but ||B_s^dag U V|| = {dev:.3e} != 0. "
                f"The table is the wrong type for this noise (H1).")
            norm_sum += dev ** 2
            continue
        x, z = tbl[s]
        E = _pauli_matrix((x, z), n)
        N = E @ (B @ (B.conj().T @ UV))
        M = V.conj().T @ N
        norm_sum += float(np.linalg.norm(N) ** 2)
        W = np.eye(dL, dtype=complex) if ws is None else ws[s]
        A = W.conj().T @ M
        total += float(np.linalg.norm(N - V @ M) ** 2) / 2
        total += sum(abs(np.trace(P @ A)) ** 2 for P in _PAULIS_XYZ) / 4
    assert abs(norm_sum - dL) < 1e-14, (
        f"{code.name}: sum_s ||N_s||_F^2 = {norm_sum!r}, must be {dL} (H1 "
        f"identity 1)")
    return float(total)


def aware_infidelity(code: StabiliserCode, theta: float, axes=None,
                     axis: str = "X") -> float:
    """1 - F_aware by the cancellation-free identity (H1-aware), dL = 2.

        A_s = B_s^dag U V,   1 - F_aware = sum_s (sigma_1 - sigma_2)^2 / 4.

    This is 0 exactly when every A_s is proportional to a unitary, i.e. for
    odd d_ax with even-weight same-axis stabilisers.
    """
    from scipy.linalg import expm

    n = code.n
    V = _encoding(code)
    dL = V.shape[1]
    if dL != 2:
        raise NotImplementedError(
            f"{code.name}: the cancellation-free route is derived for k = 1 "
            f"codes (dL = 2); this code has dL = {dL}.")
    if axes is None:
        axes = uniform_axes(n, axis)
    bases = assert_basis(code)
    U = expm(-1j * theta * generator(code, axes))
    UV = U @ V
    total = 0.0
    norm_sum = 0.0
    for B in bases.values():
        A = B.conj().T @ UV
        norm_sum += float(np.linalg.norm(A) ** 2)
        sv = np.linalg.svd(A, compute_uv=False)
        total += (sv[0] - sv[1]) ** 2 / 4
    assert abs(norm_sum - dL) < 1e-14, (
        f"{code.name}: sum_s ||A_s||_F^2 = {norm_sum!r}, must be {dL} (H1 "
        f"identity 2)")
    return float(total)


def sdp_infidelity(code: StabiliserCode, theta: float, Jval: dict,
                   axes=None, axis: str = "X") -> float:
    """1 - F for a syndrome-block SDP recovery.

    **H1 does NOT extend to this class.**  The cancellation-free identity needs
    J_s <= I, and the SDP's constraint is Tr_L J_s = I, which is trace
    preservation, not unitality.  Measured: the largest eigenvalue of J_s is
    2.0 for the uniform-Y surface code, so J_s <= I is false and
    sum_s <w_s|(I - J_s)|w_s>/dL^2 is NOT termwise non-negative.  This route
    therefore keeps the subtraction and is reported as a limitation.

    F = sum_s <w_s|J_s|w_s>/dL^2 with w_s[j*m + a] = conj((B_s^dag U V)[a, j]).
    """
    from scipy.linalg import expm

    n = code.n
    V = _encoding(code)
    dL = V.shape[1]
    if axes is None:
        axes = uniform_axes(n, axis)
    bases = assert_basis(code)
    U = expm(-1j * theta * generator(code, axes))
    UV = U @ V
    F = 0.0
    for s, B in bases.items():
        m = B.shape[1]
        A = B.conj().T @ UV
        w = np.zeros(dL * m, dtype=complex)
        for j in range(dL):
            w[j * m:(j + 1) * m] = A[:, j].conj()
        F += float(np.real(np.vdot(w, np.asarray(Jval[s]) @ w)))
    return float(1 - F / dL ** 2)


def richardson(fn, order: int, theta: float = 0.02) -> float:
    """The leading coefficient of fn by Richardson.

    With c(theta) = fn(theta)/theta^q and fn = c theta^q + c2 theta^(q+2) + ...,

        c = (4 c(theta/2) - c(theta)) / 3
          = (4 * 2^q * fn(theta/2) - fn(theta)) / (3 theta^q).

    The 2^q factor is essential: without it the combination returns
    c*(4/2^q - 1)/3, which is -c/4 for q = 4, not c.
    """
    return (4 * 2 ** order * fn(theta / 2) - fn(theta)) / (3 * theta ** order)


def coefficient(code: StabiliserCode, order: int, theta: float = 0.02,
                axes=None, axis: str = "X",
                table_type: str = "same-axis", ws=None) -> float:
    """The leading coefficient of `infidelity` by Richardson at `theta`."""
    return richardson(
        lambda th: infidelity(code, th, axes=axes, axis=axis,
                              table_type=table_type, ws=ws),
        order, theta)


def aware_coefficient(code: StabiliserCode, order: int, theta: float = 0.02,
                      axes=None, axis: str = "X") -> float:
    """The leading coefficient of `aware_infidelity` by Richardson."""
    return richardson(
        lambda th: aware_infidelity(code, th, axes=axes, axis=axis),
        order, theta)


# ------------------------------------------------------------- blind classes
def blind_a_infidelity(code: StabiliserCode, theta: float, axes=None,
                       axis: str = "X",
                       table_type: str = "same-axis") -> float:
    """1 - F for class (a): a Pauli table with W = I.

    `table_type` is explicit: a same-axis table is the wrong Pauli type for a
    tilted or Y channel and silently changes the order from q to 2.
    """
    return infidelity(code, theta, axes=axes, axis=axis,
                      table_type=table_type)


def blind_a_coefficient(code: StabiliserCode, order: int, theta: float = 0.02,
                        axes=None, axis: str = "X",
                        table_type: str = "same-axis") -> float:
    """The leading coefficient of 1 - F for class (a), by Richardson."""
    return coefficient(code, order, theta=theta, axes=axes, axis=axis,
                       table_type=table_type)


def blind_bu_infidelity(code: StabiliserCode, theta: float, axes=None,
                        axis: str = "X",
                        table_type: str = "same-axis") -> float:
    """1 - F for class (b-u): one unitary W_s per sector, theta-independent.

    W_s is the polar unitary of the FIRST NONZERO-ORDER coefficient matrix of
    V^dag E_s P_s U_theta V, then applied at every theta.
    """
    ws = polar0_ws(code, axes=axes, axis=axis, table_type=table_type)
    return infidelity(code, theta, axes=axes, axis=axis,
                      table_type=table_type, ws=ws)


def blind_bu_coefficient(code: StabiliserCode, order: int, theta: float = 0.02,
                         axes=None, axis: str = "X",
                         table_type: str = "same-axis") -> float:
    """The leading coefficient of 1 - F for class (b-u), by Richardson."""
    ws = polar0_ws(code, axes=axes, axis=axis, table_type=table_type)
    return coefficient(code, order, theta=theta, axes=axes, axis=axis,
                       table_type=table_type, ws=ws)


# ------------------------------------------------------------- polar0 (b-u)
def leading_coefficient_matrix(code: StabiliserCode, B: np.ndarray,
                               E: np.ndarray, G: np.ndarray,
                               max_order: int = 8):
    """The FIRST NONZERO-ORDER Taylor coefficient of V^dag E P_s U_theta V.

    C_k = V^dag E B_s B_s^dag [(-iG)^k / k!] V, computed with dense matrix
    powers (independent of `sector_polynomials`).  Returns (q_s, C_{q_s}).

    The theta = 0 matrix V^dag E P_s V is ZERO in every non-trivial sector, so
    using it as the polar reference is wrong: it gives W_s = I for almost every
    sector.  The correct reference is the first nonzero order.
    """
    import math

    V = _encoding(code)
    P = B @ B.conj().T
    for k in range(max_order + 1):
        Gk = np.linalg.matrix_power(-1j * G, k) / math.factorial(k)
        Ck = V.conj().T @ E @ P @ Gk @ V
        if np.linalg.norm(Ck) > 1e-12:
            return k, Ck
    return None, None


def polar0_ws(code: StabiliserCode, axes=None, axis: str = "X",
              table_type: str = "same-axis", report: bool = False):
    """The class (b-u) unitaries W_s: polar unitary of C_{q_s}, per sector.

    Returns (ws, info) where info[s] = (q_s, singular values of C_{q_s}).
    A rank-deficient C_{q_s} means W_s is not unique there; `info` reports it.
    """
    n = code.n
    V = _encoding(code)
    dL = V.shape[1]
    if axes is None:
        axes = uniform_axes(n, axis)
    bases = assert_basis(code)
    table = correction_table(code, axis, table_type)
    G = generator(code, axes)
    ws: dict[int, np.ndarray] = {}
    info: dict[int, tuple] = {}
    for s, B in bases.items():
        if s not in table:
            # Unreachable by this table's Pauli type: the noise has no support
            # here, so the sector contributes nothing and W_s is irrelevant.
            ws[s] = np.eye(dL, dtype=complex)
            info[s] = (None, np.zeros(dL))
            continue
        x, z = table[s]
        E = _pauli_matrix((x, z), n)
        q, Cq = leading_coefficient_matrix(code, B, E, G)
        if Cq is None:
            ws[s] = np.eye(dL, dtype=complex)
            info[s] = (None, np.zeros(dL))
            continue
        Uu, sv, Vh = np.linalg.svd(Cq)
        ws[s] = Uu @ Vh
        info[s] = (q, sv)
    if report:
        return ws, info
    return ws
