"""Reference classes for the coherent-error problem, with R31 names.

R31: every name states the class.  The classes are

  aware   the recovery may depend on theta.  The per-sector optimum over
          unitaries W_s(theta) is sum_s nu(B_s^dag U(theta) V)^2 / dL^2.
  blind   the recovery is theta-independent.
  a       a Pauli correction table with W = I (the syndrome decoder).
  b-u     one unitary W_s per sector, theta-independent.
  b       per-sector CPTP, theta-independent (the syndrome-block SDP).

**H1: every infidelity here is computed by the cancellation-free route** in
`csl.infidelity`.  The old route formed `F = sum_s |Tr(...)|^2/dL^2` and then
subtracted from 1, which loses all significance as theta shrinks: at
theta = 1e-5 the surface-X coefficient was off by 7100x.  The cancellation-free
identity has no subtraction, so every term is a non-negative squared norm.

The AWARE optimum is the object the author identified in continuation 10:

    F_aware(theta) = sum_s nu(B_s^dag U(theta) V)^2 / dL^2,

with B_s an orthonormal basis of the joint eigenspace of ALL generators with
syndrome s, nu the nuclear (trace) norm, and U(theta) = exp(-i theta G) exact.

**When is F_aware = 1?**  Exactly when every sector matrix B_s^dag U V is
proportional to a unitary, so that nu = |Tr| and sum_s nu^2 = dL^2.  That
happens for **odd d_ax with even-weight same-axis stabilisers**: the leading
amplitude carries a relative phase (-i)^{odd}, so each sector's matrix is a
single Pauli times a scalar.  It fails for **even d_ax** (rep4, rep6), where two
Pauli components with the same phase appear and the matrix is a genuine sum.

For rep4 the closed form is

    1 - F_aware = 1 - (c^8 + 4 s^2 c^6 + 3 s^4 c^4) = 3 s^4 - 2 s^6,

with s = sin(theta/2), c = cos(theta/2), i.e. (3/16) theta^4 -- the law.

The blind references are the theta-independent ones: `blind_bu` (one unitary
per sector, W_s fixed at the first nonzero order) and `blind_a` (the Pauli
table).

**Table type.**  `table_type` is an explicit argument everywhere.  A same-axis
table is the wrong Pauli type for a tilted or Y channel and silently changes
the order of the coefficient from q to 2, so there is no default.
"""
from __future__ import annotations

import numpy as np

from .codes import StabiliserCode
from .infidelity import (
    assert_basis,
    aware_infidelity as _aware_infidelity,
    coefficient as _coefficient,
    correction_table,
    generator,
    infidelity as _infidelity,
    polar0_ws,
    richardson,
    uniform_axes,
)

__all__ = [
    "assert_basis", "assert_tp", "aware_coefficient", "aware_infidelity",
    "aware_is_one", "blind_a_coefficient", "blind_a_infidelity",
    "blind_bu_coefficient", "blind_bu_infidelity", "cached_correction",
    "correction_table", "generator", "leading_coefficient_matrix",
    "min_weight_correction", "polar0_ws", "uniform_axes",
]

_TYPES = {"X": (1,), "Y": (2,), "Z": (3,), "any": (1, 2, 3)}


# ---------------------------------------------------------------- corrections
def _table_type_from_types(axis: str, types) -> str:
    """Map the legacy `types` tuple onto an explicit table type."""
    if tuple(types) == _TYPES[axis]:
        return "same-axis"
    if tuple(types) == (1, 2, 3):
        return "any-type"
    raise ValueError(
        f"types={types!r} is neither the same-axis set {_TYPES[axis]!r} nor "
        f"the any-type set (1, 2, 3); pass table_type explicitly")


def min_weight_correction(code: StabiliserCode, axis: str = "X",
                          types: tuple[int, ...] | None = None,
                          table_type: str | None = None
                          ) -> dict[int, tuple[int, int]]:
    """Minimum-weight Pauli per FULL syndrome, with full coverage asserted.

    H1 forbids the old silent identity default and the silent weight cap: a
    sector reached by an error of the table's type must have an entry, or this
    raises.  `table_type` is "same-axis" or "any-type"; passing `types`
    directly is the legacy form and is mapped onto it.
    """
    if table_type is None:
        table_type = "same-axis" if types is None else \
            _table_type_from_types(axis, types)
    return correction_table(code, axis, table_type)


def cached_correction(code: StabiliserCode, axis: str = "X",
                      table_type: str = "same-axis"
                      ) -> dict[int, tuple[int, int]]:
    """The minimum-weight correction table, cached per (code, axis, type)."""
    return correction_table(code, axis, table_type)


def assert_tp(kraus, label: str = "") -> float:
    """R28: assert sum K^dag K = I to 1e-12.  Returns the deviation.

    The Kraus operators need not be square: a map from the physical space to
    the logical space has K of shape (dL, 2^n), and K^dag K then acts on the
    physical space.  The identity to compare against is therefore of size
    `shape[1]`, not `shape[0]` (continuation 14, K9: the clean-clone run of
    `make data` exposed this on a3_kraus.py, whose Kraus operators are 2 x 32).
    """
    mats = [k[1] if isinstance(k, tuple) else k for k in kraus]
    if not mats:
        return 0.0
    dim = mats[0].shape[1]
    acc = sum(K.conj().T @ K for K in mats)
    dev = float(np.max(np.abs(acc - np.eye(dim))))
    assert dev < 1e-12, f"{label}: ||sum K^dag K - I|| = {dev:.3e}"
    return dev


# ------------------------------------------------------------- aware optimum
def aware_infidelity(code: StabiliserCode, theta: float, axes=None,
                     axis: str = "X") -> float:
    """1 - F_aware, the AWARE optimum (recovery may depend on theta).

        F_aware = sum_s nu(B_s^dag U(theta) V)^2 / dL^2.

    Computed by the cancellation-free identity
    `sum_s (sigma_1(A_s) - sigma_2(A_s))^2 / 4` (H1-aware), so there is no
    subtraction.  This is 0 exactly for odd d_ax with even-weight same-axis
    stabilisers, and strictly positive for even d_ax.
    """
    return _aware_infidelity(code, theta, axes=axes, axis=axis)


def aware_coefficient(code: StabiliserCode, order: int, axes=None,
                      axis: str = "X", theta: float = 0.02) -> float:
    """The leading coefficient of 1 - F_aware, by Richardson at `theta`."""
    return richardson(
        lambda th: _aware_infidelity(code, th, axes=axes, axis=axis),
        order, theta)


def aware_is_one(code: StabiliserCode, axis: str = "X",
                 thetas=(0.05, 0.2, 0.5)) -> bool:
    """True when sum_s nu^2 = dL^2, i.e. F_aware = 1 at every theta."""
    return all(abs(_aware_infidelity(code, t, axis=axis)) < 1e-12
               for t in thetas)


# ------------------------------------------------------------- blind classes
def blind_a_infidelity(code: StabiliserCode, theta: float, axes=None,
                       axis: str = "X", types=None,
                       table_type: str = "same-axis") -> float:
    """1 - F for class (a): a Pauli table with W = I.

        F = (1/dL^2) sum_s |Tr(V^dag E_s P_s U V)|^2,

    computed by the cancellation-free identity (H1), so no subtraction.

    `table_type` selects the correction Pauli type and is explicit: a
    same-axis table is the wrong type for a tilted or Y channel.  `types` is
    the legacy form and is mapped onto `table_type`.
    """
    if types is not None:
        table_type = _table_type_from_types(axis, types)
    return _infidelity(code, theta, axes=axes, axis=axis,
                       table_type=table_type)


def blind_a_coefficient(code: StabiliserCode, order: int, axes=None,
                        axis: str = "X", theta: float = 0.02,
                        types=None, table_type: str = "same-axis") -> float:
    """The leading coefficient of 1 - F for class (a), by Richardson."""
    if types is not None:
        table_type = _table_type_from_types(axis, types)
    return _coefficient(code, order, theta=theta, axes=axes, axis=axis,
                        table_type=table_type)


def leading_coefficient_matrix(code: StabiliserCode, s: int, B: np.ndarray,
                               E: np.ndarray, G: np.ndarray,
                               max_order: int = 8):
    """The FIRST NONZERO-ORDER Taylor coefficient of V^dag E P_s U_theta V.

    C_k = V^dag E B_s B_s^dag [(-iG)^k / k!] V, computed with dense matrix
    powers (independent of `sector_polynomials`).  Returns (q_s, C_{q_s}).

    The theta = 0 matrix V^dag E P_s V is ZERO in every non-trivial sector, so
    using it as the polar reference is wrong: it gives W_s = I for almost every
    sector.  The correct reference is the first nonzero order.
    """
    from .infidelity import leading_coefficient_matrix as _lcm

    return _lcm(code, B, E, G, max_order=max_order)


def blind_bu_infidelity(code: StabiliserCode, theta: float, axes=None,
                        axis: str = "X", types=None,
                        table_type: str = "same-axis") -> float:
    """1 - F for class (b-u): one unitary W_s per sector, theta-independent.

    W_s is the polar unitary of the FIRST NONZERO-ORDER coefficient matrix of
    V^dag E_s P_s U_theta V, then applied at every theta:

        F = (1/dL^2) sum_s |Tr(W_s^dag V^dag E_s P_s U(theta) V)|^2,

    computed by the cancellation-free identity (H1), so no subtraction.

    `table_type` is explicit.  On a tilted axis the same-axis table is the
    wrong Pauli type and gives order 2 instead of order q; pass "any-type".
    """
    if types is not None:
        table_type = _table_type_from_types(axis, types)
    ws = polar0_ws(code, axes=axes, axis=axis, table_type=table_type)
    return _infidelity(code, theta, axes=axes, axis=axis,
                       table_type=table_type, ws=ws)


def blind_bu_coefficient(code: StabiliserCode, order: int, axes=None,
                         axis: str = "X", theta: float = 0.02,
                         types=None, table_type: str = "same-axis") -> float:
    """The leading coefficient of 1 - F for class (b-u), by Richardson."""
    if types is not None:
        table_type = _table_type_from_types(axis, types)
    ws = polar0_ws(code, axes=axes, axis=axis, table_type=table_type)
    return _coefficient(code, order, theta=theta, axes=axes, axis=axis,
                        table_type=table_type, ws=ws)


# ------------------------------------------------------- backward-compatible
def decoder_infidelity(code, theta, axes=None, axis="X", correction=None):
    """Deprecated alias for `blind_a_infidelity` (class a, same-axis table)."""
    return blind_a_infidelity(code, theta, axes=axes, axis=axis)


def decoder_coefficient(code, order, axes=None, axis="X", theta=0.02):
    """Deprecated alias for `blind_a_coefficient`."""
    return blind_a_coefficient(code, order, axes=axes, axis=axis, theta=theta)


def polar_infidelity(code, theta, axes=None, axis="X"):
    """Deprecated alias for `blind_bu_infidelity`."""
    return blind_bu_infidelity(code, theta, axes=axes, axis=axis)


def assert_identity(code, axes, theta=0.01):
    """|sum_s nu(B_s^dag U V)^2 - dL^2|.  Zero iff F_aware = 1."""
    from scipy.linalg import expm

    from .sdp import _encoding

    n = code.n
    V = _encoding(code)
    dL = V.shape[1]
    bases = assert_basis(code)
    U = expm(-1j * theta * generator(code, axes))
    total = sum(float(np.linalg.svd(B.conj().T @ U @ V,
                                    compute_uv=False).sum()) ** 2
                for B in bases.values())
    return abs(total - dL ** 2)
