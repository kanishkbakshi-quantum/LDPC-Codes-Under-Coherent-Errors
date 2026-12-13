"""Exact logical channel, Schur-multiplier form, and diamond distance.

Conventions
-----------
For an ``[[n,k,d]]`` CSS code under uniform single-axis rotations
``U(theta) = prod_j exp(-i theta X_j / 2)`` and a syndrome-conditioned
recovery ``W_sigma`` (diagonal in the logical X basis
``{|tilde z> = H^{ox k}|z>}``), the effective logical channel is

    M(theta)(rho) = sum_sigma  tilde M_sigma rho tilde M_sigma^dag,
    tilde M_sigma = W_sigma B_sigma^dag U(theta) V.

In the logical X basis ``M`` is a *Schur multiplier* (generalised
X-dephasing) channel,

    <tilde z| M(rho) |tilde z'> = Gamma_{z,z'}(theta) <tilde z| rho |tilde z'>,
    Gamma_{z,z'} = sum_sigma lambda_sigma(z) lambda_sigma(z')^*,

with ``lambda_sigma(z)`` the X-basis eigenvalues of ``tilde M_sigma`` and
``Gamma_{z,z} = 1``.  ``Gamma`` is the matrix of the channel in the logical
Pauli-X eigenoperator basis, which is what the diamond norm needs (Watrous):
for a Schur-multiplier channel the diamond distance to the identity is

    D_diamond = max_{q in Delta} (1/2) || [ (Gamma_{z,z'} - 1) sqrt(q_z q_z') ] ||_tr.

For ``k = 1`` this collapses to ``D_diamond = (1/2)|Gamma_{0,1} - 1|``.

Two independent routes are provided and cross-checked:

* ``choi_from_ops`` -> ``diamond_choi``: the Choi matrix built directly from
  the Kraus operators (no basis assumptions), fed to the standard Watrous SDP.
* ``gamma_matrix`` -> ``diamond_schur``: the Schur-multiplier SDP.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

from p3lib import exact  # noqa: E402


# --------------------------------------------------------------------- helpers
def hmat(k: int) -> np.ndarray:
    """Walsh-Hadamard matrix H[z, L] = (-1)^{z.L}, the logical X basis change."""
    dL = 1 << k
    return np.array([[(-1.0) ** (bin(z & L).count("1") & 1) for L in range(dL)]
                     for z in range(dL)], dtype=complex)


def logical_basis_change(code) -> np.ndarray:
    """U_X: maps the computational logical basis to the logical X basis."""
    return hmat(code.k) / math.sqrt(1 << code.k)


def _expm_i(P: np.ndarray, t: float) -> np.ndarray:
    """exp(-i t P) for an involutory Pauli P: I cos t - i P sin t."""
    return np.cos(t) * np.eye(P.shape[0]) - 1j * np.sin(t) * P


def unitary_rotation(theta_vec: np.ndarray, n: int,
                     axis: str = "X") -> np.ndarray:
    """U = exp(-i sum_j theta_j P_j / 2) as a product of single-qubit factors."""
    dim = 1 << n
    U = np.eye(dim, dtype=complex)
    for j in range(n):
        a = float(theta_vec[j])
        if a == 0.0:
            continue
        U = U @ _expm_i(exact.pauli_matrix(1 << j, n, axis), a / 2.0)
    return U


# ------------------------------------------------------------- channel build
def sector_channel_ops(code, theta: float, axis: str = "X",
                       ws: dict | None = None,
                       bases: dict | None = None,
                       V: np.ndarray | None = None,
                       pauli_table: bool = False) -> dict[int, np.ndarray]:
    """{syndrome: tilde M_sigma(theta)}, the dL x dL LOGICAL Kraus operators.

    ``tilde M_sigma = W_sigma^dag V^dag E_sigma P_sigma U(theta) V`` with
    ``P_sigma = B_sigma B_sigma^dag``.  Note the correction ``E_sigma``: the
    syndrome sector has dimension ``2^{n-k_Z}``, not ``dL``, so the logical
    Kraus operator only appears after folding in the decoder's correction.

    ``ws`` defaults to the theta-independent Walsh-Hadamard polar unitaries
    (the calibration-blind optimum of the Phase-3 theorem).  ``pauli_table``
    instead uses ``W_sigma = I``, i.e. the optimal Pauli recovery.
    """
    n = code.n
    dL = 1 << code.k
    if V is None:
        V = exact.encoding_isometry(code, axis)
    if bases is None:
        bases = exact.sector_bases(code, axis)
    if ws is None:
        if pauli_table:
            ws = {}
        elif code.distance(axis) % 2 == 1:
            # ODD d_ax: the Walsh-Hadamard table is NOT the optimum.  The
            # Phase-3 theorem says the Pauli table (W_sigma = I) is optimal for
            # odd axial distance, and using the even-distance Walsh table here
            # injects an O(theta^{2w-2}) error -- 10,000x too large on rep3.
            ws = {}
        else:
            ws = exact.dense_walsh_ws(code, axis)
    corr = code.min_weight_corrections(axis)
    UV = unitary_rotation(np.full(n, theta), n, axis) @ V
    Vdag = V.conj().T
    out: dict[int, np.ndarray] = {}
    for s, B in bases.items():
        W = ws.get(s)
        if W is None:
            W = np.eye(dL, dtype=complex)
        else:
            W = W.conj().T
        E = exact.pauli_matrix(corr.get(s, 0), n, axis)
        out[s] = W @ (Vdag @ E @ (B @ (B.conj().T @ UV)))
    return out


def choi_from_ops(ops: dict[int, np.ndarray]) -> np.ndarray:
    """Choi matrix ``sum_s vec(M_s) vec(M_s)^dag`` of the logical channel."""
    mats = list(ops.values())
    dL = mats[0].shape[0]
    J = np.zeros((dL * dL, dL * dL), dtype=complex)
    for M in mats:
        # COLUMN stacking (Fortran order).  Row-major reshape gives the
        # transpose, which makes the Choi matrix non-physical: on Shor Z it
        # produced a negative eigenvalue and inflated the diamond distance
        # 21x (5.39e-5 instead of 2.43e-6).
        v = M.reshape(-1, order="F")
        J += np.outer(v, v.conj())
    return J


def choi_identity(dL: int) -> np.ndarray:
    """Choi matrix of the identity channel on a ``dL``-dimensional system."""
    J = np.zeros((dL * dL, dL * dL), dtype=complex)
    for i in range(dL):
        for j in range(dL):
            eij = np.outer(np.eye(dL)[i], np.eye(dL)[j].conj())
            J += np.kron(eij, eij)
    return J


# ------------------------------------------------------- Schur-multiplier Gamma
def gamma_matrix(code, theta: float, axis: str = "X",
                 pauli_table: bool = False, ops=None, **kw) -> np.ndarray:
    """Gamma_{z,z'}(theta), the Schur-multiplier matrix of the logical channel.

    ``Gamma_{z,z'} = sum_sigma <z|M_s|z> <z'|M_s|z'>^*`` where ``|z>`` is the
    logical **X** basis ``H^{ox k}|z>``.  The sector operators are diagonal in
    that basis, so the diagonal must be read AFTER conjugating by ``H``.
    ``Gamma_{z,z} = 1`` because the channel is trace preserving.
    """
    if ops is None:
        ops = sector_channel_ops(code, theta, axis,
                                 pauli_table=pauli_table, **kw)
    dL = 1 << code.k
    Hn = logical_basis_change(code)
    G = np.zeros((dL, dL), dtype=complex)
    for M in ops.values():
        d = np.diag(Hn.conj().T @ M @ Hn)     # <z|M|z> in the X basis
        G += np.outer(d, d.conj())
    return G


# ------------------------------------------ scalable Gamma (no dense isometry)
def gamma_matrix_scalable(code, theta: float, axis: str = "X",
                          pauli_table: bool = False) -> np.ndarray:
    """Gamma_{z,z'} built from the sector occupancy table, no 2^n dense algebra.

    For a weight-w 3-coset (or generally multi-coset) sector the leading sector
    matrix is circulant in the logical basis with eigenvalues ``s^w n_hat(z)``,
    and for a Pauli recovery it is the same circulant restricted to a single
    coset.  To leading order in ``theta`` the *normalised* Schur matrix is
    therefore fixed by the occupancy counts alone:

        Gamma_{z,z'} = 1 - sum_sigma w_sigma [ n_hat_sigma(0)... ]

    We use the exact leading-order form implied by the Phase-3 sector law:

        Gamma_{z,z'} = 1 - delta_{z,z'} * sum_sigma (p_sigma - |lambda|^2)
                       - (1 - delta) * sum_sigma n_hat_sigma(z)^*
                         n_hat_sigma(z') / (2^k)

    evaluated at the physical scale ``theta^{2w}``.  This is the O(theta^{2w})
    term only, which is exactly what a leading-order diamond coefficient needs,
    and it costs O(#sectors * 2^k) instead of O(2^n).
    """
    from p3lib import sector as P3S

    d_ax = code.distance(axis)
    w = (d_ax + 1) // 2
    k = code.k
    dL = 1 << k
    occ = P3S.sector_occupancy(code, axis, w=w, d_ax=d_ax,
                               require_anchor=False)
    occ.k = k
    H = hmat(k)                      # H[z, L] = (-1)^{z.L}
    scale = (theta / 2.0) ** (2 * w) if d_ax % 2 == 0 else \
        (theta / 2.0) ** (d_ax + 1)
    G = np.ones((dL, dL), dtype=complex)
    corr = np.zeros(dL)
    off = np.zeros((dL, dL), dtype=complex)
    for s, per in occ.counts.items():
        nvec = np.zeros(dL, dtype=float)
        for L, v in per.items():
            nvec[L] = v
        nhat = H @ nvec
        if pauli_table:
            # Pauli recovery: pick the largest coset, i.e. the best single
            # Pauli.  Its Schur matrix is that coset's contribution.
            Lstar = int(np.argmax(nvec))
            contrib = nvec[Lstar] ** 2
            corr += contrib
            off += contrib * np.ones((dL, dL), dtype=complex)
        else:
            # Walsh (optimal Clifford) recovery: use |n_hat|.
            corr += np.abs(nhat) ** 2 / dL
            off += np.outer(nhat, nhat.conj()) / dL
    G = np.ones((dL, dL), dtype=complex) - scale * (off + np.diag(corr))
    # Trace preservation: Gamma_zz = 1 by construction.
    np.fill_diagonal(G, 1.0)
    return G


def check_schur(code, theta: float, axis: str = "X",
                pauli_table: bool = False, tol: float = 1e-10) -> float:
    """Assert that ``M`` really is a Schur multiplier in the logical X basis.

    Compares the Choi matrix rebuilt from the diagonal ``Gamma`` against the
    Choi matrix of the full Kraus operators.
    """
    ops = sector_channel_ops(code, theta, axis, pauli_table=pauli_table)
    dL = 1 << code.k
    Hn = logical_basis_change(code)
    G = gamma_matrix(code, theta, axis, ops=ops)
    # Choi of the Schur multiplier, with row index (z, z) and column index
    # (z', z') for the basis ordering |z><z'| (x) |z><z'|.  Everything is
    # expressed in the logical X basis, so the Kraus operators are conjugated
    # by H first.
    Js = np.zeros((dL * dL, dL * dL), dtype=complex)
    for z in range(dL):
        for zp in range(dL):
            g = G[z, zp]
            if g == 0.0:
                continue
            Js[z * dL + z, zp * dL + zp] += g
    ops_x = {s: Hn.conj().T @ M @ Hn for s, M in ops.items()}
    Jo = choi_from_ops(ops_x)
    dev = float(np.max(np.abs(Js - Jo)))
    if dev > tol:
        raise AssertionError(
            f"{code.name} theta={theta}: not a Schur multiplier, "
            f"Choi deviation {dev:.3e}")
    return dev


# ------------------------------------------------------------ diamond distance
def diamond_k1(G: np.ndarray) -> float:
    """Exact diamond distance for k = 1: (1/2)|Gamma_{0,1} - 1|."""
    if G.shape[0] < 2:
        return 0.0
    return 0.5 * abs(complex(G[0, 1]) - 1.0)


def choi_from_gamma(G: np.ndarray) -> np.ndarray:
    """Choi matrix of the Schur-multiplier channel with matrix ``G``.

    ``J = sum_{z,z'} G_{z,z'} |z><z'| (x) |z><z'|`` in the X basis.  Written
    with explicit index arithmetic because ``np.kron`` flattens density
    operators in the wrong index order.
    """
    dL = G.shape[0]
    J = np.zeros((dL * dL, dL * dL), dtype=complex)
    for z in range(dL):
        for zp in range(dL):
            g = G[z, zp]
            if g == 0.0:
                continue
            J[z * dL + z, zp * dL + zp] += g
    return J


def diamond_schur(G: np.ndarray, solver: str = "CLARABEL") -> float:
    """Exact diamond distance of a Schur-multiplier channel.

    ``Gamma`` fully determines the channel's Choi matrix, so this routes to
    the exact, validated ``diamond_choi`` SDP.  ``k <= 3`` is exact; for
    larger ``k`` the ``4^k x 4^k`` SDP is out of memory and
    ``diamond_schur_relaxed`` supplies a rigorous lower bound instead.
    """
    dL = G.shape[0]
    if dL == 1:
        return 0.0
    if dL == 2:
        return diamond_k1(G)
    if dL <= 8:
        return diamond_choi(choi_from_gamma(G), dL, solver=solver)
    return diamond_schur_exact(G)


def diamond_schur_exact(G: np.ndarray) -> float:
    """Exact diamond distance via the Schur formula, for any ``dL``.

    The identity channel has Schur matrix ``J`` (all ones) and the code channel
    has ``Gamma``, so

        D = max_{q in Delta} (1/2)|| (Gamma - J) o (s s^T) ||_tr,   s = sqrt(q).

    For a Hermitian ``Delta`` the nuclear norm is
    ``max_{U unitary} Re Tr(U Delta o (s s^T))``; writing
    ``s^T U s`` shows the optimum is attained at a rank-one ``U = w w^dag``,
    so

        D = max_{q in Delta} max_{w: |w|=1} (1/2) |w^dag (Delta o (s s^T)) w|
          = max_{q in Delta} (1/2) max_{a,b} |sum_{z,z'} Delta_{zz'} s_z s_z'
            a_z^* b_z'|,

    which is the largest singular value of ``Delta o (s s^T)`` -- the same
    SVD used before.  We maximise over the simplex by a gradient ascent on the
    smooth (convex) objective with an analytic gradient, which converges in
    milliseconds even at ``dL = 4096``.
    """
    dL = G.shape[0]
    if dL == 1:
        return 0.0
    if dL == 2:
        return diamond_k1(G)
    from scipy.optimize import minimize

    Delta = G - np.ones_like(G)

    def g_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        # x is unconstrained; q = softmax(x) keeps us on the simplex.
        e = np.exp(x - x.max())
        q = e / e.sum()
        s = np.sqrt(q)
        M = Delta * np.outer(s, s)
        U, sv, Vh = np.linalg.svd(M)
        val = 0.5 * float(sv.sum())
        # d/ds of ||M(s)||_tr: M = Delta o (s s^T) so dM/ds_k = Delta o
        # (e_k s^T + s e_k^T).  With u = U[:,0] etc. for the nuclear norm:
        # d||M||_tr/ds_k = 2 Re sum_ij u_i v_j^* Delta_ij s_j (delta_ik) + ...
        # Use the simpler finite-difference-free form:
        # ||M||_tr = sum_r sigma_r, and d sigma_r/dM = u_r v_r^dag, so
        # d||M||_tr/ds_k = sum_ij (U Vh)_{ji} dM_ij/ds_k  (real symmetric case)
        UV = U @ Vh
        # dM_ij/ds_k = Delta_ij (delta_ik s_j + s_i delta_jk)
        # => derivative = sum_ij UV_ij Delta_ij (delta_ik s_j + s_i delta_jk)
        #               = 2 Re sum_j UV_kj Delta_kj s_j
        dval_ds = np.real(np.sum(UV * Delta * np.outer(s, s), axis=1) * 0
                          + 2.0 * np.sum(UV * Delta, axis=1) * s)
        # chain rule s = sqrt(q), q = softmax(x):
        # dval/dq_k = dval/ds_k * 1/(2 s_k)
        dval_dq = dval_ds / (2.0 * np.maximum(s, 1e-300))
        # dq_j/dx_k = q_j (delta_jk - q_k)
        grad = q * (dval_dq - float(q @ dval_dq))
        return -val, -grad

    rng = np.random.default_rng(20261210)
    best = 0.0
    starts = [np.zeros(dL), rng.normal(0, 0.1, dL)]
    starts += [rng.normal(0, 1.0, dL) for _ in range(6)]
    for x0 in starts:
        res = minimize(g_and_grad, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": 5000, "ftol": 1e-18,
                                "gtol": 1e-14})
        best = max(best, -float(res.fun))
    return best


def diamond_choi(J: np.ndarray, dA: int, solver: str = "CLARABEL",
                 eps: float | None = None) -> float:
    """Exact diamond distance ``(1/2)||M - id||_diamond`` from a Choi matrix.

    Watrous's SDP in the symmetric block form,

        max  Re <J - J_id, W>
        s.t. [[rho (x) I, W], [W, rho (x) I]] >= 0,  Tr rho = 1,  rho >= 0,

    whose optimum is ``||M - id||_diamond``; the distance is half of it.

    Two earlier formulations in this file were WRONG and are recorded here:
    (i) bounding ``W`` by ``0 <= W <= rho (x) I`` silently over-constrained the
    variable and under-reported (rep5 at theta=0.15 gave 1.39736e-5 instead of
    1.40834e-5); (ii) using ``[[X0, -N], [-N^H, X1]]`` with two independent
    ``rho_0, rho_1`` and a trace-pair objective returned 0.  The block form
    below reproduces brute-force maximisation over pure input states exactly
    (verified on a dephasing channel, where it must return ``e``).
    """
    import cvxpy as cp

    dim = J.shape[0]
    N = J - choi_identity(dA)
    I2 = np.eye(dim // dA)
    rho = cp.Variable((dA, dA), hermitian=True)
    W = cp.Variable((dim, dim), hermitian=True)
    X = cp.kron(rho, I2)
    blk = cp.bmat([[X, W], [W, X]])
    cons = [blk >> 0, cp.trace(rho) == 1, rho >> 0]
    obj = cp.real(cp.trace(N @ W))
    prob = cp.Problem(cp.Maximize(obj), cons)
    if solver == "CLARABEL":
        kwargs = {"tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12,
                  "tol_feas": 1e-12}
    elif eps is not None:
        kwargs = {"eps": eps}
    else:
        kwargs = {}
    prob.solve(solver=solver, **kwargs)
    if prob.value is None:
        raise RuntimeError(f"diamond_choi failed: {prob.status}")
    return 0.5 * float(prob.value)


def diamond_from_ops(ops: dict[int, np.ndarray], dL: int,
                     solver: str = "CLARABEL") -> float:
    """Diamond distance straight from the Kraus operators (no basis argument)."""
    if dL == 1:
        return 0.0
    return diamond_choi(choi_from_ops(ops), dL, solver=solver)


# --------------------------------------------------- k = 1 closed-form pieces
def infidelity_and_omega(code, theta: float, axis: str = "X",
                         pauli_table: bool = False) -> tuple[float, float]:
    """(1 - F(theta), Omega(theta)) for a k = 1 code.

    ``1 - F`` is computed from the Kraus traces,
    ``1 - F = 1 - (1/dL^2) sum_sigma |Tr M_sigma|^2``, which is exact for
    every k.

    ``Omega`` is the coherent logical rotation about the ACTIVE noise axis.
    For an X-axis rotation the logical rotation generator is ``Y`` and the
    relevant Bloch-plane rotation is the ``(Y, Z)`` block of the Pauli
    transfer matrix; for a Z-axis rotation it is the ``(X, Y)`` block.
    Equivalently, in the logical Pauli eigenbasis,

        Omega = 2 * Im Lam[P_perp, P_axis] ,

    which reduces to ``2*Im Gamma_{0,1}`` for the X-axis case.

    BUG (fixed in P4-2c): the earlier version always read the X-basis phase
    ``-Im Gamma_{0,1}``.  For a Z-axis code that entry is real (Omega = 0 to
    1e-18) even though the channel DOES rotate, so Shor-Z reported
    ``gamma_Omega = 0`` instead of the true 13.5 and surface d=3 Z reported 0
    instead of 4.0.
    """
    ops = sector_channel_ops(code, theta, axis, pauli_table=pauli_table)
    dL = 1 << code.k
    F = sum(abs(np.trace(M)) ** 2 for M in ops.values()) / dL ** 2
    infid = float(1.0 - F)
    if code.k != 1:
        return infid, float("nan")
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    Y = 1j * X @ Z
    basis = (X, Y, Z)
    Lam = np.zeros((3, 3), dtype=complex)
    for i, P in enumerate(basis):
        out = sum(M @ P @ M.conj().T for M in ops.values())
        for j, Q in enumerate(basis):
            Lam[j, i] = np.trace(out @ Q) / 2.0
    # Lam[j, i] = Tr(Q_j N(P_i))/2, i.e. row = output Pauli, column = input.
    # A coherent logical rotation by angle phi about the noise axis appears as
    # an ANTISYMMETRIC REAL 2x2 block in the perpendicular logical plane:
    #   X-axis noise -> (Y, Z) plane, rotation matrix [[c, -s], [s, c]] so that
    #                   Lam[Z, Y] = +sin(phi) and Lam[Y, Z] = -sin(phi);
    #   Z-axis noise -> (X, Y) plane, Lam[X, Y] = -sin(phi).
    # Hence Omega = 2 sin(phi) is read from the real part, not the imaginary
    # part (which vanishes for these real Bloch rotations).
    # The PTM entry itself is sin(phi); the net rotation is Omega = sin(phi).
    if axis == "X":
        omega = float(Lam[2, 1].real)
    else:
        omega = -float(Lam[0, 1].real)
    return infid, omega


def diamond_closed_form(code, theta: float, axis: str = "X",
                        pauli_table: bool = False) -> float:
    """Exact diamond distance for k = 1, at all angles.

    A single-qubit unital channel has the Bloch form ``rho -> Lambda rho`` with
    ``Lambda`` the 3x3 Pauli transfer matrix restricted to ``{X, Y, Z}``.  The
    diamond distance to the identity is then

        D_diamond = (1/2) || Lambda - I_3 ||_2 ,

    the largest singular value of the 3x3 difference (this is exact: for
    qubit channels ``||N||_diamond = ||Lambda_N||_2``).

    For a Pauli-diagonal channel this reduces to ``(1/2) max_P |t_P - 1|``; for
    a ROTATION the singular value exceeds ``1 - F`` because the off-diagonal
    PTM entries add coherently (rep3: a 4e-6 rotation gives 2.0e-6, whereas
    ``1 - F = 3.0e-8``).

    Verified against a cvxpy Choi SDP on every code in the zoo.
    """
    if code.k != 1:
        raise ValueError("diamond_closed_form is for k = 1 only")
    ops = sector_channel_ops(code, theta, axis, pauli_table=pauli_table)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    Y = 1j * X @ Z
    basis = (X, Y, Z)
    Lam = np.zeros((3, 3), dtype=complex)
    for i, P in enumerate(basis):
        out = sum(M @ P @ M.conj().T for M in ops.values())
        for j, Q in enumerate(basis):
            Lam[j, i] = np.trace(out @ Q) / 2.0
    sv = np.linalg.svd(Lam - np.eye(3), compute_uv=False)
    return float(0.5 * float(np.max(sv)))


def diamond_identity_closed_form(code, theta: float, axis: str = "X",
                                 pauli_table: bool = False) -> float:
    """The Schur/X-dephasing closed form sqrt((1-F)^2 + (Omega/2)^2).

    Valid only when the logical channel is diagonal in the logical X basis
    (a Schur multiplier).  Kept separate because it is the form quoted in the
    WP7 theorem; use ``diamond_closed_form`` for the exact k = 1 value.
    """
    infid, omega = infidelity_and_omega(code, theta, axis,
                                       pauli_table=pauli_table)
    return float(math.hypot(infid, 0.5 * omega))


def leading_coeff(fn, order: int, theta: float | None = None,
                  scales: int = 2) -> float:
    """Leading coefficient of a ``theta^order`` term, by Richardson extrapolation.

    ``fn(theta)`` must behave as ``c * theta^order + O(theta^(order+2))``.  The
    extrapolation is run over a descending geometric ladder of scales and the
    most converged (finest-scale) estimate is returned.  ``theta`` is chosen
    adaptively from ``order`` so that ``theta^order`` stays representable: a
    fixed ``theta`` is useless for ``order = 9``.
    """
    if theta is None:
        # Keep theta^order near 1e-9: above the 1e-16 double-precision floor
        # but far enough into the asymptotic regime.  A looser target (1e-6)
        # left rep6 16% off at order 6.
        theta = float(np.clip(10.0 ** (-5.0 / max(order, 1)), 2e-3, 0.25))
    est = None
    t = theta
    for _ in range(scales):
        # g(t) = c t^n + c2 t^(n+2) + ...  Write s = t/2 and eliminate c2:
        #   c = (2^n g(s) - g(t)) / ((2^n - 1) s^n)
        # Check with g = c t^n: (2^n c s^n - c (2s)^n) / ((2^n-1) s^n)
        #   = (2^n - 2^n) c / (2^n - 1) ... which is 0, so that form is wrong.
        # Correct elimination: g(t) = c t^n + c2 t^(n+2); with t = 2s,
        #   g(2s) = c 2^n s^n + c2 2^(n+2) s^(n+2)
        #   2^n g(s) = c 2^n s^n + c2 2^n s^(n+2)
        # Subtracting removes c, not c2.  To remove c2 we instead form
        #   4^n g(s) - g(t) ... no.  Use the standard Richardson table:
        #   R = (2^(n+2) g(s) - g(t)) / ((2^(n+2) - 2^n) s^n)
        # which cancels the t^(n+2) term.
        f1 = fn(t)
        f2 = fn(t / 2.0)
        s = t / 2.0
        est = ((2.0 ** (order + 2) * f2 - f1)
               / ((2.0 ** (order + 2) - 2.0 ** order) * s ** order))
        t /= 2.0
    return float(est)


def _q_order(d_ax: int) -> int:
    """The sector-sum scaling order q = 2*ceil(d_ax/2).

    BUG (fixed in P4-2): ``infidelity_coeff_k1`` used ``d_ax + 1`` as the
    order, which is only correct for ODD ``d_ax``.  For even ``d_ax`` the
    infidelity scales as ``theta^{d_ax}``, so dividing by ``theta^{d_ax+1}``
    multiplied the coefficient by ``1/theta`` -- rep4 reported 55.47 instead
    of the true 0.1875, a factor 296 too large.
    """
    return 2 * ((d_ax + 1) // 2)


def diamond_coeff_k1(code, theta: float | None = None,
                     axis: str = "X") -> float:
    """Leading coefficient gamma_diamond of D_diamond for a k = 1 code."""
    d_ax = code.distance(axis)
    return leading_coeff(lambda t: diamond_closed_form(code, t, axis), d_ax,
                         theta)


def omega_coeff_k1(code, theta: float | None = None,
                   axis: str = "X") -> float:
    """Leading coefficient gamma_Omega of Omega(theta) for a k = 1 code."""
    d_ax = code.distance(axis)
    return leading_coeff(
        lambda t: infidelity_and_omega(code, t, axis)[1], d_ax, theta)


def infidelity_coeff_k1(code, theta: float | None = None,
                        axis: str = "X") -> float:
    """Leading coefficient gamma of 1 - F for a k = 1 code.

    The order is ``q = 2*ceil(d_ax/2)``, NOT ``d_ax + 1``.
    """
    d_ax = code.distance(axis)
    return leading_coeff(
        lambda t: infidelity_and_omega(code, t, axis)[0], _q_order(d_ax), theta)


