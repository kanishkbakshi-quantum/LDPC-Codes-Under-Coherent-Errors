"""Choi SDP for the optimal theta-independent recovery.

Maximise F_q over Choi matrices J of theta-independent CPTP recoveries, subject
to F_0 = 1 and F_2 = ... = F_{q-2} = 0.  The optimum is -F_q*, which is the
leading infidelity coefficient gamma.

The fidelity is linear in J:
    F(theta) = (1/d_L^2) w(theta)^dag J w(theta),
    w(theta) = sum_k theta^k w_k,   w_k = sum_j |j>_L (x) conj(M_k |j>_L),
    M(theta) = U(theta) V,  U(theta) = exp(-i theta G).

Because F <= 1 with F_0 = 1 and F_2 = 0 at the optimum, the odd coefficients
vanish identically, so F = F_0 + theta^2 F_2 + theta^4 F_4 + ... with each F_m
linear in J.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .codes import StabiliserCode
from .pauli import Pauli


@dataclass
class SDPResult:
    code: str
    axis: str
    order: int
    gamma: float
    law: float
    status: str
    solver: str
    residuals: dict = field(default_factory=dict)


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


def _encoding(code: StabiliserCode) -> np.ndarray:
    """Encoding isometry V: 2^n x 2, columns |0_L>, |1_L>.

    D4: v0 is built as a Z_L eigenstate in the code space, by projecting a
    computational basis state with P (I + Z_L)/2 and trying basis states until
    the norm is nonzero.  v1 = X_L v0.

    The previous version took v0 = P|0...0>/||.|| and v1 = X_L v0.  For a
    random code v0 can be a +1 eigenstate of X_L, in which case v1 = v0 and the
    "isometry" has rank 1.  Every sector matrix is then singular, F_0 = 1/2
    instead of 1, and the SDP is infeasible.  Projecting with (I + Z_L)/2 makes
    v0 a Z_L = +1 eigenstate, so X_L v0 is orthogonal to it by construction.
    """
    n = code.n
    dimP = 2 ** n
    zl = code.logical_z

    def project(vec):
        for g in code.gens:
            vec = 0.5 * (vec + _apply_pauli(g, vec, n))
        # Z_L = +1 sector.
        vec = 0.5 * (vec + _apply_pauli(zl, vec, n))
        return vec

    v0 = None
    for b in range(dimP):
        w = np.zeros(dimP, dtype=complex)
        w[b] = 1.0
        w = project(w)
        nrm = np.linalg.norm(w)
        if nrm > 1e-10:
            v0 = w / nrm
            break
    if v0 is None:
        raise ValueError(f"{code.name}: no Z_L = +1 codeword found")

    v1 = _apply_pauli(code.logical_x, v0, n)
    V = np.column_stack([v0, v1])
    # R28-style guard: the isometry must be an isometry.
    dev = np.max(np.abs(V.conj().T @ V - np.eye(2)))
    if dev >= 1e-10:
        raise AssertionError(
            f"{code.name}: ||V^dag V - I|| = {dev:.3e} >= 1e-10")
    return V


def _reachable_basis(code: StabiliserCode, axis: str, order: int,
                     axes: np.ndarray | None = None) -> np.ndarray:
    """Orthonormal basis of the noise-reachable subspace.

    The subspace is span{ P V |i_L> : P same-axis Pauli, wt(P) <= order/2 }.
    All fidelity functionals are confined to it, and any PSD solution on it
    extends to a full CPTP map.

    Built by applying Paulis to the codewords directly, so no 2^n x 2^n matrix
    is ever formed.
    """
    from .pauli import paulis_of_weight

    n = code.n
    V = _encoding(code)
    dL = V.shape[1]
    wmax = order // 2

    cols = []
    if axes is None:
        for wt in range(0, wmax + 1):
            for p in paulis_of_weight(n, wt, axis):
                for j in range(dL):
                    cols.append(_apply_pauli(p, V[:, j], n))
    else:
        # General axis: every Pauli whose support is covered by nonzero axis
        # components is reachable.
        import itertools
        for wt in range(0, wmax + 1):
            for support in itertools.combinations(range(n), wt):
                allowed = []
                ok = True
                for j in support:
                    ts = [t for t in (1, 2, 3) if abs(axes[j][t - 1]) > 1e-15]
                    if not ts:
                        ok = False
                        break
                    allowed.append((j, ts))
                if not ok:
                    continue
                for combo in itertools.product(*[a[1] for a in allowed]):
                    x = z = 0
                    for (j, _), t in zip(allowed, combo):
                        if t in (1, 2):
                            x |= 1 << j
                        if t in (2, 3):
                            z |= 1 << j
                    for j in range(dL):
                        cols.append(_apply_pauli((x, z), V[:, j], n))

    A = np.column_stack(cols)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    keep = s > 1e-10 * s[0]
    return U[:, keep]


def _apply_pauli(p: Pauli, vec: np.ndarray, n: int) -> np.ndarray:
    """Apply a Pauli to a state vector without forming the full matrix.

    Bit convention matches `_pauli_matrix`: qubit 0 is the most significant
    tensor factor, so the basis index has qubit j at bit (n-1-j).

    Y = iXZ needs an explicit factor of i per qubit where both x and z are set.
    Omitting it makes the generator non-Hermitian and the fidelity functional
    non-norm-preserving, which is what produced F > 1 in the generic-axis SDP.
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


def _symmetry_blocks(code: StabiliserCode, B: np.ndarray,
                     axis: str = "X") -> list[np.ndarray]:
    """Orthonormal bases of the symmetry blocks of the reachable subspace.

    The repetition code is invariant under qubit reversal, and that permutation
    commutes with the noise generator and with the code projector, so the SDP
    block-diagonalises.  Solving the blocks separately is much cheaper than
    solving the full problem: at n = 6 the reachable dimension 64 splits into
    36 + 28, and the largest PSD block drops from 128 to 72.

    Returns a list of (r, r_b) isometries, one per block.  If no symmetry is
    found the list is a single identity.
    """
    r = B.shape[1]
    n = code.n
    # Qubit reversal.
    dimP = 2 ** n
    P = np.zeros((dimP, dimP))
    for i in range(dimP):
        j = 0
        for q in range(n):
            if (i >> q) & 1:
                j |= 1 << (n - 1 - q)
        P[j, i] = 1.0
    Br = B.conj().T @ P @ B
    if not np.allclose(Br @ Br.conj().T, np.eye(r), atol=1e-10):
        return [np.eye(r)]
    # Eigenvectors of Br, grouped by eigenvalue.  Br is a real symmetric
    # involution (the reversal permutation is Hermitian and squares to 1), so
    # `eigh` gives orthonormal eigenvectors.  `eig` does not: in a degenerate
    # subspace it returns an arbitrary non-orthonormal basis, which is why the
    # earlier block attempt had per-block F_0 summing to 0.625 instead of 1.
    vals, vecs = np.linalg.eigh(Br)
    blocks = []
    for target in (1.0, -1.0):
        idx = np.flatnonzero(np.abs(vals - target) < 0.5)
        if len(idx) >= 2:
            blocks.append(vecs[:, idx])
    if len(blocks) < 2:
        return [np.eye(r)]
    return blocks


def sdp_gamma_blocked(code: StabiliserCode, axis: str = "X",
                      order: int | None = None, solver: str = "CLARABEL"
                      ) -> SDPResult:
    """Solve the Choi SDP block by block, using the code's permutation symmetry.

    **INVALID.** The symmetry is a symmetry of the noise, not of the recovery:
    the identity channel's Choi matrix has a cross-block part of norm 1.0 out of
    2.0, so restricting J to the block diagonal loses half the identity channel
    and the result is a negative coefficient.  Kept for the record; use
    `sdp_gamma` with SCS instead.  See reports/phase2/A5.md.
    """
    import cvxpy as cp

    n = code.n
    if order is None:
        d = code.axial_distance(axis, cap=n if n <= 30 else 9)
        order = d + 1 if d % 2 == 1 else d

    V = _encoding(code)
    dL = V.shape[1]
    dimP = 2 ** n

    def apply_G(vec: np.ndarray) -> np.ndarray:
        out = np.zeros_like(vec)
        for j in range(n):
            p = (1 << j, 0) if axis == "X" else (0, 1 << j)
            out += _apply_pauli(p, vec, n) / 2
        return out

    Ms = []
    cur = V.copy()
    for k in range(order + 1):
        Ms.append(((-1j) ** k) / math.factorial(k) * cur)
        cur = np.column_stack([apply_G(cur[:, j]) for j in range(dL)])

    B = _reachable_basis(code, axis, order)
    blocks = _symmetry_blocks(code, B, axis)

    total = 0.0
    status = "ok"
    used = solver
    for blk in blocks:
        r = blk.shape[1]
        ws = []
        for k in range(order + 1):
            w = np.zeros(dL * dimP, dtype=complex)
            for j in range(dL):
                w[j * dimP:(j + 1) * dimP] = Ms[k][:, j].conj()
            ws.append((w.reshape(dL, dimP) @ blk.conj()).reshape(-1))
        A = []
        for m in range(order + 1):
            Am = np.zeros((dL * r, dL * r), dtype=complex)
            for k in range(m + 1):
                l = m - k
                if l <= order:
                    Am += np.outer(ws[k], ws[l].conj())
            A.append(Am / dL ** 2)
        J = cp.Variable((dL * r, dL * r), hermitian=True)
        cons = [J >> 0]
        for a in range(r):
            for b in range(a, r):
                cons.append(cp.sum([J[j * r + a, j * r + b]
                                    for j in range(dL)]) == (1.0 if a == b else 0.0))
        # Per-block normalisation: the identity channel's Choi matrix splits
        # across the symmetry blocks, so F_0 = 1 holds only for the sum.  Each
        # block's share is ||P_block w_0||^2 / dL^2, which is what the identity
        # channel contributes to that block.
        f0 = float(np.linalg.norm(ws[0]) ** 2) / dL ** 2
        cons.append(cp.real(cp.sum(cp.multiply(A[0].T, J))) == f0)
        for m in range(1, order):
            cons.append(cp.real(cp.sum(cp.multiply(A[m].T, J))) == 0)
        prob = cp.Problem(cp.Maximize(cp.real(cp.sum(cp.multiply(A[order].T, J)))),
                          cons)
        try:
            prob.solve(solver=getattr(cp, solver), verbose=False)
        except Exception:
            prob.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
            used = "SCS"
        if prob.status not in ("optimal", "optimal_inaccurate"):
            status = prob.status
        total += -prob.value

    from .sector import sector_law
    law = float(sector_law(code, axis).coherent)
    return SDPResult(code=code.name, axis=axis, order=order,
                     gamma=total, law=law, status=status, solver=used)


def _symmetry_subspace(code: StabiliserCode, perms: list[np.ndarray],
                       dimP: int) -> np.ndarray:
    """Orthonormal basis of the +1 eigenspace of a permutation group.

    `perms` are permutation matrices on the physical space.  The group they
    generate fixes both codewords and commutes with the noise generator, so
    every w_k and the identity Choi matrix lie in the +1 eigenspace.  The SDP
    can therefore be restricted to it.

    The projector is the group average (1/|G|) sum_g g, which is Hermitian and
    idempotent, so `eigh` gives an orthonormal basis.
    """
    Proj = np.zeros((dimP, dimP))
    for g in perms:
        Proj += g
    Proj /= len(perms)
    evals, evecs = np.linalg.eigh(Proj)
    return evecs[:, evals > 0.5]


def _reversal_perm(n: int) -> np.ndarray:
    """The qubit-reversal permutation on the physical space."""
    dimP = 2 ** n
    P = np.zeros((dimP, dimP))
    for i in range(dimP):
        j = 0
        for q in range(n):
            if (i >> q) & 1:
                j |= 1 << (n - 1 - q)
        P[j, i] = 1.0
    return P


def _block_perms(n: int, block: int) -> list[np.ndarray]:
    """Permutations within and of blocks of size `block` (Shor's symmetry)."""
    import itertools

    dimP = 2 ** n
    nblocks = n // block
    perms = []
    # Permutations within each block.
    for b in range(nblocks):
        for perm in itertools.permutations(range(block)):
            if perm == tuple(range(block)):
                continue
            P = np.zeros((dimP, dimP))
            for i in range(dimP):
                j = 0
                for q in range(n):
                    if not (i >> q) & 1:
                        continue
                    blk = q // block
                    pos = q % block
                    if blk == b:
                        j |= 1 << (blk * block + perm[pos])
                    else:
                        j |= 1 << q
                P[j, i] = 1.0
            perms.append(P)
    # Permutations of whole blocks.
    for perm in itertools.permutations(range(nblocks)):
        if perm == tuple(range(nblocks)):
            continue
        P = np.zeros((dimP, dimP))
        for i in range(dimP):
            j = 0
            for q in range(n):
                if not (i >> q) & 1:
                    continue
                blk = q // block
                pos = q % block
                j |= 1 << (perm[blk] * block + pos)
            P[j, i] = 1.0
        perms.append(P)
    return perms


def sdp_gamma_symmetric(code: StabiliserCode, axis: str = "X",
                        order: int | None = None, solver: str = "CLARABEL",
                        perms: list[np.ndarray] | None = None) -> SDPResult:
    """Solve the Choi SDP restricted to the +1 eigenspace of a permutation group.

    The group must fix both codewords and commute with the noise generator, so
    that every w_k and the identity Choi matrix lie in the +1 eigenspace.  The
    -1 block then only needs trace preservation and does not affect the
    fidelity, so the SDP reduces to the +1 block.

    For rep6 the reversal gives a 36-dimensional physical subspace, so the SDP
    variable is 72x72 instead of 128x128.
    """
    import cvxpy as cp

    n = code.n
    if order is None:
        d = code.axial_distance(axis, cap=n if n <= 30 else 9)
        order = d + 1 if d % 2 == 1 else d

    V = _encoding(code)
    dL = V.shape[1]
    dimP = 2 ** n

    def apply_G(vec: np.ndarray) -> np.ndarray:
        out = np.zeros_like(vec)
        for j in range(n):
            p = (1 << j, 0) if axis == "X" else (0, 1 << j)
            out += _apply_pauli(p, vec, n) / 2
        return out

    Ms = []
    cur = V.copy()
    for k in range(order + 1):
        Ms.append(((-1j) ** k) / math.factorial(k) * cur)
        cur = np.column_stack([apply_G(cur[:, j]) for j in range(dL)])

    if perms is None:
        perms = [_reversal_perm(n)]
    Bp = _symmetry_subspace(code, perms, dimP)
    r = Bp.shape[1]

    ws = []
    for k in range(order + 1):
        w = np.zeros(dL * dimP, dtype=complex)
        for j in range(dL):
            w[j * dimP:(j + 1) * dimP] = Ms[k][:, j].conj()
        ws.append((w.reshape(dL, dimP) @ Bp.conj()).reshape(-1))

    A = []
    for m in range(order + 1):
        Am = np.zeros((dL * r, dL * r), dtype=complex)
        for k in range(m + 1):
            l = m - k
            if l <= order:
                Am += np.outer(ws[k], ws[l].conj())
        A.append(Am / dL ** 2)

    J = cp.Variable((dL * r, dL * r), hermitian=True)
    cons = [J >> 0]
    for a in range(r):
        for b in range(a, r):
            cons.append(cp.sum([J[j * r + a, j * r + b]
                                for j in range(dL)]) == (1.0 if a == b else 0.0))
    cons.append(cp.real(cp.sum(cp.multiply(A[0].T, J))) == 1)
    for m in range(1, order):
        cons.append(cp.real(cp.sum(cp.multiply(A[m].T, J))) == 0)
    prob = cp.Problem(cp.Maximize(cp.real(cp.sum(cp.multiply(A[order].T, J)))),
                      cons)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob.solve(solver=getattr(cp, solver), verbose=False)
    used = solver
    if prob.status not in ("optimal", "optimal_inaccurate"):
        prob.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
        used = "SCS"

    if J.value is not None:
        Jv = np.asarray(J.value)
        obj_np = float(np.real(np.trace(A[order] @ Jv)))
        if abs(obj_np - float(prob.value)) > 1e-6 * max(1.0, abs(obj_np)):
            raise AssertionError(
                f"cvxpy objective {prob.value:.6e} != Re Tr(A_q J) {obj_np:.6e}")

    from .sector import sector_law
    law = float(sector_law(code, axis).coherent)
    return SDPResult(code=code.name, axis=axis, order=order,
                     gamma=-prob.value, law=law, status=prob.status, solver=used)


def sdp_gamma(code: StabiliserCode, axis: str = "X", order: int | None = None,
              solver: str = "CLARABEL", reduced: bool = True,
              axes: np.ndarray | None = None) -> SDPResult:
    """Solve the Choi SDP and return the optimal leading coefficient.

    With `reduced=True` the SDP is solved on the noise-reachable subspace, which
    keeps the matrix small enough for dense solvers.

    `axes` is an optional (n, 3) array of unit vectors for a general-axis run.
    When it is given, `axis` is ignored and the generator is
    G = (1/2) sum_j n_j . sigma_j.
    """
    import cvxpy as cp

    n = code.n
    if order is None:
        d = code.axial_distance(axis, cap=n if n <= 30 else 9)
        order = d + 1 if d % 2 == 1 else d

    V = _encoding(code)
    dL = V.shape[1]
    dimP = 2 ** n

    # Generator applied to the codewords, without forming G.
    if axes is None:
        def apply_G(vec: np.ndarray) -> np.ndarray:
            out = np.zeros_like(vec)
            for j in range(n):
                p = (1 << j, 0) if axis == "X" else (0, 1 << j)
                out += _apply_pauli(p, vec, n) / 2
            return out
    else:
        def apply_G(vec: np.ndarray) -> np.ndarray:
            out = np.zeros_like(vec)
            for j in range(n):
                nx, ny, nz = axes[j]
                if nx:
                    out += nx * _apply_pauli((1 << j, 0), vec, n) / 2
                if ny:
                    out += ny * _apply_pauli((1 << j, 1 << j), vec, n) / 2
                if nz:
                    out += nz * _apply_pauli((0, 1 << j), vec, n) / 2
            return out

    # M_k = (-i)^k / k! G^k V, computed column by column.
    Ms = []
    cur = V.copy()
    for k in range(order + 1):
        Ms.append(((-1j) ** k) / math.factorial(k) * cur)
        cur = np.column_stack([apply_G(cur[:, j]) for j in range(dL)])

    ws = []
    for k in range(order + 1):
        w = np.zeros(dL * dimP, dtype=complex)
        for j in range(dL):
            w[j * dimP:(j + 1) * dimP] = Ms[k][:, j].conj()
        ws.append(w)

    if reduced:
        B = _reachable_basis(code, axis, order, axes)      # dimP x r
        r = B.shape[1]
        # Project w_k onto H_L (x) reachable without forming a Kronecker product:
        # reshape to (dL, dimP) and multiply on the right by B^dag.
        ws = [ (w.reshape(dL, dimP) @ B.conj()).reshape(-1) for w in ws ]
        J = cp.Variable((dL * r, dL * r), hermitian=True)
        cons = [J >> 0]
        # Partial trace over the logical factor: Tr_L(J)[a, b] = delta_ab.
        # Written as one scalar equality per (a, b) with a <= b, each a sum of
        # dL entries of J.  Building a sparse matrix and multiplying by
        # cp.vec(J) makes cvxpy materialise a dense (r(r+1)/2) x (dL r)^2
        # object, which is 86 GB at r = 128.
        # Convention: J is the Choi matrix of the recovery, normalised so that
        # Tr_L J = I_P.  The identity channel's Choi matrix is
        # J = sum_{j,k} |j><k| (x) V|j><k|V^dag, whose partial trace over the
        # logical factor is sum_j V|j><j|V^dag = I on the code space, which is
        # the identity on the reachable subspace.
        for a in range(r):
            for b in range(a, r):
                target = 1.0 if a == b else 0.0
                cons.append(
                    cp.sum([J[j * r + a, j * r + b] for j in range(dL)]) == target)
    else:
        J = cp.Variable((dL * dimP, dL * dimP), hermitian=True)
        # The trace-preservation constraint is Tr_L J = P, the projector onto
        # the code space, NOT the identity on the full physical space.  The
        # identity recovery's Choi matrix has Tr_L J = V V^dag = P exactly
        # (verified numerically: max |Tr_L J_id - P| = 0.0), so requiring
        # Tr_L J = I makes the problem infeasible for any code with n > k.
        P_code = V @ V.conj().T
        cons = [J >> 0, cp.partial_trace(J, (dL, dimP), 0) == P_code]
        r = dimP

    # Precompute the Hermitian matrices A_m with F_m(J) = Re Tr(A_m J).
    # Building the quadratic form inside cvxpy makes it expand
    # ws[k]^dag J ws[l] into a dense (dL r)^2 x (dL r)^2 expression, which is
    # both slow and numerically unreliable; a precomputed A_m keeps the
    # constraint a single trace.
    A = []
    for m in range(order + 1):
        Am = np.zeros((dL * r, dL * r), dtype=complex)
        for k in range(m + 1):
            l = m - k
            if l <= order:
                Am += np.outer(ws[k], ws[l].conj())
        A.append(Am / dL ** 2)

    def F(m: int):
        # F(theta) = (1/dL^2) w(theta)^dag J w(theta), with
        # w(theta) = sum_k theta^k w_k and w_0 = sum_j |j>_L (x) conj(V|j>_L)
        # the unnormalised maximally entangled state.  The identity channel has
        # J = |w_0><w_0|, so F_0 = |<w_0|w_0>|^2 / dL^2 = 1.
        #
        # Written as sum(A_m * J) rather than trace(A_m @ J): the matrix
        # product makes cvxpy materialise a dense (dL r)^2 x (dL r)^2
        # expression, which is 4.3 GB at r = 64.
        return cp.real(cp.sum(cp.multiply(A[m].T, J)))

    # The identity channel's F_m, needed as the target for the even orders.
    J_id = np.outer(ws[0], ws[0].conj())
    F_id = [float(np.real(np.trace(A[m] @ J_id))) for m in range(order + 1)]

    cons.append(F(0) == 1)
    # Every order below `order` must vanish, not just the even ones.  For a
    # single axis the odd coefficients vanish identically by the theta -> -theta
    # symmetry, but for a generic axis they do not, and omitting them lets the
    # solver return a J with F_1 != 0, which is not a valid comparison.
    for m in range(1, order):
        cons.append(F(m) == 0)

    prob = cp.Problem(cp.Maximize(F(order)), cons)
    status = "ok"
    used = solver
    import warnings
    try:
        with warnings.catch_warnings():
            # CLARABEL reports "Solution may be inaccurate" at these sizes; the
            # values still agree with the law to 1e-5, which is recorded in the
            # CSV.  Suppress the warning so `make verify` output stays readable.
            warnings.simplefilter("ignore")
            prob.solve(solver=getattr(cp, solver), verbose=False)
    except Exception:
        prob.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
        used = "SCS"
    if prob.status not in ("optimal", "optimal_inaccurate"):
        # Retry with SCS, which is more memory-frugal.
        try:
            prob.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
            used = "SCS"
        except Exception:
            pass
    if prob.status not in ("optimal", "optimal_inaccurate"):
        status = prob.status

    # Assert that cvxpy's objective equals the numpy recomputation of
    # Re Tr(A_q J), and that the constraints hold.  `cp.sum(cp.multiply(A, J))`
    # sums A_ij J_ij = Tr(A^T J), so the transpose is essential for complex A.
    if J.value is not None:
        Jv = np.asarray(J.value)
        obj_np = float(np.real(np.trace(A[order] @ Jv)))
        if abs(obj_np - float(prob.value)) > 1e-6 * max(1.0, abs(obj_np)):
            raise AssertionError(
                f"cvxpy objective {prob.value:.6e} != Re Tr(A_q J) {obj_np:.6e}")
        # CLARABEL reports "optimal_inaccurate" at these sizes; 1e-5 is the
        # accuracy it actually delivers.
        f0 = float(np.real(np.trace(A[0] @ Jv)))
        if abs(f0 - 1.0) > 1e-5:
            raise AssertionError(f"F_0 = {f0:.6e}, expected 1")
        # Every order below `order` is constrained to vanish.
        for m in range(1, order):
            fm = float(np.real(np.trace(A[m] @ Jv)))
            if abs(fm) > 1e-5:
                raise AssertionError(f"F_{m} = {fm:.6e}, expected 0")

    if axes is None:
        from .sector import sector_law
        law = float(sector_law(code, axis).coherent)
    else:
        from .general_axis import gamma_general_axis
        law = gamma_general_axis(code, axes, max_weight=order)[0]
    return SDPResult(code=code.name, axis=axis, order=order,
                     gamma=-prob.value, law=law, status=status, solver=used)


def _sector_bases(code: StabiliserCode, n: int) -> dict[int, np.ndarray]:
    """Orthonormal basis of each joint eigenspace of ALL stabiliser generators.

    Returns {syndrome: B} with B of shape (2^n, m_s), the columns orthonormal.
    """
    from .sdp import _pauli_matrix

    dimP = 2 ** n
    Gms = [_pauli_matrix(g, n) for g in code.gens]
    nchk = len(Gms)
    out: dict[int, np.ndarray] = {}
    for s in range(2 ** nchk):
        P = np.eye(dimP, dtype=complex)
        for i, Gm in enumerate(Gms):
            P = P @ ((np.eye(dimP) + (-1) ** ((s >> i) & 1) * Gm) / 2)
        evals, evecs = np.linalg.eigh(P)
        B = evecs[:, evals > 0.5]
        if B.shape[1]:
            out[s] = B
    return out


def _sector_ws(code: StabiliserCode, axes, order: int, n: int,
               bases: dict[int, np.ndarray]) -> dict[int, list[np.ndarray]]:
    """w_k^s in C^(dL*m_s) with w_k^s[j*m_s + a] = conj((B_s^dag M_k)[a, j]).

    M_k = (-iG)^k/k! V, the same convention as `sdp_gamma`.
    """
    V = _encoding(code)
    dL = V.shape[1]

    if axes is None:
        raise ValueError("axes must be given")
    def apply_G(vec: np.ndarray) -> np.ndarray:
        out = np.zeros_like(vec)
        for j in range(n):
            nx, ny, nz = axes[j]
            if nx:
                out += nx * _apply_pauli((1 << j, 0), vec, n) / 2
            if ny:
                out += ny * _apply_pauli((1 << j, 1 << j), vec, n) / 2
            if nz:
                out += nz * _apply_pauli((0, 1 << j), vec, n) / 2
        return out

    Ms = []
    cur = V.copy()
    for k in range(order + 1):
        Ms.append(((-1j) ** k) / math.factorial(k) * cur)
        cur = np.column_stack([apply_G(cur[:, j]) for j in range(dL)])

    out: dict[int, list[np.ndarray]] = {}
    for s, B in bases.items():
        m = B.shape[1]
        ws = []
        for k in range(order + 1):
            Mk = B.conj().T @ Ms[k]          # m x dL
            wk = np.zeros(dL * m, dtype=complex)
            for j in range(dL):
                wk[j * m:(j + 1) * m] = Mk[:, j].conj()
            ws.append(wk)
        out[s] = ws
    return out


def _solver_stat(prob, key):
    """Pull a residual out of a solver's extra_stats, whatever its nesting."""
    stats = getattr(prob.solver_stats, "extra_stats", None)
    if not isinstance(stats, dict):
        return float("nan")
    if key in stats:
        return float(stats[key])
    info = stats.get("info")
    if isinstance(info, dict) and key in info:
        return float(info[key])
    return float("nan")


def _duality_gap(prob):
    """Primal minus dual objective, from the equality-constraint duals.

    CLARABEL does not always expose its gap through cvxpy, so compute it
    directly: for a problem with equality constraints A x = b and duals y,
    the Lagrangian dual objective is -y.b.
    """
    from cvxpy.constraints.zero import Equality

    if prob.value is None:
        return float("nan")
    total = 0.0
    for con in prob.constraints:
        if not isinstance(con, Equality):
            continue
        dual = con.dual_value
        if dual is None:
            return float("nan")
        rhs = con.args[1].value
        total += float(np.sum(np.real(np.asarray(dual) * np.asarray(rhs))))
    # For a minimisation the dual objective is -y.b; for a maximisation it is
    # +y.b.  Either way the gap is |primal - dual|.
    sign = -1.0 if prob.objective.NAME == "minimize" else 1.0
    return abs(float(prob.value) - sign * total)


def sdp_gamma_syndrome_blocks(code: StabiliserCode, axis: str = "X",
                              order: int | None = None,
                              solver: str = "CLARABEL",
                              axes: np.ndarray | None = None,
                              tol: float = 1e-10) -> SDPResult:
    """SDP over syndrome-conditioned recoveries, one block per syndrome.

    This is the numerical certificate for the theorem in docs/optimality.md.
    For each joint eigenspace s of ALL stabiliser generators, with orthonormal
    basis B_s of dimension m_s:

      w_k^s in C^(dL*m_s),  w_k^s[j*m_s + a] = conj((B_s^dag M_k)[a, j]),
      J_s Hermitian PSD of size (dL*m_s) x (dL*m_s),
      Tr_L J_s = I_{m_s}   (the recovery on sector s is any CPTP map),
      F_m = sum_s sum_{k+l=m} (w_k^s)^dag J_s w_l^s / dL^2,

    with F_0 = 1 and F_m = 0 for 1 <= m < order.  Maximise F_order.

    The correction C_s is absorbed into J_s and is NOT applied separately: the
    SDP searches over all recoveries of the class, of which the syndrome
    decoder is one.

    `axes` is an (n, 3) array of unit vectors; when given, `axis` is ignored.
    """
    import cvxpy as cp

    n = code.n
    if order is None:
        d = code.axial_distance(axis, cap=n if n <= 30 else 9)
        order = d + 1 if d % 2 == 1 else d

    if axes is None:
        axes = np.array([[1.0, 0.0, 0.0] if axis == "X" else [0.0, 0.0, 1.0]]
                         * n)

    V = _encoding(code)
    dL = V.shape[1]

    bases = _sector_bases(code, n)
    ws = _sector_ws(code, axes, order, n, bases)

    Js = {s: cp.Variable((dL * bases[s].shape[1], dL * bases[s].shape[1]),
                         hermitian=True) for s in ws}
    cons = [Js[s] >> 0 for s in ws]

    # Trace preservation: Tr_L J_s = I_{m_s}.
    for s in ws:
        m = bases[s].shape[1]
        for a in range(m):
            for b in range(a, m):
                target = 1.0 if a == b else 0.0
                cons.append(
                    sum(Js[s][j * m + a, j * m + b] for j in range(dL)) == target)

    def F(m: int):
        tot = 0
        for s in ws:
            ms = bases[s].shape[1]
            A = np.zeros((dL * ms, dL * ms), dtype=complex)
            for k in range(m + 1):
                l = m - k
                if l <= order:
                    A += np.outer(ws[s][k], ws[s][l].conj())
            A /= dL ** 2
            tot = tot + cp.real(cp.sum(cp.multiply(A.T, Js[s])))
        return tot

    cons.append(F(0) == 1)
    for m in range(1, order):
        cons.append(F(m) == 0)

    prob = cp.Problem(cp.Maximize(F(order)), cons)
    status = "ok"
    used = solver
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prob.solve(solver=getattr(cp, solver), tol_gap_abs=tol,
                       tol_gap_rel=tol, tol_feas=tol, verbose=False)
    except Exception:
        prob.solve(solver=cp.SCS, eps=tol, max_iters=200000)
        used = "SCS"
    if prob.status not in ("optimal", "optimal_inaccurate"):
        status = prob.status

    # Residuals and duality gap.
    resid = {}
    resid["duality_gap"] = _duality_gap(prob)
    resid["primal_res"] = _solver_stat(prob, "res_pri")
    resid["dual_res"] = _solver_stat(prob, "res_dual")
    if all(Js[s].value is not None for s in ws):
        for m in range(order + 1):
            val = 0.0
            for s in ws:
                ms = bases[s].shape[1]
                A = np.zeros((dL * ms, dL * ms), dtype=complex)
                for k in range(m + 1):
                    l = m - k
                    if l <= order:
                        A += np.outer(ws[s][k], ws[s][l].conj())
                A /= dL ** 2
                val += float(np.real(np.trace(A @ np.asarray(Js[s].value))))
            resid[m] = val
        mineig = min(float(np.linalg.eigvalsh(np.asarray(Js[s].value)).min())
                     for s in ws)
        resid["min_eig"] = mineig

    if axes is None:
        from .sector import sector_law
        law = float(sector_law(code, axis).coherent)
    else:
        from .general_axis import gamma_general_axis
        law = gamma_general_axis(code, axes, max_weight=order)[0]
    return SDPResult(code=code.name, axis=axis, order=order,
                     gamma=-prob.value, law=law, status=status, solver=used,
                     residuals=resid)
