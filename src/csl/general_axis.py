"""WP-1.2: general-axis coherent noise.

Model.  Each qubit j rotates about its own axis n_j by angle a_j = theta r_j / 2:

    U = prod_j exp(-i a_j n_j . sigma_j)
      = sum_E c_E E,   E = tensor_j P_j,

with

    c_E = prod_{j in supp(E)} (-i sin a_j * n_{j,P_j}) * prod_{j not in supp(E)} cos a_j,

where n_{j,P} is the component of n_j along Pauli P (n_x, n_y, n_z).

Sector matrices.  For each syndrome s fix a reference candidate E_s (minimum
weight, deterministic tie rule).  For any normaliser element N,

    Phi(N) := V^dag N V  in  span{I, Xbar, Ybar, Zbar},

with Ybar := i Xbar Zbar.  The sector matrix is

    M_s(theta) = sum_{E in sector s} c_E * Phi(E_s E).

Trace preservation: sum_s M_s^dag M_s = I.

Optimal sector recovery.  With a theta-independent logical unitary W_s,

    1 - F = sum_s [ ||M_s||_F^2 / 2 - |tr(W_s M_s)|^2 / 4 ].

Choosing W_s as the adjoint of the theta -> 0 polar unitary of the leading
coefficient matrix maximises the second term.  If that matrix is singular the
sector is flagged and the SDP should be used instead.
"""
from __future__ import annotations

import cmath
import itertools
from dataclasses import dataclass, field

import numpy as np

from .codes import StabiliserCode
from .pauli import Pauli, commutes, gf2_basis, gf2_reduce, multiply, symplectic_vector, weight


# ---------------------------------------------------------------- Pauli strings
@dataclass(frozen=True)
class PauliString:
    """A Pauli string with an explicit phase, as (x, z, phase) with phase in {1, i, -1, -i}."""

    x: int
    z: int
    phase: complex = 1.0 + 0j

    def __mul__(self, other: "PauliString") -> "PauliString":
        # Phase from Y = iXZ: count positions where both have X and Z.
        x1, z1 = self.x, self.z
        x2, z2 = other.x, other.z
        # Standard Pauli multiplication phase.
        # P_a P_b = i^{eps} P_{a xor b}, eps from the symplectic form.
        eps = 0
        n = max(x1.bit_length(), z1.bit_length(), x2.bit_length(), z2.bit_length())
        for i in range(n):
            a_x = (x1 >> i) & 1
            a_z = (z1 >> i) & 1
            b_x = (x2 >> i) & 1
            b_z = (z2 >> i) & 1
            # Local phase table for (a, b) -> i^eps.
            if a_x and a_z:          # a = Y
                if b_x and b_z:      # b = Y
                    eps += 0
                elif b_x:            # b = X
                    eps += 3         # YX = -iZ
                elif b_z:            # b = Z
                    eps += 1         # YZ = iX
            elif a_x:                # a = X
                if b_x and b_z:      # b = Y
                    eps += 1         # XY = iZ
                elif b_z:            # b = Z
                    eps += 3         # XZ = -iY
            elif a_z:                # a = Z
                if b_x and b_z:      # b = Y
                    eps += 3         # ZY = -iX
                elif b_x:            # b = X
                    eps += 1         # ZX = iY
        phase = self.phase * other.phase * (1j ** (eps % 4))
        return PauliString(x1 ^ x2, z1 ^ z2, phase)

    def dagger(self) -> "PauliString":
        return PauliString(self.x, self.z, self.phase.conjugate())

    def is_identity(self) -> bool:
        return self.x == 0 and self.z == 0


def pauli_string(x: int, z: int, phase: complex = 1.0 + 0j) -> PauliString:
    return PauliString(x, z, phase)


# ---------------------------------------------------------------- normaliser map
@dataclass
class NormaliserMap:
    """Phi(N) = V^dag N V for normaliser elements, as a 2x2 matrix."""

    code: StabiliserCode
    _cache: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Logical basis matrices.
        self.I = np.eye(2, dtype=complex)
        self.X = np.array([[0, 1], [1, 0]], dtype=complex)
        self.Z = np.array([[1, 0], [0, -1]], dtype=complex)
        self.Y = 1j * self.X @ self.Z

    def phi(self, p: Pauli) -> np.ndarray:
        """Phi(p) for a normaliser element p, reduced modulo the stabiliser group.

        This is a *projective* representation: Phi(A) Phi(B) = phase * Phi(AB)
        with a phase in {1, i, -1, -i}.  Use `phi_phased` when the phase
        matters, which it does for any sector matrix built from more than one
        term.
        """
        key = p
        if key in self._cache:
            return self._cache[key]
        mat, phase = self.phi_phased(p)
        out = phase * mat
        self._cache[key] = out
        return out

    def phi_phased(self, p: Pauli) -> tuple[np.ndarray, complex]:
        """Phi(p) together with the phase of the reduction.

        Returns (matrix, phase) with Phi(p) = phase * matrix, where `matrix` is
        one of I, Xbar, Ybar, Zbar.  The phase is the one that makes
        `phi_phased` multiplicative: for normaliser elements A, B,
        phase(AB) * matrix(AB) = phase(A) * phase(B) * matrix(A) * matrix(B).
        """
        if not self.code.in_normaliser(p):
            raise ValueError("p is not in the normaliser")
        # Reduce p to I, Xbar, Ybar or Zbar modulo the stabiliser group, keeping
        # the phase from the Pauli multiplication.
        for name, L in (("I", (0, 0)), ("X", self.code.logical_x),
                        ("Z", self.code.logical_z)):
            r = multiply(p, L)
            if self.code.is_stabiliser(r):
                mat = {"I": self.I, "X": self.X, "Z": self.Z}[name]
                return mat, 1.0 + 0j
        # Ybar := i Xbar Zbar, so a normaliser element equal to Xbar Zbar up to
        # a stabiliser is -i Ybar, not Ybar.  Getting this phase wrong breaks
        # multiplicativity and, with it, trace preservation of the sector
        # matrices.
        r, ph = _pauli_mul_phase(p, self.code.logical_x)
        r, ph2 = _pauli_mul_phase(r, self.code.logical_z)
        if self.code.is_stabiliser(r):
            # p * Xbar * Zbar = ph * ph2 * (stabiliser), so
            # p = ph * ph2 * (Xbar Zbar)^-1 = ph * ph2 * Zbar Xbar
            #   = -ph * ph2 * Xbar Zbar = -ph * ph2 * (-i Ybar)
            #   = i * ph * ph2 * Ybar.
            return self.Y, 1j * ph * ph2
        raise ValueError("could not reduce the normaliser element")


# ---------------------------------------------------------------- sector matrices
@dataclass
class SectorMatrix:
    syndrome: int
    reference: Pauli
    matrix: np.ndarray          # 2x2, leading order in theta
    order: int                  # lowest nonzero order


def _axis_components(n_hat: np.ndarray) -> tuple[float, float, float]:
    return float(n_hat[0]), float(n_hat[1]), float(n_hat[2])


def _pauli_component(n_hat: np.ndarray, ptype: int) -> float:
    """Component of n_hat along Pauli type: 0=I, 1=X, 2=Y, 3=Z."""
    nx, ny, nz = _axis_components(n_hat)
    return {0: 0.0, 1: nx, 2: ny, 3: nz}[ptype]


def _ptype(x: int, z: int, j: int) -> int:
    xi = (x >> j) & 1
    zi = (z >> j) & 1
    if xi and zi:
        return 2
    if xi:
        return 1
    if zi:
        return 3
    return 0


def sector_matrices(code: StabiliserCode, axes: np.ndarray, theta: float,
                    max_weight: int | None = None) -> dict[int, SectorMatrix]:
    """Sector matrices for general per-qubit axes, at finite theta.

    `axes` is an (n, 3) array of unit vectors.  The amplitudes are the exact
    finite-theta ones, so the loss contains every order up to max_weight.
    """
    n = code.n
    if max_weight is None:
        max_weight = n if n <= 10 else 6
    nmap = NormaliserMap(code)

    candidates: list[tuple[Pauli, complex]] = []
    for w in range(0, max_weight + 1):
        for support in itertools.combinations(range(n), w):
            choices = []
            ok = True
            for j in support:
                allowed = [t for t in (1, 2, 3) if abs(_pauli_component(axes[j], t)) > 1e-15]
                if not allowed:
                    ok = False
                    break
                choices.append((j, allowed))
            if not ok or len(choices) != len(support):
                continue
            for combo in itertools.product(*[c[1] for c in choices]):
                x = z = 0
                amp = 1.0 + 0j
                for (j, _), t in zip(choices, combo):
                    if t in (1, 2):
                        x |= 1 << j
                    if t in (2, 3):
                        z |= 1 << j
                    amp *= -1j * np.sin(theta / 2) * _pauli_component(axes[j], t)
                for j in range(n):
                    if j not in support:
                        amp *= np.cos(theta / 2)
                candidates.append(((x, z), amp))

    by_syn: dict[int, list[tuple[Pauli, complex]]] = {}
    for p, amp in candidates:
        s = _syndrome_int(code, p)
        by_syn.setdefault(s, []).append((p, amp))

    out: dict[int, SectorMatrix] = {}
    for s, entries in by_syn.items():
        entries.sort(key=lambda e: (weight(e[0]), e[0]))
        ref = entries[0][0]
        M = np.zeros((2, 2), dtype=complex)
        for p, amp in entries:
            r = multiply(ref, p)
            if not code.in_normaliser(r):
                continue
            M += amp * nmap.phi(r)
        out[s] = SectorMatrix(syndrome=s, reference=ref, matrix=M, order=0)
    return out


def sector_matrices_centred(code: StabiliserCode, axes: np.ndarray, theta: float,
                            max_weight: int | None = None) -> dict[int, SectorMatrix]:
    """Sector matrices with the reference error's own amplitude removed.

    The reference E_s is the decoder's *correction*, not an error.  The sector
    Kraus operator is C_s K_s where K_s = sum_E c_E E, so the matrix we want is

        M_s = sum_{E in sector s} c_E * Phi(E_s E),

    and the E = E_s term contributes c_{E_s} * Phi(I) = c_{E_s} I.  That term is
    the identity component of the sector and is present in the physical Kraus
    operator, so it must be kept.  This function is identical to
    `sector_matrices`; it exists to document the convention.
    """
    return sector_matrices(code, axes, theta, max_weight)


def _syndrome_int(code: StabiliserCode, p: Pauli) -> int:
    s = 0
    for i, g in enumerate(code.gens):
        if not commutes(p, g):
            s |= 1 << i
    return s


def _coeffs(M: np.ndarray) -> tuple[complex, complex, complex, complex]:
    """Coefficients of I, X, Y, Z in a 2x2 matrix."""
    a = (M[0, 0] + M[1, 1]) / 2
    b = (M[0, 1] + M[1, 0]) / 2
    c = (M[0, 1] - M[1, 0]) / (2j)
    d = (M[0, 0] - M[1, 1]) / 2
    return a, b, c, d


def pauli_max_loss(M: np.ndarray) -> float:
    """Sector loss when the recovery is restricted to a logical Pauli.

    The sector Kraus operator is W M with W in {I, Xbar, Ybar, Zbar}.  The
    sector entanglement fidelity is (1/4)|Tr(W M)|^2, and Tr(W M) = 2 * (the
    coefficient of W in M), so the best Pauli gives 2 max|coef|.  The loss is

        (1/2) Tr[M^dag M] - max_{W in Pauli} |Tr(W M)|^2 / 4
      = sum|coef|^2 - max|coef|^2.
    """
    a, b, c, d = _coeffs(M)
    fro2 = abs(a) ** 2 + abs(b) ** 2 + abs(c) ** 2 + abs(d) ** 2
    return fro2 - max(abs(a), abs(b), abs(c), abs(d)) ** 2


def polar_loss(M: np.ndarray) -> float:
    """Sector loss for the optimal theta-independent logical unitary.

    W is allowed to be any unitary on the 2-dimensional logical space, not just
    a Pauli.  Then max_W |Tr(W M)| is the nuclear norm sigma_1 + sigma_2, and

        loss = (1/2) Tr[M^dag M] - (sigma_1 + sigma_2)^2 / 4.

    This is never larger than `pauli_max_loss`, and is strictly smaller whenever
    two logical components appear at the same order with a relative phase that
    is not 0 or pi.
    """
    fro2 = float(np.real(np.trace(M.conj().T @ M)))
    s = np.linalg.svd(M, compute_uv=False)
    return fro2 / 2 - (s.sum()) ** 2 / 4


def optimal_loss(matrices: dict[int, SectorMatrix], polar: bool = False) -> float:
    """1 - F for the optimal theta-independent sector recovery.

    `matrices` comes from `sector_matrices`, which evaluates the sector matrix
    at a *finite* theta.  The recovery must be theta-independent, so the polar
    unitary of that finite-theta matrix is not available to the decoder; the
    default here is therefore the Pauli-max loss, which is the correct answer
    whenever the leading matrix is proportional to a single logical Pauli.

    For the general optimum over theta-independent unitaries use
    `gamma_general_axis`, which fixes the recovery from the *leading* matrix
    and then expands the loss as a polynomial.  `polar=True` here is only
    meaningful as a diagnostic: it uses the finite-theta polar unitary, which
    no physical decoder can implement.
    """
    fn = polar_loss if polar else pauli_max_loss
    return float(sum(fn(sm.matrix) for sm in matrices.values()))


def _pauli_mul_phase(a: Pauli, b: Pauli) -> tuple[Pauli, complex]:
    """Product of two Paulis with the phase: a b = phase * (a xor b)."""
    x1, z1 = a
    x2, z2 = b
    eps = 0
    n = max(x1.bit_length(), z1.bit_length(), x2.bit_length(), z2.bit_length())
    for i in range(n):
        ax, az = (x1 >> i) & 1, (z1 >> i) & 1
        bx, bz = (x2 >> i) & 1, (z2 >> i) & 1
        if ax and az:            # a = Y
            if bx and bz:
                eps += 0
            elif bx:
                eps += 3         # YX = -iZ
            elif bz:
                eps += 1         # YZ = iX
        elif ax:                 # a = X
            if bx and bz:
                eps += 1         # XY = iZ
            elif bz:
                eps += 3         # XZ = -iY
        elif az:                 # a = Z
            if bx and bz:
                eps += 3         # ZY = -iX
            elif bx:
                eps += 1         # ZX = iY
    return (x1 ^ x2, z1 ^ z2), 1j ** (eps % 4)


def _series_mul(a: list[float], b: list[float], n: int) -> list[float]:
    """Product of two power series, truncated to n coefficients."""
    out = [0.0] * n
    for i, ai in enumerate(a):
        if ai == 0.0:
            continue
        for j, bj in enumerate(b):
            if i + j >= n:
                break
            out[i + j] += ai * bj
    return out


def _sin_cos_series(w: int, m: int, n_ord: int) -> list[float]:
    """Coefficients of theta^k in sin(theta/2)^w cos(theta/2)^m, k < n_ord.

    The cos factor matters: it supplies the O(theta^2) correction to the
    weight-w amplitude, and without it the per-sector losses do not cancel at
    low order (the trivial sector's loss is negative and is cancelled by the
    others).
    """
    import math

    sin_s = [0.0] * n_ord
    cos_s = [0.0] * n_ord
    for k in range(n_ord):
        if k % 2 == 0:
            j = k // 2
            cos_s[k] = (-1) ** j / (2 ** k * math.factorial(2 * j))
        else:
            j = (k - 1) // 2
            sin_s[k] = (-1) ** j / (2 ** k * math.factorial(2 * j + 1))
    out = [0.0] * n_ord
    out[0] = 1.0
    for _ in range(w):
        out = _series_mul(out, sin_s, n_ord)
    for _ in range(m):
        out = _series_mul(out, cos_s, n_ord)
    return out


def sector_polynomials(code: StabiliserCode, axes: np.ndarray,
                       max_weight: int | None = None
                       ) -> dict[int, list[np.ndarray]]:
    """Sector matrices as polynomials in theta.

    Returns, for each syndrome, a list `M[k]` of 2x2 matrices such that

        M_s(theta) = sum_k theta^k M[k] + O(theta^{max_weight+1}).

    The branch amplitude of a candidate E of Pauli weight w is
    (-i)^w sin(theta/2)^w cos(theta/2)^{n-w} prod_j n_{j,P_j}, expanded as a
    power series in theta.  The cos factor is kept because it supplies the
    O(theta^2) correction to the weight-w amplitude; dropping it breaks the
    cancellation between sectors at low order.

    The reference E_s is the minimum-weight candidate in the sector, with ties
    broken by the Pauli integer, exactly as in `sector_matrices`.
    """
    n = code.n
    if max_weight is None:
        max_weight = n if n <= 10 else 6
    n_ord = max_weight + 1
    nmap = NormaliserMap(code)

    # Amplitude series per weight, shared by every candidate of that weight.
    amp_series = {w: _sin_cos_series(w, n - w, n_ord) for w in range(max_weight + 1)}

    # Candidates: every Pauli whose support is covered by nonzero axis
    # components.  The *reference* for each sector is the minimum-weight
    # candidate over all Pauli types, not just the axis-supported ones: the
    # decoder's correction is a minimum-weight Pauli, and for a generic axis
    # that can be a type the noise does not produce directly.  Using an
    # axis-supported reference instead changes the sector matrices and gives
    # the wrong coefficient.
    by_syn: dict[int, list[tuple[Pauli, complex, int]]] = {}
    all_by_syn: dict[int, list[Pauli]] = {}
    for w in range(0, max_weight + 1):
        for support in itertools.combinations(range(n), w):
            choices = []
            ok = True
            for j in support:
                allowed = [t for t in (1, 2, 3)
                           if abs(_pauli_component(axes[j], t)) > 1e-15]
                if not allowed:
                    ok = False
                    break
                choices.append((j, allowed))
            if not ok:
                continue
            for combo in itertools.product(*[c[1] for c in choices]):
                x = z = 0
                direction = (-1j) ** w
                for (j, _), t in zip(choices, combo):
                    if t in (1, 2):
                        x |= 1 << j
                    if t in (2, 3):
                        z |= 1 << j
                    direction *= _pauli_component(axes[j], t)
                by_syn.setdefault(_syndrome_int(code, (x, z)), []).append(
                    ((x, z), direction, w))
        # All Pauli types at this weight, for the reference search.
        for support in itertools.combinations(range(n), w):
            for combo in itertools.product((1, 2, 3), repeat=w):
                x = z = 0
                for j, t in zip(support, combo):
                    if t in (1, 2):
                        x |= 1 << j
                    if t in (2, 3):
                        z |= 1 << j
                all_by_syn.setdefault(_syndrome_int(code, (x, z)), []).append((x, z))

    out: dict[int, list[np.ndarray]] = {}
    for s, entries in by_syn.items():
        # The reference is the minimum-weight Pauli of *any* type with this
        # syndrome, with ties broken by the Pauli integer.  Terms whose
        # `ref * E` is not in the normaliser are dropped.
        #
        # This is the decoder's correction: for a generic axis the noise
        # produces Y components, so the minimum-weight correction can be a
        # type the same-axis enumeration never generates.  Restricting the
        # reference to same-axis Paulis gives the wrong ORDER: the dense
        # decoder with same-axis corrections has 1-F ~ theta^2 for the 5-qubit
        # code at tilt 0.3, while the any-type decoder has 1-F ~ theta^4
        # (verified: 0.774388/th^4 at theta=0.01, 0.774211/th^4 at theta=0.02).
        cands = all_by_syn.get(s, [])
        if not cands:
            continue
        ref = min(cands, key=lambda p: (weight(p), p))
        poly = [np.zeros((2, 2), dtype=complex) for _ in range(n_ord)]
        for p, direction, w in entries:
            r, phase = _pauli_mul_phase(ref, p)
            if not code.in_normaliser(r):
                continue
            phi = nmap.phi(r)
            for k, c in enumerate(amp_series[w]):
                if c:
                    poly[k] += direction * phase * c * phi
        if any(np.linalg.norm(M) > 1e-14 for M in poly):
            out[s] = poly
    return out


def _correction(code: StabiliserCode, syndrome: int,
                entries: list[tuple[Pauli, complex, int]]) -> Pauli | None:
    """A normaliser element with the given syndrome, of minimum weight.

    The decoder's correction C_s must satisfy C_s E in the normaliser for every
    error E in the sector, which holds iff C_s itself is in the normaliser.
    Among the candidates we take the minimum-weight one that is in the
    normaliser, with ties broken by the Pauli integer.
    """
    best: Pauli | None = None
    best_key: tuple[int, int] | None = None
    for p, _, _ in entries:
        if not code.in_normaliser(p):
            continue
        key = (weight(p), p)
        if best_key is None or key < best_key:
            best, best_key = p, key
    return best


def _polar_unitary(M: np.ndarray) -> np.ndarray:
    """The unitary factor of the polar decomposition of M (M = U P, P >= 0)."""
    U, _, Vh = np.linalg.svd(M)
    return U @ Vh


def sector_loss_polynomial(poly: list[np.ndarray], polar: bool = True
                           ) -> list[float]:
    """Loss polynomial for one sector, with a theta-independent recovery.

    The recovery W_s is fixed by the *leading* matrix M_s^(q0), where q0 is the
    lowest order at which M_s is nonzero:

    - `polar=True`: W_s is the adjoint of the polar unitary of M_s^(q0).  This
      is the general optimum over theta-independent logical unitaries.
    - `polar=False`: W_s is the logical Pauli that maximises |Tr(W M_s^(q0))|.

    The loss is then

        1 - F_s = Tr(M_s^dag M_s)/2 - |Tr(W_s M_s)|^2/4,

    expanded as a polynomial in theta.  Returns the coefficients, index = order.
    """
    q0 = next((k for k, M in enumerate(poly) if np.linalg.norm(M) > 1e-14), None)
    if q0 is None:
        return [0.0] * len(poly)

    M0 = poly[q0]
    if polar:
        W = _polar_unitary(M0).conj().T
    else:
        a, b, c, d = _coeffs(M0)
        best = max(range(4), key=lambda i: abs((a, b, c, d)[i]))
        W = (np.eye(2), np.array([[0, 1], [1, 0]]),
             np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))[best].astype(complex)

    n_ord = len(poly)
    out = [0.0] * n_ord
    # Tr(M^dag M)/2.
    for k in range(n_ord):
        for l in range(n_ord):
            if k + l < n_ord:
                out[k + l] += float(np.real(np.trace(poly[k].conj().T @ poly[l]))) / 2
    # -|Tr(W M)|^2/4.
    tr = [complex(np.trace(W @ M)) for M in poly]
    for k in range(n_ord):
        for l in range(n_ord):
            if k + l < n_ord:
                out[k + l] -= float(np.real(tr[k].conjugate() * tr[l])) / 4
    return out


def gamma_general_axis(code: StabiliserCode, axes: np.ndarray,
                       max_weight: int | None = None, polar: bool = True
                       ) -> tuple[float, int]:
    """Leading coefficient gamma and its order q for general per-qubit axes.

    `axes` is an (n, 3) array of unit vectors.  The loss is summed over sectors
    as a polynomial in theta; the lowest nonvanishing order q and its
    coefficient gamma are returned.

    `max_weight` must be at least the expected order q, otherwise the leading
    coefficient is truncated away.  The default is the code's axial distance
    plus one, which is the order for a single axis.
    """
    if max_weight is None:
        d = code.axial_distance("X", cap=code.n if code.n <= 30 else 9)
        max_weight = (d + 1) if d else code.n
    polys = sector_polynomials(code, axes, max_weight)
    total = [0.0] * (max(len(p) for p in polys.values()) if polys else 1)
    for poly in polys.values():
        loss = sector_loss_polynomial(poly, polar)
        for k, v in enumerate(loss):
            total[k] += v
    # Relative threshold: the order-0 coefficient is exactly 0 in exact
    # arithmetic but carries round-off of order 1e-16.
    scale = max(abs(v) for v in total) if total else 0.0
    if scale == 0.0:
        return 0.0, 0
    q = next((k for k, v in enumerate(total) if abs(v) > 1e-10 * scale), None)
    if q is None:
        return 0.0, 0
    return float(total[q]), q


def trace_preservation(matrices: dict[int, SectorMatrix]) -> float:
    """|| sum_s M_s^dag M_s - I ||_F, which must vanish."""
    acc = np.zeros((2, 2), dtype=complex)
    for sm in matrices.values():
        acc += sm.matrix.conj().T @ sm.matrix
    return float(np.linalg.norm(acc - np.eye(2)))
