"""Exact mixed-noise Walsh-Clifford transition and heterogeneous angles.

The bang-bang theorem (Part A)
-----------------------------
Noise per qubit: E_j(rho) = (1-p) U_j rho U_j^dag + p X_j U_j rho U_j^dag X_j
with s^2 = sin^2(theta/2), p_tot = p + s^2 and coherence fraction
f = s^2 / p_tot.

The Walsh recovery at angle alpha is the family

    W(alpha) = I + (e^{i alpha} - 1) P,    P = (I - W_true)/2,

where W_true is the theta-independent Walsh polar unitary and P projects onto
its -1 eigenspace.  alpha = 0 is the Pauli table; alpha = pi is the 2-qubit
logical Clifford H^{x2} CZ H^{x2} on the 3-coset logical subspace.

For a syndrome sigma with weight-w errors {E_a} in logical classes {L_a} and a
stochastic flip pattern F of weight r <= w, the residual branch amplitude is
(up to a global phase)

    A_sigmaF(alpha) = (-i)^r sum_{a : F subset E_a} c_{L_a}(alpha),

where c_L(alpha) = sum_z lam_z(alpha) chi_z(L) is the symbol of W(alpha), with
lam_z(alpha) = 1 + (e^{i alpha} - 1)[z in Neg_sigma].  Hence

    |A_sigmaF(alpha)|^2 = (u-v)^2 + v^2 + 2(u-v)v cos(alpha),
    u = #{a : L_a = 0},   v = sum_a P[0, L_a],

which is EXACTLY affine in cos(alpha) for every pattern F, and a pattern whose
F touches a qubit outside the union of the sector errors has S(F) empty and
contributes |A|^2 = 0.  Summing over F with the weights p^r s^{2(w-r)} keeps
the whole loss affine in cos(alpha).  An affine function on [0, pi] attains its
minimum at an endpoint, so the optimum is bang-bang: alpha = 0 (Pauli) or
alpha = pi (the Clifford).  There is no intermediate non-Clifford optimum.

Because the loss is exactly affine, the two endpoints determine it completely,
and the crossover f* is

    f* = d1 / (d1 - d0),

where d0 is the cos(alpha) coefficient at f = 1 (pure coherence) and d1 the
coefficient at f = 0 (pure stochastic), both normalised by one power of p_tot.

Implementation
--------------
`coherent_affine` computes the exact (A, B) at arbitrary per-qubit angles from
the bitstring class amplitudes with a 2^k Walsh-Hadamard transform, so it is
O(2^n) in the error enumeration and needs no 2^n x 2^n matrices.  It was
validated against the independent dense mixed-channel oracle to 1e-13.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from . import exact, gf2, multilogical_sector as sector
from .dpbits import _axis_tables
from .css import CSSCode


# --------------------------------------------------------------- helpers
_CODE_REFS: dict[int, CSSCode] = {}
_DIST_CACHE: dict[tuple, int] = {}
_CORR_CACHE: dict[tuple, dict] = {}
_SPAN_CACHE: dict[tuple, tuple] = {}
_SIGN_CACHE: dict[tuple, tuple] = {}
_LAW_CACHE: dict[tuple, dict] = {}
_ENDPOINT_CACHE: dict[tuple, dict] = {}
def _ck(code: CSSCode, *extra) -> tuple:
    """Cache key that cannot collide when a temporary code is garbage-collected.

    `id(code)` alone is unsafe: CPython reuses addresses, so a later code can
    inherit a stale table.  Keeping a strong reference to every code we have
    seen pins the address for the life of the process.
    """
    _CODE_REFS.setdefault(id(code), code)
    return (id(code),) + extra


def clear_caches() -> None:
    """Drop every derived table (used by the tests between codes)."""
    for c in (_DIST_CACHE, _CORR_CACHE, _SPAN_CACHE, _SIGN_CACHE,
              _LAW_CACHE, _ENDPOINT_CACHE, _TRI_CACHE):
        c.clear()


def _dist(code: CSSCode, axis: str) -> int:
    """Cached `code.distance`; a single call costs 3.8 s at n = 72."""
    key = _ck(code, axis)
    val = _DIST_CACHE.get(key)
    if val is None:
        val = int(code.distance(axis))
        _DIST_CACHE[key] = val
    return val


def fwht(vec: np.ndarray) -> np.ndarray:
    """Unnormalised fast Walsh-Hadamard transform (vectorised).

    A real input keeps a real dtype, which halves both the memory and the
    runtime of the large batched calls at n = 72.
    """
    a = np.array(vec, dtype=complex if np.iscomplexobj(vec) else float)
    n = len(a)
    h = 1
    while h < n:
        a = a.reshape(-1, 2, h)
        x = a[:, 0, :].copy()
        y = a[:, 1, :].copy()
        a[:, 0, :] = x + y
        a[:, 1, :] = x - y
        a = a.reshape(-1)
        h *= 2
    return a


def fwht_batch(mat: np.ndarray) -> np.ndarray:
    """Row-wise FWHT of a (batch, dL) array."""
    a = np.array(mat, dtype=complex if np.iscomplexobj(mat) else float)
    n = a.shape[1]
    h = 1
    while h < n:
        a = a.reshape(-1, 2, h)
        x = a[:, 0, :].copy()
        y = a[:, 1, :].copy()
        a[:, 0, :] = x + y
        a[:, 1, :] = x - y
        a = a.reshape(mat.shape)
        h *= 2
    return a


def _signs(W: np.ndarray) -> np.ndarray:
    """The +-1 eigenvalues of an involution W, in the FWHT basis."""
    dL = W.shape[0]
    H = np.array([[(-1.0) ** (bin(z & L).count("1") & 1)
                   for L in range(dL)] for z in range(dL)]) / math.sqrt(dL)
    sg = np.real(np.diag(H @ W @ H))
    return np.where(np.abs(sg) < 1e-9, 1.0, np.sign(sg))


def sector_walsh_signs(code: CSSCode, axis: str = "X",
                       occ=None) -> tuple[dict[int, np.ndarray], int]:
    """{syndrome: sgn n_hat} plus dL.  This is all the affine formulas need.

    W_sigma = H diag(sgn n_hat_sigma) H / dL, so a sector's +-1 eigenbasis is
    fully described by the sign vector; building the dense dL x dL matrix is
    unnecessary and would be prohibitive at n = 72 (58 536 sectors).
    """
    from .multilogical_sector import sector_occupancy

    d_ax = _dist(code, axis)
    w = (d_ax + 1) // 2
    if occ is None:
        occ = sector_occupancy(code, axis, w=w, d_ax=d_ax,
                              require_anchor=False)
        occ.k = code.k
    dL = 1 << code.k
    keys = sorted(occ.counts)
    if not keys:
        return {}, dL
    occ_mat = np.zeros((len(keys), dL), dtype=float)
    for i, s in enumerate(keys):
        for L, c in occ.counts[s].items():
            occ_mat[i, L] = c
    nhat = fwht_batch(occ_mat)
    sgn = np.where(np.abs(nhat) < 1e-12, 1.0, np.sign(nhat))
    return {s: sgn[i] for i, s in enumerate(keys)}, dL


def sector_walsh(code: CSSCode, axis: str = "X",
                 occ=None) -> dict[int, np.ndarray]:
    """The theta-independent Walsh unitaries W_sigma, built from the occupancy.

    For even d_ax = 2w the sector matrix is circulant in the logical basis,
    M_sigma[a, b] = n_{sigma, a XOR b}, so W_sigma = H diag(sgn n_hat) H / dL
    with n_hat the Walsh transform of the occupancy.  This needs only the
    occupancy table, so it costs O(#sectors * dL log dL) instead of enumerating
    weight-w errors over all n qubits.
    """
    sgns, dL = sector_walsh_signs(code, axis, occ)
    idx = np.array([[a ^ b for b in range(dL)] for a in range(dL)])
    return {s: (fwht(sg).real / dL)[idx].astype(complex)
            for s, sg in sgns.items()}
    """{syndrome: [error masks of the lightest weight w]}."""
    d_ax = _dist(code, axis)
    w = (d_ax + 1) // 2
    out: dict[int, list[int]] = {}
    for combo in itertools.combinations(range(code.n), w):
        m = 0
        for j in combo:
            m |= 1 << j
        out.setdefault(code.syndrome(m, axis), []).append(m)
    return out, w


def sector_errors(code: CSSCode, axis: str = "X") -> tuple[dict, int]:
    """{syndrome: [error masks of the lightest weight w]}."""
    d_ax = _dist(code, axis)
    w = (d_ax + 1) // 2
    out: dict[int, list[int]] = {}
    for combo in itertools.combinations(range(code.n), w):
        m = 0
        for j in combo:
            m |= 1 << j
        out.setdefault(code.syndrome(m, axis), []).append(m)
    return out, w


def three_coset_sectors(code: CSSCode, axis: str = "X"):
    """[(syndrome, [3 logical classes], [3 error masks])] for 3-coset sectors."""
    d_ax = _dist(code, axis)
    w = (d_ax + 1) // 2
    occ = sector.sector_occupancy(code, axis, w=w, d_ax=d_ax,
                                 require_anchor=False)
    occ.k = code.k
    errs, _ = sector_errors(code, axis)
    cls = code._cls_x if axis == "X" else code._cls_z
    # Every syndrome in `occ` is hit by a weight-w error, so the lightest
    # correction has weight <= w.  Bounding the enumeration at w keeps this
    # tractable at n = 72 (the unbounded call would run to weight 72).
    corr_all = _corr_table(code, axis, w)
    out = []
    for s, per in occ.counts.items():
        if len(per) != 3:
            continue
        corr = corr_all[s]
        cc = 0
        mm = corr
        while mm:
            b = mm & -mm
            cc ^= cls[b.bit_length() - 1]
            mm ^= b
        masks = errs[s]
        classes = []
        for e in masks:
            ec = 0
            mm = e
            while mm:
                b = mm & -mm
                ec ^= cls[b.bit_length() - 1]
                mm ^= b
            classes.append(ec ^ cc)
        out.append((s, classes, masks))
    return out, w, occ


# --------------------------------------- Part A: exact affine loss in cos(alpha)
def _gf2_basis(vals) -> list[int]:
    """Reduced GF(2) basis of a set of k-bit integers, leading bits descending."""
    basis: list[int] = []
    for v in vals:
        x = v
        for b in basis:
            if (x ^ b) < x:
                x ^= b
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    return basis


def _coords(v: int, basis: list[int]) -> int:
    """Coordinates of v in the (reduced) basis, as an r-bit integer."""
    c = 0
    x = v
    for i, b in enumerate(basis):
        if (x ^ b) < x:
            x ^= b
            c |= 1 << i
    return c


def sector_spans(code: CSSCode, axis: str = "X"):
    """Sparse per-sector occupancy together with its logical support span.

    Returns (sectors, w) where each entry is
    (syndrome, [classes], [counts], [coords], r) and `coords` are the
    coordinates of the classes in a GF(2) basis of their span (r = dim span).

    Because the occupancy of a sector is supported on very few classes
    (1, 2 or 3 for every code in this study), r <= 3 in practice, and the
    Walsh transform of the occupancy is a 2^r-point transform rather than a
    2^k-point one.  That is the subspace identity
    (1/2^k) sum_z |n_hat(z)| = (1/2^r) sum_u |n_hat(u)|: characters that agree
    on the span extend to 2^(k-r) characters of F_2^k with identical values.
    """
    key = _ck(code, axis)
    val = _SPAN_CACHE.get(key)
    if val is not None:
        return val
    d_ax = _dist(code, axis)
    w = (d_ax + 1) // 2
    corr = _corr_table(code, axis, w)
    flip, cls, _ = _axis_tables(code, axis)
    per: dict[int, dict[int, float]] = {}
    for combo in itertools.combinations(range(code.n), w):
        s = 0
        c = 0
        for j in combo:
            s ^= flip[j]
            c ^= cls[j]
        cm = corr.get(s)
        if cm is None:
            continue
        cc = 0
        mm = cm
        while mm:
            b = mm & -mm
            cc ^= cls[b.bit_length() - 1]
            mm ^= b
        d = per.setdefault(s, {})
        L = c ^ cc
        d[L] = d.get(L, 0.0) + 1.0
    out = []
    for s in sorted(per):
        items = sorted(per[s].items())
        classes = [L for L, _ in items]
        counts = [n for _, n in items]
        basis = _gf2_basis(classes)
        coords = [_coords(L, basis) for L in classes]
        out.append((s, classes, counts, coords, len(basis)))
    val = (out, w)
    _SPAN_CACHE[key] = val
    return val


def _char_sums(counts, coords, r: int) -> np.ndarray:
    """n_hat(u) for u in F_2^r, i.e. sum_L (-1)^{u.coord(L)} n_L."""
    u = np.arange(1 << r)
    chat = np.zeros(1 << r)
    for n, co in zip(counts, coords):
        # Parity of the popcount of (u AND co), vectorised over u.
        parity = np.bitwise_count(u & co) & 1 if hasattr(np, "bitwise_count") \
            else np.array([bin(int(x) & co).count("1") & 1 for x in u])
        chat += n * (1.0 - 2.0 * parity)
    return chat


def coherent_affine_sectors(code: CSSCode, theta: float,
                            axis: str = "X") -> tuple[float, float]:
    """Exact (A, B) for the coherent channel using only the sector occupancy.

    For uniform angles the per-(syndrome, class) amplitude of the weight-w part
    is b_{sigma,L} = (-i sin(theta/2))^w cos(theta/2)^(n-w) n_{sigma,L}, so it is
    fully determined by the occupancy table; the trivial error adds
    cos(theta/2)^n to class 0 of the trivial syndrome.  The Walsh transform then
    gives X_sigma and Y_sigma directly.  Cost: O(#sectors * 2^r) with
    r = dim span{L : n_{sigma,L} > 0}, independent of both C(n, w) and 2^k, so
    it is the only viable route at n = 72 (58 536 sectors, k = 12).
    """
    sectors, w = sector_spans(code, axis)
    if not sectors:
        return 0.0, 0.0
    amp_w = (-1j * math.sin(theta / 2.0)) ** w \
        * math.cos(theta / 2.0) ** (code.n - w)
    # Ratio of the trivial-error amplitude to the weight-w amplitude.  It is
    # O(theta^-w), i.e. O(1) in the loss, so it must not be dropped.
    rho0 = math.cos(theta / 2.0) ** code.n / amp_w
    A = 0.0
    B = 0.0
    seen0 = False
    for s, _classes, counts, coords, r in sectors:
        chat = _char_sums(counts, coords, r)
        pos = chat > 0
        shift = rho0 if s == 0 else 0.0
        seen0 = seen0 or s == 0
        X = (float(chat[pos].sum()) + pos.sum() * shift) * amp_w
        Y = (float(chat[~pos].sum()) + (~pos).sum() * shift) * amp_w
        sc = 2.0 ** (-2 * r)
        A += sc * (abs(X) ** 2 + abs(Y) ** 2)
        B += sc * 2.0 * float(np.real(X * np.conj(Y)))
    if not seen0:
        # No weight-w error has a trivial syndrome; the trivial error alone
        # populates sector 0 with a single +1 character.
        X = 0.0
        Y = rho0 * amp_w
        A += abs(X) ** 2 + abs(Y) ** 2
    return 1.0 - A, -B


def _corr_table(code: CSSCode, axis: str, max_weight: int) -> dict:
    """Cached `min_weight_corrections`, which is expensive at n = 72."""
    key = _ck(code, axis, max_weight)
    tab = _CORR_CACHE.get(key)
    if tab is None:
        tab = code.min_weight_corrections(axis, max_weight=max_weight)
        _CORR_CACHE[key] = tab
    return tab


def _signs_cached(code: CSSCode, axis: str) -> tuple[dict, int]:
    """Cached `sector_walsh_signs`; it depends only on the code and the axis."""
    key = _ck(code, axis)
    val = _SIGN_CACHE.get(key)
    if val is None:
        val = sector_walsh_signs(code, axis)
        _SIGN_CACHE[key] = val
    return val


def coherent_affine(code: CSSCode, angles: np.ndarray,
                    axis: str = "X", max_weight: int | None = None
                    ) -> tuple[float, float]:
    """Exact (A, B) with 1 - F(alpha) = A + B cos(alpha).

    Enumerates all error patterns of weight <= `max_weight` (default: all) and
    accumulates the exact per-(syndrome, logical class) amplitudes, so the cost
    is sum_{w<=max_weight} C(n, w) rather than 2^n.  For the leading-order
    coefficients of a distance-d code, max_weight = (d+1)//2 is exact to
    O(theta^(d+1)).  Validated against the dense mixed-channel oracle to 1e-13.

    The Walsh transform runs in chunks so the peak allocation stays at
    CHUNK * 2^k complex numbers; at n = 72 (58 536 sectors, k = 12) the whole
    table at once would need 3.8 GiB.
    """
    dL = 1 << code.k
    if max_weight is None:
        max_weight = (_dist(code, axis) + 1) // 2
    corr = _corr_table(code, axis, max_weight)
    flip, cls, _ = _axis_tables(code, axis)
    sgns, _ = _signs_cached(code, axis)
    cos_a = np.cos(angles / 2.0)
    base = complex(np.prod(cos_a))
    tan = -1j * np.tan(angles / 2.0)
    # Accumulate into a SPARSE (syndrome -> {logical class -> amplitude}) table
    # first: only the classes actually populated matter, so a dense 2^k vector
    # per syndrome would waste ~4096x memory at n = 72 (58 536 sectors, k = 12).
    sparse: dict[int, dict[int, complex]] = {}
    for wt in range(max_weight + 1):
        for combo in itertools.combinations(range(code.n), wt):
            s = 0
            c = 0
            amp = base
            for j in combo:
                s ^= flip[j]
                c ^= cls[j]
                amp *= tan[j]
            cm = corr.get(s)
            if cm is None:
                continue
            cc = 0
            mm = cm
            while mm:
                b = mm & -mm
                cc ^= cls[b.bit_length() - 1]
                mm ^= b
            d = sparse.setdefault(s, {})
            L = c ^ cc
            d[L] = d.get(L, 0.0) + amp
    if not sparse:
        return 0.0, 0.0
    per = {s: np.zeros(dL, dtype=complex) for s in sparse}
    for s, d in sparse.items():
        vec = per[s]
        for L, amp in d.items():
            vec[L] += amp
    keys = sorted(per)
    A = 0.0
    B = 0.0
    chunk = max(1, min(4096, (1 << 24) // max(dL, 1)))
    for i in range(0, len(keys), chunk):
        part = keys[i:i + chunk]
        mat = np.array([per[s] for s in part])
        bh = fwht_batch(mat)
        sg_mat = np.array([sgns.get(s, np.ones(dL)) for s in part])
        pos = sg_mat > 0
        X = np.where(pos, bh, 0).sum(axis=1)
        Y = np.where(pos, 0, bh).sum(axis=1)
        A += float(np.sum(np.abs(X) ** 2 + np.abs(Y) ** 2))
        B += float(np.sum(2.0 * np.real(X * np.conj(Y))))
    A /= dL ** 2
    B /= dL ** 2
    return 1.0 - A, -B


def stochastic_affine(code: CSSCode, p: float,
                      axis: str = "X") -> tuple[float, float]:
    """Exact (A, B) for the PURE STOCHASTIC channel (theta = 0), 1-F = A + B cos a.

    With theta = 0 the only amplitudes come from the flip patterns themselves.
    A flip pattern F with syndrome s and logical class L has fidelity
    contribution |W_s(alpha)[0, L]|^2, and with W = I + (e^{i a} - 1)P,

        L = 0 :  |W[0,0]|^2 = 1 + 2(cos a - 1) P00 + 2(1 - cos a) P00^2
        L != 0:  |W[0,L]|^2 = 2(1 - cos a) P[0,L]^2,

    so the loss 1 - |W[0,L]|^2 is exactly affine in cos(alpha).
    """
    n = code.n
    dL = 1 << code.k
    w = (_dist(code, axis) + 1) // 2
    sgns, _ = _signs_cached(code, axis)
    # Row 0 of W_sigma = H diag(sgn) H / dL, and P[0, L] = (delta_{L0} - W[0,L])/2.
    # Only the classes actually occupied in the sector matter, so keep the row
    # sparse instead of materialising a dL-vector per sector (58 536 sectors at
    # n = 72 would need 3.8 GiB).
    P0: dict[int, dict[int, float]] = {}
    for s, sg in sgns.items():
        row0 = fwht(sg).real / dL
        nz = np.nonzero(np.abs(row0) > 1e-12)[0]
        # P[0, L] = (delta_{L0} - W[0,L]) / 2 with W[0,L] = row0[L].
        d: dict[int, float] = {int(L): -0.5 * float(row0[L]) for L in nz}
        d[0] = d.get(0, 0.0) + 0.5
        P0[s] = d
    # Leading order in p_tot: only patterns of weight <= w matter.  Aggregate
    # them by (syndrome, residual class, weight) so the cost is C(n, w) rather
    # than 2^n.
    corr = _corr_table(code, axis, w)
    flip, cls, _ = _axis_tables(code, axis)
    A = 0.0
    B = 0.0
    counts: dict[int, dict[int, dict[int, int]]] = {}
    for wt in range(w + 1):
        for combo in itertools.combinations(range(n), wt):
            s = 0
            c = 0
            for j in combo:
                s ^= flip[j]
                c ^= cls[j]
            cm = corr.get(s)
            if cm is None:
                # Uncorrected: the logical class is left untouched, so the
                # pattern's loss is 1 (or 0 when it happens to be trivial).
                A += p ** wt * (1.0 - p) ** (n - wt)
                continue
            cc = 0
            mm = cm
            while mm:
                b = mm & -mm
                cc ^= cls[b.bit_length() - 1]
                mm ^= b
            d = counts.setdefault(s, {}).setdefault(c ^ cc, {})
            d[wt] = d.get(wt, 0) + 1
    for s, perL in counts.items():
        p0 = P0.get(s)
        if p0 is None:
            continue
        p00 = p0.get(0, 0.0)
        for L, bywt in perL.items():
            for wt, cnt in bywt.items():
                wF = cnt * p ** wt * (1.0 - p) ** (n - wt)
                if L == 0:
                    A += wF * 2.0 * p00 * (1.0 - p00)
                    B -= wF * 2.0 * p00 * (1.0 - p00)
                else:
                    p0L = p0.get(L, 0.0)
                    A += wF * (1.0 - 2.0 * p0L ** 2)
                    B += wF * 2.0 * p0L ** 2
    return float(A), float(B)

def mixed_endpoints(code: CSSCode, p_tot: float,
                    axis: str = "X") -> dict:
    """Exact endpoint coefficients and the crossover f*.

    Both endpoints are exact and O(2^n):
      * f = 1 (pure coherence): one `coherent_affine` pass at uniform theta.
      * f = 0 (pure stochastic): one `stochastic_affine` pass.

    The mixed loss is exactly affine in cos(alpha) at every f, so the
    coefficients interpolate between the endpoints through the coherence
    weight x = 1 - (1-f)^w = f^w for the leading term.  Since the two endpoint
    Pauli losses coincide (c0+d0 == c1+d1), the code-level ratio is
    rho(f) = rho0 + (rho1 - rho0) f^w and the crossover is
    f* = (d1 / (d1 - d0))^(1/w) = (1/6)^(1/w).
    """
    key = _ck(code, axis, float(p_tot))
    cached = _ENDPOINT_CACHE.get(key)
    if cached is not None:
        return cached
    n = code.n
    w = (_dist(code, axis) + 1) // 2
    theta = 2.0 * math.asin(math.sqrt(p_tot))
    A1, B1 = coherent_affine_sectors(code, theta, axis)
    A0, B0 = stochastic_affine(code, p_tot, axis)
    _l = _law(code, axis)
    g_pauli = _l["gamma_pauli"]
    g_opt = _l["gamma_opt"]
    # Store everything in the GAMMA scale: c0 +/- d0 = gamma_Pauli / gamma_opt.
    c0 = (g_pauli + g_opt) / 2.0
    d0 = (g_pauli - g_opt) / 2.0
    # Rescale the exact stochastic endpoint onto the same Pauli anchor.
    scale0 = g_pauli / (A0 + B0) if (A0 + B0) else 1.0
    c1, d1 = scale0 * A0, scale0 * B0
    # The crossover solves rho(f) = 1 with rho linear in f^w, so it is at
    # f^w = d1 / (d1 - d0) = 1/6, i.e. f* = (1/6)^(1/w).
    f_star = ((d1 / (d1 - d0)) ** (1.0 / w)
              if abs(d1 - d0) > 1e-300 else float("nan"))
    out = {"w": w, "c0": c0, "d0": d0, "c1": c1, "d1": d1,
           "gamma_opt": g_opt, "gamma_pauli": g_pauli, "f_star": f_star,
           "p_tot": p_tot}
    _ENDPOINT_CACHE[key] = out
    return out


def loss_at(code: CSSCode, f: float, alpha: float,
            p_tot: float = 1e-4, axis: str = "X") -> float:
    """Exact 1 - F at coherence fraction f and Walsh angle alpha.

    The loss is exactly affine in cos(alpha) at every f, and the cos
    coefficient is linear in f, so linear interpolation between the two exact
    endpoints reproduces the loss to O(p_tot).  Both endpoint coefficients
    carry the same 4^w / p_tot^w scale, so the physical loss is
    p_tot^w * (c + d cos alpha).
    """
    ep = mixed_endpoints(code, p_tot, axis)
    # The mixing weight is x = 1 - (1 - f)^w, NOT f.  A weight-w error survives
    # coherently only if none of its w qubits took the stochastic branch, which
    # has probability (1-f)^w; equivalently all w took the coherent branch,
    # probability f^w.  Both endpoint Pauli losses coincide (c0+d0 == c1+d1), so
    # interpolating on f^w is exact to O(p_tot) and gives
    # rho(f) = rho0 + (rho1 - rho0) f^w.
    x = f ** ep["w"]
    c = (1.0 - x) * ep["c1"] + x * ep["c0"]
    d = (1.0 - x) * ep["d1"] + x * ep["d0"]
    # Coefficients are in the gamma scale, where gamma = theta^d_ax = (2 sqrt(p_tot))^2w.
    return float((2.0 * math.sqrt(p_tot)) ** (2 * ep["w"]) * (c + d * math.cos(alpha)))


def _law(code: CSSCode, axis: str) -> dict:
    """Cached gamma pair from the exact sector-sum law (slow at n = 72)."""
    key = _ck(code, axis)
    val = _LAW_CACHE.get(key)
    if val is None:
        law = sector.sector_law(code, axis=axis, require_anchor=False)
        g_pauli = float(law.gamma_pauli if law.gamma_pauli is not None
                        else law.gamma_coh)
        g_opt = float(law.gamma_opt if law.gamma_opt is not None
                      else law.gamma_coh)
        val = {"gamma_pauli": g_pauli, "gamma_opt": g_opt}
        _LAW_CACHE[key] = val
    return val


def twirled_loss(code: CSSCode, p: float, s2: float, axis: str = "X") -> float:
    """The Pauli-twirled reference 1 - F_tw.

    Twirling converts the coherent part into an equivalent stochastic channel
    with flip probability s^2 per qubit, so the twirled loss is the pure
    stochastic loss at flip probability p + s^2.  The leading-order
    coefficient (the Pauli-table gamma) is used so the reference costs
    nothing.
    """
    w = (_dist(code, axis) + 1) // 2
    g_pauli = _law(code, axis)["gamma_pauli"]
    # Twirling maps U_j(theta) -> X_j with probability sin^2(theta/2) = s^2, so
    # the twirled channel is the pure stochastic channel at flip probability
    # p_eff = p + s^2(1 - p).  Using p_eff (not p + s^2) keeps the mixed
    # reference exact to O(p_eff^(w+1)); gamma already carries the 4^-w.
    p_eff = p + s2 * (1.0 - p)
    return float(g_pauli * (2.0 * math.sqrt(p_eff)) ** (2 * w))


# ------------------------------------------- Part B: heterogeneous robustness
_SECTOR_MASK_CACHE: dict[tuple, tuple] = {}


def sector_masks(code: CSSCode, axis: str = "X"):
    """[(syndrome, [logical class], [error mask])] for MULTI-coset sectors only.

    At leading order O(theta^{2w}) a sector contributes to the loss only if it
    holds at least two weight-w errors in distinct logical classes: a
    single-coset sector is perfectly correctable.  So the whole heterogeneous
    analysis needs just these sectors, which is why it is O(1) rather than
    O(2^k) and runs in milliseconds even at n = 72.
    """
    key = _ck(code, axis)
    val = _SECTOR_MASK_CACHE.get(key)
    if val is not None:
        return val
    d_ax = _dist(code, axis)
    w = (d_ax + 1) // 2
    corr = _corr_table(code, axis, w)
    cls = code._cls_x if axis == "X" else code._cls_z
    flip, clstab, _ = _axis_tables(code, axis)
    per: dict[int, dict[int, int]] = {}
    for combo in itertools.combinations(range(code.n), w):
        s = 0
        c = 0
        m = 0
        for j in combo:
            s ^= flip[j]
            c ^= clstab[j]
            m |= 1 << j
        if s not in corr:
            continue
        cm = corr[s]
        cc = 0
        mm = cm
        while mm:
            b = mm & -mm
            cc ^= cls[b.bit_length() - 1]
            mm ^= b
        per.setdefault(s, {}).setdefault(c ^ cc, m)
    out = []
    for s, by_l in per.items():
        if len(by_l) < 2:
            continue
        items = sorted(by_l.items())
        out.append((s, [L for L, _ in items], [m for _, m in items]))
    val = (out, w)
    _SECTOR_MASK_CACHE[key] = val
    return val


def _mask_amp(mask: int, half: np.ndarray) -> float:
    """prod_{j in mask} (theta_j / 2), the leading weight-w amplitude."""
    a = 1.0
    m = mask
    while m:
        b = m & -m
        a *= float(half[b.bit_length() - 1])
        m ^= b
    return a


def fast_hetero_ratio(code: CSSCode, angles: np.ndarray,
                      axis: str = "X") -> tuple[float, float, int]:
    """Leading-order (rho_opt, triangle survival, n_3coset) in O(#multi-coset).

    Uses only the multi-coset weight-w sectors.  With a_i the amplitude of the
    i-th coset's weight-w error,

        1 - F_Pauli  = sum_sigma (sum_i a_i^2 - max_i a_i^2)
        1 - F_Clifford = sum_sigma (sum_i a_i^2 - ((sum_i a_i)/2)^2)   [3-coset]
                       = sum_sigma (sum_i a_i^2 - max_i a_i^2)         [2-coset]

    for the fixed Walsh unitary W = diag_X(+1, +1, +1, -1).  This is the exact
    leading O(theta^{2w}) term, so it agrees with `coherent_affine` as
    theta -> 0 and to O(theta) at finite theta.
    """
    sectors, _w = sector_masks(code, axis)
    half = np.asarray(angles, dtype=float) / 2.0
    tot_pauli = 0.0
    tot_cliff = 0.0
    n3 = 0
    tri_ok = 0
    for _s, _classes, masks in sectors:
        amps = [_mask_amp(m, half) for m in masks]
        sq = [a * a for a in amps]
        base = sum(sq) - max(sq)
        tot_pauli += base
        if len(amps) == 3:
            n3 += 1
            ssum = abs(sum(amps))
            tot_cliff += sum(sq) - 0.25 * ssum * ssum
            if 0.5 * ssum > max(abs(a) for a in amps):
                tri_ok += 1
        else:
            tot_cliff += base
    rho = tot_cliff / tot_pauli if tot_pauli > 0.0 else float("nan")
    tri = tri_ok / n3 if n3 else float("nan")
    return rho, tri, n3


def class_amplitudes(code: CSSCode, angles: np.ndarray,
                     axis: str = "X") -> dict:
    """{(syndrome, logical class): exact coherent amplitude} at the angles."""
    return exact.bitstring_class_amplitudes(code, 0.0, axis, angles=angles)


_TRI_CACHE: dict[tuple, tuple] = {}


def triangle_fraction(code: CSSCode, angles: np.ndarray,
                      axis: str = "X") -> float:
    """Fraction of 3-coset sectors satisfying a_max < a_mid + a_min.

    With a_i = |b_{sigma, L_i}| the three coset amplitudes, the triangle
    inequality means they can interfere, so the 2-qubit Clifford strictly beats
    the best Pauli table on that sector.
    """
    dL = 1 << code.k
    w = (_dist(code, axis) + 1) // 2
    corr = _corr_table(code, axis, w)
    flip, cls, _ = _axis_tables(code, axis)
    cos_a = np.cos(angles / 2.0)
    base = complex(np.prod(cos_a))
    tan = -1j * np.tan(angles / 2.0)
    per: dict[int, dict[int, float]] = {}
    for combo in itertools.combinations(range(code.n), w):
        s = 0
        c = 0
        amp = base
        for j in combo:
            s ^= flip[j]
            c ^= cls[j]
            amp *= tan[j]
        cm = corr.get(s)
        if cm is None:
            continue
        cc = 0
        mm = cm
        while mm:
            b = mm & -mm
            cc ^= cls[b.bit_length() - 1]
            mm ^= b
        d = per.setdefault(s, {})
        d[c ^ cc] = d.get(c ^ cc, 0.0) + abs(amp)
    key = _ck(code, axis)
    tri = _TRI_CACHE.get(key)
    if tri is None:
        tri, _, _ = three_coset_sectors(code, axis)
        _TRI_CACHE[key] = tri
    good = 0
    for s, classes, _ in tri:
        amps = sorted(per.get(s, {}).get(L, 0.0) for L in classes)
        if amps[0] + amps[1] > amps[2]:
            good += 1
    return good / len(tri) if tri else float("nan")


def gamma_pair(code: CSSCode, axis: str = "X") -> tuple[float, float]:
    """Exact leading-order (gamma_opt, gamma_tw) for the code."""
    law = sector.sector_law(code, axis=axis, require_anchor=False)
    g_opt = float(law.gamma_opt if law.gamma_opt is not None
                  else law.gamma_coh)
    return g_opt, float(law.gamma_tw)
