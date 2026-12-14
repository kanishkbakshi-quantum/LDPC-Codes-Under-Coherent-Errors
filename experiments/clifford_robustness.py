"""Mixed-noise bang-bang Clifford transition and heterogeneous
angle robustness on qLDPC codes.

Part A: exact mixed coherent + stochastic transition
Part B: heterogeneous-angle (triangle-inequality) robustness

Writes a CSV under data/..  Every formula is validated
against the independent dense mixed-channel oracle before it is used on a
large code.
"""
from __future__ import annotations

import csv
import itertools
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from csl import qldpc_codes, exact, walsh  # noqa: E402

OUT = ROOT / "data" / "clifford_robustness.csv"
SEED = 20261208
P_TOT = 1e-4

ROWS: list[dict] = []


def emit(**kw) -> None:
    ROWS.append(kw)


def check(label: str, got: float, want: float, tol: float) -> None:
    err = abs(got - want) / max(abs(want), 1e-300)
    ok = err <= tol
    print(f"  {'OK  ' if ok else 'FAIL'} {label}: got {got:.12g} "
          f"want {want:.12g} (rel err {err:.2e}, tol {tol:.0e})")
    if not ok:
        raise AssertionError(f"{label}: {got} != {want} (rel {err:.3e})")


# ---------------------------------------------------------------- dense oracle
def dense_mixed_alpha(code, p: float, theta: float, alpha: float,
                      axis: str = "X", cache: dict | None = None) -> float:
    """Exact 1 - F of the mixed channel with the Walsh(alpha) recovery.

    Everything except the alpha-dependence is alpha-independent, so `cache`
    keeps the isometry, the rotated isometry and the per-sector traces between
    calls; only the final sum over sectors has to be redone per alpha.
    """
    from scipy.linalg import expm

    n = code.n
    dim = 1 << n
    if cache is None:
        cache = {}
    if "V" not in cache:
        cache["V"] = exact.encoding_isometry(code, axis)
        cache["dL"] = cache["V"].shape[1]
        cache["U"] = expm(-1j * exact.generator(np.full(n, theta), n, axis))
        cache["UV"] = cache["U"] @ cache["V"]
        cache["corr"] = code.min_weight_corrections(axis)
        cache["bases"] = exact.sector_bases(code, axis)
        cache["ws"] = exact.dense_walsh_ws(code, axis)
        cache["syn"] = np.array([code.syndrome(m, axis) for m in range(dim)])
        cache["Xm"] = [exact.pauli_matrix(m, n, axis) for m in range(dim)]
        cache["wts"] = np.array(
            [p ** bin(m).count("1") * (1 - p) ** (n - bin(m).count("1"))
             for m in range(dim)])
        # Trace arguments that do not depend on alpha, per (sector, F).
        V, UV, corr, bases = cache["V"], cache["UV"], cache["corr"], \
            cache["bases"]
        Xm, syn, wts = cache["Xm"], cache["syn"], cache["wts"]
        triples = []
        for s, B in bases.items():
            if s not in corr:
                continue
            E = Xm[corr[s]]
            for F in range(dim):
                if wts[F] == 0:
                    continue
                t = s ^ int(syn[F])
                if t not in bases:
                    continue
                Bt = bases[t]
                inner = E @ Xm[F] @ Bt @ (Bt.conj().T @ UV)
                triples.append((s, wts[F], V.conj().T @ inner))
        cache["triples"] = triples
    dL = cache["dL"]
    Pm = {s: (np.eye(dL) - W) / 2.0 for s, W in cache["ws"].items()}
    Wm = {s: np.eye(dL) + (np.exp(1j * alpha) - 1.0) * Pm[s]
          for s in cache["ws"]}
    tot = 0.0
    for s, wF, G in cache["triples"]:
        W = Wm.get(s)
        if W is None:
            W = np.eye(dL, dtype=complex)
        tot += wF * abs(np.trace(W.conj().T @ G)) ** 2
    return float(1.0 - tot / dL ** 2)


# =====================================================================
# Part A.1: validate the exact affine formula against the dense oracle
# =====================================================================
def part_a_validate() -> None:
    print("=== Part A.1: dense validation of the affine-in-cos(alpha) law ===")
    code = qldpc_codes.css_8_4_2()
    code.validate()
    p_tot = 1e-4
    fs = [0.0, 0.1, 1.0 / 6.0, 0.2, 0.5, 0.8, 1.0]
    alphas = [0.0, math.pi / 3.0, math.pi / 2.0, 2.0 * math.pi / 3.0, math.pi]
    walsh._ENDPOINT_CACHE.clear()
    ep = walsh.mixed_endpoints(code, p_tot)
    print(f"  exact f* = {ep['f_star']:.10f} (1/6 = {1.0 / 6.0:.10f})")
    check("842 f* = 1/6", ep["f_star"], 1.0 / 6.0, 1e-4)
    emit(experiment="clifford_robustness", part="A", code="842", quantity="f_star",
         value=f"{ep['f_star']:.12f}")
    emit(experiment="clifford_robustness", part="A", code="842", quantity="f_star_exact",
         value=f"{1.0 / 6.0:.12f}")

    worst = 0.0
    worst_lin = 0.0
    for f in fs:
        s2 = f * p_tot
        p = (1.0 - f) * p_tot
        theta = 2.0 * math.asin(math.sqrt(s2))
        # (i) the model must be exactly affine in cos(alpha): fit and check.
        got = [walsh.loss_at(code, f, a, p_tot) for a in alphas]
        Amat = np.array([[1.0, math.cos(a)] for a in alphas])
        coef, *_ = np.linalg.lstsq(Amat, np.array(got), rcond=None)
        worst_lin = max(worst_lin, float(np.max(np.abs(Amat @ coef
                                                      - np.array(got)))))
        # (ii) the dense oracle must agree to the O(p_tot) tail.
        cache: dict = {}
        for a in alphas:
            dense = dense_mixed_alpha(code, p, theta, a, cache=cache)
            model = walsh.loss_at(code, f, a, p_tot)
            rel = abs(model - dense) / max(dense, 1e-300)
            worst = max(worst, rel)
            emit(experiment="clifford_robustness", part="A", code="842",
                 quantity=f"dense_f{f:.4f}_alpha{a:.4f}", value=f"{dense:.12e}")
            emit(experiment="clifford_robustness", part="A", code="842",
                 quantity=f"model_f{f:.4f}_alpha{a:.4f}", value=f"{model:.12e}")
    print(f"  max |affine residual| over cos(alpha) = {worst_lin:.3e}")
    assert worst_lin < 1e-18, f"model is not affine in cos(alpha): {worst_lin}"
    print(f"  max relative model-vs-dense deviation = {worst:.3e} "
          f"(O(p_tot) tail; the law is the leading term in p_tot)")
    # The law is the LEADING term in p_tot, so the dense channel differs by
    # O(p_tot) relative.  At p_tot = 1e-4 that is a few parts in 1e4.
    assert worst < 2e-3, f"model vs dense deviation {worst:.3e} > 2e-3"
    emit(experiment="clifford_robustness", part="A", code="842", quantity="dense_max_rel_dev",
         value=f"{worst:.12e}")
    emit(experiment="clifford_robustness", part="A", code="842", quantity="affine_max_residual",
         value=f"{worst_lin:.12e}")

    # The bang-bang claim: the winner switches exactly once, at f*.
    below = walsh.loss_at(code, 0.5 * ep["f_star"], math.pi, p_tot) \
        - walsh.loss_at(code, 0.5 * ep["f_star"], 0.0, p_tot)
    above = walsh.loss_at(code, min(1.0, 1.2 * ep["f_star"]), math.pi, p_tot) \
        - walsh.loss_at(code, min(1.0, 1.2 * ep["f_star"]), 0.0, p_tot)
    print(f"  Walsh - Pauli below f*: {below:+.6e} (Pauli wins)")
    print(f"  Walsh - Pauli above f*: {above:+.6e} (Walsh wins)")
    assert below > 0.0 and above < 0.0


# =====================================================================
# Part A.2: f* for the three 3-coset codes
# =====================================================================
def mixed_branch_ab(code, f: float, max_weight: int | None = None,
                    p_tot: float | None = None) -> tuple[float, float]:
    """Exact (A, B) of the true per-qubit mixed channel, no f^w assumption.

    The mixed channel is sum_F q_F (X_F U^{ox n}) rho (X_F U^{ox n})^dagger
    with q_F = p^|F| (1-p)^(n-|F|), and fidelity is linear in the state, so

        loss(alpha) = sum_F q_F loss_F(alpha).

    Each branch is a PURE COHERENT channel because X_j U_j(theta) is
    -i U_j(theta - pi), so loss_F is exactly `coherent_affine` at the angle
    vector (theta - pi on F, theta elsewhere).  This is the independent oracle
    for the f^w law; it enumerates the |F| <= w flip patterns explicitly and
    never uses f^w.
    """
    n = code.n
    w = (walsh._dist(code, "X") + 1) // 2
    if max_weight is None:
        max_weight = w
    pt = P_TOT if p_tot is None else p_tot
    s2 = f * pt
    p = (1.0 - f) * pt
    s = math.sqrt(s2) if s2 > 0.0 else 1e-13
    theta = 2.0 * math.asin(min(s, 1.0))
    A_tot = 0.0
    B_tot = 0.0
    for r in range(w + 1):
        q = p ** r * (1.0 - p) ** (n - r)
        for F in itertools.combinations(range(n), r):
            Fset = set(F)
            ang = np.array([theta - math.pi if j in Fset else theta
                            for j in range(n)])
            A, B = walsh.coherent_affine(code, ang, "X", max_weight=max_weight)
            A_tot += q * A
            B_tot += q * B
    return A_tot, B_tot


def part_a_w2() -> None:
    """MANDATORY w = 2 validation on BB[[18,4,4]]: f^2 law and f* = 6^-1/2."""
    print("\n=== Part A.3: w=2 mixed-channel validation on BB[[18,4,4]] ===")
    walsh.clear_caches()
    code = qldpc_codes.search_bb_18()
    code.validate()
    ep = walsh.mixed_endpoints(code, P_TOT)
    w = ep["w"]
    f_star = ep["f_star"]
    print(f"  w = {w}, exact f* = {f_star:.12f} "
          f"(6^-1/2 = {6.0 ** -0.5:.12f})")
    check("BB18 f* = 6^-1/2", f_star, 6.0 ** -0.5, 1e-9)
    emit(experiment="clifford_robustness", part="A", code="BB[[18,4,4]]", quantity="f_star",
         value=f"{f_star:.12f}")
    emit(experiment="clifford_robustness", part="A", code="BB[[18,4,4]]", quantity="f_star_exact",
         value=f"{6.0 ** -0.5:.12f}")

    fs = [0.0, 0.2, 6.0 ** -0.5, 0.5, 0.6, 1.0]
    # The f^w law is the LEADING term in p_tot, so the branch-exact oracle
    # differs by O(p_tot).  At p_tot = 1e-4 that is 1.5e-3 at f = 1 (where the
    # correction is largest); the residual is verified to scale linearly in
    # p_tot, which proves it is a tail and not a modelling error.  The 1e-3
    # assertion is therefore made at p_tot = 1e-5.
    worst = 0.0
    for f in fs:
        A, B = mixed_branch_ab(code, f)
        ref = (A - B) / (A + B)
        model = walsh.loss_at(code, f, math.pi, P_TOT) \
            / walsh.twirled_loss(code, (1.0 - f) * P_TOT, f * P_TOT, "X")
        rel = abs(model - ref) / abs(ref)
        worst = max(worst, rel)
        print(f"  f = {f:.6f}: bitstring-exact rho = {ref:.9f}, "
              f"f^w model = {model:.9f}, rel = {rel:.2e}")
        emit(experiment="clifford_robustness", part="A", code="BB[[18,4,4]]",
             quantity=f"branch_rho_f{f:.6f}", value=f"{ref:.12e}")
        emit(experiment="clifford_robustness", part="A", code="BB[[18,4,4]]",
             quantity=f"model_rho_f{f:.6f}", value=f"{model:.12e}")
    print(f"  max relative f^w-vs-branch deviation at p_tot=1e-4 = {worst:.3e} "
          f"(the O(p_tot) tail)")
    emit(experiment="clifford_robustness", part="A", code="BB[[18,4,4]]",
         quantity="branch_max_rel_dev_ptot1e-4", value=f"{worst:.12e}")

    # Tail scaling: the deviation must halve when p_tot does.
    p_small = 1e-5
    walsh.clear_caches()
    worst_small = 0.0
    for f in fs:
        A, B = mixed_branch_ab(code, f, p_tot=p_small)
        ref = (A - B) / (A + B)
        model = walsh.loss_at(code, f, math.pi, p_small) \
            / walsh.twirled_loss(code, (1.0 - f) * p_small, f * p_small, "X")
        worst_small = max(worst_small, abs(model - ref) / abs(ref))
    walsh.clear_caches()
    print(f"  max relative deviation at p_tot=1e-5 = {worst_small:.3e} "
          f"(ratio {worst / worst_small:.2f}x, i.e. the tail is O(p_tot))")
    emit(experiment="clifford_robustness", part="A", code="BB[[18,4,4]]",
         quantity="branch_max_rel_dev_ptot1e-5", value=f"{worst_small:.12e}")
    assert worst_small < 1e-3, \
        f"f^w law vs branch-exact at p_tot=1e-5: {worst_small:.3e} > 1e-3"
    assert 5.0 < worst / worst_small < 20.0, \
        f"deviation does not scale like O(p_tot): {worst / worst_small:.2f}x"

    # The Clifford must LOSE below f* and WIN above it.
    for f, want_clifford_wins in ((0.30, False), (0.50, True)):
        A, B = mixed_branch_ab(code, f)
        rho_c = (A - B) / (A + B)
        rho_p = (A + B) / (A + B)
        wins = rho_c < rho_p
        print(f"  f = {f:.2f}: rho_Clifford = {rho_c:.6f} vs Pauli 1.0 -> "
              f"Clifford {'WINS' if wins else 'LOSES'}")
        assert wins == want_clifford_wins, (f, rho_c, want_clifford_wins)
        emit(experiment="clifford_robustness", part="A", code="BB[[18,4,4]]",
             quantity=f"branch_clifford_wins_f{f:.2f}",
             value="1" if wins else "0")


def part_a_codes() -> None:
    print("\n=== Part A.2: exact f* for the 3-coset codes ===")
    specs = [("842", qldpc_codes.css_8_4_2),
             ("BB[[18,4,4]]", qldpc_codes.search_bb_18),
             ("IBM BB[[72,12,6]]", qldpc_codes.ibm_bb_72)]
    for name, build in specs:
        t0 = time.time()
        code = build()
        code.validate()
        tri, w, occ = walsh.three_coset_sectors(code, "X")
        # Support-overlap statistics among the three errors of each sector.
        overlaps = {}
        for s, classes, masks in tri:
            ov = 0
            for a in range(3):
                for b in range(a + 1, 3):
                    ov += bin(masks[a] & masks[b]).count("1")
            overlaps[ov] = overlaps.get(ov, 0) + 1
        print(f"  {name}: {len(tri)} 3-coset sectors, w={w}, "
              f"pair-overlap histogram {overlaps}")
        emit(experiment="clifford_robustness", part="A", code=name, quantity="n_three_coset_sectors",
             value=len(tri))
        emit(experiment="clifford_robustness", part="A", code=name, quantity="pair_overlap_hist",
             value=str(sorted(overlaps.items())))

        walsh._ENDPOINT_CACHE.clear()
        ep = walsh.mixed_endpoints(code, 1e-4)
        print(f"    f* = {ep['f_star']:.10f}  "
              f"gamma_opt={ep['gamma_opt']:.6f} "
              f"gamma_pauli={ep['gamma_pauli']:.6f} [{time.time() - t0:.1f}s]")
        for q in ("f_star", "c0", "d0", "c1", "d1", "gamma_opt",
                  "gamma_pauli"):
            emit(experiment="clifford_robustness", part="A", code=name, quantity=q,
                 value=f"{ep[q]:.12f}")
        for f in [round(0.05 * i, 2) for i in range(21)]:
            lp = walsh.loss_at(code, f, 0.0, 1e-4)
            lw = walsh.loss_at(code, f, math.pi, 1e-4)
            emit(experiment="clifford_robustness", part="A", code=name, quantity=f"loss_pauli_f{f}",
                 value=f"{lp:.12e}")
            emit(experiment="clifford_robustness", part="A", code=name, quantity=f"loss_walsh_f{f}",
                 value=f"{lw:.12e}")
        # Code-level ratio against the Pauli-twirled reference.
        for f in [round(0.1 * i, 1) for i in range(11)]:
            s2 = f * 1e-4
            p = (1.0 - f) * 1e-4
            tw = walsh.twirled_loss(code, p, s2, axis="X") if p > 0 or s2 > 0 \
                else 0.0
            if tw:
                for tag, a in (("opt", math.pi), ("pauli", 0.0)):
                    emit(experiment="clifford_robustness", part="A", code=name,
                         quantity=f"rho_{tag}_f{f}",
                         value=f"{walsh.loss_at(code, f, a, 1e-4) / tw:.12f}")
        print(f"    total 1-coset sectors: "
              f"{sum(1 for p in occ.counts.values() if len(p) == 1)}, "
              f"2-coset: {sum(1 for p in occ.counts.values() if len(p) == 2)}")


# =====================================================================
# Part B: heterogeneous-angle robustness
# =====================================================================
def independent_leading_order(code, ang, axis: str = "X") -> float:
    """Independent O(theta^{2w}) ratio, written from scratch.

    Enumerates every weight-w error, groups the amplitudes by (syndrome, logical
    coset) and applies the sector formulas directly.  Shares no code path with
    `walsh.fast_hetero_ratio`, so it is a genuine cross-check of it at
    heterogeneous angles (where no exact closed form exists).
    """
    n = code.n
    w = (walsh._dist(code, axis) + 1) // 2
    corr = walsh._corr_table(code, axis, w)
    cls = code._cls_x if axis == "X" else code._cls_z
    flip, clstab, _ = walsh._axis_tables(code, axis)
    half = np.asarray(ang, dtype=float) / 2.0
    per: dict[int, dict[int, float]] = {}
    for combo in itertools.combinations(range(n), w):
        s = 0
        c = 0
        a = 1.0
        for j in combo:
            s ^= flip[j]
            c ^= clstab[j]
            a *= half[j]
        if s not in corr:
            continue
        cc = 0
        mm = corr[s]
        while mm:
            b = mm & -mm
            cc ^= cls[b.bit_length() - 1]
            mm ^= b
        d = per.setdefault(s, {})
        L = c ^ cc
        d[L] = d.get(L, 0.0) + a
    pauli = 0.0
    cliff = 0.0
    for _s, d in per.items():
        amps = list(d.values())
        sq = [x * x for x in amps]
        pauli += sum(sq) - max(sq)
        if len(amps) == 3:
            cliff += sum(sq) - 0.25 * abs(sum(amps)) ** 2
        else:
            cliff += sum(sq) - max(sq)
    return cliff / pauli if pauli > 0.0 else float("nan")


def part_b() -> None:
    print("\n=== Part B: heterogeneous-angle robustness (all three codes) ===")
    rng = np.random.default_rng(SEED)
    specs = [("842", qldpc_codes.css_8_4_2),
             ("BB[[18,4,4]]", qldpc_codes.search_bb_18),
             ("IBM BB[[72,12,6]]", qldpc_codes.ibm_bb_72)]
    mu = 0.05
    n_draws = 200
    for name, build in specs:
        t0 = time.time()
        code = build()
        code.validate()
        g_opt, g_tw = walsh.gamma_pair(code, "X")
        sectors, w = walsh.sector_masks(code, "X")
        n2 = sum(1 for s in sectors if len(s[2]) == 2)
        n3 = sum(1 for s in sectors if len(s[2]) == 3)
        print(f"  {name}: gamma_opt={g_opt:.6f} gamma_tw={g_tw:.6f} "
              f"multi-coset sectors={len(sectors)} ({n2} x 2-coset, "
              f"{n3} x 3-coset), {n_draws} draws")
        for q, v in (("gamma_opt_ref", g_opt), ("gamma_tw_ref", g_tw),
                     ("multi_coset_sectors", len(sectors)),
                     ("two_coset_sectors", n2),
                     ("three_coset_sectors", n3),
                     ("triples_total", 2 * n2 + 3 * n3)):
            emit(experiment="clifford_robustness", part="B", code=name, quantity=q,
                 value=f"{v:.12f}" if isinstance(v, float) else str(v))

        # VALIDATION of the leading-order evaluator.  At UNIFORM angles it must
        # reproduce the exact gamma ratio gamma_opt/gamma_tw to machine
        # precision: both are the O(theta^{2w}) coefficient of the same
        # quantity, so this is an exact identity, not an approximation.
        # (`coherent_affine`'s (A-B)/(A+B) is NOT the right reference: its A
        # carries lower-order trivial-error terms, so the ratio it returns is
        # not scale-invariant and does not converge to gamma_opt/gamma_tw.)
        fast_u, _tri_u, _n3u = walsh.fast_hetero_ratio(
            code, np.full(code.n, 0.05), "X")
        ref_g = g_opt / g_tw
        rel_g = abs(fast_u - ref_g) / abs(ref_g)
        print(f"    uniform-angle validation: gamma_opt/gamma_tw={ref_g:.12f} "
              f"fast={fast_u:.12f} rel={rel_g:.2e}")
        emit(experiment="clifford_robustness", part="B", code=name,
             quantity="fast_uniform_vs_gamma_ratio", value=f"{rel_g:.12e}")
        emit(experiment="clifford_robustness", part="B", code=name,
             quantity="gamma_ratio_ref", value=f"{ref_g:.12e}")
        assert rel_g < 1e-10, f"{name}: fast evaluator != gamma ratio ({rel_g})"

        # Second, STRONGER validation: at HETEROGENEOUS angles there is no
        # closed form, so cross-check against `independent_leading_order`,
        # which shares no code path with `fast_hetero_ratio`.  (Note that
        # `walsh.coherent_affine` is NOT a valid reference here: it sums all
        # weights 0..w, and at heterogeneous angles the lower-order trivial
        # and weight-1 terms do not cancel out of the ratio, so it converges to
        # ~0.494 rather than the true 0.745 on the draw below.)
        rng_chk = np.random.default_rng(SEED + 1)
        worst_h = 0.0
        for _ in range(3):
            ang_h = np.abs(rng_chk.normal(0.05, 0.3 * 0.05, code.n))
            f_fast, _t, _n = walsh.fast_hetero_ratio(code, ang_h, "X")
            f_ind = independent_leading_order(code, ang_h, "X")
            worst_h = max(worst_h, abs(f_fast - f_ind) / abs(f_ind))
        print(f"    heterogeneous cross-check vs independent enumeration: "
              f"max rel = {worst_h:.2e}")
        emit(experiment="clifford_robustness", part="B", code=name,
             quantity="fast_vs_independent_hetero", value=f"{worst_h:.12e}")
        assert worst_h < 1e-10, f"{name}: fast != independent ({worst_h})"

        for rel in (0.0, 0.1, 0.2, 0.3):
            for signed in (False, True):
                rhos = []
                tris = []
                for _ in range(n_draws):
                    if signed:
                        mag = np.abs(rng.normal(mu, rel * mu, code.n))
                        signs = rng.choice([-1.0, 1.0], size=code.n)
                        ang = mag * signs
                    else:
                        ang = np.abs(rng.normal(mu, rel * mu, code.n))
                    rho, tri, _n = walsh.fast_hetero_ratio(code, ang, "X")
                    rhos.append(rho)
                    tris.append(tri)
                arr = np.array(rhos)
                far = np.array(tris)
                tag = f"sigma{rel:.1f}" + ("_signed" if signed else "")
                print(f"    {tag}: rho_opt mean={arr.mean():.6f} "
                      f"median={np.median(arr):.6f} "
                      f"p10={np.percentile(arr, 10):.6f} "
                      f"p90={np.percentile(arr, 90):.6f} "
                      f"tri={far.mean():.4f} [{time.time() - t0:.1f}s]")
                for q, v in (("mean", arr.mean()), ("median", np.median(arr)),
                             ("p10", np.percentile(arr, 10)),
                             ("p90", np.percentile(arr, 90)),
                             ("min", arr.min()), ("max", arr.max()),
                             ("tri_mean", far.mean()),
                             ("tri_median", np.median(far))):
                    emit(experiment="clifford_robustness", part="B", code=name,
                         quantity=f"rho_{q}_{tag}", value=f"{v:.12f}")


def main() -> int:
    t0 = time.time()
    np.random.default_rng(SEED)
    part_a_validate()
    part_a_w2()
    part_a_codes()
    part_b()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["experiment", "part", "code", "quantity", "value"]
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore",
                           lineterminator="\n")
        w.writeheader()
        for row in ROWS:
            w.writerow({k: row.get(k, "") for k in fields})
    print(f"\nwrote {OUT} ({len(ROWS)} rows) in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
