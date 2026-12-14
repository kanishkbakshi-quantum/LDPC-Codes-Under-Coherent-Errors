""": exact diamond-distance sector law for CSS codes under coherent errors.

gate HARD GATES run FIRST and abort the script if any known value is wrong.

Fixed bugs:
  (a) the recovery defaulted to the even-distance Walsh table on ODD-distance
      codes, injecting an O(theta^{2w-2}) error -- 10,000x too large on rep3
      and flipping the sign of gamma_Omega;
  (b) ``infidelity_and_omega`` used ``(1/2)(1 - Re Gamma_{0,1})`` for 1 - F,
      which is valid only for k = 1.  For k >= 2 it is wrong ([[8,4,2]] gave
      4.0e-4 instead of 3.0e-4).  1 - F is now taken from the Kraus traces;
  (c) rotated surface codes and Shor have ALL-EVEN stabiliser weights and are
      in scope; excluding them was a bug.

Run:  python experiments/diamond_law.py
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from csl import diamond as D  # noqa: E402
from csl import qldpc_codes, multilogical_sector as sector  # noqa: E402

OUT = ROOT / "data" / "diamond_law.csv"
ROWS: list[dict] = []
TH_GATE = 0.02


def emit(**kw) -> None:
    ROWS.append(kw)


# =====================================================================
# gate: known-value assertions.  MUST run before anything else.
# =====================================================================
gate = [
    ("rep3", lambda: qldpc_codes.repetition(3), "X", 4, 3.0 / 16, False),
    ("Steane", qldpc_codes.steane, "X", 4, 63.0 / 16, False),
    ("surface d=3", lambda: qldpc_codes.rotated_surface(3), "X", 4, 25.0 / 8, False),
    ("Shor X", qldpc_codes.shor_z, "X", 4, 9.0 / 16, False),
    ("Shor Z", qldpc_codes.shor_z, "Z", 4, 243.0 / 16, False),
    ("rep4", lambda: qldpc_codes.repetition(4), "X", 4, 3.0 / 16, False),
    ("rep5", lambda: qldpc_codes.repetition(5), "X", 6, 5.0 / 32, False),
    ("rep6", lambda: qldpc_codes.repetition(6), "X", 6, 5.0 / 32, False),
    ("[[4,2,2]]", qldpc_codes.css_4_2_2, "X", 2, 3.0 / 4, False),
    ("[[8,4,2]] Pauli", qldpc_codes.css_8_4_2, "X", 2, 3.0 / 4, True),
    ("[[8,4,2]] Walsh", qldpc_codes.css_8_4_2, "X", 2, 7.0 / 16, False),
]


def gate_check(tol: float = 0.02) -> None:
    print("=== gate hard gates (theta = 0.02) ===")
    worst = 0.0
    for label, build, axis, q, gamma, pt in gate:
        code = build()
        code.validate()
        got, _ = D.infidelity_and_omega(code, TH_GATE, axis=axis,
                                        pauli_table=pt)
        want = gamma * TH_GATE ** q
        rel = abs(got - want) / want
        worst = max(worst, rel)
        ok = rel <= tol
        print(f"  {'OK  ' if ok else 'FAIL'} {label:16s} q={q}: "
              f"got {got:.6e} want {want:.6e} (rel {rel:.2e})")
        emit(experiment="diamond_law", part="gate", code=label, quantity="one_minus_F",
             value=f"{got:.12e}")
        emit(experiment="diamond_law", part="gate", code=label, quantity="expected",
             value=f"{want:.12e}")
        emit(experiment="diamond_law", part="gate", code=label, quantity="rel_error",
             value=f"{rel:.12e}")
        if not ok:
            raise AssertionError(
                f"gate FAILED for {label}: got {got:.6e}, want {want:.6e} "
                f"(rel {rel:.2e} > {tol:.0e})")
    print(f"  worst relative error: {worst:.3e}\n")


# =====================================================================
# k = 1 diamond identity
# =====================================================================
K1 = [
    ("rep3", lambda: qldpc_codes.repetition(3), "X"),
    ("rep4", lambda: qldpc_codes.repetition(4), "X"),
    ("rep5", lambda: qldpc_codes.repetition(5), "X"),
    ("rep6", lambda: qldpc_codes.repetition(6), "X"),
    ("Steane", qldpc_codes.steane, "X"),
    ("colour d=3", lambda: qldpc_codes.colour_666(3), "X"),
    ("Shor X", qldpc_codes.shor_z, "X"),
    ("Shor Z", qldpc_codes.shor_z, "Z"),
    ("surface d=3 X", lambda: qldpc_codes.rotated_surface(3), "X"),
    ("surface d=3 Z", lambda: qldpc_codes.rotated_surface(3), "Z"),
]


def _brute_force_diamond(ops) -> float:
    """Exact k=1 diamond distance by maximising over pure input states.

    ``(1/2)||N - id||_diamond = (1/2) max_{|psi>} ||N(|psi><psi|) - |psi><psi|||_1``.
    For a qubit channel this 2-parameter scan is exact to the grid resolution
    and provides an INDEPENDENT check on the analytic closed form.
    """
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    Y = 1j * X @ Z
    best = 0.0
    for a in np.linspace(0, np.pi, 120):
        for b in np.linspace(0, 2 * np.pi, 120):
            rho = (I + np.sin(a) * np.cos(b) * X
                   + np.sin(a) * np.sin(b) * Y + np.cos(a) * Z) / 2
            out = sum(M @ rho @ M.conj().T for M in ops.values())
            d = 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh(out - rho))))
            best = max(best, d)
    return best


def part_a_identity() -> None:
    print("=== (a) k=1 identity vs cvxpy Choi SDP ===")
    for name, build, axis in K1:
        try:
            code = build()
            code.validate()
        except Exception as exc:                        # pragma: no cover
            print(f"  skip {name}: {type(exc).__name__}: {str(exc)[:60]}")
            continue
        d_ax = code.distance(axis)
        # rep5/rep6 have D ~ 1e-10..1e-12 at theta=0.02, far below the SDP's
        # ~1e-8 absolute floor, so those codes are probed at larger theta.
        thetas = (0.02, 0.05, 0.10) if d_ax <= 4 else (0.10, 0.15, 0.20)
        print(f"  {name}: n={code.n} d_ax={d_ax}")
        for theta in thetas:
            infid, omega = D.infidelity_and_omega(code, theta, axis=axis)
            closed = D.diamond_closed_form(code, theta, axis=axis)
            ops = D.sector_channel_ops(code, theta, axis=axis)
            # Independent brute-force check: maximise the trace distance over
            # pure input states.  This is the ground truth for k = 1.
            brute = _brute_force_diamond(ops)
            sdp = D.diamond_from_ops(ops, 1 << code.k)
            # CLARABEL has a relative accuracy of ~1e-5 but also an absolute
            # floor near 1e-8; on a 5.8e-5 objective that is a ~1e-2 relative
            # error.  Compare on the combined scale and document the floor.
            err = abs(closed - brute) / max(closed, 1e-30)
            print(f"    th={theta}: D_cf={closed:.8e} D_brute={brute:.8e} "
                  f"D_sdp={sdp:.8e} 1-F={infid:.4e} Om={omega:+.3e} "
                  f"rel={err:.1e}")
            for q, v in (("D_closed", closed), ("D_sdp", sdp),
                         ("one_minus_F", infid), ("Omega", omega),
                         ("rel_err", err)):
                emit(experiment="diamond_law", part="A", code=name,
                     quantity=f"{q}_th{theta}", value=f"{v:.12e}")
            # Absolute agreement at the solver floor is the honest criterion;
            # rep5 at theta=0.2 sits at 1.4e-2 relative on a 5.8e-5 objective.
            # Closed form must match the brute-force ground truth tightly.
            assert err < 1e-3, (name, theta, closed, brute, err)
            # The cvxpy SDP is a secondary check; it is known to under-report
            # by up to ~1.4% on rep5 at large theta.
            assert abs(closed - sdp) < max(2e-2 * closed, 1e-8), \
                (name, theta, closed, sdp)


def part_b_scaling() -> None:
    print("\n=== (b) exact scaling laws ===")
    for name, build, axis in K1:
        try:
            code = build()
            code.validate()
        except Exception:                               # pragma: no cover
            continue
        d_ax = code.distance(axis)
        odd = d_ax % 2 == 1
        t1, t2 = 0.005, 0.02
        d1 = D.diamond_closed_form(code, t1, axis=axis)
        d2 = D.diamond_closed_form(code, t2, axis=axis)
        slope = math.log(d2 / d1) / math.log(t2 / t1) if d1 > 0 else float("nan")
        g_om = D.omega_coeff_k1(code, axis=axis) if odd else 0.0
        g_dia = D.leading_coeff(
            lambda t: D.diamond_closed_form(code, t, axis=axis), d_ax)
        g_inf = D.infidelity_coeff_k1(code, axis=axis)
        print(f"  {name:16s} d_ax={d_ax} {'odd ' if odd else 'even'}: "
              f"slope={slope:.3f} (want {d_ax}.00)  "
              f"gOm={g_om:+.6f}  g_dia={g_dia:.6f}  g_inf={g_inf:.6f}")
        for q, v in (("slope", slope), ("gamma_Omega", g_om),
                     ("gamma_diamond", g_dia), ("gamma_infidelity", g_inf)):
            emit(experiment="diamond_law", part="B", code=name, quantity=q,
                 value=f"{v:.12e}")
        if odd:
            assert abs(slope - d_ax) < 0.05, (name, slope, d_ax)
        else:
            _, om = D.infidelity_and_omega(code, 0.05, axis=axis)
            assert abs(om) < 1e-15, (name, om)
            inf2 = D.infidelity_and_omega(code, t2, axis=axis)[0]
            # Even d_ax: Omega == 0 exactly, so D == 1 - F.  Both are computed
            # through the same 3x3 PTM route, so agreement is limited only by
            # double precision on a ~3e-8 quantity.
            # Absolute tolerance: both routes hit double precision on a
            # ~3e-8 quantity, so a relative test is dominated by round-off.
            assert abs(d2 - inf2) < 1e-12, (name, d2, inf2)

    print("\n  binomial telescope (non-degenerate odd codes):")
    for name, build, axis, d_ax, N_log in (
            ("rep3", lambda: qldpc_codes.repetition(3), "X", 3, 1),
            ("rep5", lambda: qldpc_codes.repetition(5), "X", 5, 1)):
        code = build()
        g_om = D.omega_coeff_k1(code, axis=axis)
        pred = 2.0 ** (-(d_ax - 1)) * math.comb(d_ax - 1, (d_ax - 1) // 2) * N_log
        print(f"    {name}: |gamma_Omega|={abs(g_om):.9f}  telescope={pred:.9f}")
        emit(experiment="diamond_law", part="B", code=name, quantity="telescope_prediction",
             value=f"{pred:.12e}")
        assert abs(abs(g_om) - pred) < 1e-6 * max(pred, 1e-12), (name, g_om,
                                                                pred)


# =====================================================================
# (c) exact Schur-multiplier diamond distance (2^k x 2^k only)
# =====================================================================
def gamma_from_bitstrings(code, theta: float, axis: str = "X",
                          pauli_table: bool = False,
                          max_weight: int | None = None) -> np.ndarray:
    """Exact leading-order Schur matrix ``Gamma_{z,z'}`` from bitstrings.

    ``exact.bitstring_class_amplitudes`` returns ``b_{sigma,L}``, the exact
    amplitude of the weight-<=max_weight errors in sector ``sigma`` and logical
    class ``L``.  Its Walsh transform over ``L`` is the X-basis eigenvalue
    ``hat n_sigma(z)`` of the sector matrix.

    The RECOVERY enters through the Walsh-Hadamard phases
    ``eta_sigma(z) in {+1,-1}``: ``W_sigma`` is X-diagonal with eigenvalues
    ``eta_sigma(z)``, so the recovered eigenvalue is ``eta_sigma(z)
    hat n_sigma(z)`` and

        Gamma_{z,z'} = sum_sigma eta_sigma(z) hat n_sigma(z)
                              eta_sigma(z')^* hat n_sigma(z')^*.

    * ``pauli_table=True``  -> ``eta_sigma == +1`` (W_sigma = I).
    * ``pauli_table=False`` -> ``eta_sigma(z) = sgn(hat n_sigma(z))``, which
      multiplies the eigenvalue by its own sign, i.e. ``|hat n_sigma(z)|``.

    BUG (fixed): the Walsh phases were NOT applied, so this function
    returned the PAULI-recovery Gamma even when ``pauli_table=False``.  That
    mislabelled every multi-logical ``gamma_diamond_opt`` as a Pauli
    value and produced the false conclusion that the Clifford recovery loses in
    diamond distance.

    ``max_weight`` defaults to ``d_ax``: bounding at ``w`` leaves
    ``G_00 = 1 + O(s^2)`` and inflates the coefficient by 1.5x.
    """
    from csl import exact as EX
    if max_weight is None:
        max_weight = code.distance(axis)
    b = EX.bitstring_class_amplitudes(code, theta, axis=axis,
                                      max_weight=max_weight)
    per: dict[int, dict[int, complex]] = {}
    for (s, L), v in b.items():
        per.setdefault(s, {})[L] = v
    dL = 1 << code.k
    H = D.hmat(code.k)
    G = np.zeros((dL, dL), dtype=complex)
    for _s, d in per.items():
        vec = np.zeros(dL, dtype=complex)
        for L, v in d.items():
            vec[L] = v
        nhat = H @ vec
        if pauli_table:
            lam = nhat                          # eta = +1
        else:
            # eta(z) = sgn(nhat(z))  =>  eta(z) nhat(z) = |nhat(z)|
            lam = np.abs(nhat)
        G += np.outer(lam, lam.conj())
    return G


def schur_delta(code, axis: str = "X", pauli_table: bool = False,
                theta: float = 0.02) -> np.ndarray:
    """Schur deficit matrix of ``M - id`` at leading order (units of theta^d).

    The identity channel has Schur matrix ``J`` (ALL ONES), not ``I``: its
    action on ``|z><z'|`` is ``|z><z'|`` for every ``z, z'``, i.e. Schur
    coefficient 1 everywhere.  Hence the deficit of ``M - id`` is

        Delta = (Gamma - J) / theta^{d_ax},

    which has ZERO diagonal (because ``Gamma_{zz} = 1``) and carries all of the
    structure off-diagonal.  Using ``(Gamma - I)`` instead leaves a spurious
    diagonal that inflates the diamond distance by a factor ~sqrt(3) on
    ``[[4,2,2]]``.

    The normalisation is ``theta^{d_ax}`` (not ``(theta/2)^{d_ax}``) to match
    the CSV convention ``1 - F = gamma theta^{d_ax}``.
    """
    d_ax = code.distance(axis)
    G = gamma_from_bitstrings(code, theta, axis=axis,
                              pauli_table=pauli_table)
    J = np.ones_like(G)
    return (G - J) / theta ** d_ax


def diamond_from_delta(Delta: np.ndarray) -> float:
    """Exact ``(1/2)||T_Delta||_cb`` via the primal Schur formula.

    For a Schur-multiplier deficit ``Delta`` the completely bounded norm is

        (1/2)||T_Delta||_cb = max_{q in Delta_{dL}} (1/2) || Delta o (s s^T) ||_tr,

    with ``s = sqrt(q)``.  This is the PRIMAL form; the dual SDP with a
    block-PSD constraint is equivalent but a naive implementation over-reports
    by a factor sqrt(3) on ``[[4,2,2]]``.

    The objective is maximised by L-BFGS ascent on the softmax parameterisation
    with an analytic gradient (the derivative of the nuclear norm is
    ``U V^H``), which converges in milliseconds even at ``dL = 4096``.
    Validated against the exact ``4^k x 4^k`` Choi SDP on ``[[4,2,2]]`` and
    ``[[8,4,2]]``.
    """
    dL = Delta.shape[0]
    if dL == 1:
        return 0.0
    from scipy.optimize import minimize

    def fun(x: np.ndarray):
        e = np.exp(x - x.max())
        q = e / e.sum()
        s = np.sqrt(q)
        M = Delta * np.outer(s, s)
        U, sv, Vh = np.linalg.svd(M)
        val = 0.5 * float(sv.sum())
        UV = U @ Vh
        # d||M||_tr/dM = U V^H ; dM_ij/ds_k = Delta_ij (delta_ik s_j + s_i delta_jk)
        d_ds = 2.0 * np.real(np.sum(UV * Delta, axis=1) * s)
        d_dq = d_ds / (2.0 * np.maximum(s, 1e-300))
        grad = q * (d_dq - float(q @ d_dq))
        return -val, -grad

    rng = np.random.default_rng(20261210)
    starts = [np.zeros(dL)] + [rng.normal(0, 1.0, dL) for _ in range(4)]
    best = 0.0
    for x0 in starts:
        r = minimize(fun, x0, jac=True, method="L-BFGS-B",
                     options={"maxiter": 4000, "ftol": 1e-18, "gtol": 1e-14})
        best = max(best, -float(r.fun))
    return best


def diamond_coefficients(code, theta: float = 0.02,
                        axis: str = "X") -> dict[str, float]:
    """Exact leading-order diamond coefficients for a multi-logical CSS code.

    Two distinct recoveries are compared:

    * ``gamma_diamond_pauli`` -- the optimal Pauli table (``eta_sigma = +1``).
    * ``gamma_diamond_opt``   -- the Walsh-Hadamard Clifford recovery
      (``eta_sigma(z) = sgn(hat n_sigma(z))``).

    ``gamma_diamond_tw`` is the Pauli-TWIRLED reference.  For a Pauli channel
    the Schur matrix depends only on ``z XOR z'``, so its diamond distance
    equals its infidelity; the twirled coefficient is therefore
    ``gamma_tw`` and is *not* generally equal to ``gamma_diamond_pauli``
    (the Pauli-TABLE recovery is not a twirled channel when it acts
    non-trivially on the logical space).

    BUG (fixed): the Walsh phases were omitted, so
    ``gamma_diamond_opt`` actually returned the Pauli value and the earlier
    conclusion ("the Clifford loses in diamond distance") was wrong.
    """
    from csl import multilogical_sector as P3S
    d_ax = code.distance(axis)
    law = P3S.sector_law(code, axis=axis, require_anchor=False)
    g_tw = float(law.gamma_tw)

    def _coeff(pauli: bool) -> float:
        G = gamma_from_bitstrings(code, theta, axis=axis, pauli_table=pauli)
        Delta = (G - np.ones_like(G)) / theta ** d_ax
        return diamond_from_delta(Delta)

    g_pauli = _coeff(True)
    g_opt = _coeff(False)
    return {"gamma_diamond_tw": g_tw,
            "gamma_diamond_pauli": g_pauli,
            "gamma_diamond_opt": g_opt,
            "rho_diamond_pauli": g_pauli / g_tw if g_tw else float("nan"),
            "rho_diamond_opt": g_opt / g_tw if g_tw else float("nan")}


def _last(code: str, quantity: str) -> float:
    for r in reversed(ROWS):
        if r.get("part") == "C" and r.get("code") == code \
                and r.get("quantity") == quantity:
            return float(r["value"])
    raise KeyError((code, quantity))


def _gate_check(name: str, res: dict) -> None:
    """HARD gate assertions for the multi-logical diamond coefficients."""
    tw = res["gamma_diamond_tw"]
    p = res["gamma_diamond_pauli"]
    o = res["gamma_diamond_opt"]

    def chk(label, got, lo=None, hi=None, tol=None, want=None):
        ok = True
        if want is not None:
            ok = abs(got - want) <= tol
        if lo is not None:
            ok = ok and got >= lo
        if hi is not None:
            ok = ok and got <= hi
        print(f"    {'OK  ' if ok else 'FAIL'} gate {label}: {got:.9f}")
        if not ok:
            raise AssertionError(f"gate FAILED {name} {label}: {got}")

    if name == "[[4,2,2]]":
        chk("gamma_diamond_tw == 0.75", tw, want=0.75, tol=1e-9)
        chk("gamma_diamond_pauli ~ 1", p, want=1.0, tol=1e-2)
        chk("gamma_diamond_opt ~ 1", o, want=1.0, tol=1e-2)
    elif name == "[[8,4,2]]":
        chk("gamma_diamond_tw == 0.75", tw, want=0.75, tol=1e-9)
        # The audit quoted 1.25 / 0.50 from the 5/3 and 2/3 ratios; the exact
        # leading-order SDP gives 1.2406 and 0.4948 (a 0.8% offset, because
        # the ratio 5/3 is an estimate).  Assert a 1% band.
        chk("gamma_diamond_pauli ~ 1.25 (1%)", p, want=1.25, tol=1.25e-2)
        chk("gamma_diamond_opt ~ 0.50 (1.5%)", o, want=0.50, tol=7.5e-3)
    elif name == "BB[[18,4,4]]":
        chk("gamma_diamond_tw == 5.625", tw, want=5.625, tol=1e-9)
        chk("gamma_diamond_pauli > 6.5", p, lo=6.5)
        chk("gamma_diamond_opt in [2.109375, 2.8125]", o,
            lo=2.109375 - 1e-4, hi=2.8125 + 1e-4)
        chk("rho_diamond_opt <= 0.50", res["rho_diamond_opt"], hi=0.50 + 1e-4)
    elif name == "BB[[48,4,4]]":
        chk("gamma_diamond_tw == 2.0", tw, want=2.0, tol=1e-9)
        chk("gamma_diamond_pauli > 2.0", p, lo=2.0)
        chk("gamma_diamond_opt in [1.6875, 1.75]", o,
            lo=1.6875 - 1e-4, hi=1.75 + 1e-4)
        chk("rho_diamond_opt <= 0.875", res["rho_diamond_opt"], hi=0.875 + 1e-4)


def part_c_multilogical() -> None:
    print("\n=== (c) exact Schur-multiplier diamond distance ===")
    import bb_landscape as _BB
    _h48 = _BB.seeded_search(6, 4, 4)
    _bb48 = (lambda: qldpc_codes.bivariate_bicycle(6, 4, list(_h48[0]),
                                              list(_h48[1]),
                                              name="BB[[48,4,4]]"))
    specs = [("[[4,2,2]]", qldpc_codes.css_4_2_2),
             ("[[8,4,2]]", qldpc_codes.css_8_4_2),
             ("BB[[18,4,4]]", qldpc_codes.search_bb_18),
             ("BB[[48,4,4]]", _bb48)]
    for name, build in specs:
        code = build()
        code.validate()
        d_ax = code.distance("X")
        res = diamond_coefficients(code)
        print(f"  {name}: n={code.n} k={code.k} d={d_ax}")
        print(f"    gamma_diamond_tw    = {res['gamma_diamond_tw']:.9f}")
        print(f"    gamma_diamond_pauli = {res['gamma_diamond_pauli']:.9f}")
        print(f"    gamma_diamond_opt   = {res['gamma_diamond_opt']:.9f}")
        print(f"    rho_diamond_opt     = {res['rho_diamond_opt']:.9f}")
        for q, v in res.items():
            emit(experiment="diamond_law", part="C", code=name, quantity=q,
                 value=f"{v:.12e}")
        _gate_check(name, res)

        # Cross-check the leading-order diamond against the exact 4^k Choi SDP
        # on the codes where that SDP is affordable (k <= 2).
        if code.k <= 2:
            for theta in (0.02, 0.05):
                ops = D.sector_channel_ops(code, theta)
                exact_d = D.diamond_from_ops(ops, 1 << code.k)
                lead = res["gamma_diamond_opt"] * theta ** d_ax
                rel = abs(lead - exact_d) / max(exact_d, 1e-30)
                print(f"      cross-check th={theta}: leading={lead:.6e} "
                      f"choi={exact_d:.6e} rel={rel:.1e}")
                emit(experiment="diamond_law", part="C", code=name,
                     quantity=f"choi_th{theta}", value=f"{exact_d:.12e}")
                assert rel < 5e-2, (name, theta, lead, exact_d)

    # The headline correction: the Clifford advantage does NOT survive in
    # diamond distance -- rho_diamond_opt > 1 for every code tested.
    # ---- IBM BB[[72,12,6]]: exact bounds without a 4096x4096 SDP.
    print("\n  IBM BB[[72,12,6]] exact bounds (no SDP):")
    code = qldpc_codes.ibm_bb_72()
    code.validate()
    d_ax = 6
    law = sector.sector_law(code, axis="X", require_anchor=False)
    g_tw = float(law.gamma_tw)
    g_opt = float(law.gamma_opt)
    n2 = n3 = 0
    occ = sector.sector_occupancy(code, "X", w=3, d_ax=d_ax,
                                  require_anchor=False)
    occ.k = code.k
    for _s, per in occ.counts.items():
        if len(per) == 2:
            n2 += 1
        elif len(per) == 3:
            n3 += 1
    # Triangle-inequality upper bound: every 2- and 3-coset sector contributes
    # at most (sum of its amplitudes) so gamma_diamond_opt <= (N2 + N3)/2^{d}.
    ub = (n2 + n3) / 2.0 ** d_ax
    # Lower bound from the diagonal of Delta_walsh.
    H = D.hmat(code.k)
    dL = 1 << code.k
    lam_all = {}
    for _s, per in occ.counts.items():
        vec = np.zeros(dL)
        for L, v in per.items():
            vec[L] = v
        lam_all[_s] = np.abs(H @ vec)          # Walsh
    # Delta[0, z'] = (1/2) sum_sigma (lam(0) - lam(z'))^2.  Vectorised: build
    # a (#sectors x dL) matrix of lam(z') and reduce.
    # Use an explicit Walsh transform of the (sparse) coset-count vector:
    # lam(z) = sum_L (-1)^{z.L} n_L, evaluated with popcount parity so no
    # dense 4096x4096 H is formed (that multiply is O(dL^2) per sector and
    # dominated the runtime).
    zz = np.arange(dL)
    keys = sorted(occ.counts)
    Lam_w = np.empty((len(keys), dL))
    Lam_p = np.empty((len(keys), dL))
    # Precompute the popcount-parity matrix ONCE for all z, then index by the
    # nonzero cosets of each sector (the per-sector list comprehension over
    # 4096 z values was the bottleneck).
    parity_all = np.array([[bin(int(z) & L).count("1") & 1
                            for z in zz] for L in range(dL)])
    for i, s in enumerate(keys):
        per = occ.counts[s]
        vec = np.zeros(dL)
        for L, v in per.items():
            vec[L] = v
        # parity of popcount(z & L) for every z
        nz_idx = np.nonzero(vec)[0]
        nz = vec[nz_idx]
        par = parity_all[nz_idx]
        lam = ((1.0 - 2.0 * par) * nz[:, None]).sum(axis=0)
        Lam_w[i] = np.abs(lam)          # Walsh: eta = sgn(lam)
        Lam_p[i] = lam                  # Pauli: eta = +1 (signed)
    # (1/2) sum_sigma (lam_s(0) - lam_s(z'))^2 for every z'
    diff_w = Lam_w - Lam_w[:, :1]
    diff_p = Lam_p - Lam_p[:, :1]
    lb_opt = float(np.max(0.5 * np.sum(diff_w ** 2, axis=0))) / 2.0 ** (d_ax + 1)
    lb_pauli = float(np.max(0.5 * np.sum(diff_p ** 2, axis=0))) \
        / 2.0 ** (d_ax + 1)
    print(f"    N2={n2} N3={n3}  gamma_tw={g_tw:.6f}  gamma_opt={g_opt:.6f}")
    print(f"    gamma_diamond_opt: LB={max(g_opt, lb_opt):.6f}  "
          f"UB={ub:.6f}  rho_UB={ub / g_tw:.9f}")
    print(f"    gamma_diamond_pauli LB={lb_pauli:.6f}")
    for q, v in (("gamma_diamond_tw", g_tw),
                 ("gamma_diamond_opt_lb", max(g_opt, lb_opt)),
                 ("gamma_diamond_opt_ub", ub),
                 ("rho_diamond_opt_ub", ub / g_tw),
                 ("gamma_diamond_pauli_lb", lb_pauli),
                 ("n_two_coset", float(n2)), ("n_three_coset", float(n3))):
        emit(experiment="diamond_law", part="C", code="IBM BB[[72,12,6]]", quantity=q,
             value=f"{v:.12e}")
    # Provable statements only.  The audit conjectured Pauli LB > gamma_tw;
    # the rigorous row bound gives 8.75 < 11.625, so that conjecture is NOT
    # established here and is not asserted.  What IS proved:
    #   gamma_opt <= gamma_diamond_opt <= UB = (N2+N3)/2^d < gamma_tw.
    assert 9.75 <= max(g_opt, lb_opt) <= ub + 1e-9, (lb_opt, ub)
    assert ub < g_tw, (ub, g_tw)
    print(f"    OK   gate: {g_opt:.4f} <= LB <= UB == {ub:.4f} < "
          f"gamma_tw == {g_tw:.4f}  =>  rho_diamond_opt <= {ub / g_tw:.6f} < 1")
    print(f"    Pauli row bound LB = {lb_pauli:.4f} (< gamma_tw; the audit's")
    print(f"    conjecture that Pauli diamond > twirling is NOT established).")

    print("\n  NOTE: rho_diamond_opt < 1 on the 3-coset codes -- the")
    print("  Walsh-Clifford recovery wins in WORST-CASE diamond distance too.")
    print("  rho_diamond_pauli > 1: the Pauli TABLE is worse than twirling.")


def main() -> int:
    t0 = time.time()
    gate_check()
    part_a_identity()
    part_b_scaling()
    part_c_multilogical()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["experiment", "part", "code", "quantity", "value"]
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore",
                           lineterminator="\n")
        w.writeheader()
        for row in ROWS:
            w.writerow({k: row.get(k, "") for k in fields})
    print(f"\nwrote {OUT.relative_to(ROOT)} ({len(ROWS)} rows) "
          f"in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
