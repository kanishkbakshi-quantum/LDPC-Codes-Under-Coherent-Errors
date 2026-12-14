""": exact mixed coherent + stochastic noise law.

Noise model on each qubit:

    E_{p,theta}(rho) = (1-p) U_j(theta) rho U_j(theta)^dag
                       + p X_j U_j(theta) rho U_j(theta)^dag X_j,

with s = sin(theta/2) and p_tot = p + s^2, coherence fraction
f = s^2 / p_tot in [0, 1].

Exact leading-order theorem for odd d_ax = 2w - 1 CSS codes (all +1 signs,
even-weight stabilisers):

    1 - F(p, theta) = sum_{r=0}^{w} C_r p^r s^{2(w-r)} + O(p_tot^{w+1}),
    C_r = sum_{|F|=r} sum_sigma n_sigma(F)^2,
    rho^(r) = C_r / [C(w, r) C_w],
    (1 - F) / (1 - F_tw) = sum_{r=0}^{w} C(w, r) (1-f)^r f^{w-r} rho^(r).

STEP 2A validates the law against the exact channel (all 2^n stochastic
patterns, exact coherent branch loss) before STEP 2B applies it to larger
codes.  Every assertion is a hard failure, never a warning.
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from csl import qldpc_codes, dense_mixed, mixed  # noqa: E402

OUT = ROOT / "data" / "mixed_noise.csv"
SEED = 20261208

ROWS: list[dict] = []


def emit(**kw) -> None:
    ROWS.append(kw)


def check(label: str, got: float, want: float, tol: float) -> None:
    err = abs(got - want) / max(abs(want), 1e-300)
    status = "OK  " if err <= tol else "FAIL"
    print(f"  {status} {label}: got {got:.12g} want {want:.12g} "
          f"(rel err {err:.2e}, tol {tol:.0e})")
    if err > tol:
        raise AssertionError(f"{label}: {got} != {want} (rel err {err:.3e})")


def theta_from(p_tot: float, f: float) -> tuple[float, float]:
    """Return (p, theta) for a given total error probability and coherence f."""
    s2 = f * p_tot
    p = (1.0 - f) * p_tot
    theta = 2.0 * math.asin(math.sqrt(s2))
    return p, theta


def law_infidelity(law: mixed.MixedLaw, p: float, theta: float) -> float:
    """sum_r C_r p^r s^{2(w-r)}."""
    s2 = math.sin(theta / 2.0) ** 2
    total = 0.0
    for r in range(law.w + 1):
        total += law.C[r] * p ** r * s2 ** (law.w - r)
    return total


def validate_against_dense(code, axis: str, p_tot: float, f: float,
                           tol: float, label: str) -> float:
    """Compare the C_r law with the independent dense oracle.

    The law is the leading term of an expansion in p_tot, so
    dense(p_tot) / law(p_tot) = 1 + a p_tot + O(p_tot^2).  We therefore
    Richardson-extrapolate the *ratio* linearly in p_tot
    (2 r(p/2) - r(p) = 1 + O(p^2)) and assert it against 1.  The raw ratio is
    also reported so the O(p_tot) tail is visible rather than hidden.
    """
    law = mixed.mixed_law(code, axis=axis)
    ratios = []
    raws = []
    for scale in (1.0, 0.5):
        pt = p_tot * scale
        s2 = f * pt
        p = (1.0 - f) * pt
        theta = 2.0 * math.asin(math.sqrt(s2))
        d = dense_mixed.dense_mixed_infidelity(code, p, theta, axis=axis)
        pred = law_infidelity(law, p, theta)
        ratios.append(d / pred)
        raws.append(d)
    extrap = 2.0 * ratios[1] - ratios[0]
    check(f"{label} f={f} (raw ratio, O(p_tot) tail)", ratios[0], 1.0, 1e-2)
    check(f"{label} f={f} (Richardson in p_tot)", extrap, 1.0, tol)
    emit(experiment="mixed_noise", code=code.name, axis=axis,
         quantity=f"dense_raw_f{f}", value=f"{raws[0]:.12e}")
    emit(experiment="mixed_noise", code=code.name, axis=axis,
         quantity=f"dense_ratio_f{f}", value=f"{ratios[0]:.12e}")
    emit(experiment="mixed_noise", code=code.name, axis=axis,
         quantity=f"dense_richardson_f{f}", value=f"{extrap:.12e}")
    return extrap


# ------------------------------------------------------------------ STEP 2A
def step_2a_rep3() -> None:
    print("=== STEP 2A.1: rep3 ([[3,1,3]] X-axis) ===")
    code = qldpc_codes.repetition(3)
    code.validate()
    law = mixed.mixed_law(code, axis="X")
    print(f"  C = {law.C}  C_w = {law.C_w}  rho = "
          f"{[float(x) for x in law.rho]}")
    for r in range(law.w + 1):
        check(f"rep3 rho^({r})", float(law.rho[r]), 1.0, 1e-15)
        emit(experiment="mixed_noise", code="rep3", axis="X", quantity=f"rho_{r}",
             value=f"{float(law.rho[r]):.12f}")
        emit(experiment="mixed_noise", code="rep3", axis="X", quantity=f"C_{r}",
             value=str(law.C[r]))
    emit(experiment="mixed_noise", code="rep3", axis="X", quantity="C_w",
         value=str(law.C_w))

    p_tot = 1e-4
    for f in (0.0, 0.5, 1.0):
        validate_against_dense(code, "X", p_tot, f, 1e-5, "rep3")


def step_2a_steane() -> None:
    print("=== STEP 2A.2: Steane ([[7,1,3]]) ===")
    code = qldpc_codes.steane()
    code.validate()
    law = mixed.mixed_law(code, axis="X")
    print(f"  C = {law.C}  C_w = {law.C_w}  rho = "
          f"{[float(x) for x in law.rho]}")
    want = [3.0, 1.0, 1.0]
    for r in range(law.w + 1):
        check(f"Steane rho^({r})", float(law.rho[r]), want[r], 1e-15)
        emit(experiment="mixed_noise", code="Steane", axis="X", quantity=f"rho_{r}",
             value=f"{float(law.rho[r]):.12f}")
        emit(experiment="mixed_noise", code="Steane", axis="X", quantity=f"C_{r}",
             value=str(law.C[r]))
    emit(experiment="mixed_noise", code="Steane", axis="X", quantity="C_w",
         value=str(law.C_w))

    p_tot = 1e-4
    for f in (0.0, 0.2, 0.5, 0.8, 1.0):
        validate_against_dense(code, "X", p_tot, f, 1e-4, "Steane")
        ratio = mixed.mixed_ratio(law, f)
        check(f"Steane ratio 1+2f^2 f={f}", ratio, 1.0 + 2.0 * f * f, 1e-14)


def step_2a_surface3() -> None:
    print("=== STEP 2A.3: rotated surface d=3 ([[9,1,3]]) ===")
    code = qldpc_codes.rotated_surface(3)
    code.validate()
    law = mixed.mixed_law(code, axis="X")
    print(f"  C = {law.C}  C_w = {law.C_w}  rho = "
          f"{[float(x) for x in law.rho]}")
    for r in range(law.w + 1):
        emit(experiment="mixed_noise", code="surface3", axis="X", quantity=f"rho_{r}",
             value=f"{float(law.rho[r]):.12f}")
        emit(experiment="mixed_noise", code="surface3", axis="X", quantity=f"C_{r}",
             value=str(law.C[r]))
    emit(experiment="mixed_noise", code="surface3", axis="X", quantity="C_w",
         value=str(law.C_w))
    print(f"  rho^(1) = {float(law.rho[1]):.6f} > 1: "
          f"{float(law.rho[1]) > 1}  (weight-2 boundary stabilisers)")

    p_tot = 1e-4
    for f in (0.0, 0.2, 0.5, 0.8, 1.0):
        validate_against_dense(code, "X", p_tot, f, 1e-4, "surface3")


# ------------------------------------------------------------------ STEP 2B
def step_2b_table() -> None:
    print("=== STEP 2B.1: exact C_r / rho^(r) table ===")
    specs = [
        ("surface5", lambda: qldpc_codes.rotated_surface(5), "X"),
        ("colour3", lambda: qldpc_codes.colour_666(3), "X"),
        ("colour5", lambda: qldpc_codes.colour_666(5), "X"),
        ("shor_z", qldpc_codes.shor_z, "Z"),
        ("hamming15", lambda: qldpc_codes.quantum_hamming(4), "X"),
    ]
    for name, build, axis in specs:
        t0 = time.time()
        code = build()
        code.validate()
        law = mixed.mixed_law(code, axis=axis)
        print(f"  {name} (n={code.n}, d_{axis}={law.d_ax}, w={law.w}): "
              f"C={law.C} C_w={law.C_w} "
              f"rho={[round(float(x), 6) for x in law.rho]} "
              f"[{time.time() - t0:.2f}s]")
        for r in range(law.w + 1):
            emit(experiment="mixed_noise", code=name, axis=axis, quantity=f"rho_{r}",
                 value=f"{float(law.rho[r]):.12f}")
            emit(experiment="mixed_noise", code=name, axis=axis, quantity=f"C_{r}",
                 value=str(law.C[r]))
        emit(experiment="mixed_noise", code=name, axis=axis, quantity="C_w",
             value=str(law.C_w))
        emit(experiment="mixed_noise", code=name, axis=axis, quantity="d_ax",
             value=str(law.d_ax))
        if name == "hamming15":
            for r in range(law.w + 1):
                check(f"hamming15 rho^({r})", float(law.rho[r]), 1.0, 1e-15)


def step_2b_sweep() -> None:
    print("=== STEP 2B.2: coherence-fraction sweep ===")
    specs = [
        ("Steane", qldpc_codes.steane, "X"),
        ("surface3", lambda: qldpc_codes.rotated_surface(3), "X"),
        ("surface5", lambda: qldpc_codes.rotated_surface(5), "X"),
        ("colour5", lambda: qldpc_codes.colour_666(5), "X"),
        ("shor_z", qldpc_codes.shor_z, "Z"),
        ("hamming15", qldpc_codes.quantum_hamming, "X"),
    ]
    fs = [round(0.1 * i, 1) for i in range(11)]
    for name, build, axis in specs:
        code = build()
        law = mixed.mixed_law(code, axis=axis)
        for f in fs:
            ratio = mixed.mixed_ratio(law, f)
            emit(experiment="mixed_noise", code=name, axis=axis, quantity=f"ratio_f{f:.1f}",
                 value=f"{ratio:.12f}")
        print(f"  {name}: ratio(f) = "
              + " ".join(f"{mixed.mixed_ratio(law, f):.4f}" for f in fs))


def main() -> int:
    t0 = time.time()
    np.random.default_rng(SEED)
    step_2a_rep3()
    step_2a_steane()
    step_2a_surface3()
    step_2b_table()
    step_2b_sweep()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["experiment", "code", "axis", "quantity", "value", "extra"]
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for row in ROWS:
            w.writerow(row)
    print(f"\nwrote {OUT} ({len(ROWS)} rows) in {time.time() - t0:.1f} s")
    print("all validations passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
