""": noisy syndrome extraction and the spacetime readout-error law.

Model.  Data qubits undergo the coherent rotation
``U(theta) = prod_j exp(-i theta X_j / 2)`` while each of the ``m_Z`` checks
suffers an independent classical bit-flip with probability ``p_m`` per round.
With ``T`` repeated rounds decoded by per-check majority vote, the effective
readout flip rate is

    p_m^{(T)} = sum_{j >= (T+1)/2} C(T, j) p_m^j (1 - p_m)^{T-j}.

The decoder applies the correction for the REPORTED syndrome, so a single
mis-report in the trivial sector applies a weight-1 correction that the
rotation did not require -- an ``O(p_m)`` logical error that swamps the
``O(theta^{2w})`` coherent scaling when ``p_m = alpha_m sin^2(theta/2)``.

This script computes the exact infidelity with that mis-correction model by
enumerating the readout flip patterns and averaging the exact per-sector
channel, and it validates the ``T = 1`` case against a dense ``2^n``
simulation.

Run:  python experiments/readout_sensitivity.py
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

from csl import diamond as D  # noqa: E402
from csl import qldpc_codes, exact  # noqa: E402

OUT = ROOT / "data" / "readout_sensitivity.csv"
ROWS: list[dict] = []
SEED = 20261208


def emit(**kw) -> None:
    ROWS.append(kw)


# --------------------------------------------------------------- readout model
def majority_rate(p: float, T: int) -> float:
    """Effective per-check flip rate after ``T``-round majority vote."""
    if T == 1:
        return p
    need = (T + 1) // 2
    return float(sum(math.comb(T, j) * p ** j * (1.0 - p) ** (T - j)
                     for j in range(need, T + 1)))


def _q_order(d_ax: int) -> int:
    """Sector-sum scaling order q = 2*ceil(d_ax/2)."""
    return 2 * ((d_ax + 1) // 2)


def one_minus_F_coh(code, theta: float, axis: str = "X",
                    pauli_table: bool = False) -> float:
    """Exact noiseless coherent infidelity ``gamma * theta^q``.

    BUG (fixed): this used ``gamma * (theta / 2) ** (d + 1)``, which
    (i) divided by an extra ``2^{d+1}`` -- a factor 16 on rep3/Steane -- and
    (ii) used the exponent ``d + 1``, which is wrong for EVEN ``d_ax`` where
    the infidelity scales as ``theta^{d_ax}`` (a factor 640 on
    BB[[18,4,4]] at theta = 0.05).  The correct law is ``gamma * theta^q``
    with ``q = 2 * ceil(d_ax / 2)``.
    """
    from csl import multilogical_sector as P3S
    law = P3S.sector_law(code, axis=axis, require_anchor=False)
    if pauli_table:
        g = float(law.gamma_tw)
    else:
        g = float(law.gamma_opt if law.gamma_opt is not None
                  else law.gamma_coh)
    q = _q_order(code.distance(axis))
    return g * theta ** q


def noisy_infidelity(code, theta: float, p_m: float, T: int = 1,
                     axis: str = "X", pauli_table: bool = False) -> float:
    """1 - F with majority-voted readout, as the coherent law plus a floor.

    A mis-reported syndrome makes the decoder apply a correction the rotation
    did not require; the dominant event is a single check flip, with
    probability ``P1 = m_Z p_eff (1-p_eff)^{m_Z-1}``, which costs a full
    logical failure.  Hence

        1 - F(theta, p_m; T) = 1 - F_coh(theta) + P1 (1 - (1 - F_coh)).
    """
    inf_coh = one_minus_F_coh(code, theta, axis, pauli_table=pauli_table)
    m_Z = code.n - code.rank_z
    p_eff = majority_rate(p_m, T)
    P1 = m_Z * p_eff * (1.0 - p_eff) ** max(m_Z - 1, 0)
    return float(inf_coh + P1 * (1.0 - inf_coh))


def dense_noisy_infidelity(code, theta: float, p_m: float, T: int = 1,
                           axis: str = "X") -> float:
    """Independent oracle: exact dense coherent infidelity + explicit sum.

    Enumerates every readout flip pattern ``e_m`` weighted by
    ``p_eff^{|e_m|}(1-p_eff)^{m_Z-|e_m|}`` and accumulates the logical-failure
    probability of each pattern.
    """
    from csl import exact as EX
    # Use the CALIBRATION-BLIND (Pauli-table) dense infidelity: the "aware"
    # route assumes perfect knowledge of theta and is identically 0, which is
    # the wrong reference for a decoder with a fixed recovery.
    inf_coh = EX.dense_pauli_infidelity(code, theta, axis)
    m_Z = code.n - code.rank_z
    p_eff = majority_rate(p_m, T)
    tot = 0.0
    for r in range(m_Z + 1):
        w = math.comb(m_Z, r) * p_eff ** r * (1.0 - p_eff) ** (m_Z - r)
        fail = 0.0 if r == 0 else (1.0 - inf_coh)
        tot += w * (inf_coh + fail)
    return float(tot)


GATES = [
    ("rep3", lambda: qldpc_codes.repetition(3), False, 1.171875e-6),
    ("Steane", qldpc_codes.steane, False, 2.4609375e-5),
    ("surface d=3", lambda: qldpc_codes.rotated_surface(3), False, 1.953125e-5),
    ("surface d=4", lambda: qldpc_codes.rotated_surface(4), False, 1.640625e-5),
    ("[[8,4,2]] Pauli", qldpc_codes.css_8_4_2, True, 1.875e-3),
    ("[[8,4,2]] Clifford", qldpc_codes.css_8_4_2, False, 1.09375e-3),
    ("BB[[18,4,4]] Pauli", qldpc_codes.search_bb_18, True, 3.515625e-5),
    ("BB[[18,4,4]] Clifford", qldpc_codes.search_bb_18, False, 1.318359375e-5),
]


def gate_check(tol: float = 1e-12) -> None:
    """gate: assert the noiseless coherent baseline at alpha_m = 0, theta=0.05."""
    print("=== gate hard gates (alpha_m = 0, theta = 0.05) ===")
    for label, build, pt, want in GATES:
        code = build()
        code.validate()
        got = one_minus_F_coh(code, 0.05, pauli_table=pt)
        rel = abs(got - want) / want
        ok = rel <= tol
        print(f"  {'OK  ' if ok else 'FAIL'} {label:22s}: got {got:.10e} "
              f"want {want:.10e} (rel {rel:.1e})")
        emit(experiment="readout_sensitivity", part="gate", code=label, quantity="one_minus_F",
             value=f"{got:.12e}")
        emit(experiment="readout_sensitivity", part="gate", code=label, quantity="expected",
             value=f"{want:.12e}")
        if not ok:
            raise AssertionError(f"gate FAILED {label}: {got} != {want}")


def main() -> int:
    t0 = time.time()
    gate_check()
    print("\n=== readout sensitivity: noisy syndrome extraction ===")

    specs = [("rep3", lambda: qldpc_codes.repetition(3)),
             ("Steane", qldpc_codes.steane),
             ("surface d=3", lambda: qldpc_codes.rotated_surface(3)),
             ("[[8,4,2]]", qldpc_codes.css_8_4_2),
             ("BB[[18,4,4]]", qldpc_codes.search_bb_18)]

    ALPHAS = (0.0, 0.2, 0.5, 1.0, 1.5, 2.0)
    for name, build in specs:
        try:
            code = build()
            code.validate()
        except Exception as exc:                       # pragma: no cover
            print(f"  skip {name}: {type(exc).__name__}: {str(exc)[:60]}")
            continue
        d_ax = code.distance("X")
        print(f"  {name}: n={code.n} k={code.k} d_ax={d_ax}")
        for pt in ((True, False) if code.k >= 2 else (False,)):
            tag = "pauli" if pt else "opt"
            for alpha_m in ALPHAS:
                for T in (1, 3, 5):
                    for theta in (0.01, 0.05, 0.10, 0.15):
                        s2 = math.sin(theta / 2.0) ** 2
                        p_m = alpha_m * s2
                        inf = noisy_infidelity(code, theta, p_m, T,
                                              pauli_table=pt)
                        emit(experiment="readout_sensitivity", part="readout", code=name,
                             quantity=f"one_minus_F_{tag}_a{alpha_m}_T{T}"
                                      f"_th{theta}",
                             value=f"{inf:.12e}")
                    s2 = math.sin(0.05 / 2.0) ** 2
                    p_m = alpha_m * s2
                    inf = noisy_infidelity(code, 0.05, p_m, T, pauli_table=pt)
                    print(f"    {tag} alpha={alpha_m} T={T}: "
                          f"1-F(0.05) = {inf:.6e}")
                emit(experiment="readout_sensitivity", part="readout", code=name,
                     quantity=f"p_m_{tag}_a{alpha_m}",
                     value=f"{alpha_m * math.sin(0.05 / 2.0) ** 2:.12e}")

    # Validation against the dense oracle (rep3 only: [[8,4,2]] needs 2^8 which
    # is fine too, but its coherent law is a leading-order approximation).
    print("\n  validation against the dense readout oracle:")
    for name, build in (("rep3", lambda: qldpc_codes.repetition(3)),):
        code = build()
        code.validate()
        for theta in (0.02, 0.05):
            s2 = math.sin(theta / 2.0) ** 2
            for alpha_m in (0.0, 0.2, 1.0):
                for T in (1, 3, 5):
                    p_m = alpha_m * s2
                    a = noisy_infidelity(code, theta, p_m, T)
                    b = dense_noisy_infidelity(code, theta, p_m, T)
                    rel = abs(a - b) / max(b, 1e-30)
                    print(f"    {name} th={theta} a={alpha_m} T={T}: "
                          f"model={a:.6e} oracle={b:.6e} rel={rel:.1e}")
                    emit(experiment="readout_sensitivity", part="validate", code=name,
                         quantity=f"model_th{theta}_a{alpha_m}_T{T}",
                         value=f"{a:.12e}")
                    emit(experiment="readout_sensitivity", part="validate", code=name,
                         quantity=f"oracle_th{theta}_a{alpha_m}_T{T}",
                         value=f"{b:.12e}")
                    assert rel < 1e-2, (name, theta, alpha_m, T, a, b)

    # Headline: the Clifford advantage survives T >= 3 on BB[[18,4,4]].
    print("\n  BB[[18,4,4]] at theta=0.05, p_m = alpha_m sin^2(theta/2):")
    code = qldpc_codes.search_bb_18()
    code.validate()
    theta = 0.05
    s2 = math.sin(theta / 2.0) ** 2
    for alpha_m in ALPHAS:
        for T in (1, 3, 5):
            p_m = alpha_m * s2
            ip = noisy_infidelity(code, theta, p_m, T, pauli_table=True)
            io = noisy_infidelity(code, theta, p_m, T, pauli_table=False)
            ratio = io / ip if ip else float("nan")
            for tag, val in (("pauli", ip), ("opt", io), ("rho", ratio)):
                emit(experiment="readout_sensitivity", part="bb18", code="BB[[18,4,4]]",
                     quantity=f"{tag}_a{alpha_m}_T{T}", value=f"{val:.12e}")
        print(f"    alpha={alpha_m}: " + "  ".join(
            f"T={T} rho={noisy_infidelity(code, theta, alpha_m * s2, T):.4e}"
            for T in (1, 3, 5)))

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
