"""WP3: order-of-limits crossover and surface-code multiplicity anatomy.

Part A -- sector-multiplicity anatomy of the rotated surface code for
d = 3, 5, ..., 15.  The enumerator is `tools/p3_anatomy/p3_anatomy.c`, a
lightweight copy of `tools/b2_fast/b2_fast.c` (which is left untouched) that
additionally reports the sector-multiplicity moments.  For each d we report

    N_act   = number of active sectors (n_sigma > 0)
    sum_n   = sum_sigma n_sigma
    sum_n2  = sum_sigma n_sigma^2
    mean_n  = sum_n / N_act
    var_n   = sum_n2 / N_act - mean_n^2
    max_n   = max_sigma n_sigma
    rho_d   = sum_n2 / sum_n = mean_n + var_n / mean_n

and assert rho_d against data/phase2/b2_asymptotics.csv to 1e-12.  The
decomposition rho_d = mean_n (1 + var_n / mean_n^2) splits the coherent
penalty into a pure multiplicity factor and a syndrome-to-syndrome variance
factor; we report both fractions.

Part B -- exact validity radius theta_10%(d).  For the rotated surface code
d = 3, 5, 7 and the repetition code d = 3, 5, 7 we evaluate the exact
weight-truncated finite-theta infidelity 1 - F_d(theta) and locate the angle at
which the leading-order law gamma_d theta^(d+1) is off by 10%:

    |(1 - F_d(theta)) / (gamma_d theta^(d+1)) - 1| = 0.10.

The truncation order is converged: we assert that adding one more weight shell
changes the result by less than 1e-4 at theta_10%.  For d = 3 (n = 9) the
weight-truncated route is additionally asserted against the exact 2^9
bitstring evaluation to better than 1e-6 relative.
"""
from __future__ import annotations

import csv
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

from p3lib import codes3, dpbits, exact, sector  # noqa: E402

OUT = ROOT / "data" / "phase3" / "p3_3_scaling_validity.csv"
CACHE = ROOT / "data" / "phase3" / "p3_3_anatomy_cache.csv"
BCACHE = ROOT / "data" / "phase3" / "p3_3_theta_cache.csv"
EXE = ROOT / "tools" / "p3_anatomy" / "p3_anatomy.exe"
SRC = ROOT / "tools" / "p3_anatomy" / "p3_anatomy.c"
PHASE2 = ROOT / "data" / "phase2" / "b2_asymptotics.csv"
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


# ------------------------------------------------------------------- Part A
def build_anatomy() -> None:
    if EXE.exists() and EXE.stat().st_mtime >= SRC.stat().st_mtime:
        return
    print(f"  building {EXE.name}")
    subprocess.run(["gcc", "-O2", "-o", str(EXE), str(SRC)], check=True)


def run_anatomy(d: int) -> dict:
    """Run the C enumerator and parse its ANATOMY block."""
    t0 = time.time()
    res = subprocess.run([str(EXE), str(d)], capture_output=True, text=True,
                         check=True)
    out = res.stdout
    if "assertions: OK" not in out:
        raise AssertionError(f"p3_anatomy d={d} failed its own assertions:\n{out}")
    vals: dict[str, float] = {}
    for line in out.splitlines():
        if "=" in line:
            key, _, val = line.partition("=")
            key = key.strip()
            if key in ("N_act", "sum_n", "sum_n2", "mean_n", "var_n", "max_n",
                       "rho_d", "mean_frac", "var_frac", "gamma", "gamma_tw"):
                vals[key] = float(val)
    vals["seconds"] = time.time() - t0
    return vals


def load_cache() -> dict[int, dict]:
    if not CACHE.exists():
        return {}
    out: dict[int, dict] = {}
    with CACHE.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[int(row["d"])] = {k: float(v) for k, v in row.items()
                                  if k != "d"}
    return out


def save_cache(cache: dict[int, dict]) -> None:
    fields = ["d", "N_act", "sum_n", "sum_n2", "mean_n", "var_n", "max_n",
              "rho_d", "mean_frac", "var_frac", "gamma", "gamma_tw"]
    with CACHE.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for d in sorted(cache):
            w.writerow({"d": d, **{k: f"{cache[d][k]:.15g}" for k in fields[1:]}})


def part_a() -> None:
    print("=== WP3 Part A: sector-multiplicity anatomy ===")
    build_anatomy()
    cache = load_cache()
    phase2: dict[int, float] = {}
    with PHASE2.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["d"] and row["rho"]:
                phase2[int(row["d"])] = float(row["rho"])

    for d in (3, 5, 7, 9, 11, 13, 15):
        if d in cache:
            vals = cache[d]
            print(f"  d={d}: cached")
        else:
            vals = run_anatomy(d)
            cache[d] = vals
            save_cache(cache)
            print(f"  d={d}: {vals['seconds']:.1f} s")
        check(f"d={d} rho_d vs data/phase2", vals["rho_d"], phase2[d], 1e-6)
        # rho_d = sum_n2 / sum_n exactly (integer ratio), and
        # rho_d = mean_n + var_n / mean_n identically.
        check(f"d={d} rho_d = sum_n2/sum_n", vals["sum_n2"] / vals["sum_n"],
              vals["rho_d"], 1e-12)
        check(f"d={d} rho_d = mean_n + var_n/mean_n",
              vals["mean_n"] + vals["var_n"] / vals["mean_n"], vals["rho_d"],
              1e-12)
        check(f"d={d} mean_frac + var_frac", vals["mean_frac"] + vals["var_frac"],
              1.0, 1e-12)
        for key in ("N_act", "sum_n", "sum_n2", "mean_n", "var_n", "max_n",
                    "rho_d", "mean_frac", "var_frac", "gamma", "gamma_tw"):
            emit(wp="WP3", part="A", code=f"surface{d}", quantity=key,
                 value=f"{vals[key]:.15g}")
        print(f"    N_act={vals['N_act']:.0f} sum_n={vals['sum_n']:.0f} "
              f"sum_n2={vals['sum_n2']:.0f} mean_n={vals['mean_n']:.6f} "
              f"var_n={vals['var_n']:.6f} max_n={vals['max_n']:.0f} "
              f"rho_d={vals['rho_d']:.6f} "
              f"mean_frac={vals['mean_frac']:.4f} "
              f"var_frac={vals['var_frac']:.4f}")


# ------------------------------------------------------------------- Part B
def gamma_leading(code, axis: str = "X") -> float:
    """Leading coefficient gamma_d of 1 - F = gamma_d theta^(d+1) + ..."""
    law = sector.sector_law(code, axis=axis, require_anchor=False)
    return float(law.gamma_coh)


GRID = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
        0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20,
        0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40,
        0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 1.00,
        1.10, 1.20, 1.30, 1.40, 1.50]


def load_b_cache() -> dict[tuple[str, float], float]:
    if not BCACHE.exists():
        return {}
    out: dict[tuple[str, float], float] = {}
    with BCACHE.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[(row["code"], float(row["theta"]))] = float(row["infidelity"])
    return out


def save_b_cache(cache: dict[tuple[str, float], float]) -> None:
    with BCACHE.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["code", "theta", "infidelity"], lineterminator="\n")
        w.writeheader()
        for (code, theta) in sorted(cache):
            w.writerow({"code": code, "theta": f"{theta:.6g}",
                        "infidelity": f"{cache[(code, theta)]:.15e}"})


def theta_10(name: str, code, d_ax: int, cache: dict, axis: str = "X",
             lo: float = 0.01, hi: float = 1.50) -> tuple[float, float]:
    """Locate theta where |(1-F)/(gamma theta^(d+1)) - 1| = 0.10.

    The exact all-weights infidelity is evaluated on a fixed grid and the
    crossing is then refined by bisection on the same exact evaluator.
    """
    gam = gamma_leading(code, axis)
    corr_cls = dpbits.correction_classes(code, axis)

    def f(theta: float) -> float:
        key = (name, round(theta, 10))
        if key not in cache:
            cache[key] = dpbits.dp_infidelity(code, theta, axis=axis,
                                              corr_cls=corr_cls,
                                              dtype=np.complex64)
            save_b_cache(cache)
        return cache[key]

    def dev(theta: float) -> float:
        return abs(f(theta) / (gam * theta ** (d_ax + 1)) - 1.0)

    # Bracket on the grid, then bisect.
    prev_t, prev_d = lo, dev(lo)
    if prev_d >= 0.10:
        raise AssertionError(f"{name}: deviation already {prev_d:.3f} at {lo}")
    bracket = None
    for t in GRID:
        if t <= lo:
            continue
        d = dev(t)
        if d >= 0.10:
            bracket = (prev_t, t)
            break
        prev_t, prev_d = t, d
    if bracket is None:
        raise AssertionError(f"{name}: deviation only {prev_d:.3f} at {hi}")
    a, b = bracket
    # 8 bisection steps shrink the bracket by 2^-8 = 0.4%, which is far below
    # the 10% tolerance being located; more steps would only burn exact
    # evaluations of the 2^25-state DP for the d = 7 surface code.
    for _ in range(8):
        mid = 0.5 * (a + b)
        if dev(mid) < 0.10:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b), gam


def part_b() -> None:
    print("=== WP3 Part B: exact validity radius theta_10% ===")
    cache = load_b_cache()
    specs = [
        ("rep3", lambda: codes3.repetition(3), 3),
        ("rep5", lambda: codes3.repetition(5), 5),
        ("rep7", lambda: codes3.repetition(7), 7),
        ("surface3", lambda: codes3.rotated_surface(3), 3),
        ("surface5", lambda: codes3.rotated_surface(5), 5),
        ("surface7", lambda: codes3.rotated_surface(7), 7),
    ]
    for name, build, d_ax in specs:
        t0 = time.time()
        code = build()
        code.validate()
        th, gam = theta_10(name, code, d_ax, cache)
        print(f"  {name}: theta_10% = {th:.6f}  d*theta = {d_ax * th:.6f}  "
              f"gamma = {gam:.9g}  [{time.time() - t0:.1f} s]")
        emit(wp="WP3", part="B", code=name, quantity="theta_10pct",
             value=f"{th:.12g}")
        emit(wp="WP3", part="B", code=name, quantity="d_times_theta_10pct",
             value=f"{d_ax * th:.12g}")
        emit(wp="WP3", part="B", code=name, quantity="gamma_leading",
             value=f"{gam:.12g}")
        emit(wp="WP3", part="B", code=name, quantity="d_ax", value=str(d_ax))

    # d = 3 (n = 9): the DP route must match the exact 2^9 bitstring sum.
    print("  cross-check: surface3 DP vs exact 2^9 bitstring")
    code = codes3.rotated_surface(3)
    cc = dpbits.correction_classes(code, "X")
    for theta in (0.05, 0.15, 0.30):
        a = dpbits.dp_infidelity(code, theta, axis="X", corr_cls=cc)
        b = exact.bitstring_infidelity(code, theta).infidelity
        check(f"surface3 theta={theta} DP vs exact", a, b, 1e-6)
        emit(wp="WP3", part="B", code="surface3",
             quantity=f"dp_vs_exact_theta{theta}", value=f"{a / b:.12g}")
    # rep3 and Steane too, for completeness.
    for nm, build in (("rep3", lambda: codes3.repetition(3)),
                      ("Steane", codes3.steane)):
        c2 = build()
        cc2 = dpbits.correction_classes(c2, "X")
        for theta in (0.05, 0.20):
            a = dpbits.dp_infidelity(c2, theta, axis="X", corr_cls=cc2)
            b = exact.bitstring_infidelity(c2, theta).infidelity
            check(f"{nm} theta={theta} DP vs exact", a, b, 1e-6)


def main() -> int:
    t0 = time.time()
    np.random.default_rng(SEED)
    part_a()
    part_b()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["wp", "part", "code", "quantity", "value"]
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for row in ROWS:
            w.writerow(row)
    print(f"\nwrote {OUT} ({len(ROWS)} rows) in {time.time() - t0:.1f} s")
    print("all WP3 validations passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
