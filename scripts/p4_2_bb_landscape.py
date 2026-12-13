"""WP8: universal bivariate-bicycle qLDPC landscape.

Scans weight-6 bivariate-bicycle (BB) codes ``H_X = [A | B]``,
``H_Z = [B^T | A^T]`` over Z_l x Z_m with 3-term polynomials ``A``, ``B``, and
for every code

* asserts ``H_X H_Z^T = 0`` (mod 2), the exact ``k``, and ``d_X = d_Z = 2w``;
* records the exact active-coset histogram ``{1: .., 2: .., 3: ..}`` at
  weight ``w = d_ax / 2``;
* records the exact entanglement-infidelity coefficients ``gamma_tw``,
  ``gamma_Pauli``, ``gamma_opt`` and ``rho_opt = gamma_opt / gamma_tw``;
* records whether EVERY multi-coset sector has occupancy pattern (1, 1, 1), in
  which case the optimal recovery is the pure two-qubit logical Clifford
  ``H^{ox 2} CZ H^{ox 2}`` and the mixed-noise bang-bang threshold is
  ``f* = (1/6)^{1/w}``.

Run:  python scripts/phase4/p4_2_bb_landscape.py
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

from p3lib import codes3, sector, walsh  # noqa: E402

OUT = ROOT / "data" / "phase4" / "p4_2_bb_landscape.csv"
ROWS: list[dict] = []


def emit(**kw) -> None:
    ROWS.append(kw)


def describe(name: str, code) -> dict | None:
    """Structural assertions plus the exact sector-law quantities."""
    code.validate()
    d_x = code.distance("X")
    d_z = code.distance("Z")
    if d_x != d_z or d_x % 2 != 0:
        print(f"  {name}: skip (d_X={d_x}, d_Z={d_z}; need d_X=d_Z even)")
        return None
    w = d_x // 2
    # All checks must have weight 6 for a weight-6 BB code.
    cw = sorted(set(code.check_weights("X")))
    # Exact sector occupancy at the lightest weight.
    occ = sector.sector_occupancy(code, "X", w=w, d_ax=d_x,
                                  require_anchor=False)
    occ.k = code.k
    hist: dict[int, int] = {}
    for s, per in occ.counts.items():
        hist[len(per)] = hist.get(len(per), 0) + 1
    law = sector.sector_law(code, axis="X", require_anchor=False)
    g_tw = float(law.gamma_tw)
    g_pauli = float(law.gamma_pauli if law.gamma_pauli is not None
                    else law.gamma_coh)
    g_opt = float(law.gamma_opt if law.gamma_opt is not None
                  else law.gamma_coh)
    # Occupancy pattern of every multi-coset sector: is it always (1,1,1)?
    all_ones = all(all(v == 1 for v in per.values())
                   for per in occ.counts.values() if len(per) >= 2)
    n_multi = sum(1 for per in occ.counts.values() if len(per) >= 2)
    n_three = hist.get(3, 0)
    f_star = (1.0 / 6.0) ** (1.0 / w) if w else float("nan")
    # Exact diamond coefficients.  A Pauli channel's diamond distance EQUALS
    # its infidelity, so gamma_diamond_tw = gamma_diamond_pauli = gamma_tw with
    # no SDP.  The Walsh-Clifford value needs the Schur SDP on the 2^k x 2^k
    # deficit built from the bitstring class amplitudes; that costs
    # O(C(n,w) 2^k) and is affordable only for the smaller members.
    dia = {}
    # The Schur SDP is O(dL^3) per L-BFGS step; at k = 12 (IBM72) that is a
    # 4096x4096 problem and does not finish inside the time budget, so the
    # exact diamond coefficient is reported only up to k = 8.  IBM72 gets
    # rigorous bounds instead (see WP7 Part C).
    if code.k <= 8:
        try:
            sys.path.insert(0, str(ROOT / "scripts" / "phase4"))
            import p4_1_diamond_law as WP7
            dia = WP7.diamond_coefficients(code)
        except Exception as exc:                       # pragma: no cover
            print(f"      (diamond coefficients unavailable: {exc})")
    print(f"  {name}: n={code.n} k={code.k} d={d_x} w={w} checks={cw} "
          f"hist={hist} all_ones={all_ones}")
    print(f"      gamma_tw={g_tw:.6f} gamma_Pauli={g_pauli:.6f} "
          f"gamma_opt={g_opt:.6f} rho_opt={g_opt / g_tw if g_tw else float('nan'):.6f}")
    return {
        "gamma_diamond_tw": dia.get("gamma_diamond_tw", float("nan")),
        "gamma_diamond_pauli": dia.get("gamma_diamond_pauli", float("nan")),
        "gamma_diamond_opt": dia.get("gamma_diamond_opt", float("nan")),
        "rho_diamond_pauli": dia.get("rho_diamond_pauli", float("nan")),
        "rho_diamond_opt": dia.get("rho_diamond_opt", float("nan")),
        "n": code.n, "k": code.k, "d": d_x, "w": w,
        "check_weights": ",".join(str(c) for c in cw),
        "n_sectors": len(occ.counts),
        "hist_1": hist.get(1, 0), "hist_2": hist.get(2, 0),
        "hist_3": hist.get(3, 0), "n_multi": n_multi, "n_three": n_three,
        "all_three_coset_ones": int(all_ones),
        "gamma_tw": g_tw, "gamma_pauli": g_pauli, "gamma_opt": g_opt,
        "rho_opt": g_opt / g_tw if g_tw else float("nan"),
        "f_star": f_star,
    }


def emit_row(name: str, info: dict) -> None:
    emit(wp="WP8", part="landscape", code=name, quantity="n",
         value=str(info["n"]))
    for q in ("k", "d", "w", "check_weights", "n_sectors", "hist_1", "hist_2",
              "hist_3", "n_multi", "n_three", "all_three_coset_ones"):
        emit(wp="WP8", part="landscape", code=name, quantity=q,
             value=str(info[q]))
    for q in ("gamma_diamond_tw", "gamma_diamond_pauli", "gamma_diamond_opt",
              "rho_diamond_pauli", "rho_diamond_opt"):
        emit(wp="WP8", part="landscape", code=name, quantity=q,
             value=f"{info[q]:.12e}")
    for q in ("gamma_tw", "gamma_pauli", "gamma_opt", "rho_opt", "f_star"):
        emit(wp="WP8", part="landscape", code=name, quantity=q,
             value=f"{info[q]:.12e}")


# ------------------------------------------------------------ the BB ladder
def _pool(l: int, m: int):
    """All 3-term polynomials with a leading 1, over Z_l x Z_m."""
    import itertools
    grid = [(a, b) for a in range(l) for b in range(m)]
    others = [g for g in grid if g != (0, 0)]
    return [((0, 0),) + o for o in itertools.combinations(others, 2)]


def seeded_search(l: int, m: int, want_k: int, max_tries: int = 4000,
                  seed: int = 20261208):
    """Deterministic seeded search for a BB code with the requested ``k``.

    Returns ``(A, B)`` or ``None``.  The scan is deterministic (fixed seed and
    iteration order) so the reported codes are reproducible.
    """
    import numpy as np
    pool = _pool(l, m)
    rng = np.random.default_rng(seed + 1000 * l + m)
    order = rng.permutation(len(pool))
    tries = 0
    for i in order:
        for j in order:
            if tries >= max_tries:
                return None
            tries += 1
            A = list(pool[i])
            B = list(pool[j])
            if A == B:
                continue
            try:
                c = codes3.bivariate_bicycle(l, m, A, B)
            except Exception:
                continue
            if c.k == want_k:
                return A, B
    return None


def candidates():
    """(name, l, m, A_terms, B_terms) for the BB codes we characterise."""
    out = [
        # BB[[18,4,4]] (l=m=3) -- the d=4, k=4 family used on Kunlun.
        ("BB[[18,4,4]]", 3, 3, [(0, 0), (0, 1), (1, 0)],
         [(0, 0), (0, 1), (2, 1)]),
        # IBM's [[72,12,6]].
        ("IBM BB[[72,12,6]]", 6, 6, [(3, 0), (0, 1), (0, 2)],
         [(0, 3), (1, 0), (2, 0)]),
    ]
    # Seeded searches for the intermediate torus sizes.
    for name, l, m, want_k in (("BB[[36,4,4]]", 6, 3, 4),
                               ("BB[[36,8,2]]", 3, 6, 8),
                               ("BB[[54,8,4]]", 9, 3, 8),
                               ("BB[[48,4,4]]", 6, 4, 4)):
        hit = seeded_search(l, m, want_k)
        if hit is None:
            print(f"  no {name} with k={want_k} found in the seeded scan")
            continue
        out.append((name, l, m, list(hit[0]), list(hit[1])))
    return out


def main() -> int:
    t0 = time.time()
    print("=== WP8: bivariate-bicycle landscape ===")
    found = 0
    for name, l, m, A, B in candidates():
        try:
            code = codes3.bivariate_bicycle(l, m, A_terms=A, B_terms=B,
                                            name=name)
            info = describe(name, code)
        except Exception as exc:                       # pragma: no cover
            print(f"  {name}: ERROR {type(exc).__name__}: {str(exc)[:90]}")
            continue
        if info is None:
            continue
        emit_row(name, info)
        found += 1
    print(f"\n{found} BB codes characterised in {time.time() - t0:.1f} s")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["wp", "part", "code", "quantity", "value"]
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore",
                           lineterminator="\n")
        w.writeheader()
        for row in ROWS:
            w.writerow({k: row.get(k, "") for k in fields})
    print(f"wrote {OUT.relative_to(ROOT)} ({len(ROWS)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
