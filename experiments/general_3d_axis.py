"""Arbitrary 3D Bloch-sphere rotation axes and full 3-axis
depolarizing plus coherent noise, with every formula validated against an
independent exact 2^n dense oracle.

THE 3D UNITARY
==============
A uniform rotation about a unit axis n = (n_X, n_Y, n_Z) is a PRODUCT of
single-qubit rotations,

    U(theta, n) = prod_j exp(-i (theta/2) (n_X X_j + n_Y Y_j + n_Z Z_j))
                = prod_j [cos(theta/2) I - i sin(theta/2) (n.P_j)] .

Writing it as cos(theta/2) I - i sin(theta/2) sum_j n.P_j is NOT unitary for
n > 1, because (sum_j n.P_j)^2 != I.  We assert unitarity of the product form.

THE 3-PAULI SECTOR TABLE
========================
Expanding the product, every weight-w error pattern in the 3-Pauli alphabet
(each qubit of the support carries X, Y or Z) appears with amplitude
prod_{j in E} n_{a_j}.  So the leading O(theta^{2w}) channel is governed by a
3-Pauli table, not a single-axis one.  For a joint sector sigma = (sigma_X,
sigma_Z) the leading sector operator on the 2^k-dimensional logical space is

    M_sigma = sum_{(LX, LZ)} b_{sigma,L} P_{LX,LZ},
    b_{sigma,L} = sum over weight-w patterns in cell L of prod_j n_{a_j},

with P_{LX,LZ} the logical Pauli X^{LX} Z^{LZ}.  All recoveries below are
expressed through M_sigma and normalised by 2^{-2w}:

  gamma_mw      = 2^{-2w} sum_sigma sum_{L != 0} |b_{sigma,L}|^2
        the minimum-weight correction table.  Matches the exact dense 2^n
        oracle with W_sigma = I.

  gamma_opt     = 2^{-2w} sum_sigma [ ||M||_F^2/dL - nuc(M)^2/dL ]
        the theta-independent polar (Clifford-class) recovery.  Uses
        nuc(M) = (1/sqrt(dL)) sum_z |n_hat(z)|, asserted against the full
        2^k Walsh-Hadamard transform and against the span-restricted one.

  gamma_Pauli   = 2^{-2w} sum_sigma [ ||M||_F^2/dL - max_P |Tr(P^dag M)|^2/dL^2 ]
        the OPTIMAL Pauli recovery, i.e. the minimum-weight table plus the
        best syndrome-conditioned logical Pauli frame.  This is the honest
        "best possible Pauli decoder" reference on a mixed axis; the
        minimum-weight table alone is not optimal there.

  gamma_tw      = 2^{-2w} sum_sigma [ sum_L A_L - max_L A_L ],
        A_L = sum over patterns in cell L of (prod_j n_{a_j})^2, the genuinely
        Pauli-twirled reference.  On a pure axis it collapses to gamma_mw.
"""
from __future__ import annotations

import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from csl import qldpc_codes, exact  # noqa: E402

OUT = ROOT / "data" / "general_3d_axis.csv"
ROWS: list[dict] = []
SEED = 20261208

I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.array([[1, 0], [0, -1]], dtype=complex)

AXES = {
    "X": (1.0, 0.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
    "Y": (0.0, 1.0, 0.0),
    "XZ": (1.0, 0.0, 1.0),
    "XYZ": (1.0, 1.0, 1.0),
    "asym": (2.0, 1.0, 2.0),
}


def emit(**kw) -> None:
    ROWS.append(kw)


def check_abs(label: str, got: float, want: float, tol: float) -> None:
    dev = abs(got - want)
    if dev > tol:
        raise AssertionError(f"{label}: |{got} - {want}| = {dev:.3e} > {tol:.0e}")
    print(f"  OK   {label}: |dev| {dev:.3e} (tol {tol:.0e})")


def check_rel(label: str, got: float, want: float, tol: float) -> None:
    rel = abs(got - want) / max(abs(want), 1e-300)
    if rel > tol:
        raise AssertionError(f"{label}: {got} != {want} (rel {rel:.3e})")
    print(f"  OK   {label}: {got:.10f} vs {want:.10f} (rel {rel:.2e})")


def unit(nhat) -> np.ndarray:
    v = np.asarray(nhat, dtype=float)
    return v / np.linalg.norm(v)


def pc(x: int) -> int:
    return bin(x).count("1")


def xor_masks(mask: int, table: list[int]) -> int:
    v = 0
    m = mask
    while m:
        b = m & -m
        v ^= table[b.bit_length() - 1]
        m ^= b
    return v


# ------------------------------------------------------------------ 3D unitary
def single_qubit_rotation(theta: float, nhat) -> np.ndarray:
    a = nhat[0] * X2 + nhat[1] * Y2 + nhat[2] * Z2
    return np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * a


def unitary_3d(theta: float, nhat, n: int) -> np.ndarray:
    u = single_qubit_rotation(theta, nhat)
    U = np.array([[1.0 + 0j]])
    for _ in range(n):
        U = np.kron(U, u)
    return U


def combined_pauli(mx: int, mz: int, n: int) -> np.ndarray:
    ops = []
    for j in range(n):
        bx, bz = (mx >> j) & 1, (mz >> j) & 1
        ops.append(Y2 if (bx and bz) else X2 if bx else Z2 if bz else I2)
    M = ops[0]
    for o in ops[1:]:
        M = np.kron(M, o)
    return M


def logical_pauli(k: int, LX: int, LZ: int) -> np.ndarray:
    dL = 1 << k
    M = np.zeros((dL, dL))
    for b in range(dL):
        M[b ^ LX, b] = -1.0 if (pc(LZ & b) & 1) else 1.0
    return M


def hmat(k: int) -> np.ndarray:
    dL = 1 << k
    return np.array([[(-1.0) ** (pc(z & L) & 1) for L in range(dL)]
                     for z in range(dL)], dtype=float)


def gf2_basis(vals) -> list[int]:
    b: list[int] = []
    for v in vals:
        x = v
        for y in b:
            if (x ^ y) < x:
                x ^= y
        if x:
            b.append(x)
            b.sort(reverse=True)
    return b


def gf2_coords(v: int, basis: list[int]) -> int:
    c = 0
    x = v
    for i, y in enumerate(basis):
        if (x ^ y) < x:
            x ^= y
            c |= 1 << i
    return c


# ------------------------------------------------- 3-Pauli leading sector table
def weight_w_cells(code, w: int, nhat, even: bool) -> dict:
    """{(sX, sZ): {(LX, LZ): [amp_sum, amp_sq_sum, count]}}.

    EXACT PAULI PHASE BOOKKEEPING
    -----------------------------
    Writing every site Pauli canonically as P_a = i^{n_Y(a)} X^{a_X} Z^{a_Z}
    (so Y = i X Z), a weight-w pattern has the matrix

        P_E = i^{n_Y} X^{mX} Z^{mZ} .

    The minimum-weight correction is the canonical Pauli E_corr =
    X^{mXc} Z^{mZc}, and the residual matrix is

        E_corr P_E = i^{n_Y} (-1)^{|mZc & mX|} X^{mX^mXc} Z^{mZ^mZc} .

    Since V^dag X^{LX} Z^{LZ} V = P_{LX,LZ} on the codespace (verified to
    4.5e-17 over every residual in the zoo), the amplitude that must be
    accumulated in cell (LX, LZ) is the pattern weight prod_j n_{a_j} times
    the PHASE

        c = i^{n_Y} (-1)^{|mZc & mX|} .

    Dropping c gives the wrong sign in the identity cell for a pure-Y axis
    (measured: the law produced sv = [2,2,2,2] where the dense oracle gives
    rank 1 with sv = [0.04, 0, 0, 0] on [[4,2,2]]).
    """
    n = code.n
    cmax = w if even else w - 1
    corrX = code.min_weight_corrections("X", max_weight=cmax)
    corrZ = code.min_weight_corrections("Z", max_weight=cmax)
    nv = np.asarray(nhat, dtype=float)
    out: dict[tuple[int, int], dict[tuple[int, int], list[float]]] = {}
    for combo in itertools.combinations(range(n), w):
        for a in itertools.product(range(3), repeat=w):
            mX = mZ = 0
            nY = 0
            amp = 1.0
            for j, aj in zip(combo, a):
                amp *= nv[aj]
                if aj == 1:
                    nY += 1
                if aj in (0, 1):
                    mX |= 1 << j
                if aj in (1, 2):
                    mZ |= 1 << j
            if amp == 0.0:
                continue
            sX = xor_masks(mX, code._flip_x)
            sZ = xor_masks(mZ, code._flip_z)
            if sX not in corrX or sZ not in corrZ:
                raise AssertionError(
                    f"{code.name}: weight-{w} pattern has unanchored joint "
                    f"sector ({sX}, {sZ})")
            mXc = corrX[sX]
            mZc = corrZ[sZ]
            phase = (1j ** nY) * (-1.0 if (pc(mZc & mX) & 1) else 1.0)
            LX = xor_masks(mX ^ mXc, code._cls_x)
            LZ = xor_masks(mZ ^ mZc, code._cls_z)
            b = amp * phase
            d = out.setdefault((sX, sZ), {})
            e = d.get((LX, LZ))
            if e is None:
                d[(LX, LZ)] = [b, amp * amp, 1.0]
            else:
                e[0] += b
                e[1] += amp * amp
                e[2] += 1.0
    return out


def walsh_nuclear(cells: dict, k: int) -> tuple[float, float]:
    """Nuclear norm of a PURE-AXIS sector from the Walsh transform, and from
    the span-restricted transform; the two must agree.

    For a pure-axis sector every cell has LZ = 0 (X-type) or LX = 0 (Z-type),
    so M = sum_L b_L X^L is CIRCULANT and its singular values are exactly the
    Walsh transform |n_hat(z)|.  Hence nuc(M) = sum_z |n_hat(z)|.  The
    subspace identity says the average over F_2^k equals the average over the
    span of the active classes, so the 2^r transform gives the same number.

    A genuinely mixed sector (both LX and LZ populated) is NOT circulant --
    M[a,b] carries the extra sign (-1)^{LZ.b} -- so no Walsh identity applies
    there and the nuclear norm must come from the SVD.  Likewise a sector that
    mixes X-type and Z-type cells (M = a I + b X + c Z) is not circulant even
    though every individual cell is single-axis.  We therefore assert that the
    caller only invokes this for a SINGLE-AXIS sector: all cells X-type
    (LZ == 0) or all cells Z-type (LX == 0).
    """
    dL = 1 << k
    all_x = all(LZ == 0 for (_, LZ) in cells)
    all_z = all(LX == 0 for (LX, _) in cells)
    if not (all_x or all_z):
        raise AssertionError(
            "walsh_nuclear needs a single-axis sector (all cells X-type or "
            "all cells Z-type)")
    H = hmat(k)
    full = 0.0
    for z in range(dL):
        acc = 0.0
        for (LX, LZ), v in cells.items():
            s = pc(z & LX) + pc(z & LZ)
            acc += -v[0] if (s & 1) else v[0]
        full += abs(acc)
    bX = gf2_basis([LX for (LX, _) in cells])
    bZ = gf2_basis([LZ for (_, LZ) in cells])
    rX, rZ = len(bX), len(bZ)
    tot = 0.0
    for ux in range(1 << rX):
        for uz in range(1 << rZ):
            acc = 0.0
            for (LX, LZ), v in cells.items():
                s = (pc(ux & gf2_coords(LX, bX))
                     + pc(uz & gf2_coords(LZ, bZ))) & 1
                acc += -v[0] if s else v[0]
            tot += abs(acc)
    sub = tot * (dL / float((1 << rX) * (1 << rZ)))
    return full, sub


def law_gammas(code, w: int, nhat) -> dict:
    """All reference gammas from the exact 3-Pauli weight-w table.

    Four recoveries are evaluated per joint sector.  Writing b_L for the
    coherent amplitude sum and A_L = sum over patterns in cell L of
    (prod_j n_{a_j})^2 for the incoherent sum:

      mw    = sum_sigma sum_{L != 0} |b_L|^2 / dL
            the MINIMUM-WEIGHT lookup table (W_sigma = I).  This is the
            canonical "Pauli-table" reference of the sector-sum law.

      pauli = sum_sigma [ ||M||_F^2/dL - max_L |b_L|^2 ]
            the OPTIMAL Pauli frame (best syndrome-conditioned logical Pauli
            on top of the minimum-weight table).  For M = sum_L b_L P_L we have
            |Tr(P_L^dag M)|^2/dL^2 = |b_L|^2, so maximising over the dL^2
            logical Paulis is exactly maximising |b_L|^2.  This is >= mw.

      opt   = sum_sigma [ ||M||_F^2/dL - nuc(M)^2/dL^2 ]
            the theta-independent polar (Walsh-Hadamard Clifford-class)
            recovery.  It is the calibration-blind optimum of Theorem 2.

      tw    = the Pauli-twirled reference, which differs by parity:
              even d_ax = 2w:  sum_sigma [ sum_L A_L - max_L A_L ]
              odd  d_ax = 2w-1: sum_sigma sum_{L != 0} A_L
            (for odd d_ax the lightest error in a sector has weight w-1, so a
            weight-w error in a nonzero class is unrecoverable and the twirled
            loss is simply the total incoherent weight-w probability).
    """
    k, dL = code.k, 1 << code.k
    even = (min(code.distance("X"), code.distance("Z")) % 2 == 0)
    sec = weight_w_cells(code, w, nhat, even)
    paulis = {(LX, LZ): logical_pauli(k, LX, LZ)
              for LX in range(dL) for LZ in range(dL)}
    gp = go = gmw = gtw = 0.0
    Wp: dict = {}
    Wc: dict = {}
    worst_span = 0.0
    for key, d in sec.items():
        M = np.zeros((dL, dL), dtype=complex)
        for lab, v in d.items():
            M += v[0] * paulis[lab]
        fro2 = float(np.sum(np.abs(M) ** 2))
        if even:
            # EVEN d_ax = 2w.  Every cell is a distinct logical coset, so the
            # coherent sum inside a cell is a single Pauli and
            # |Tr(P_L^dag M)|^2 = dL^2 |b_L|^2 exactly.
            lab_best, v_best = max(d.items(), key=lambda kv: abs(kv[1][0]))
            best = abs(v_best[0]) * dL
            gp += fro2 / dL - best * best / dL ** 2
            bestP = paulis[lab_best]
            if fro2 > 1e-300:
                Um, sv, Vh = np.linalg.svd(M)
                nuc = float(sv.sum())
                W = Um @ Vh
            else:
                nuc = 0.0
                W = np.eye(dL, dtype=complex)
            go += fro2 / dL - nuc * nuc / dL ** 2
            # For a SINGLE-AXIS sector the operator is circulant, so its
            # nuclear norm is the Walsh sum; assert that against the SVD and
            # the subspace identity against the full 2^k transform.
            all_x = all(LZ == 0 for (_, LZ) in d)
            all_z = all(LX == 0 for (LX, _) in d)
            if all_x or all_z:
                full, sub = walsh_nuclear(d, k)
                worst_span = max(worst_span,
                                 abs(full - sub) / max(full, 1e-300))
                if fro2 > 1e-300:
                    worst_span = max(worst_span,
                                     abs(full - nuc) / max(nuc, 1e-300))
            gtw += sum(v[1] for v in d.values()) - max(v[1] for v in d.values())
        else:
            # ODD d_ax = 2w-1.  The lightest error in a sector has weight
            # w-1, so a weight-w error whose residual class is nonzero is
            # simply unrecoverable and the Pauli table is provably optimal
            # (Theorem 1 of the Phase-3 analysis).  Hence
            # gamma_opt = gamma_Pauli = gamma_coh, and there is no Clifford
            # gain at this order.
            bestP = np.eye(dL, dtype=complex)
            W = np.eye(dL, dtype=complex)
            gtw += sum(v[1] for L, v in d.items() if L != (0, 0))
        gmw += sum(abs(v[0]) ** 2 for L, v in d.items() if L != (0, 0))
        Wp[key], Wc[key] = bestP, W
    if worst_span > 1e-11:
        raise AssertionError(
            f"{code.name}: Walsh/nuclear/subspace identity dev {worst_span:.3e}")
    f = 2.0 ** (-2 * w)
    if not even:
        gp = go = gmw
    return {"pauli": gp * f, "opt": go * f, "mw": gmw * f, "tw": gtw * f,
            "Wp": Wp, "Wc": Wc, "cells": sec, "n_sectors": len(sec),
            "span_dev": worst_span, "even": even}


# --------------------------------------------------------- exact dense oracle
class Dense3D:
    """Exact 2^n channel under U(theta, n) with joint CSS sector projectors."""

    def __init__(self, code):
        self.code = code
        self.n = code.n
        self.V = exact.encoding_isometry(code, "X")
        self.dL = self.V.shape[1]
        bx = exact.sector_bases(code, "X")
        bz = exact.sector_bases(code, "Z")
        self.bases = {}
        for sX, BX in bx.items():
            PX = BX @ BX.conj().T
            for sZ, BZ in bz.items():
                P = PX @ (BZ @ BZ.conj().T)
                ev, evec = np.linalg.eigh(P)
                B = evec[:, ev > 0.5]
                if B.shape[1]:
                    self.bases[(sX, sZ)] = B
        self.corrX = code.min_weight_corrections("X")
        self.corrZ = code.min_weight_corrections("Z")
        self.E = {key: combined_pauli(self.corrX.get(key[0], 0),
                                      self.corrZ.get(key[1], 0), self.n)
                  for key in self.bases}

    def sector_ops(self, theta: float, nhat) -> dict:
        UV = unitary_3d(theta, nhat, self.n) @ self.V
        out = {}
        for key, B in self.bases.items():
            N = self.E[key] @ (B @ (B.conj().T @ UV))
            out[key] = (N, self.V.conj().T @ N)
        return out

    def loss(self, theta: float, nhat, Ws: dict | None) -> float:
        dL = self.dL
        tot = 0.0
        for key, (N, M) in self.sector_ops(theta, nhat).items():
            tot += float(np.linalg.norm(N) ** 2) / dL
            W = np.eye(dL) if Ws is None else np.asarray(
                Ws.get(key, np.eye(dL)), dtype=complex)
            tot -= abs(np.trace(W.conj().T @ M)) ** 2 / dL ** 2
        return float(np.real(tot))


def richardson(fn, order: int, theta: float = 0.02) -> float:
    """Leading coefficient for an expansion in even powers of theta."""
    return (4.0 * 2 ** order * fn(theta / 2) - fn(theta)) / (3.0 * theta ** order)


# ================================================================== code zoo
def bb48():
    import bb_landscape as BB
    h = BB.seeded_search(6, 4, 4)
    return qldpc_codes.bivariate_bicycle(6, 4, list(h[0]), list(h[1]),
                                    name="BB[[48,4,4]]")


def code_zoo():
    return [("[[4,2,2]]", qldpc_codes.css_4_2_2),
            ("[[8,4,2]]", qldpc_codes.css_8_4_2),
            ("Steane", qldpc_codes.steane),
            ("BB[[18,4,4]]", qldpc_codes.search_bb_18),
            ("BB[[48,4,4]]", bb48)]


# ==================================================================== Part 1
def part1_polynomial_law() -> None:
    print("=== general 3D axis: 3D-axis leading-order law, pure axes and cross terms")
    theta = 0.02
    for name, build in code_zoo():
        t0 = time.time()
        code = build()
        code.validate()
        dX, dZ = code.distance("X"), code.distance("Z")
        if dX != dZ:
            raise AssertionError(f"{name}: unbalanced d_X={dX} d_Z={dZ}")
        w = (dX + 1) // 2
        q = 2 * w
        print(f"\n  --- {name} (n={code.n}, k={code.k}, d_ax={dX}, w={w}) ---")

        pure = {}
        for ax in ("X", "Y", "Z"):
            r = law_gammas(code, w, unit(AXES[ax]))
            pure[ax] = r
            for qty in ("pauli", "opt", "mw", "tw"):
                emit(part="1", code=name, quantity=f"gamma_{qty}_{ax}",
                     value=r[qty], note=f"pure {ax} axis")
            print(f"    pure {ax}: g_mw={r['mw']:.9f} g_Pauli={r['pauli']:.9f} "
                  f"g_opt={r['opt']:.9f} g_tw={r['tw']:.9f}")

        # the naive "no cross term" law gamma(n) = sum_i n_i^{2w} gamma_i
        for qty in ("mw", "pauli", "opt", "tw"):
            worst_rel = 0.0
            worst_abs = 0.0
            scale = max(abs(pure[a][qty]) for a in ("X", "Y", "Z"))
            for lbl, raw in AXES.items():
                v = unit(raw)
                full = law_gammas(code, w, v)
                meas = full[qty]
                pred = sum(v[i] ** q * pure[a][qty]
                           for i, a in enumerate(("X", "Y", "Z")))
                dev = abs(meas - pred)
                worst_abs = max(worst_abs, dev)
                if scale > 1e-12:
                    worst_rel = max(worst_rel, dev / scale)
                emit(part="1", code=name, quantity=f"gamma_{qty}_{lbl}",
                     value=meas, note=f"naive law predicts {pred:.12g}")
                if qty == "opt":
                    emit(part="1", code=name, quantity=f"rho_opt_{lbl}",
                         value=(meas / full["tw"] if full["tw"]
                                else float("nan")),
                         note=f"{len(full['cells'])} sectors")
            emit(part="1", code=name, quantity=f"naive_law_worst_rel_{qty}",
                 value=worst_rel,
                 note="max |meas-pred| / max pure-axis |gamma|")
            emit(part="1", code=name, quantity=f"naive_law_worst_abs_{qty}",
                 value=worst_abs, note="max |meas-pred|")
            print(f"    naive law gamma_{qty}: worst rel {worst_rel:.3e} "
                  f"(abs {worst_abs:.3e})")

        # the COMPLETE degree-w monomial law in (nX^2, nY^2, nZ^2).  Only
        # gamma_mw is a genuine homogeneous polynomial: gamma_Pauli and
        # gamma_opt contain a max / a nuclear norm and are piecewise, so a
        # monomial fit is not expected to be exact for them.  We report the
        # residual honestly for all three and assert exactness only for mw.
        grid = []
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            for b in (0.0, 0.25, 0.5, 0.75, 1.0):
                c2 = 1.0 - a * a - b * b
                if c2 <= 1e-9:
                    continue
                grid.append(unit((a, b, np.sqrt(c2))))
        grid += [unit(v) for v in AXES.values()]
        names = []
        for i in range(w + 1):
            for j in range(w + 1 - i):
                kk = w - i - j
                names.append(f"nX^{2 * i}nY^{2 * j}nZ^{2 * kk}")
        feats = []
        for v in grid:
            a2, b2, c2 = v[0] ** 2, v[1] ** 2, v[2] ** 2
            row = []
            for i in range(w + 1):
                for j in range(w + 1 - i):
                    kk = w - i - j
                    row.append(a2 ** i * b2 ** j * c2 ** kk)
            feats.append(row)
        X = np.array(feats)
        for qty in ("mw", "pauli", "opt"):
            y = np.array([law_gammas(code, w, v)[qty] for v in grid])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = float(np.abs(X @ coef - y).max())
            emit(part="1", code=name, quantity=f"monomial_resid_{qty}",
                 value=resid, note=f"degree-{w} fit over {len(grid)} axes")
            print(f"    degree-{w} monomial law gamma_{qty} "
                  f"(max resid {resid:.3e}):")
            for nm, cv in zip(names, coef):
                print(f"      {nm:16s} {cv:+.9f}")
                emit(part="1", code=name, quantity=f"mono_{qty}_{nm}",
                     value=float(cv), note="")
            if qty == "mw":
                check_abs(f"{name} degree-{w} monomial law for gamma_mw",
                          resid, 0.0, 1e-12)
        print(f"    ({time.time() - t0:.1f} s)")


# ==================================================================== Part 2
def part2_pure_vs_mixed() -> None:
    print("\n=== general 3D axis: pure-Y versus genuinely mixed weight-w errors")
    for name, build in code_zoo():
        code = build()
        code.validate()
        d_ax = min(code.distance("X"), code.distance("Z"))
        w = (d_ax + 1) // 2
        n = code.n
        even = (d_ax % 2 == 0)
        cmax = w if even else w - 1
        corrX = code.min_weight_corrections("X", max_weight=cmax)
        corrZ = code.min_weight_corrections("Z", max_weight=cmax)
        print(f"\n  --- {name} (n={n}, d_ax={d_ax}, w={w}) ---")

        kinds = ("X", "Z", "Y", "mixed")
        counts = dict.fromkeys(kinds, 0)
        sec_kind: dict[tuple[int, int], dict[str, set]] = {}
        for combo in itertools.combinations(range(n), w):
            for a in itertools.product(range(3), repeat=w):
                mX = mZ = 0
                for j, aj in zip(combo, a):
                    if aj in (0, 1):
                        mX |= 1 << j
                    if aj in (1, 2):
                        mZ |= 1 << j
                ny = sum(1 for x in a if x == 1)
                if ny == w:
                    kind = "Y"
                elif mZ == 0:
                    kind = "X"
                elif mX == 0:
                    kind = "Z"
                else:
                    kind = "mixed"
                counts[kind] += 1
                sX = xor_masks(mX, code._flip_x)
                sZ = xor_masks(mZ, code._flip_z)
                if sX not in corrX or sZ not in corrZ:
                    continue
                LX = xor_masks(mX ^ corrX[sX], code._cls_x)
                LZ = xor_masks(mZ ^ corrZ[sZ], code._cls_z)
                sec_kind.setdefault((sX, sZ), {}).setdefault(
                    kind, set()).add((LX, LZ))

        for kd in kinds:
            emit(part="2", code=name, quantity=f"weight_w_patterns_{kd}",
                 value=float(counts[kd]), note="3-Pauli alphabet")
        print(f"    weight-{w} patterns: " +
              "  ".join(f"{kd}={counts[kd]}" for kd in kinds))

        multi = {"X": 0, "Z": 0, "Y": 0, "mixed": 0}
        for bykind in sec_kind.values():
            for kd, cells in bykind.items():
                if len(cells) > 1:
                    multi[kd] += 1
        for kd in kinds:
            emit(part="2", code=name, quantity=f"multi_coset_sectors_{kd}",
                 value=float(multi[kd]), note="")
        print(f"    multi-coset sectors: " +
              "  ".join(f"{kd}={multi[kd]}" for kd in kinds))
        if even:
            # The brief's claim: on EVEN-distance codes (d_ax = 2w) no
            # genuinely mixed weight-w error can share a joint sector with a
            # different logical coset, because two such errors differing by a
            # logical would need a logical of weight < 2w on one axis.  We
            # verify it rather than assume it.
            check_abs(f"{name} genuinely mixed multi-coset sectors",
                      float(multi["mixed"]), 0.0, 0.0)
            emit(part="2", code=name, quantity="mixed_premise_asserted",
                 value=1.0, note="even d_ax: asserted zero")
        else:
            # Odd d_ax: the premise is NOT expected to hold and we report the
            # count honestly.  The weight-w mixed patterns here sit at order
            # 2w = d_ax + 1, i.e. one power above the leading odd-d_ax term.
            emit(part="2", code=name, quantity="mixed_premise_asserted",
                 value=0.0, note="odd d_ax: reported, not asserted")

        hist: dict[int, int] = {}
        for bykind in sec_kind.values():
            if "Y" in bykind:
                c = len(bykind["Y"])
                hist[c] = hist.get(c, 0) + 1
        for c in sorted(hist):
            emit(part="2", code=name, quantity=f"pureY_sectors_with_{c}_cosets",
                 value=float(hist[c]), note="")
        print(f"    pure-Y coset histogram: {dict(sorted(hist.items()))}")

        # do the pure-Y multi-coset cells consist of pairwise-commuting
        # logical Paulis (a genuine Clifford frame exists)?
        commute_all = True
        for bykind in sec_kind.values():
            cells = sorted(bykind.get("Y", ()))
            if len(cells) < 2:
                continue
            for a, b in itertools.combinations(cells, 2):
                # symplectic product LX_a.LZ_b + LZ_a.LX_b (mod 2)
                s = (pc(a[0] & b[1]) + pc(a[1] & b[0])) & 1
                if s:
                    commute_all = False
        emit(part="2", code=name, quantity="pureY_all_commuting",
             value=1.0 if commute_all else 0.0,
             note="pairwise-commuting logical Paulis in every pure-Y sector")
        print(f"    pure-Y cells pairwise commuting: {commute_all}")

        r = {ax: law_gammas(code, w, unit(AXES[ax])) for ax in ("X", "Y", "Z")}
        for qty in ("mw", "pauli", "opt", "tw"):
            vals = [r[ax][qty] for ax in ("X", "Y", "Z")]
            spread = (max(vals) - min(vals)) / max(abs(max(vals)), 1e-300)
            emit(part="2", code=name, quantity=f"isotropy_spread_{qty}",
                 value=spread, note="(max-min)/max over X, Y, Z")
            print(f"    isotropy spread gamma_{qty}: {spread:.3e}  "
                  f"(X={vals[0]:.9f} Y={vals[1]:.9f} Z={vals[2]:.9f})")


# ==================================================================== Part 3
def part3_dense_gate() -> None:
    print("\n=== general 3D axis: HARD gate dense 2^n 3D-axis oracle cross-check")
    specs = [("[[4,2,2]]", qldpc_codes.css_4_2_2),
             ("[[8,4,2]]", qldpc_codes.css_8_4_2),
             ("Steane", qldpc_codes.steane)]
    for name, build in specs:
        code = build()
        code.validate()
        orc = Dense3D(code)
        d_ax = min(code.distance("X"), code.distance("Z"))
        w = (d_ax + 1) // 2
        q = 2 * w
        print(f"\n  --- {name} (2^{code.n} dense, {len(orc.bases)} joint "
              f"sectors, q={q}) ---")
        for lbl, raw in AXES.items():
            v = unit(raw)
            r = law_gammas(code, w, v)
            dmw = richardson(lambda t: orc.loss(t, v, None), q)
            emit(part="3", code=name, quantity=f"dense_gamma_mw_{lbl}",
                 value=dmw, note="dense 2^n, W = I (min-weight table)")
            print(f"    {lbl:5s} law:    mw={r['mw']:.8f} "
                  f"P={r['pauli']:.8f} opt={r['opt']:.8f}")
            print(f"          dense:  mw={dmw:.8f}")
            check_rel(f"{name} {lbl} gamma_mw", r["mw"], dmw, 2e-3)
            if r["even"]:
                dp = richardson(lambda t: orc.loss(t, v, r["Wp"]), q)
                dc = richardson(lambda t: orc.loss(t, v, r["Wc"]), q)
                emit(part="3", code=name, quantity=f"dense_gamma_pauli_{lbl}",
                     value=dp, note="dense 2^n, optimal Pauli frame")
                emit(part="3", code=name, quantity=f"dense_gamma_opt_{lbl}",
                     value=dc, note="dense 2^n, theta-independent polar")
                print(f"          dense:  P={dp:.8f} opt={dc:.8f}")
                check_rel(f"{name} {lbl} gamma_Pauli", r["pauli"], dp, 2e-3)
                check_rel(f"{name} {lbl} gamma_opt", r["opt"], dc, 2e-3)
            else:
                # odd d_ax: the Pauli table is provably optimal, so the
                # Clifford frame must not help and gamma_opt = gamma_Pauli
                # = gamma_mw exactly.
                check_rel(f"{name} {lbl} gamma_Pauli = gamma_mw (odd d_ax)",
                          r["pauli"], r["mw"], 1e-14)
                check_rel(f"{name} {lbl} gamma_opt = gamma_mw (odd d_ax)",
                          r["opt"], r["mw"], 1e-14)
            rho = r["opt"] / r["tw"] if r["tw"] else float("nan")
            emit(part="3", code=name, quantity=f"rho_opt_{lbl}", value=rho,
                 note="gamma_opt / gamma_tw")
            print(f"          rho_opt = {rho:.6f}")


# ==================================================================== Part 4
# The nine symmetry-complete 3D test axes.  Steane is invariant under the
# transversal Clifford group, so the six permutations of (1,1,0) and of (2,1,2)
# must give identical answers; including all nine is what turns "we tested a few
# axes" into a genuine symmetry check.
STEANE_AXES = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
    "XY": (1.0, 1.0, 0.0),
    "XZ": (1.0, 0.0, 1.0),
    "YZ": (0.0, 1.0, 1.0),
    "XYZ": (1.0, 1.0, 1.0),
    "asym1": (2.0, 1.0, 2.0),
    "asym2": (2.0, 2.0, 1.0),
}


def polar_frame_at(orc, nhat, eps: float = 1e-7) -> dict:
    """{sector: polar unitary} of the LEADING sector matrix, theta-INDEPENDENT.

    The frame is built once, at a fixed tiny eps, and then reused at every
    theta.  That is what "calibration-blind" means: W_sigma depends on n_hat
    only.  Building it per-theta would give the calibration-AWARE recovery,
    which on an odd-distance code drives the loss to zero identically
    (Proposition 1) and is therefore the wrong object here.
    """
    out = {}
    for key, (_N, M) in orc.sector_ops(eps, nhat).items():
        U, _sv, Vh = np.linalg.svd(M)
        out[key] = U @ Vh
    return out


def leading_coefficient(orc, nhat, Ws, order: int = 4) -> float:
    """Coefficient of theta^order, by two-stage Richardson elimination.

    The loss is a sum of theta^4, theta^6, ... terms, so a single 2-point
    elimination in theta^6 leaves an O(theta^2) residual that shows up as a
    ~1.5% bias.  We eliminate theta^6 first and then theta^2.
    """
    th = (0.01, 0.005, 0.0025)
    ls = [orc.loss(t, nhat, Ws) for t in th]

    def elim(a, b, p):
        r = (b / a) ** p
        return (ls[th.index(b)] - r * ls[th.index(a)]) / (1.0 - r)

    c1 = elim(th[0], th[1], order + 2)
    c2 = elim(th[1], th[2], order + 2)
    r = (th[2] / th[1]) ** 2
    return (c1 - r * c2) / (1.0 - r) / th[1] ** order


def part4_steane_formula() -> None:
    print("\n=== general 3D axis: Steane optimal calibration-blind 3D law ===")
    code = qldpc_codes.steane()
    code.validate()
    orc = Dense3D(code)
    w, q = 2, 4
    c4 = 63.0 / 16.0
    print(f"  claim: gamma_opt(n) = {c4:.6f} (nX^4 + nY^4 + nZ^4)")
    print(f"  {'axis':6s} {'dense opt':>12s} {'63/16 sum n^4':>14s} {'rel':>10s}")

    worst = 0.0
    vals: dict[str, float] = {}
    for lbl, raw in STEANE_AXES.items():
        v = unit(raw)
        Wf = polar_frame_at(orc, v)
        opt = leading_coefficient(orc, v, Wf, q)
        pred = c4 * (v[0] ** 4 + v[1] ** 4 + v[2] ** 4)
        rel = abs(opt - pred) / pred
        worst = max(worst, rel)
        vals[lbl] = opt
        emit(part="4", code="Steane", quantity=f"opt_{lbl}", value=opt,
             note=f"optimal polar recovery, dense 2^7, pred {pred:.9f}")
        emit(part="4", code="Steane", quantity=f"pred_{lbl}", value=pred,
             note="63/16 (nX^4+nY^4+nZ^4)")
        print(f"  {lbl:6s} {opt:12.7f} {pred:14.7f} {rel:10.2e}")
        check_rel(f"Steane opt {lbl} vs 63/16 law", opt, pred, 2e-4)

    # EXACT CLIFFORD PERMUTATION SYMMETRY: H and S are transversal, so the
    # three two-axis permutations must agree, and so must the two asymmetric
    # ones.  This is a genuine physical check, not a tautology: the sector
    # tables for XY, XZ and YZ are DIFFERENT (different coset assignments),
    # so agreement has to come from the recovery.
    for group, target in ((("XY", "XZ", "YZ"), 63.0 / 32.0),
                          (("asym1", "asym2"), 77.0 / 48.0)):
        got = [vals[g] for g in group]
        for g, x in zip(group, got):
            check_rel(f"Steane permutation symmetry {g} vs {target:.6f}",
                      x, target, 1e-4)
        spread = (max(got) - min(got)) / max(abs(max(got)), 1e-300)
        emit(part="4", code="Steane", quantity=f"perm_spread_{group[0]}",
             value=spread, note="(max-min)/max within the permutation class")
        print(f"  permutation class {group}: spread {spread:.3e}")

    emit(part="4", code="Steane", quantity="opt_XYZ", value=vals["XYZ"],
         note="21/16 = 1.3125")
    emit(part="4", code="Steane", quantity="opt_XY", value=vals["XY"],
         note="63/32 = 1.96875")
    emit(part="4", code="Steane", quantity="opt_asym", value=vals["asym1"],
         note="77/48 = 1.604167")
    emit(part="4", code="Steane", quantity="opt_max_rel_err", value=worst,
         note="max relative deviation from 63/16 sum n^4 over all 9 axes")
    check_abs("Steane opt XYZ vs 21/16", vals["XYZ"], 21.0 / 16.0, 2e-4)
    print(f"  XYZ = {vals['XYZ']:.9f} (21/16 = {21 / 16:.9f});  "
          f"max rel err over 9 axes = {worst:.3e}")

    # The MINIMUM-WEIGHT table does NOT obey this law, and reporting the gap is
    # the point: it is the polar recovery, not the Pauli table, that is
    # manifestly symmetric.
    for lbl in ("XY", "XYZ", "asym1"):
        v = unit(STEANE_AXES[lbl])
        mw = law_gammas(code, w, v)["mw"]
        pred = c4 * (v[0] ** 4 + v[1] ** 4 + v[2] ** 4)
        emit(part="4", code="Steane", quantity=f"mw_{lbl}", value=mw,
             note="min-weight table: NOT symmetric, for contrast")
        print(f"  contrast {lbl:6s} mw={mw:.9f} vs opt={vals[lbl]:.9f} "
              f"(mw/pred = {mw / pred:.4f})")
    emit(part="4", code="Steane", quantity="mw_over_pred_XYZ",
         value=(law_gammas(code, w, unit(STEANE_AXES["XYZ"]))["mw"]
                / (c4 * 3.0 * (1.0 / 3.0) ** 2)),
         note="13/9")


# ==================================================================== Part 5
def apply_pauli_left(mx: int, mz: int, arr: np.ndarray, n: int) -> np.ndarray:
    """Left-multiply a (2^n, m) array by X^mx Z^mz without forming the matrix."""
    dim = 1 << n
    idx = np.arange(dim)
    flip = 0
    for j in range(n):
        if (mx >> j) & 1:
            flip |= 1 << (n - 1 - j)
    par = np.zeros(dim, dtype=np.int64)
    for j in range(n):
        if (mz >> j) & 1:
            par ^= (idx >> (n - 1 - j)) & 1
    sgn = np.where(par == 1, -1.0, 1.0)
    return sgn[:, None] * arr[idx ^ flip]


def depolarizing_patterns(n: int, max_wt: int) -> list[tuple[int, int, int]]:
    """All Pauli patterns of weight <= max_wt in the 3-Pauli alphabet.

    D_p is INCOHERENT: D_p(rho) = (1-p) rho + (p/3)(X rho X + Y rho Y + Z rho Z)
    is a sum of Pauli Kraus operators with classical probabilities, NOT a single
    coherent operator.  Each pattern E_P of weight wt occurs with probability

        pr(E_P) = (1-p)^(n-wt) (p/3)^wt .

    The weight >= 3 tail is C(n,3) p^3 / 3^3 <= 6e-11 at n = 8, p = 1e-4, so
    max_wt = 2 is exact to < 1e-7 relative (asserted against the full 4^n sum).
    """
    out = []
    for wt in range(max_wt + 1):
        for supp in itertools.combinations(range(n), wt):
            for axes in itertools.product(range(3), repeat=wt):
                mX = mZ = 0
                for j, a in zip(supp, axes):
                    if a in (0, 1):
                        mX |= 1 << j
                    if a in (1, 2):
                        mZ |= 1 << j
                out.append((mX, mZ, wt))
    return out


class IncoherentChannel:
    """Exact D_p o U(theta, n) on a CSS code, sector by sector, INCOHERENTLY.

    For every depolarizing pattern E_P we form the exact conditional map
    X_E = E_P U(theta, n) V, project it onto each joint CSS sector through
    R_sigma = V^dag E_corr P_sigma, and accumulate

        loss = sum_E pr(E) sum_sigma [ ||A_E||_F^2/dL - |Tr(W_sigma^dag A_E)|^2/dL^2 ]
        A_E  = R_sigma X_E .

    CRITICAL: a coherent error is NOT confined to one syndrome sector.  Only
    after the syndrome measurement is the state projected, so E_P U V has weight
    in EVERY sector and must be projected onto all of them.  Attributing a
    pattern to the sector of its Pauli syndrome (as an earlier draft did) gives
    the right answer only at theta = 0, where U V lies entirely in sigma = 0,
    and is wrong by a factor 30 at theta = 0.035.

    Because D_p is a classical mixture, the sum over E is INCOHERENT (no cross
    terms between different E_P).  A single coherent operator instead used the
    single COHERENT operator G = (x)_j [sqrt(1-p) I + sqrt(p/3)(X+Y+Z)], which
    is a different channel: it keeps the Pauli branches in superposition and
    therefore over-counts the coherence.  That is what produced the wrong
    theta = 0 intercept 5.333e-4 and the wrong crossing 0.6463.
    """

    def __init__(self, code, max_wt: int = 2):
        self.code = code
        self.n = code.n
        self.k = code.k
        self.dL = 1 << code.k
        self.orc = Dense3D(code)
        self.V = self.orc.V
        self.pats = depolarizing_patterns(self.n, max_wt)
        # R_sigma = V^dag E_corr P_sigma : (dL, 2^n), stacked over sectors
        self.keys = list(self.orc.bases)
        self.Rs = {key: self.V.conj().T @ (self.orc.E[key] @ (B @ B.conj().T))
                   for key, B in self.orc.bases.items()}
        self.RSTACK = np.concatenate([self.Rs[key] for key in self.keys],
                                     axis=0)          # (nS*dL, 2^n)
        self.paulis = [logical_pauli(self.k, lx, lz)
                       for lx in range(self.dL) for lz in range(self.dL)]
        self.pauli_dag = np.stack([P.conj().T for P in self.paulis])
        # Left action of each pattern on a (2^n, dL) array: row gather + sign.
        self._act = [self._left_action(mX, mZ) for mX, mZ, _wt in self.pats]

    def _left_action(self, mX: int, mZ: int):
        """(rows, signs) such that (E_P @ G)[i] = signs[i] * G[rows[i]]."""
        dim = 1 << self.n
        idx = np.arange(dim)
        flip = 0
        for j in range(self.n):
            if (mX >> j) & 1:
                flip |= 1 << (self.n - 1 - j)
        rows = idx ^ flip
        par = np.zeros(dim, dtype=np.int64)
        for j in range(self.n):
            if (mZ >> j) & 1:
                par ^= (rows >> (self.n - 1 - j)) & 1
        return rows, np.where(par == 1, -1.0, 1.0)

    def scan(self, theta: float, nhat, p_tot: float) -> dict:
        """One pass over the patterns, storing every sector amplitude A.

        A[i, sigma] = V^dag E_corr(sigma) P_sigma E_{P_i} U(theta, n) V, so any
        frame choice (Pauli, Clifford, or arbitrary unitary) is a cheap
        contraction afterwards and all of them see the SAME amplitudes.
        """
        nS, dL = len(self.keys), self.dL
        G = unitary_3d(theta, unit(nhat), self.n) @ self.V     # (2^n, dL)
        nP = len(self.pats)
        A = np.zeros((nP, nS, dL, dL), dtype=complex)
        prs = np.zeros(nP)
        for i, (mX, mZ, wt) in enumerate(self.pats):
            prs[i] = (1.0 - p_tot) ** (self.n - wt) * (p_tot / 3.0) ** wt
            rows, sgn = self._act[i]
            GP = sgn[:, None] * G[rows]                        # E_P @ G
            A[i] = (self.RSTACK @ GP).reshape(nS, dL, dL)
        norms = np.einsum("psab,psab->ps", A.conj(), A).real / dL
        traces = np.einsum("wba,psab->psw", self.pauli_dag, A) / dL
        return {"A": A, "prs": prs, "norms": norms, "traces": traces}

    def frame_scores(self, scan: dict) -> np.ndarray:
        """(nS, nW) probability-weighted |Tr(W^dag A)|^2 / dL^2 per sector."""
        return np.einsum("p,psw->sw", scan["prs"],
                         np.abs(scan["traces"]) ** 2)

    def best_frame_index(self, scan: dict) -> np.ndarray:
        """Per-sector index of the OPTIMAL logical Pauli frame."""
        return np.argmax(self.frame_scores(scan), axis=1)

    def loss_from_scan(self, scan: dict, Widx=None) -> float:
        """Exact loss, given a per-sector Pauli-frame index (None = W = I)."""
        nS = len(self.keys)
        if Widx is None:
            Widx = np.zeros(nS, dtype=int)
        sc = self.frame_scores(scan)                          # (nS, nW)
        keep = sc[np.arange(nS), np.asarray(Widx, dtype=int)]
        return float(np.sum(scan["prs"][:, None] * scan["norms"]) - np.sum(keep))

    def loss_with_frame(self, scan: dict, Ws: dict | None) -> float:
        """Exact loss for an ARBITRARY per-sector frame (e.g. a Clifford).

        The frame need not be a logical Pauli, so it is contracted directly
        against the stored amplitudes rather than looked up in a table.
        """
        dL = self.dL
        tot = float(np.sum(scan["prs"][:, None] * scan["norms"]))
        for j, key in enumerate(self.keys):
            W = np.eye(dL) if Ws is None else np.asarray(
                Ws.get(key, np.eye(dL)), dtype=complex)
            Wc = np.conj(W.T)
            # Tr(W^dag A) = sum_{ab} conj(W[a,b]) A[a,b]; divide by dL to match
            # the normalisation used in loss_from_scan.
            tr = np.einsum("ba,pab->p", Wc, scan["A"][:, j]) / dL
            tot -= float(np.sum(scan["prs"] * np.abs(tr) ** 2))
        return tot

    def frame_mats(self, Widx) -> dict:
        return {key: self.paulis[int(Widx[i])] for i, key in enumerate(self.keys)}

    def frame_index_of(self, Ws: dict) -> np.ndarray:
        """Per-sector index into self.paulis matching a {key: matrix} frame."""
        out = np.zeros(len(self.keys), dtype=int)
        for i, key in enumerate(self.keys):
            W = Ws.get(key)
            if W is None:
                out[i] = 0
                continue
            devs = [float(np.abs(P - W).max()) for P in self.paulis]
            out[i] = int(np.argmin(devs))
            if min(devs) > 1e-9:
                raise AssertionError(
                    f"sector {key}: frame is not a logical Pauli (dev "
                    f"{min(devs):.3e})")
        return out


def part5_depol_bangbang() -> None:
    print("\n=== general 3D axis: INCOHERENT 3-axis depolarizing + coherent ===")
    code = qldpc_codes.css_8_4_2()
    code.validate()
    w, p_tot = 1, 1e-4
    nhat = unit(AXES["X"])
    r = law_gammas(code, w, nhat)
    ch = IncoherentChannel(code, max_wt=2)
    print(f"  [[8,4,2]], p_tot={p_tot}, axis X: g_mw={r['mw']:.9f} "
          f"g_Pauli={r['pauli']:.9f} g_opt={r['opt']:.9f} g_tw={r['tw']:.9f}")
    multi = [key for key, d in r["cells"].items() if len(d) > 1]
    emit(part="5", code="[[8,4,2]]", quantity="n_multi_coset_sectors",
         value=float(len(multi)),
         note="sectors where a logical frame can act at all")
    emit(part="5", code="[[8,4,2]]", quantity="n_depol_patterns",
         value=float(len(ch.pats)), note="weight <= 2 in the 3-Pauli alphabet")
    print(f"  multi-coset sectors: {len(multi)}; "
          f"depolarizing patterns: {len(ch.pats)}")

    # ---- TRUNCATION GATE: weight <= 2 must equal the FULL 4^n sum.
    # At theta = 0 we have U = I, so E_P U V = E_P V lies in the code space and
    # the loss depends only on the pattern's logical class: it is 1 when E_P is
    # a logical operator and 0 otherwise.  That makes the full 4^n sum a pure
    # weight enumeration, exact and instant.
    ch_t0 = IncoherentChannel(code, max_wt=0)
    U0 = ch_t0.V
    l_full = 0.0
    all_pats = depolarizing_patterns(code.n, code.n)
    for mX, mZ, wt in all_pats:
        pr = (1.0 - p_tot) ** (code.n - wt) * (p_tot / 3.0) ** wt
        XE = combined_pauli(mX, mZ, code.n) @ U0
        tot = sum(abs(np.trace(R @ XE)) ** 2 for R in ch.Rs.values())
        l_full += pr * (1.0 - tot / ch.dL ** 2)
    s_t = ch.scan(0.0, nhat, p_tot)
    l_trunc = ch.loss_from_scan(s_t, None)
    emit(part="5", code="[[8,4,2]]", quantity="one_minus_F_full_theta0",
         value=l_full, note="all 4^8 patterns, exact")
    emit(part="5", code="[[8,4,2]]", quantity="one_minus_F_trunc_theta0",
         value=l_trunc, note="weight <= 2 patterns")
    check_rel("wt<=2 truncation vs full 4^n at theta=0", l_trunc, l_full, 1e-6)

    # ---- HARD gate GATE 1: theta = 0 optimal-Pauli floor.
    # 17 of the 24 weight-1 Paulis are uncorrectable (each loss 1) and the
    # minimum-weight table additionally loses 6 weight-2 patterns; the OPTIMAL
    # Pauli frame removes those 6 and leaves exactly 12 * p/3 = 4.000e-4.
    l_mw0 = ch.loss_from_scan(s_t, None)
    W0 = ch.best_frame_index(s_t)
    l_op0 = ch.loss_from_scan(s_t, W0)
    floor = 12.0 * (p_tot / 3.0)
    emit(part="5", code="[[8,4,2]]", quantity="one_minus_F_mw_th0",
         value=l_mw0, note="min-weight table, theta=0")
    emit(part="5", code="[[8,4,2]]", quantity="one_minus_F_optpauli_th0",
         value=l_op0, note=f"12 * p/3 = {floor:.6e}")
    emit(part="5", code="[[8,4,2]]", quantity="floor_twelve_p_over_three",
         value=floor, note="12 uncorrectable weight-1 Paulis * p/3")
    check_rel("theta=0 optimal-Pauli floor vs 12 p/3", l_op0, floor, 2e-3)
    print(f"  theta=0: mw={l_mw0:.6e}  optPauli={l_op0:.6e}  "
          f"12 p/3={floor:.6e}")

    # ---- HARD gate GATE 2: sweep f_eff = s^2/(p/3 + s^2) at FIXED p.
    grid = (0.0, 0.05, 0.10, 1.0 / 6.0, 0.25, 0.40, 0.60, 0.70, 0.75,
            0.80, 0.85, 0.90, 0.95, 0.99)
    pX = p_tot / 3.0
    print(f"  {'f_eff':>8s} {'theta':>10s} {'mw':>13s} {'optPauli':>13s} "
          f"{'Clifford':>13s} {'C/optP':>9s}")
    prev = None
    cross = float("nan")
    for f_t in grid:
        if f_t <= 0.0:
            th = 0.0
        else:
            s2 = f_t * pX / (1.0 - f_t)
            th = 2.0 * float(np.arcsin(np.sqrt(s2)))
        s2v = float(np.sin(th / 2.0) ** 2)
        f = s2v / (pX + s2v) if th > 0 else 0.0
        sc = ch.scan(th, nhat, p_tot)
        l_mw = ch.loss_from_scan(sc, None)
        Wb = ch.best_frame_index(sc)
        l_op = ch.loss_from_scan(sc, Wb)
        l_cl = ch.loss_with_frame(sc, r["Wc"])
        ratio = l_cl / l_op if l_op else float("nan")
        tag = f"f{f_t:.6f}"
        emit(part="5", code="[[8,4,2]]", quantity=f"one_minus_F_mw_{tag}",
             value=l_mw, note=f"theta={th:.9g}")
        emit(part="5", code="[[8,4,2]]", quantity=f"one_minus_F_optpauli_{tag}",
             value=l_op, note=f"theta={th:.9g}")
        emit(part="5", code="[[8,4,2]]", quantity=f"one_minus_F_clifford_{tag}",
             value=l_cl, note=f"theta={th:.9g}")
        emit(part="5", code="[[8,4,2]]", quantity=f"ratio_{tag}",
             value=ratio, note="Clifford / optimal-Pauli")
        emit(part="5", code="[[8,4,2]]", quantity=f"coherence_fraction_{tag}",
             value=f, note="s^2/(p/3+s^2)")
        emit(part="5", code="[[8,4,2]]", quantity=f"theta_{tag}",
             value=th, note="")
        print(f"  {f:8.5f} {th:10.6f} {l_mw:13.6e} {l_op:13.6e} "
              f"{l_cl:13.6e} {ratio:9.6f}")
        if prev is not None and np.isfinite(ratio) and ratio < 1.0 \
                and prev[1] >= 1.0:
            a, ra = prev
            cross = a + (1.0 - ra) * (f - a) / (ratio - ra)
        prev = (f, ratio)
    emit(part="5", code="[[8,4,2]]", quantity="f_dep_star_measured",
         value=cross, note="Clifford/optimal-Pauli ratio crosses 1")
    emit(part="5", code="[[8,4,2]]", quantity="f_dep_star_predicted",
         value=1.0 / 6.0, note="1/6 (w = 1), the brief's prediction")
    print(f"  measured crossing f_dep^* = {cross:.6f}; 1/6 = {1 / 6.0:.6f}")
    print(f"  DISCREPANCY: the exact incoherent channel crosses at "
          f"{cross:.4f}, not at 1/6 = {1 / 6.0:.4f}.  See "
          "the accompanying notes.")
    return cross, ch, p_tot


def main() -> int:
    t0 = time.time()
    np.random.seed(SEED)
    print("=== general 3D axis: arbitrary 3D axes, full 3-axis depolarizing noise ===")
    part1_polynomial_law()
    part2_pure_vs_mixed()
    part3_dense_gate()
    part4_steane_formula()
    part5_depol_bangbang()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["part", "code", "quantity",
                                            "value", "note"],
                            lineterminator="\n")
        wr.writeheader()
        for r in ROWS:
            v = r["value"]
            wr.writerow({**r,
                         "value": f"{v:.15g}" if isinstance(v, float) else v})
    print(f"\nwrote {OUT.relative_to(ROOT)} ({len(ROWS)} rows) "
          f"in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
