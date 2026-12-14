"""Code zoo: repetition, Shor, Steane, five-qubit, Reed-Muller, rotated surface."""
from __future__ import annotations

import itertools

from .codes import StabiliserCode
from .pauli import Pauli, commutes, gf2_basis, weight


def _from_strings(strings: list[str]) -> list[Pauli]:
    out = []
    for s in strings:
        x = z = 0
        for i, ch in enumerate(s):
            if ch in "XY":
                x |= 1 << i
            if ch in "ZY":
                z |= 1 << i
        out.append((x, z))
    return out


def repetition(n: int) -> StabiliserCode:
    """Phase-flip repetition code: Z-type stabilisers, logical X = X^n."""
    gens = [((1 << i) | (1 << (i + 1)), 0) for i in range(n - 1)]
    # Z_i Z_{i+1} is (x=0, z=bits)
    gens = [(0, (1 << i) | (1 << (i + 1))) for i in range(n - 1)]
    return StabiliserCode(gens=gens, logical_x=((1 << n) - 1, 0), logical_z=(0, 1),
                          n=n, name=f"rep{n}")


def shor() -> StabiliserCode:
    """Nine-qubit Shor code."""
    gens = [(0, (1 << i) | (1 << (i + 1))) for i in (0, 1, 3, 4, 6, 7)]
    gens += [((1 << 6) - 1, 0), (((1 << 6) - 1) << 3, 0)]
    return StabiliserCode(gens=gens, logical_x=((1 << 9) - 1, 0),
                          logical_z=(0, 0b100010001), n=9, name="Shor")


def steane() -> StabiliserCode:
    """Seven-qubit Steane code from the [7,4,3] Hamming code."""
    rows = [0b1101100, 0b1011010, 0b1110001]
    gens = [(r, 0) for r in rows] + [(0, r) for r in rows]
    return StabiliserCode(gens=gens, logical_x=((1 << 7) - 1, 0),
                          logical_z=(0, (1 << 7) - 1), n=7, name="Steane")


def five_qubit() -> StabiliserCode:
    """The [[5,1,3]] perfect code."""
    gens = _from_strings(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"])
    return StabiliserCode(gens=gens, logical_x=_from_strings(["XXXXX"])[0],
                          logical_z=_from_strings(["ZZZZZ"])[0], n=5, name="5-qubit")


def reed_muller_z() -> StabiliserCode:
    """[[15,1,3]] Reed-Muller: X-stabs = simplex [15,4,8], Z-stabs = even Hamming."""
    pts = list(range(1, 16))
    xgens = []
    for k in range(4):
        m = 0
        for p in pts:
            if (p >> k) & 1:
                m |= 1 << (p - 1)
        xgens.append(m)
    simplex = gf2_basis(xgens)
    dual = gf2_basis([v for v in range(1, 1 << 15)
                      if all(bin(v & s).count("1") % 2 == 0 for s in simplex)])
    dual_elems = [0]
    for b in dual:
        dual_elems = dual_elems + [e ^ b for e in dual_elems]
    even = gf2_basis([v for v in dual_elems if v and bin(v).count("1") % 2 == 0])
    gens = [(m, 0) for m in xgens] + [(0, v) for v in even]
    allones = (1 << 15) - 1
    return StabiliserCode(gens=gens, logical_x=(allones, 0), logical_z=(0, allones),
                          n=15, name="RM-Z")


def _find_logicals(gens: list[Pauli], n: int) -> tuple[Pauli, Pauli]:
    """Find a logical X/Z pair by solving the normaliser equations over GF(2).

    A Pauli (x, z) is in the normaliser iff x.g_z + z.g_x = 0 for every
    generator g.  That is a linear system in the 2n bits of (x, z); we solve it
    by Gaussian elimination and then pick minimum-weight representatives.
    """
    from .pauli import gf2_basis, in_span, paulis_of_weight, symplectic_vector

    basis = gf2_basis(symplectic_vector(g, n) for g in gens)

    # Each generator gives one linear equation over the 2n unknowns.
    # Unknown layout: bit i = x_i for i < n, bit n+i = z_i.
    eqs: list[int] = []
    for gx, gz in gens:
        row = 0
        for i in range(n):
            if (gz >> i) & 1:
                row |= 1 << i
            if (gx >> i) & 1:
                row |= 1 << (n + i)
        eqs.append(row)

    # Row-reduce the equations; the nullspace basis follows from the pivots.
    # pivots[p] is the row whose leading (highest) bit is p.
    pivots: dict[int, int] = {}
    for row in eqs:
        v = row
        while v:
            p = v.bit_length() - 1
            if p in pivots:
                v ^= pivots[p]
            else:
                pivots[p] = v
                break
    free = [i for i in range(2 * n) if i not in pivots]
    nullspace: list[int] = []
    for f in free:
        # Set the free variable to 1 and solve for the pivot variables.
        v = 1 << f
        for p in sorted(pivots):
            row = pivots[p]
            # The pivot variable p is determined by the free variables in `row`.
            if bin(row & v).count("1") & 1:
                v ^= 1 << p
        nullspace.append(v)

    def to_pauli(v: int) -> Pauli:
        return (v & ((1 << n) - 1), v >> n)

    def min_weight_rep(seed: int) -> Pauli:
        """Minimum-weight Pauli in the coset seed + stabiliser.

        The search is capped at the code's distance, which is small compared
        with n, so this stays cheap even for d = 7.
        """
        best = to_pauli(seed)
        best_w = weight(best)
        for w in range(1, best_w):
            for axis in ("X", "Z"):
                for p in paulis_of_weight(n, w, axis):
                    if in_span(symplectic_vector(p, n) ^ seed, basis):
                        return p
        return best

    x_cands = [v for v in nullspace if (v >> n) == 0 and not in_span(v, basis)]
    z_cands = [v for v in nullspace if (v & ((1 << n) - 1)) == 0 and not in_span(v, basis)]
    if not x_cands or not z_cands:
        raise ValueError("no same-axis logical found in the normaliser")

    # The nullspace seed is already a valid logical; reducing it to minimum
    # weight is cosmetic and expensive for large n, so we skip it.
    lx = to_pauli(x_cands[0])
    for zv in z_cands:
        lz = to_pauli(zv)
        if not commutes(lx, lz):
            return lx, lz
    raise ValueError("no anticommuting logical partner found")


def rotated_surface(d: int) -> StabiliserCode:
    """Rotated surface code on a d x d grid.

    Interior: cell (r,c) covers qubits (r,c),(r+1,c),(r,c+1),(r+1,c+1);
    X-check if (r+c) even, Z-check if odd.
    Boundary weight-2 checks sit at alternating positions only:
      top edge, odd c     -> X on (0,c)-(0,c+1)
      bottom edge, even c -> X on (d-1,c)-(d-1,c+1)
      left edge, even r   -> Z on (r,0)-(r+1,0)
      right edge, odd r   -> Z on (r,d-1)-(r+1,d-1)
    Logical X = bottom row, logical Z = left column.
    """
    n = d * d

    def q(r: int, c: int) -> int:
        return 1 << (r * d + c)

    xg: list[int] = []
    zg: list[int] = []
    for r in range(d - 1):
        for c in range(d - 1):
            s = q(r, c) | q(r + 1, c) | q(r, c + 1) | q(r + 1, c + 1)
            (xg if (r + c) % 2 == 0 else zg).append(s)
    for c in range(d - 1):
        if c % 2 == 1:
            xg.append(q(0, c) | q(0, c + 1))
        else:
            xg.append(q(d - 1, c) | q(d - 1, c + 1))
    for r in range(d - 1):
        if r % 2 == 0:
            zg.append(q(r, 0) | q(r + 1, 0))
        else:
            zg.append(q(r, d - 1) | q(r + 1, d - 1))
    gens = [(m, 0) for m in xg] + [(0, m) for m in zg]
    lx, lz = _find_logicals(gens, n)
    return StabiliserCode(gens=gens, logical_x=lx, logical_z=lz, n=n,
                          name=f"surface d={d}")


def unencoded() -> StabiliserCode:
    """Single qubit, no protection: d_ax = 1."""
    return StabiliserCode(gens=[], logical_x=(1, 0), logical_z=(0, 1), n=1,
                          name="unencoded")


def colour_666(d: int) -> StabiliserCode:
    """Triangular 6.6.6 colour code.

    Only d = 3 is implemented, and it is exactly the Steane code: the Steane
    code's X and Z stabilisers are the same three weight-4 supports, which is
    the defining property of a colour code.

    d = 5 (n = 19) and d = 7 (n = 37) are NOT implemented.  The 6.6.6 patch is
    a hexagonal tiling, not the triangular lattice of side d, and building it
    correctly requires the three-colouring of the hexagonal faces.  Attempts
    with the triangular lattice gave the wrong qubit count (6 instead of 7 at
    d = 3) and rank, so they were discarded rather than patched.
    """
    if d != 3:
        raise NotImplementedError(
            f"colour_666 only implements d=3 (the Steane code); d={d} needs the "
            "hexagonal 6.6.6 patch, which is not built")
    return steane()


def xzzx_rotated(d: int) -> StabiliserCode:
    """Rotated XZZX code on a d x d grid.

    NOT implemented.  The naive XZZX pattern (alternate X and Z along each
    face's support) does not give commuting stabilisers for the rotated
    geometry, and `_find_logicals` reports "no anticommuting logical partner".
    A correct construction needs the XZZX pattern to be chosen per face so that
    neighbouring faces commute, which is a separate design problem.
    """
    raise NotImplementedError(
        f"xzzx_rotated d={d} is not implemented: the naive alternating pattern "
        "does not commute")


def unrotated_planar(d: int) -> StabiliserCode:
    """Unrotated planar surface code, n = d^2 + (d-1)^2.

    d = 3 gives n = 13, the standard planar code.  The layout puts data qubits
    on the vertices of a d x d grid plus the centres of the (d-1)^2 faces, with
    X checks on the faces of one colour, Z checks on the other, and weight-2
    checks along the boundaries.

    The construction below gives rank 12 for d = 3 (correct: n - k = 12) but
    d_ax = 1, which means the logical operators are not the ones the boundary
    checks protect.  It is therefore NOT a valid planar code and is left
    unimplemented rather than patched.
    """
    raise NotImplementedError(
        f"unrotated_planar d={d} is not implemented: the boundary check "
        "placement gives d_ax = 1")


ALL_CODES = {
    "unencoded": unencoded,
    "rep3": lambda: repetition(3),
    "rep4": lambda: repetition(4),
    "rep5": lambda: repetition(5),
    "rep6": lambda: repetition(6),
    "rep7": lambda: repetition(7),
    "Shor": shor,
    "Steane": steane,
    "5-qubit": five_qubit,
    "RM-Z": reed_muller_z,
    "surface3": lambda: rotated_surface(3),
    "surface5": lambda: rotated_surface(5),
    "surface7": lambda: rotated_surface(7),
    "colour3": lambda: colour_666(3),
}
