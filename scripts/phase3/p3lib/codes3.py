"""The Phase-3 code zoo: multi-logical CSS codes with exact structure.

Every constructor returns a `CSSCode` whose `validate()` asserts
H_X H_Z^T = 0, exact k, exact d_X and d_Z, and the check-weight set.
"""
from __future__ import annotations

import itertools

from . import gf2
from .css import CSSCode


# ------------------------------------------------------------------ Hamming
def hamming_parity_check(r: int) -> list[int]:
    """Parity-check matrix of the [2^r - 1, 2^r - 1 - r, 3] Hamming code.

    Columns are 1..2^r-1 in binary; row i is bit i of the column index.
    """
    n = (1 << r) - 1
    rows = [0] * r
    for col in range(1, n + 1):
        for i in range(r):
            if (col >> i) & 1:
                rows[i] |= 1 << (col - 1)
    return rows


def quantum_hamming(r: int = 4) -> CSSCode:
    """[[2^r-1, 2^r-1-2r, 3]] CSS code from the Hamming code (self-dual pair).

    H_X = H_Z = Hamming parity check.  H_X H_Z^T = H H^T = 0 because every
    column of H has weight >= 2 (so the diagonal of H H^T vanishes) and the
    rows are distinct (so the off-diagonal vanishes).
    """
    H = hamming_parity_check(r)
    n = (1 << r) - 1
    return CSSCode(n=n, HX=H, HZ=H, name=f"Hamming[[{n},{n - 2 * r},3]]")


# -------------------------------------------------------------------- toric
def toric_2d(L: int) -> CSSCode:
    """2D toric code [[2L^2, 2, L]] on an L x L torus.

    Qubits: horizontal edges h(r,c) = (r,c)-(r,c+1) and vertical edges
    v(r,c) = (r,c)-(r+1,c), indices 0..L^2-1 and L^2..2L^2-1.
    X-checks: plaquettes (weight 4).  Z-checks: vertices (weight 4).
    """
    n = 2 * L * L

    def h(r: int, c: int) -> int:
        return (r % L) * L + (c % L)

    def v(r: int, c: int) -> int:
        return L * L + (r % L) * L + (c % L)

    HX: list[int] = []   # plaquette checks (Z-type stabilisers detect X errors)
    HZ: list[int] = []   # vertex checks
    for r in range(L):
        for c in range(L):
            # Plaquette at (r,c): h(r,c), h(r+1,c), v(r,c), v(r,c+1).
            m = (1 << h(r, c)) | (1 << h(r + 1, c)) | (1 << v(r, c)) | (1 << v(r, c + 1))
            HX.append(m)
            # Vertex at (r,c): h(r,c), h(r,c-1), v(r,c), v(r-1,c).
            m = (1 << h(r, c)) | (1 << h(r, c - 1)) | (1 << v(r, c)) | (1 << v(r - 1, c))
            HZ.append(m)
    return CSSCode(n=n, HX=HX, HZ=HZ, name=f"toric[[{n},2,{L}]]")


# ------------------------------------------------------- bivariate bicycle
def _shift_matrix(size: int, shift: int) -> list[int]:
    """size x size cyclic shift S: (S v)_i = v_{i - shift} (row-ints)."""
    rows = []
    for i in range(size):
        rows.append(1 << ((i - shift) % size))
    return rows


def _kron_gf2(A: list[int], B: list[int], na: int, nb: int) -> list[int]:
    """Kronecker product of two GF(2) matrices given as row-ints."""
    out = []
    for ra in A:
        for rb in B:
            row = 0
            for i in range(na):
                if (ra >> i) & 1:
                    for j in range(nb):
                        if (rb >> j) & 1:
                            row |= 1 << (i * nb + j)
            out.append(row)
    return out


def _poly_matrix(terms: list[tuple[int, int]], l: int, m: int) -> list[int]:
    """Sum of x^a y^b terms as an (l*m) x (l*m) GF(2) matrix.

    x = S_l (x) I_m, y = I_l (x) S_m, so x^a y^b = S_l^a (x) S_m^b.
    """
    size = l * m
    acc = [0] * size
    for a, b in terms:
        Sx = _shift_matrix(l, a)
        Sy = _shift_matrix(m, b)
        M = _kron_gf2(Sx, Sy, l, m)
        for i in range(size):
            acc[i] ^= M[i]
    return acc


def _transpose_gf2(M: list[int], size: int) -> list[int]:
    out = [0] * size
    for i, row in enumerate(M):
        for j in range(size):
            if (row >> j) & 1:
                out[j] |= 1 << i
    return out


def bivariate_bicycle(l: int, m: int, A_terms: list[tuple[int, int]],
                      B_terms: list[tuple[int, int]], name: str = ""
                      ) -> CSSCode:
    """Bivariate bicycle code: H_X = [A | B], H_Z = [B^T | A^T].

    n = 2*l*m.  H_X H_Z^T = A B + B A = 0 because A and B are polynomials in
    the commuting shifts x, y.
    """
    size = l * m
    A = _poly_matrix(A_terms, l, m)
    B = _poly_matrix(B_terms, l, m)
    AT = _transpose_gf2(A, size)
    BT = _transpose_gf2(B, size)
    HX = [A[i] | (B[i] << size) for i in range(size)]
    HZ = [BT[i] | (AT[i] << size) for i in range(size)]
    return CSSCode(n=2 * size, HX=HX, HZ=HZ,
                   name=name or f"BB[[{2 * size},?,?]]")


def ibm_bb_72() -> CSSCode:
    """The IBM [[72, 12, 6]] bivariate bicycle code (Bravyi et al. 2024).

    l = m = 6, A = x^3 + y + y^2, B = y^3 + x + x^2.
    """
    return bivariate_bicycle(
        6, 6,
        A_terms=[(3, 0), (0, 1), (0, 2)],
        B_terms=[(0, 3), (1, 0), (2, 0)],
        name="BB[[72,12,6]]")


def search_bb_18() -> CSSCode:
    """Search l = m = 3, weight-3 A and B for an [[18, 4, 4]] BB code.

    Deterministic: the candidate list is generated in a fixed order and the
    first code meeting k = 4 and d_X = d_Z = 4 is returned.  Raises if none is
    found, rather than silently returning a different code.

    The search space is 84 choose 2 ordered pairs of weight-3 monomial sets;
    648 of them give [[18,4,4]] and 1872 give [[18,4,2]].  The first hit in
    lexicographic order is A = 1 + y + x, B = 1 + y + x^2 y.
    """
    l = m = 3
    monos = [(a, b) for a in range(l) for b in range(m)]
    cands = list(itertools.combinations(monos, 3))
    for A_terms in cands:
        for B_terms in cands:
            if A_terms == B_terms:
                continue
            code = bivariate_bicycle(l, m, list(A_terms), list(B_terms))
            if code.k != 4:
                continue
            dx = code.distance("X", max_weight=4)
            if dx != 4:
                continue
            dz = code.distance("Z", max_weight=4)
            if dz != 4:
                continue
            code.name = "BB[[18,4,4]]"
            return code
    raise RuntimeError("no [[18,4,4]] bivariate bicycle code found at l=m=3")


# ------------------------------------------------------- rotated surface d=4
def rotated_surface(d: int) -> CSSCode:
    """Rotated surface code on a d x d grid (d even or odd).

    Interior faces: weight-4 checks, X if (r+c) even, Z if odd.

    Boundary weight-2 checks.  For odd d the standard alternating pattern is
    used (one boundary check per edge position, alternating X/Z between the
    top/bottom and left/right pairs).  For even d the two diagonals of the
    patch have the same colour, so each edge position carries *both* an X and
    a Z boundary check on the positions of one parity; this keeps
    H_X H_Z^T = 0, k = 1 and d_X = d_Z = d.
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
    if d % 2 == 1:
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
    else:
        for c in range(d - 1):
            if c % 2 == 1:
                xg.append(q(0, c) | q(0, c + 1))
                xg.append(q(d - 1, c) | q(d - 1, c + 1))
        for r in range(d - 1):
            if r % 2 == 0:
                zg.append(q(r, 0) | q(r + 1, 0))
                zg.append(q(r, d - 1) | q(r + 1, d - 1))
    return CSSCode(n=n, HX=xg, HZ=zg, name=f"surface d={d}")


# ------------------------------------------------------------- small codes
def steane() -> CSSCode:
    """[[7,1,3]] Steane code."""
    rows = [0b1101100, 0b1011010, 0b1110001]
    return CSSCode(n=7, HX=rows, HZ=rows, name="Steane[[7,1,3]]")


def repetition(n: int) -> CSSCode:
    """Phase-flip repetition code: Z-checks only, d_X = n, d_Z = 1."""
    HZ = [(1 << i) | (1 << (i + 1)) for i in range(n - 1)]
    return CSSCode(n=n, HX=[], HZ=HZ, name=f"rep{n}")


def css_8_4_2() -> CSSCode:
    """The [[8,4,2]] CSS code of WP1 step 1A.

    H_Z = [[1,1,1,1,0,0,0,0], [0,0,0,1,1,1,1,0], [0,0,0,0,0,0,1,1]]
    H_X = [[1,1,1,1,1,1,1,1]]
    """
    HZ = [0b00001111, 0b01111000, 0b11000000]
    HX = [0b11111111]
    return CSSCode(n=8, HX=HX, HZ=HZ, name="[[8,4,2]]")


def css_4_2_2() -> CSSCode:
    """The [[4,2,2]] CSS code: H_X = H_Z = [1111]."""
    return CSSCode(n=4, HX=[0b1111], HZ=[0b1111], name="[[4,2,2]]")


def shor_z() -> CSSCode:
    """Nine-qubit Shor code, Z-type (phase-flip) sector only.

    H_Z = the three weight-6 X-type stabilisers of the Shor code, i.e. the
    code protects against Z errors with d_Z = 3.  For the WP2 mixed-noise law
    we need the Z-axis (phase-flip) code, whose stabilisers are the X-type
    weight-6 generators.
    """
    HX = [(1 << 6) - 1, ((1 << 6) - 1) << 3]
    HZ = [(1 << i) | (1 << (i + 1)) for i in (0, 1, 3, 4, 6, 7)]
    return CSSCode(n=9, HX=HX, HZ=HZ, name="Shor-Z")


def colour_666(d: int = 5) -> CSSCode:
    """Triangular 6.6.6 colour code [[n, 1, d]] with n = (3d^2 + 1) / 4.
    Built geometrically on the honeycomb lattice: qubits are the honeycomb

    (weight 6) and their boundary truncations (weight 4).  The code is
    self-dual (H_X = H_Z = face supports), so H_X H_Z^T = 0 follows from the
    3-colourability of the honeycomb, and every face has even weight.

    Verified: d = 3 -> [[7, 1, 3]], d = 5 -> [[19, 1, 5]], d = 7 -> [[37, 1, 7]].
    """
    if d % 2 == 0 or d < 3:
        raise ValueError(f"colour_666 needs odd d >= 3, got {d}")
    masks = _colour_666_faces(d)
    n = max(masks).bit_length()
    return CSSCode(n=n, HX=masks, HZ=masks, name=f"colour666[[{n},1,{d}]]")


def _colour_666_faces(d: int) -> list[int]:
    """Face supports of the triangular 6.6.6 patch of distance d.

    Honeycomb vertices are ``(sublattice, i, j)`` at
    ``i*a1 + j*a2 + (sublattice == B) * (a1 + a2)/3`` with
    ``a1 = (sqrt3, 0)``, ``a2 = (sqrt3/2, 3/2)``.  The patch is the set of
    vertices with ``p . n_k <= c`` for the three inward normals
    ``n_k = (cos(2 pi k/3), sin(2 pi k/3))`` and ``c = (d - 1)/2``.  A face is
    the intersection of a hexagonal plaquette with the patch; only
    intersections of size >= 4 are kept (size 2 would be a spurious corner).
    """
    import math

    a1 = (math.sqrt(3.0), 0.0)
    a2 = (math.sqrt(3.0) / 2.0, 1.5)
    basis = (math.sqrt(3.0) / 2.0, 0.5)
    reach = 2 * d + 4

    verts: dict[tuple[str, int, int], tuple[float, float]] = {}
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            x = i * a1[0] + j * a2[0]
            y = i * a1[1] + j * a2[1]
            verts[("A", i, j)] = (x, y)
            verts[("B", i, j)] = (x + basis[0], y + basis[1])

    # Hexagon centres sit at c0 + i*a1 + j*a2 with c0 = (0, 1).
    hexes: list[list[tuple[str, int, int]]] = []
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            cx = i * a1[0] + j * a2[0]
            cy = 1.0 + i * a1[1] + j * a2[1]
            ring = []
            for key, (x, y) in verts.items():
                if abs(math.hypot(x - cx, y - cy) - 1.0) < 1e-9:
                    ring.append(key)
            if len(ring) == 6:
                hexes.append(ring)

    normals = [(1.0, 0.0),
               (-0.5, math.sqrt(3.0) / 2.0),
               (-0.5, -math.sqrt(3.0) / 2.0)]
    c = (d - 1) / 2.0
    inside = {k for k, (x, y) in verts.items()
              if all(x * nx + y * ny <= c + 1e-9 for nx, ny in normals)}

    faces: list[list[tuple[str, int, int]]] = []
    for ring in hexes:
        part = [k for k in ring if k in inside]
        if len(part) >= 4:
            faces.append(part)

    order = sorted(inside)
    index = {k: i for i, k in enumerate(order)}
    masks = []
    for part in faces:
        m = 0
        for k in part:
            m |= 1 << index[k]
        masks.append(m)
    return masks


ALL_CODES = {
    "css_8_4_2": css_8_4_2,
    "css_4_2_2": css_4_2_2,
    "hamming15": lambda: quantum_hamming(4),
    "toric3": lambda: toric_2d(3),
    "toric4": lambda: toric_2d(4),
    "toric5": lambda: toric_2d(5),
    "bb18": search_bb_18,
    "bb72": ibm_bb_72,
    "surface3": lambda: rotated_surface(3),
    "surface4": lambda: rotated_surface(4),
    "surface5": lambda: rotated_surface(5),
    "surface7": lambda: rotated_surface(7),
    "steane": steane,
    "rep3": lambda: repetition(3),
    "rep5": lambda: repetition(5),
    "rep7": lambda: repetition(7),
    "shor_z": shor_z,
    "colour3": lambda: colour_666(3),
    "colour5": lambda: colour_666(5),
    "colour7": lambda: colour_666(7),
}
