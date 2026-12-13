"""Exact all-weights pure-axis infidelity by dynamic programming.

For uniform single-axis rotations the amplitude of an error mask e is

    amp(e) = cos(theta/2)^(n-|e|) * (-i sin(theta/2))^|e|,

and both the syndrome and the logical class are XOR-linear in e.  So the
class-resolved amplitude sums

    b_{s,c} = sum_{e : syn(e) = s, cls(e) = c} amp(e)

obey a one-qubit-at-a-time recursion over the packed index (s, c):

    b'[s, c] = cos * b[s, c] + (-i sin) * b[s ^ flip_j, c ^ cls_j].

That is exact in *all* error weights (no truncation), at cost
O(n * 2^(nchk + k)) time and O(2^(nchk + k)) memory.  For the rotated surface
code d = 7 this is 2^25 states, which is affordable; the weight-truncated
route in `fastbits.py` is not converged there.

The decoder is the minimum-weight one: `bfs_corrections` runs a breadth-first
search on the syndrome graph, which yields a minimum-weight correction for
every syndrome in O(n * 2^nchk).

Then

    1 - F = sum_s sum_{c != cls(e_corr(s))} |b_{s,c}|^2.

Implementation notes.  The XOR permutation is applied as a reshape/roll over
the bit that the qubit flips, so no gather index array is ever materialised.
The recursion is linear, so the final array is scaled by cos^n and the
per-step factor is tan(theta/2); this keeps every intermediate magnitude
bounded by 1 and avoids overflow at large n.
"""
from __future__ import annotations

import math

import numpy as np

from .css import CSSCode


def _axis_tables(code: CSSCode, axis: str):
    flip = code._flip_x if axis == "X" else code._flip_z
    cls = code._cls_x if axis == "X" else code._cls_z
    nchk = len(code.HZ) if axis == "X" else len(code.HX)
    return flip, cls, nchk


def bfs_corrections(code: CSSCode, axis: str = "X") -> np.ndarray:
    """Minimum-weight correction mask for every syndrome (BFS on the graph)."""
    n = code.n
    flip, _, nchk = _axis_tables(code, axis)
    N = 1 << nchk
    dist = np.full(N, -1, dtype=np.int32)
    corr = np.zeros(N, dtype=np.int64)
    dist[0] = 0
    frontier = np.zeros(1, dtype=np.int64)
    d = 0
    while frontier.size and d < n:
        d += 1
        for j in range(n):
            nb = frontier ^ flip[j]
            m = dist[nb] < 0
            if m.any():
                tgt = nb[m]
                dist[tgt] = d
                corr[tgt] = corr[frontier[m]] | (1 << j)
        frontier = np.flatnonzero(dist == d)
    if (dist < 0).any():
        raise AssertionError(
            f"{code.name}: {int((dist < 0).sum())} syndromes unreachable")
    return corr


def correction_classes(code: CSSCode, axis: str = "X") -> np.ndarray:
    """cls(e_corr(s)) for every syndrome s."""
    corr = bfs_corrections(code, axis)
    _, cls, _ = _axis_tables(code, axis)
    out = np.zeros(len(corr), dtype=np.int64)
    for j in range(code.n):
        hit = ((corr >> j) & 1).astype(bool)
        if hit.any():
            out ^= np.where(hit, cls[j], 0)
    return out


def _xor_roll(arr: np.ndarray, f: int) -> np.ndarray:
    """arr[idx ^ f] for a flat array, via reshape + roll per set bit of f."""
    shape = arr.shape
    out = arr
    while f:
        bit = (f & -f).bit_length() - 1
        out = np.roll(out.reshape(-1, 2, 1 << bit), 1, axis=1).reshape(shape)
        f ^= 1 << bit
    return out


def dp_amplitudes(code: CSSCode, theta: float, axis: str = "X",
                  dtype=np.complex128,
                  angles: np.ndarray | None = None) -> np.ndarray:
    """b[s, c] as a flat array indexed by s * 2^k + c.

    The recursion is applied in place with a single scratch buffer, and the
    per-qubit factor is tan(theta_j/2) with a final prod_j cos(theta_j/2)
    rescale, so every intermediate magnitude stays bounded by 1.  Passing
    `angles` overrides the uniform `theta` with per-qubit rotations.
    """
    n = code.n
    k = code.k
    flip, cls, nchk = _axis_tables(code, axis)
    N = 1 << (nchk + k)
    packed = [(flip[j] << k) | cls[j] for j in range(n)]
    if angles is None:
        ts = [-1j * math.tan(theta / 2.0)] * n
        scale = math.cos(theta / 2.0) ** n
    else:
        ts = [-1j * math.tan(float(a) / 2.0) for a in angles]
        scale = float(np.prod(np.cos(np.asarray(angles) / 2.0)))
    arr = np.zeros(N, dtype=dtype)
    arr[0] = 1.0
    scratch = np.empty(N, dtype=dtype)
    for j in range(n):
        t = ts[j]
        f = packed[j]
        if f == 0:
            arr *= (1.0 + t)
            continue
        np.copyto(scratch, arr)
        _xor_roll_inplace(scratch, f)
        arr += t * scratch
    return arr * scale


def _xor_roll_inplace(arr: np.ndarray, f: int) -> None:
    """arr[idx] <- arr[idx ^ f] in place, one set bit of f at a time."""
    while f:
        bit = (f & -f).bit_length() - 1
        a = arr.reshape(-1, 2, 1 << bit)
        a[:, 0, :], a[:, 1, :] = a[:, 1, :].copy(), a[:, 0, :].copy()
        f ^= 1 << bit


def dp_infidelity(code: CSSCode, theta: float, axis: str = "X",
                  corr_cls: np.ndarray | None = None,
                  dtype=np.complex128) -> float:
    """Exact 1 - F for the minimum-weight decoder, all error weights.

    Cancellation-free: the sum runs only over the (sector, class) entries whose
    class differs from the correction class, so no large-minus-large
    subtraction is performed.
    """
    k = code.k
    _, _, nchk = _axis_tables(code, axis)
    if corr_cls is None:
        corr_cls = correction_classes(code, axis)
    arr = dp_amplitudes(code, theta, axis, dtype)
    A = arr.reshape(1 << nchk, 1 << k)
    cls_idx = np.arange(1 << k)[None, :]
    bad = cls_idx != corr_cls[:, None]
    return float(np.sum(np.abs(A[bad]) ** 2))
