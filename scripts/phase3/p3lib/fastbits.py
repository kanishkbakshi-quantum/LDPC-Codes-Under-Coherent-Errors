"""Vectorised weight-truncated pure-axis bitstring evaluator.

For uniform angles the amplitude of a weight-w error is a single constant

    amp_w = cos(theta/2)^(n-w) * (-i sin(theta/2))^w,

so the class-resolved amplitude sum factorises into *integer counts* per
(syndrome, logical class, weight) times amp_w.  Counting is done with numpy
over all C(n, w) combinations, which makes n = 49, w = 6 (rotated surface code
d = 7) affordable where the pure-Python route in `exact.py` is not.

The counts are theta-independent, so one instance can be evaluated at many
angles; that is what the theta_10% scan needs.

The residual logical class of an error e is cls(e) XOR cls(e_corr(syn(e))), and
e_corr depends only on the syndrome, so

    1 - F = sum_s sum_{c != cls(e_corr(s))} |b_{s,c}|^2,
    b_{s,c} = sum_w counts_w[(s, c)] * amp_w.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .css import CSSCode

_CHUNK = 1_000_000


def _tables(code: CSSCode, axis: str) -> tuple[np.ndarray, np.ndarray, int]:
    flip = code._flip_x if axis == "X" else code._flip_z
    cls = code._cls_x if axis == "X" else code._cls_z
    nchk = len(code.HZ) if axis == "X" else len(code.HX)
    return (np.array(flip, dtype=np.int64), np.array(cls, dtype=np.int64), nchk)


def _combos(n: int, w: int, chunk: int = _CHUNK):
    """Yield int16 arrays of shape (rows, w) of index combinations."""
    if w == 0:
        yield np.zeros((1, 0), dtype=np.int16)
        return
    it = itertools.combinations(range(n), w)
    while True:
        block = list(itertools.islice(it, chunk))
        if not block:
            return
        flat = np.fromiter(itertools.chain.from_iterable(block), dtype=np.int16,
                           count=len(block) * w)
        yield flat.reshape(-1, w)


def _syn_cls(combos: np.ndarray, flip: np.ndarray, cls: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray]:
    syn = np.zeros(len(combos), dtype=np.int64)
    cl = np.zeros(len(combos), dtype=np.int64)
    for i in range(combos.shape[1]):
        col = combos[:, i].astype(np.int64)
        syn ^= flip[col]
        cl ^= cls[col]
    return syn, cl


class FastBitstring:
    """Theta-independent class counts, evaluable at many angles."""

    def __init__(self, code: CSSCode, axis: str = "X",
                 max_weight: int | None = None) -> None:
        n = code.n
        if max_weight is None:
            max_weight = n
        self.code = code
        self.axis = axis
        self.n = n
        self.k = code.k
        self.max_weight = max_weight
        flip, cls, nchk = _tables(code, axis)

        # Minimum-weight correction class per syndrome, filled in increasing
        # weight order so the first hit is the minimum-weight one.
        corr = np.full(1 << nchk, -1, dtype=np.int8)
        corr[0] = 0

        keys_parts: list[np.ndarray] = []
        cnt_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        for w in range(max_weight + 1):
            kparts: list[np.ndarray] = []
            for combos in _combos(n, w):
                syn, cl = _syn_cls(combos, flip, cls)
                if w:
                    free = corr[syn] < 0
                    if free.any():
                        corr[syn[free]] = cl[free].astype(np.int8)
                kparts.append((syn << self.k) | cl)
            keys_w = np.concatenate(kparts)
            del kparts
            uniq, cnt = np.unique(keys_w, return_counts=True)
            del keys_w
            keys_parts.append(uniq)
            cnt_parts.append(cnt.astype(np.int64))
            w_parts.append(np.full(len(uniq), w, dtype=np.int8))

        self.keys = np.concatenate(keys_parts)
        self.counts = np.concatenate(cnt_parts)
        self.wts = np.concatenate(w_parts)
        del keys_parts, cnt_parts, w_parts

        self.corr = corr
        self.syn = self.keys >> self.k
        self.cls = self.keys & ((1 << self.k) - 1)
        self.target = self.corr[self.syn]
        if (self.target < 0).any():
            raise AssertionError(
                f"{code.name}: {int((self.target < 0).sum())} reachable "
                f"syndromes have no weight-<={max_weight} correction")
        self._prepare()

    def _prepare(self) -> None:
        uniq, inv = np.unique(self.keys, return_inverse=True)
        self._idx = inv
        syn_u = uniq >> self.k
        cls_u = uniq & ((1 << self.k) - 1)
        self._keep_u = cls_u != self.corr[syn_u]

    def amplitudes(self, theta: float) -> np.ndarray:
        c = math.cos(theta / 2.0)
        s = math.sin(theta / 2.0)
        return np.array([c ** (self.n - w) * (-1j * s) ** w
                         for w in range(self.max_weight + 1)], dtype=complex)

    def infidelity(self, theta: float) -> float:
        amp = self.amplitudes(theta)
        vals = self.counts * amp[self.wts]
        b = (np.bincount(self._idx, weights=vals.real)
             + 1j * np.bincount(self._idx, weights=vals.imag))
        return float(np.sum(np.abs(b[self._keep_u]) ** 2))
