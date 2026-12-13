"""Phase-3 library: multi-logical CSS sector analysis, exact channels, codes.

Everything here lives under `scripts/phase3/` on purpose.  `scripts/tools/
hashcheck.py` hashes the ENTIRE `src/csl/*.py` tree (`tree_digest(ROOT/"src"/
"csl")`), so adding a single file there would invalidate `data/slow_manifest.
json` and fail `make verify`.  Keeping Phase-3 code out of `src/csl/` leaves
`hashcheck.py` and `criteria.py` green.

Modules
-------
gf2      GF(2) linear algebra (rank, nullspace, canonical logicals).
css      CSS code construction with structural assertions.
sector   Multi-logical sector decomposition and the sector-sum laws.
exact    Exact dense / bitstring channel evaluators (validation oracles).
codes3   The Phase-3 code zoo (Hamming, toric, BB qLDPC, surface d=4, ...).
mixed    Exact mixed coherent + stochastic noise law.
"""
from __future__ import annotations

__all__ = ["gf2", "css", "sector", "exact", "codes3", "mixed"]
