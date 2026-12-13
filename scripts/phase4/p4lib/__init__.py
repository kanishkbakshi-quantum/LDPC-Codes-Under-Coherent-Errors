"""Phase-4 library: exact diamond-distance sector laws, BB landscape, readout.

Everything here lives under `scripts/phase4/` on purpose.  `scripts/tools/
hashcheck.py` hashes the ENTIRE `src/csl/*.py` tree, so adding a single file
there would invalidate `data/slow_manifest.json` and fail `make verify`.
Keeping Phase-4 code out of `src/csl/` leaves `hashcheck.py` and
`criteria.py` green.

The Phase-3 library is imported, not modified: it already provides the CSS
code zoo, the exact dense/bitstring channel oracles and the sector occupancy
tables that the Phase-4 diamond-distance machinery is built on.

Modules
-------
diamond   Exact logical channel, Schur-multiplier form, diamond distance.
"""
from __future__ import annotations

__all__ = ["diamond"]
