# Exact Sector-Sum Laws for Stabilizer and Quantum LDPC Codes Under Coherent Errors

**Kanishk Bakshi** — Tsinghua University

Reproducible code and data for the manuscript *"Exact Sector-Sum Laws for
Stabilizer and Quantum LDPC Codes Under Coherent Errors."*

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src pytest tests/ -m "not slow"
```

On Windows PowerShell, set `$env:PYTHONPATH = "src"` first.

## What each script reproduces

| Script | Theorem / result |
|---|---|
| `scripts/p3_1_multilogical.py` | **Thm. 1** calibration-blind CPTP polar-unitary optimality; **Thm. 2** multi-logical sector-sum law (anchored and unanchored sectors) |
| `scripts/p3_2_mixed_noise.py` | Mixed coherent–stochastic Bernstein law; linear vs quadratic sensitivity to coherence fraction |
| `scripts/p3_3_scaling_validity.py` | Rotated surface-code sector-multiplicity anatomy and the $10\%$ validity radius $\theta_{10\%}(d)$ |
| `scripts/p3_4_hardware_upgrades.py` | Pauli-frame / decoder upgrade benchmarks on $d=4$ and multi-round virtual $Z$-frames |
| `scripts/p3_5_walsh_robustness.py` | Robustness of the Walsh–Hadamard recovery under angle heterogeneity |
| `scripts/p4_1_diamond_law.py` | **Thm. 3** exact $k=1$ diamond parity duality (binomial telescope vs $\Omega\equiv0$) |
| `scripts/p4_2_bb_landscape.py` | Bivariate-bicycle qLDPC landscape; **Thm. 5** Schur-deficit law and Clifford superiority |
| `scripts/p4_3_noisy_syndrome.py` | Static-syndrome readout-repetition sensitivity |
| `scripts/p4_4_multiround_clifford.py` | **Thm. 6** deferred Clifford-frame compilation, multi-round memory, gate break-even |
| `scripts/p4_5_surface_asymptotics.py` | **Thm. 4** exact $O(d^5)$ alternating-slab transfer matrix through $d=51$ and the algebraic penalty limit |

## Layout

```
src/csl/            Core library (CSS codes, sector decomposition, exact
                    infidelity and diamond evaluators, SDP machinery).
scripts/            The ten scripts above, plus p3lib/ and p4lib/ helpers.
data/               CSV datasets used by the tables and tests.
tools/b2_fast/      Portable C enumerator (source only, optional).
tests/              Fast test suite with dense-oracle cross-checks.
```

## Optional C enumerator

```bash
gcc -O3 -o tools/b2_fast/b2_fast tools/b2_fast/b2_fast.c
```

## License

MIT. See [LICENSE](LICENSE).

## Citation
Please cite this Github directory Directly

```bibtex
@article{Bakshi2026SectorSum,
  author  = {Bakshi, Kanishk},
  title   = {Exact Sector-Sum Laws for Stabilizer and Quantum {LDPC} Codes
             Under Coherent Errors},
  journal =,
  year    = {2026},
  note    = {Manuscript in preparation}
}
```
