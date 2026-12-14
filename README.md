# Exact Sector-Sum Laws for Stabilizer and Quantum LDPC Codes Under Coherent Errors

Code and data accompanying the manuscript *"Exact Sector-Sum Laws for Stabilizer
and Quantum LDPC Codes Under Coherent Errors"* by **Kanishk Bakshi** (Tsinghua
University).

Coherent over-rotations interfere in amplitude rather than adding in
probability, so the logical performance of a quantum error-correcting code after
decoding can depart sharply from the Pauli-twirled prediction. This repository
derives and verifies the exact leading-order sector-sum laws for that regime.
The central object is the minimum-weight coset-occupancy table `{n_{sigma,L}}`,
which fixes the entire logical channel. From it we obtain exact infidelity and
worst-case diamond-distance prefactors, a sharp single-logical versus
multi-logical dichotomy, an exact `O(d^5)` transfer matrix for the rotated
surface code through `d = 51`, and a calibration-blind two-qubit Clifford
recovery that beats both Pauli decoding and Pauli twirling on
bivariate-bicycle qLDPC codes.

## Install

```bash
pip install -r requirements.txt
```

## Layout

```
csl/            Core library (one flat package)
experiments/    The twelve experiment scripts
tools/          Optional C helpers
data/           CSV and JSON datasets produced by the experiments
```

`csl` provides the CSS code construction, GF(2) algebra, exact dense and
bitstring channel oracles, the sector-sum and multi-logical sector laws, the
mixed-noise and Walsh–Clifford machinery, the code zoo, and the diamond-distance
Schur-multiplier tools. Each experiment script is self-contained and writes its
results into `data/`.

## Running the experiments

All scripts are run from the repository root:

```bash
export PYTHONPATH=.            # Windows: set PYTHONPATH=.

python experiments/multilogical_qldpc.py       # multi-logical sector-sum law
python experiments/mixed_noise.py              # mixed coherent + stochastic law
python experiments/surface_validity.py         # validity radius of the law
python experiments/decoder_d4_and_frames.py    # surface d=4 and Pauli frames
python experiments/clifford_robustness.py      # Clifford robustness

python experiments/diamond_law.py              # diamond-distance law
python experiments/bb_landscape.py             # bivariate-bicycle landscape
python experiments/readout_sensitivity.py      # readout-error sensitivity
python experiments/multiround_clifford.py      # deferred Clifford frame
python experiments/surface_asymptotics.py      # surface asymptotics to d = 51
python experiments/general_3d_axis.py          # arbitrary 3D rotation axes
python experiments/cnot_spacetime_circuit.py   # gate-level CNOT trajectories
```

Runtimes range from a few seconds to about five minutes; the two longest are
`general_3d_axis.py` (~4 min) and `cnot_spacetime_circuit.py` (~5.5 min).

The optional C helpers can be built with

```bash
gcc -O3 -o tools/surface_enumerator tools/surface_enumerator.c
gcc -O3 -o tools/surface_anatomy    tools/surface_anatomy.c
```

## Data

`data/` holds the CSV and JSON outputs quoted in the paper. `data/code_cache/`
contains the cached logical-operator data for the code zoo, which the scripts
read to avoid recomputation.

## License

MIT. See [LICENSE](LICENSE).

## Citation

```bibtex
@misc{Bakshi2026code,
  author       = {Bakshi, Kanishk},
  title        = {{LDPC-Codes-Under-Coherent-Errors}: Code and datasets for
                  exact sector-sum laws under coherent errors},
  year         = {2026},
  howpublished = {\url{https://github.com/kanishkbakshi-quantum/LDPC-Codes-Under-Coherent-Errors}}
}
```
