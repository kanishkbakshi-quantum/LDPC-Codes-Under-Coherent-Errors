"""Coherent-error susceptibility and sector-sum laws for stabilizer and qLDPC codes.

Modules
-------
codes           Stabiliser code representation and CSS construction.
pauli           Pauli algebra, GF(2) helpers, symplectic vectors.
gf2             GF(2) linear algebra (rank, nullspace, canonical logicals).
css             CSS code construction with structural assertions.
direct          Exact dense and truncated channel infidelity.
infidelity      Leading-order infidelity coefficients.
sdp             Semidefinite (Choi) optimality bounds.
optimum         Optimal calibration-blind recovery.
multiangle      Multi-angle and ensemble-averaged laws.
general_axis    Arbitrary 3D Bloch-sphere rotation axes.
sector          Sector-sum law (single-logical, general axis).
multilogical_sector
                Multi-logical sector decomposition and occupancy tables.
exact           Exact dense / bitstring channel evaluators (validation oracles).
mixed           Exact mixed coherent + stochastic noise law.
dense_mixed     Dense mixed-noise reference channel.
fastbits        Fast bitstring channel evaluation.
dpbits          Dynamic-programming bitstring helpers.
walsh           Walsh-Clifford transition and heterogeneous angles.
qldpc_codes     The code zoo (Hamming, toric, BB qLDPC, surface d=4, ...).
diamond         Exact logical channel, Schur-multiplier form, diamond distance.
simulator       Pauli-channel simulator.
stim_codes      Stim-based code helpers.
surface_scaling Rotated surface-code scaling.
zoo             Named code catalogue.
"""
from __future__ import annotations

from .codes import StabiliserCode
from .direct import dense_infidelity, truncated_infidelity
from .general_axis import (
    gamma_general_axis,
    pauli_max_loss,
    polar_loss,
    sector_polynomials,
)
from .multiangle import (
    ensemble_average,
    ensemble_average_gaussian,
    multi_angle_law,
    multi_angle_law_even,
)
from .pauli import Pauli, commutes, multiply, weight
from .sector import (SectorLawResult, decoder_infidelity, law_sector_terms,
                     reconcile, sector_law)
from .zoo import ALL_CODES, rotated_surface

__all__ = [
    "StabiliserCode",
    "Pauli",
    "commutes",
    "multiply",
    "weight",
    "SectorLawResult",
    "sector_law",
    "law_sector_terms",
    "decoder_infidelity",
    "reconcile",
    "dense_infidelity",
    "truncated_infidelity",
    "gamma_general_axis",
    "pauli_max_loss",
    "polar_loss",
    "sector_polynomials",
    "ensemble_average",
    "ensemble_average_gaussian",
    "multi_angle_law",
    "multi_angle_law_even",
    "ALL_CODES",
    "rotated_surface",
]
