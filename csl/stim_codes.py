"""Independent construction of the rotated surface code by probing stim circuits.

Method: stim's rotated memory circuit measures one check type per round.  We
inject a deterministic single-qubit depolarising error after the data reset and
read which detectors fire.  A depolarising error is X, Y or Z with equal
probability, so we sample many shots and record, for each detector, whether it
fires in a majority of shots.  Grouping data qubits by identical detector
patterns recovers the check supports.

This is independent of the explicit construction in `csl.zoo`: it uses only the
circuit that stim generates.
"""
from __future__ import annotations

import stim

from .codes import StabiliserCode
from .zoo import _find_logicals
from .pauli import Pauli, gf2_basis, symplectic_vector, weight


def _data_qubits(circuit: stim.Circuit) -> list[int]:
    """Data qubits sit at odd (x, y) coordinates in stim's rotated layout."""
    data: list[int] = []
    for inst in circuit.flattened():
        if inst.name != "QUBIT_COORDS":
            continue
        q = inst.targets_copy()[0].value
        x, y = inst.gate_args_copy()[:2]
        if int(x) % 2 == 1 and int(y) % 2 == 1:
            data.append(q)
    return sorted(data)


def _probe(memory: str, d: int, shots: int = 400) -> dict[int, set[int]]:
    """Inject a depolarising error on each data qubit; record detectors that fire."""
    base = stim.Circuit.generated(
        f"surface_code:rotated_{memory}",
        distance=d,
        rounds=2,
        after_clifford_depolarization=0.0,
        before_measure_flip_probability=0.0,
        after_reset_flip_probability=0.0,
        before_round_data_depolarization=0.0,
    )
    reset_gate = "RX" if memory == "memory_x" else "R"
    data = _data_qubits(base)

    out: dict[int, set[int]] = {}
    for q in data:
        c = stim.Circuit()
        for inst in base:
            c.append(inst)
            if inst.name == reset_gate:
                c.append(stim.Circuit(f"DEPOLARIZE1(1) {q}"))
        dets, _ = c.compile_detector_sampler().sample(shots=shots, separate_observables=True)
        counts = dets.sum(axis=0)
        out[q] = {int(i) for i in range(len(counts)) if counts[i] > shots // 2}
    return out


def surface_code_from_stim(d: int) -> StabiliserCode:
    """Recover the rotated surface code's stabilisers by probing stim.

    Each detector corresponds to one check.  A data qubit q is in the support of
    that check iff injecting an error on q fires the detector.  So we invert the
    probe: for each detector index, collect the qubits that fire it.
    """
    x_check_probe = _probe("memory_x", d)   # detectors here are X-checks
    z_check_probe = _probe("memory_z", d)   # detectors here are Z-checks

    data = sorted(x_check_probe)
    index = {q: i for i, q in enumerate(data)}
    n = len(data)

    def checks_from_probe(probe: dict[int, set[int]]) -> list[int]:
        """Invert {qubit: detectors} into a list of check supports."""
        by_detector: dict[int, int] = {}
        for q, dets in probe.items():
            for det in dets:
                by_detector[det] = by_detector.get(det, 0) | (1 << index[q])
        return list(by_detector.values())

    x_checks = checks_from_probe(x_check_probe)
    z_checks = checks_from_probe(z_check_probe)
    gens: list[Pauli] = [(m, 0) for m in x_checks] + [(0, m) for m in z_checks]

    from .zoo import _find_logicals
    lx, lz = _find_logicals(gens, n)
    return StabiliserCode(gens=gens, logical_x=lx, logical_z=lz, n=n,
                          name=f"surface d={d} (stim)")


def compare_with_explicit(d: int) -> dict:
    """Compare the stim-probed code with the explicit construction.

    The two constructions use different qubit orderings and lattice
    orientations, so we compare invariants that do not depend on labelling:
    n, rank, axial distance, and the weight enumerator of the stabiliser group.
    """
    from collections import Counter

    from .zoo import rotated_surface

    explicit = rotated_surface(d)
    probed = surface_code_from_stim(d)

    def wenum(code: StabiliserCode) -> dict[int, int]:
        """Weight enumerator of the stabiliser group, or of the generators if
        the group is too large to enumerate."""
        try:
            c: Counter[int] = Counter()
            for g in code.stabiliser_group(limit=1 << 16):
                c[weight(g)] += 1
            return dict(sorted(c.items()))
        except ValueError:
            c = Counter(weight(g) for g in code.gens)
            return {"generators": dict(sorted(c.items()))}

    return {
        "d": d,
        "n_explicit": explicit.n,
        "n_probed": probed.n,
        "rank_explicit": explicit.rank,
        "rank_probed": probed.rank,
        "d_ax_explicit": explicit.axial_distance("X"),
        "d_ax_probed": probed.axial_distance("X"),
        "same_n": explicit.n == probed.n,
        "same_rank": explicit.rank == probed.rank,
        "same_distance": explicit.axial_distance("X") == probed.axial_distance("X"),
        "same_weight_enumerator": wenum(explicit) == wenum(probed),
    }


# ---------------------------------------------------------------- colour code
def _colour_data_qubits(circuit: stim.Circuit) -> list[int]:
    """Data qubits are the ones that are CX controls but never measured."""
    data: set[int] = set()
    anc: set[int] = set()
    for inst in circuit.flattened():
        if inst.name in ("MR", "M", "MX", "MY"):
            for t in inst.targets_copy():
                if t.is_qubit_target:
                    anc.add(t.value)
        elif inst.name in ("CX", "CNOT"):
            ts = inst.targets_copy()
            for k in range(0, len(ts), 2):
                data.add(ts[k].value)
                anc.add(ts[k + 1].value)
    return sorted(data - anc)


def colour_code_from_stim(d: int) -> StabiliserCode:
    """Triangular 6.6.6 colour code recovered from stim's circuit structure.

    stim's `color_code:memory_xyz` circuit measures both X and Z checks on the
    same faces (the code is self-dual).  The faces are read directly from the
    CX(data, ancilla) pairs: each ancilla measures the product of Z (or X) on
    the data qubits it is coupled to.

    Probing the detectors does not work here because the colour code's
    detectors are differences between rounds, so a single-qubit error fires a
    pattern that does not identify the face.
    """
    from collections import defaultdict

    base = stim.Circuit.generated(
        "color_code:memory_xyz", distance=d, rounds=2,
        after_clifford_depolarization=0.0,
        before_measure_flip_probability=0.0,
        after_reset_flip_probability=0.0,
        before_round_data_depolarization=0.0,
    )
    # Only the FIRST round's CX pairs define the faces.  Later rounds reuse
    # the ancillas as controls, which would corrupt the grouping.
    # The ancillas are the CX *targets* in the first round.  The MR list also
    # contains the data qubits (the final data measurement), so it cannot be
    # used to identify the ancillas.
    data: set[int] = set()
    anc: set[int] = set()
    by_anc: dict[int, set[int]] = defaultdict(set)
    first_round_done = False
    for inst in base.flattened():
        if inst.name in ("MR", "M", "MX", "MY"):
            first_round_done = True
        elif inst.name in ("CX", "CNOT") and not first_round_done:
            ts = inst.targets_copy()
            for k in range(0, len(ts), 2):
                c_, t_ = ts[k].value, ts[k + 1].value
                data.add(c_)
                anc.add(t_)
                by_anc[t_].add(c_)
    data = sorted(data - anc)
    n = len(data)
    idx = {q: k for k, q in enumerate(data)}

    faces = []
    for a in sorted(by_anc):
        m = 0
        for q in by_anc[a]:
            m |= 1 << idx[q]
        faces.append(m)

    # Self-dual: X and Z stabilisers are the same faces.
    gens = [(m, 0) for m in faces] + [(0, m) for m in faces]
    lx, lz = _find_logicals(gens, n)
    return StabiliserCode(gens=gens, logical_x=lx, logical_z=lz, n=n,
                          name=f"colour666 d={d}")


def unrotated_planar_from_stim(d: int) -> StabiliserCode:
    """Unrotated planar surface code, built from stim's circuit.

    stim's `surface_code:unrotated_memory_x` gives n = d^2 + (d-1)^2 data
    qubits (13 at d=3, 41 at d=5) and n-1 checks.  The checks are weight-3 and
    weight-4, NOT the weight-2 and weight-4 of the classical unrotated code:
    the boundary checks are odd-weight.

    That is not a defect in the construction.  It means the even-weight
    hypothesis of the sector-sum law FAILS for this code, and `sector_law`
    reports `even_weight_hypothesis=False` and falls back to the decoder-based
    sum.  With that fallback the law reproduces the dense direct decoder:

        d=3 X: gamma = 33/16 = 2.062500, direct/theta^4 = 2.062267 (rel 1.1e-4)
        d=3 Z: gamma = 27/16 = 1.687500, direct/theta^4 = 1.687361 (rel 8.2e-5)

    The earlier "2.67x mismatch" was the anchor construction silently dropping
    57 of the 66 sectors, not a malformed code.
    """
    import stim

    circ = stim.Circuit.generated("surface_code:unrotated_memory_x",
                                  distance=d, rounds=1)
    data: list[int] = []
    anc: list[int] = []
    for inst in circ:
        if inst.name == "RX":
            data.extend(t.value for t in inst.targets_copy())
        elif inst.name == "R":
            anc.extend(t.value for t in inst.targets_copy())

    # The CX pairs of the FIRST round only: stop at the first MR, because later
    # rounds reuse the ancillas as controls.
    supports: dict[int, set[int]] = {a: set() for a in anc}
    hset: set[int] = set()
    for inst in circ:
        if inst.name == "MR":
            break
        if inst.name == "H":
            hset.update(t.value for t in inst.targets_copy())
        elif inst.name == "CX":
            ts = inst.targets_copy()
            for i in range(0, len(ts), 2):
                c, t = ts[i].value, ts[i + 1].value
                if t in supports:
                    supports[t].add(c)
                elif c in supports:
                    supports[c].add(t)

    idx = {q: i for i, q in enumerate(data)}
    n = len(data)
    xg: list[int] = []
    zg: list[int] = []
    for a in anc:
        m = 0
        for q in supports[a]:
            if q in idx:
                m |= 1 << idx[q]
        if not m:
            continue
        (xg if a in hset else zg).append(m)

    gens = [(m, 0) for m in xg] + [(0, m) for m in zg]
    lx, lz = _find_logicals(gens, n)
    return StabiliserCode(gens=gens, logical_x=lx, logical_z=lz, n=n,
                          name=f"unrotated d={d}")