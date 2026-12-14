"""WP-2.0: state-vector simulator for coherent Clifford + rotation circuits.

Gates: H, S, CX, CZ, Rx/Ry/Rz(angle).  Mid-circuit measurement and reset are
handled by exact branching on the measurement record, so a circuit with m
measurements produces 2^m branches with exact amplitudes.

The logical channel is extracted by entanglement fidelity with a reference
qubit: prepare a Bell pair between the reference and the logical block, run the
noisy circuit, decode from the detector record, and compute the fidelity of the
resulting two-qubit state against the Bell state.

This module is deliberately independent of `csl.direct`: it simulates the
circuit, not the code-capacity model.  The two must agree on the code-capacity
limit, which is what `tests/test_simulator.py` checks.
"""
from __future__ import annotations

import cmath
import itertools
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- gates
I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
H2 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S2 = np.array([[1, 0], [0, 1j]], dtype=complex)


def rx(a: float) -> np.ndarray:
    c, s = np.cos(a / 2), np.sin(a / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def ry(a: float) -> np.ndarray:
    c, s = np.cos(a / 2), np.sin(a / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(a: float) -> np.ndarray:
    return np.array([[cmath.exp(-0.5j * a), 0], [0, cmath.exp(0.5j * a)]],
                    dtype=complex)


# ---------------------------------------------------------------- circuit
@dataclass
class Gate:
    name: str
    qubits: tuple[int, ...]
    matrix: np.ndarray | None = None
    angle: float | None = None


@dataclass
class Circuit:
    """A gate list on `n` qubits, with optional mid-circuit measurement."""

    n: int
    gates: list[Gate] = field(default_factory=list)

    def h(self, q: int) -> "Circuit":
        self.gates.append(Gate("h", (q,), H2))
        return self

    def s(self, q: int) -> "Circuit":
        self.gates.append(Gate("s", (q,), S2))
        return self

    def x(self, q: int) -> "Circuit":
        self.gates.append(Gate("x", (q,), X2))
        return self

    def z(self, q: int) -> "Circuit":
        self.gates.append(Gate("z", (q,), Z2))
        return self

    def rx(self, q: int, a: float) -> "Circuit":
        self.gates.append(Gate("rx", (q,), rx(a), a))
        return self

    def ry(self, q: int, a: float) -> "Circuit":
        self.gates.append(Gate("ry", (q,), ry(a), a))
        return self

    def rz(self, q: int, a: float) -> "Circuit":
        self.gates.append(Gate("rz", (q,), rz(a), a))
        return self

    def cx(self, c: int, t: int) -> "Circuit":
        self.gates.append(Gate("cx", (c, t)))
        return self

    def cz(self, c: int, t: int) -> "Circuit":
        self.gates.append(Gate("cz", (c, t)))
        return self

    def measure(self, q: int) -> "Circuit":
        self.gates.append(Gate("measure", (q,)))
        return self

    def reset(self, q: int) -> "Circuit":
        self.gates.append(Gate("reset", (q,)))
        return self


# ---------------------------------------------------------------- simulator
def _apply_1q(state: np.ndarray, U: np.ndarray, q: int, n: int) -> np.ndarray:
    """Apply a 1-qubit gate to qubit q.  Qubit 0 is the most significant bit."""
    shape = [2] * n
    t = state.reshape(shape)
    t = np.moveaxis(t, q, 0)
    sh = t.shape
    t = (U @ t.reshape(2, -1)).reshape(sh)
    t = np.moveaxis(t, 0, q)
    return t.reshape(-1)


def _apply_2q(state: np.ndarray, U: np.ndarray, a: int, b: int,
              n: int) -> np.ndarray:
    shape = [2] * n
    t = state.reshape(shape)
    t = np.moveaxis(t, [a, b], [0, 1])
    sh = t.shape
    t = (U @ t.reshape(4, -1)).reshape(sh)
    t = np.moveaxis(t, [0, 1], [a, b])
    return t.reshape(-1)


CX = np.array([[1, 0, 0, 0],
               [0, 1, 0, 0],
               [0, 0, 0, 1],
               [0, 0, 1, 0]], dtype=complex)
CZ = np.diag([1, 1, 1, -1]).astype(complex)


@dataclass
class Branch:
    """One measurement record and its (unnormalised) state."""

    record: tuple[int, ...]
    state: np.ndarray
    prob: float


def run(circuit: Circuit, initial: np.ndarray | None = None,
        max_branches: int = 1 << 16) -> list[Branch]:
    """Run the circuit, branching exactly on every measurement.

    Returns one Branch per measurement record, with the state normalised and
    `prob` the Born probability of that record.
    """
    n = circuit.n
    dim = 2 ** n
    if initial is None:
        state = np.zeros(dim, dtype=complex)
        state[0] = 1.0
    else:
        state = np.asarray(initial, dtype=complex).copy()

    branches = [Branch(record=(), state=state, prob=1.0)]
    for g in circuit.gates:
        new_branches = []
        for br in branches:
            if g.name == "measure":
                q = g.qubits[0]
                p0, p1, s0, s1 = _measure_1q(br.state, q, n)
                if p0 > 1e-14:
                    new_branches.append(Branch(br.record + (0,), s0,
                                               br.prob * p0))
                if p1 > 1e-14:
                    new_branches.append(Branch(br.record + (1,), s1,
                                               br.prob * p1))
            elif g.name == "reset":
                q = g.qubits[0]
                p0, p1, s0, s1 = _measure_1q(br.state, q, n)
                if p0 > 1e-14:
                    new_branches.append(Branch(br.record, s0, br.prob * p0))
                if p1 > 1e-14:
                    # Reset to |0>: apply X to the collapsed |1> branch.
                    s1 = _apply_1q(s1, X2, q, n)
                    new_branches.append(Branch(br.record, s1, br.prob * p1))
            elif g.name == "cx":
                new_branches.append(Branch(br.record,
                                           _apply_2q(br.state, CX, *g.qubits, n),
                                           br.prob))
            elif g.name == "cz":
                new_branches.append(Branch(br.record,
                                           _apply_2q(br.state, CZ, *g.qubits, n),
                                           br.prob))
            else:
                new_branches.append(Branch(br.record,
                                           _apply_1q(br.state, g.matrix,
                                                     g.qubits[0], n),
                                           br.prob))
        branches = new_branches
        if len(branches) > max_branches:
            raise ValueError(f"branching exceeded {max_branches}")
    # The Born probabilities must sum to the norm of the initial state.
    total = sum(b.prob for b in branches)
    expected = float(np.vdot(initial if initial is not None else
                             np.eye(1, dim, 0, dtype=complex).reshape(-1),
                             initial if initial is not None else
                             np.eye(1, dim, 0, dtype=complex).reshape(-1)).real)
    if abs(total - expected) > 1e-9 * max(1.0, expected):
        raise AssertionError(
            f"branch probabilities sum to {total:.12f}, expected {expected:.12f}")
    return branches


def _measure_1q(state: np.ndarray, q: int, n: int):
    """Project qubit q onto |0> and |1>, returning (p0, p1, s0, s1)."""
    shape = [2] * n
    t = state.reshape(shape)
    idx0 = [slice(None)] * n
    idx1 = [slice(None)] * n
    idx0[q] = 0
    idx1[q] = 1
    a = t[tuple(idx0)].reshape(-1)
    b = t[tuple(idx1)].reshape(-1)
    p0 = float(np.vdot(a, a).real)
    p1 = float(np.vdot(b, b).real)
    s0 = np.zeros_like(state)
    s1 = np.zeros_like(state)
    if p0 > 1e-14:
        t0 = np.zeros(shape, dtype=complex)
        t0[tuple(idx0)] = a.reshape(t[tuple(idx0)].shape)
        s0 = t0.reshape(-1) / np.sqrt(p0)
    if p1 > 1e-14:
        t1 = np.zeros(shape, dtype=complex)
        t1[tuple(idx1)] = b.reshape(t[tuple(idx1)].shape)
        s1 = t1.reshape(-1) / np.sqrt(p1)
    return p0, p1, s0, s1


# ---------------------------------------------------------------- fidelity
def entanglement_fidelity(branches: list[Branch], reference: int,
                          logical: int, decoder) -> float:
    """Entanglement fidelity of the decoded logical channel.

    `decoder(record) -> int` maps a measurement record to a logical correction
    (0 = identity, 1 = X).  The reference qubit is `reference` and the logical
    qubit is `logical`; the initial state must be a Bell pair between them.
    """
    n = int(np.log2(len(branches[0].state)))
    total = 0.0
    for br in branches:
        corr = decoder(br.record)
        st = br.state
        if corr:
            st = _apply_1q(st, X2, logical, n)
        # Project the reference and logical qubits onto the Bell state.
        amp = _bell_amplitude(st, reference, logical, n)
        total += br.prob * abs(amp) ** 2
    return float(total)


def _bell_amplitude(state: np.ndarray, a: int, b: int, n: int) -> complex:
    """<Phi+|state> with |Phi+> = (|00> + |11>)/sqrt(2) on qubits a and b."""
    shape = [2] * n
    t = state.reshape(shape)
    idx = [slice(None)] * n
    idx[a] = 0
    idx[b] = 0
    amp00 = t[tuple(idx)].reshape(-1)[0] if t[tuple(idx)].size else 0.0
    idx[a] = 1
    idx[b] = 1
    amp11 = t[tuple(idx)].reshape(-1)[0] if t[tuple(idx)].size else 0.0
    return (amp00 + amp11) / np.sqrt(2)


# ---------------------------------------------------------------- logical channel
def logical_matrix(circuit: Circuit, codewords: np.ndarray,
                   data_qubits: list[int], ancilla_qubits: list[int],
                   decoder) -> dict[tuple[int, ...], np.ndarray]:
    """Extract the sector logical matrices M_s = V^dag C_s P_s U V.

    `codewords` is a (2^n, 2) array whose columns are the encoded |0_L> and
    |1_L>.  `data_qubits` are the qubits that carry the code, `ancilla_qubits`
    the ones that are measured, and `decoder(record)` returns the list of data
    qubits to flip for that measurement record.

    Returns, per measurement record, the 2x2 matrix M_s whose entries are
    <i_L| C_s P_s U |j_L>.  The sector entanglement fidelity is
    |Tr(M_s)|^2/4 and the total is the sum over records.
    """
    n = circuit.n
    out: dict[tuple[int, ...], np.ndarray] = {}
    for j in range(codewords.shape[1]):
        branches = run(circuit, initial=codewords[:, j])
        for br in branches:
            st = br.state
            for q in decoder(br.record):
                st = _apply_1q(st, X2, q, n)
            # Overlap with each codeword, restricted to the data qubits: the
            # ancillas are in the state vector and must be traced out, which
            # for a measured record means projecting them onto the record.
            # The branch state is normalised, so the overlap with a codeword is
            # the *conditional* amplitude.  The joint amplitude carries the
            # branch's Born weight, sqrt(p_b): the post-measurement state is
            # sum_b sqrt(p_b) |b> (x) |state_b>.  Omitting this factor makes the
            # sector matrices incoherent and turns a theta^4 infidelity into
            # theta^2.
            col = np.sqrt(br.prob) * np.array(
                [_data_overlap(codewords[:, i], st, data_qubits,
                               ancilla_qubits, br.record, n)
                 for i in range(2)])
            M = out.setdefault(br.record, np.zeros((2, 2), dtype=complex))
            M[:, j] += col
    return out


def _data_overlap(codeword: np.ndarray, state: np.ndarray,
                  data_qubits: list[int], ancilla_qubits: list[int],
                  record: tuple[int, ...], n: int) -> complex:
    """<codeword|state> with the ancillas traced out.

    The ancillas are measured, so their value is known, but the codeword has
    them at |0>.  Projecting the state onto the record and the codeword onto
    |0> would give zero whenever the record is not all-zero.  The correct
    object is the overlap of the *data* parts, which means summing over the
    ancilla values in the state while the codeword has them fixed at |0>.
    """
    shape = [2] * n
    t = state.reshape(shape)
    c = codeword.reshape(shape)
    total = 0j
    ranges = [range(2)] * len(ancilla_qubits)
    for vals in itertools.product(*ranges):
        idx = [slice(None)] * n
        for q, v in zip(ancilla_qubits, vals):
            idx[q] = v
        total += complex(np.vdot(c[tuple(idx)].reshape(-1),
                                 t[tuple(idx)].reshape(-1)))
    return total


def channel_infidelity(matrices: dict[tuple[int, ...], np.ndarray]) -> float:
    """1 - F_ent for the sector matrices, with W = I in every sector."""
    total = 0.0
    for M in matrices.values():
        total += 0.5 * float(np.real(np.trace(M.conj().T @ M))) \
            - abs(np.trace(M)) ** 2 / 4
    return total


# ---------------------------------------------------------------- code capacity
def code_capacity_matrices(code, theta: float, axis: str = "X",
                           decoder=None) -> dict[int, np.ndarray]:
    """Sector logical matrices for the code-capacity model, from the simulator.

    No ancillas: the syndrome is computed by projecting the noisy state onto
    the simultaneous eigenspaces of the checks, which is what an ideal
    (non-destructive, no-back-action) syndrome extraction would do.  This is
    the model `csl.direct` implements, so the two must agree.

    `decoder(syndrome) -> Pauli` returns the correction.  The default is the
    minimum-weight correction from the check matrix.
    """
    from .codes import StabiliserCode
    from .direct import check_matrix, decoder_lookup
    from .pauli import Pauli

    n = code.n
    dimP = 2 ** n
    checks = code.checks_for(axis)

    # Codewords.
    V = _encoding_from_code(code)
    if decoder is None:
        H = check_matrix(code, axis)
        lookup = decoder_lookup(H, n, n)
        decoder = lambda s: lookup.get(s, 0)  # noqa: E731

    # Generator and unitary.
    G = np.zeros((dimP, dimP), dtype=complex)
    for j in range(n):
        p = (1 << j, 0) if axis == "X" else (0, 1 << j)
        G += _pauli_matrix(p, n) / 2
    import scipy.linalg
    U = scipy.linalg.expm(-1j * theta * G)

    # Syndrome projectors.
    projs = []
    for g in checks:
        Gm = _pauli_matrix(g, n)
        projs.append([(np.eye(dimP) + Gm) / 2, (np.eye(dimP) - Gm) / 2])

    out: dict[int, np.ndarray] = {}
    for bits in itertools.product((0, 1), repeat=len(checks)):
        P = np.eye(dimP, dtype=complex)
        for b, pr in zip(bits, projs):
            P = P @ pr[b]
        s = sum(b << i for i, b in enumerate(bits))
        corr = decoder(s)
        C = _pauli_matrix((corr, 0) if axis == "X" else (0, corr), n)
        M = V.conj().T @ C @ P @ U @ V
        if np.linalg.norm(M) > 1e-14:
            out[s] = M
    return out


def _pauli_matrix(p, n: int) -> np.ndarray:
    ops = []
    for i in range(n):
        xi, zi = (p[0] >> i) & 1, (p[1] >> i) & 1
        ops.append(1j * X2 @ Z2 if xi and zi else X2 if xi else Z2 if zi else I2)
    out = ops[0]
    for o in ops[1:]:
        out = np.kron(out, o)
    return out


def _encoding_from_code(code) -> np.ndarray:
    """Encoding isometry V: 2 x 2^n, columns |0_L>, |1_L>."""
    n = code.n
    dimP = 2 ** n
    v = np.zeros(dimP, dtype=complex)
    v[0] = 1.0
    for g in code.gens:
        v = 0.5 * (v + _apply_pauli_vec(g, v, n))
    v0 = v / np.linalg.norm(v)
    v1 = _apply_pauli_vec(code.logical_x, v0, n)
    return np.column_stack([v0, v1])


def _apply_pauli_vec(p, vec: np.ndarray, n: int) -> np.ndarray:
    """Apply a Pauli to a state vector.  Qubit 0 is the most significant bit."""
    x, z = p
    out = vec.copy()
    idx = np.arange(2 ** n)
    if z:
        par = np.zeros(2 ** n, dtype=np.int64)
        for j in range(n):
            if (z >> j) & 1:
                par ^= (idx >> (n - 1 - j)) & 1
        out = out * np.where(par == 1, -1.0, 1.0)
    if x:
        flip = 0
        for j in range(n):
            if (x >> j) & 1:
                flip |= 1 << (n - 1 - j)
        out = out[idx ^ flip]
    overlap = x & z
    if overlap:
        out = out * (1j ** bin(overlap).count("1"))
    return out


# ---------------------------------------------------------------- syndrome circuits
def embed_codewords(code, n_ancilla: int) -> np.ndarray:
    """Embed the code's codewords into a register with `n_ancilla` ancillas.

    The data qubits occupy circuit positions 0..n-1 and the ancillas n..n+a-1.
    Qubit q is bit (N-1-q) of the register index, so the n-qubit codeword index
    i maps to the N-qubit index i << n_ancilla.
    """
    V = _encoding_from_code(code)
    n = code.n
    N = n + n_ancilla
    cw = np.zeros((2 ** N, 2), dtype=complex)
    for j in range(2):
        for i in range(2 ** n):
            cw[i << n_ancilla, j] = V[i, j]
    return cw


def syndrome_circuit(code, theta: float, axis: str = "X") -> Circuit:
    """One round of coherent noise plus ideal syndrome extraction and reset.

    The data qubits carry Rx(theta) (for X-axis noise), then each check is
    measured into its own ancilla with CX(data, ancilla), and the ancilla is
    reset.  The reset is a true reset (measure plus conditional X), so the
    ancilla returns to |0> and the next round starts clean.
    """
    from .direct import check_matrix

    n = code.n
    H = check_matrix(code, axis)
    n_anc = H.shape[0]
    N = n + n_anc
    c = Circuit(N)
    for q in range(n):
        if axis == "X":
            c.rx(q, theta)
        else:
            c.rz(q, theta)
    for k in range(n_anc):
        for q in range(n):
            if H[k, q]:
                c.cx(q, n + k)
    for k in range(n_anc):
        c.measure(n + k)
        c.reset(n + k)
    return c


def lookup_decoder(code, axis: str = "X"):
    """A decoder that maps a measurement record to the data qubits to flip."""
    from .direct import check_matrix, decoder_lookup

    n = code.n
    H = check_matrix(code, axis)
    lookup = decoder_lookup(H, n, n)

    def dec(record):
        s = sum(b << i for i, b in enumerate(record))
        corr = lookup.get(s, 0)
        return [q for q in range(n) if (corr >> q) & 1]

    return dec
