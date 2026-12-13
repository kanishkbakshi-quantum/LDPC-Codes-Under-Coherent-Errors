"""Multi-angle coherent noise on a single axis.

Each qubit j carries a rotation by its own angle theta_j about the same axis, so
the generator is G = (1/2) sum_j theta_j P_j and the branch amplitude of a
same-axis Pauli P_B is

    c_B = prod_{j in B} (-i alpha_j),   alpha_j = theta_j / 2.

Because all same-axis Paulis commute, no phase bookkeeping is needed and the
sector Kraus operator is a sum of these amplitudes.

The law (odd d_ax = 2w-1):

    1 - F_opt = sum_s ( sum_{S in W_w(s)} prod_{j in S} alpha_j )^2 + higher order

and the twirled analogue replaces the square of the sum by the sum of squares:

    1 - F_tw = sum_s sum_{S in W_w(s)} prod_{j in S} alpha_j^2 + higher order.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .codes import StabiliserCode
from .pauli import Pauli, anticommutes_mask, multiply, paulis_of_weight


@dataclass
class MultiAngleResult:
    d_ax: int
    w: int
    coherent: float
    twirled: float
    sectors: dict[int, list[tuple[int, ...]]]


def _sector_supports(code: StabiliserCode, axis: str, w: int) -> dict[int, list[tuple[int, ...]]]:
    """For each sector with an anchor, the supports of the colliding weight-w errors."""
    checks = code.checks_for(axis)
    basis = code._basis

    prev: dict[int, list[int]] = {}
    for p in paulis_of_weight(code.n, w - 1, axis):
        prev.setdefault(anticommutes_mask(p, checks), []).append(p[0] | p[1])

    out: dict[int, list[tuple[int, ...]]] = {}
    for p in paulis_of_weight(code.n, w, axis):
        s = anticommutes_mask(p, checks)
        if s not in prev:
            continue
        a = prev[s][0]
        r = a ^ (p[0] | p[1])
        # logical test
        ok = True
        for cx, cz in checks:
            if bin(r & (cx | cz)).count("1") & 1:
                ok = False
                break
        if not ok:
            continue
        from .pauli import gf2_reduce
        if gf2_reduce(r, basis) == 0:
            continue
        out.setdefault(s, []).append(tuple(i for i in range(code.n) if (p[0] >> i) & 1))
    return out


def multi_angle_law(code: StabiliserCode, alphas: np.ndarray, axis: str = "X",
                    d_ax: int | None = None) -> MultiAngleResult:
    """Evaluate the multi-angle law for odd d_ax."""
    if d_ax is None:
        d_ax = code.axial_distance(axis, cap=code.n if code.n <= 30 else 9)
    if d_ax % 2 == 0:
        raise NotImplementedError("even d_ax multi-angle case not implemented")
    w = (d_ax + 1) // 2

    sectors = _sector_supports(code, axis, w)
    coherent = 0.0
    twirled = 0.0
    for s, supports in sectors.items():
        amp = 0.0
        sq = 0.0
        for sup in supports:
            prod = 1.0
            for j in sup:
                prod *= alphas[j]
            amp += prod
            sq += prod * prod
        coherent += amp * amp
        twirled += sq
    return MultiAngleResult(d_ax=d_ax, w=w, coherent=coherent, twirled=twirled,
                            sectors=sectors)


def ensemble_average(code: StabiliserCode, mu: np.ndarray, sigma: np.ndarray,
                     axis: str = "X", d_ax: int | None = None) -> dict:
    """Ensemble-averaged coefficient for the zero-mean sign-randomised ensemble.

    Model: alpha_j = s_j * a_j where a_j >= 0 has mean mu_j and variance
    sigma_j^2, and s_j = +-1 is an independent random sign.

    For odd d_ax = 2w-1, the coherent coefficient is

        gamma = sum_s ( sum_{S in W_w(s)} prod_{j in S} alpha_j )^2
              = sum_s sum_{S,S'} (prod_{j in S} alpha_j)(prod_{j in S'} alpha_j).

    Averaging over independent signs: a term survives only if every qubit
    appears an even number of times across S and S'.  Qubits in the
    intersection appear twice and survive; qubits in the symmetric difference
    appear once and average to zero.  Since S != S' implies the symmetric
    difference is nonempty, every cross term vanishes, leaving

        E[gamma] = sum_s sum_{S in W_w(s)} prod_{j in S} (mu_j^2 + sigma_j^2).

    This is the diagonal term only, and it is correct **for this ensemble**.
    For the Gaussian ensemble with nonzero mean (no sign randomisation) the
    cross terms survive; use `ensemble_average_gaussian` there.
    """
    if d_ax is None:
        d_ax = code.axial_distance(axis, cap=code.n if code.n <= 30 else 9)
    if d_ax % 2 == 0:
        raise NotImplementedError("even d_ax ensemble case not implemented")
    w = (d_ax + 1) // 2

    sectors = _sector_supports(code, axis, w)
    second_moment = mu ** 2 + sigma ** 2

    mean_gamma = 0.0
    for s, supports in sectors.items():
        for sup in supports:
            prod = 1.0
            for j in sup:
                prod *= second_moment[j]
            mean_gamma += prod

    return {
        "d_ax": d_ax,
        "w": w,
        "mean_coherent": mean_gamma,
        "mean_twirled": mean_gamma,
        "note": "coherent and twirled coincide after sign averaging",
    }


def ensemble_average_gaussian(code: StabiliserCode, mu: np.ndarray,
                              sigma: np.ndarray, axis: str = "X",
                              d_ax: int | None = None) -> dict:
    """Ensemble-averaged coefficient for alpha_j ~ N(mu_j, sigma_j^2) i.i.d.

    No sign randomisation: E[alpha_j] = mu_j and E[alpha_j^2] = mu_j^2 +
    sigma_j^2.  Expanding the square of the sector sum,

        E[gamma] = sum_s sum_{S,S' in W_w(s)}
                     prod_{j in S & S'} (mu_j^2 + sigma_j^2)
                     prod_{j in S ^ S'} mu_j.

    The cross terms survive whenever mu != 0, so this is strictly larger than
    the diagonal formula.  It reduces to the diagonal formula when every sector
    carries a single support (no cross terms) or when mu = 0.
    """
    if d_ax is None:
        d_ax = code.axial_distance(axis, cap=code.n if code.n <= 30 else 9)
    if d_ax % 2 == 0:
        raise NotImplementedError("even d_ax ensemble case not implemented")
    w = (d_ax + 1) // 2

    sectors = _sector_supports(code, axis, w)
    second_moment = mu ** 2 + sigma ** 2

    mean_gamma = 0.0
    for s, supports in sectors.items():
        for S in supports:
            for Sp in supports:
                inter = set(S) & set(Sp)
                sym = set(S) ^ set(Sp)
                prod = 1.0
                for j in inter:
                    prod *= second_moment[j]
                for j in sym:
                    prod *= mu[j]
                mean_gamma += prod

    return {
        "d_ax": d_ax,
        "w": w,
        "mean_coherent": mean_gamma,
        "mean_twirled": mean_gamma,
        "note": "coherent and twirled coincide after ensemble averaging",
    }


def sample_ensemble(code: StabiliserCode, mu: np.ndarray, sigma: np.ndarray,
                    trials: int = 200, seed: int = 0, axis: str = "X",
                    d_ax: int | None = None) -> dict:
    """Monte-Carlo check of `ensemble_average` (sign-randomised ensemble)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(trials):
        a = np.abs(rng.normal(mu, sigma))
        signs = rng.choice([-1.0, 1.0], size=len(mu))
        alphas = a * signs
        vals.append(multi_angle_law(code, alphas, axis, d_ax).coherent)
    return {
        "mean": float(np.mean(vals)),
        "stderr": float(np.std(vals) / np.sqrt(trials)),
        "trials": trials,
    }


def sample_ensemble_gaussian(code: StabiliserCode, mu: np.ndarray,
                             sigma: np.ndarray, trials: int = 200,
                             seed: int = 0, axis: str = "X",
                             d_ax: int | None = None) -> dict:
    """Monte-Carlo check of `ensemble_average_gaussian`.

    alpha_j ~ N(mu_j, sigma_j^2) i.i.d., no sign randomisation.
    """
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(trials):
        alphas = rng.normal(mu, sigma)
        vals.append(multi_angle_law(code, alphas, axis, d_ax).coherent)
    return {
        "mean": float(np.mean(vals)),
        "stderr": float(np.std(vals) / np.sqrt(trials)),
        "trials": trials,
    }


def multi_angle_law_even(code: StabiliserCode, alphas: np.ndarray, axis: str = "X",
                         d_ax: int | None = None) -> MultiAngleResult:
    """Even d_ax = 2w: optimal sector loss is (sigma_1 - sigma_2)^2 / 4.

    Within a sector the weight-w errors split into two logical cosets A and B,
    with amplitudes a_s and b_s.  The leading logical matrix is
    M_s = a_s I + b_s Xbar, whose singular values are |a_s + b_s| and
    |a_s - b_s|.  A theta-independent recovery applies a fixed logical unitary
    W_s, and the optimal choice maximises |Tr(W_s M_s)|, which is the nuclear
    norm sigma_1 + sigma_2.  The resulting loss is

        (1/2)( ||M||_F^2 - (1/2)(sigma_1 + sigma_2)^2 ) = (sigma_1 - sigma_2)^2 / 4.

    For real amplitudes this equals min(|a_s|, |b_s|)^2.  The |b_s|^2 formula is
    the loss for the specific recovery W = I, which is optimal only when
    |a_s| >= |b_s|.
    """
    if d_ax is None:
        d_ax = code.axial_distance(axis, cap=code.n if code.n <= 30 else 9)
    if d_ax % 2 == 1:
        raise NotImplementedError("odd d_ax: use multi_angle_law")
    w = d_ax // 2
    checks = code.checks_for(axis)
    basis = code._basis

    from .pauli import gf2_reduce

    by_syn: dict[int, list[tuple[int, ...]]] = {}
    for p in paulis_of_weight(code.n, w, axis):
        s = anticommutes_mask(p, checks)
        by_syn.setdefault(s, []).append(tuple(i for i in range(code.n) if (p[0] >> i) & 1))

    coherent = 0.0
    twirled = 0.0
    sectors: dict[int, list[tuple[int, ...]]] = {}
    for s, supports in by_syn.items():
        if len(supports) < 2:
            continue
        anchor = sum(1 << i for i in supports[0])
        coset_a: list[tuple[int, ...]] = []
        coset_b: list[tuple[int, ...]] = []
        for sup in supports:
            m = sum(1 << i for i in sup)
            r = anchor ^ m
            ok = all(not (bin(r & (cx | cz)).count("1") & 1) for cx, cz in checks)
            if ok and gf2_reduce(r, basis) == 0:
                coset_a.append(sup)
            else:
                coset_b.append(sup)
        a = sum(float(np.prod([alphas[j] for j in sup])) for sup in coset_a)
        b = sum(float(np.prod([alphas[j] for j in sup])) for sup in coset_b)
        # Singular values of M = a I + b Xbar.
        s1 = abs(a + b)
        s2 = abs(a - b)
        coherent += (s1 - s2) ** 2 / 4
        # Twirled: the amplitudes are incoherent, so the loss is the smaller
        # coset's incoherent weight.
        tw_a = sum(float(np.prod([alphas[j] ** 2 for j in sup])) for sup in coset_a)
        tw_b = sum(float(np.prod([alphas[j] ** 2 for j in sup])) for sup in coset_b)
        twirled += min(tw_a, tw_b)
        sectors[s] = supports
    return MultiAngleResult(d_ax=d_ax, w=w, coherent=coherent, twirled=twirled,
                            sectors=sectors)
    """Exact 1 - F_ent of the minimum-weight decoder with per-qubit angles.

    Uses the exact branch amplitudes prod_j (cos(alpha_j) - i sin(alpha_j)) for
    j in B and prod_j cos(alpha_j) for j not in B, truncated at weight w.
    """
    if d_ax is None:
        d_ax = code.axial_distance(axis, cap=code.n if code.n <= 30 else 9)
    w = (d_ax + 1) // 2
    checks = code.checks_for(axis)

    corr: dict[int, int] = {anticommutes_mask((0, 0), checks): 0}
    for wt in range(1, w + 1):
        for p in paulis_of_weight(code.n, wt, axis):
            s = anticommutes_mask(p, checks)
            if s not in corr:
                corr[s] = p[0] | p[1]

    cos_a = np.cos(alphas)
    sin_a = np.sin(alphas)

    b: dict[int, complex] = {}
    for wt in range(0, w + 1):
        for p in paulis_of_weight(code.n, wt, axis):
            s = anticommutes_mask(p, checks)
            if s not in corr:
                continue
            r = corr[s] ^ (p[0] | p[1])
            ok = True
            for cx, cz in checks:
                if bin(r & (cx | cz)).count("1") & 1:
                    ok = False
                    break
            if not ok:
                continue
            from .pauli import gf2_reduce
            if gf2_reduce(r, code._basis) == 0:
                continue
            amp = 1.0 + 0j
            for j in range(code.n):
                if (p[0] >> j) & 1:
                    amp *= -1j * sin_a[j]
                else:
                    amp *= cos_a[j]
            b[s] = b.get(s, 0) + amp
    return float(sum(abs(v) ** 2 for v in b.values()))


def multi_angle_decoder_infidelity(code: StabiliserCode, alphas: np.ndarray,
                                   axis: str = "X", d_ax: int | None = None,
                                   optimal: bool = True) -> float:
    """Exact 1 - F_ent with per-qubit angles.

    With `optimal=True` the recovery applies, in each sector, the logical
    unitary that maximises the sector fidelity (the polar unitary of the leading
    logical matrix).  With `optimal=False` it applies the minimum-weight
    correction, i.e. W = I in every sector.

    Uses the exact branch amplitudes prod_j (-i sin a_j) for j in B and
    prod_j cos a_j for j not in B, truncated at weight w.
    """
    if d_ax is None:
        d_ax = code.axial_distance(axis, cap=code.n if code.n <= 30 else 9)
    w = (d_ax + 1) // 2
    checks = code.checks_for(axis)

    corr: dict[int, int] = {anticommutes_mask((0, 0), checks): 0}
    for wt in range(1, w + 1):
        for p in paulis_of_weight(code.n, wt, axis):
            s = anticommutes_mask(p, checks)
            if s not in corr:
                corr[s] = p[0] | p[1]

    cos_a = np.cos(alphas)
    sin_a = np.sin(alphas)

    from .pauli import gf2_reduce

    # Accumulate the two logical-coset amplitudes per sector.
    # a_s: coefficient of I; b_s: coefficient of Xbar.
    a_s: dict[int, complex] = {}
    b_s: dict[int, complex] = {}
    for wt in range(0, w + 1):
        for p in paulis_of_weight(code.n, wt, axis):
            s = anticommutes_mask(p, checks)
            if s not in corr:
                continue
            r = corr[s] ^ (p[0] | p[1])
            ok = True
            for cx, cz in checks:
                if bin(r & (cx | cz)).count("1") & 1:
                    ok = False
                    break
            if not ok:
                continue
            amp = 1.0 + 0j
            for j in range(code.n):
                if (p[0] >> j) & 1:
                    amp *= -1j * sin_a[j]
                else:
                    amp *= cos_a[j]
            if gf2_reduce(r, code._basis) == 0:
                a_s[s] = a_s.get(s, 0) + amp
            else:
                b_s[s] = b_s.get(s, 0) + amp

    total = 0.0
    for s in set(a_s) | set(b_s):
        a = a_s.get(s, 0.0)
        b = b_s.get(s, 0.0)
        if optimal and d_ax % 2 == 0:
            # Even branch: M = a I + b Xbar, singular values |a+b|, |a-b|.
            # The optimal W maximises |Tr(W M)| = sigma_1 + sigma_2.
            s1 = abs(a + b)
            s2 = abs(a - b)
            total += (s1 - s2) ** 2 / 4
        else:
            # Odd branch: the sector carries a single logical coset, so the
            # loss is |b|^2 and no W can reduce it.  This is also the W = I
            # loss for the even branch.
            total += abs(b) ** 2
    return float(total)
