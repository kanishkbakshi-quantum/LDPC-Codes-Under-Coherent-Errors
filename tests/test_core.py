"""Unit tests for the core library against known values."""
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csl import ALL_CODES, decoder_infidelity, sector_law  # noqa: E402
from csl.pauli import commutes, multiply, weight  # noqa: E402


class TestPauli:
    def test_commutation(self):
        assert commutes((1, 0), (0, 1)) is False      # X and Z anticommute
        assert commutes((1, 0), (1, 0)) is True       # X with itself
        assert commutes((1, 1), (1, 1)) is True       # Y with itself
        assert commutes((1, 1), (1, 0)) is False      # Y and X anticommute

    def test_weight(self):
        assert weight((0b101, 0)) == 2
        assert weight((0b101, 0b010)) == 3
        assert weight((0, 0)) == 0

    def test_multiply(self):
        assert multiply((0b11, 0), (0b01, 0)) == (0b10, 0)


class TestCodeStructure:
    @pytest.mark.parametrize("name", ["rep3", "rep5", "Shor", "Steane", "5-qubit", "RM-Z"])
    def test_validates(self, name):
        ALL_CODES[name]().validate()

    @pytest.mark.parametrize("d", [3, 5])
    def test_surface_validates(self, d):
        ALL_CODES[f"surface{d}"]().validate()

    @pytest.mark.parametrize("name,expected", [
        ("rep3", 3), ("rep4", 4), ("rep5", 5), ("rep6", 6), ("rep7", 7),
        ("Shor", 3), ("Steane", 3), ("5-qubit", 5),
    ])
    def test_axial_distance(self, name, expected):
        assert ALL_CODES[name]().axial_distance("X") == expected

    def test_rm_axis_asymmetry(self):
        rm = ALL_CODES["RM-Z"]()
        assert rm.axial_distance("X") == 7
        assert rm.axial_distance("Z") == 3

    @pytest.mark.parametrize("d", [3, 5])
    def test_surface_distance(self, d):
        assert ALL_CODES[f"surface{d}"]().axial_distance("X") == d


class TestSectorLaw:
    """Known coefficients.  These are the values the paper reports."""

    @pytest.mark.parametrize("name,coherent,twirled", [
        ("rep3", Fraction(3, 16), Fraction(3, 16)),
        ("rep4", Fraction(3, 16), Fraction(3, 16)),
        ("rep5", Fraction(5, 32), Fraction(5, 32)),
        ("rep6", Fraction(5, 32), Fraction(5, 32)),
        ("rep7", Fraction(35, 256), Fraction(35, 256)),
        ("Shor", Fraction(9, 16), Fraction(9, 16)),
        ("Steane", Fraction(63, 16), Fraction(21, 16)),
        ("5-qubit", Fraction(5, 32), Fraction(5, 32)),
    ])
    def test_known_coefficients(self, name, coherent, twirled):
        r = sector_law(ALL_CODES[name]())
        assert r.coherent == coherent, f"{name}: {r.coherent} != {coherent}"
        assert r.twirled == twirled, f"{name}: {r.twirled} != {twirled}"

    def test_rm_z_axis(self):
        r = sector_law(ALL_CODES["RM-Z"](), axis="Z")
        assert r.coherent == Fraction(735, 16)
        assert r.twirled == Fraction(105, 16)

    def test_unencoded_qubit(self):
        """d_ax = 1: the single-qubit case, 1 - F = theta^2/4."""
        code = ALL_CODES["unencoded"]()
        assert code.axial_distance("X") == 1
        for theta in (0.02, 0.01):
            inf = decoder_infidelity(code, theta)
            assert abs(inf / theta ** 2 - 0.25) < 0.01

    def test_rm_x_axis_high_order(self):
        """d_X = 7, so the leading order is theta^8, not theta^4."""
        r = sector_law(ALL_CODES["RM-Z"](), axis="X")
        assert r.d_ax == 7
        assert r.order == 8
        assert r.coherent == Fraction(735, 256)

    @pytest.mark.parametrize("d,coherent,twirled", [
        (3, Fraction(25, 8), Fraction(9, 8)),
        (5, Fraction(621, 32), Fraction(73, 16)),
    ])
    def test_surface_coefficients(self, d, coherent, twirled):
        r = sector_law(ALL_CODES[f"surface{d}"]())
        assert r.coherent == coherent, f"d={d}: {r.coherent} != {coherent}"
        assert r.twirled == twirled, f"d={d}: {r.twirled} != {twirled}"


class TestDecoderAgreement:
    """The direct decoder infidelity must approach the law as theta -> 0."""

    @pytest.mark.parametrize("name", ["rep3", "rep5", "Shor", "Steane", "5-qubit"])
    def test_small_codes(self, name):
        code = ALL_CODES[name]()
        law = sector_law(code)
        for theta in (0.02, 0.01):
            inf = decoder_infidelity(code, theta)
            scaled = inf / theta ** law.order
            assert abs(scaled - float(law.coherent)) < 0.05 * float(law.coherent), (
                f"{name} theta={theta}: {scaled} vs {float(law.coherent)}")

    @pytest.mark.parametrize("d", [3, 5])
    def test_surface(self, d):
        code = ALL_CODES[f"surface{d}"]()
        law = sector_law(code)
        theta = 0.05
        inf = decoder_infidelity(code, theta)
        scaled = inf / theta ** law.order
        assert abs(scaled - float(law.coherent)) < 0.05 * float(law.coherent), (
            f"surface d={d}: {scaled} vs {float(law.coherent)}")


class TestAxisSymmetry:
    """A1: the 90-degree rotation maps X-type to Z-type errors.

    For the rotated surface code this is an exact symmetry of the layout, so
    gamma_X must equal gamma_Z exactly (as Fractions) for every odd d.  The
    d = 7 case is the one that exposed a uint64 overflow: `mask << n` with
    n = 49 discards the top 49 bits.
    """

    @pytest.mark.parametrize("d", [3, 5, 7])
    @pytest.mark.slow
    def test_rotated_surface_x_equals_z(self, d):
        from csl.zoo import rotated_surface

        code = rotated_surface(d)
        lx = sector_law(code, "X")
        lz = sector_law(code, "Z")
        assert lx.coherent == lz.coherent, (
            f"d={d}: gamma_X={lx.coherent} != gamma_Z={lz.coherent}")
        assert lx.twirled == lz.twirled, (
            f"d={d}: gamma_tw_X={lx.twirled} != gamma_tw_Z={lz.twirled}")

    @pytest.mark.parametrize("d", [3, 5, 7])
    @pytest.mark.slow
    def test_rotated_surface_axial_distance_symmetric(self, d):
        from csl.zoo import rotated_surface

        code = rotated_surface(d)
        assert code.axial_distance("X") == code.axial_distance("Z")

    def test_steane_x_equals_z(self):
        from csl.zoo import steane

        code = steane()
        assert sector_law(code, "X").coherent == sector_law(code, "Z").coherent

    def test_colour_code_self_dual(self):
        """The d=3 colour code is the Steane code, self-dual under X<->Z."""
        from csl.zoo import colour_666

        code = colour_666(3)
        assert sector_law(code, "X").coherent == sector_law(code, "Z").coherent

    @pytest.mark.parametrize("d", [9, 11])
    @pytest.mark.slow
    def test_scaling_module_x_equals_z(self, d):
        from csl.scaling import gamma_from_sets, sector_sets
        from csl.zoo import rotated_surface

        code = rotated_surface(d)
        gx, tx = gamma_from_sets(sector_sets(code, "X", d), d)
        gz, tz = gamma_from_sets(sector_sets(code, "Z", d), d)
        assert gx == gz, f"d={d}: {gx} != {gz}"
        assert tx == tz, f"d={d}: {tx} != {tz}"

    @pytest.mark.parametrize("d", [3, 5])
    def test_direct_decoder_x_equals_z(self, d):
        from csl.direct import truncated_infidelity
        from csl.zoo import rotated_surface

        code = rotated_surface(d)
        x = truncated_infidelity(code, 0.01, "X")
        z = truncated_infidelity(code, 0.01, "Z")
        assert abs(x - z) / x < 1e-12, f"d={d}: {x} vs {z}"

    def test_uint64_shift_does_not_truncate(self):
        """The two-word split must preserve every bit for n > 32."""
        import numpy as np

        from csl.sector import _logical_flags_np

        n = 49
        # A mask with a high bit set: bit 48 is above 64 - n = 15.
        mask = np.array([1 << 48], dtype=np.uint64)
        # The Z-axis symplectic vector is (0, mask), i.e. mask << n.  The
        # logical test must see bit 48 + 49 = 97, which is in the high word.
        flags = _logical_flags_np(mask, [], [], n, "Z")
        # With an empty basis every nonzero vector is "not a stabiliser".
        assert flags[0], "the high bit was lost"


class TestEvenWeightHypothesis:
    """A1: the sector-sum law's even-weight hypothesis, and the unrotated
    planar code where it fails."""

    def test_zoo_codes_satisfy_the_hypothesis(self):
        """Every code in the zoo has even-weight same-axis stabilisers."""
        from csl.sector import even_weight_hypothesis_holds
        from csl.zoo import (five_qubit, reed_muller_z, repetition,
                             rotated_surface, shor, steane)

        codes = [repetition(3), repetition(5), steane(), shor(), five_qubit(),
                 rotated_surface(3), rotated_surface(5), reed_muller_z()]
        for code in codes:
            for axis in ("X", "Z"):
                if not code.checks_for(axis):
                    continue
                assert even_weight_hypothesis_holds(code, axis), (
                    f"{code.name} {axis}: odd-weight same-axis stabiliser")

    def test_unrotated_planar_fails_the_hypothesis(self):
        """The stim unrotated planar code has weight-3 boundary checks."""
        from csl.sector import same_axis_stabiliser_weights
        from csl.stim_codes import unrotated_planar_from_stim

        code = unrotated_planar_from_stim(3)
        w = same_axis_stabiliser_weights(code, "X")
        assert 3 in w, f"expected a weight-3 check, got {w}"
        assert any(x % 2 == 1 for x in w)

    def test_unrotated_planar_structure(self):
        """n = d^2 + (d-1)^2, rank n-1, d_ax = d on both axes."""
        from csl.stim_codes import unrotated_planar_from_stim

        for d in (3, 5):
            code = unrotated_planar_from_stim(d)
            assert code.n == d * d + (d - 1) * (d - 1)
            assert code.rank == code.n - 1
            assert code.axial_distance("X", cap=code.n) == d
            assert code.axial_distance("Z", cap=code.n) == d

    def test_unrotated_planar_law_matches_dense(self):
        """The decoder-based fallback reproduces the dense direct decoder."""
        from csl.direct import truncated_infidelity
        from csl.sector import sector_law
        from csl.stim_codes import unrotated_planar_from_stim

        code = unrotated_planar_from_stim(3)
        theta = 0.01
        for axis in ("X", "Z"):
            law = sector_law(code, axis)
            assert not law.even_weight_hypothesis
            assert law.dropped_sectors > 0
            direct = truncated_infidelity(code, theta, axis, max_weight=4)
            pred = float(law.coherent) * theta ** law.order
            rel = abs(direct - pred) / pred
            assert rel < 1e-3, f"{axis}: law {pred:.6e} vs direct {direct:.6e}"


class TestUint64OverflowFast:
    """A9: a FAST regression guard for the uint64 overflow.

    The slow d=7 X=Z test stays in test-slow.  This one checks the underlying
    primitive directly: _logical_flags_np on random n=49 masks must agree with
    the scalar is_logical, for both axes.
    """

    @pytest.mark.parametrize("axis", ["X", "Z"])
    def test_logical_flags_np_matches_scalar_at_n49(self, axis):
        import numpy as np

        from csl.sector import _logical_flags_np
        from csl.zoo import rotated_surface

        code = rotated_surface(7)
        n = code.n
        assert n == 49
        checks = code.checks_for(axis)
        rng = np.random.default_rng(0)
        # Random masks with bits spread over the whole 49-bit range, so the
        # top bits are exercised (the overflow discarded them).
        masks = []
        for _ in range(200):
            m = 0
            for j in rng.choice(n, size=rng.integers(1, 8), replace=False):
                m |= 1 << int(j)
            masks.append(m)
        # Include masks with the highest bits set, which is where the overflow
        # bit.
        masks.append((1 << 48) | (1 << 47) | (1 << 46))
        masks.append((1 << 48) | 1)
        masks.append((1 << 48) | (1 << 24) | (1 << 12))

        flags = _logical_flags_np(masks, checks, code._basis, n, axis)
        for m, f in zip(masks, flags):
            p = (m, 0) if axis == "X" else (0, m)
            expected = code.is_logical(p)
            assert bool(f) == bool(expected), (
                f"axis {axis} mask {bin(m)}: vectorised {bool(f)} != "
                f"scalar {bool(expected)}")


class TestNonCSSSectorLaw:
    """A5: the sector-sum law with the decoder fallback works for non-CSS
    codes with odd-weight same-axis stabilisers."""

    @staticmethod
    def _random_code(n, seed):
        """A random [[n,1]] code from a SEEDED random Clifford circuit (R18).

        `stim.Tableau.random` is unseeded, so this test was flaky: it passed
        or failed depending on the draw.  Build the tableau from a numpy-seeded
        circuit instead, so the same seed always gives the same code.
        """
        import stim

        from csl.codes import StabiliserCode

        import numpy as _np
        rng = _np.random.default_rng(seed)
        lines = []
        for _ in range(max(4 * n, 8)):
            for q in range(n):
                r = rng.random()
                if r < 0.25:
                    lines.append(f"H {q}")
                elif r < 0.5:
                    lines.append(f"S {q}")
            for q in range(n - 1):
                if rng.random() < 0.5:
                    lines.append(f"CX {q} {q + 1}")
        t = stim.Tableau.from_circuit(stim.Circuit("\n".join(lines)))

        def to_pauli(p):
            x = z = 0
            for q in range(n):
                if p[q] in (1, 3):
                    x |= 1 << q
                if p[q] in (2, 3):
                    z |= 1 << q
            return (x, z)

        gens = [to_pauli(t.z_output(j)) for j in range(1, n)]
        return StabiliserCode(gens=gens, logical_x=to_pauli(t.x_output(0)),
                              logical_z=to_pauli(t.z_output(0)), n=n,
                              name=f"random n={n}")

    @pytest.mark.parametrize("n,seed", [(5, 1), (6, 2), (7, 3)])
    def test_law_matches_dense_class_b(self, n, seed):
        import numpy as np

        from csl.general_axis import sector_loss_polynomial, sector_polynomials
        from csl.sector import sector_law

        code = self._random_code(n, seed)
        for axis, vec in (("X", [1.0, 0.0, 0.0]), ("Z", [0.0, 0.0, 1.0])):
            d = code.axial_distance(axis, cap=n)
            if d is None or d == 1:
                continue
            law = sector_law(code, axis)
            axes = np.array([vec] * n)
            polys = sector_polynomials(code, axes, law.order)
            total = [0.0] * (law.order + 1)
            for poly in polys.values():
                loss = sector_loss_polynomial(poly, polar=True)
                for k, v in enumerate(loss):
                    if k < len(total):
                        total[k] += v
            scale = max(abs(v) for v in total) if total else 0.0
            if scale == 0.0:
                continue
            q = next((k for k, v in enumerate(total)
                      if abs(v) > 1e-10 * scale), None)
            if q is None:
                continue
            dense = float(total[q])
            lawv = float(law.coherent)
            rel = abs(dense - lawv) / lawv if lawv else float("nan")
            assert rel < 1e-3, (
                f"n={n} seed={seed} {axis}: law {lawv:.6f} vs dense "
                f"{dense:.6f} (rel {rel:.2e})")
