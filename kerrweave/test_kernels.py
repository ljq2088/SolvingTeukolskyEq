"""Run from the repository root with python -m unittest kerrweave.test_kernels."""

import unittest

import numpy as np

from kerrweave.fixed_spin import evaluate_grid, evaluate_pairs, fold_dense, fold_spin
from kerrweave.residuals import branch_residuals, radial_terms


class FixedSpinTests(unittest.TestCase):
    def test_complex_grid_and_pairs_against_full_contraction(self):
        rng = np.random.default_rng(25)
        spin = rng.normal(size=3)
        freq = rng.normal(size=(7, 4))
        radial = rng.normal(size=(7, 5))
        mixing = rng.normal(size=(3, 4, 2)) + 1j * rng.normal(size=(3, 4, 2))
        trunk = rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2))

        reference = np.einsum("i,ijk,tk,fj,rt->fr", spin, mixing, trunk, freq, radial)
        folded = fold_spin(spin, mixing, trunk)
        dense_weights = np.einsum("ijk,tk->tij", mixing, trunk)
        np.testing.assert_allclose(folded, fold_dense(spin, dense_weights))
        np.testing.assert_allclose(evaluate_grid(folded, freq, radial), reference)
        np.testing.assert_allclose(evaluate_pairs(folded, freq, radial), reference.diagonal())
        with self.assertRaises(ValueError):
            evaluate_pairs(folded, freq, radial[:-1])


class ResidualTests(unittest.TestCase):
    def test_operator_and_complex_scattering_amplitudes(self):
        r = np.array([4.0, 8.0])
        spin, omega, separation = 0.5, 0.2, 4.0
        up = np.stack([r ** 2, 2 * r, np.full_like(r, 2)], axis=-1)
        down = np.stack([1j / r, -1j / r ** 2, 2j / r ** 3], axis=-1)
        delta = r * r - 2 * r + spin * spin
        k = (r * r + spin * spin) * omega - 2 * spin
        potential = (k ** 2 + 4j * (r - 1) * k) / delta - 8j * omega * r - separation
        up_terms = radial_terms(spin, omega, separation, r, up)
        np.testing.assert_allclose(up_terms[:, 0], 2 * delta)
        np.testing.assert_allclose(up_terms[:, 1], -4 * r * (r - 1))
        np.testing.assert_allclose(up_terms[:, 2], potential * r ** 2)
        down_terms = radial_terms(spin, omega, separation, r, down)

        b_up, b_down = 2 + 1j, -1 + 3j
        result = branch_residuals(up_terms, down_terms, b_up, b_down)
        combined = radial_terms(spin, omega, separation, r, b_up * up + b_down * down)
        norm = abs(combined).max(axis=-1)
        np.testing.assert_allclose(result.eta, abs(combined.sum(axis=-1)) / norm)
        np.testing.assert_allclose(result.incoming, abs(b_down * down_terms.sum(axis=-1)) / norm)
        self.assertTrue(np.all((result.lower <= result.eta) & (result.eta <= result.upper)))

    def test_relative_phase_cancellation(self):
        up = np.array([1.0, 1.0, -1.0])
        down = np.array([0.0, 0.0, -1.0])
        result = branch_residuals(up, down)
        self.assertEqual(result.eta, 0)
        self.assertEqual(result.incoming_share, 0.5)


if __name__ == "__main__":
    unittest.main()
