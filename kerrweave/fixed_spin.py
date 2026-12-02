"""NumPy contractions for one radial cell of a separable complex neural field.

Inputs are feature vectors and trained weights. Include the constant neuron
in the radial features when the cell has a bias. The output is the envelope
in the supplied radial basis. A derivative basis gives the corresponding
envelope derivative.
"""

import numpy as np


def fold_spin(spin_features, mixing, trunk):
    """Prepare a (radial_basis, frequency_basis) matrix for one fixed spin.

    mixing[i, j, k] couples spin feature i and frequency feature j to latent
    coordinate k. trunk[t, k] maps the latent coordinates to radial basis t.
    The contractions are complex-linear in the weights.
    """
    spin = np.asarray(spin_features)
    mixing = np.asarray(mixing)
    trunk = np.asarray(trunk)
    if spin.ndim != 1 or mixing.ndim != 3 or trunk.ndim != 2:
        raise ValueError("expected a spin vector, a rank-3 mixing tensor and a trunk matrix")
    if spin.size != mixing.shape[0] or trunk.shape[1] != mixing.shape[2]:
        raise ValueError("incompatible spin or latent dimensions")
    fixed_mixing = np.einsum("i,ijk->jk", spin, mixing)
    return trunk @ fixed_mixing.T


def fold_dense(spin_features, weights):
    """Prepare the same matrix from direct cell weights indexed by (t, i, j)."""
    spin = np.asarray(spin_features)
    weights = np.asarray(weights)
    if spin.ndim != 1 or weights.ndim != 3 or spin.size != weights.shape[1]:
        raise ValueError("expected a spin vector and weights indexed by (radial, spin, frequency)")
    return np.einsum("i,tij->tj", spin, weights)


def _feature_matrices(folded, frequency_features, radial_features):
    folded = np.asarray(folded)
    freq = np.asarray(frequency_features)
    radial = np.asarray(radial_features)
    if folded.ndim != 2 or freq.ndim != 2 or radial.ndim != 2:
        raise ValueError("supply matrices with one feature vector per query row")
    if folded.shape != (radial.shape[1], freq.shape[1]):
        raise ValueError("folded weights and input feature widths differ")
    return folded, freq, radial


def evaluate_grid(folded, frequency_features, radial_features):
    """Evaluate all combinations, returning a (frequencies, radii) array."""
    folded, freq, radial = _feature_matrices(folded, frequency_features, radial_features)
    return (freq @ folded.T) @ radial.T


def evaluate_pairs(folded, frequency_features, radial_features):
    """Evaluate one radius per frequency and return a vector of paired values."""
    folded, freq, radial = _feature_matrices(folded, frequency_features, radial_features)
    if freq.shape[0] != radial.shape[0]:
        raise ValueError("paired queries require the same number of frequency and radius rows")
    return np.einsum("nt,nt->n", freq @ folded.T, radial)
