"""Pointwise differential defects of the two homogeneous radial waves."""

from typing import NamedTuple

import numpy as np


class BranchResiduals(NamedTuple):
    eta: np.ndarray
    outgoing: np.ndarray
    incoming: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    incoming_share: np.ndarray


def _triplet(values, name):
    values = np.asarray(values)
    if values.ndim == 0 or values.shape[-1] != 3:
        raise ValueError(f"{name} must have a final axis of length 3")
    if not np.issubdtype(values.dtype, np.number) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain finite numeric values")
    return values.astype(np.result_type(values.dtype, np.complex128), copy=False)


def radial_terms(spin, omega, separation, radius, jet):
    """Return (Delta R'', -2(r-1) R', V R) for s=-2, m=2 in units M=1.

    The last jet axis holds the physical (R, dR/dr, d²R/dr²). The sample
    axes and the four parameters must broadcast together. The separation
    constant is the radial lambda, including the a² omega² - 2 a m omega
    shift from the angular eigenvalue. Radii lie outside the outer horizon.
    """
    field, slope, curvature = np.moveaxis(_triplet(jet, "jet"), -1, 0)
    spin, omega, separation, radius = np.broadcast_arrays(spin, omega, separation, radius)
    for value in (spin, omega, separation, radius):
        if not np.issubdtype(value.dtype, np.number) or not np.all(np.isfinite(value)):
            raise ValueError("equation parameters must be finite and numeric")
    if any(np.iscomplexobj(value) for value in (spin, omega, radius)):
        raise ValueError("spin, omega and radius must be real")
    spin, omega, radius = (
        value.astype(np.result_type(value.dtype, np.float64), copy=False)
        for value in (spin, omega, radius)
    )
    if np.any(np.abs(spin) > 1):
        raise ValueError("spin must lie in [-1, 1]")
    # Factor Delta to retain accuracy for samples close to the outer horizon.
    horizon_gap = np.sqrt((1.0 - spin) * (1.0 + spin))
    outer_horizon = 1.0 + horizon_gap
    if np.any(radius <= outer_horizon):
        raise ValueError("radius must exceed the outer horizon")
    delta = (radius - outer_horizon) * ((radius - 1.0) + horizon_gap)
    k = (radius * radius + spin * spin) * omega - 2.0 * spin
    potential = (k * k + 4j * (radius - 1.0) * k) / delta - 8j * omega * radius - separation
    return np.stack((delta * curvature, -2.0 * (radius - 1.0) * slope, potential * field), axis=-1)


def branch_residuals(outgoing_terms, incoming_terms, outgoing_amplitude=1, incoming_amplitude=1):
    """Resolve the residual of F = outgoing_amplitude U + incoming_amplitude D.

    Both term arrays have sample shape (..., 3), with the operator terms
    in matching order on the last axis. Amplitudes are constant in radius
    for each profile and broadcast over the sample axes. For terms already
    weighted by their scattering amplitudes, use the unit defaults.

    Write Uj and Dj for the weighted terms and N = max_j |Uj + Dj|.
    eta is |sum_j (Uj + Dj)| / N. outgoing and incoming give the separate
    magnitudes |sum_j Uj| / N and |sum_j Dj| / N. Their absolute difference
    and sum bound eta from below and above. incoming_share is incoming/upper,
    with NaN at a vanishing upper bound. A zero normalization raises ValueError.
    """
    up = _triplet(outgoing_terms, "outgoing_terms") * np.asarray(outgoing_amplitude)[..., None]
    down = _triplet(incoming_terms, "incoming_terms") * np.asarray(incoming_amplitude)[..., None]
    combined = up + down
    if not np.all(np.isfinite(combined)):
        raise ValueError("weighted terms must be finite")
    scale = np.max(np.abs(combined), axis=-1)
    if np.any(scale == 0):
        raise ValueError("the combined operator has zero normalization")
    eta = np.abs(np.sum(combined, axis=-1)) / scale
    outgoing = np.abs(np.sum(up, axis=-1)) / scale
    incoming = np.abs(np.sum(down, axis=-1)) / scale
    lower = np.abs(incoming - outgoing)
    upper = incoming + outgoing
    incoming_share = np.divide(incoming, upper, out=np.full_like(upper, np.nan), where=upper > 0)
    return BranchResiduals(eta, outgoing, incoming, lower, upper, incoming_share)
