"""Shared validation-only checkpoint selection utilities."""

from __future__ import annotations

import math

import numpy as np
import torch


def relative_improvement(
    value: float,
    best_value: float,
    min_delta_relative: float,
) -> bool:
    """Return whether a lower-is-better metric improved sufficiently."""

    if not np.isfinite(best_value):
        return True
    required_change = abs(float(best_value)) * float(min_delta_relative)
    return float(value) < float(best_value) - required_change


def deterministic_crps(
    prediction: torch.Tensor,
    truth: torch.Tensor,
    feature_indices: list[int],
) -> torch.Tensor:
    """CRPS of a point mass, which is exactly absolute error."""

    return torch.mean(
        torch.abs(prediction[:, feature_indices] - truth[:, feature_indices])
    )


def gaussian_crps(
    mean: torch.Tensor,
    logvar: torch.Tensor,
    truth: torch.Tensor,
    feature_indices: list[int],
) -> torch.Tensor:
    """Closed-form CRPS for independent Gaussian marginals."""

    mean = mean[:, feature_indices]
    logvar = logvar[:, feature_indices]
    truth = truth[:, feature_indices]
    sigma = torch.exp(0.5 * logvar).clamp_min(1e-8)
    z = (truth - mean) / sigma
    phi = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    score = sigma * (
        z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi)
    )
    return torch.mean(score)


def sample_crps(
    samples: np.ndarray,
    truth: np.ndarray,
    feature_indices: list[int],
) -> float:
    """Macro empirical CRPS over rows and selected normalized features."""

    samples = np.asarray(samples, dtype=np.float64)[:, :, feature_indices]
    truth = np.asarray(truth, dtype=np.float64)[:, feature_indices]
    n_samples = int(samples.shape[1])
    term1 = np.mean(np.abs(samples - truth[:, None, :]), axis=1)
    ordered = np.sort(samples, axis=1)
    coeff = 2.0 * np.arange(1, n_samples + 1, dtype=np.float64) - n_samples - 1.0
    mean_pairwise = 2.0 * np.sum(ordered * coeff[None, :, None], axis=1) / (
        n_samples**2
    )
    return float(np.mean(term1 - 0.5 * mean_pairwise))

