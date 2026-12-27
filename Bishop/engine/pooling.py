"""Combine all member scores in a fixed order on CPU."""

import numpy as np
import torch
from torch.distributions import HalfNormal


def label_orders(classes, members, seed):
    generator = np.random.default_rng(seed)
    draws = generator.random((members * 3, classes))
    patterns = np.unique(np.argsort(draws, axis=1), axis=0)
    copies, residual = divmod(members, len(patterns))
    ordered = [pattern for pattern in patterns for _ in range(copies)]
    if residual:
        ordered.extend(patterns[i] for i in generator.choice(len(patterns), size=residual))
    return ordered


def class_probabilities(members):
    votes = torch.stack([torch.softmax(item.float(), dim=1) for item in members])
    average = votes.mean(dim=0).float().numpy()
    return average / average.sum(axis=1, keepdims=True)


def _mass_on_grid(scores, grid):
    # Keep the CDF round trip even on the same grid to preserve rounding.
    edges = grid.to(scores.device)
    knots = edges.repeat(scores.shape[:-1] + (1,))
    bins = torch.searchsorted(edges, knots) - 1
    bins[knots == edges[0]] = 0
    bins[knots == edges[-1]] = len(edges) - 2
    bins = bins.clamp(0, len(edges) - 2)
    density = torch.softmax(scores, dim=-1)
    base = (torch.cumsum(density, dim=-1) - density).gather(-1, bins)
    widths = edges[1:] - edges[:-1]
    fraction = (knots - edges[bins]) / widths[bins]
    area = base + density.gather(-1, bins) * fraction.clamp(0.0, 1.0)
    area[knots <= edges[0]] = 0.0
    area[knots >= edges[-1]] = 1.0
    area = area.clip(0.0, 1.0)
    area[..., 0], area[..., -1] = 0.0, 1.0
    return (area[..., 1:] - area[..., :-1]).clamp_min(0.0)


def _tail_average(width):
    median = HalfNormal(torch.tensor(1.0)).icdf(torch.tensor(0.5))
    return HalfNormal(width / median + 1e-8).mean


def response_mean(members, grid, center, spread, *, temperature=0.9):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Regression temperature must be finite and positive.")
    masses = []
    for item in members:
        scores = item[0].squeeze(0)
        # At unit temperature the bucket probabilities use the original logits' dtype.
        if temperature != 1.0:
            scores = scores.float() / temperature
        masses.append(_mass_on_grid(scores.squeeze(0), grid))
    log_mass = torch.stack(masses, dim=0).mean(dim=0).log()
    if log_mass.dtype == torch.float16:
        log_mass = log_mass.float()
    density = torch.softmax(log_mass, dim=-1)
    widths = grid[1:] - grid[:-1]
    expectation = grid[:-1] + widths / 2
    expectation[0] = -_tail_average(widths[0]) + grid[1]
    expectation[-1] = _tail_average(widths[-1]) + grid[-2]
    result = density @ expectation.to(log_mass.device).type(log_mass.dtype)
    return np.asarray(result.detach().float().cpu().numpy(), dtype=np.float64) * spread + center
