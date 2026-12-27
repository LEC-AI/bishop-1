"""Choose and refine operator widths within a single network forward."""

from collections import Counter
from dataclasses import dataclass, field
from itertools import chain

import torch


@dataclass
class ForwardState:
    plans: dict = field(default_factory=dict)
    split_functions: set = field(default_factory=set)
    budget: dict = field(default_factory=dict)
    small_forward: bool = False
    stats: Counter = field(default_factory=Counter)

    def retry(self, reference, reason):
        release_workspace(self, reference, reason)
        self.stats[f"{reason}_retries"] += 1

    def choose(self, key, inputs, fixed, failure, estimate):
        """Reuse a compatible width or seed one from the current device budget."""
        plan = self.plans.get(key)
        self.stats["plan_misses" if plan is None else "plan_hits"] += 1
        total = inputs.total
        if failure is not None:
            self.retry(inputs.reference, failure)
            smaller = max(1, total // 2)
            if plan is None:
                plan = self.plans[key] = Window(smaller)
            plan.width = min(plan.width, smaller)
            plan.best = min(plan.best, plan.width)
            plan.rejected = total
        elif plan is None:
            size = min(fixed, total) if fixed is not None else estimate(
                inputs.reference, inputs.tensors(), total, self
            )
            plan = self.plans[key] = Window(size)

        width = plan.width
        if fixed is None and plan.can_grow(total):
            ceiling = estimate(
                inputs.reference, inputs.tensors(), total, self, workspace_multiplier=3
            )
            if ceiling > width:
                width = min(ceiling, width + max(1, width // 2))
                plan.probed = True
                self.stats["growth_attempts"] += 1
        return plan, width


@dataclass
class Window:
    """Track a reusable width, the best completed slice and the first unsafe size."""

    width: int
    best: int = 0
    rejected: int | None = None
    probed: bool = False

    def can_grow(self, total):
        return (
            not self.probed and self.rejected is None
            and self.best == self.width and total >= 3 * self.width
        )

    def shrink(self, attempted, requested):
        self.rejected = attempted if self.rejected is None else min(attempted, self.rejected)
        if self.best >= attempted:
            self.best = 0
        # On a failed growth probe, return to the last proven width.
        self.width = self.best if self.best and requested > self.width else max(1, attempted // 2)
        return self.width


def available_bytes(state, device):
    """Credit half the unused reservation and leave a fifth of the total free."""
    if device not in state.budget:
        try:
            free, _ = torch.cuda.mem_get_info(device)
            reserved = torch.cuda.memory_reserved(device)
            idle = max(0, reserved - torch.cuda.memory_allocated(device))
            state.budget[device] = (free + idle // 2) * 4 // 5
        except RuntimeError:
            state.budget[device] = None
    return state.budget[device]


def small_input(features, embed_dim, features_per_group, target_tokens):
    """Account for projection buffers and a dense attention workspace."""
    if not isinstance(features, torch.Tensor) or not features.is_cuda or features.ndim != 3:
        return False
    batch, rows, columns = features.shape
    if rows > 2048 or columns > 128:
        return False
    groups = (columns + features_per_group - 1) // features_per_group + target_tokens
    required = batch * rows * groups * (16 * embed_dim + 32 * max(rows, groups)) * 4
    try:
        free, _ = torch.cuda.mem_get_info(features.device)
    except RuntimeError:
        return False
    return required <= free // 5


def full_fits(args, kwargs, state):
    """Avoid signature binding for inexpensive calls on a single device."""
    device = None
    size = 0
    for value in chain(args, kwargs.values()):
        if isinstance(value, torch.Tensor) and value.is_cuda:
            if device is not None and device != value.device:
                return False
            device = value.device
            size += value.numel() * value.element_size()
    if device is None:
        return False
    room = available_bytes(state, device)
    return room is not None and 5 * size <= room


def _size(value):
    return value.numel() * value.element_size() if isinstance(value, torch.Tensor) else value.nbytes


def estimate_width(reference, inputs, total, scope, *, workspace_multiplier=4):
    if not isinstance(reference, torch.Tensor) or not reference.is_cuda:
        return total
    room = available_bytes(scope, reference.device)
    if room is None:
        return total
    per_item = max(1, sum(map(_size, inputs)) // total)
    fits = (room - _size(reference)) // (workspace_multiplier * per_item)
    return max(1, min(total, fits))


def release_workspace(state, reference, reason):
    if reason == "oom" and isinstance(reference, torch.Tensor) and reference.is_cuda:
        state.small_forward = False
        state.budget.pop(reference.device, None)
        with torch.cuda.device(reference.device):
            torch.cuda.empty_cache()
