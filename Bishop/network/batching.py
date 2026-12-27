"""Operator dispatch and per-forward control for adaptive inference batching."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from inspect import signature
from typing import Literal

import numpy as np
import torch

from ._inputs import SplitInputs
from ._results import (
    KVCommitError,
    PREALLOC_QUERY_CUT_MARK,
    ResultTree,
    cache_updates,
    collecting_writes,
    current_kv_span,
    defer_kv_write,
    output_error as _output_error,
    retry_kind as _retry_kind,
)
from ._schedule import (
    ForwardState as _Scope,
    available_bytes as _available_bytes,
    estimate_width as _initial_limit,
    full_fits as _can_try_full,
    release_workspace as _recover,
    small_input,
)


_enabled = ContextVar("bishop.batching.enabled", default=False)
_scope = ContextVar("bishop.batching.scope", default=None)


@contextmanager
def autobatch_mode(enabled=True):
    """Enable or suspend scheduling without affecting other contexts."""
    if not isinstance(enabled, bool):
        raise TypeError("autobatch must be a bool")
    token = _enabled.set(enabled)
    try:
        yield
    finally:
        _enabled.reset(token)


@contextmanager
def autobatch_scope():
    """Share the current plan cache until the outermost call returns."""
    state = _scope.get()
    if state is not None:
        yield state.stats
        return
    state = _Scope()
    token = _scope.set(state)
    try:
        yield state.stats
    finally:
        _scope.reset(token)


def v2_active() -> bool:
    return _enabled.get() and _scope.get() is not None


def mark_small_forward(x, embed_dim, features_per_group, target_tokens):
    state = _scope.get()
    if state is not None:
        state.small_forward = small_input(x, embed_dim, features_per_group, target_tokens)


def scoped_autobatch(func):
    """Capture the counters for a network invocation, including failed calls."""
    @wraps(func)
    def forward(self, features, *args, **kwargs):
        self.last_autobatch_stats = {}
        with autobatch_mode(self.autobatch):
            if not self.autobatch:
                return func(self, features, *args, **kwargs)
            with autobatch_scope() as stats:
                mark_small_forward(features, self.embed_dim, self.features_per_group, self.target_tokens)
                try:
                    return func(self, features, *args, **kwargs)
                finally:
                    self.last_autobatch_stats = dict(stats)
    return forward


def _attempt(operation, args, kwargs, inputs, tagged, left, right, output, preallocate):
    """Keep all temporary views inside the attempt so failures release them."""
    context = cache_updates(left, right, inputs.total) if tagged else nullcontext()
    with context as transaction:
        if left == 0 and right == inputs.total:
            return operation(*args, **kwargs)
        part = inputs.invoke(operation, left, right)
        if output is None:
            output = ResultTree(part, inputs.axis, inputs.total, right - left, preallocate)
        output.append(part, left, right, transaction)
        return output


def _execute(operation, args, kwargs, inputs, tagged, state, plan, width, adjust, preallocate):
    """Resume at the first uncommitted position after a recoverable error."""
    cursor = 0
    output = None
    while cursor < inputs.total:
        stop = min(inputs.total, cursor + width)
        size = stop - cursor
        whole = size == inputs.total
        if not whole:
            state.split_functions.add(operation)
        state.stats["full_attempts" if whole else "chunk_attempts"] += 1
        try:
            result = _attempt(operation, args, kwargs, inputs, tagged, cursor, stop, output, preallocate)
        except (RuntimeError, MemoryError) as error:
            reason = _retry_kind(error)
            if not adjust or reason is None or size == 1:
                raise
        else:
            if whole:
                plan.best = inputs.total
                return result
            if cursor == 0:
                state.stats["split_calls"] += 1
            output = result
            cursor = stop
            plan.best = max(plan.best, size)
            plan.width = width
            continue

        state.split_functions.add(operation)
        state.retry(inputs.reference, reason)
        width = plan.shrink(size, width)
    return output.finish()


def autobatch(
    batch_size: int | None = None,
    batch_dim: int = 0,
    auto_adjust: bool = True,
    inplace: bool = True,
    element_type: Literal["tensor", "ndarray"] = "tensor",
    num_batched_tensor: int | None = None,
    *,
    split_args_names=None,
    can_split=None,
    signature_extra=None,
    kv_feature_axis=False,
):
    """Decorate an operator with optional argument selection and cache handling.

    Name selectors, split predicates and signature extensions receive bound
    arguments. A string cache selector names the hook on the owning module.
    """
    if element_type not in ("tensor", "ndarray"):
        raise ValueError(f"invalid element_type: {element_type}")
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be positive")
    element = torch.Tensor if element_type == "tensor" else np.ndarray
    hook = kv_feature_axis if isinstance(kv_feature_axis, str) else None
    fast = (
        batch_size is None and element is torch.Tensor
        and (hook is not None or kv_feature_axis is False)
    )

    def decorate(operation):
        parameters = signature(operation)

        def dispatch(args, kwargs, state):
            tagged = kv_feature_axis
            if hook is not None:
                owner = args[0] if args else kwargs.get("self")
                tagged = getattr(owner, hook, None) is not None
            failure = reason = None
            if (
                fast and not tagged and operation not in state.split_functions
                and not collecting_writes()
                and (state.small_forward or _can_try_full(args, kwargs, state))
            ):
                state.stats["full_attempts"] += 1
                try:
                    answer = operation(*args, **kwargs)
                except (RuntimeError, MemoryError) as error:
                    reason = _retry_kind(error)
                    if not auto_adjust or reason is None:
                        raise
                    failure = error
                else:
                    state.stats["fast_full_calls"] += 1
                    return answer

            bound = parameters.bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            names = split_args_names(values) if callable(split_args_names) else split_args_names
            if callable(kv_feature_axis):
                tagged = kv_feature_axis(values)
            inputs = SplitInputs(bound, batch_dim, element, names, num_batched_tensor)
            if inputs.total is None or inputs.total <= 1 or (can_split is not None and not can_split(values)):
                if tagged:
                    return _attempt(operation, args, kwargs, inputs, True, 0, inputs.total, None, inplace)
                if failure is not None:
                    raise failure
                return operation(*args, **kwargs)

            key = inputs.plan_key(operation, tagged, signature_extra)
            if failure is not None:
                failure.__traceback__ = None
                del failure
            plan, width = state.choose(key, inputs, batch_size, reason, _initial_limit)
            return _execute(operation, args, kwargs, inputs, tagged, state, plan, width, auto_adjust, inplace)

        @wraps(operation)
        def invoke(*args, **kwargs):
            if not _enabled.get():
                return operation(*args, **kwargs)
            state = _scope.get()
            if state is not None:
                return dispatch(args, kwargs, state)
            with autobatch_scope():
                return dispatch(args, kwargs, _scope.get())

        return invoke
    return decorate
