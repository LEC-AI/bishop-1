"""Bind an operator once and derive compatible input slices without copying data."""

from inspect import BoundArguments, Parameter

import numpy as np
import torch


def axis_size(value, axis):
    if hasattr(value, "ndim") and -value.ndim <= axis < value.ndim:
        return value.shape[axis]
    return None


def section(value, axis, left, right):
    if isinstance(value, torch.Tensor):
        return value.narrow(axis, left, right - left)
    indices = [slice(None)] * value.ndim
    indices[axis] = slice(left, right)
    return value[tuple(indices)]


def _describe(value):
    if isinstance(value, torch.Tensor):
        return value.shape, value.stride(), value.dtype, value.device
    if isinstance(value, np.ndarray):
        return value.shape, value.strides, value.dtype
    if isinstance(value, (bool, int, float, str, type(None), torch.dtype)):
        return value
    if isinstance(value, (list, tuple)):
        return tuple(map(_describe, value))
    if isinstance(value, dict):
        return tuple((key, _describe(item)) for key, item in value.items())
    return type(value)


def _fields(bound):
    for name, value in bound.arguments.items():
        kind = bound.signature.parameters[name].kind
        if kind == Parameter.VAR_POSITIONAL:
            for offset, item in enumerate(value):
                yield name, offset, item
        elif kind == Parameter.VAR_KEYWORD:
            for keyword, item in value.items():
                yield name, keyword, item
        else:
            yield name, None, value


class SplitInputs:
    """Select matching dimensions, leaving static arguments and other axes intact."""

    def __init__(self, bound, axis, element, names, count):
        self.bound = bound
        self.axis = axis
        self.fields = tuple(_fields(bound))
        candidates = [
            (name, slot, value) for name, slot, value in self.fields
            if isinstance(value, element) and axis_size(value, axis) is not None
            and (names is None or (slot if isinstance(slot, str) else name) in names)
        ]
        self.reference = candidates[0][2] if candidates else None
        self.total = axis_size(self.reference, axis)
        matching = [item for item in candidates if axis_size(item[2], axis) == self.total]
        self.selected = matching[:count] if names is None else matching

    def tensors(self):
        return (value for _, _, value in self.selected)

    def plan_key(self, operation, tagged, extra):
        arguments = self.bound.arguments
        dtype = None
        if isinstance(self.reference, torch.Tensor):
            backend = self.reference.device.type
            if backend in ("cpu", "cuda") and torch.is_autocast_enabled(backend):
                dtype = torch.get_autocast_dtype(backend)
        layout = tuple(
            (name, slot, _describe(value))
            for name, slot, value in self.fields if name != "self"
        )
        suffix = extra(arguments) if extra is not None else None
        return operation, type(arguments.get("self")), dtype, tagged, layout, suffix

    def invoke(self, operation, left, right):
        arguments = self.bound.arguments.copy()
        for name, slot, value in self.selected:
            part = section(value, self.axis, left, right)
            if slot is None:
                arguments[name] = part
            elif isinstance(slot, int):
                series = list(arguments[name])
                series[slot] = part
                arguments[name] = tuple(series)
            else:
                arguments[name] = {**arguments[name], slot: part}
        partial = BoundArguments(self.bound.signature, arguments)
        return operation(*partial.args, **partial.kwargs)
