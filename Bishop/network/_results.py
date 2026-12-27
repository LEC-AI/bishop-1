"""Assemble structured results and publish cache updates after validation."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np
import torch

from ._inputs import axis_size, section


PREALLOC_QUERY_CUT_MARK = "prealloc refused, cut query batch"
_span = ContextVar("bishop.batching.kv_span", default=None)
_pending = ContextVar("bishop.batching.kv_writes", default=None)


class KVCommitError(Exception):
    """A cache update may already be visible, so a local retry is unsafe."""

    def __init__(self, kind: str, detail: str):
        self.kind = kind
        self.reason = f"kv_commit_{kind}"
        super().__init__(f"{self.reason}: {detail}")


class _CapacityError(RuntimeError):
    """Only splitting the outer query can reduce the final output size."""


def output_error(error):
    return _CapacityError(f"{PREALLOC_QUERY_CUT_MARK}: {error}")


def retry_kind(error):
    if isinstance(error, _CapacityError):
        return None
    if isinstance(error, (torch.cuda.OutOfMemoryError, MemoryError)):
        return "oom"
    if isinstance(error, RuntimeError):
        text = str(error).lower()
        if "cuda out of memory" in text or "cuda error: out of memory" in text:
            return "oom"
        if "cuda error: invalid configuration argument" in text or "cudaerrorinvalidconfiguration" in text:
            return "launch"
    return None


@contextmanager
def _output_allocation():
    try:
        yield
    except (RuntimeError, MemoryError) as error:
        if retry_kind(error) != "oom":
            raise
        raise output_error(error) from error


def current_kv_span() -> tuple[int, int, int] | None:
    """Absolute feature group bounds and the original width, if sliced."""
    return _span.get()


def collecting_writes():
    return _pending.get() is not None


def defer_kv_write(commit: Callable[[], None]) -> bool:
    queue = _pending.get()
    if queue is None:
        return False
    queue.append(commit)
    return True


def _bounds(left, right, total):
    parent = _span.get()
    if total is None:
        return None
    if parent is not None and total == parent[1] - parent[0]:
        return parent[0] + left, parent[0] + right, parent[2]
    return None if left == 0 and right == total else (left, right, total)


@dataclass
class _Publication:
    writes: list = field(default_factory=list)
    retained: list = field(default_factory=list)

    def publish(self, parent):
        if not self.writes:
            return
        try:
            if parent is None:
                for action in self.writes:
                    action()
            else:
                parent.extend(self.writes)
            for node, part in self.retained:
                node.keep(part)
        except (RuntimeError, MemoryError) as error:
            kind = retry_kind(error)
            if kind is None:
                raise
            failure = KVCommitError(kind, str(error))
        else:
            return
        raise failure


@contextmanager
def cache_updates(left, right, total):
    """Nested operations contribute writes to the outermost successful slice."""
    parent = _pending.get()
    transaction = _Publication()
    span_token = _span.set(_bounds(left, right, total))
    token = _pending.set(transaction.writes)
    try:
        yield transaction
        transaction.publish(parent)
    finally:
        _pending.reset(token)
        _span.reset(span_token)


class ResultTree:
    """Preserve container types while combining array leaves along the batch axis."""

    def __init__(self, sample, axis, total, width, preallocate):
        self.axis = axis
        self.container = type(sample)
        self.children = self.buffer = self.pieces = self.scalar = None

        def child(item):
            return ResultTree(item, axis, total, width, preallocate)

        if isinstance(sample, dict):
            self.children = {name: child(item) for name, item in sample.items()}
        elif isinstance(sample, (list, tuple)):
            self.children = [child(item) for item in sample]
        elif isinstance(sample, (torch.Tensor, np.ndarray)) and axis_size(sample, axis) == width:
            if not preallocate:
                self.pieces = []
                return
            shape = list(sample.shape)
            shape[axis] = total
            with _output_allocation():
                if isinstance(sample, torch.Tensor):
                    self.buffer = sample.new_empty(shape)
                else:
                    self.buffer = np.empty(shape, dtype=sample.dtype)

    def _leaves(self, result):
        if isinstance(self.children, dict):
            for key, node in self.children.items():
                yield from node._leaves(result[key])
        elif self.children is not None:
            for node, item in zip(self.children, result, strict=True):
                yield from node._leaves(item)
        else:
            yield self, result

    def keep(self, item):
        if self.pieces is None:
            self.scalar = item
        else:
            self.pieces.append(item)

    def append(self, result, left, right, transaction):
        """Validate before cache publication and retain deferred values last."""
        for leaf, item in self._leaves(result):
            if leaf.buffer is not None or leaf.pieces is not None:
                if axis_size(item, self.axis) != right - left:
                    raise ValueError("autobatch output batch axis changed between chunks")
            if leaf.buffer is not None:
                target = section(leaf.buffer, self.axis, left, right)
                if isinstance(target, torch.Tensor):
                    target.copy_(item)
                else:
                    target[...] = item
            elif transaction is not None and transaction.writes:
                transaction.retained.append((leaf, item))
            else:
                leaf.keep(item)

    def finish(self):
        if isinstance(self.children, dict):
            return self.container((key, node.finish()) for key, node in self.children.items())
        if self.children is not None:
            items = [node.finish() for node in self.children]
            return self.container(*items) if hasattr(self.container, "_fields") else self.container(items)
        if self.pieces is None:
            return self.scalar if self.buffer is None else self.buffer
        if len(self.pieces) == 1:
            return self.pieces[0]
        with _output_allocation():
            if isinstance(self.pieces[0], torch.Tensor):
                return torch.cat(self.pieces, dim=self.axis)
            return np.concatenate(self.pieces, axis=self.axis)
