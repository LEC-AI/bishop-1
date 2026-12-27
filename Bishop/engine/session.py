"""Single-device inference for the classification and regression recipes."""

from __future__ import annotations

import gc
import logging

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from Bishop.network.batching import PREALLOC_QUERY_CUT_MARK, KVCommitError
from Bishop.network.block import GATE_SIZE
from Bishop.runtime import reset_rng

from .pooling import class_probabilities, label_orders, response_mean
from .recipes import read_plans as _read_plans
from .tables import RecipeBook, class_matrix, regression_matrix

_log = logging.getLogger(__name__)


def _recoverable(failure):
    visited = set()
    while failure is not None and id(failure) not in visited:
        visited.add(id(failure))
        if isinstance(failure, KVCommitError):
            # A partially published KV cache must never be retried in place.
            return False
        if isinstance(failure, torch.cuda.OutOfMemoryError):
            return True
        if isinstance(failure, RuntimeError):
            message = str(failure).lower()
            if any(
                fragment in message
                for fragment in (
                    PREALLOC_QUERY_CUT_MARK,
                    "out of memory",
                    "retryable cuda out_of_memory",
                    "cuda error: invalid configuration argument",
                    "cudaerrorinvalidconfiguration",
                    "retryable cuda invalid_configuration",
                )
            ):
                return True
        failure = failure.__cause__ or failure.__context__
    return False


# Preserve the query boundaries for wide ensemble members.
_CLASSIFICATION_QUERY_LIMIT = 21_647
_REGRESSION_QUERY_LIMIT = 957


def _query_limit(training, total, columns, *, regression):
    """Use full queries when safe, otherwise preserve the baseline batch boundaries."""
    elements_per_row = ((columns + 1) // 2) * GATE_SIZE
    cap = (2**32 - 1) // elements_per_row - training
    if cap <= 0 or total <= cap:
        # If the context alone exceeds the limit, the kernel handles row chunking.
        return total
    fixed = _REGRESSION_QUERY_LIMIT if regression else _CLASSIFICATION_QUERY_LIMIT
    return min(fixed, cap)


class Estimator:
    """Use one loaded checkpoint and its matching feature plan for multiple splits."""

    # Also applies when loading a fold saved before this option existed.
    regression_temperature = 0.9

    def __init__(
        self,
        *,
        tensors,
        device,
        inference_config,
        autobatch=False,
        mix_precision=True,
        adaptive_svd=True,
        deterministic=False,
    ):
        from Bishop.network import restore

        self.deterministic = deterministic
        self.key = 0
        self.accelerator = torch.device(device)
        self.mix_precision = mix_precision
        reset_rng(deterministic=self.deterministic)
        plans = _read_plans(inference_config)
        self.core = restore(tensors)
        self.autobatch = autobatch
        self.autobatch_stats = []
        self.recipes = RecipeBook(plans, self.key)
        self.adaptive_svd = adaptive_svd
        self.label_encoder = LabelEncoder()

    @property
    def adaptive_svd(self):
        """Enable size-dependent SVD selection independently of inference batching."""
        return self.recipes.adaptive_svd

    @adaptive_svd.setter
    def adaptive_svd(self, enabled):
        if not isinstance(enabled, bool):
            raise TypeError("adaptive_svd must be a bool")
        self.recipes.adaptive_svd = enabled

    @property
    def autobatch(self):
        return self.core.autobatch

    @autobatch.setter
    def autobatch(self, value):
        if not isinstance(value, bool):
            raise TypeError("autobatch must be a bool")
        self.core.autobatch = value

    def infer(self, context, response, query, task_type="Classification"):
        if task_type != self.core.task_type:
            raise ValueError(f"Loaded {self.core.task_type} weights, got {task_type}.")
        self.autobatch_stats = []
        if not len(query) or not len(context) or len(context) != len(response):
            raise ValueError("Expected nonempty train/test data and one label per train row")
        reset_rng(deterministic=self.deterministic)
        if task_type == "Classification":
            return self._classify(context, response, query)
        return self._regress(context, response, query)

    def _classify(self, context, response, query):
        labels = np.asarray(response)
        if labels.ndim != 1 or pd.isna(labels).any():
            raise ValueError("Expected a label vector without missing values")
        source = {mode: class_matrix(context, query, dates=mode) for mode in self.recipes.policies}
        encoded = self.label_encoder.fit_transform(labels)
        size = len(self.label_encoder.classes_)
        if not 2 <= size <= 10:
            raise ValueError("Expected 2 to 10 classes")
        orders = label_orders(size, len(self.recipes.plans), self.key)
        members = self.recipes.matrices(source, len(encoded))
        scores = [self._evaluate(values, order[encoded], order) for values, order in zip(members, orders, strict=True)]
        return class_probabilities(scores)

    def _regress(self, context, response, query):
        source = {}
        for mode in self.recipes.policies:
            source[mode], normalized, center, spread = regression_matrix(context, response, query, dates=mode)
        members = self.recipes.matrices(source, len(normalized))
        scores = [self._evaluate(values, normalized.copy(), None) for values in members]
        return response_mean(
            scores, self.core._reg_borders, center, spread, temperature=self.regression_temperature
        )

    def _tensor(self, array):
        return torch.from_numpy(np.asarray(array)).float().to(self.accelerator).unsqueeze(0)

    def _forward(self, rows, targets, count, order):
        features = self._tensor(rows)
        torch.manual_seed(self.key)
        torch.cuda.manual_seed_all(self.key)
        backend = self.accelerator.type
        with (
            torch.autocast(device_type=backend, enabled=self.mix_precision and backend == "cuda"),
            torch.inference_mode(),
        ):
            result = self.core(
                features=features,
                labels=targets,
                context_size=count,
                mode="Regression" if order is None else "Classification",
            )
            if self.autobatch:
                self.autobatch_stats.append(self.core.last_autobatch_stats)
            if order is None:
                scores = result["reg_output"][0]
            else:
                scores = result["cls_output"].squeeze(0)[:, : len(order)].float() / 0.9
                scores = scores[..., order]
        return scores.detach().cpu()

    def _evaluate(self, matrix, labels, order):
        # Keep all context rows on every retry. Never drop an ensemble member.
        count = len(labels)
        total = len(matrix) - count
        torch.manual_seed(self.key)
        torch.cuda.manual_seed_all(self.key)
        self.core.to(self.accelerator)
        targets = self._tensor(labels)
        chunks = []
        offset = 0
        limit = _query_limit(count, total, matrix.shape[1], regression=order is None)
        if limit < total:
            _log.info("Context %d, query %d, width %d, query limit %d", count, total, matrix.shape[1], limit)
        while offset < total:
            length = min(limit, total - offset)
            rows = np.concatenate([matrix[:count], matrix[count + offset : count + offset + length]])
            try:
                chunks.append(self._forward(rows, targets, count, order))
            except Exception as exc:
                if length == 1 or not _recoverable(exc):
                    raise
                exc.__traceback__ = None
                gc.collect()
                torch.cuda.empty_cache()
                limit = 16384 if length == total and length > 16384 else max(1, length // 2)
                _log.info("Retrying %d query rows in groups of %d", total, limit)
                continue
            offset += length
        return torch.cat(chunks, dim=1 if order is None else 0)
