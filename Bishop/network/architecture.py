"""Deterministic inference architecture for the 24-block table checkpoints."""

from __future__ import annotations

import torch
from torch import nn

from .batching import scoped_autobatch
from .block import TableBlock
from .representation import FeaturePairs, Response, Targets
from .routing import SLOTS, WIDTH

BINS = 5000


class TableNetwork(nn.Module):
    def __init__(self, task):
        super().__init__()
        if task not in {"classification", "regression"}:
            raise ValueError(f"Unsupported task: {task}")
        self.task_type = task.title()
        self.autobatch = False
        self.last_autobatch_stats = {}
        self.embed_dim = WIDTH
        self.features_per_group = 2
        self.target_tokens = SLOTS
        self.features = FeaturePairs()
        self.labels = Targets()
        self.blocks = nn.ModuleList(TableBlock() for _ in range(24))
        if task == "classification":
            self.class_head = Response(256, 10, deep=True)
        else:
            self.value_head = Response(512, BINS, deep=False)
            self.register_buffer("_reg_borders", torch.empty(BINS + 1))

    @scoped_autobatch
    def forward(self, features, labels, context_size, mode):
        if mode != self.task_type:
            raise ValueError(f"Loaded {self.task_type} weights, got {mode}.")
        if (
            features.ndim != 3
            or labels.ndim != 2
            or features.shape[0] != labels.shape[0]
            or not 0 < context_size < features.size(1)
            or labels.size(1) < context_size
        ):
            raise ValueError("Expected a batch of training and query rows plus training targets.")
        regression = mode == "Regression"
        fields = self.features(features, context_size)
        targets = self.labels(labels, context_size, features.size(1), regression)
        dtype = torch.get_autocast_dtype(features.device.type) if torch.is_autocast_enabled() else torch.float32
        table = torch.cat((fields, targets), dim=2).to(dtype)
        del fields, targets
        for block in self.blocks:
            table = block(table, context_size)
        query = table[:, context_size:, -SLOTS:, :]
        if regression:
            return {"reg_output": [self.value_head(query)]}
        return {"cls_output": self.class_head(query)}


def restore(bundle):
    """Validate the numeric slots against the ordered network state before loading."""
    with torch.device("meta"):
        model = TableNetwork(bundle.task)
    tensors = bundle.tensors
    expected = model.state_dict()
    if len(tensors) != len(expected):
        raise ValueError(f"Expected {len(expected)} tensors, got {len(tensors)}.")
    # The file format orders all parameters and buffers by their full state keys.
    state = {}
    for index, key in enumerate(sorted(expected)):
        source, target = tensors[index], expected[key]
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError(f"Incompatible shape or dtype at tensor {index:04d}.")
        state[key] = source
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()
