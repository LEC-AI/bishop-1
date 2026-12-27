"""Attention across observations, feature pairs and the four target tokens."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from .batching import autobatch

WIDTH = 256
HEAD_WIDTH = 32
SLOTS = 4
LABEL_WIDTH = WIDTH * SLOTS
ROW_LIMIT = 65535


@autobatch(
    batch_dim=1, split_args_names=("values",),
    can_split=lambda a: a["values"].ndim >= 3,
)
def standardize(values, gain=None):
    """Keep the affine operations at the precision of the stored gains."""
    if gain is not None:
        values = values.to(gain.dtype)
    # The fused CUDA kernel in torch 2.9.1 leaves invalid output past
    # 2**32 elements. A row is independent along the last axis.
    width = values.size(-1)
    if values.numel() >= 2**32:
        rows = values.reshape(-1, width)
        chunk = (2**30) // width
        return torch.cat(
            [F.rms_norm(part, (width,), gain, eps=1e-5) for part in rows.split(chunk)], dim=0
        ).reshape_as(values)
    return F.rms_norm(values, (width,), gain, eps=1e-5)


class Gain(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, values):
        return standardize(values, self.weight)


@autobatch(batch_dim=0, split_args_names=("queries", "keys", "values"))
def _context(queries, keys, values, *, across_columns):
    # Row attention uses the original, unstacked value precision. History
    # attention and target self-attention pack K and V before the SDPA call.
    if not across_columns:
        keys, values = torch.stack((keys, values), dim=2).unbind(dim=2)
    tensors = [t.transpose(1, 2) for t in (queries, keys, values)]
    engines = [
        SDPBackend.MATH,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
    ]
    if not torch.are_deterministic_algorithms_enabled():
        engines.insert(0, SDPBackend.FLASH_ATTENTION)
    with sdpa_kernel(engines):
        if across_columns and queries.size(0) > ROW_LIMIT:
            parts = zip(*(t.split(ROW_LIMIT) for t in tensors))
            result = torch.cat([F.scaled_dot_product_attention(*part) for part in parts])
        else:
            result = F.scaled_dot_product_attention(*tensors)
    return result.transpose(1, 2)


class AttentionRoute(nn.Module):
    """One projection pair with length-dependent temperature per head."""

    def __init__(self, width=WIDTH, *, history=False, across_columns=False, joint_output=False):
        super().__init__()
        self.heads = width // HEAD_WIDTH
        self.across_columns = across_columns
        self.joint_output = joint_output
        self.slope_limit, self.base_limit = (0.5, 5.0) if history else (0.4, 1.0)
        self.query = nn.Linear(width, width)
        self.memory = nn.Linear(width, 2 * width)
        self.query_gain = nn.Parameter(torch.ones(HEAD_WIDTH))
        self.key_gain = nn.Parameter(torch.ones(HEAD_WIDTH))
        self.temperature = nn.Linear(1, self.heads)
        projection_width = LABEL_WIDTH if joint_output else width
        self.combine = nn.Linear(projection_width, projection_width)
        self._plan_signature = (width, self.heads, history, across_columns, joint_output)

    @autobatch(batch_dim=1, split_args_names=("vectors",),
               signature_extra=lambda a: a["self"]._plan_signature)
    def _rescale(self, vectors, count):
        log_size = (
            (torch.ones((), dtype=torch.float32, device=vectors.device) * count).clamp(min=1).log()
        )
        length = log_size.to(vectors.dtype).reshape(1, 1)
        ceiling, span = self.slope_limit, self.base_limit
        rate = (ceiling / 2) * torch.tanh((2 / ceiling) * self.temperature.weight) + ceiling / 2
        factor = (rate @ length.T).squeeze() + 1.0
        shift = (span / 2) * torch.tanh((self.temperature.bias * 2) / span) + span / 2
        scale = factor * shift.to(vectors.dtype)
        return vectors * scale.reshape(1, 1, self.heads, 1)

    def _attend(self, source, context):
        batches, length, width = source.shape
        capacity = context.shape[1]
        query = self.query(source).view(batches, length, self.heads, HEAD_WIDTH)
        pair = self.memory(context).view(batches, capacity, 2, self.heads, HEAD_WIDTH)
        keys, values = pair.unbind(dim=2)
        query = self._rescale(standardize(query, self.query_gain), capacity)
        keys = standardize(keys, self.key_gain)
        return _context(query, keys, values, across_columns=self.across_columns).reshape(
            batches, length, width
        )

    # Split independent feature groups (history) or independent rows
    # (within-row attention). Never cut the softmax sequence or train prefix.
    @autobatch(
        batch_dim=1, split_args_names=("source", "context"),
        can_split=lambda a: a["source"].ndim == a["context"].ndim == 4
        and a["source"].shape[:2] == a["context"].shape[:2],
        kv_feature_axis="kv_cache_hook",
        signature_extra=lambda a: a["self"]._plan_signature,
    )
    def forward(self, source, context):
        packed = source.reshape(-1, *source.shape[-2:])
        memory = context.reshape(-1, *context.shape[-2:])
        update = self._attend(packed, memory)
        if self.across_columns:
            update = update.reshape_as(source)
            if self.joint_output:
                update = update.flatten(-2)
        return self.combine(update).reshape_as(source)
