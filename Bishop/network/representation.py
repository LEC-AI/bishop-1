"""Paired numeric features and task-specific labels for tables."""

import torch
from torch import nn
from torch.nn import functional as F
from .batching import autobatch
from .routing import LABEL_WIDTH, WIDTH, SLOTS, Gain, standardize


def _statistics(train):
    count = torch.sum(~torch.isnan(train), dim=1).clip(min=1.0)
    return torch.nansum(train, dim=1) / count, count


def _normalize_pairs(values, observed):
    """Fit imputation, normalization and per-pair feature counts on the train prefix."""
    batch, rows, columns = values.shape
    if columns % 2:
        values = F.pad(values, (0, 1))
    pairs = values.reshape(batch, rows, -1, 2)
    means, _ = _statistics(pairs[:, :observed])
    filled = torch.where(~torch.isfinite(pairs), means.unsqueeze(1), pairs)
    train = filled[:, :observed]
    average, count = _statistics(train)
    deviations = average.unsqueeze(1).repeat_interleave(observed, dim=1) - train
    sigma = torch.sqrt(torch.nansum(torch.square(deviations), dim=1) / (count - 1)) + 1e-20
    if observed == 1:
        sigma[:] = 1.0
    unit = ((filled - average.unsqueeze(1)) / sigma.unsqueeze(1)).clip(min=-100, max=100)
    varying = ~torch.all(unit[:, :observed] == unit[:, :1], dim=1)
    used = varying.sum(-1).unsqueeze(-1).clip(min=1)
    adjusted = unit * torch.sqrt(2 / used).unsqueeze(1)
    return adjusted.masked_fill(torch.isnan(pairs), float("nan"))


class FeaturePairs(nn.Module):
    def __init__(self):
        super().__init__()
        self.missing = nn.Embedding(1, WIDTH)
        self.scalar = nn.Sequential(
            nn.Linear(1, 128),
            Gain(128),
            nn.ReLU(),
            nn.Linear(128, WIDTH),
            Gain(WIDTH),
            nn.ReLU(),
        )
        self.combine = nn.Sequential(
            nn.Linear(2 * WIDTH, WIDTH),
            Gain(WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, WIDTH),
            Gain(WIDTH),
        )
        self.position = nn.Linear(WIDTH // 4, WIDTH)

    @autobatch(batch_dim=1, split_args_names=("cells",))
    def _numeric(self, cells):
        return self.scalar(cells)

    @autobatch(batch_dim=1, split_args_names=("combined",))
    def _fuse(self, combined):
        return self.combine(combined.flatten(3))

    @autobatch(batch_dim=1, split_args_names=("cells",))
    def _encode(self, cells):
        absent = torch.isnan(cells)
        values = self._numeric(cells.masked_fill(absent, 0.0))
        # Merge missing values within the current row chunk. A separately
        # batched merge would also allocate a full-table output buffer.
        return torch.where(absent, self.missing.weight[0].expand_as(values), values)

    def forward(self, features, observed):
        # Fit all statistics before slicing and draw positions once per table.
        cells = _normalize_pairs(features, observed).unsqueeze(-1)
        # Release the scalar activations before allocating the fusion workspace.
        encoded = self._fuse(self._encode(cells))
        coordinates = torch.randn(
            (encoded.shape[2], WIDTH // 4), device=encoded.device, dtype=encoded.dtype
        )
        encoded += self.position(coordinates)[None, None]
        return encoded


class Targets(nn.Module):
    def __init__(self):
        super().__init__()
        self.category = nn.Embedding(10, LABEL_WIDTH)
        self.unknown_class = nn.Embedding(1, LABEL_WIDTH)
        self.number = nn.Sequential(
            nn.Linear(1, 512), nn.GELU(), nn.Linear(512, LABEL_WIDTH), Gain(LABEL_WIDTH)
        )
        self.unknown_value = nn.Embedding(1, LABEL_WIDTH)
        self.kind = nn.Embedding(3, WIDTH)

    def _categories(self, labels, observed):
        ranks = []
        for group in labels[:, :observed]:
            classes = torch.unique(group)
            ranks.append((group.unsqueeze(-1) > classes).sum(dim=-1))
        context = self.category(torch.stack(ranks).int())
        query = self.unknown_class(torch.zeros_like(labels[:, observed:], dtype=torch.int))
        return torch.cat((context, query), dim=1)

    @autobatch(batch_dim=1, split_args_names=("labels",))
    def _numbers(self, labels):
        missing = ~torch.isfinite(labels)
        known = self.number(labels.masked_fill(missing, 0.0).unsqueeze(-1))
        empty = self.unknown_value(torch.zeros_like(missing, dtype=torch.long))
        return torch.where(missing.unsqueeze(-1), empty, known)

    def forward(self, labels, observed, length, regression):
        values = F.pad(
            labels[:, :observed].float(), (0, length - observed), value=float("nan")
        ).unsqueeze(-1)
        vectors = self._numbers(values) if regression else self._categories(values, observed)
        task = self.kind(
            torch.full(values.shape, int(regression), device=labels.device, dtype=torch.long)
        )
        return vectors.reshape(labels.shape[0], length, SLOTS, WIDTH) + task


class Response(nn.Module):
    def __init__(self, bottleneck, outputs, *, deep):
        super().__init__()
        self.compress = nn.Sequential(
            nn.Linear(LABEL_WIDTH, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, LABEL_WIDTH),
        )
        self.scale = Gain(LABEL_WIDTH)
        stages = [nn.Linear(LABEL_WIDTH, 4096), nn.GELU()]
        if deep:
            stages += [nn.Linear(4096, 4096), nn.GELU()]
        self.readout = nn.Sequential(*stages, nn.Linear(4096, outputs))
        self.classification = deep

    @autobatch(batch_dim=1, split_args_names=("query",),
               signature_extra=lambda a: a["self"].classification)
    def forward(self, query):
        context = standardize(query).flatten(-2)
        adapted = self.scale(self.compress(context))
        if self.classification:
            # Score margins require the original full-precision readout.
            with torch.autocast(device_type=query.device.type, enabled=False):
                return self.readout(adapted.float())
        return self.readout(adapted)
