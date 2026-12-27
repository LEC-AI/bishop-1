"""A shared feature stream with independent projection banks for target tokens."""

import torch
from torch import nn
from torch.nn import functional as F

from .batching import autobatch
from .routing import AttentionRoute, LABEL_WIDTH, SLOTS, WIDTH, standardize

GATE_SIZE = 684


class SlotProjection(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.parts = nn.ModuleList(nn.Linear(inputs, outputs) for _ in range(SLOTS))

    def forward(self, tokens):
        kernels = torch.stack([unit.weight for unit in self.parts]).transpose(1, 2)
        offsets = torch.stack([unit.bias for unit in self.parts])
        return torch.baddbmm(offsets[:, None], tokens, kernels)


class GatedExpansion(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.control = projection(WIDTH, GATE_SIZE)
        self.expand = projection(WIDTH, GATE_SIZE)
        self.reduce = projection(GATE_SIZE, WIDTH)

    # Column activations are [batch, rows, pairs, width]. Target activations
    # are [slots, batch * rows, width]. Axis 1 preserves all target banks.
    @autobatch(
        batch_dim=1, split_args_names=("values",),
        signature_extra=lambda a: (type(a["self"].control), WIDTH, GATE_SIZE),
    )
    def forward(self, values):
        gated = F.silu(self.control(values)) * self.expand(values)
        return self.reduce(standardize(gated).to(gated.dtype))


def _skip(previous, update):
    scaled = standardize(update)
    return scaled.add_(previous.to(dtype=scaled.dtype))


class TableBlock(nn.Module):
    """Four residual stages. Only the first reads context from other rows."""

    def __init__(self):
        super().__init__()
        self.column_history = AttentionRoute(history=True)
        self.target_history = AttentionRoute(LABEL_WIDTH, history=True)
        self.target_mix = AttentionRoute()
        self.column_gate = GatedExpansion(nn.Linear)
        self.target_gate = GatedExpansion(SlotProjection)
        self.column_mix = AttentionRoute(across_columns=True)
        self.target_read = AttentionRoute(across_columns=True, joint_output=True)

    def _read_train_rows(self, table, cutoff):
        batch, length = table.shape[:2]
        columns = table[:, :, :-SLOTS].transpose(1, 2)
        targets = table[:, :, -SLOTS:].flatten(-2).unsqueeze(1)
        observed = self.column_history(columns, columns[:, :, :cutoff])
        learned = self.target_history(targets, targets[:, :, :cutoff])
        learned = learned.squeeze(1).reshape(batch, length, SLOTS, WIDTH)
        update = torch.cat((observed, learned.transpose(1, 2).contiguous()), dim=1)
        return update.transpose(1, 2)

    def _transform_tokens(self, table):
        fields = self.column_gate(table[..., :-SLOTS, :])
        tokens = table[..., -SLOTS:, :]
        bank = tokens.reshape(-1, SLOTS, WIDTH).transpose(0, 1)
        labels = self.target_gate(bank).transpose(0, 1).reshape_as(tokens)
        return torch.cat((fields, labels), dim=-2)

    def _mix_pairs(self, table):
        fields, labels = table[:, :, :-SLOTS], table[:, :, -SLOTS:]
        # Target queries read unchanged features so they cannot recover their own values.
        columns = self.column_mix(fields, torch.cat((fields, labels), dim=2))
        targets = self.target_read(labels, fields)
        return torch.cat((columns, targets), dim=2)

    def forward(self, table, cutoff):
        state = _skip(table, self._read_train_rows(standardize(table), cutoff))
        labels = state[..., -SLOTS:, :]
        normalized = standardize(labels)
        mixed = _skip(labels, self.target_mix(normalized, normalized))
        state = torch.cat((state[..., :-SLOTS, :], mixed), dim=-2)
        state = _skip(state, self._transform_tokens(standardize(state)))
        return _skip(state, self._mix_pairs(standardize(state)))
