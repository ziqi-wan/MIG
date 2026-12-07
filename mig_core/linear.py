from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MIGLinear(nn.Module):
    """Linear with trainable selected output rows and frozen remaining rows."""

    def __init__(self, base: nn.Linear, selected_rows: list[int]):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f'base must be nn.Linear, got {type(base)}')
        rows = sorted(set(int(x) for x in selected_rows))
        if not rows:
            raise ValueError('selected_rows cannot be empty')
        if rows[0] < 0 or rows[-1] >= base.out_features:
            raise ValueError(f'selected row out of range for out_features={base.out_features}')

        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.target_pos = rows
        target = set(rows)
        self.frozen_pos = [i for i in range(self.out_features) if i not in target]
        bias = base.bias is not None

        self.active = nn.Linear(self.in_features, len(self.target_pos), bias=bias)
        self.frozen = nn.Linear(self.in_features, len(self.frozen_pos), bias=bias)
        with torch.no_grad():
            self.active.weight.copy_(base.weight[self.target_pos])
            self.frozen.weight.copy_(base.weight[self.frozen_pos])
            if bias:
                self.active.bias.copy_(base.bias[self.target_pos])
                self.frozen.bias.copy_(base.bias[self.frozen_pos])
        for p in self.frozen.parameters():
            p.requires_grad = False
        self.register_buffer('index_map', self._build_index_map(self.out_features, [self.target_pos, self.frozen_pos]))
        self.to(device=base.weight.device, dtype=base.weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == self.active.weight.dtype:
            active = self.active(x)
        else:
            active = F.linear(x.to(self.active.weight.dtype), self.active.weight, self.active.bias).to(x.dtype)
        # Later frozen rows still carry gradients back to active rows in earlier
        # decoder layers. Only inference may detach this branch safely.
        if torch.is_grad_enabled() and x.requires_grad:
            frozen = self.frozen(x)
        else:
            with torch.no_grad():
                frozen = self.frozen(x)
        combined = torch.cat([active, frozen], dim=-1)
        return combined.index_select(dim=-1, index=self.index_map.to(combined.device))

    @staticmethod
    def _build_index_map(out_features: int, groups: list[list[int]]) -> torch.Tensor:
        flat = [idx for group in groups for idx in group]
        if sorted(flat) != list(range(out_features)):
            raise ValueError('groups must partition all output rows')
        inverse = [0] * out_features
        for new_idx, old_idx in enumerate(flat):
            inverse[old_idx] = new_idx
        return torch.tensor(inverse, dtype=torch.long)


def merge_linear(layer: MIGLinear) -> nn.Linear:
    """Restore the active and frozen weights to their original row positions."""
    weight = layer.active.weight
    merged = nn.Linear(layer.in_features, layer.out_features, bias=layer.active.bias is not None,
                       device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        for rows, branch in ((layer.target_pos, layer.active), (layer.frozen_pos, layer.frozen)):
            merged.weight[rows] = branch.weight
            if merged.bias is not None:
                merged.bias[rows] = branch.bias
    return merged
