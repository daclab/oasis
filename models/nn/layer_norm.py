# Copyright (c) 2026 Md Mahfuzul Haque Gazi
# SPDX-License-Identifier: MIT

import torch


class layer_norm(torch.nn.Module):
    """Normalize the last dimension with learned per-feature scale and bias."""

    def __init__(self, features):
        super().__init__()
        self.norm = torch.nn.LayerNorm(features)
        with torch.no_grad():
            self.norm.weight.copy_(torch.linspace(0.25, 1.75, features))
            self.norm.bias.copy_(torch.linspace(-0.2, 0.3, features))

    def forward(self, x):
        return self.norm(x)
