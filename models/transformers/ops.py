# Copyright (c) 2026 Md Mahfuzul Haque Gazi
# SPDX-License-Identifier: MIT

import torch
from torch import nn


class embedding_lookup(nn.Module):
    """Gather a learned vector for each input token ID."""

    def __init__(self, vocab_size=16, embed_dim=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

    def forward(self, ids):
        return self.embedding(ids)


class padding_softmax(nn.Module):
    """Apply a runtime key padding mask before softmax along the key axis."""

    def forward(self, scores, padding):
        # The first key is always valid, like BERT's CLS token. The seeded f32
        # mask input supplies both valid and masked entries through its sign.
        masked = scores[..., 1:].masked_fill(padding < 0, float("-inf"))
        return torch.cat((scores[..., :1], masked), dim=-1).softmax(dim=-1)
