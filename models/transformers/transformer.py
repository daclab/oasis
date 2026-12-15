# Copyright (c) 2026 Md Mahfuzul Haque Gazi
# SPDX-License-Identifier: MIT

import torch
import torch.nn.functional as F
from torch import nn


class attention(nn.Module):
    """Multi-head self-attention (from Stream-HLS MultiHeadSelfAttention); optional causal mask."""

    def __init__(self, embed_dim=32, num_heads=4, causal=False):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.causal = causal
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, memory=None):
        batch, seq, embed_dim = x.size()
        source = x if memory is None else memory
        source_seq = source.size(1)
        q = self.query(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(source).view(batch, source_seq, self.num_heads, self.head_dim).transpose(1, 2)
        v = (
            self.value(source)
            .view(batch, source_seq, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.head_dim**0.5
        if self.causal:
            future = torch.ones(seq, seq, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(future, float("-inf"))
        context = torch.matmul(F.softmax(scores, dim=-1), v)
        context = context.transpose(1, 2).contiguous().view(batch, seq, embed_dim)
        return self.out(context)


class transformer_block(nn.Module):
    """Pre-LayerNorm transformer block (GPT-2 layout): attention + feed-forward, residuals.

    The feed-forward uses ReLU, like ffnn, instead of GELU (no math.erf).
    """

    def __init__(self, embed_dim=32, num_heads=4, ff_dim=64, causal=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = attention(embed_dim, num_heads, causal)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff1 = nn.Linear(embed_dim, ff_dim)
        self.ff2 = nn.Linear(ff_dim, embed_dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff2(F.relu(self.ff1(self.norm2(x))))
        return x


class tiny_llm(nn.Module):
    """Decoder-only language model: token + position embeddings, causal transformer blocks,
    final LayerNorm, LM head. forward(token_ids) -> next-token logits for every position."""

    def __init__(
        self, vocab_size=64, max_seq=16, embed_dim=32, num_heads=4, ff_dim=64, num_layers=2
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_seq, embed_dim)
        self.blocks = nn.ModuleList(
            [
                transformer_block(embed_dim, num_heads, ff_dim, causal=True)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, ids):
        seq = ids.size(1)
        x = self.tok_emb(ids) + self.pos_emb.weight[:seq]
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm(x))


class kv_cache_decode(nn.Module):
    """Decode one activation and return packed logits, updated keys and updated values."""

    def __init__(self, embed_dim=8, capacity=4, vocab_size=8):
        super().__init__()
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.scale = embed_dim**-0.5
        self.register_buffer("boundaries", torch.linspace(-1, 1, capacity + 1))

    def forward(self, x, keys, values, position):
        # Map the f32 input in [-1, 1) to one of the cache slots.
        lower = position >= self.boundaries[:-1]
        upper = position < self.boundaries[1:]
        write_slot = (lower & upper).unsqueeze(-1)
        keys = torch.where(write_slot, self.key(x), keys)
        values = torch.where(write_slot, self.value(x), values)
        scores = torch.matmul(self.query(x), keys.transpose(0, 1)) * self.scale
        scores = scores.masked_fill(~lower, float("-inf"))
        context = torch.matmul(F.softmax(scores, dim=-1), values)
        logits = self.lm_head(context)
        return torch.cat((logits.flatten(), keys.flatten(), values.flatten()))


class encoder_block(nn.Module):
    """Bidirectional post-LayerNorm encoder with a GELU feed-forward network."""

    def __init__(self, embed_dim=8, num_heads=2, ff_dim=16):
        super().__init__()
        self.attn = attention(embed_dim, num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff1 = nn.Linear(embed_dim, ff_dim)
        self.ff2 = nn.Linear(ff_dim, embed_dim)

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        return self.norm2(x + self.ff2(F.gelu(self.ff1(x))))


class decoder_block(nn.Module):
    """Post-LayerNorm decoder with causal self-attention and encoder cross-attention."""

    def __init__(self, embed_dim=8, num_heads=2, ff_dim=16):
        super().__init__()
        self.self_attn = attention(embed_dim, num_heads, causal=True)
        self.cross_attn = attention(embed_dim, num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.ff1 = nn.Linear(embed_dim, ff_dim)
        self.ff2 = nn.Linear(ff_dim, embed_dim)

    def forward(self, x, memory):
        x = self.norm1(x + self.self_attn(x))
        x = self.norm2(x + self.cross_attn(x, memory))
        return self.norm3(x + self.ff2(F.gelu(self.ff1(x))))
