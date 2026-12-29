"""LSTM tagger with two optional extensions: self-attention and POS embeddings."""
import math

import torch
from torch import nn


class SelfAttention(nn.Module):
    """Scaled dot-product attention: softmax(QK^T / sqrt(d))V."""

    def __init__(self, size):
        super().__init__()
        self.query = nn.Linear(size, size)
        self.key = nn.Linear(size, size)
        self.value = nn.Linear(size, size)

    def forward(self, x, mask):
        scores = self.query(x) @ self.key(x).transpose(-2, -1) / math.sqrt(x.size(-1))
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
        return torch.softmax(scores, dim=-1) @ self.value(x)


class Tagger(nn.Module):
    def __init__(self, n_words, n_pos, n_labels, embedding=64, hidden=128,
                 dropout=0.0, use_attention=False, use_pos=False):
        super().__init__()
        self.use_pos = use_pos
        self.word_embedding = nn.Embedding(n_words, embedding, padding_idx=0)
        if use_pos:
            self.pos_embedding = nn.Embedding(n_pos, embedding, padding_idx=0)
        self.lstm = nn.LSTM(embedding * (2 if use_pos else 1), hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.attention = SelfAttention(hidden) if use_attention else None
        self.output = nn.Linear(hidden, n_labels)

    def forward(self, words, pos):
        x = self.word_embedding(words)
        if self.use_pos:
            x = torch.cat([x, self.pos_embedding(pos)], dim=-1)
        x, _ = self.lstm(x)
        x = self.dropout(x)
        if self.attention is not None:
            x = self.attention(x, words != 0)
        return self.output(x)
