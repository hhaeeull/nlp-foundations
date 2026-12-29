"""Character CNN that turns a surname into one vector, then into a language."""
import torch
from torch import nn


class CharCNN(nn.Module):
    """Embed characters, convolve over n-grams, max-pool over the sequence."""

    def __init__(self, n_chars, char_embedding, word_embedding, window):
        super().__init__()
        self.window = window
        self.embedding = nn.Embedding(n_chars, char_embedding, padding_idx=0)
        self.conv = nn.Conv1d(char_embedding, word_embedding, kernel_size=window)

    def forward(self, chars):
        if chars.size(1) < self.window:  # a name shorter than the filter
            chars = nn.functional.pad(chars, (0, self.window - chars.size(1)))
        x = self.embedding(chars).transpose(1, 2)
        return torch.relu(self.conv(x)).amax(dim=2)


class LanguageIdentifier(nn.Module):
    def __init__(self, n_chars, n_languages, window=2, char_embedding=32, word_embedding=512):
        super().__init__()
        self.encoder = CharCNN(n_chars, char_embedding, word_embedding, window)
        self.output = nn.Linear(word_embedding, n_languages)

    def forward(self, chars):
        return self.output(self.encoder(chars))
