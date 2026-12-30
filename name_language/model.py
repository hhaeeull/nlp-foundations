"""Character CNN that turns a surname into one vector, then into a language."""
import torch
from torch import nn


class CharCNN(nn.Module):
    """Embed characters, convolve over n-grams, max-pool over the sequence.

    One group of filters per window size; together they give `word_embedding` values.
    """

    def __init__(self, n_chars, char_embedding, word_embedding, windows):
        super().__init__()
        self.windows = tuple(windows)
        self.embedding = nn.Embedding(n_chars, char_embedding, padding_idx=0)
        self.convs = nn.ModuleList(
            nn.Conv1d(char_embedding, word_embedding // len(self.windows), kernel_size=window)
            for window in self.windows)

    def forward(self, chars):
        longest = max(self.windows)
        if chars.size(1) < longest:  # a name shorter than the filter
            chars = nn.functional.pad(chars, (0, longest - chars.size(1)))
        x = self.embedding(chars).transpose(1, 2)
        return torch.cat([torch.relu(conv(x)).amax(dim=2) for conv in self.convs], dim=1)


class LanguageIdentifier(nn.Module):
    def __init__(self, n_chars, n_languages, windows=(2,), char_embedding=32, word_embedding=512):
        super().__init__()
        self.encoder = CharCNN(n_chars, char_embedding, word_embedding, windows)
        size = word_embedding // len(windows) * len(windows)
        self.output = nn.Linear(size, n_languages)

    def forward(self, chars):
        return self.output(self.encoder(chars))
