"""Average the word vectors of a review, then classify the average with an MLP."""
from torch import nn


class AveragingClassifier(nn.Module):
    def __init__(self, vectors, hidden_sizes=(64, 32), dropout=0.5, freeze=False):
        super().__init__()
        self.embedding = nn.EmbeddingBag.from_pretrained(vectors.clone(), freeze=freeze, mode="mean")
        layers, size = [], vectors.size(1)
        for hidden in hidden_sizes:
            layers += [nn.Linear(size, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout)]
            size = hidden
        self.mlp = nn.Sequential(*layers, nn.Linear(size, 1))

    def forward(self, ids, offsets):
        """Logit of the positive class for each review."""
        return self.mlp(self.embedding(ids, offsets)).squeeze(-1)
