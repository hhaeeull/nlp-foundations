"""Three ways to rank documents. `search` returns positions, best result first."""
import re
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from nltk.stem import SnowballStemmer
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
STEMMER = SnowballStemmer("english")


def tokenize(text):
    """Shared by TF-IDF and BM25, so that only the scoring differs."""
    return [STEMMER.stem(t) for t in re.findall(r"\w+", text.lower()) if t not in ENGLISH_STOP_WORDS]


def top_k(scores, k):
    """Column indices of the k highest scores in each row, in descending order."""
    best = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1, kind="stable")
    return np.take_along_axis(best, order, axis=1).tolist()


class Retriever:
    def fit(self, documents):
        raise NotImplementedError

    def scores(self, queries):
        raise NotImplementedError

    def search(self, queries, k=5, batch_size=64):
        results = []
        for i in range(0, len(queries), batch_size):
            results += top_k(self.scores(queries[i:i + batch_size]), k)
        return results


class TfIdf(Retriever):
    """Cosine similarity between TF-IDF vectors."""

    def fit(self, documents):
        self.vectorizer = TfidfVectorizer(analyzer=tokenize)
        self.documents = self.vectorizer.fit_transform(documents).T.tocsr()
        return self

    def scores(self, queries):
        return (self.vectorizer.transform(queries) @ self.documents).toarray()


class BM25(Retriever):
    """Okapi BM25 with the weights precomputed in a sparse matrix."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, documents):
        self.vectorizer = CountVectorizer(analyzer=tokenize)
        counts = self.vectorizer.fit_transform(documents).tocoo()
        lengths = np.bincount(counts.row, weights=counts.data, minlength=len(documents))
        document_frequency = np.bincount(counts.col, minlength=counts.shape[1])
        idf = np.log(1 + (len(documents) - document_frequency + 0.5) / (document_frequency + 0.5))
        norm = self.k1 * (1 - self.b + self.b * lengths / lengths.mean())
        weights = idf[counts.col] * counts.data * (self.k1 + 1) / (counts.data + norm[counts.row])
        self.documents = sparse.csr_matrix((weights, (counts.col, counts.row)),
                                           shape=counts.shape[::-1])
        return self

    def scores(self, queries):
        return (self.vectorizer.transform(queries) @ self.documents).toarray()


class SentenceEmbedding(Retriever):
    """Cosine similarity between all-MiniLM-L6-v2 sentence vectors (ONNX, runs on CPU)."""

    def __init__(self, model_dir="data/minilm"):
        import onnxruntime
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        archive = model_dir / "onnx.tar.gz"
        if not (model_dir / "onnx" / "model.onnx").exists():
            model_dir.mkdir(parents=True, exist_ok=True)
            if not archive.exists():
                urlretrieve(MODEL_URL, archive)
            with tarfile.open(archive) as tar:
                tar.extractall(model_dir, filter="data")
        self.tokenizer = Tokenizer.from_file(str(model_dir / "onnx" / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        self.session = onnxruntime.InferenceSession(str(model_dir / "onnx" / "model.onnx"),
                                                    providers=["CPUExecutionProvider"])

    def encode(self, texts, batch_size=64):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            encoded = self.tokenizer.encode_batch([texts[i] for i in batch])
            ids = np.array([e.ids for e in encoded], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask,
                                             "token_type_ids": np.zeros_like(ids)})[0]
            mean = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            vectors[batch] = mean / np.linalg.norm(mean, axis=1, keepdims=True)
        return vectors

    def fit(self, documents):
        self.documents = self.encode(documents)
        return self

    def scores(self, queries):
        return self.encode(queries) @ self.documents.T
