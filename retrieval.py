
import re
import time
import numpy as np

from pathlib import Path
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

class RetrievalEngine:

    def __init__(self):

        self.corpus = load_dataset(
            "BeIR/scifact",
            "corpus",
            split="corpus"
        ).to_pandas()

        self.documents = (
            self.corpus["title"].fillna("") + " " +
            self.corpus["text"].fillna("")
        ).tolist()

        self.bm25 = BM25Okapi([
            tokenize(doc) for doc in self.documents
        ])

        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        path = Path(__file__).parent / "doc_embeddings.npy"

        if path.exists():
            self.embeddings = np.load(path)
        else:
            self.embeddings = self.model.encode(
                self.documents,
                batch_size=64,
                show_progress_bar=True,
                normalize_embeddings=True
            )
            np.save(path, self.embeddings)

        assert self.embeddings.shape == (
            len(self.documents), 384
        )

    def adaptive_weight(self, query):

        idfs = [
            max(0, self.bm25.idf[t])
            for t in tokenize(query)
            if t in self.bm25.idf
        ]

        if not idfs:
            return 0.5

        return float(
            0.3 + 0.4 * np.clip(
                np.mean(idfs) /
                np.log(len(self.documents)),
                0, 1
            )
        )

    def search(self, query, method, top_k):

        if not query.strip():
            return "Please enter a search query."

        start = time.perf_counter()
        weight = 0.5

        if method != "Dense Retrieval":
            sparse = np.argsort(
                self.bm25.get_scores(tokenize(query))
            )[-100:][::-1]

        if method != "BM25":
            vector = self.model.encode(
                query,
                normalize_embeddings=True
            )

            dense = np.argsort(
                self.embeddings @ vector
            )[-100:][::-1]

        if method == "BM25":
            ranked = sparse
            weight = 1.0

        elif method == "Dense Retrieval":
            ranked = dense
            weight = 0.0

        else:
            if method == "Adaptive Hybrid":
                weight = self.adaptive_weight(query)

            scores = {}

            for rank, idx in enumerate(sparse, 1):
                scores[idx] = scores.get(idx, 0) + (
                    weight / (60 + rank)
                )

            for rank, idx in enumerate(dense, 1):
                scores[idx] = scores.get(idx, 0) + (
                    (1 - weight) / (60 + rank)
                )

            ranked = sorted(
                scores,
                key=scores.get,
                reverse=True
            )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        output = "## Search Results\n\n"
        output += f"**Method:** {method}\n\n"
        output += f"**Retrieval time:** {elapsed:.2f} ms\n\n"
        output += f"**BM25 weight:** {weight:.3f}\n\n"
        output += f"**Dense weight:** {1-weight:.3f}\n\n"

        for rank, idx in enumerate(
            ranked[:int(top_k)], 1
        ):
            row = self.corpus.iloc[int(idx)]

            output += f"### {rank}. {row['title']}\n\n"
            output += f"**Document ID:** {row['_id']}\n\n"
            output += str(row["text"]) + "\n\n---\n\n"

        return output
