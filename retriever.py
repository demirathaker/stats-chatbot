from pathlib import Path
import numpy as np, pickle
from sentence_transformers import SentenceTransformer

ART_DIR = Path("artifacts")
INDEX_PATH = ART_DIR / "faq_index.npz"
META_PATH  = ART_DIR / "faq_meta.pkl"

class Retriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        # load metadata and embeddings built by scripts/build_index.py
        with open(META_PATH, "rb") as f:
            self.meta = pickle.load(f)
        self.emb = np.load(INDEX_PATH)["emb"]  # (N, d), normalized

    def retrieve(self, query: str, k: int = 3):
        q = self.model.encode([query], normalize_embeddings=True)[0]  # (d,)
        scores = self.emb @ q  # cosine similarity (normalized vectors)
        idx = np.argpartition(scores, -k)[-k:]
        idx = idx[np.argsort(scores[idx])[::-1]]
        return [
            {
                "text": self.meta[int(i)]["text"],
                "source": self.meta[int(i)]["source"],
                "score": float(scores[int(i)])
            }
            for i in idx
        ]
