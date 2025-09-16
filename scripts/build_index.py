import os, json, re, pickle, numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
ART_DIR = Path("artifacts"); ART_DIR.mkdir(exist_ok=True)
INDEX_PATH = ART_DIR / "faq_index.npz"
META_PATH  = ART_DIR / "faq_meta.pkl"

# --- simple chunking: split on headers/blank lines, keep 300-600 chars ---
def read_and_chunk(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    # split on blank lines or markdown headers
    raw_chunks = re.split(r"(?:\n\s*\n|^# .*$)", text, flags=re.MULTILINE)
    chunks = []
    for ch in raw_chunks:
        ch = ch.strip()
        if len(ch) < 30:
            continue
        # sub-chunk long sections to ~500 chars
        while len(ch) > 650:
            split_at = ch.rfind(". ", 0, 600)
            split_at = split_at if split_at > 200 else 600
            chunks.append(ch[:split_at].strip())
            ch = ch[split_at:].strip()
        if ch:
            chunks.append(ch)
    return [{"text": c, "source": path.name} for c in chunks]

def load_docs():
    docs = []
    for fn in DATA_DIR.iterdir():
        if fn.suffix.lower() in {".md", ".txt"}:
            docs.extend(read_and_chunk(fn))
        elif fn.suffix.lower() == ".jsonl":
            with open(fn, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        txt = obj.get("text") or obj.get("content") or line
                    except Exception:
                        txt = line
                    if len(txt) >= 30:
                        docs.append({"text": txt, "source": fn.name})
    return docs

def main():
    docs = load_docs()
    if not docs:
        raise SystemExit("No docs found in ./data. Add .md/.txt/.jsonl files first.")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [d["text"] for d in docs]
    emb = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    np.savez_compressed(INDEX_PATH, emb=emb.astype(np.float32))
    with open(META_PATH, "wb") as f:
        pickle.dump(docs, f)
    print(f"✅ Indexed {len(docs)} chunks → {INDEX_PATH.name}, {META_PATH.name}")

if __name__ == "__main__":
    main()
