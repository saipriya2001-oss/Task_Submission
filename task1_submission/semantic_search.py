
import argparse, os, sys, json
from pathlib import Path

def load_documents(docs_path):
    docs = []
    for p in Path(docs_path).rglob("*"):
        if p.is_file() and p.suffix.lower() in {".txt", ".md", ".json"}:
            try:
                text = p.read_text(encoding="utf-8")
                docs.append({"path": str(p), "text": text})
            except:
                pass
    return docs

def chunk_text(text, max_tokens=350):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    for para in paragraphs:
        if len(para) <= max_tokens:
            chunks.append(para)
        else:
            parts = para.split(". ")
            cur, cur_len = [], 0
            for part in parts:
                if cur_len + len(part) > max_tokens:
                    chunks.append(". ".join(cur))
                    cur = [part]
                    cur_len = len(part)
                else:
                    cur.append(part)
                    cur_len += len(part)
            if cur:
                chunks.append(". ".join(cur))
    return [c for c in chunks if len(c) > 20]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--docs", default="./docs")
    args = ap.parse_args()

    docs = load_documents(args.docs)
    if not docs:
        print(json.dumps({"error": "No documents found"}))
        return
    
    corpus, meta = [], []
    for d in docs:
        chunks = chunk_text(d["text"])
        for i, c in enumerate(chunks):
            corpus.append(c)
            meta.append({"source": d["path"], "chunk_id": i})

    # TF-IDF (guaranteed to work on Colab)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vect = TfidfVectorizer(max_features=30000)
    X = vect.fit_transform(corpus)
    qv = vect.transform([args.query])

    sims = cosine_similarity(qv, X)[0]
    idxs = sims.argsort()[::-1][:args.k]

    results = []
    for i in idxs:
        results.append({
            "score": float(sims[i]),
            "text": corpus[i],
            "source": meta[i]["source"],
            "chunk_id": meta[i]["chunk_id"]
        })

    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
