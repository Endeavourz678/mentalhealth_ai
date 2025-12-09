import os, pandas as pd, pickle, faiss
from sentence_transformers import SentenceTransformer

BASE = os.path.dirname(os.path.dirname(__file__))
QA_PATH = os.path.join(BASE, "data", "dataset_qa.csv")
EMB_MODEL = "all-MiniLM-L6-v2"

INDEX_PATH = os.path.join(BASE, "models", "faiss.index")
DOCS_PATH = os.path.join(BASE, "models", "docs.pkl")

def build_index():
    os.makedirs(os.path.join(BASE, "models"), exist_ok=True)

    df = pd.read_csv(QA_PATH, header=None, names=["id","q","a"])
    docs = [f"Q: {row.q}\nA: {row.a}" for _, row in df.iterrows()]

    model = SentenceTransformer(EMB_MODEL)
    emb = model.encode(docs, convert_to_numpy=True, normalize_embeddings=True)

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb.astype("float32"))
    faiss.write_index(index, INDEX_PATH)

    with open(DOCS_PATH, "wb") as f:
        pickle.dump(docs, f)

    print("RAG Index built successfully.")

if __name__ == "__main__":
    build_index()
