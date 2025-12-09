import os, pickle, faiss
from sentence_transformers import SentenceTransformer
import numpy as np

BASE = os.path.dirname(os.path.dirname(__file__))
INDEX = os.path.join(BASE, "models", "faiss.index")
DOCS = os.path.join(BASE, "models", "docs.pkl")
EMB = "all-MiniLM-L6-v2"

class Retriever:
    def __init__(self):
        self.docs = pickle.load(open(DOCS,"rb"))
        self.index = faiss.read_index(INDEX)
        self.embedder = SentenceTransformer(EMB)

    def get(self, query, top_k=3):
        q = self.embedder.encode([query], normalize_embeddings=True)
        D,I = self.index.search(np.array(q).astype("float32"), top_k)
        return [self.docs[i] for i in I[0]]
