 import json
from pathlib import Path
from typing import List, Dict, Any

import faiss
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_NAME = "all-MiniLM-L6-v2"

app = FastAPI(title="RAG Retrieval API", version="1.0.0")


class QueryRequest(BaseModel):
    query: str
    top_k: int = 3


class QueryResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]


@app.on_event("startup")
def startup_event() -> None:
    global model, chunks, faiss_index

    model = SentenceTransformer(MODEL_NAME)

    with open(DATA_DIR / "chunks_metadata.json", "r", encoding="utf-8") as file:
        chunks = json.load(file)

    embeddings = np.load(DATA_DIR / "embeddings.npy")
    faiss_index = faiss.read_index(str(DATA_DIR / "chunks.faiss"))

    if embeddings.shape[0] != len(chunks):
        raise ValueError("Embeddings count does not match metadata count.")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/search", response_model=QueryResponse)
def search(payload: QueryRequest) -> QueryResponse:
    query_embedding = model.encode(
        [payload.query],
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = faiss_index.search(query_embedding, k=min(payload.top_k, len(chunks)))

    results = []
    for score, index in zip(scores[0], indices[0]):
        if 0 <= int(index) < len(chunks):
            chunk = chunks[int(index)]
            results.append(
                {
                    "score": float(score),
                    "source": chunk.get("source"),
                    "chunk_id": chunk.get("chunk_id"),
                    "text": chunk.get("text"),
                }
            )

    return {"query": payload.query, "results": results}


@app.get("/")
def root() -> Dict[str, str]:
    return {"message": "RAG backend is running"}
