
"""Module 3: Persisted ChromaDB + Sentence Transformer retrieval."""

import json
import re
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import DATA_DIR, CHROMA_DIR, OUTPUT_DIR


COLLECTION = "mrna_safety_guidelines"

# Use the locally downloaded model for both indexing and retrieval.
MODEL_NAME = "models/all-mpnet-base-v2"


def load_guidelines(path=DATA_DIR / "mrna_safety_guidelines.txt"):
    """Load the regulatory-style guideline document."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Guideline document not found: {path}"
        )

    text = path.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError("Guideline source is empty.")

    return text


def chunk_text(text, chunk_size=330, overlap=50):
    """Split text into chunks with overlapping words."""

    if chunk_size < 300 or chunk_size > 500:
        raise ValueError("Chunk size must be between 300 and 500.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value.")

    words = re.findall(r"\S+", text)

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))

        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap

    # Merge a short final chunk when possible.
    if len(chunks) > 1 and len(chunks[-1].split()) < 300:

        previous = chunks[-2].split()
        tail = chunks[-1].split()

        merged = previous + tail[overlap:]

        if len(merged) <= 500:
            chunks[-2] = " ".join(merged)
            chunks.pop()

    return chunks


def load_embedding_model():
    """Load the locally downloaded Sentence Transformer model."""

    model_path = Path(MODEL_NAME)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Local embedding model not found: {model_path}\n"
            "Download all-mpnet-base-v2 into the models folder first."
        )

    model = SentenceTransformer(str(model_path))
    model.max_seq_length = 512

    return model


def build_index(force_rebuild=True):
    """Create and persist the ChromaDB vector index."""

    chunks = chunk_text(load_guidelines())

    if not chunks:
        raise ValueError("No guideline chunks were generated.")

    model = load_embedding_model()

    embeddings = model.encode(
        chunks,
        normalize_embeddings=True,
        show_progress_bar=True
    ).tolist()

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    if force_rebuild:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"}
    )

    collection.upsert(
        ids=[f"guideline-{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {
                "source": "mrna_safety_guidelines.txt",
                "chunk": i
            }
            for i in range(len(chunks))
        ]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model": MODEL_NAME,
        "chunks": len(chunks),
        "chunk_size_words": 330,
        "overlap_words": 50
    }

    (OUTPUT_DIR / "rag_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    return len(chunks)


def query_guidelines(question, k=3):
    """Retrieve the top-k semantically relevant guideline chunks."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    started = time.perf_counter()

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    try:
        collection = client.get_collection(COLLECTION)

    except Exception as e:
        raise RuntimeError(
            "RAG index not found. Run: python -m src.rag_index --build"
        ) from e

    if collection.count() == 0:
        raise RuntimeError("RAG collection is empty. Rebuild the index.")

    # IMPORTANT: Load the same local model used during indexing.
    model = load_embedding_model()

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()

    result = collection.query(
        query_embeddings=query_embedding,
        n_results=min(k, collection.count()),
        include=[
            "documents",
            "distances",
            "metadatas"
        ]
    )

    latency = max(time.perf_counter() - started, 1e-9)

    chunks = result["documents"][0]
    distances = result["distances"][0]

    record = {
        "question": question,
        "latency_seconds": latency,
        "results": [
            {
                "text": document,
                "distance": float(distance)
            }
            for document, distance in zip(chunks, distances)
        ]
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log_path = OUTPUT_DIR / "retrieval_log.jsonl"

    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")

    return record


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--build",
        action="store_true"
    )

    parser.add_argument(
        "--query",
        default="What are the storage and handling requirements?"
    )

    args = parser.parse_args()

    if args.build:

        count = build_index()

        print(f"Indexed {count} chunks.")

    else:

        result = query_guidelines(args.query)

        print(json.dumps(result, indent=2))
