from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import truncate_embeddings


APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")

DATA_FILE = APP_DIR / "healthcaredata.json"
CHROMA_DIR = APP_DIR / "mediassist_db"
COLLECTION_NAME = "mediassist_1"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "5"))


def load_documents() -> list[dict[str, str]]:
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Healthcare data file was not found: {DATA_FILE}")

    payload: Any = json.loads(DATA_FILE.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("The JSON root must be an object containing a 'documents' array.")

    records = payload.get("documents")
    if not isinstance(records, list) or not records:
        raise ValueError("The JSON must contain a non-empty 'documents' array.")

    documents: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Document record {index} must be an object.")

        document_id = record.get("id")
        text = record.get("text")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"Document record {index} must have a non-empty string ID.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Document record {index} must have non-empty text.")
        if document_id in seen_ids:
            raise ValueError(f"Duplicate document ID: {document_id}")

        seen_ids.add(document_id)
        documents.append({"id": document_id, "text": text.strip()})

    return documents


def main() -> None:
    if EMBEDDING_DIMENSION < 1:
        raise ValueError("EMBEDDING_DIMENSION must be greater than zero.")

    documents = load_documents()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection_names = {item.name for item in client.list_collections()}
    if COLLECTION_NAME in collection_names:
        collection = client.get_collection(name=COLLECTION_NAME)
    else:
        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    if (collection.metadata or {}).get("hnsw:space") != "cosine":
        raise ValueError(
            f"Chroma collection '{COLLECTION_NAME}' must use cosine distance."
        )
    if collection.count():
        existing_embeddings = collection.get(
            limit=1,
            include=["embeddings"],
        )["embeddings"]
        existing_dimension = len(existing_embeddings[0])
        if existing_dimension != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Chroma collection '{COLLECTION_NAME}' uses "
                f"{existing_dimension}-dimensional vectors, but "
                f"EMBEDDING_DIMENSION is {EMBEDDING_DIMENSION}. Delete and recreate "
                "the collection before ingesting with a different dimension."
            )

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    model_dimension = model.get_embedding_dimension()
    if EMBEDDING_DIMENSION > model_dimension:
        raise ValueError(
            f"EMBEDDING_DIMENSION ({EMBEDDING_DIMENSION}) cannot exceed the model's "
            f"output dimension ({model_dimension})."
        )
    embeddings = model.encode(
        [document["text"] for document in documents],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = truncate_embeddings(
        embeddings,
        truncate_dim=EMBEDDING_DIMENSION,
    )
    ids = [document["id"] for document in documents]
    collection.upsert(
        ids=ids,
        documents=[document["text"] for document in documents],
        embeddings=embeddings.tolist(),
        metadatas=[
            {
                "source_file": DATA_FILE.name,
                "embedding_model": EMBEDDING_MODEL_NAME,
            }
            for _ in documents
        ],
    )

    print(
        f"Ingestion complete: {collection.count()} documents stored in "
        f"'{COLLECTION_NAME}' at {CHROMA_DIR}."
    )


if __name__ == "__main__":
    main()
