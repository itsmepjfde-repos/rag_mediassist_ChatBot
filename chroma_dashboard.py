from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
BATCH_SIZE = 500
NORMALIZED_VECTOR_TOLERANCE = 1e-3

st.set_page_config(
    page_title="MediAssist Chroma Dashboard",
    page_icon=":bar_chart:",
    layout="wide",
)


def discover_database_paths() -> list[Path]:
    candidates = [APP_DIR]
    candidates.extend(path for path in APP_DIR.iterdir() if path.is_dir())
    return sorted(
        {
            path.resolve()
            for path in candidates
            if (path / "chroma.sqlite3").is_file()
        },
        key=lambda path: str(path).casefold(),
    )


def directory_size(path: Path) -> int:
    return sum(
        file.stat().st_size
        for file in path.rglob("*")
        if file.is_file()
    )


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TB"


def sample_collection_details(
    collection: chromadb.Collection,
) -> tuple[int | None, str]:
    sample = collection.get(limit=1, include=["embeddings", "metadatas"])
    embeddings = sample["embeddings"]
    dimension = (
        int(embeddings.shape[1])
        if embeddings is not None and len(embeddings) > 0
        else None
    )
    metadatas = sample["metadatas"] or []
    model_name = "Not recorded"
    if metadatas and metadatas[0]:
        model_name = str(metadatas[0].get("embedding_model", model_name))
    return dimension, model_name


@st.cache_data(ttl=60, show_spinner=False)
def load_database_inventory(store_path: str) -> dict[str, Any]:
    path = Path(store_path)
    client = chromadb.PersistentClient(path=store_path)
    collections = sorted(client.list_collections(), key=lambda item: item.name)
    rows = []
    total_records = 0

    for collection in collections:
        record_count = collection.count()
        dimension, model_name = sample_collection_details(collection)
        collection_metadata = collection.metadata or {}
        configuration = collection.configuration or {}
        hnsw_configuration = configuration.get("hnsw") or {}
        rows.append(
            {
                "Collection": collection.name,
                "Collection ID": str(collection.id),
                "Embeddings": record_count,
                "Dimensions": dimension,
                "Embedding model": model_name,
                "Distance metric": collection_metadata.get(
                    "hnsw:space",
                    hnsw_configuration.get("space", "Not recorded"),
                ),
            }
        )
        total_records += record_count

    return {
        "tenant": client.tenant,
        "database": client.database,
        "collection_rows": rows,
        "collection_names": [collection.name for collection in collections],
        "total_records": total_records,
        "store_size": directory_size(path),
    }


@st.cache_data(ttl=60, show_spinner=False)
def calculate_collection_stats(
    store_path: str,
    collection_name: str,
) -> dict[str, Any]:
    client = chromadb.PersistentClient(path=store_path)
    collection = client.get_collection(name=collection_name)
    record_count = collection.count()

    dimensions: set[int] = set()
    metadata_fields: Counter[str] = Counter()
    embedding_models: Counter[str] = Counter()
    missing_documents = 0
    missing_metadata = 0
    missing_embeddings = 0
    non_finite_vectors = 0
    zero_vectors = 0
    non_unit_vectors = 0

    vector_count = 0
    norm_sum = 0.0
    norm_squared_sum = 0.0
    norm_min = math.inf
    norm_max = -math.inf
    component_count = 0
    component_sum = 0.0
    component_squared_sum = 0.0
    component_min = math.inf
    component_max = -math.inf

    for offset in range(0, record_count, BATCH_SIZE):
        batch_size = min(BATCH_SIZE, record_count - offset)
        batch = collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas", "embeddings"],
        )
        ids = batch["ids"]
        documents = batch["documents"] or []
        metadatas = batch["metadatas"] or []
        embeddings = batch["embeddings"]

        for index in range(len(ids)):
            document = documents[index] if index < len(documents) else None
            if document is None or not str(document).strip():
                missing_documents += 1

            metadata = metadatas[index] if index < len(metadatas) else None
            if not metadata:
                missing_metadata += 1
                continue
            metadata_fields.update(metadata.keys())
            model_name = metadata.get("embedding_model")
            if model_name:
                embedding_models[str(model_name)] += 1

        if embeddings is None:
            missing_embeddings += len(ids)
            continue

        vectors = np.asarray(embeddings, dtype=np.float64)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2:
            missing_embeddings += len(ids)
            continue

        dimensions.add(int(vectors.shape[1]))
        missing_embeddings += max(0, len(ids) - vectors.shape[0])

        finite_components = vectors[np.isfinite(vectors)]
        if finite_components.size:
            component_count += int(finite_components.size)
            component_sum += float(finite_components.sum())
            component_squared_sum += float(np.square(finite_components).sum())
            component_min = min(component_min, float(finite_components.min()))
            component_max = max(component_max, float(finite_components.max()))

        finite_rows = np.isfinite(vectors).all(axis=1)
        non_finite_vectors += int((~finite_rows).sum())
        valid_vectors = vectors[finite_rows]
        if not valid_vectors.size:
            continue

        norms = np.linalg.norm(valid_vectors, axis=1)
        vector_count += int(norms.size)
        norm_sum += float(norms.sum())
        norm_squared_sum += float(np.square(norms).sum())
        norm_min = min(norm_min, float(norms.min()))
        norm_max = max(norm_max, float(norms.max()))
        zero_vectors += int((norms <= 1e-12).sum())
        non_unit_vectors += int(
            (np.abs(norms - 1.0) > NORMALIZED_VECTOR_TOLERANCE).sum()
        )

    norm_mean = norm_sum / vector_count if vector_count else None
    norm_variance = (
        max(norm_squared_sum / vector_count - norm_mean**2, 0.0)
        if vector_count and norm_mean is not None
        else None
    )
    component_mean = component_sum / component_count if component_count else None
    component_variance = (
        max(component_squared_sum / component_count - component_mean**2, 0.0)
        if component_count and component_mean is not None
        else None
    )

    return {
        "record_count": record_count,
        "vector_count": vector_count,
        "dimensions": sorted(dimensions),
        "missing_documents": missing_documents,
        "missing_metadata": missing_metadata,
        "missing_embeddings": missing_embeddings,
        "non_finite_vectors": non_finite_vectors,
        "zero_vectors": zero_vectors,
        "non_unit_vectors": non_unit_vectors,
        "norm_min": norm_min if vector_count else None,
        "norm_mean": norm_mean,
        "norm_std": math.sqrt(norm_variance) if norm_variance is not None else None,
        "norm_max": norm_max if vector_count else None,
        "component_count": component_count,
        "component_min": component_min if component_count else None,
        "component_mean": component_mean,
        "component_std": (
            math.sqrt(component_variance) if component_variance is not None else None
        ),
        "component_max": component_max if component_count else None,
        "metadata_fields": dict(sorted(metadata_fields.items())),
        "embedding_models": dict(sorted(embedding_models.items())),
    }


def show_metrics(labels: list[str], values: list[Any]) -> None:
    for column, label, value in zip(st.columns(len(labels)), labels, values):
        with column:
            st.metric(label, value if value is not None else "N/A")


st.title("MediAssist ChromaDB Dashboard")
st.caption(
    "Read-only inventory and embedding statistics for local Chroma persistent stores."
)

if st.sidebar.button("Refresh dashboard"):
    st.cache_data.clear()
    st.rerun()

database_paths = discover_database_paths()
if not database_paths:
    st.error(
        f"No Chroma databases were found in {APP_DIR}. "
        "A database folder must contain `chroma.sqlite3`."
    )
    st.stop()

path_by_label = {f"{path.name} — {path}": path for path in database_paths}
selected_label = st.sidebar.selectbox(
    "Persistent database",
    list(path_by_label),
)
selected_path = path_by_label[selected_label]

st.subheader("Local database stores")
store_rows = []
for path in database_paths:
    try:
        inventory = load_database_inventory(str(path))
    except (OSError, RuntimeError, ValueError) as error:
        store_rows.append(
            {
                "Store": path.name,
                "Path": str(path),
                "Status": f"Could not read: {error}",
                "Collections": None,
                "Embeddings": None,
                "Size": None,
            }
        )
        continue

    store_rows.append(
        {
            "Store": path.name,
            "Path": str(path),
            "Status": "Available",
            "Collections": len(inventory["collection_names"]),
            "Embeddings": inventory["total_records"],
            "Size": format_bytes(inventory["store_size"]),
        }
    )
st.dataframe(store_rows, hide_index=True, width="stretch")

try:
    inventory = load_database_inventory(str(selected_path))
except (OSError, RuntimeError, ValueError) as error:
    st.error(f"Could not read the selected Chroma database: {error}")
    st.stop()

st.subheader(f"Database details: {selected_path.name}")
show_metrics(
    ["Persistent path", "Tenant", "Logical database", "Store size"],
    [
        str(selected_path),
        inventory["tenant"],
        inventory["database"],
        format_bytes(inventory["store_size"]),
    ],
)
show_metrics(
    ["Collections", "Total embeddings"],
    [len(inventory["collection_names"]), inventory["total_records"]],
)
st.caption(
    "Local Chroma `PersistentClient` stores are discovered from folders directly "
    "inside this dashboard's directory. Each store exposes its active tenant and "
    "logical database."
)

st.subheader("Collections")
if not inventory["collection_rows"]:
    st.info("No collections were found in this persistent store.")
    st.stop()

st.dataframe(
    inventory["collection_rows"],
    hide_index=True,
    width="stretch",
)

selected_collection_name = st.selectbox(
    "Inspect collection",
    inventory["collection_names"],
)
client = chromadb.PersistentClient(path=str(selected_path))
collection = client.get_collection(name=selected_collection_name)
collection_metadata = collection.metadata or {}
configuration = collection.configuration or {}

st.subheader(f"Collection details: {selected_collection_name}")
show_metrics(
    ["Collection ID", "Embedding records", "Distance metric"],
    [
        str(collection.id),
        collection.count(),
        collection_metadata.get(
            "hnsw:space",
            (configuration.get("hnsw") or {}).get("space", "Not recorded"),
        ),
    ],
)

metadata_column, configuration_column = st.columns(2)
with metadata_column:
    st.markdown("#### Collection metadata")
    st.json(collection_metadata)
with configuration_column:
    st.markdown("#### Collection configuration")
    st.json(configuration)

if collection.count():
    with st.spinner("Scanning embeddings in batches for statistics..."):
        try:
            stats = calculate_collection_stats(
                str(selected_path),
                selected_collection_name,
            )
        except (OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not calculate collection statistics: {error}")
            st.stop()

    st.subheader("Embedding statistics")
    show_metrics(
        ["Records", "Vectors scanned", "Vector dimensions", "Missing embeddings"],
        [
            stats["record_count"],
            stats["vector_count"],
            ", ".join(str(value) for value in stats["dimensions"]) or "N/A",
            stats["missing_embeddings"],
        ],
    )
    show_metrics(
        ["Missing documents", "Records without metadata", "Non-finite vectors"],
        [
            stats["missing_documents"],
            stats["missing_metadata"],
            stats["non_finite_vectors"],
        ],
    )

    with st.expander("Vector norm distribution"):
        show_metrics(
            ["Minimum norm", "Mean norm", "Norm standard deviation", "Maximum norm"],
            [
                stats["norm_min"],
                stats["norm_mean"],
                stats["norm_std"],
                stats["norm_max"],
            ],
        )
        show_metrics(
            ["Zero-norm vectors", "Non-unit vectors"],
            [stats["zero_vectors"], stats["non_unit_vectors"]],
        )

    with st.expander("Embedding component distribution"):
        show_metrics(
            ["Minimum value", "Mean value", "Value standard deviation", "Maximum value"],
            [
                stats["component_min"],
                stats["component_mean"],
                stats["component_std"],
                stats["component_max"],
            ],
        )

    st.markdown("#### Metadata attributes")
    st.json(stats["metadata_fields"])
    st.markdown("#### Embedding model tags")
    st.json(stats["embedding_models"])
    st.caption(
        "Statistics scan the selected collection in batches. Unit vectors are "
        f"defined as norms within ±{NORMALIZED_VECTOR_TOLERANCE:g} of 1."
    )
else:
    st.info("This collection is empty.")

st.subheader("Browse records")
page_size = st.selectbox("Records per page", [10, 25, 50, 100], index=1)
page_count = max(1, math.ceil(collection.count() / page_size))
page_number = st.number_input(
    "Page",
    min_value=1,
    max_value=page_count,
    value=1,
    step=1,
)
offset = (int(page_number) - 1) * page_size
page = collection.get(
    limit=page_size,
    offset=offset,
    include=["documents", "metadatas"],
)
search_text = st.text_input("Filter records on this page")
record_rows = []
for index, record_id in enumerate(page["ids"]):
    document = (page["documents"] or [None] * len(page["ids"]))[index]
    metadata = (page["metadatas"] or [None] * len(page["ids"]))[index] or {}
    row = {
        "ID": record_id,
        "Document": document or "",
        "Metadata": json.dumps(metadata, ensure_ascii=False),
    }
    if search_text and search_text.casefold() not in json.dumps(
        row,
        ensure_ascii=False,
    ).casefold():
        continue
    record_rows.append(row)

st.dataframe(record_rows, hide_index=True, width="stretch")
if page["ids"]:
    selected_record_id = st.selectbox(
        "Inspect stored vector",
        page["ids"],
    )
    if st.button("Load vector details"):
        vector_data = collection.get(
            ids=[selected_record_id],
            include=["embeddings"],
        )
        vectors = vector_data["embeddings"]
        if vectors is None or len(vectors) == 0:
            st.warning("No embedding vector is stored for this record.")
        else:
            vector = np.asarray(vectors[0], dtype=np.float64)
            st.metric("Vector dimensions", len(vector))
            st.caption(
                "The full stored vector is shown below; values are rounded to six "
                "decimal places."
            )
            st.json(np.round(vector, 6).tolist())
