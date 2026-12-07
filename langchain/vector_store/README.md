# Vector Stores & Chroma DB — Notes & Practical Guide

This folder covers **Vector Stores**, why embeddings alone are not enough at scale, **Approximate Nearest Neighbor (ANN)** indexing algorithms (**IVF**, **NSW**, and **HNSW**), **Vector Store vs. Vector Database** trade-offs, and hands-on **Chroma DB** operations.

> **Interactive Notebook:** [Open the Vector Store & Chroma Colab Notebook](https://colab.research.google.com/drive/181PwE7ah5sKVZAlRWFHOBQlAymbzt4O6?usp=sharing)

---

## 1. Why Do We Need Vector Stores?

Consider building a **movie recommendation system**:
1. **Keyword / Tag Matching Fails on Meaning:** Matching actors, directors, or release years often recommends movies with completely different storylines.
2. **Embeddings Capture Meaning:** Converting plot summaries into vector embeddings lets us compare semantic similarity mathematically.
3. **Brute-Force Search Doesn't Scale:** Comparing a query embedding against 1,000,000 stored vectors one by one (Exact KNN) requires heavy computation and high latency.

**Vector Stores** solve storage, indexing, metadata filtering, and millisecond semantic retrieval.

---

## 2. Core Features of a Vector Store

| Feature | What It Does |
| :--- | :--- |
| **Storage** | Supports both **in-memory** (fast prototyping) and **on-disk persistence** (`persist_directory`) so vectors survive restarts. |
| **Semantic Search** | Retrieves top-$k$ similar vectors using distance metrics like **Cosine Similarity**, **Euclidean Distance (L2)**, or **Dot Product**. |
| **ANN Indexing** | Uses structures like **IVF** or **HNSW** to skip irrelevant regions of vector space for millisecond search speeds. |
| **Metadata Filtering** | Combines semantic similarity with exact rules (e.g., `filter={"team": "Mumbai Indians"}` or `{"year": {"$gte": 2018}}`). |
| **CRUD Operations** | Supports **Create** (`add_documents`), **Read** (`get`), **Update** (`update_document`), and **Delete** (`delete`) by document ID. |

---

## 3. Vector Store vs. Vector Database vs. Relational Database

* **Relational Databases (PostgreSQL / MySQL):** Can store embeddings as arrays/blobs, but lack specialized vector indexes by default (unless extended with tools like `pgvector`), making similarity search slow at scale.
* **Vector Store (e.g., FAISS):** A lightweight library/data structure focused purely on storing vectors and running fast similarity search in-memory or from local index files.
* **Vector Database (e.g., Chroma, Qdrant, Pinecone, Milvus):** A complete database system built around a vector store—adding full CRUD operations, metadata filtering, persistence, concurrency, backups, and horizontal scaling for production apps.

---

## 4. Approximate Nearest Neighbor (ANN) Indexing Techniques

Exact search (**KNN**) checks 100% of vectors (100% accurate, too slow at scale). **ANN** trades ~1–2% accuracy for **100x–1,000x faster search speeds**:

### A. IVF (Inverted File Index — Clustering)
* Uses **K-Means clustering** to group nearby vectors in space and computes a center vector (**centroid**) for each cluster.
* At query time, the query vector is compared only against the centroids first, and then searches **only the vectors inside the closest cluster(s)** (`nprobe`), skipping the rest of the dataset.

### B. NSW (Navigable Small World) & The Early Stopping Problem
* Connects vectors in a single-layer graph and hops greedily toward neighbors closer to the query.
* **Limitation (Early Stopping):** If none of a node's immediate neighbors are closer to the query than the current node, greedy search gets trapped in a **local minimum** and stops early before reaching the true closest match.

### C. HNSW (Hierarchical Navigable Small World — Default in Chroma)
* Solves NSW's early stopping problem by organizing vectors into **multiple layers** (similar to motorway -> main road -> local street zoom levels):
  * **Top Layers (Sparse, Long-Range Links):** Few nodes connected across long distances allow huge greedy leaps across the vector space without getting stuck in local clusters.
  * **Bottom Layer (Layer 0 — Dense):** Contains 100% of vectors and steps through local neighbors to find the exact closest matches in milliseconds.

---

## 5. Chroma DB Operations Cheat Sheet

### Setup & Initialization
```python
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings  # Or GoogleGenerativeAIEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_store = Chroma(
    collection_name="ipl_players",
    embedding_function=embeddings,
    persist_directory="./chroma_ipl_db"
)
```

### CRUD & Search Methods
* **Create / Add:** `vector_store.add_documents(documents=docs, ids=["doc_1", "doc_2"])`
* **Read / Inspect:** `vector_store.get(include=["embeddings", "documents", "metadatas"])`
* **Similarity Search + Score:**
  ```python
  # Note: In Chroma (L2 distance), a LOWER score means MORE similar
  results = vector_store.similarity_search_with_score(
      query="Who is the best fast bowler?",
      k=2,
      filter={"team": "Mumbai Indians"}
  )
  ```
* **Update (Re-embeds content & updates metadata in place):**
  ```python
  vector_store.update_document(document_id="doc_1", document=updated_doc1)
  ```
* **Delete:**
  ```python
  vector_store.delete(ids=["doc_1"])
  ```

---

## Installation

```bash
pip install -U langchain-chroma langchain-huggingface sentence-transformers
# Optional (if using Gemini embeddings with a valid AIza... / project-enabled key):
pip install -U langchain-google-genai
```
