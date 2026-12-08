# LangChain Retrievers — Notes & Examples

This repository covers **LangChain Retrievers** implemented with `ChatGoogleGenerativeAI`, `GoogleGenerativeAIEmbeddings`, and `FAISS` / `Chroma`.

📓 **Google Colab Notebook:** [Open Retrievers Notebook in Colab](https://google.com)

---

## Core Concepts & Key Learnings

### 1. What is a Retriever?
A **Retriever** is a standard LangChain `Runnable` interface that takes a string query as input and returns a `list[Document]` as output (`query: str -> list[Document]`). Because it implements the `Runnable` interface, it plugs directly into LCEL chains (`retriever | prompt | model | parser`).

### 2. Retrieval Strategies Covered

#### A. Similarity Search Retriever (`search_type="similarity"`)
* **How it works:** Converts the user query into an embedding and retrieves the top `k` closest document chunks using vector similarity (Cosine or L2 distance).
* **Limitation:** Can return redundant/near-duplicate chunks if multiple paragraphs contain very similar phrasing.
* **Usage:**
  ```python
  retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
  ```

#### B. Maximal Marginal Relevance (`search_type="mmr"`)
* **How it works:** Balances **relevance** to the query with **diversity** among the returned results—penalizing chunks that are too similar to ones already selected.
* **Best for:** Reducing repetitive context when multiple documents overlap on the same facts.
* **Usage:**
  ```python
  retriever = vectorstore.as_retriever(
      search_type="mmr",
      search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5}
  )
  ```

#### C. Multi-Query Retriever (`MultiQueryRetriever`)
* **How it works:** Uses an LLM to rewrite the user's question into **3 different sub-queries** (by default) from multiple perspectives, runs similarity search (`k` docs) for *each* sub-query, and merges the unique results.
* **Key Lessons:**
  1. **Why it returns more than `k` documents:** Setting `k=2` on the base retriever fetches 2 documents *per sub-query* (`3 sub-queries × 2 = up to 6 docs`), then deduplicates them.
  2. **Ambiguous queries pull noise:** Broad terms like *"energy"* and *"balance"* can cause generated sub-queries to drift into unrelated topics (e.g., solar power vs. personal wellness).
* **Usage:**
  ```python
  from langchain_classic.retrievers.multi_query import MultiQueryRetriever

  multiquery_retriever = MultiQueryRetriever.from_llm(
      retriever=vectorstore.as_retriever(search_kwargs={"k": 2}),
      llm=model
  )
  ```

#### D. Contextual Compression Retriever (`ContextualCompressionRetriever`)
* **How it works:** Wraps a base retriever and uses an LLM compressor (`LLMChainExtractor`) to scan retrieved chunks, **strip out irrelevant sentences**, and drop chunks that don't answer the query.
* **Best for:** Cleaning noisy documents so only high-signal context reaches the final LLM prompt (saving tokens and reducing hallucinations).
* **Usage:**
  ```python
  from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
  from langchain_classic.retrievers.document_compressors import LLMChainExtractor

  compressor = LLMChainExtractor.from_llm(model)
  compression_retriever = ContextualCompressionRetriever(
      base_compressor=compressor,
      base_retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
  )
  ```

---

## Side-by-Side Comparison

| Retriever Type | Primary Goal | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **Similarity** | Top-`k` closest matches | Fast, zero extra LLM calls | Can return repetitive/redundant chunks |
| **MMR** | Relevant + diverse chunks | Avoids duplicate info, still fast | Slightly lower raw similarity score |
| **Multi-Query** | Overcome poorly worded queries | Higher recall across phrasing variations | Extra LLM call; returns more docs (`> k`) |
| **Contextual Compression** | Extract only relevant sentences | Cuts noise & irrelevant chunks | Slowest / highest LLM token usage |

---

## LangChain v1+ Package & Import Notes
* Specialized retrievers (`MultiQueryRetriever`, `ContextualCompressionRetriever`, `LLMChainExtractor`) moved from `langchain.retrievers` to **`langchain-classic`**:
  ```bash
  pip install -U langchain-classic langchain-google-genai langchain-community faiss-cpu
  ```
* Always specify the embedding model explicitly:
  ```python
  embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
  ```
* Use **`.invoke(query)`** instead of the deprecated `.get_relevant_documents(query)` method.
