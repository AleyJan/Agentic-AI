# LangChain, RAG & Agentic AI Mastery — Complete Notes & Implementations

A comprehensive, hands-on repository covering **LangChain Expression Language (LCEL)**, **Structured Outputs**, **Runnables**, the complete **Retrieval-Augmented Generation (RAG)** pipeline, and **Tool-Calling Agents** built using **Google Gemini** (`gemini-3.5-flash-lite` & `gemini-embedding-001`) and local HuggingFace models.

---

## Repository Structure

```text
langchain/
├── models/                 # ChatModels, interactive CLI Chatbot, Messages & MessagePlaceholders
├── typeDict/               # Structured outputs using TypedDict & Pydantic BaseModel
├── chains/                 # Simple, Sequential, Parallel, and Conditional LCEL chains
├── runnables/              # Core Runnable primitives (Sequence, Parallel, Passthrough, Lambda, Branch)
├── document_loaders/       # Loading TXT, PDF, Directory, CSV, and Web pages into Document objects
├── text_splitter/          # Length-based, Recursive, Markdown/Code-aware, and Semantic chunking
├── vector_stores/          # Embeddings, ANN indexing (IVF, NSW, HNSW), and Chroma DB CRUD
├── retrievers/             # Similarity, MMR, Multi-Query, and Contextual Compression retrievers
├── agents/                 # Tool-Calling Agents (create_agent), @tool decorators & DuckDuckGo Search
├── requirements.txt        # All required dependencies
└── README.md               # Master guide (this file)
```

---

## Topics Covered & Key Learnings

### 1. Models, Messages & Interactive Chatbots (`models/`)
* **Chat Models:** Configured `ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')` with `python-dotenv` (`GOOGLE_API_KEY`) locally and `google.colab.userdata` in Google Colab.
* **Message Roles:** Built multi-turn conversation loops using `SystemMessage`, `HumanMessage`, and `AIMessage`.
* **Prompt Templates & Placeholders:** Used `ChatPromptTemplate` with `MessagesPlaceholder` to inject historical chat logs dynamically, and **`partial_variables`** to pre-fill static placeholders (like format instructions) at setup time.
* **Key Lessons:**
  * Always access **`result.content`** (or **`.text`** in newer `langchain-core` when Gemini returns multimodal content blocks with thought signatures).
  * Give explicit system personas (*"You are a customer support agent replying directly..."*) so the LLM outputs one direct reply instead of multiple template options.

---

### 2. Structured Outputs & Output Parsers (`typeDict/`)
* **`.with_structured_output()`:** Enforced strict schemas using both **`TypedDict`** (`method="json_schema"`) and **Pydantic `BaseModel`** (`Field`, `Literal`, `Optional`, `list[str]`).
* **`PydanticOutputParser`:** Injected `get_format_instructions()` into `PromptTemplate` via `partial_variables` to parse raw LLM text into validated Python objects.
* **Key Lesson:** Always include a fallback category (such as `'neutral'`) in `Literal['positive', 'negative', 'neutral']`—otherwise the LLM is forced to guess positive or negative even on neutral statements.

---

### 3. Chains & LCEL (`chains/`)
* **LangChain Expression Language (LCEL):** Declarative composition using the pipe operator (`prompt | model | parser`), which automatically provides `.invoke()`, `.batch()`, `.stream()`, async support, and ASCII graph visualization (`chain.get_graph().print_ascii()`).
* **Chain Patterns Built:**
  1. **Simple Chain:** `prompt | model | parser`
  2. **Sequential Chain:** Multi-step LLM generation (`report_prompt | model | parser | summary_prompt | model | parser`)
  3. **Parallel Chain:** Concurrent execution with `RunnableParallel` (`notes` + `quiz` -> `merge_chain`)
  4. **Conditional Chain:** Dynamic routing with `RunnableBranch` + fallback `RunnableLambda`
* **Critical Architectural Takeaway:** Standard LCEL pipes **do not persist state automatically**—every step overwrites the previous output. Use **`RunnablePassthrough.assign(key=subchain)`** to carry original inputs forward alongside newly computed results.

---

### 4. Runnable Primitives (`runnables/`)
Explored the underlying building blocks of LCEL:
* **`RunnableSequence`:** Sequential execution (the underlying class created by `|`).
* **`RunnableParallel`:** Runs multiple runnables concurrently on the same input and returns a dictionary with matching keys.
* **`RunnablePassthrough`:** Passes input forward unchanged (`x -> x`) or adds new keys via `.assign()`.
* **`RunnableLambda`:** Wraps custom Python functions (e.g., `word_count`) as chainable runnables.
* **`RunnableBranch`:** Evaluates conditional `(condition, runnable)` pairs in order with a mandatory default branch.

---

### 5. Document Loaders (`document_loaders/`)
* **The `Document` Object (`langchain_core.documents.Document`):** LangChain's universal container storing `page_content: str` and `metadata: dict` (source, page number, row, etc.).
* **Loaders Practiced:**
  * `TextLoader` (`.txt` files with `encoding='utf-8'`)
  * `PyPDFLoader` / `PyMuPDF4LLMLoader` (`.pdf` files, 1 `Document` per page)
  * `DirectoryLoader` (bulk loading folders using `.lazy_load()` generator to save RAM)
  * `CSVLoader` (1 `Document` per CSV row)
  * `WebBaseLoader` (scraping web pages with `BeautifulSoup`)
* **`.load()` vs. `.lazy_load()`:** `.load()` loads everything into RAM as a `list`; `.lazy_load()` yields one `Document` at a time via a Python iterator for large datasets.

---

### 6. Text Splitters (`text_splitter/`)
* **Length-Based (`CharacterTextSplitter`):** Splits on a single character/separator (can cut words mid-way if `separator=''`).
* **Recursive (`RecursiveCharacterTextSplitter`):** Default production splitter—tries `["\n\n", "\n", " ", ""]` in order to preserve paragraphs, lines, and whole words while keeping context via `chunk_overlap`.
* **Document-Structure / Language-Aware (`from_language`):** Splits Markdown (`Language.MARKDOWN`) and source code (`Language.PYTHON`, etc.) along headings (`#`), fenced code blocks (` ``` `), and function/class boundaries first.
* **Semantic Chunking (`SemanticChunker`):** Uses embeddings (`models/gemini-embedding-001`) to detect topic shifts between sentences and split by meaning rather than character count.
* **Method Distinction:** Use `.split_text(str)` for raw strings, `.create_documents([str])` to wrap raw strings into `Document` objects, and `.split_documents(docs)` for already-loaded `Document` lists.

---

### 7. Vector Stores & ANN Indexing (`vector_stores/`)
📓 **Colab Notebook:** [Open Vector Stores Notebook](https://google.com)

* **Why Vector Stores:** Keyword/tag matching misses storyline/semantic similarity, while brute-force KNN search across millions of embeddings is too slow. Vector stores provide persistent storage, metadata filtering, CRUD operations, and fast **Approximate Nearest Neighbor (ANN)** search.
* **ANN Indexing Algorithms:**
  * **IVF (Inverted File Index):** Uses K-Means clustering to group vectors around **centroids**; queries only search the nearest cluster(s).
  * **NSW (Navigable Small World):** Single-layer similarity graph—fast, but suffers from the **early stopping problem** (getting trapped in local minima).
  * **HNSW (Hierarchical Navigable Small World):** Multi-layer graph (sparse long-range jumps at top layers -> dense local search at Layer 0) that solves NSW's early stopping problem for millisecond search speeds.
* **Chroma DB Operations:** Practiced `from_documents()`, `similarity_search()`, `similarity_search_with_score()`, metadata filtering (`filter={...}`), `.get()`, `.update_document()`, and `.delete()`.

---

### 8. Retrievers (`retrievers/`)
📓 **Colab Notebook:** [Open Retrievers Notebook](https://google.com)

* **Similarity Retriever (`search_type="similarity"`):** Fetches top-`k` closest chunks (fast, zero extra LLM calls, but can return redundant chunks).
* **MMR (`search_type="mmr"`):** Maximal Marginal Relevance—balances query relevance with result diversity (`fetch_k`, `lambda_mult`).
* **Multi-Query Retriever (`MultiQueryRetriever` from `langchain_classic`):** Uses an LLM to generate **3 sub-query variations** by default, fetches `k` docs per sub-query, and merges unique results to overcome ambiguous phrasing.
* **Contextual Compression Retriever (`ContextualCompressionRetriever` + `LLMChainExtractor`):** Uses an LLM to strip irrelevant sentences from retrieved chunks and drop noisy documents before generation.

---

### 9. Agents & Tool Calling (`agents/`)
📓 **Colab Notebook:** [Open Agents Notebook](https://google.com)

* **Modern `create_agent` API (`from langchain.agents import create_agent`):** Replaces legacy `create_react_agent` and `AgentExecutor` (which moved to `langchain-classic`) using native model tool calling built on LangGraph.
* **Custom Tools (`@tool`):** Turned custom Python functions (such as `get_weather_data` calling the Weatherstack API) into agent tools using type hints and docstrings so Gemini knows when and how to invoke them, alongside `DuckDuckGoSearchRun`.
* **Execution Trace Inspection:** Inspected `result["messages"]` (`HumanMessage` -> `AIMessage` tool calls -> `ToolMessage` -> final `AIMessage`) and extracted clean final responses via `result["messages"][-1].text`.

---

## Setup & Installation

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. **Install all dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Create a `.env` file in the root folder (make sure `.env` and `venv/` are listed in `.gitignore`):
   ```env
