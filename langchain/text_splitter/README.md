# LangChain Text Splitters — Notes & Examples

This folder covers **Text Splitters** in LangChain—the second core step of a **Retrieval-Augmented Generation (RAG)** pipeline, where large loaded `Document` objects are broken into smaller, context-preserving chunks before generating embeddings.

---

## Core Concepts & Key Learnings

### 1. Why Text Splitting Matters in RAG
* **Context Window & Retrieval Precision:** Large documents (like multi-page PDFs) cannot be embedded as one giant block without diluting semantic meaning. Splitting them into focused chunks ensures vector search retrieves only the most relevant passages.
* **Metadata Preservation:** Splitting `Document` objects automatically copies their `metadata` (such as `source` and `page` number) onto every resulting chunk.

### 2. Core Splitter Methods (Important Distinction!)
Choosing the right method depends on what data type you start with:

| Method | Input Type | Output Type | When to Use |
| :--- | :--- | :--- | :--- |
| **`split_text(str)`** | A single plain `str` | `list[str]` | Splitting raw strings when you don't need `Document` objects or metadata. |
| **`create_documents(list[str])`** | A list of strings (e.g., `[text]`) | `list[Document]` | Turning raw Python strings into `Document` objects. *(Warning: Passing `text` without `[...]` iterates character-by-character!)* |
| **`split_documents(list[Document])`** | `list[Document]` | `list[Document]` | Splitting files already loaded by a Document Loader (`PyPDFLoader`, `PyMuPDF4LLMLoader`, etc.). |

### 3. Essential Hyperparameters
* **`chunk_size`:** Maximum character length of each chunk (typically `500`–`1000` in production RAG).
* **`chunk_overlap`:** Number of characters shared between the end of one chunk and the start of the next (typically `10%`–`20%` of `chunk_size`) so context is not lost at chunk boundaries.

---

## Splitting Strategies Covered

### 1. Length-Based Splitting (`CharacterTextSplitter`)
* **How it works:** Splits strictly on a single separator (e.g., `separator=''` or `separator='\n'`) once `chunk_size` is reached.
* **Limitation:** With `separator=''`, it cuts blindly at exact character limits—often slicing words in half (`"Deep Lear"` / `"ning"`), which hurts embedding quality.

### 2. Text-Structure Splitting (`RecursiveCharacterTextSplitter`) — *Recommended Default*
* **How it works:** Tries a prioritized hierarchy of natural separators—**`["\n\n", "\n", " ", ""]`** (paragraphs -> lines -> words -> characters)—keeping paragraphs and sentences intact whenever possible before falling back to smaller units.
* **Best for:** Plain text, articles, and general PDF documents.

### 3. Document-Structure / Language-Aware Splitting (`from_language`)
* **How it works:** `RecursiveCharacterTextSplitter.from_language(language=Language.MARKDOWN)` prepends structural separators (headings `#`–`######`, fenced code blocks ```` ``` ````, horizontal rules `---`) ahead of `\n\n`, `\n`, `" "`, and `""`.
* **Best for:** Markdown documentation (`Language.MARKDOWN`) and source code (`Language.PYTHON`, `Language.JS`, `Language.HTML`, etc.) so headings and functions stay grouped cleanly.
* **Inspect separators anytime:**
  ```python
  from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
  print(RecursiveCharacterTextSplitter.get_separators_for_language(Language.MARKDOWN))
  ```

### 4. Semantic Splitting (`SemanticChunker`)
* **How it works:** Splits text into sentences, generates vector embeddings (`GoogleGenerativeAIEmbeddings`), measures cosine distance between consecutive sentences, and inserts splits wherever semantic distance spikes (topic shifts).
* **Practical Tips:**
  * Always call `.strip()` on input strings so trailing newlines don't create empty trailing chunks.
  * Tune `breakpoint_threshold_type` (`"standard_deviation"`, `"percentile"`, `"interquartile"`, `"gradient"`) and `breakpoint_threshold_amount` to control split sensitivity.
* **Trade-offs:** Keeps topical ideas together without arbitrary character cutoffs, but requires embedding API calls during ingestion (slower and more costly than `RecursiveCharacterTextSplitter`).

---

## Package & Ecosystem Notes (2026)

* **`langchain-text-splitters`:** All standard splitters (`CharacterTextSplitter`, `RecursiveCharacterTextSplitter`, `Language`) live in this standalone package (`from langchain_text_splitters import ...`). The legacy `langchain.text_splitter` path is removed.
* **`langchain-experimental` Sunset Notice:** `SemanticChunker` resides in `langchain-experimental`, which was officially archived/sunset in May 2026. It still works for learning/prototyping, while modern production pipelines typically use `RecursiveCharacterTextSplitter` or standalone chunking libraries (such as `chonkie`).
* **PDF Parsing Tip:** When using `PyMuPDF4LLMLoader`, installing `rapidocr-onnxruntime` (or disabling MuPDF display errors) silences `RapidOCR is missing` parser warnings.

---

## Setup & Usage

1. Activate the virtual environment from the `langchain` directory:
   ```powershell
   .\venv\Scripts\activate
   ```
2. Install required packages:
   ```powershell
   pip install -U langchain-text-splitters langchain-google-genai langchain-pymupdf4llm python-dotenv
   ```
3. Run any splitter script inside `text_splitter/`:
   ```powershell
   python length_based_character_splitter.py
   python document_structure_base.py
   python semantic_base.py
   ```
online text splitter:
https://chunkviz.up.railway.app/