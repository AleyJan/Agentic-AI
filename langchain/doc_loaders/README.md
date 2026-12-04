# LangChain Document Loaders — Notes & Examples

This folder covers **Document Loaders** in LangChain—how external data sources (text files, PDFs, directories, CSVs, and web pages) are loaded and standardized into `Document` objects for LLM pipelines and RAG (Retrieval-Augmented Generation).

---

## Core Concepts & Key Learnings

### 1. The `Document` Object (`langchain_core.documents.Document`)
Every document loader in LangChain wraps extracted text inside a standard `Document` container with two main attributes:
* **`page_content` (`str`)**: The actual extracted text content passed to the LLM or text splitter.
* **`metadata` (`dict`)**: Source details (such as file path, page number, row number, or URL) used for filtering and citations.

### 2. `.load()` vs. `.lazy_load()`
* **`.load()`**: Loads all documents into memory at once as a `list[Document]`. Best for small files or single documents.
* **`.lazy_load()`**: Returns a generator that yields one `Document` at a time on demand. Essential when loading large directories or hundreds of PDFs (`DirectoryLoader`) to avoid high memory usage.

### 3. Modern Ecosystem Note
* Loaders in `langchain_community.document_loaders` (like `TextLoader`, `PyPDFLoader`, `DirectoryLoader`, `CSVLoader`, and `WebBaseLoader`) remain widely taught and functional for learning.
* For modern production pipelines handling complex layouts (tables, scanned PDFs, mixed Office files), unified partner loaders like **`DoclingLoader`** (`langchain-docling`) or **`UnstructuredLoader`** (`langchain-unstructured`) are commonly used.
* For simple plain text files, reading via standard Python `open(..., encoding="utf-8")` and wrapping in `Document(page_content=..., metadata=...)` requires zero extra dependencies.

---

## Document Loaders Covered

### 1. Text Loader (`text_loader.py`)
* **Loader:** `TextLoader("cricket.txt", encoding="utf-8")`
* **Behavior:** Loads the entire `.txt` file into a single `Document` object and connects it to an LCEL summarization chain (`prompt | model | parser`).
* **Tip:** Always specify `encoding="utf-8"` on Windows to prevent `UnicodeDecodeError` with special characters.

### 2. PDF Loader (`pdf_loader.py`)
* **Loader:** `PyPDFLoader("dl-curriculum.pdf")`
* **Behavior:** Splits the PDF by page, creating **one `Document` object per page** (`len(docs)` equals total pages) with page numbers stored in `metadata`.

### 3. Directory Loader (`directory_loader.py`)
* **Loader:** `DirectoryLoader(path="books", glob="*.pdf", loader_cls=PyPDFLoader)`
* **Behavior:** Recursively finds all files matching the `glob` pattern inside a folder and delegates parsing to `loader_cls`. Uses `.lazy_load()` to iterate over documents memory-efficiently.

### 4. CSV Loader (`csv_loader.py`)
* **Loader:** `CSVLoader(file_path="Social_Network_Ads.csv")`
* **Behavior:** Converts **each row** of the CSV file into its own separate `Document` object (`len(docs)` equals total data rows), formatting column headers and values into `page_content`.

### 5. Web Base Loader (`web_base_loader.py`)
* **Loader:** `WebBaseLoader(url)`
* **Behavior:** Fetches HTML content from a webpage URL, strips HTML tags into plain text (`docs[0].page_content`), and passes it into a question-answering LCEL chain.

---

## Setup & Dependencies

1. Activate your virtual environment:
   ```powershell
   .\venv\Scripts\activate
   ```
2. Install required loader dependencies:
   ```powershell
   pip install -U langchain-community pypdf beautifulsoup4
   ```
3. Ensure `.env` contains your API key:
   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```
4. Run any loader script:
   ```powershell
   python web_base_loader.py
   ```





1. Best all-in-one modern loaders (PDF, Word, Excel, PPT, HTML, TXT)

If you want a single loader that handles almost every document type and extracts clean Markdown (preserving tables, headings, and layout for RAG):

DoclingLoader (IBM Docling — widely adopted for RAG)
pip install -U langchain-docling
from langchain_docling import DoclingLoader
loader = DoclingLoader(file_path=["report.pdf", "notes.docx", "data.xlsx"])
docs = loader.load()

UnstructuredLoader (Official LangChain partner integration):
pip install -U langchain-unstructured

from langchain_unstructured import UnstructuredLoader

loader = UnstructuredLoader(["report.pdf", "notes.txt", "slides.pptx"])
docs = loader.load()



2. Lightweight dedicated loaders (When you only need one format)

Heavy all-in-one parsers like Docling or Unstructured pull in large ML/OCR dependencies. When you only work with specific formats, developers usually pick lighter dedicated loaders:

Format	Modern Package & Loader	Why it's used
Plain Text / Markdown	Standard Python + langchain_core.documents.Document	Zero dependencies, instant
PDF	langchain-pymupdf4llm (PyMuPDF4LLMLoader)	Very fast, outputs LLM-ready Markdown
Web Pages	langchain-community (WebBaseLoader) or langchain-firecrawl (FireCrawlLoader)	Clean web scraping into Markdown

(Note: While langchain-community is in maintenance/sunset status, simple loaders inside it like TextLoader, PyPDFLoader, CSVLoader, and DirectoryLoader still work fine if you are following a course or tutorial.)