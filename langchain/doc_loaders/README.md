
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