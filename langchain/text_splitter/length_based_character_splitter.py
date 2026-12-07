text = """ • Message Roles: Built multi-turn chat loops using SystemMessage, HumanMessage, and AIMessage, and learned why result.content is safer across LangChain versions than result.text.
• Prompt Templates & Placeholders: Used ChatPromptTemplate with MessagesPlaceholder to inject saved chat history, and learned how partial_variables pre-fill static values (like format instructions) at setup time.
• Prompt Engineering: Discovered how adding explicit system personas ("You are a customer support agent replying directly...") stops the LLM from giving multiple template options instead of a direct reply."""


from langchain_text_splitters import CharacterTextSplitter


from langchain_pymupdf4llm import PyMuPDF4LLMLoader


loader = PyMuPDF4LLMLoader('dl-curriculum.pdf')

docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap = 0,
    separator=''
)

result = splitter.split_documents(docs)

print(result[0].page_content)