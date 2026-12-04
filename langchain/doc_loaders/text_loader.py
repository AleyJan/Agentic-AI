from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

loader = TextLoader("cricket.txt", encoding='utf-8')
docs = loader.load()

# print(docs)
# print(docs[0])
print(docs[0].page_content)
print(docs[0].metadata)

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

prompt = PromptTemplate(
    template='write a few line summary of the following poem \n {poem}',
    input_variables=['poem']
)

parser = StrOutputParser()

chain = prompt | model | parser