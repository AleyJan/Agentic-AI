from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template = 'Give me a detailed report on following topic \n {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template = 'Give me a 2 line summary on following text \n {text}',
    input_variables=['text']
)

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({'topic':'football'})
print(result)

chain.get_graph().print_ascii()
