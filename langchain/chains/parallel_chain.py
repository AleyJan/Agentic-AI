from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template='Give me short notes based on following topic \n {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template = 'Give me 5 question and its answers based on following text \n {topic}',
    input_variables=['topic']
)

prompt3 = PromptTemplate(
    template='Merge the provided notes and quiz into a single document based on following \n {notes} \n {quiz}',
    input_variables=['notes','quiz']
)

parallel_chain = RunnableParallel({
    'notes': prompt1 | model | parser,
    'quiz': prompt2 | model | parser
})

merge_chain = prompt3 | model | parser

chain = parallel_chain | merge_chain

result = chain.invoke({'topic':'football'})

print(result)

chain.get_graph().print_ascii()