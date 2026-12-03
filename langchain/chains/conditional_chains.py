from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

class Feedback(BaseModel):
    sentiment: Literal['positive','negative','neutral'] = Field(description='Give the sentiment of the feedback text into positive, negative or neutral')

pydantic_parser = PydanticOutputParser(pydantic_object=Feedback)    

prompt1 = PromptTemplate(
    template='Classify the sentiment of the following feedback text into positive, negative or neutral \n {feedback} \n {format_instructions}',
    input_variables=['feedback'],
    partial_variables={'format_instructions': pydantic_parser.get_format_instructions()}
)

string_parser = StrOutputParser()

classifier_chain = prompt1 | model | pydantic_parser

# result = classifier_chain.invoke({'feedback':'this phone is terrible'})

# print(result)

# branch_chain = RunnableBranch(
#     (condition1,chain1)
#     (condition2,chain2)
#     default chain
# )

prompt2 = PromptTemplate(
    template=(
        "You are a friendly customer support agent replying directly to a customer. "
        "Write a single, warm, direct response thanking them for their positive feedback below. "
        "Do not provide multiple options, placeholders, or extra commentary.\n\n"
        "Customer feedback: {feedback}"
    ),
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template=(
        "You are an empathetic customer support agent replying directly to a customer. "
        "Write a single, polite, direct apology addressing their negative feedback below and ask how you can help resolve it. "
        "Do not provide multiple options, bracketed placeholders, or extra commentary.\n\n"
        "Customer feedback: {feedback}"
    ),
    input_variables=['feedback']
)


branch_chain = RunnableBranch(
    (lambda x: x['classification'].sentiment == 'positive', prompt2 | model | string_parser),
    (lambda x: x['classification'].sentiment == 'negative', prompt3 | model | string_parser),
    RunnableLambda(lambda x: "Couldn't find sentiment")
)

#  RunnablePassthrough takes the incoming dictionary ({'feedback': 'This phone is terrible'}) and keeps everything inside it untouched.
#  .assign(classification=classifier_chain) runs classifier_chain on that input, takes its result (Feedback(sentiment='negative')), and inserts it into the dictionary under the new key name 'classification' (you could name this key anything you want, like sentiment_obj=... or result=...).
chain = RunnablePassthrough.assign(classification=classifier_chain) | branch_chain

result = chain.invoke({'feedback':'This is a terrible phone'})

print(result)
chain.get_graph().print_ascii()