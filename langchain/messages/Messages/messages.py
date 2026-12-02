from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

messages = [SystemMessage(content="You are chat assistant"),
            HumanMessage(content="what is 2+2")]

result = model.invoke(messages)

messages.append(AIMessage(content=result.content))

print(messages)