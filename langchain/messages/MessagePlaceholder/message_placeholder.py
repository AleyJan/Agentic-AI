from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

chat_history = []


template = ChatPromptTemplate([
    ('system', 'You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human', '{query}')
])

# Convert lines from chat_history.txt into proper message objects
with open('chat_history.txt') as h:
    for line in h:
        line = line.strip()
        if line.startswith("HumanMessage"):
            
            chat_history.append(HumanMessage(content=line))
        elif line.startswith("AIMessage"):
            chat_history.append(AIMessage(content=line))
        elif line:
            chat_history.append(HumanMessage(content=line))

#Invoke template -> invoke model -> append the new turn to chat_history
query = 'where is my refund'
prompt = template.invoke({'chat_history': chat_history, 'query': query})

result = model.invoke(prompt)

chat_history.append(HumanMessage(content=query))
chat_history.append(AIMessage(content=result.text))

print("AI:", result.text)
