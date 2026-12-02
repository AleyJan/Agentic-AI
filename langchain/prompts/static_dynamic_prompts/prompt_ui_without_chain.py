from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

st.title("Research Assistant")

# STATIC PROMPT,where user enter the whole prompt and user has more control

# user_input = st.text_input("Enter your query")

# if st.button("submit"):
#     result = model.invoke(user_input)
#     st.write(result.text)


# DYNAMIC PROMPT

paper_input = st.selectbox("select paper", ["Attention is all you need","word2vec","BERT: Pre-training of Deep Bidirectional Transformers"])
length_input = st.selectbox("select length style", ["short-2 paragraphs", "long-3 paragraphs"])
style_input = st.selectbox("select answer style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"])

template = PromptTemplate(
    template="""
Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}  
Explanation Length: {length_input}  
1. Mathematical Details:  
   - Include relevant mathematical equations if present in the paper.  
   - Explain the mathematical concepts using simple, intuitive code snippets where applicable.  
2. Analogies:  
   - Use relatable analogies to simplify complex ideas.  
If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.  
Ensure the summary is clear, accurate, and aligned with the provided style and length.
""",
input_variables=['paper_input', 'style_input','length_input'],
validate_template=True
)

prompt = template.invoke({
    'paper_input': paper_input,
    'style_input': style_input,
    'length_input': length_input
})

if st.button("summarise"):
    result = model.invoke(prompt)
    st.write(result.text)