from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate, load_prompt
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

st.title("Summarizer")
paper_input = st.selectbox("select paper", ["Attention is all you need","word2vec","BERT: Pre-training of Deep Bidirectional Transformers"])
length_input = st.selectbox("select length style", ["short-2 paragraphs", "long-3 paragraphs"])
style_input = st.selectbox("select answer style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"])

template = load_prompt("template.json")

if st.button("summarise"):
    chain = template | model
    result = chain.invoke({
        'paper_input': paper_input,
        'style_input': style_input,
        'length_input': length_input
    })
    st.write(result.text)