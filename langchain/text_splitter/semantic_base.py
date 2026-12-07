from dotenv import load_dotenv
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

text_splitter = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1.0
)

text = """
Cricket is a bat-and-ball game played between two teams of eleven players on a field. 
The bowler delivers the ball toward the wickets while the batter tries to score runs. 
Test matches can last up to five days and require immense stamina and strategy.
Mars is the fourth planet from the Sun and is often called the Red Planet due to iron oxide on its surface. 
NASA's rovers have discovered evidence of ancient riverbeds and lake environments on Mars. 
Scientists are studying its thin carbon dioxide atmosphere to plan future human missions.
Biryani is a fragrant mixed rice dish made with aromatic spices, basmati rice, and marinated meat. 
Slow-cooking the layered ingredients in a sealed pot allows the flavors to infuse deeply.
""".strip()

docs = text_splitter.create_documents([text])

print(f"Total semantic chunks created: {len(docs)}\n")
for i, doc in enumerate(docs):
    print(f"--- Chunk {i+1} ---")
    print(doc.page_content.strip(), "\n")
