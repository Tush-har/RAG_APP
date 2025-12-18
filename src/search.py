from .embedding import EmbeddingPipeline
from .dataloader import load_all_documents
from .vectorstore import FaissVectorStore
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq


load_dotenv()

class RAGSearch:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "llama-3.1-8b-instant"
    ):
        self.persist_dir = persist_dir
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        self.vectorstore.load()
        print("[INFO] Vectorstore loaded successfully.")

        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("❌ GROQ_API_KEY is missing in .env")

        self.llm = ChatGroq(groq_api_key=groq_api_key, model_name=llm_model)
        print(f"[INFO] Groq LLM initialized: {llm_model}")

    def search(self, query: str, top_k: int = 5):
        return self.vectorstore.query(query, top_k=top_k)

    def search_and_answer(self, query: str, top_k: int = 5) -> str:
        results = self.search(query, top_k)

        # FIX: Extract text correctly
        context = "\n\n".join(r.get("text", "") for r in results if r.get("text"))

        if not context:
            return "No relevant documents found."

        prompt = f"""
You are a helpful AI assistant. 
Use ONLY the context below to answer the user's question.

### User Query:
{query}

### Retrieved Context:
{context}

### Final Answer (clear and concise):
"""
        response = self.llm.invoke(prompt)
        return response.content

# Example us

if __name__=="__main__":
    doc = load_all_documents("data")

    emb_pipe = EmbeddingPipeline()
    chunks = emb_pipe.chunk_documents(doc)
    print("Chunks created.")

    #: generate embeddings
    embeddings = emb_pipe.embed_chunks(chunks)

    store = FaissVectorStore("faiss_store")

    # Build store first time
    store.build_from_documents(doc)

    # Load again
    store.load()
    # search with llm

    rag = RAGSearch()
    question = "What is Cyber Security? Also suggest me how to be safe from cyber attacks as per NITI ayog guidelines in bullets point."
    answer = rag.search_and_answer(question, top_k=3)
    print("\nAnswer:", answer)
