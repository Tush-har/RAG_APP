import os
import faiss
import numpy as np
import pickle
from typing import List, Any
from sentence_transformers import SentenceTransformer
from langchain.schema import Document
from .embedding import EmbeddingPipeline
from .dataloader import load_all_documents


class FaissVectorStore:

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1200,
        chunk_overlap: int = 200
    ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self.index = None
        self.metadata = []

        # load embedding model only once
        self.model = SentenceTransformer(embedding_model)
        self.embedding_model = embedding_model

        # chunk settings
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        print(f"[INFO] Using embedding model: {embedding_model}")
        print(f"[INFO] Chunk size = {chunk_size}, Overlap = {chunk_overlap}")

    # -----------------------------------------------------------
    # Build FAISS index from raw documents (PDFs already loaded)
    # -----------------------------------------------------------
    def build_from_documents(self, documents: List[Document]):
        print(f"[INFO] Building vector store from {len(documents)} raw documents...")

        # create chunk + embedding pipeline
        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )

        chunks = emb_pipe.chunk_documents(documents)
        embeddings = emb_pipe.embed_chunks(chunks)

        # enhanced metadata
        metadatas = []
        for chunk in chunks:
            metadatas.append({
                "text": chunk.page_content,
                "source": chunk.metadata.get("source", "unknown"),
                "page": chunk.metadata.get("page", None)
            })

        self.add_embeddings(np.array(embeddings).astype('float32'), metadatas)
        self.save()

        print(f"[INFO] Vector store successfully built and saved to '{self.persist_dir}'")

    # -----------------------------------------------------------
    # Add embeddings to index
    # -----------------------------------------------------------
    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):
        dim = embeddings.shape[1]

        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)

        if metadatas:
            self.metadata.extend(metadatas)

        print(f"[INFO] Added {embeddings.shape[0]} vectors to FAISS index (dim = {dim})")

    # -----------------------------------------------------------
    # Save index + metadata
    # -----------------------------------------------------------
    def save(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")

        faiss.write_index(self.index, faiss_path)

        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

        print(f"[INFO] Saved FAISS index + metadata to '{self.persist_dir}'")

    # -----------------------------------------------------------
    # Load index + metadata
    # -----------------------------------------------------------
    def load(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")

        if not os.path.exists(faiss_path):
            raise FileNotFoundError("FAISS index file missing.")
        if not os.path.exists(meta_path):
            raise FileNotFoundError("Metadata file missing.")

        self.index = faiss.read_index(faiss_path)

        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)

        print(f"[INFO] Successfully loaded FAISS index + metadata")

    # -----------------------------------------------------------
    # Search by embedding
    # -----------------------------------------------------------
    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        D, I = self.index.search(query_embedding, top_k)

        results = []
        for idx, dist in zip(I[0], D[0]):
            if idx < len(self.metadata):
                results.append({
                    "distance": float(dist),
                    "text": self.metadata[idx]["text"],
                    "source": self.metadata[idx]["source"],
                    "page": self.metadata[idx]["page"]
                })

        return results

    # -----------------------------------------------------------
    # Query by text
    # -----------------------------------------------------------
    def query(self, query_text: str, top_k: int = 5):
        print(f"[INFO] Searching for: '{query_text}'")

        # embed query
        query_emb = self.model.encode([query_text]).astype('float32')

        return self.search(query_emb, top_k=top_k)


# -----------------------------------------------------------
# Example usage
# -----------------------------------------------------------
# 
# if __name__=="__main__":
#     doc = load_all_documents("data")

#     emb_pipe = EmbeddingPipeline()
#     chunks = emb_pipe.chunk_documents(doc)
#     print("Chunks created.")

#     #: generate embeddings
#     embeddings = emb_pipe.embed_chunks(chunks)


#     store = FaissVectorStore("faiss_store")

#     # Build store first time
#     store.build_from_documents(doc)

#     # Load again
#     store.load()

    # Query
    # results = store.query("What is SQL injection?", top_k=3)

    # for i, r in enumerate(results):
    #     print(f"\nResult {i+1}:")
    #     print("Distance:", r["distance"])
    #     print("Source:", r["source"])
    #     print("Page:",  r["page"])
    #     print("Text:\n", r["text"][:500])
