from typing import List, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from .dataloader import load_all_documents
from langchain.schema import Document


class EmbeddingPipeline:

    def __init__(self,
                 model_name: str = "all-MiniLM-L6-v2",
                 chunk_size: int = 1200,
                 chunk_overlap: int = 200
                 ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(model_name)

        print(f"[INFO] Loaded embedding model: {model_name}")
        print(f"[INFO] Chunk Size = {chunk_size}, Overlap = {chunk_overlap}")

    # -------------------------
    # Create text chunks
    # -------------------------
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "? ",
                "! ",
                " ",
                ""
            ],
        )

        chunks = splitter.split_documents(documents)
        print(f"[INFO] Split {len(documents)} documents into {len(chunks)} chunks")
        return chunks

    # -------------------------
    # Generate embeddings
    # -------------------------
    def embed_chunks(self, chunks: List[Document]) -> np.ndarray:
        texts = [chunk.page_content for chunk in chunks]

        print(f"[INFO] Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(texts, show_progress_bar=True)

        print(f"[INFO] Embeddings shape: {embeddings.shape}")
        return embeddings


# -------------------------
# Usage
# -------------------------
# if __name__ == "__main__":
#     doc = load_all_documents("data")

#     emb_pipe = EmbeddingPipeline()
#     chunks = emb_pipe.chunk_documents(doc)
#     print("Chunks created.")

#     #: generate embeddings
#     embeddings = emb_pipe.embed_chunks(chunks)

#     print("[INFO] Example embedding:", embeddings[0] if len(embeddings) > 0 else None)
