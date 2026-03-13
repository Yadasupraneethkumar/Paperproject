import chromadb
from chromadb.config import Settings
from src.utils.config import CHROMA_DB_DIR


class VectorStore:

    def __init__(self):

        self.client = chromadb.Client(
            Settings(
                persist_directory=str(CHROMA_DB_DIR)
            )
        )

        self.collection = self.client.get_or_create_collection(
            name="research_papers"
        )

    def add_documents(self, documents, embeddings, ids, metadatas):

        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas
        )

    def query(self, query_embedding, top_k=5):

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        return results