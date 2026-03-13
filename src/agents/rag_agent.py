from src.embeddings.embedding_model import EmbeddingModel
from src.embeddings.vector_store import VectorStore


class RAGAgent:

    def __init__(self):

        self.embedder = EmbeddingModel()
        self.vectordb = VectorStore()

    def index_papers(self, processed_papers):

        for paper in processed_papers:

            embeddings = self.embedder.embed_text(paper.chunks)

            ids = [
                f"{paper.title}_{i}"
                for i in range(len(paper.chunks))
            ]
            metadatas = [{"paper_title": paper.title} for _ in paper.chunks]

            self.vectordb.add_documents(
                documents=paper.chunks,
                embeddings=embeddings.tolist(),
                ids=ids,
                metadatas=metadatas
            )

    def retrieve_context(self, query):

        query_embedding = self.embedder.embed_text([query])[0]

        results = self.vectordb.query(query_embedding)

        return results["documents"][0]