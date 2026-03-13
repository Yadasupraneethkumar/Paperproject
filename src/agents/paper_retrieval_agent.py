from src.ingestion.arxiv_fetcher import search_papers
from src.agents.schema import Paper


class PaperRetrievalAgent:

    def retrieve(self, query, num_papers):

        results = search_papers(query, num_papers)

        papers = []

        for r in results:
            papers.append(
                Paper(
                    title=r["title"],
                    pdf_url=r["pdf_url"]
                )
            )

        return papers