from src.agents.planner_agent import PlannerAgent
from src.agents.paper_retrieval_agent import PaperRetrievalAgent
from src.agents.pdf_processing_agent import PDFProcessingAgent
from src.agents.rag_agent import RAGAgent
from src.agents.summarizer_agent import SummarizerAgent


class ResearchOrchestrator:

    def __init__(self):

        self.planner = PlannerAgent()
        self.retriever = PaperRetrievalAgent()
        self.processor = PDFProcessingAgent()
        self.rag = RAGAgent()
        self.summarizer = SummarizerAgent()

    def run(self, query):

        plan = self.planner.plan(query)

        papers = self.retriever.retrieve(
            plan["query"],
            plan["num_papers"]
        )

        processed = self.processor.process(papers)

        self.rag.index_papers(processed)

        context = self.rag.retrieve_context(query)

        summaries = []

        for paper in processed:

            summary = self.summarizer.summarize(
                paper.title,
                context
            )

            summaries.append(summary)

        return summaries