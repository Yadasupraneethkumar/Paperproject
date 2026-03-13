from fastapi import FastAPI
from src.agents.orchestrator import ResearchOrchestrator

app = FastAPI()

agent = ResearchOrchestrator()


@app.get("/search")

def search_papers(query: str):

    results = agent.run(query)

    return {
        "query": query,
        "results": results
    }