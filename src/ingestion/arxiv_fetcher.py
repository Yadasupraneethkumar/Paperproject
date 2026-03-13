import arxiv
import requests
from pathlib import Path
from src.utils.config import RAW_DATA_DIR


def search_papers(query, max_results=10):

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )

    results = []

    for paper in search.results():

        results.append({
            "title": paper.title,
            "pdf_url": paper.pdf_url
        })

    return results


def download_paper(pdf_url, title):

    safe_title = title.replace(" ", "_").replace("/", "")

    file_path = RAW_DATA_DIR / f"{safe_title}.pdf"

    r = requests.get(pdf_url, timeout=30)

    with open(file_path, "wb") as f:
        f.write(r.content)

    # paper = arxiv.Result(pdf_url=pdf_url)

    return file_path