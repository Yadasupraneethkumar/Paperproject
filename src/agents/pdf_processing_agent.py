import requests
from pathlib import Path

from src.preprocessing.pdf_loader import load_pdf
from src.preprocessing.text_chunker import chunk_text
from src.utils.config import RAW_DATA_DIR
from src.agents.schema import ProcessedPaper


class PDFProcessingAgent:

    def download_pdf(self, url, title):

        safe_title = title.replace(" ", "_").replace("/", "")

        path = RAW_DATA_DIR / f"{safe_title}.pdf"

        r = requests.get(url)

        with open(path, "wb") as f:
            f.write(r.content)

        return path

    def process(self, papers):

        processed = []

        for paper in papers:

            pdf_path = self.download_pdf(paper.pdf_url, paper.title)

            text = load_pdf(pdf_path)

            chunks = chunk_text(text)

            processed.append(
                ProcessedPaper(
                    title=paper.title,
                    text=text,
                    chunks=chunks
                )
            )

        return processed