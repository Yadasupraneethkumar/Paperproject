from dataclasses import dataclass
from typing import List


@dataclass
class Paper:
    title: str
    pdf_url: str


@dataclass
class ProcessedPaper:
    title: str
    text: str
    chunks: List[str]


@dataclass
class PaperSummary:
    title: str
    problem: str
    dataset: str
    method: str
    results: str