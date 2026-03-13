import os
from pathlib import Path


def ensure_directory(path: Path):
    """
    Create directory if it doesn't exist
    """
    path.mkdir(parents=True, exist_ok=True)


def list_pdfs(directory: Path):
    """
    Return list of PDF files in directory
    """
    return list(directory.glob("*.pdf"))


def save_text(file_path: Path, text: str):
    """
    Save text to file
    """
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(text)


def read_text(file_path: Path):
    """
    Read text file
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()