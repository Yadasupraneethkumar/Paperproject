from pathlib import Path
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ---------------------------------------------------
# Project Root
# ---------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------
# Data directories
# ---------------------------------------------------

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

# ---------------------------------------------------
# Vector Database
# ---------------------------------------------------

CHROMA_DB_DIR = EMBEDDINGS_DIR / "chroma"

# ---------------------------------------------------
# Models
# ---------------------------------------------------

MODELS_DIR = PROJECT_ROOT / "models"

# ---------------------------------------------------
# API Keys (optional)
# ---------------------------------------------------

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ---------------------------------------------------
# Default Parameters
# ---------------------------------------------------

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

TOP_K_RESULTS = 5