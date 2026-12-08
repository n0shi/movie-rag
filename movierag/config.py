"""Settings: file paths, model names, the Groq key (read from .env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent  # the project folder
load_dotenv(ROOT / ".env")

# Ontology
ONTOLOGY_FILE = ROOT / "ontology" / "film_series_ontology_small.owl"  # made in Protégé
EXTENSION_FILE = ROOT / "ontology" / "extension.ttl"  # our additions (inverses, chains, genres)
NS = "http://www.semanticweb.org/ruslan/ontologies/2026/9/film-series-ontology#"

# Files written by the ETL scripts (etl/)
FILMS_JSON = ROOT / "data" / "raw" / "films.json"  # step 1: facts from Wikidata
PLOTS_JSONL = ROOT / "data" / "raw" / "plots.jsonl"  # step 2: texts from Wikipedia
ABOX_TTL = ROOT / "data" / "graph" / "abox.ttl"  # step 3: facts as written (opens in Protégé)
INFERRED_NT = ROOT / "data" / "graph" / "inferred.nt"  # step 3: + everything the reasoner derived
CHUNKS_JSONL = ROOT / "data" / "index" / "chunks.jsonl"  # step 4: text chunks
EMBEDDINGS_NPY = ROOT / "data" / "index" / "embeddings.npy"  # step 4: one vector per chunk

# Wikimedia asks automated clients to identify themselves
HTTP_USER_AGENT = "SSW-MovieRAG/0.1 (educational project)"

# Local search models (free, run on the CPU)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge wants it on queries
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# LLM (Groq)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
# gpt-oss "thinks" before answering; "low" = faster and fits the free limit of 8000 tokens/minute
GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")
