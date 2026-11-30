"""Settings, read once from the environment (.env is loaded if present)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_PARQUET = DATA_DIR / "hm_products.parquet"
CATALOG_PARQUET = DATA_DIR / "catalog.parquet"
EMBEDDINGS = DATA_DIR / "embeddings.npy"
FTS_DB = DATA_DIR / "catalog.db"
META_JSON = DATA_DIR / "meta.json"

AGENT_MODEL = os.getenv("AGENT_MODEL", "openai/gpt-5-mini")
# gpt-5 family: minimal | low | medium | high. Ignored for models that don't support it.
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "minimal")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # must match the dataset's precomputed vectors
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

OPIK_PROJECT = os.getenv("OPIK_PROJECT_NAME", "retail-shopping-assistant")
os.environ.setdefault("OPIK_PROJECT_NAME", OPIK_PROJECT)

# Extra trace tags, e.g. RETAIL_TRACE_TAGS=simulated for the traffic simulator.
EXTRA_TAGS = [t for t in os.getenv("RETAIL_TRACE_TAGS", "").split(",") if t]
