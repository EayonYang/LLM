import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTES_DIR = ROOT / "data" / "notes"

EMBEDDING_MODEL_PATH = os.getenv("EMBEDDING_MODEL_PATH", "Qwen/Qwen3-Embedding-0.6B")

CHAT_MODEL_PATH = os.getenv(
    "CHAT_MODEL_PATH",
    "Qwen/Qwen2.5-0.5B-Instruct",
)

DEVICE = os.getenv("AGENT_DEVICE", "cpu")
MAX_STEPS = 6
