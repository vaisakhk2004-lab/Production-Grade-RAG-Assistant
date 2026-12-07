import os
import time
import random
import logfire
import requests
from collections import deque
window=deque()
BATCH_SIZE = 64
MODEL_NAME = "jina-embeddings-v4"
EMBEDDING_DIM = 2048
JINA_URL = "https://api.jina.ai/v1/embeddings"
MAX_RETRIES = 4
TIMEOUT = 60
TOKENS_PER_MIN=90000
ACTIVE_MODEL: requests.Session | None = None
def throttle(texts: list[str]) -> None:
    est = sum(len(t) for t in texts) // 3
    while True:
        now = time.time()
        while window and now - window[0][0] >= 60:
            window.popleft()
        used = sum(t for _, t in window)
        if not window or used + est <= TOKENS_PER_MIN:
            window.append((now, est))
            return
        time.sleep(max(window[0][0] + 60 - now, 0.5))
def initialize_model() -> None:
    global ACTIVE_MODEL
    if ACTIVE_MODEL is not None:
        return
    try:
        api_key = os.environ.get("JINA_API_KEY")
        if not api_key:
            raise RuntimeError("JINA_API_KEY is not set")
        session = requests.Session()
        session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        })
        ACTIVE_MODEL = session
        embed(["warm-up"], task="retrieval.passage")  # verifies key and connectivity
        logfire.info("Jina embedding client ready")
    except Exception:
        ACTIVE_MODEL = None
        logfire.exception("Failed to initialize Jina embedding client")
        raise


def get_embedding_dimension() -> int:
    initialize_model()
    return EMBEDDING_DIM

def embed(texts: list[str], task: str) -> list[list[float]]:
    throttle(texts)
    payload = {
        "model": MODEL_NAME,
        "task": task,
        "dimensions": EMBEDDING_DIM,
        "normalized": True,
        "embedding_type": "float",
        "input": texts,
    }
    for attempt in range(MAX_RETRIES):
        try:
            r = ACTIVE_MODEL.post(JINA_URL, json=payload, timeout=TIMEOUT)
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == MAX_RETRIES - 1:
                    raise RuntimeError(f"Jina still failing: {r.status_code} {r.text[:200]}")
                retry_after = r.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else min(5 * 2 ** attempt, 60)
                wait += random.random()
                logfire.warning(f"Jina {r.status_code}, waiting {wait:.0f}s (attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(wait)
                continue
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            return [d["embedding"] for d in data]
        except (requests.Timeout, requests.ConnectionError):
            if attempt == MAX_RETRIES - 1:
                logfire.exception("Jina connection failed after retries")
                raise
            wait = min(2 ** attempt, 30)
            logfire.warning(f"Jina connection error, retrying in {wait}s")
            time.sleep(wait)

def embed_batch(batch: list[str]) -> list[list[float]]:
    initialize_model()
    return embed(batch, task="retrieval.passage")

def embed_query(query: str) -> list[float]:
    initialize_model()
    return embed([query], task="retrieval.query")[0]

def embed_text(texts: list[str]) -> list[list[float]]:
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        with logfire.span("embedding batch", start=i, size=len(batch)):
            all_embeddings.extend(embed_batch(batch))
    return all_embeddings

