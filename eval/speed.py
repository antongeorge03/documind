"""How fast is search? Loads 12,000 real chunks into DocuMind and calls its API over HTTP.

    python eval/speed.py

Times include the model turning the question into a vector, the FAISS search, the database
and the login check. The first run embeds the chunks, which can take several minutes.
"""

import json
import os
import platform
import random
import re
import statistics as st
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from squad import DATA, articles  # noqa: E402

from documind.config import Settings, models_from_env  # noqa: E402
from documind.models import Models  # noqa: E402
from documind.store import Store  # noqa: E402

CHUNKS, PORT = 12_000, 8031


def run(client: httpx.Client, questions: list[str], at_once: int) -> dict:
    def one(q: str) -> tuple[float, int]:
        t = time.perf_counter()
        r = client.get("/api/search", params={"q": q})
        return time.perf_counter() - t, r.status_code

    t0 = time.perf_counter()
    with ThreadPoolExecutor(at_once) as pool:
        got = list(pool.map(one, questions))
    q = st.quantiles([t for t, _ in got], n=100)
    return {"at_once": at_once, "requests": len(got), "failed": sum(code != 200 for _, code in got),
            "per_second": round(len(got) / (time.perf_counter() - t0), 1),
            "ms": {"p50": round(q[49] * 1e3, 1), "p95": round(q[94] * 1e3, 1), "p99": round(q[98] * 1e3, 1)}}


def embedded(ai: Models, name: str, texts: list[str]) -> np.ndarray:
    """Saves every 500 chunks, so it can be stopped with Ctrl+C and started again."""
    parts = []
    for i in range(0, len(texts), 500):
        path = DATA / f"train-{name}-{i:05}.npy"
        if not path.exists():
            part = ai.embed_texts(texts[i:i + 500])
            unfinished = path.with_suffix(".tmp")
            with unfinished.open("wb") as f:
                np.save(f, part)
            unfinished.replace(path)  # all or nothing: a half-written file is never read
            print(f"embedded {min(i + 500, len(texts))}/{len(texts)}", flush=True)
        parts.append(np.load(path))
    return np.concatenate(parts)


def main() -> None:
    s = Settings(jwt_secret="", **models_from_env())
    ai, data = Models(s), articles("train-v2.0.json")
    texts = [p["context"] for d in data for p in d["paragraphs"]][:CHUNKS]
    vectors = embedded(ai, re.sub(r"[^A-Za-z0-9.-]", "_", s.embed_model), texts)
    db = DATA / "speed.db"
    for f in DATA.glob("speed.db*"):
        f.unlink()

    env = os.environ | {"JWT_SECRET": "only-for-this-benchmark-" + "x" * 16, "DB_PATH": str(db)}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "--factory", "documind.api:create_app", "--port",
                               str(PORT), "--log-level", "warning"], env=env)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=120,
                          limits=httpx.Limits(max_connections=200)) as client:
            for _ in range(120):
                try:
                    client.get("/healthz")
                    break
                except httpx.TransportError:
                    time.sleep(0.5)
            r = client.post("/api/signup", json={"name": "speed", "password": "only for this test"})
            client.headers["Authorization"] = "Bearer " + r.json()["token"]
            # Straight into the store: uploading files is not what is being timed.
            store = Store(str(db), s.embed_model)
            store.add_document(store.user("speed")["id"], "wikipedia", "x", [(1, t) for t in texts], vectors)
            questions = [q["question"] for d in data for p in d["paragraphs"] for q in p["qas"]]
            random.Random(1).shuffle(questions)
            run(client, questions[-20:], 1)  # warm up
            report = {"machine": {"system": platform.system(), "cpus": os.cpu_count()}, "embed_model": s.embed_model,
                      "chunks": len(texts),
                      "search": [run(client, questions[:300], 1), run(client, questions[300:1300], 50)]}
    finally:
        server.terminate()
        server.wait()
    out = Path(__file__).with_name("results") / "speed.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
