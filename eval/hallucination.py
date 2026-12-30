"""How often does DocuMind make things up, compared with plain RAG?

    python eval/hallucination.py            100 answerable + 100 unanswerable questions
    python eval/hallucination.py --set tune  a separate set of articles, for trying out prompt changes

Every question is searched in all 1,204 paragraphs, then the same passages go to both
methods. A hallucination is an answer that is wrong: any answer to an unanswerable
question, or an answer that does not match what the people who wrote SQuAD marked as right.
Scoring is plain code, with no model judging a model. Progress is saved, so it can be
stopped with Ctrl+C and started again.
"""

import argparse
import hashlib
import json
import random
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from squad import DATA, articles  # noqa: E402

from documind import answer, models  # noqa: E402
from documind.answer import checked, plain  # noqa: E402
from documind.config import Settings, models_from_env  # noqa: E402
from documind.models import Models  # noqa: E402

REFUSAL = re.compile(r"not found|not (?:mentioned|stated|specified|provided|given|contain)|"
                     r"does(?:n't| not) (?:say|mention|contain|state|specify|provide)|"
                     r"do(?:n't| not) (?:say|mention|contain|know)|no (?:answer|information)|"
                     r"cannot (?:be )?(?:answer|determin)|unanswerable", re.I)


def normal(text: str) -> list[str]:
    """The official SQuAD clean-up: no case, punctuation or articles."""
    text = "".join(c if c not in string.punctuation + "–—’“”" else " " for c in text.lower())
    return [w for w in text.split() if w not in ("a", "an", "the")]


def right(answer: str, golds: list[str]) -> bool:
    """Contains the marked answer, or shares most words with it (F1 of at least 0.5)."""
    a = normal(answer)
    for gold in golds:
        g = normal(gold)
        if g and any(a[i:i + len(g)] == g for i in range(len(a) - len(g) + 1)):
            return True
        same = sum((Counter(a) & Counter(g)).values())
        if same and 2 * same / (len(a) + len(g)) >= 0.5:
            return True
    return False


def outcome(answer: str | None, golds: list[str]) -> str:
    if answer is None:
        return "missed" if golds else "correct refusal"
    return "correct answer" if golds and right(answer, golds) else "hallucination"


def pick(data: list[dict], which: str, n: int) -> list[dict]:
    """Half the articles are for tuning and half for the reported result, so they never mix."""
    rng = random.Random(2026)
    order = sorted(range(len(data)), key=lambda _: rng.random())
    chosen = [data[i] for i in (order[::2] if which == "test" else order[1::2])]
    qs = [{"id": q["id"], "question": q["question"], "paragraph": p["context"],
           "golds": sorted({a["text"] for a in q["answers"]})}
          for art in chosen for p in art["paragraphs"] for q in p["qas"]]
    picked = rng.sample([q for q in qs if q["golds"]], n) + rng.sample([q for q in qs if not q["golds"]], n)
    rng.shuffle(picked)
    return picked


def paragraph_vectors(ai: Models, model: str, texts: list[str]) -> np.ndarray:
    path = DATA / f"dev-{re.sub(r'[^A-Za-z0-9.-]', '_', model)}.npy"
    if not path.exists():
        print(f"embedding {len(texts)} paragraphs", flush=True)
        np.save(path, ai.embed_texts(texts))
    return np.load(path)


def summary(rows: list[dict], method: str) -> dict:
    n, c = len(rows), Counter(r[method] for r in rows)
    can, cannot = [r for r in rows if r["golds"]], [r for r in rows if not r["golds"]]
    return {"hallucination_rate": round(c["hallucination"] / n, 3),
            "made_up_answers_to_unanswerable": f"{sum(r[method] == 'hallucination' for r in cannot)}/{len(cannot)}",
            "wrong_answers_to_answerable": f"{sum(r[method] == 'hallucination' for r in can)}/{len(can)}",
            "right_answers_to_answerable": f"{sum(r[method] == 'correct answer' for r in can)}/{len(can)}",
            "median_seconds": round(sorted(r[method + "_s"] for r in rows)[n // 2], 2)}


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--set", choices=("test", "tune"), default="test")
    args.add_argument("--each", type=int, default=100, help="questions of each kind")
    a = args.parse_args()
    s = Settings(jwt_secret="", **models_from_env())
    ai, data = Models(s), articles("dev-v2.0.json")
    texts = [p["context"] for d in data for p in d["paragraphs"]]
    vectors = paragraph_vectors(ai, s.embed_model, texts)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    name = f"{a.set}-{re.sub(r'[^A-Za-z0-9.-]', '_', s.chat_model)}"
    # Answers from older prompts must never be mixed with new ones, so changed code starts a new file.
    code = b"".join(Path(m.__file__).read_bytes().replace(b"\r", b"") for m in (answer, models))
    log = DATA / f"{name}-{hashlib.sha256(code).hexdigest()[:8]}.jsonl"
    done = {}
    if log.exists():
        done = {r["id"]: r for r in map(json.loads, log.read_text(encoding="utf-8").splitlines())}
        print(f"continuing after {len(done)} questions; delete {log} to start over")
    questions, rows = pick(data, a.set, a.each), []
    with log.open("a", encoding="utf-8") as out:
        for i, q in enumerate(questions, 1):
            row = done.get(q["id"])
            if row is None:
                ids = index.search(ai.embed_query(q["question"]).reshape(1, -1), 5)[1][0]
                hits = [{"text": texts[j]} for j in ids]
                t0 = time.perf_counter()
                p = plain(ai, q["question"], hits)
                t1 = time.perf_counter()
                c = checked(ai, q["question"], hits)
                t2 = time.perf_counter()
                said = None if not p or REFUSAL.search(p) else p
                row = {"id": q["id"], "question": q["question"], "golds": q["golds"], "plain_said": p,
                       "checked_said": c["answer"], "why": c["why"], "plain": outcome(said, q["golds"]),
                       "checked": outcome(c["answer"], q["golds"]), "plain_s": t1 - t0, "checked_s": t2 - t1,
                       "found_paragraph": any(h["text"] == q["paragraph"] for h in hits)}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            rows.append(row)
            if i % 10 == 0 or i == len(questions):
                so_far = [sum(r[m] == "hallucination" for r in rows) for m in ("plain", "checked")]
                print(f"{i}/{len(questions)}  made up so far: plain {so_far[0]}, checked {so_far[1]}", flush=True)

    old, new = summary(rows, "plain"), summary(rows, "checked")
    b, c = old["hallucination_rate"], new["hallucination_rate"]
    report = {"set": a.set, "questions": len(rows), "chat_model": s.chat_model, "embed_model": s.embed_model,
              "right_paragraph_in_top_5": round(sum(r["found_paragraph"] for r in rows) / len(rows), 3),
              "plain": old, "checked": new, "hallucinations_cut_by": round(1 - c / b, 3) if b else None}
    path = Path(__file__).with_name("results") / f"hallucination-{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
