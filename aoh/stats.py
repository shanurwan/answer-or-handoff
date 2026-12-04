"""Dataset analysis of the FAQ corpus: what a retrieval system has to work with.

Writes numbers only (results/dataset.json), never the FAQ text itself.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from .parse import load

ROOT = Path(__file__).resolve().parent.parent
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in for on and or is are do does can i my me how what where when who with at by be it as from".split())


def tokens(text: str) -> set[str]:
    return {t for t in TOKEN.findall(text.lower()) if t not in STOP}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def pct(values: list[int], p: float) -> int:
    s = sorted(values)
    return s[min(len(s) - 1, int(p * len(s)))] if s else 0


def analyse(corpus: list[dict], today: date | None = None, dup_threshold: float = 0.75) -> dict:
    today = today or date.today()
    by_lib = defaultdict(list)
    for r in corpus:
        by_lib[r["library"]].append(r)
    out = {}
    for lib, recs in sorted(by_lib.items()):
        words = [len(r["answer"].split()) for r in recs]
        ages = [(today - date.fromisoformat(r["updated"])).days / 365 for r in recs if r.get("updated")]
        links = [len(re.findall(r"<https?://", r["answer"])) for r in recs]
        qtok = [tokens(r["question"]) for r in recs]
        dups = []
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                s = jaccard(qtok[i], qtok[j])
                if s >= dup_threshold:
                    dups.append([recs[i]["faq_id"], recs[j]["faq_id"], round(s, 2)])
        topics = Counter(t for r in recs for t in r["topics"])
        out[lib] = {
            "faqs": len(recs),
            "answer_words_p50": pct(words, 0.5),
            "answer_words_p90": pct(words, 0.9),
            "answers_under_15_words": sum(w < 15 for w in words),
            "answers_over_400_words": sum(w > 400 for w in words),
            "with_links": sum(l > 0 for l in links),
            "updated_over_2y_ago": sum(a > 2 for a in ages),
            "no_updated_date": len(recs) - len(ages),
            "near_duplicate_question_pairs": len(dups),
            "near_duplicate_examples": dups[:10],
            "topics": len(topics),
            "top_topics": topics.most_common(8),
        }
    return out


def main() -> None:
    res = analyse(load())
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "dataset.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
