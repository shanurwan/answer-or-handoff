"""Health report for one FAQ knowledge base: near-duplicates and dead links.

  python -m aoh.kb_health <host> [--links]

Near-duplicates: pairs of FAQs whose question+answer embeddings are very close
(cosine >= 0.93), so a reader or a retriever cannot tell which one is current.
Dead links: every unique http(s) link in the answers is requested once, at most
one request per second per host. Only 404/410 and DNS/connection failures count
as dead; 401/403/429/5xx are reported as "could not check", never as dead.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import httpx
import numpy as np

from .fetch import UA
from .parse import load
from .retrieve import _embedder, _norm, strip_links
from .answer import URL

ROOT = Path(__file__).resolve().parent.parent


def near_duplicates(faqs: list[dict], threshold: float = 0.93) -> list[tuple[str, str, float]]:
    texts = [f"{f['question']}\n{strip_links(f['answer'])[:1500]}" for f in faqs]
    emb = _norm(np.array(list(_embedder().passage_embed(texts))))
    sim = emb @ emb.T
    pairs = []
    for i in range(len(faqs)):
        for j in range(i + 1, len(faqs)):
            if sim[i, j] >= threshold:
                pairs.append((faqs[i]["faq_id"], faqs[j]["faq_id"], round(float(sim[i, j]), 3)))
    return sorted(pairs, key=lambda p: -p[2])


def check_links(faqs: list[dict]) -> dict:
    by_url: dict[str, set[str]] = defaultdict(set)
    for f in faqs:
        for u in URL.findall(f["answer"]):
            by_url[u.rstrip(".,;:")].add(f["faq_id"])
    last_hit: dict[str, float] = {}
    out = {"checked": 0, "dead": [], "unknown": []}
    with httpx.Client(headers={"User-Agent": UA}, timeout=15, follow_redirects=True) as c:
        for url, ids in sorted(by_url.items()):
            host = urlparse(url).netloc
            wait = 1.0 - (time.time() - last_hit.get(host, 0))
            if wait > 0:
                time.sleep(wait)
            last_hit[host] = time.time()
            try:
                r = c.head(url)
                if r.status_code in (405, 501) or r.status_code >= 400:
                    r = c.get(url)
                status = r.status_code
            except (httpx.ConnectError, httpx.InvalidURL, httpx.UnsupportedProtocol):
                status = "unreachable"
            except httpx.HTTPError as e:
                status = f"error:{type(e).__name__}"
            out["checked"] += 1
            row = {"url": url, "status": status, "faqs": sorted(ids)}
            if status in (404, 410, "unreachable"):
                out["dead"].append(row)
            elif not isinstance(status, int) or status >= 400:
                out["unknown"].append(row)
    out["unique_links"] = len(by_url)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--links", action="store_true")
    args = ap.parse_args(argv)
    faqs = [f for f in load() if f["library"] == args.host]
    report = {"host": args.host, "faqs": len(faqs), "near_duplicates": near_duplicates(faqs)}
    if args.links:
        report["links"] = check_links(faqs)
    out = ROOT / "private" / f"kb-health-{args.host}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in report.items() if k != "links"}))
    if args.links:
        L = report["links"]
        print(f"links: {L['unique_links']} unique, dead {len(L['dead'])}, could not check {len(L['unknown'])}")


if __name__ == "__main__":
    main()
