"""Turn cached LibAnswers FAQ pages into clean records (data/corpus.jsonl).

Staff names ("Answered By") are dropped on purpose: the assistant never needs
them, and personal data should not enter a retrieval index by default.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

from bs4 import BeautifulSoup

DATA = Path(__file__).resolve().parent.parent / "data"


def clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def parse_page(html: str, host: str, faq_id: str) -> dict | None:
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one(".s-la-faq-answer-body")
    if body is not None:  # stock LibAnswers template
        title_box = body.find_parent(class_="s-la-box")
        h2 = title_box.select_one(".s-la-box-title h2") if title_box else None
        topic_sel = ".s-la-faq-topics .label-topic"
    elif soup.select_one("#faq-answer") is not None:  # custom template (e.g. ask.springshare.com)
        body = soup.select_one("#faq-answer")
        h2 = soup.select_one("#faq-heading h2")
        topic_sel = "#faq-meta-topics .label-topic"
    elif soup.select_one(".s-la-faq-answer") is not None:  # listing-style template (some Vanderbilt groups)
        body = soup.select_one(".s-la-faq-answer")
        h2 = soup.select_one(".s-la-faq-listing-q")
        topic_sel = ".s-la-faq-topics .label-topic"
    else:
        return None
    question = clean(h2.get_text(" ")) if h2 else ""
    if not question and soup.title:  # some group templates only carry the question in <title>
        question = clean(soup.title.get_text(" ").rsplit(" - ", 1)[0])
    details = soup.select_one("#faq-details")
    if details and details.get_text(strip=True):
        question = f"{question} {clean(details.get_text(' '))}"
    for a in body.find_all("a"):
        href = a.get("href") or ""
        if href.startswith("http") and a.get_text(strip=True):
            a.append(f" <{href}>")
    for li in body.find_all("li"):
        li.insert(0, "- ")
    for br in body.find_all("br"):
        br.replace_with("\n")
    for block in body.find_all(["p", "li", "div", "h3", "h4", "h5", "h6", "tr", "ul", "ol", "table"]):
        block.append("\n")
    answer = clean(body.get_text(""))
    topics = [clean(t.get_text()) for t in soup.select(topic_sel)]
    updated = None
    up = soup.select_one(".s-la-faq-updated .s-la-faq-meta-value")
    if up:
        try:
            updated = datetime.strptime(up.get_text(strip=True), "%b %d, %Y").date().isoformat()
        except ValueError:
            pass
    canon = soup.find("link", rel="canonical")
    url = canon["href"] if canon and canon.get("href") else f"https://{host}/faq/{faq_id}"
    return {
        "id": f"{host}:{faq_id}",
        "library": host,
        "faq_id": faq_id,
        "url": url,
        "question": question,
        "answer": answer,
        "topics": topics,
        "updated": updated,
    }


def build(cache: Path = DATA / "cache", out: Path = DATA / "corpus.jsonl") -> int:
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for host_dir in sorted(p for p in cache.iterdir() if p.is_dir()):
            for page in sorted(host_dir.glob("*.html")):
                rec = parse_page(page.read_text(encoding="utf-8"), host_dir.name, page.stem)
                if rec and rec["question"]:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
    print(f"wrote {n} FAQ records to {out}")
    return n


def load(path: Path = DATA / "corpus.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    build()
    sys.exit(0)
