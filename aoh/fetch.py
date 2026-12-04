"""Polite fetcher for public LibAnswers FAQ pages.

Reads the site's sitemap, obeys robots.txt (including Crawl-delay), and caches
raw HTML under data/cache/<host>/. The cache is gitignored: the FAQ text
belongs to each library and is not redistributed by this repo.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.robotparser
from pathlib import Path

import httpx

UA = "answer-or-handoff/0.1 (+https://github.com/shanurwan/answer-or-handoff; research, obeys robots.txt)"
DATA = Path(__file__).resolve().parent.parent / "data"


def faq_urls(client: httpx.Client, host: str) -> list[str]:
    xml = client.get(f"https://{host}/sitemap.xml").text
    urls = re.findall(r"<loc>([^<]+)</loc>", xml)
    return sorted({u.strip() for u in urls if re.search(r"/faq/\d+$", u.strip())})


def fetch_host(host: str, limit: int | None = None) -> int:
    rp = urllib.robotparser.RobotFileParser(f"https://{host}/robots.txt")
    rp.read()
    delay = float(rp.crawl_delay(UA) or 10)
    out = DATA / "cache" / host
    out.mkdir(parents=True, exist_ok=True)
    fetched = 0
    with httpx.Client(headers={"User-Agent": UA}, timeout=30, follow_redirects=True) as client:
        urls = faq_urls(client, host)
        if limit:
            urls = urls[:limit]
        print(f"{host}: {len(urls)} FAQ urls, crawl-delay {delay}s", flush=True)
        for url in urls:
            faq_id = url.rsplit("/", 1)[1]
            dest = out / f"{faq_id}.html"
            if dest.exists():
                continue
            if not rp.can_fetch(UA, url):
                print(f"skip (robots): {url}", flush=True)
                continue
            r = client.get(url)
            if r.status_code == 200:
                dest.write_text(r.text, encoding="utf-8")
                fetched += 1
            else:
                print(f"{r.status_code} {url}", flush=True)
            time.sleep(delay)
    print(f"{host}: fetched {fetched} new pages", flush=True)
    return fetched


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("hosts", nargs="+")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    for h in args.hosts:
        fetch_host(h, args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
