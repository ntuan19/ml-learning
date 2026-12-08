#!/usr/bin/env python3
"""Check the links in markdown files (and manifest.json files).

    python tools/linkcheck.py weeks/w07 papers/lora.md

External links are fetched. Amazon-internal links are listed but not fetched
(check those through Midway). A site that refuses bots (HTTP 401/403/429) is a
warning to check by hand; 404s, other errors and dead hosts are failures.
Exit code is 1 if any external link fails.
"""
from __future__ import annotations

import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

URL_RE = re.compile(r"https?://[^\s<>()\[\]\"'`]+")
TRAILING = ".,;:!?*_"
INTERNAL_HOSTS = {
    "w.amazon.com", "broadcast.amazon.com", "code.amazon.com", "phonetool.amazon.com",
    "tiny.amazon.com", "issues.amazon.com", "sim.amazon.com", "amazon.udemy.com",
}
INTERNAL_SUFFIXES = (
    "a2z.com", "amazon.dev", "aws.dev", "amazon.work", "corp.amazon.com",
    "aws-border.com", "quip-amazon.com",
)
WARN_CODES = {401, 403, 429}
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; course-linkcheck/1.0)"}


def extract_urls(text: str) -> list[str]:
    seen, out = set(), []
    for raw in URL_RE.findall(text):
        url = raw.rstrip(TRAILING)
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def is_internal(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if host in INTERNAL_HOSTS:
        return True
    return any(host == s or host.endswith("." + s) for s in INTERNAL_SUFFIXES)


def fetch(url: str) -> tuple[str, str]:
    for attempt in (1, 2):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=20) as resp:
                return "ok", str(resp.status)
        except urllib.error.HTTPError as e:
            return ("warn" if e.code in WARN_CODES else "fail"), f"HTTP {e.code}"
        except Exception as e:  # timeouts, DNS, TLS
            if attempt == 2:
                return "fail", type(e).__name__
    return "fail", "unknown"


def markdown_files(paths: list[str]) -> list[Path]:
    """Markdown files plus manifest.json files under the given paths."""
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(p.rglob("*.md")) + sorted(p.rglob("manifest.json"))
        else:
            files.append(p)
    return files


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    where: dict[str, list[str]] = {}
    for f in markdown_files(argv):
        for url in extract_urls(f.read_text(encoding="utf-8")):
            where.setdefault(url, []).append(str(f))
    external = [u for u in where if not is_internal(u)]
    internal = [u for u in where if is_internal(u)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = dict(zip(external, pool.map(fetch, external)))
    fails = 0
    for url, (status, detail) in sorted(results.items()):
        if status != "ok":
            fails += status == "fail"
            print(f"{status.upper():4}  {detail:<18} {url}  ({', '.join(sorted(set(where[url])))})")
    for url in sorted(internal):
        print(f"INT   check via Midway   {url}")
    print(f"{len(external)} external checked, {fails} failed; {len(internal)} internal listed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
