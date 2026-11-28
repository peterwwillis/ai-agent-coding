#!/usr/bin/env python3
"""Fetch URLs with curl, convert HTML to text, save offline snapshots to docs/offline/.

Usage: python3 scripts/snap.py URL... (or @file.txt with one URL per line)
Skips URLs whose snapshot already exists unless --force is given.
"""
import subprocess, sys, os, re
from bs4 import BeautifulSoup
from datetime import date

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "docs/offline")
RAW = os.path.expanduser("~/.cache/tmp/raw")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
os.makedirs(OUT, exist_ok=True)
os.makedirs(RAW, exist_ok=True)
FORCE = "--force" in sys.argv

def slugify(url):
    u = re.sub(r"^https?://(www\.)?", "", url)
    u = u.rstrip("/")
    u = re.sub(r"[?#].*$", "", u)
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", u)
    return s[:90].rstrip("-").lower()

def convert(h):
    soup = BeautifulSoup(h, "html.parser")
    for t in soup(["script", "style", "noscript", "svg", "iframe", "header", "footer", "nav"]):
        t.decompose()
    for lvl in range(1, 7):
        for hh in soup.find_all(f"h{lvl}"):
            hh.insert(0, "\n" + "#" * lvl + " ")
            hh.append("\n")
    text = soup.get_text("\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip() + "\n"

def main(urls):
    done, failed = [], []
    for url in urls:
        url = url.strip()
        if not url or url.startswith("#"):
            continue
        slug = slugify(url)
        out = os.path.join(OUT, slug + ".md")
        if os.path.exists(out) and not FORCE:
            done.append("(cached) " + slug)
            continue
        raw = os.path.join(RAW, slug + ".html")
        r = subprocess.run(["curl", "-sL", "-m", "45", "-A", UA, "-o", raw, "-w", "%{http_code}", url],
                           capture_output=True, text=True)
        code = r.stdout.strip()
        if code != "200" or not os.path.exists(raw) or os.path.getsize(raw) < 500:
            failed.append(f"{code} {url}")
            continue
        try:
            h = open(raw, encoding="utf-8", errors="replace").read()
            md = convert(h)
        except Exception as e:
            failed.append(f"PARSE {url}: {e}")
            continue
        if len(md) < 400:
            failed.append(f"THIN {url}")
            continue
        with open(out, "w", encoding="utf-8") as f:
            f.write(f"# Offline cache: {slug}\n\n> Source: {url}\n> Retrieved: {date.today().isoformat()} (local snapshot for offline reference; content belongs to its authors)\n\n---\n\n{md}")
        done.append(slug)
    print("OK:")
    for d in done:
        print(" ", d)
    print("FAILED:")
    for f in failed:
        print(" ", f)

if __name__ == "__main__":
    urls = []
    for a in sys.argv[1:]:
        if a == "--force":
            continue
        if a.startswith("@"):
            urls += [l.strip() for l in open(a[2:]) if l.strip()]
        else:
            urls.append(a)
    main(urls)
