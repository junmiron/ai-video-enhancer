"""Populate ``size_bytes`` in assets/models/manifest.json.

The model chooser shows download sizes before anything is fetched; the manifest
stores them so the UI never has to hit the network.  Run after adding/changing
models:

    C:\\Python314\\python.exe tools\\fetch_model_sizes.py

A HEAD request is sent to each URL (following redirects, same User-Agent as the
downloader).  Entries whose host refuses HEAD (e.g. Google Drive share links) are
left without a size (0) and simply show "size n/a" in the UI.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "assets" / "models" / "manifest.json"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AI-Video-Enhancer/0.1"


def _head_size(url: str, timeout: float = 20.0) -> int | None:
    if "drive.google.com" in url or "drive.usercontent.google.com" in url:
        return None  # Drive share links need HTML scraping; HEAD is unreliable
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            return int(cl) if cl and cl.isdigit() else None
    except Exception as exc:  # noqa: BLE001 - size is best effort
        print(f"  HEAD failed for {url[:80]}: {exc}", file=sys.stderr)
        return None


def entry_size(entry: dict) -> int:
    """Best-effort total download size of one manifest entry."""
    total = 0
    known = False
    if entry.get("files"):
        for f in entry["files"]:
            s = _head_size(f["url"])
            if s:
                total += s
                known = True
        return total if known else 0
    if entry.get("bundled"):
        p = MANIFEST.parent / entry["bundled"]
        return p.stat().st_size if p.exists() else 0
    for url in entry.get("urls") or []:
        s = _head_size(url)
        if s:
            total += s
            known = True
            break  # first working URL is what the downloader will use
    return total if known else 0


def main() -> int:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    changed = 0
    for entry in data.get("models", []):
        if entry.get("size_bytes"):
            continue
        n = entry_size(entry)
        if n:
            entry["size_bytes"] = n
            changed += 1
            mb = n / 2**20
            print(f"{entry['task']:8s} {entry['name']:26s} {mb:8.1f} MB")
        else:
            print(f"{entry['task']:8s} {entry['name']:26s}   (unknown)")
    MANIFEST.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    total = sum(e.get("size_bytes") or 0 for e in data["models"])
    print(f"\n{changed} updated; manifest total {total / 2**30:.2f} GB across {len(data['models'])} models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
