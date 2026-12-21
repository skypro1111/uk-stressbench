#!/usr/bin/env python3
"""Strict contamination & leakage checker for UK-StressBench v1.

Detects BOTH:
  1. Exact normalized sentence matches (case/whitespace/punctuation/stress-stripped).
  2. Word n-gram overlap (default 6-gram) to catch near-duplicate / paraphrased / cropped leaks.

Supports `.jsonl`, `.jsonl.zst`, and plain `.txt` reference corpora.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uk_stressbench.schema import ACUTE, GRAVE, canonical_lower, load_jsonl  # noqa: E402

_WORD_RE = re.compile(r"[а-яіїєґa-z0-9']+")


def normalize_words(text: str) -> list[str]:
    clean = canonical_lower(text.replace(ACUTE, "").replace(GRAVE, "").replace("+", ""))
    return _WORD_RE.findall(clean)


def iter_corpus_texts(path: Path):
    if path.suffix == ".zst":
        import zstandard as zstd

        with path.open("rb") as raw:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(raw) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                for line in text_stream:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        t = obj.get("text") or obj.get("sentence") or ""
                    except json.JSONDecodeError:
                        t = line
                    if t:
                        yield t
    else:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if path.suffix == ".jsonl":
                    try:
                        obj = json.loads(line)
                        t = obj.get("text") or obj.get("sentence") or ""
                    except json.JSONDecodeError:
                        t = line
                else:
                    t = line
                if t:
                    yield t


def check_leakage(
    bench_items: list[dict],
    corpus_paths: list[Path],
    ngram_n: int = 6,
) -> dict:
    """Scan `corpus_paths` for exact or n-gram overlaps with `bench_items`."""
    exact_map: dict[str, list[str]] = {}
    ngram_map: dict[tuple[str, ...], list[str]] = {}

    for it in bench_items:
        iid = it["id"]
        words = normalize_words(it["text"])
        if not words:
            continue
        key = " ".join(words)
        exact_map.setdefault(key, []).append(iid)
        if len(words) >= ngram_n:
            for i in range(len(words) - ngram_n + 1):
                ng = tuple(words[i : i + ngram_n])
                ngram_map.setdefault(ng, []).append(iid)

    exact_hits: list[dict] = []
    ngram_hits: list[dict] = []
    seen_exact: set[tuple[str, str]] = set()
    seen_ngram: set[tuple[str, str]] = set()

    for cp in corpus_paths:
        if not cp.exists():
            continue
        for row_idx, txt in enumerate(iter_corpus_texts(cp)):
            words = normalize_words(txt)
            if not words:
                continue
            key = " ".join(words)
            if key in exact_map:
                for iid in exact_map[key]:
                    pair = (iid, str(cp))
                    if pair not in seen_exact:
                        seen_exact.add(pair)
                        exact_hits.append({"id": iid, "corpus": str(cp), "row": row_idx, "text": txt[:140]})
            if len(words) >= ngram_n and ngram_map:
                for i in range(len(words) - ngram_n + 1):
                    ng = tuple(words[i : i + ngram_n])
                    if ng in ngram_map:
                        for iid in ngram_map[ng]:
                            pair = (iid, str(cp))
                            if pair not in seen_ngram:
                                seen_ngram.add(pair)
                                ngram_hits.append({
                                    "id": iid,
                                    "corpus": str(cp),
                                    "row": row_idx,
                                    "ngram": " ".join(ng),
                                    "text": txt[:140],
                                })

    return {
        "n_bench_items": len(bench_items),
        "ngram_n": ngram_n,
        "exact_leaks": len(exact_hits),
        "ngram_leaks": len(ngram_hits),
        "exact_hits": exact_hits,
        "ngram_hits": ngram_hits,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Check UK-StressBench v1 for exact and n-gram leakage")
    ap.add_argument("--bench", required=True, help="Benchmark JSONL")
    ap.add_argument("--corpora", nargs="+", required=True, help="Training/other JSONL(.zst) files to scan")
    ap.add_argument("--ngram", type=int, default=6)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    items = load_jsonl(args.bench)
    res = check_leakage(items, [Path(p) for p in args.corpora], ngram_n=args.ngram)
    print(
        f"LEAKAGE CHECK: items={res['n_bench_items']} | "
        f"exact_leaks={res['exact_leaks']} | {args.ngram}-gram_leaks={res['ngram_leaks']}"
    )
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if res["exact_leaks"] > 0 or res["ngram_leaks"] > 0:
        for h in res["exact_hits"][:10]:
            print("  EXACT:", h)
        for h in res["ngram_hits"][:10]:
            print("  NGRAM:", h)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
