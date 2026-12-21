#!/usr/bin/env python3
"""Schema definitions, stress parsing, strict validation, and dev-500 stratification for UK-StressBench v1.

Zero external dependencies beyond the Python standard library.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

ACUTE = "\u0301"
GRAVE = "\u0300"
UK_VOWELS = frozenset("аеєиіїоуюяАЕЄИІЇОУЮЯ")
APOS_CHARS = frozenset("'’ʼ`´‘ʹ′")

SUITES = (
    "head_homographs",
    "longtail_homographs",
    "short_phrases",
    "discourse_cross_sent",
    "unambig_and_morph",
    "oov_names_neologisms",
    "robustness_noise",
)

PAIRED_SUITES = frozenset({"head_homographs", "longtail_homographs", "discourse_cross_sent"})
HOMOGRAPH_SUITES = frozenset({"head_homographs", "longtail_homographs"})

VALID_KINDS = frozenset({
    "lex_homograph",
    "gram_homograph",
    "unambig",
    "doublet",
    "oov",
    "proper_name",
    "toponym",
    "clitic",
    "compound",
})

DEV500_QUOTAS: dict[str, int] = {
    "head_homographs": 150,
    "longtail_homographs": 80,
    "short_phrases": 60,
    "discourse_cross_sent": 70,
    "unambig_and_morph": 60,
    "oov_names_neologisms": 50,
    "robustness_noise": 30,
}


def canonical_lower(s: str) -> str:
    out = []
    for ch in s:
        out.append("'" if ch in APOS_CHARS else ch.lower())
    return "".join(out)


def vowel_indices(surface: str) -> list[int]:
    return [i for i, ch in enumerate(surface) if ch in UK_VOWELS]


def strip_and_extract_stresses(
    stressed_text: str,
    mark: str = "auto",
) -> tuple[str, dict[int, list[int]]]:
    """Strip stress markers from `stressed_text` and return `(plain_text, char_idx_to_marks)`.

    Supports:
      - `mark="acute"`: Unicode combining acute (`\\u0301`) immediately AFTER the stressed vowel.
      - `mark="plus"`: `+` immediately AFTER the stressed vowel (UNLP 2025 convention).
      - `mark="auto"`: detects combining acute (`\\u0301`); falls back to `+` only if no `\\u0301`
        is present and `+` appears immediately after a Ukrainian vowel.

    Returns:
      plain_text: text with stress marks removed.
      stressed_plain_indices: set-like mapping of plain char index -> list of mark positions (len > 1
        if duplicate marks were placed on the same vowel).
    """
    use_acute = mark in ("acute", "auto")
    use_plus = mark == "plus" or (mark == "auto" and ACUTE not in stressed_text)

    plain_chars: list[str] = []
    marks_at: dict[int, list[int]] = defaultdict(list)

    for ch in stressed_text:
        if use_acute and ch == ACUTE:
            if plain_chars:
                marks_at[len(plain_chars) - 1].append(1)
            continue
        if use_plus and ch == "+" and plain_chars and plain_chars[-1] in UK_VOWELS:
            marks_at[len(plain_chars) - 1].append(1)
            continue
        plain_chars.append(ch)

    return "".join(plain_chars), dict(marks_at)


def apply_stress_mark(surface: str, stress_idx: int, mark: str = "'") -> str:
    """Render `surface` with `mark` right after `stress_idx` (ASCII `'` by default for display)."""
    if stress_idx < 0 or stress_idx >= len(surface):
        return surface
    return surface[: stress_idx + 1] + mark + surface[stress_idx + 1 :]


def validate_item(item: dict) -> list[str]:
    """Return a list of schema/linguistic validation error messages (empty list == valid)."""
    errs: list[str] = []
    item_id = item.get("id", "<missing-id>")

    for req in ("id", "suite", "text", "targets"):
        if req not in item:
            errs.append(f"{item_id}: missing required field '{req}'")
    if errs:
        return errs

    suite = item["suite"]
    if suite not in SUITES:
        errs.append(f"{item_id}: unknown suite '{suite}'")

    text = item["text"]
    if not isinstance(text, str) or not text.strip():
        errs.append(f"{item_id}: empty text")
    if ACUTE in text or GRAVE in text:
        errs.append(f"{item_id}: raw stress mark found inside plain text")

    if suite in PAIRED_SUITES and not item.get("pair_id"):
        errs.append(f"{item_id}: suite '{suite}' requires non-empty 'pair_id'")

    targets = item["targets"]
    if not isinstance(targets, list) or len(targets) == 0:
        errs.append(f"{item_id}: 'targets' must be a non-empty list")
        return errs

    seen_spans: set[tuple[int, int]] = set()
    for ti, tgt in enumerate(targets):
        for req in ("start", "end", "surface", "valid_stresses", "kind"):
            if req not in tgt:
                errs.append(f"{item_id}[{ti}]: missing target field '{req}'")
                continue
        if "start" not in tgt or "end" not in tgt or "surface" not in tgt:
            continue
        st, en, surf = tgt["start"], tgt["end"], tgt["surface"]
        if not (isinstance(st, int) and isinstance(en, int) and 0 <= st < en <= len(text)):
            errs.append(f"{item_id}[{ti}]: invalid span ({st}, {en}) for text len {len(text)}")
            continue
        if text[st:en] != surf:
            errs.append(f"{item_id}[{ti}]: span text '{text[st:en]}' != surface '{surf}'")
        if (st, en) in seen_spans:
            errs.append(f"{item_id}[{ti}]: duplicate target span ({st}, {en})")
        seen_spans.add((st, en))

        kind = tgt.get("kind")
        if kind not in VALID_KINDS:
            errs.append(f"{item_id}[{ti}]: unknown kind '{kind}'")

        vs = tgt.get("valid_stresses", [])
        if not isinstance(vs, list) or len(vs) == 0:
            errs.append(f"{item_id}[{ti}]: 'valid_stresses' must be non-empty list")
            continue
        if len(set(vs)) != len(vs) or vs != sorted(vs):
            errs.append(f"{item_id}[{ti}]: 'valid_stresses' must be sorted and unique: {vs}")

        v_idxs = set(vowel_indices(surf))
        for idx in vs:
            if idx == -1:
                if len(vs) != 1:
                    errs.append(f"{item_id}[{ti}]: -1 (unstressed) cannot be combined with vowel indices: {vs}")
            elif idx not in v_idxs:
                errs.append(f"{item_id}[{ti}]: valid_stress {idx} is not a Ukrainian vowel in '{surf}' (vowels={sorted(v_idxs)})")

        if suite in HOMOGRAPH_SUITES and len(vs) != 1:
            errs.append(f"{item_id}[{ti}]: homograph suite '{suite}' forbids doublets (got valid_stresses={vs})")

        dis = tgt.get("disallowed_stresses", [])
        for idx in dis:
            if idx not in v_idxs:
                errs.append(f"{item_id}[{ti}]: disallowed_stress {idx} is not a vowel in '{surf}'")
            if idx in vs:
                errs.append(f"{item_id}[{ti}]: stress {idx} in both valid and disallowed for '{surf}'")

        req_s = tgt.get("required_stresses")
        if req_s is not None:
            if "-" not in surf:
                errs.append(f"{item_id}[{ti}]: required_stresses only allowed on hyphenated compounds, got '{surf}'")
            elif not isinstance(req_s, list) or len(req_s) < 2 or req_s != sorted(set(req_s)):
                errs.append(f"{item_id}[{ti}]: required_stresses must be sorted unique list len>=2: {req_s}")
            else:
                for idx in req_s:
                    if idx not in v_idxs:
                        errs.append(f"{item_id}[{ti}]: required_stress {idx} is not a vowel in '{surf}'")

    return errs


def validate_dataset(items: list[dict], check_min_support: bool = True) -> list[str]:
    """Validate an entire dataset (item-level + cross-item pair/balance/uniqueness invariants)."""
    errs: list[str] = []
    ids: Counter[str] = Counter()
    pairs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    homo_senses: dict[tuple[str, str], Counter[tuple[int, ...]]] = defaultdict(Counter)

    for it in items:
        errs.extend(validate_item(it))
        ids[it.get("id", "")] += 1
        suite = it.get("suite", "")
        if suite in PAIRED_SUITES and it.get("pair_id"):
            pairs[(suite, it["pair_id"])].append(it)
        if suite in HOMOGRAPH_SUITES:
            for tgt in it.get("targets", []):
                if tgt.get("kind") in ("lex_homograph", "gram_homograph"):
                    form = canonical_lower(tgt["surface"])
                    homo_senses[(suite, form)][tuple(tgt["valid_stresses"])] += 1

    for iid, cnt in ids.items():
        if cnt > 1:
            errs.append(f"Duplicate item id '{iid}' ({cnt} times)")

    for (suite, pid), group in pairs.items():
        if len(group) < 2:
            errs.append(f"{suite} pair_id '{pid}': expected >=2 items, got {len(group)}")
            continue
        # Ensure contrasting stresses within each pair
        primary_stresses = {
            tuple(it["targets"][0]["valid_stresses"])
            for it in group
            if it.get("targets")
        }
        if len(primary_stresses) < 2:
            errs.append(f"{suite} pair_id '{pid}': items do not contrast in stress ({primary_stresses})")

    if check_min_support:
        for (suite, form), scounts in homo_senses.items():
            if len(scounts) < 2:
                errs.append(f"{suite} form '{form}': only 1 sense present ({dict(scounts)})")
            for sense, cnt in scounts.items():
                if cnt < 2:
                    errs.append(f"{suite} form '{form}' sense {sense}: support {cnt} < 2 (no n=1 classes allowed)")

    return errs


def load_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    items = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def save_jsonl(path: str | Path, items: Iterable[dict]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
            n += 1
    return n


def build_dev500(items: list[dict], seed: int = 2026) -> list[dict]:
    """Deterministically build a stratified dev-500 subset preserving intact pair_ids."""
    rng = random.Random(seed)
    by_suite: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_suite[it["suite"]].append(it)

    selected: list[dict] = []
    for suite in SUITES:
        pool = by_suite.get(suite, [])
        quota = DEV500_QUOTAS[suite]
        if len(pool) <= quota:
            selected.extend(pool)
            continue
        if suite in PAIRED_SUITES:
            groups: dict[str, list[dict]] = defaultdict(list)
            for it in pool:
                groups[it["pair_id"]].append(it)
            pids = sorted(groups.keys())
            rng.shuffle(pids)
            taken = 0
            for pid in pids:
                g = groups[pid]
                if taken + len(g) <= quota or taken == 0:
                    selected.extend(g)
                    taken += len(g)
                if taken >= quota:
                    break
        else:
            pool_copy = list(pool)
            rng.shuffle(pool_copy)
            selected.extend(pool_copy[:quota])

    return selected


def compute_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(data_dir: str | Path, out_path: str | Path | None = None) -> dict[str, str]:
    d = Path(data_dir)
    manifest = {}
    for p in sorted(d.glob("*.jsonl")):
        manifest[p.name] = compute_sha256(p)
    target = Path(out_path) if out_path else (d / "manifest.sha256")
    lines = [f"{digest}  {name}\n" for name, digest in manifest.items()]
    target.write_text("".join(lines), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Validate UK-StressBench v1 JSONL file(s)")
    ap.add_argument("paths", nargs="+", help="JSONL file(s) to validate")
    ap.add_argument("--no-min-support", action="store_true", help="Skip >=2 support check per homograph sense")
    args = ap.parse_args()

    all_items: list[dict] = []
    for p in args.paths:
        all_items.extend(load_jsonl(p))
    errors = validate_dataset(all_items, check_min_support=not args.no_min_support)
    if errors:
        print(f"VALIDATION FAILED ({len(errors)} errors):")
        for e in errors[:50]:
            print("  -", e)
        raise SystemExit(1)
    suite_counts = Counter(it["suite"] for it in all_items)
    print(f"VALIDATION OK: {len(all_items)} items across {len(suite_counts)} suites: {dict(suite_counts)}")
