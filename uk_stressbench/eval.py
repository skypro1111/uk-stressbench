#!/usr/bin/env python3
"""Model-agnostic evaluator for UK-StressBench v1.

Zero UNLP bugs:
  - Normative doublets (`valid_stresses: [i, j]`): any single valid stress is accepted.
  - Anti-cheat Single-Stress TTS Mode (default): >1 stress on a word = `multi_stress_violation` (rejected!).
  - Strict character alignment: zero silent sentence drops.
  - Clean Macro-F1 (minimum balanced support), Strict Pair Accuracy, Clean Word & Sentence Acc,
    seeded 95% bootstrap CIs (n=1000), composite UK-StressBench score, and per-suite error dumps.

Usage examples:
  # Evaluate a pre-generated JSONL of predictions ({id, pred_text})
  python eval.py --bench data/uk_stressbench_v1.jsonl --adapter jsonl --preds preds.jsonl

  # Evaluate a Stressor checkpoint directly
  python eval.py --bench data/uk_stressbench_v1.jsonl --adapter lilstressor --model skypro1111/lilstressor-uk
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import subprocess

from uk_stressbench.schema import (  # noqa: E402
    ACUTE,
    HOMOGRAPH_SUITES,
    PAIRED_SUITES,
    SUITES,
    apply_stress_mark,
    canonical_lower,
    load_jsonl,
    strip_and_extract_stresses,
    vowel_indices,
)

COMPOSITE_WEIGHTS: dict[str, float] = {
    "head_homographs": 0.25,
    "longtail_homographs": 0.15,
    "short_phrases": 0.15,
    "discourse_cross_sent": 0.15,
    "unambig_and_morph": 0.12,
    "oov_names_neologisms": 0.10,
    "robustness_noise": 0.08,
}


def score_target(
    surface: str,
    valid_stresses: list[int],
    pred_positions: list[int],
    allow_multi_stress: bool = False,
    required_stresses: list[int] | None = None,
) -> tuple[bool, bool, str]:
    """Score one target token.

    For hyphenated two-part compounds (e.g. `ві'це-прем'є'р`, `бі'знес-пла'н`, `яскра'во-жо'втий`),
    each hyphen-separated component may carry at most 1 stress; `multi_stress_violation` fires only
    when >1 stress mark appears inside the SAME non-hyphen component.

    Returns:
      (is_correct, is_multi_stress_violation, error_reason)
    """
    # Check multi-stress per hyphen-separated component
    if "-" in surface:
        comp_bounds: list[tuple[int, int]] = []
        s0 = 0
        for ci, ch in enumerate(surface):
            if ch == "-":
                comp_bounds.append((s0, ci))
                s0 = ci + 1
        comp_bounds.append((s0, len(surface)))
        comp_counts = [sum(1 for p in pred_positions if lo <= p < hi) for lo, hi in comp_bounds]
        is_multi = any(c > 1 for c in comp_counts)
    else:
        is_multi = len(pred_positions) > 1

    if is_multi and not allow_multi_stress:
        return False, True, f"multi_stress({pred_positions})"

    if valid_stresses == [-1]:
        ok = len(pred_positions) == 0
        return ok, is_multi, "" if ok else f"expected_unstressed_got({pred_positions})"

    v_idxs = vowel_indices(surface)
    # Standard Ukrainian convention: monosyllables need not carry an explicit mark
    if len(v_idxs) == 1 and v_idxs[0] in valid_stresses:
        if len(pred_positions) == 0 or (len(pred_positions) == 1 and pred_positions[0] == v_idxs[0]):
            return True, is_multi, ""
        return False, is_multi, f"bad_monosyllable({pred_positions})"

    if len(pred_positions) == 0:
        return False, is_multi, "missing_stress"

    if required_stresses:
        ok = sorted(pred_positions) == sorted(required_stresses)
        return ok, is_multi, "" if ok else f"wrong_compound_stress({pred_positions}_vs_{required_stresses})"

    if allow_multi_stress:
        ok = any(p in valid_stresses for p in pred_positions)
        return ok, is_multi, "" if ok else f"wrong_stress({pred_positions}_vs_{valid_stresses})"

    if "-" in surface:
        # For hyphenated compounds: require the component containing valid_stresses to have the exact valid stress
        ok = any(p in valid_stresses for p in pred_positions)
        return ok, False, "" if ok else f"wrong_stress({pred_positions}_vs_{valid_stresses})"

    ok = pred_positions[0] in valid_stresses
    return ok, False, "" if ok else f"wrong_stress({pred_positions[0]}_vs_{valid_stresses})"


def bootstrap_ci(
    values: list[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return 95% percentile bootstrap CI (lo, hi) in [0, 1]."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return lo, hi


def compute_clean_macro_f1(
    records: list[dict],
    min_sense_support: int = 1,
) -> dict:
    """Compute Clean Homograph Macro-F1 over target records.

    Each record: {form, gold_sense: tuple[int,...], pred_pos: list[int], is_multi: bool, ok: bool}.
    """
    by_form: dict[str, dict[tuple[int, ...], list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_form[r["form"]][r["gold_sense"]].append(r)

    form_f1s: dict[str, float] = {}
    perfect = 0
    for form, sense_map in sorted(by_form.items()):
        eligible = {s: rs for s, rs in sense_map.items() if len(rs) >= min_sense_support}
        if len(eligible) < 2:
            continue
        f1s = []
        for s, rs in eligible.items():
            s_set = set(s)
            tp = sum(1 for r in rs if r["ok"])
            fn = len(rs) - tp
            # FP: another sense predicted a clean single stress that lands inside s_set
            fp = 0
            for s_other, rs_other in eligible.items():
                if s_other == s:
                    continue
                for r in rs_other:
                    if not r["is_multi"] and len(r["pred_pos"]) == 1 and r["pred_pos"][0] in s_set:
                        fp += 1
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            f1s.append(f1)
        mf1 = sum(f1s) / len(f1s)
        form_f1s[form] = mf1
        if mf1 > 0.9999:
            perfect += 1

    vals = list(form_f1s.values())
    mean_f1 = (sum(vals) / len(vals)) if vals else 0.0
    lo, hi = bootstrap_ci(vals) if vals else (0.0, 0.0)
    return {
        "macro_f1": mean_f1,
        "ci95": [lo, hi],
        "n_forms": len(vals),
        "perfect_forms": perfect,
        "per_form_f1": form_f1s,
    }


def evaluate_predictions(
    items: list[dict],
    predictions: dict[str, str],
    mark: str = "auto",
    allow_multi_stress: bool = False,
    min_sense_support: int = 1,
    n_boot: int = 1000,
) -> dict:
    """Evaluate `predictions` ({item_id -> stressed_text}) against UK-StressBench v1 `items`."""
    missing_ids = [it["id"] for it in items if it["id"] not in predictions]
    if missing_ids:
        raise ValueError(f"Missing predictions for {len(missing_ids)} items (first 5: {missing_ids[:5]})")

    suite_target_ok: dict[str, list[float]] = defaultdict(list)
    suite_sent_ok: dict[str, list[float]] = defaultdict(list)
    suite_multi_viol: dict[str, int] = defaultdict(int)
    suite_doublet_ok: dict[str, list[float]] = defaultdict(list)
    suite_unambig_ok: dict[str, list[float]] = defaultdict(list)
    suite_subtype_ok: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    suite_domain_ok: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    suite_pairs: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    suite_pair_subtype: dict[str, dict[str, str]] = defaultdict(dict)
    suite_homo_records: dict[str, list[dict]] = defaultdict(list)
    suite_errors: dict[str, list[dict]] = defaultdict(list)

    alignment_errors: list[str] = []

    for it in items:
        iid = it["id"]
        suite = it["suite"]
        subtype = it.get("subtype", "default")
        domain = it.get("domain", "general")
        ref_text = it["text"]
        pred_raw = predictions[iid]
        plain_pred, marks_at = strip_and_extract_stresses(pred_raw, mark=mark)

        if plain_pred != ref_text:
            alignment_errors.append(f"{iid}: stripped prediction text != reference text")
            continue

        item_all_ok = True
        for tgt in it["targets"]:
            st, en = tgt["start"], tgt["end"]
            surf = tgt["surface"]
            vs = tgt["valid_stresses"]
            kind = tgt["kind"]

            # Collect all stress positions falling inside [st, en)
            pred_pos: list[int] = []
            for p_idx in range(st, en):
                cnts = marks_at.get(p_idx)
                if cnts:
                    pred_pos.extend([p_idx - st] * len(cnts))

            req_s = tgt.get("required_stresses")
            ok, is_multi, reason = score_target(
                surf, vs, pred_pos,
                allow_multi_stress=allow_multi_stress,
                required_stresses=req_s,
            )
            if is_multi:
                suite_multi_viol[suite] += 1
            if not ok:
                item_all_ok = False
                suite_errors[suite].append({
                    "id": iid,
                    "subtype": subtype,
                    "domain": domain,
                    "surface": surf,
                    "gold": [apply_stress_mark(surf, i) for i in vs],
                    "pred": [apply_stress_mark(surf, i) for i in pred_pos] if pred_pos else ["<unstressed>"],
                    "reason": reason,
                    "text": ref_text,
                })

            f_ok = 1.0 if ok else 0.0
            suite_target_ok[suite].append(f_ok)
            suite_subtype_ok[suite][subtype].append(f_ok)
            suite_domain_ok[suite][domain].append(f_ok)

            if kind == "doublet" or len(vs) > 1:
                suite_doublet_ok[suite].append(f_ok)
            elif kind == "unambig":
                suite_unambig_ok[suite].append(f_ok)

            if suite in HOMOGRAPH_SUITES and kind in ("lex_homograph", "gram_homograph"):
                suite_homo_records[suite].append({
                    "form": canonical_lower(surf),
                    "gold_sense": tuple(vs),
                    "pred_pos": pred_pos,
                    "is_multi": is_multi,
                    "ok": ok,
                })

        suite_sent_ok[suite].append(1.0 if item_all_ok else 0.0)
        if suite in PAIRED_SUITES and it.get("pair_id"):
            pid = it["pair_id"]
            suite_pairs[suite][pid].append(item_all_ok)
            suite_pair_subtype[suite][pid] = subtype

    if alignment_errors:
        raise ValueError(
            f"Strict alignment failed on {len(alignment_errors)} items (zero silent drops allowed). "
            f"First 5: {alignment_errors[:5]}"
        )

    suites_out: dict[str, dict] = {}
    for suite in SUITES:
        t_vals = suite_target_ok.get(suite)
        if not t_vals:
            continue
        s_vals = suite_sent_ok[suite]
        t_acc = sum(t_vals) / len(t_vals)
        t_ci = bootstrap_ci(t_vals, n_boot=n_boot)
        s_acc = sum(s_vals) / len(s_vals)
        s_ci = bootstrap_ci(s_vals, n_boot=n_boot)

        entry: dict = {
            "n_items": len(s_vals),
            "n_targets": len(t_vals),
            "target_acc": round(t_acc * 100, 2),
            "target_acc_ci95": [round(t_ci[0] * 100, 2), round(t_ci[1] * 100, 2)],
            "sentence_acc": round(s_acc * 100, 2),
            "sentence_acc_ci95": [round(s_ci[0] * 100, 2), round(s_ci[1] * 100, 2)],
            "multi_stress_violations": suite_multi_viol.get(suite, 0),
        }

        if suite_unambig_ok.get(suite):
            u = suite_unambig_ok[suite]
            entry["unambig_acc"] = round(sum(u) / len(u) * 100, 2)
        if suite_doublet_ok.get(suite):
            d = suite_doublet_ok[suite]
            entry["doublet_acc"] = round(sum(d) / len(d) * 100, 2)

        if suite in PAIRED_SUITES and suite_pairs.get(suite):
            p_vals = [1.0 if all(flags) else 0.0 for flags in suite_pairs[suite].values()]
            p_acc = sum(p_vals) / len(p_vals)
            p_ci = bootstrap_ci(p_vals, n_boot=n_boot)
            entry["strict_pair_acc"] = round(p_acc * 100, 2)
            entry["strict_pair_acc_ci95"] = [round(p_ci[0] * 100, 2), round(p_ci[1] * 100, 2)]
            entry["n_pairs"] = len(p_vals)
            entry["pairs_correct"] = int(sum(p_vals))

            by_sub: dict[str, list[float]] = defaultdict(list)
            for pid, flags in suite_pairs[suite].items():
                by_sub[suite_pair_subtype[suite][pid]].append(1.0 if all(flags) else 0.0)
            entry["pair_by_subtype"] = {
                k: {"acc": round(sum(v) / len(v) * 100, 2), "correct": int(sum(v)), "total": len(v)}
                for k, v in sorted(by_sub.items())
            }

        if suite in HOMOGRAPH_SUITES and suite_homo_records.get(suite):
            mf = compute_clean_macro_f1(suite_homo_records[suite], min_sense_support=min_sense_support)
            entry["macro_f1"] = round(mf["macro_f1"] * 100, 2)
            entry["macro_f1_ci95"] = [round(mf["ci95"][0] * 100, 2), round(mf["ci95"][1] * 100, 2)]
            entry["n_forms"] = mf["n_forms"]
            entry["perfect_forms"] = mf["perfect_forms"]

        if len(suite_subtype_ok[suite]) > 1:
            entry["by_subtype"] = {
                k: round(sum(v) / len(v) * 100, 2)
                for k, v in sorted(suite_subtype_ok[suite].items())
            }
        if len(suite_domain_ok[suite]) > 1:
            entry["by_domain"] = {
                k: round(sum(v) / len(v) * 100, 2)
                for k, v in sorted(suite_domain_ok[suite].items())
            }

        suites_out[suite] = entry

    # Composite UK-StressBench Score (renormalized over present suites)
    weighted_sum = 0.0
    weight_total = 0.0
    for suite, w in COMPOSITE_WEIGHTS.items():
        if suite not in suites_out:
            continue
        e = suites_out[suite]
        if suite in HOMOGRAPH_SUITES:
            axis = 0.5 * e.get("macro_f1", e["target_acc"]) + 0.5 * e.get("strict_pair_acc", e["target_acc"])
        elif suite == "discourse_cross_sent":
            axis = e.get("strict_pair_acc", e["target_acc"])
        elif suite == "unambig_and_morph":
            axis = 0.5 * e["target_acc"] + 0.5 * e["sentence_acc"]
        else:
            axis = e["target_acc"]
        weighted_sum += w * axis
        weight_total += w

    composite = round(weighted_sum / weight_total, 2) if weight_total > 0 else 0.0
    total_multi = sum(suite_multi_viol.values())
    return {
        "benchmark": "UK-StressBench-v1",
        "mode": "multi_stress_permissive" if allow_multi_stress else "single_stress_tts",
        "composite_score": composite,
        "total_items": len(items),
        "total_multi_stress_violations": total_multi,
        "suites": suites_out,
        "errors": {k: v for k, v in suite_errors.items() if v},
    }


def predict_with_cmd(items: list[dict], cmd: str) -> dict[str, str]:
    """Run an external command that reads one sentence per line on stdin and prints stressed lines on stdout."""
    payload = "\n".join(it["text"].replace("\n", " ") for it in items) + "\n"
    proc = subprocess.run(cmd, input=payload, text=True, shell=True, capture_output=True, check=True)
    lines = proc.stdout.splitlines()
    if len(lines) != len(items):
        raise ValueError(f"Command returned {len(lines)} lines for {len(items)} inputs")
    return {it["id"]: ln for it, ln in zip(items, lines)}


def predict_with_lilstressor(items: list[dict], repo_or_onnx: str, threads: int = 4) -> dict[str, str]:
    from lilstressor import OnnxStressor

    if Path(repo_or_onnx).exists():
        st = OnnxStressor(repo_or_onnx, threads=threads)
    else:
        st = OnnxStressor.from_pretrained(repo_or_onnx, threads=threads)
    return {it["id"]: st.stress(it["text"]) for it in items}


def predict_with_tinyaccent(items: list[dict], model_path: str) -> dict[str, str]:
    import tinyaccent

    acc = tinyaccent.Accentuator(model_path)
    return {it["id"]: acc.accentuate(it["text"]) for it in items}


def predict_from_jsonl(items: list[dict], preds_path: str) -> dict[str, str]:
    rows = load_jsonl(preds_path)
    out = {}
    for r in rows:
        iid = r["id"]
        out[iid] = r.get("pred_text", r.get("stressed_text", r.get("text", "")))
    return out


def predict_with_ukrainian_word_stress(items: list[dict]) -> dict[str, str]:
    from ukrainian_word_stress import Stressifier, StressSymbol

    stressifier = Stressifier(stress_symbol=StressSymbol.CombiningAcuteAccent)
    return {it["id"]: stressifier(it["text"]) for it in items}


def format_markdown(res: dict, model_name: str, top_errors: int = 0) -> str:
    lines = [
        f"## UK-StressBench v1 — `{model_name}` (`{res['mode']}`)",
        "",
        f"**Composite Score:** **{res['composite_score']:.2f}%** | "
        f"Items: `{res['total_items']}` | Multi-stress violations: `{res['total_multi_stress_violations']}`",
        "",
        "| Suite | N | Target Acc (95% CI) | Primary Extra Metric | Sent Acc | Multi-Viol |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for suite in SUITES:
        if suite not in res["suites"]:
            continue
        e = res["suites"][suite]
        ci = e["target_acc_ci95"]
        extra_parts = []
        if "macro_f1" in e:
            extra_parts.append(f"mF1 **{e['macro_f1']:.2f}%** ({e['perfect_forms']}/{e['n_forms']})")
        if "strict_pair_acc" in e:
            extra_parts.append(f"Pair **{e['strict_pair_acc']:.2f}%** ({e['pairs_correct']}/{e['n_pairs']})")
        if "unambig_acc" in e:
            extra_parts.append(f"Unamb {e['unambig_acc']:.2f}%")
        if "doublet_acc" in e:
            extra_parts.append(f"Doublet {e['doublet_acc']:.2f}%")
        extra = " / ".join(extra_parts) if extra_parts else "—"
        lines.append(
            f"| `{suite}` | {e['n_items']} | {e['target_acc']:.2f}% [{ci[0]:.1f}–{ci[1]:.1f}] | "
            f"{extra} | {e['sentence_acc']:.2f}% | {e['multi_stress_violations']} |"
        )

    if top_errors > 0 and res.get("errors"):
        lines.append("")
        lines.append("### Sample Errors")
        for suite in SUITES:
            errs = res["errors"].get(suite)
            if not errs:
                continue
            lines.append(f"\n**`{suite}` ({len(errs)} total errors, showing up to {top_errors}):**")
            for er in errs[:top_errors]:
                lines.append(
                    f"- `{er['id']}` ({er['subtype']}): `{er['surface']}` -> "
                    f"gold `{er['gold']}` vs pred `{er['pred']}` ({er['reason']}) | _{er['text'][:120]}_"
                )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate any Ukrainian word-stress model on UK-StressBench v1")
    ap.add_argument("--bench", default="data/uk_stressbench_v1.jsonl", help="Path to benchmark JSONL")
    ap.add_argument("--adapter", required=True, choices=("jsonl", "cmd", "lilstressor", "tinyaccent", "ukrainian_word_stress"))
    ap.add_argument("--preds", default="", help="Predictions JSONL path (for --adapter jsonl)")
    ap.add_argument("--cmd", default="", help="Shell command reading stdin lines -> stdout stressed lines (for --adapter cmd)")
    ap.add_argument("--model", default="", help="Model path or HF repo (for --adapter lilstressor or tinyaccent)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for ONNX Runtime")
    ap.add_argument("--mark", default="auto", choices=("auto", "acute", "plus"))
    ap.add_argument("--allow-multi-stress", action="store_true", help="Disable anti-cheat single-stress TTS enforcement")
    ap.add_argument("--name", default="", help="Display name for report")
    ap.add_argument("--top-errors", type=int, default=10)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    items = load_jsonl(args.bench)
    t0 = time.time()
    if args.adapter == "jsonl":
        if not args.preds:
            raise SystemExit("--adapter jsonl requires --preds")
        preds = predict_from_jsonl(items, args.preds)
        name = args.name or Path(args.preds).stem
    elif args.adapter == "cmd":
        if not args.cmd:
            raise SystemExit("--adapter cmd requires --cmd")
        preds = predict_with_cmd(items, args.cmd)
        name = args.name or "custom-cmd"
    elif args.adapter == "lilstressor":
        repo = args.model or "skypro1111/lilstressor-uk"
        preds = predict_with_lilstressor(items, repo, threads=args.threads)
        name = args.name or repo
    elif args.adapter == "tinyaccent":
        if not args.model:
            raise SystemExit("--adapter tinyaccent requires --model <path/to/model.tacc>")
        preds = predict_with_tinyaccent(items, args.model)
        name = args.name or Path(args.model).stem
    elif args.adapter == "ukrainian_word_stress":
        preds = predict_with_ukrainian_word_stress(items)
        name = args.name or "ukrainian-word-stress"
    else:
        raise SystemExit(f"Unsupported adapter: {args.adapter}")
    elapsed = time.time() - t0

    res = evaluate_predictions(items, preds, mark=args.mark, allow_multi_stress=args.allow_multi_stress)
    res["model"] = name
    res["eval_sec"] = round(elapsed, 2)
    md = format_markdown(res, name, top_errors=args.top_errors)
    print(md)
    print(f"\nElapsed: {elapsed:.2f}s ({elapsed / max(len(items), 1) * 1000:.2f} ms/item)")

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
