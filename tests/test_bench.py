#!/usr/bin/env python3
"""Unit tests for UK-StressBench v1 schema, evaluator, anti-cheat, doublets, Macro-F1, and leakage."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uk_stressbench.check_leakage import check_leakage
from uk_stressbench.eval import evaluate_predictions
from uk_stressbench.schema import ACUTE, build_dev500, validate_dataset


def _make_sample_items() -> list[dict]:
    return [
        # Pair 1: замку (4 items = 2 per sense for balanced min_support=2)
        {
            "id": "h1a", "suite": "head_homographs", "subtype": "lex_minimal_pair", "pair_id": "p_zamku_1",
            "text": "Стіни старого замку стояли високо.",
            "targets": [{"start": 14, "end": 19, "surface": "замку", "valid_stresses": [1], "disallowed_stresses": [4], "kind": "lex_homograph"}],
        },
        {
            "id": "h1b", "suite": "head_homographs", "subtype": "lex_minimal_pair", "pair_id": "p_zamku_1",
            "text": "Ключ застряг у замку вхідних дверей.",
            "targets": [{"start": 15, "end": 20, "surface": "замку", "valid_stresses": [4], "disallowed_stresses": [1], "kind": "lex_homograph"}],
        },
        {
            "id": "h2a", "suite": "head_homographs", "subtype": "lex_minimal_pair", "pair_id": "p_zamku_2",
            "text": "Екскурсія до середньовічного замку тривала годину.",
            "targets": [{"start": 29, "end": 34, "surface": "замку", "valid_stresses": [1], "disallowed_stresses": [4], "kind": "lex_homograph"}],
        },
        {
            "id": "h2b", "suite": "head_homographs", "subtype": "lex_minimal_pair", "pair_id": "p_zamku_2",
            "text": "Майстер швидко полагодив механізм замку.",
            "targets": [{"start": 34, "end": 39, "surface": "замку", "valid_stresses": [4], "disallowed_stresses": [1], "kind": "lex_homograph"}],
        },
        # Suite 5: normative doublet + unambiguous + clitic
        {
            "id": "u1", "suite": "unambig_and_morph", "subtype": "news", "domain": "news",
            "text": "Ця помилка завжди помітна.",
            "targets": [
                {"start": 3, "end": 10, "surface": "помилка", "valid_stresses": [1, 3], "kind": "doublet"},
                {"start": 11, "end": 17, "surface": "завжди", "valid_stresses": [1, 5], "kind": "doublet"},
                {"start": 18, "end": 25, "surface": "помітна", "valid_stresses": [3], "kind": "unambig"},
            ],
        },
        # Suite 3: short phrase
        {
            "id": "s1", "suite": "short_phrases", "subtype": "legal_title", "domain": "legal",
            "text": "Договір найму",
            "targets": [{"start": 8, "end": 13, "surface": "найму", "valid_stresses": [1], "disallowed_stresses": [4], "kind": "lex_homograph"}],
        },
    ]


class TestUKStressBenchV1(unittest.TestCase):
    def test_schema_validation_passes_and_catches_bugs(self):
        items = _make_sample_items()
        self.assertEqual(validate_dataset(items), [])

        # Doublet inside homograph suite must fail!
        bad = json.loads(json.dumps(items))
        bad[0]["targets"][0]["valid_stresses"] = [1, 4]
        errs = validate_dataset(bad)
        self.assertTrue(any("forbids doublets" in e for e in errs))

        # Non-vowel stress index must fail!
        bad2 = json.loads(json.dumps(items))
        bad2[0]["targets"][0]["valid_stresses"] = [0]  # 'з'
        errs2 = validate_dataset(bad2)
        self.assertTrue(any("not a Ukrainian vowel" in e for e in errs2))

    def test_perfect_single_stress_and_doublet_acceptance(self):
        items = _make_sample_items()
        preds = {
            "h1a": f"Стіни старого за{ACUTE}мку стояли високо.",
            "h1b": f"Ключ застряг у замку{ACUTE} вхідних дверей.",
            "h2a": f"Екскурсія до середньовічного за{ACUTE}мку тривала годину.",
            "h2b": f"Майстер швидко полагодив механізм замку{ACUTE}.",
            # Choose variant 1 for помилка (по'милка) and variant 2 for завжди (завжди') — both valid!
            "u1": f"Ця по{ACUTE}милка завжди{ACUTE} помі{ACUTE}тна.",
            "s1": f"Договір на{ACUTE}йму",
        }
        res = evaluate_predictions(items, preds)
        self.assertEqual(res["composite_score"], 100.0)
        self.assertEqual(res["total_multi_stress_violations"], 0)
        self.assertEqual(res["suites"]["head_homographs"]["macro_f1"], 100.0)
        self.assertEqual(res["suites"]["head_homographs"]["strict_pair_acc"], 100.0)
        self.assertEqual(res["suites"]["unambig_and_morph"]["doublet_acc"], 100.0)
        self.assertEqual(res["suites"]["unambig_and_morph"]["sentence_acc"], 100.0)

    def test_anti_cheat_multi_stress_rejected(self):
        items = _make_sample_items()
        # Cheater outputs BOTH stresses on замку and помилка!
        preds = {
            "h1a": f"Стіни старого за{ACUTE}мку{ACUTE} стояли високо.",
            "h1b": f"Ключ застряг у за{ACUTE}мку{ACUTE} вхідних дверей.",
            "h2a": f"Екскурсія до середньовічного за{ACUTE}мку{ACUTE} тривала годину.",
            "h2b": f"Майстер швидко полагодив механізм за{ACUTE}мку{ACUTE}.",
            "u1": f"Ця по{ACUTE}ми{ACUTE}лка за{ACUTE}вжди помі{ACUTE}тна.",
            "s1": f"Договір на{ACUTE}йму",
        }
        res = evaluate_predictions(items, preds, allow_multi_stress=False)
        self.assertEqual(res["total_multi_stress_violations"], 5)
        self.assertEqual(res["suites"]["head_homographs"]["macro_f1"], 0.0)
        self.assertEqual(res["suites"]["head_homographs"]["strict_pair_acc"], 0.0)
        self.assertEqual(res["suites"]["unambig_and_morph"]["doublet_acc"], 50.0)  # помилка rejected, завжди ok

    def test_strict_pair_accuracy_punishes_majority_prior(self):
        items = _make_sample_items()
        # Always predicts sense [1] (за'мку) -> 50% target acc, 0% strict pair acc!
        preds = {
            "h1a": f"Стіни старого за{ACUTE}мку стояли високо.",
            "h1b": f"Ключ застряг у за{ACUTE}мку вхідних дверей.",
            "h2a": f"Екскурсія до середньовічного за{ACUTE}мку тривала годину.",
            "h2b": f"Майстер швидко полагодив механізм за{ACUTE}мку.",
            "u1": f"Ця поми{ACUTE}лка за{ACUTE}вжди помі{ACUTE}тна.",
            "s1": f"Договір на{ACUTE}йму",
        }
        res = evaluate_predictions(items, preds)
        self.assertEqual(res["suites"]["head_homographs"]["target_acc"], 50.0)
        self.assertEqual(res["suites"]["head_homographs"]["strict_pair_acc"], 0.0)
        self.assertAlmostEqual(res["suites"]["head_homographs"]["macro_f1"], 33.33, places=2)

    def test_strict_alignment_forbids_text_mutation(self):
        items = _make_sample_items()
        preds = {it["id"]: it["text"] for it in items}
        preds["s1"] = "Договір іншого слова"
        with self.assertRaises(ValueError):
            evaluate_predictions(items, preds)

    def test_leakage_checker_detects_exact_and_6gram(self):
        items = _make_sample_items()
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
            f.write(json.dumps({"text": "Екскурсія до середньовічного замку тривала годину."}, ensure_ascii=False) + "\n")
            f.write(json.dumps({"text": "Вчора ключ застряг у замку вхідних дверей квартири."}, ensure_ascii=False) + "\n")
            cp = Path(f.name)
        res = check_leakage(items, [cp], ngram_n=6)
        self.assertEqual(res["exact_leaks"], 1)
        self.assertGreaterEqual(res["ngram_leaks"], 2)

    def test_dev500_preserves_pairs(self):
        items = _make_sample_items()
        dev = build_dev500(items)
        self.assertEqual(len(dev), len(items))

    def test_hyphenated_compound_allows_one_stress_per_part(self):
        from uk_stressbench.eval import score_target
        # бі'знес-пла'н: 1 stress per hyphen part -> valid (not multi-stress!)
        ok, mv, _ = score_target("бізнес-план", [9], [1, 9], allow_multi_stress=False)
        self.assertTrue(ok)
        self.assertFalse(mv)
        # Two stresses inside ONE part (бі'зне'с-план) -> multi_stress violation!
        ok2, mv2, _ = score_target("бізнес-план", [9], [1, 4], allow_multi_stress=False)
        self.assertFalse(ok2)
        self.assertTrue(mv2)



    def test_dual_stress_hyphenated_compound_requires_both(self):
        items = [
            {
                "id": "o1", "suite": "oov_names_neologisms", "subtype": "compounds_hyphens",
                "text": "Вона опанувала інтернет-банкінг швидко.",
                "targets": [{
                    "start": 15, "end": 31, "surface": "інтернет-банкінг",
                    "valid_stresses": [10], "required_stresses": [6, 10], "kind": "compound",
                }],
            },
        ]
        # Both parts stressed -> PASS, 0 multi_stress_violations
        ok_res = evaluate_predictions(items, {"o1": f"Вона опанувала інтерне{ACUTE}т-ба{ACUTE}нкінг швидко."})
        self.assertEqual(ok_res["suites"]["oov_names_neologisms"]["target_acc"], 100.0)
        self.assertEqual(ok_res["total_multi_stress_violations"], 0)
        # Only one part stressed -> FAIL
        bad_res = evaluate_predictions(items, {"o1": f"Вона опанувала інтернет-ба{ACUTE}нкінг швидко."})
        self.assertEqual(bad_res["suites"]["oov_names_neologisms"]["target_acc"], 0.0)

    def test_shipped_sealed_dataset_validates_zero_errors(self):
        from uk_stressbench.schema import load_jsonl
        full = load_jsonl(ROOT / "data" / "uk_stressbench_v1.jsonl")
        dev = load_jsonl(ROOT / "data" / "uk_stressbench_v1_dev500.jsonl")
        self.assertEqual(len(full), 2921)
        self.assertEqual(len(dev), 500)
        self.assertEqual(validate_dataset(full, check_min_support=True), [])
        self.assertEqual(validate_dataset(dev, check_min_support=False), [])


if __name__ == "__main__":
    unittest.main()
