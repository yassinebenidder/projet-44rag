import unittest
from types import SimpleNamespace

from evaluate import (average_stage_timings, build_run_manifest, calibration_notice,
                      claim_faithfulness, compare_run_manifests, retrieval_metrics)


class RetrievalMetricsTests(unittest.TestCase):
    def test_recall_precision_and_mrr_use_ranked_relevance(self):
        records = [
            {"relevant": [True, False, False, False, False], "rank": 1},
            {"relevant": [False, True, True, False, False], "rank": 2},
            {"relevant": [False, False, False, False, False], "rank": None},
        ]

        metrics = retrieval_metrics(records)

        self.assertAlmostEqual(metrics["recall@1"], 1 / 3)
        self.assertAlmostEqual(metrics["recall@3"], 2 / 3)
        self.assertAlmostEqual(metrics["recall@5"], 2 / 3)
        self.assertAlmostEqual(metrics["precision@1"], 1 / 3)
        self.assertAlmostEqual(metrics["precision@3"], 1 / 3)
        self.assertAlmostEqual(metrics["precision@5"], 1 / 5)
        self.assertAlmostEqual(metrics["mrr"], (1 + 1 / 2) / 3)

    def test_empty_dataset_returns_none_instead_of_fabricated_zero(self):
        metrics = retrieval_metrics([])

        self.assertEqual(set(metrics), {"recall@1", "precision@1", "recall@3", "precision@3",
                                        "recall@5", "precision@5", "mrr"})
        self.assertTrue(all(value is None for value in metrics.values()))

    def test_calibration_notice_marks_small_same_set_results_as_exploratory(self):
        notice = calibration_notice(20, 4)

        self.assertIn("Seuil exploratoire uniquement", notice)
        self.assertIn("même jeu", notice)
        self.assertIn("Échantillon réduit", notice)

    def test_calibration_notice_does_not_claim_to_validate_external_performance(self):
        notice = calibration_notice(100, 30)

        self.assertIn("ne prédit pas la performance", notice)
        self.assertNotIn("Échantillon réduit", notice)

    def test_claim_faithfulness_counts_claims_not_whole_sentences(self):
        sentences = [{"status": "partiellement soutenue", "claims": [
            {"status": "soutenue"}, {"status": "non soutenue"},
        ]}, {"status": "mal attribuée", "claims": [
            {"status": "mal attribuée"},
        ]}]

        self.assertAlmostEqual(claim_faithfulness(sentences), 2 / 3)
        self.assertIsNone(claim_faithfulness([]))

    def test_stage_timings_average_only_recorded_values(self):
        records = [
            {"timings": {"traduction": 1.0, "recherche": 2.0, "reranking": 3.0},
             "t_llm": 4.0, "modes": {"verif": {"t_verify": 5.0}}},
            {"timings": {"traduction": 3.0, "recherche": 4.0, "reranking": 5.0},
             "t_llm": 6.0, "modes": {"verif": {"t_verify": 7.0}}},
        ]

        timings = average_stage_timings(records, "verif")

        self.assertEqual(timings["traduction"], 2.0)
        self.assertEqual(timings["recherche dense + BM25"], 3.0)
        self.assertEqual(timings["reranking"], 4.0)
        self.assertEqual(timings["génération LLM"], 5.0)
        self.assertEqual(timings["vérification NLI"], 6.0)

    def test_missing_stage_timings_remain_unavailable(self):
        timings = average_stage_timings([{}], "verif")

        self.assertIsNone(timings["traduction"])
        self.assertIsNone(timings["vérification NLI"])

    def test_resume_manifest_detects_model_question_and_code_mismatches(self):
        previous = {"document": "doc", "questions_sha256": "old", "llm_model": "old", "code_sha256": {}}
        expected = {"document": "doc", "questions_sha256": "new", "llm_model": "new", "code_sha256": {"x": "y"}}

        self.assertEqual(compare_run_manifests(previous, expected),
                         ["questions_sha256", "llm_model", "code_sha256"])

    def test_manifest_records_question_and_code_fingerprints(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp_dir:
            questions_file = Path(temp_dir) / "questions.json"
            questions_file.write_text("[]", encoding="utf-8")
            args = SimpleNamespace(doc="doc", questions=str(questions_file), mode_recherche="rapide")
            config = SimpleNamespace(PROFIL="leger", LLM_MODEL="qwen-test", RERANK_MODEL="reranker-test")
            generate = SimpleNamespace(REFUS_SEUIL=0.1)

            manifest = build_run_manifest(args, [{"id": "q1"}], config, generate)

        self.assertEqual(manifest["question_ids"], ["q1"])
        self.assertEqual(len(manifest["questions_sha256"]), 64)
        self.assertEqual(set(manifest["code_sha256"]), {
            "app.py", "config.py", "evaluate.py", "generate.py", "ingest_generic.py", "llm.py",
            "models.py", "query_utils.py", "ranking_utils.py", "retrieval.py", "store.py", "verify.py",
        })
        self.assertEqual(manifest["python_version"], __import__("sys").version.split()[0])
        self.assertEqual(len(manifest["requirements_lock_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
