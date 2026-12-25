"""Opt-in integration checks using the actual local PDF, Chroma index and models.

Run explicitly with:
    $env:RAG_RUN_REAL_INTEGRATION='1'
    python -B -m unittest tests.test_integration_real -v
"""
import contextlib
import io
import json
import os
import pathlib
import re
import shutil
import tempfile
import time
import unittest


ROOT = pathlib.Path(__file__).parents[1]


@unittest.skipUnless(os.environ.get("RAG_RUN_REAL_INTEGRATION") == "1",
                     "set RAG_RUN_REAL_INTEGRATION=1 to run local-model integration checks")
class RealPipelineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import generate
        import store
        import verify

        cls.generate = generate
        cls.store = store
        cls.verify = verify
        cls.temp_chroma = tempfile.mkdtemp(prefix="rag-integration-chroma-")
        chroma_copy = pathlib.Path(cls.temp_chroma) / "chroma_db"
        shutil.copytree(ROOT / "chroma_db", chroma_copy)
        store.DOCS_DIR = str(ROOT / "docs")
        store.CHROMA_PATH = str(chroma_copy)
        store.client.cache_clear()
        generate._CACHE.clear()

    @classmethod
    def tearDownClass(cls):
        cls.store.client.cache_clear()
        # Chroma's Windows worker may keep its copied index files open until process exit.

    def test_01_real_pdf_ingestion_reproduces_existing_amazon_chunks_and_reuses_index(self):
        import ingest

        with tempfile.TemporaryDirectory(prefix="rag-ingest-check-") as temp_dir:
            output = pathlib.Path(temp_dir) / "chunks.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                ingest.main([str(ROOT / "docs" / "amazon" / "source.pdf"), "--output", str(output)])
            generated = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        existing = [json.loads(line) for line in
                    (ROOT / "docs" / "amazon" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        fields = ("id", "document", "zone", "article", "section", "page_start", "page_end", "context", "text")
        self.assertEqual(len(generated), 378)
        self.assertEqual(len(existing), 378)
        self.assertEqual([{key: row[key] for key in fields} for row in generated],
                         [{key: row[key] for key in fields} for row in existing])

        meta = self.store.add_document((ROOT / "docs" / "amazon" / "source.pdf").read_bytes(),
                                       "amazone_10k.pdf")
        self.assertEqual(meta["id"], "amazon")
        self.assertEqual(meta["n_chunks"], 378)

    def test_02_real_nli_distinguishes_contradiction(self):
        passage = "The notes bear interest at 0.75% per year."
        result = self.verify.verify("The notes bear interest at 1.25% per year [1].", [{"text": passage}])

        claim = result["sentences"][0]["claims"][0]
        self.assertEqual(claim["status"], "contredite")
        self.assertEqual(result["verdict"], "contredite")
        self.assertGreater(claim["contradiction_score"], claim["support"])

    def test_03_real_english_answer_has_verified_amount_and_original_page(self):
        started = time.perf_counter()
        result = self.generate.answer(
            "What aggregate principal amount of convertible notes did Amazon complete on December 4, 2026?",
            "amazon",
        )
        elapsed = time.perf_counter() - started
        self.assertIn("13", result["answer"])
        self.assertIn("aggregate principal amount", result["answer"].lower())
        refs = [int(value) for value in re.findall(r"\[(\d+)\]", result["answer"])]
        self.assertTrue(refs)
        self.assertTrue(all(1 <= ref <= len(result["passages"]) for ref in refs))
        self.assertTrue(any(result["passages"][ref - 1]["page_start"] <= 3 <=
                            result["passages"][ref - 1]["page_end"] for ref in refs))
        print("REAL_EN_ANSWER", json.dumps({"answer": result["answer"],
              "citation_pages": [result["passages"][ref - 1]["page_start"] for ref in refs]},
              ensure_ascii=False))
        print("REAL_EN_TIMINGS", json.dumps({"total": round(elapsed, 2), **result["timings"],
              "generation": result["t_llm"], "verification": result["t_verify"]}, ensure_ascii=False))

    def test_04_real_french_question_uses_translation_and_keeps_page_citation(self):
        started = time.perf_counter()
        result = self.generate.answer(
            "Quel est le montant principal total de l'émission de billets convertibles qu'Amazon a achevée le 4 décembre 2026 ?",
            "amazon",
        )
        elapsed = time.perf_counter() - started
        self.assertEqual(result["lang"], "fr")
        self.assertIn("aggregate principal amount", result["q_search"].lower())
        self.assertIn("montant principal", result["answer"].lower())
        self.assertIn("milliard", result["answer"].lower())
        self.assertIn("13", result["answer"])
        refs = [int(value) for value in re.findall(r"\[(\d+)\]", result["answer"])]
        self.assertTrue(refs)
        self.assertTrue(all(1 <= ref <= len(result["passages"]) for ref in refs))
        citation_pages = [result["passages"][ref - 1]["page_start"] for ref in refs]
        self.assertTrue(any(result["passages"][ref - 1]["page_start"] <= 3 <=
                            result["passages"][ref - 1]["page_end"] for ref in refs))
        print("REAL_FR_ANSWER", json.dumps({"answer": result["answer"], "verdict": result["verdict"],
              "citation_pages": citation_pages}, ensure_ascii=False))
        print("REAL_FR_TIMINGS", json.dumps({"total": round(elapsed, 2), **result["timings"],
              "generation": result["t_llm"], "verification": result["t_verify"],
              "answer_translation": result["t_answer_translation"]}, ensure_ascii=False))

    def test_05_real_unanswerable_question_is_refused_without_fabricated_answer(self):
        result = self.generate.answer(
            "What was the personal telephone number of Amazon's chief executive officer?",
            "amazon",
        )
        self.assertEqual(result["verdict"], "refusée")
        self.assertEqual(result["answer"], "Information not found in the document.")

    def test_06_real_french_unanswerable_question_is_refused_in_french(self):
        result = self.generate.answer("Combien d'employés Amazon a-t-elle ?", "amazon")
        self.assertEqual(result["lang"], "fr")
        self.assertEqual(result["verdict"], "refusée")
        self.assertEqual(result["answer"], "Information non trouvée dans le document.")

    def test_07_real_local_translation_preserves_principal_and_nli_support(self):
        source = ("On December 4, 2026, Amazon.com, Inc. completed its offering of "
                  "$13,000,000,000 aggregate principal amount of its 0.75% convertible senior notes due 2030.")
        english = ("The aggregate principal amount of the convertible notes Amazon completed on "
                   "December 4, 2026, was $13.0 billion [1].")
        translated = self.generate.localize_draft(english, "en", "fr")
        self.assertIn("montant principal", translated.lower())
        self.assertIn("13", translated)
        self.assertIn("[1]", translated)

        result = self.verify.verify(translated, [{"text": source}], auto_cite=True)
        self.assertEqual(result["verdict"], "validée")
        self.assertEqual(result["sentences"][0]["cited"], [1])

    def test_08_real_ollama_fallback_translates_and_preserves_financial_claim(self):
        from unittest.mock import patch

        with patch.object(self.generate, "translate", side_effect=RuntimeError("forced Marian outage")):
            translated = self.generate.localize_draft(
                "The aggregate principal amount was $13 billion [1].", "en", "fr")

        self.assertIn("montant principal", translated.lower())
        self.assertIn("13", translated)
        self.assertIn("[1]", translated)
        self.assertTrue(self.generate._translation_preserves_claim(
            "The aggregate principal amount was $13 billion [1].", translated))

        source = ("Amazon completed an offering of $13,000,000,000 aggregate principal amount "
                  "of convertible notes.")
        verification = self.verify.verify(translated, [{"text": source}], auto_cite=True)
        self.assertEqual(verification["verdict"], "validée")


if __name__ == "__main__":
    unittest.main()
