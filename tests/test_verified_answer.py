import importlib
import sys
import types
import unittest
from unittest.mock import patch


class VerifiedAnswerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        retrieval = types.ModuleType("retrieval")
        retrieval.retrieve = lambda *args, **kwargs: None
        llm = types.ModuleType("llm")
        llm.ask = lambda *args, **kwargs: ""
        with patch.dict(sys.modules, {"retrieval": retrieval, "llm": llm}):
            cls.generate = importlib.import_module("generate")

    def test_prompt_includes_canonical_translated_question(self):
        prompt = self.generate.build_prompt(
            "Quel montant principal ?", [{"context": "report", "page_start": 3, "text": "Principal amount."}],
            canonical_question="What aggregate principal amount?",
        )
        self.assertIn("QUESTION: Quel montant principal ?", prompt)
        self.assertIn("CANONICAL SEARCH QUESTION", prompt)
        self.assertIn("What aggregate principal amount?", prompt)

    def test_localized_draft_preserves_citation_numbers_and_pages(self):
        with patch.object(self.generate, "translate", side_effect=[
                "Le montant principal que Amazon a achevé est de 13 milliards de dollars.",
                "Les billets arrivent à échéance en 2030."]):
            result = self.generate.localize_draft(
                "The principal is $13 billion [2]. The notes mature in 2030 [1].", "en", "fr")

        self.assertEqual(
            result,
            "Le montant principal qu'Amazon a achevé est de 13 milliards de dollars [2]. "
            "Les billets arrivent à échéance en 2030 [1].",
        )

    def test_local_translation_uses_ollama_when_marian_is_unavailable(self):
        with patch.object(self.generate, "translate", side_effect=RuntimeError("model missing")), \
                patch.object(self.generate, "ask", return_value="Le montant est de 13 milliards de dollars.") as ask:
            result = self.generate.localize_draft("The amount is $13 billion [2].", "en", "fr")

        self.assertEqual(result, "Le montant est de 13 milliards de dollars [2].")
        self.assertIn("into French", ask.call_args.args[0])
        self.assertIn("into French", ask.call_args.kwargs["system"])

    def test_marian_financial_term_is_normalized_without_changing_amount(self):
        with patch.object(self.generate, "translate", return_value="Le principal total était de 13 milliards de dollars."), \
                patch.object(self.generate, "ask", return_value="unused") as ask:
            result = self.generate.localize_draft(
                "The aggregate principal amount was $13 billion [1].", "en", "fr")

        self.assertEqual(result, "Le montant principal était de 13 milliards de dollars [1].")
        ask.assert_not_called()

    def test_local_translation_uses_ollama_when_marian_changes_amount(self):
        with patch.object(self.generate, "translate", return_value="Le montant principal était de 12 milliards de dollars."), \
                patch.object(self.generate, "ask", return_value="Le montant principal était de 13 milliards de dollars.") as ask:
            result = self.generate.localize_draft(
                "The aggregate principal amount was $13 billion [1].", "en", "fr")

        self.assertEqual(result, "Le montant principal était de 13 milliards de dollars [1].")
        self.assertIn("into French", ask.call_args.args[0])
        self.assertIn("into French", ask.call_args.kwargs["system"])

    def test_localized_text_is_the_text_passed_to_nli(self):
        draft = {"question": "Quel montant ?", "doc": "Doc", "lang": "fr", "doc_lang": "en",
                 "q_search": "What amount?", "passages": [{"text": "The principal amount is $13 billion."}],
                 "best_score": 0.8, "timings": {}, "raw": "The principal amount is $13 billion [1].",
                 "t_retr": 0.1, "t_llm": 0.2}
        verification = {"verdict": "validée", "sentences": [{"claims": [{
            "text": "Le montant principal est de 13 milliards de dollars", "status": "soutenue",
            "cited": [1], "supporting_passages": [1],
        }]}]}

        with patch.object(self.generate, "translate", return_value="Le montant principal est de 13 milliards de dollars."), \
                patch.object(self.generate, "verify", side_effect=[verification, verification]) as verify_mock:
            result = self.generate.finalize(draft)

        self.assertEqual(verify_mock.call_count, 2)
        verify_mock.assert_called_with("Le montant principal est de 13 milliards de dollars [1].",
                                       draft["passages"], auto_cite=True)
        self.assertEqual(result["answer"], "Le montant principal est de 13 milliards de dollars [1].")

    def test_source_nli_support_and_fidelity_guard_recover_translation_false_negative(self):
        draft = {"question": "Quel montant ?", "doc": "Doc", "lang": "fr", "doc_lang": "en",
                 "q_search": "What amount?", "passages": [{"text": "Principal amount is $13 billion."}],
                 "best_score": 0.8, "timings": {}, "raw": "The principal amount was $13 billion [1].",
                 "t_retr": 0.1, "t_llm": 0.2}
        source_verification = {"verdict": "validée", "sentences": [{"claims": [{
            "text": "The principal amount was $13 billion", "status": "soutenue", "support": 0.82,
            "cited": [1], "supporting_passages": [1], "best_passage": 1, "auto": False,
        }]}]}
        localized_verification = {"verdict": "contredite", "sentences": [{"status": "contredite",
            "support": 0.47, "auto": False, "claims": [{
                "text": "Le montant principal était de 13 milliards de dollars", "status": "contredite",
                "support": 0.47, "cited": [], "supporting_passages": [], "best_passage": 1,
                "auto": False,
            }]}]}

        with patch.object(self.generate, "translate",
                          return_value="Le montant principal était de 13 milliards de dollars."), \
                patch.object(self.generate, "verify",
                             side_effect=[source_verification, localized_verification]):
            result = self.generate.finalize(draft)

        self.assertEqual(result["verdict"], "validée")
        self.assertEqual(result["answer"], "Le montant principal était de 13 milliards de dollars [1].")
        self.assertIn("NLI multilingue", result["translation_nli_note"])

    def test_translation_fidelity_rejects_changed_amount_or_financial_measure(self):
        source = "The principal amount was $13 billion [1]."
        self.assertTrue(self.generate._translation_preserves_claim(
            source, "Le montant principal était de 13 milliards de dollars [1]."))
        self.assertFalse(self.generate._translation_preserves_claim(
            source, "Le montant principal était de 12,960 milliards de dollars [1]."))
        self.assertFalse(self.generate._translation_preserves_claim(
            source, "Les produits nets étaient de 13 milliards de dollars [1]."))
        self.assertFalse(self.generate._translation_preserves_claim(
            "Amazon completed an offering of $13 billion [1].",
            "La société a achevé une émission de 13 milliards de dollars [1]."))

    def test_translation_failure_returns_refusal_in_original_language(self):
        draft = {"question": "Quel montant ?", "doc": "Doc", "lang": "fr", "doc_lang": "en",
                 "q_search": "What amount?", "passages": [{"text": "The principal amount is $13 billion."}],
                 "best_score": 0.8, "timings": {}, "raw": "The principal amount is $13 billion [1].",
                 "t_retr": 0.1, "t_llm": 0.2}

        supported_source = {"verdict": "validée", "sentences": [{"claims": [{
            "text": "The principal amount is $13 billion", "status": "soutenue", "support": 0.8,
            "cited": [1], "supporting_passages": [1], "best_passage": 1, "auto": False,
        }]}]}
        with patch.object(self.generate, "translate", side_effect=RuntimeError("translator unavailable")), \
                patch.object(self.generate, "ask", return_value=""), \
                patch.object(self.generate, "verify", return_value=supported_source) as verify_mock:
            result = self.generate.finalize(draft)

        self.assertEqual(result["verdict"], "refusée")
        self.assertEqual(result["answer"], "Information non trouvée dans le document.")
        verify_mock.assert_called_once_with(draft["raw"], draft["passages"], auto_cite=True)

    def test_refusal_message_uses_question_language(self):
        self.assertEqual(self.generate._not_found_text("en"), "Information not found in the document.")
        self.assertEqual(self.generate._not_found_text("fr"), "Information non trouvée dans le document.")

    def test_only_supported_claims_are_rendered_and_wrong_citation_is_corrected(self):
        verification = {"sentences": [{"claims": [
            {"text": "The rate is 0.75%", "status": "soutenue", "cited": [1],
             "supporting_passages": [1]},
            {"text": "The notes mature in 2030", "status": "mal attribuée", "cited": [],
             "supporting_passages": [2]},
            {"text": "Amazon has 900 employees", "status": "non soutenue", "cited": [],
             "supporting_passages": []},
            {"text": "The rate is 1.25%", "status": "contredite", "cited": [],
             "supporting_passages": []},
        ]}]}

        answer, omitted = self.generate._render_verified_answer(verification)

        self.assertEqual(answer, "The rate is 0.75% [1]. The notes mature in 2030 [2].")
        self.assertEqual(omitted, ["Amazon has 900 employees", "The rate is 1.25%"])

    def test_partial_missing_citations_are_attributed_per_claim(self):
        passages = [{"text": "First fact."}, {"text": "Second fact."}]
        draft = {"question": "Question?", "doc": "Doc", "lang": "en", "q_search": "Question?",
                 "passages": passages, "best_score": 0.8, "timings": {},
                 "raw": "First fact [1]. Second fact.", "t_retr": 0.1, "t_llm": 0.2}
        verification = {"verdict": "validée", "sentences": [
            {"text": "First fact", "status": "soutenue", "support": 0.9,
             "cited": [1], "auto": False, "claims": [{
                 "text": "First fact", "status": "soutenue", "support": 0.9,
                 "cited": [1], "supporting_passages": [1], "auto": False}]},
            {"text": "Second fact", "status": "soutenue", "support": 0.9,
             "cited": [2], "auto": True, "claims": [{
                 "text": "Second fact", "status": "soutenue", "support": 0.9,
                 "cited": [2], "supporting_passages": [2], "auto": True}]},
        ]}

        with patch.object(self.generate, "verify", return_value=verification) as verify_mock:
            result = self.generate.finalize(draft)

        verify_mock.assert_called_once_with(draft["raw"], passages, auto_cite=True)
        self.assertEqual(result["answer"], "First fact [1]. Second fact [2].")
        self.assertTrue(result["auto_cited"])

    def test_answer_cache_is_bounded_and_keeps_recent_hits(self):
        self.generate._CACHE.clear()
        draft = lambda question, *args, **kwargs: {"question": question}
        finalize = lambda value, **kwargs: {"verdict": "validée", "reason": "",
                                            "answer": value["question"], "seconds": 1.0}
        try:
            with patch.object(self.generate, "ANSWER_CACHE_MAXSIZE", 2), \
                    patch.object(self.generate, "generate_draft", side_effect=draft), \
                    patch.object(self.generate, "finalize", side_effect=finalize):
                self.generate.answer("first", "doc")
                self.generate.answer("second", "doc")
                cached = self.generate.answer("first", "doc")
                self.generate.answer("third", "doc")

            self.assertTrue(cached["cached"])
            self.assertEqual([key[1] for key in self.generate._CACHE], ["first", "third"])
        finally:
            self.generate._CACHE.clear()


if __name__ == "__main__":
    unittest.main()
