import unittest
from contextlib import nullcontext
import subprocess
import sys
from unittest.mock import patch

import verify


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.passages = [
            {"text": "Le taux des obligations est de 0,75 % par an."},
            {"text": "Les intérêts sont payés semestriellement."},
        ]

    def test_import_does_not_load_transformers_or_torch(self):
        # Un sous-processus évite que les intégrations précédentes contaminent
        # le contrôle de chargement différé dans la suite complète.
        code = ("import sys, verify; "
                "assert callable(verify._load_nli); "
                "assert verify._load_nli.cache_info().currsize == 0; "
                "assert 'torch' not in sys.modules; "
                "assert 'transformers' not in sys.modules")
        subprocess.run([sys.executable, "-B", "-c", code], check=True)

    def test_claim_splitter_handles_common_english_and_french_conjunctions(self):
        english = verify.split_claims("The notes mature in 2030 and interest is paid twice each year.")
        french = verify.split_claims("Les notes arrivent à échéance en 2030 et le paiement des intérêts est semestriel.")

        self.assertEqual(len(english), 2)
        self.assertEqual(len(french), 2)
        self.assertIn("interest is paid", english[1])
        self.assertIn("paiement des intérêts", french[1])

    def test_claim_splitter_keeps_short_noun_coordination_together(self):
        sentence = "The trustee and the paying agent both receive notice under this agreement."

        self.assertEqual(verify.split_claims(sentence), [sentence.rstrip(".")])

    def test_claim_splitter_repeats_a_shared_subject_for_coordinate_predicates(self):
        claims = verify.split_claims("The notes carry a 0.75% coupon and mature in 2030.")

        self.assertEqual(claims, ["The notes carry a 0.75% coupon", "The notes mature in 2030"])

    def test_currency_normalization_matches_equivalent_scales(self):
        self.assertEqual(verify.normalize_currency_amounts("$13.0 billion"), "USD 13000000000")
        self.assertEqual(verify.normalize_currency_amounts("$13,000,000,000"), "USD 13000000000")
        self.assertEqual(verify.normalize_currency_amounts("$12.960 billion"), "USD 12960000000")
        self.assertEqual(verify.normalize_currency_amounts("13,0 milliards de dollars"), "USD 13000000000")
        self.assertEqual(verify.normalize_currency_amounts("12,960 milliards de dollars"), "USD 12960000000")

    def test_compound_sentence_reports_supported_and_unsupported_claims(self):
        def score(premises, hypothesis):
            return [{"entailment": 0.9 if "0,75" in premise and "0,75" in hypothesis else 0.1,
                     "neutral": 0.08, "contradiction": 0.02} for premise in premises]

        with patch.object(verify, "nli_class_scores", side_effect=score):
            result = verify.verify(
                "Le taux est de 0,75 % et les intérêts sont payés chaque lundi [1].", self.passages
            )

        sentence = result["sentences"][0]
        self.assertEqual(sentence["status"], "partiellement soutenue")
        self.assertEqual([claim["status"] for claim in sentence["claims"]], ["soutenue", "non soutenue"])
        self.assertEqual(sentence["claims"][0]["supporting_passages"], [1])
        self.assertEqual(result["verdict"], "partiellement validée")

    def test_wrong_citation_is_distinguished_from_unsupported_claim(self):
        def score(premises, hypothesis):
            return [{"entailment": 0.9 if "semestriellement" in premise and "semestriellement" in hypothesis else 0.1,
                     "neutral": 0.08, "contradiction": 0.02} for premise in premises]

        with patch.object(verify, "nli_class_scores", side_effect=score):
            result = verify.verify("Les intérêts sont payés semestriellement [1].", self.passages)

        claim = result["sentences"][0]["claims"][0]
        self.assertEqual(claim["status"], "mal attribuée")
        self.assertEqual(claim["original_cited"], [1])
        self.assertEqual(claim["supporting_passages"], [2])

    def test_auto_citation_names_the_passage_that_supports_the_claim(self):
        with patch.object(verify, "nli_class_scores", return_value=[
                {"entailment": 0.9, "neutral": 0.08, "contradiction": 0.02}] * 2):
            result = verify.verify("Le taux est de 0,75 %.", self.passages, auto_cite=True)

        claim = result["sentences"][0]["claims"][0]
        self.assertEqual(claim["status"], "soutenue")
        self.assertTrue(claim["auto"])
        self.assertEqual(claim["cited"], [1])

    def test_empty_passages_return_refusal_without_model_call(self):
        with patch.object(verify, "nli_class_scores") as score:
            result = verify.verify("Une affirmation quelconque.", [])

        score.assert_not_called()
        self.assertEqual(result["verdict"], "refusée")
        self.assertEqual(result["sentences"][0]["status"], "non citée")

    def test_contradictory_claim_has_distinct_status_and_verdict(self):
        with patch.object(verify, "nli_class_scores", return_value=[
                {"entailment": 0.02, "neutral": 0.03, "contradiction": 0.95}] * 2):
            result = verify.verify("Le taux est de 1,25 % [1].", self.passages)

        self.assertEqual(result["sentences"][0]["claims"][0]["status"], "contredite")
        self.assertEqual(result["verdict"], "contredite")

    def test_conflicting_neighboring_fact_does_not_hide_supported_sentence(self):
        passage = {"text": ("On December 4, Amazon completed an offering of $13,000,000,000 aggregate "
                            "principal amount of notes. The estimated net proceeds were $12.960 billion.")}

        def score(premises, hypothesis):
            if len(premises) == 1:
                return [{"entailment": 0.20, "neutral": 0.02, "contradiction": 0.78}]
            return [
                {"entailment": 0.81, "neutral": 0.15, "contradiction": 0.04},
                {"entailment": 0.02, "neutral": 0.03, "contradiction": 0.95},
            ]

        with patch.object(verify, "nli_class_scores", side_effect=score):
            result = verify.verify("The principal amount was $13 billion [1].", [passage])

        claim = result["sentences"][0]["claims"][0]
        self.assertEqual(claim["status"], "soutenue")
        self.assertEqual(claim["supporting_passages"], [1])

    def test_nli_inference_batches_are_bounded_and_preserve_order(self):
        class FakeTokenizer:
            def __init__(self):
                self.sizes = []

            def __call__(self, premises, hypotheses, **kwargs):
                self.sizes.append(len(premises))
                return {"size": len(premises)}

        class FakeLogits(list):
            pass

        class FakeTensor:
            def __init__(self, logits):
                self.logits = logits

            def tolist(self):
                return self.logits

        class FakeTorch:
            def inference_mode(self):
                return nullcontext()

            def softmax(self, logits, dim):
                return FakeTensor(logits)

        class FakeModel:
            def __init__(self):
                self.batch_sizes = []

            def __call__(self, **encoded):
                self.batch_sizes.append(encoded["size"])
                return type("Output", (), {"logits": FakeLogits([[0.8, 0.1, 0.1]] * encoded["size"])})()

        tokenizer, model = FakeTokenizer(), FakeModel()
        class_ids = {"entailment": 0, "neutral": 1, "contradiction": 2}
        with patch.object(verify, "_load_nli", return_value=(FakeTorch(), tokenizer, model, class_ids)):
            scores = verify.entailment_scores([f"passage {i}" for i in range(9)], "claim")

        self.assertEqual(tokenizer.sizes, [4, 4, 1])
        self.assertEqual(model.batch_sizes, [4, 4, 1])
        self.assertEqual(scores, [0.8] * 9)


if __name__ == "__main__":
    unittest.main()
