import unittest
from unittest.mock import MagicMock, patch

import query_utils


class QueryUtilsTests(unittest.TestCase):
    def test_language_detection_keeps_supported_languages_and_defaults_other_languages_to_english(self):
        with patch.object(query_utils, "detect", side_effect=["fr", "en", "es"]):
            self.assertEqual(query_utils.detect_lang("question"), "fr")
            self.assertEqual(query_utils.detect_lang("question"), "en")
            self.assertEqual(query_utils.detect_lang("question"), "en")

    def test_short_french_question_markers_override_unreliable_detection(self):
        self.assertEqual(query_utils.detect_lang("Combien d'employés Amazon a-t-elle ?"), "fr")
        self.assertEqual(query_utils.detect_lang("Quel montant ?"), "fr")
    def test_french_question_is_translated_to_document_language(self):
        with patch.object(query_utils, "detect_lang", return_value="fr"), \
                patch.object(query_utils, "translate", return_value="When do the notes mature?") as translate:
            result = query_utils.prepare_query("Quand les billets arrivent-ils à échéance ?", "en")

        self.assertEqual(result, ("fr", "Quand les billets arrivent-ils à échéance ?", "When do the notes mature?"))
        translate.assert_called_once_with("Quand les billets arrivent-ils à échéance ?", "fr-en")

    def test_translation_failure_falls_back_to_original_multilingual_query(self):
        question = "Quel est le montant total des billets ?"
        with patch.object(query_utils, "detect_lang", return_value="fr"), \
                patch.object(query_utils, "translate", side_effect=RuntimeError("model unavailable")):
            result = query_utils.prepare_query(question, "en")

        self.assertEqual(result, ("fr", question, question))

    def test_glossary_runs_after_successful_translation(self):
        with patch.object(query_utils, "detect_lang", return_value="fr"), \
                patch.object(query_utils, "translate", return_value="bondholders under the contract"):
            result = query_utils.prepare_query("question", "en", use_glossary=True)

        self.assertEqual(result[2], "holders under the indenture")

    def test_amazon_glossary_normalizes_translated_monetary_question_terms(self):
        with patch.object(query_utils, "detect_lang", return_value="fr"), \
                patch.object(query_utils, "translate", return_value="What is the total amount of convertible banknotes?"):
            result = query_utils.prepare_query("Quel est le montant ?", "en", use_glossary=True)

        self.assertEqual(result[2], "What is the aggregate principal amount of convertible notes?")

    def test_amazon_glossary_normalizes_total_principal_amount(self):
        with patch.object(query_utils, "detect_lang", return_value="fr"), \
                patch.object(query_utils, "translate", return_value="What is the total principal amount of convertible notes?"):
            result = query_utils.prepare_query("Quel est le montant principal total ?", "en", use_glossary=True)

        self.assertEqual(result[2], "What is the aggregate principal amount of convertible notes?")

    def test_marian_loads_en_fr_from_cached_verified_safetensors(self):
        import huggingface_hub
        import safetensors.torch
        import transformers

        query_utils._mt.cache_clear()
        try:
            config = object()
            state_dict = {"weight": object()}
            with patch.object(huggingface_hub, "try_to_load_from_cache", return_value="safe.safetensors"), \
                    patch.object(safetensors.torch, "load_file", return_value=state_dict) as load_safe, \
                    patch.object(transformers.MarianConfig, "from_pretrained", return_value=config), \
                    patch.object(transformers.MarianTokenizer, "from_pretrained", return_value="tokenizer"), \
                    patch.object(transformers.MarianMTModel, "from_pretrained", return_value=MagicMock()) as load_model:
                query_utils._mt("en-fr")

            load_safe.assert_called_once_with("safe.safetensors", device="cpu")
            self.assertIsNone(load_model.call_args.args[0])
            self.assertIs(load_model.call_args.kwargs["config"], config)
            self.assertIs(load_model.call_args.kwargs["state_dict"], state_dict)
        finally:
            query_utils._mt.cache_clear()

    def test_marian_never_loads_legacy_pickle_when_safe_checkpoint_is_missing(self):
        import huggingface_hub
        import transformers

        query_utils._mt.cache_clear()
        try:
            with patch.object(huggingface_hub, "try_to_load_from_cache", return_value=object()), \
                    patch.object(transformers.MarianTokenizer, "from_pretrained", return_value="tokenizer"), \
                    patch.object(transformers.MarianMTModel, "from_pretrained", return_value=MagicMock()) as load_model:
                query_utils._mt("en-fr")

            self.assertEqual(load_model.call_args.args, ("Helsinki-NLP/opus-mt-en-fr",))
            self.assertTrue(load_model.call_args.kwargs["use_safetensors"])
            self.assertTrue(load_model.call_args.kwargs["local_files_only"])
        finally:
            query_utils._mt.cache_clear()


if __name__ == "__main__":
    unittest.main()
