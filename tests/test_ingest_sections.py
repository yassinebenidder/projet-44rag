import importlib
import sys
import types
import unittest
from unittest.mock import patch


class IngestSectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pymupdf = types.ModuleType("pymupdf")
        langdetect = types.ModuleType("langdetect")
        langdetect.detect = lambda text: "en"
        langdetect.DetectorFactory = type("DetectorFactory", (), {"seed": 0})
        with patch.dict(sys.modules, {"pymupdf": pymupdf, "langdetect": langdetect}):
            cls.ingest = importlib.import_module("ingest_generic")

    def test_short_section_merge_preserves_both_section_labels(self):
        sections = []
        current = {"article": "Article 1", "section": "Section 1.1", "body": 40,
                   "lines": [(1, "Section 1.1"), (1, "Short introductory text.")]}

        result = self.ingest._transition_section(
            sections, current, 2, "Article 1", "Section 1.2", "Section 1.2", 2
        )

        self.assertEqual(sections, [])
        self.assertEqual(result["section"], "Section 1.1 / Section 1.2")
        self.assertIn((1, "Short introductory text."), result["lines"])
        self.assertIn((2, "Section 1.2"), result["lines"])

    def test_major_heading_flushes_short_section_as_a_boundary(self):
        sections = []
        current = {"article": "Article 1", "section": "Section 1.1", "body": 40,
                   "lines": [(1, "Section 1.1"), (1, "Short introductory text.")]}

        result = self.ingest._transition_section(
            sections, current, 1, "Article 2", "Article 2", "Article 2", 3
        )

        self.assertEqual(sections[0]["section"], "Section 1.1")
        self.assertEqual(result["article"], "Article 2")
        self.assertEqual(result["lines"], [(3, "Article 2")])


if __name__ == "__main__":
    unittest.main()
