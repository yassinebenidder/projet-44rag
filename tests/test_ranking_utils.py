import unittest

from ranking_utils import deduplicate_ranked


class RankingUtilsTests(unittest.TestCase):
    def test_exact_duplicates_are_removed_after_ranking(self):
        by_id = {
            "a": {"context": "Article 1 | Section 1.2", "text": "Same   passage."},
            "b": {"context": "article 1 | section 1.2", "text": "same passage."},
            "c": {"context": "Article 1 | Section 1.3", "text": "Same passage."},
            "d": {"context": "Article 1 | Section 1.2", "text": "A similar passage."},
        }

        result = deduplicate_ranked([("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6)], by_id, 3)

        self.assertEqual([chunk_id for chunk_id, _ in result], ["a", "c", "d"])

    def test_empty_text_is_skipped_and_limit_is_respected(self):
        by_id = {
            "empty": {"context": "Section A", "text": "  "},
            "one": {"context": "Section A", "text": "Text."},
            "two": {"context": "Section B", "text": "Other text."},
        }

        self.assertEqual(deduplicate_ranked([("empty", 1.0), ("one", 0.9), ("two", 0.8)], by_id, 1),
                         [("one", 0.9)])
        self.assertEqual(deduplicate_ranked([("one", 0.9)], by_id, 0), [])


if __name__ == "__main__":
    unittest.main()
