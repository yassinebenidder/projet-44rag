import pathlib
import unittest


ROOT = pathlib.Path(__file__).parents[1]


class NliLabelTests(unittest.TestCase):
    def test_interface_describes_nli_scores_without_probability_claim(self):
        app = ROOT.joinpath("app.py").read_text(encoding="utf-8").lower()

        self.assertIn("score nli", app)
        self.assertIn("ne représente pas une probabilité de vérité", app)
        self.assertNotIn("score nli brut", app)


if __name__ == "__main__":
    unittest.main()
