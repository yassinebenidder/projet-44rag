import pathlib
import unittest


ROOT = pathlib.Path(__file__).parents[1]


class InstallDocsTests(unittest.TestCase):
    def test_manifest_contains_direct_runtime_dependencies(self):
        requirements = {
            line.strip().split("[", 1)[0].split("==", 1)[0].lower()
            for line in ROOT.joinpath("requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        expected = {"streamlit", "chromadb", "rank-bm25", "numpy", "sentence-transformers",
                    "transformers", "safetensors", "sentencepiece", "sacremoses", "torch", "requests",
                    "langdetect", "pymupdf"}
        self.assertTrue(expected.issubset(requirements))

        lock_requirements = {
            line.split("==", 1)[0].lower().replace("_", "-")
            for line in ROOT.joinpath("requirements-lock.txt").read_text(encoding="utf-8").splitlines()
            if "==" in line
        }
        self.assertTrue(expected.issubset(lock_requirements))

    def test_readme_install_steps_match_manifest_and_cpu_setup(self):
        readme = ROOT.joinpath("README.md").read_text(encoding="utf-8")

        self.assertIn("python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt", readme)
        self.assertIn("download.pytorch.org/whl/cpu", readme)
        self.assertIn("Python 3.12", readme)
        self.assertIn("Ollama", readme)
        self.assertIn("sentencepiece", ROOT.joinpath("requirements.txt").read_text(encoding="utf-8"))
        self.assertIn("hf download", readme)


if __name__ == "__main__":
    unittest.main()
