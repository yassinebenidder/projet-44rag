import os
import pathlib
import subprocess
import sys
import tempfile
import unittest


PROJECT = pathlib.Path(__file__).parents[1]


class IngestCliTests(unittest.TestCase):
    def test_import_does_not_read_arguments_or_write_chunks(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(PROJECT) + os.pathsep + env.get("PYTHONPATH", "")
        with tempfile.TemporaryDirectory() as working_dir:
            result = subprocess.run(
                [sys.executable, "-B", "-c", "import ingest"],
                cwd=working_dir, env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((pathlib.Path(working_dir) / "chunks.jsonl").exists())

    def test_cli_help_works_without_loading_pymupdf(self):
        result = subprocess.run(
            [sys.executable, "-B", str(PROJECT / "ingest.py"), "--help"],
            cwd=PROJECT, capture_output=True, text=True, check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--output", result.stdout)


if __name__ == "__main__":
    unittest.main()
