import ast
import pathlib
import unittest


class StartupTests(unittest.TestCase):
    def test_streamlit_loader_does_not_preload_models(self):
        source = pathlib.Path(__file__).parents[1].joinpath("app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        loader = next(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and node.name == "load")
        calls = {
            node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
            for node in ast.walk(loader)
            if isinstance(node, ast.Call)
            and isinstance(node.func, (ast.Attribute, ast.Name))
        }
        imports = {alias.name for node in ast.walk(loader) if isinstance(node, ast.Import)
                   for alias in node.names}
        self.assertTrue({"generate", "store"}.issubset(imports))
        self.assertTrue({"get_embedder", "get_reranker", "warmup", "translate"}.isdisjoint(calls))


if __name__ == "__main__":
    unittest.main()
