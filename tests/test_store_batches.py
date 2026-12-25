import importlib
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class FakeVectors:
    def __init__(self, count):
        self.count = count

    def tolist(self):
        return [[float(i)] for i in range(self.count)]


class FakeEmbedder:
    def __init__(self):
        self.batch_sizes = []

    def encode(self, texts, batch_size, normalize_embeddings):
        self.batch_sizes.append(len(texts))
        return FakeVectors(len(texts))


class FakeCollection:
    def __init__(self):
        self.calls = []
        self.ids = set()
        self.documents = {}
        self.metadatas = {}

    def add(self, **kwargs):
        self.calls.append(kwargs)
        self.ids.update(kwargs["ids"])
        self.documents.update(zip(kwargs["ids"], kwargs["documents"]))
        self.metadatas.update(zip(kwargs["ids"], kwargs["metadatas"]))

    def get(self, ids, include=None):
        found = [item for item in ids if item in self.ids]
        result = {"ids": found}
        if include:
            result["documents"] = [self.documents[item] for item in found]
            result["metadatas"] = [self.metadatas[item] for item in found]
        return result

    def delete(self, ids):
        self.ids.difference_update(ids)


class FakeClient:
    def __init__(self):
        self.collection = FakeCollection()
        self.collections = {}

    def get_or_create_collection(self, name, metadata):
        return self.collection

    def get_collection(self, name):
        return self.collections.setdefault(name, self.collection)

    def delete_collection(self, name):
        pass


class FakeBM25:
    def __init__(self, corpus):
        self.corpus = corpus


class StoreBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        chroma = types.ModuleType("chromadb")
        chroma.PersistentClient = lambda **kwargs: None
        rank_bm25 = types.ModuleType("rank_bm25")
        rank_bm25.BM25Okapi = FakeBM25
        models = types.ModuleType("models")
        models.get_embedder = lambda: None
        ingest_generic = types.ModuleType("ingest_generic")
        ingest_generic.ingest_pdf = lambda *args: ([], {})
        modules = {"chromadb": chroma, "rank_bm25": rank_bm25,
                   "models": models, "ingest_generic": ingest_generic}
        with patch.dict(sys.modules, modules):
            cls.store = importlib.import_module("store")

    def test_embedding_and_chroma_writes_are_bounded_and_complete(self):
        chunks = [{"id": f"c{i:04d}", "document": "doc", "zone": "body", "article": "A",
                   "section": "S", "context": "doc | A | S", "page_start": i // 100 + 1,
                   "page_end": i // 100 + 1, "text": f"Text {i}"} for i in range(257)]
        embedder, client = FakeEmbedder(), FakeClient()
        progress = []

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(self.store, "DOCS_DIR", str(Path(temp_dir) / "docs")), \
                    patch.object(self.store, "ingest_pdf", return_value=(chunks, {
                        "lang": "en", "pages": 3, "skipped_pages": []})), \
                    patch.object(self.store.models, "get_embedder", return_value=embedder), \
                    patch.object(self.store, "client", return_value=client):
                meta = self.store.add_document(b"fake pdf bytes", "batch-test.pdf",
                                               progress=lambda fraction, message: progress.append(fraction))

        self.assertEqual(meta["n_chunks"], 257)
        self.assertEqual(embedder.batch_sizes, [64, 64, 64, 64, 1])
        self.assertEqual([len(call["ids"]) for call in client.collection.calls], [64, 64, 64, 64, 1])
        self.assertEqual(sum(len(call["embeddings"]) for call in client.collection.calls), 257)
        self.assertEqual(progress[-1], 1.0)
        self.assertEqual(meta["source_sha256"], hashlib.sha256(b"fake pdf bytes").hexdigest())

    def test_identical_pdf_reuses_existing_document_without_ingestion(self):
        payload = b"same exact source PDF"
        digest = hashlib.sha256(payload).hexdigest()
        progress = []
        existing = {"id": "existing", "name": "existing document", "collection": "doc_existing",
                    "source_sha256": digest}

        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "docs" / "existing"
            folder.mkdir(parents=True)
            (folder / "source.pdf").write_bytes(payload)
            (folder / "meta.json").write_text(json.dumps(existing), encoding="utf-8")
            with patch.object(self.store, "DOCS_DIR", str(Path(temp_dir) / "docs")), \
                    patch.object(self.store, "ingest_pdf") as ingest, \
                    patch.object(self.store, "client") as client:
                result = self.store.add_document(payload, "renamed-copy.pdf",
                                                 progress=lambda fraction, message: progress.append((fraction, message)))

        self.assertEqual(result, existing)
        self.assertEqual(progress[-1][0], 1.0)
        self.assertIn("réutilisé", progress[-1][1])
        ingest.assert_not_called()
        client.assert_not_called()

    def test_document_cache_evicts_older_document(self):
        client = FakeClient()
        with tempfile.TemporaryDirectory() as temp_dir:
            docs_dir = Path(temp_dir) / "docs"
            for doc_id in ("first", "second"):
                folder = docs_dir / doc_id
                folder.mkdir(parents=True)
                meta = {"id": doc_id, "name": doc_id, "collection": doc_id}
                chunk = {"id": "c0000", "context": doc_id, "text": "text"}
                (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                (folder / "chunks.jsonl").write_text(json.dumps(chunk) + "\n", encoding="utf-8")

            self.store._CACHE.clear()
            with patch.object(self.store, "DOCS_DIR", str(docs_dir)), \
                    patch.object(self.store, "client", return_value=client):
                self.store.load_document("first")
                self.store.load_document("second")

            self.assertEqual(list(self.store._CACHE), ["second"])

    def test_delete_removes_only_selected_pdf_chunks_and_managed_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            docs_dir = Path(temp_dir) / "docs"
            client = FakeClient()
            for doc_id, chunk_id in (("first", "first-c1"), ("second", "second-c1")):
                folder = docs_dir / doc_id
                folder.mkdir(parents=True)
                source = f"PDF bytes for {doc_id}".encode()
                (folder / "source.pdf").write_bytes(source)
                text = f"Text from {doc_id}"
                (folder / "chunks.jsonl").write_text(
                    json.dumps({"id": chunk_id, "text": text}) + "\n", encoding="utf-8")
                meta = {"id": doc_id, "name": doc_id, "collection": f"doc_{doc_id}",
                        "source_sha256": hashlib.sha256(source).hexdigest()}
                (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                (folder / "user-backup.txt").write_text("keep", encoding="utf-8")
                col = FakeCollection()
                col.ids.add(chunk_id)
                col.documents[chunk_id] = text
                col.metadatas[chunk_id] = {"document": doc_id}
                client.collections[meta["collection"]] = col

            with patch.object(self.store, "DOCS_DIR", str(docs_dir)), \
                    patch.object(self.store, "client", return_value=client):
                removed = self.store.delete_document("first")
                remaining = self.store.list_documents()

            self.assertEqual(removed, 1)
            self.assertEqual(client.collections["doc_first"].ids, set())
            self.assertEqual(client.collections["doc_second"].ids, {"second-c1"})
            self.assertEqual([m["id"] for m in remaining], ["second"])
            self.assertFalse((docs_dir / "first" / "source.pdf").exists())
            self.assertEqual((docs_dir / "first" / "user-backup.txt").read_text(), "keep")

    def test_missing_or_mismatched_document_does_not_delete_any_chunks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            docs_dir = Path(temp_dir) / "docs"
            folder = docs_dir / "selected"
            folder.mkdir(parents=True)
            source = b"selected PDF"
            (folder / "source.pdf").write_bytes(source)
            (folder / "chunks.jsonl").write_text(json.dumps({"id": "not-in-chroma", "text": "selected"}) + "\n",
                                                  encoding="utf-8")
            (folder / "meta.json").write_text(json.dumps({
                "id": "selected", "collection": "doc_selected",
                "source_sha256": hashlib.sha256(source).hexdigest()}), encoding="utf-8")
            col = FakeCollection()
            col.ids.add("other")
            col.documents["other"] = "other document"
            col.metadatas["other"] = {"document": "selected"}
            client = FakeClient()
            client.collections["doc_selected"] = col
            with patch.object(self.store, "DOCS_DIR", str(docs_dir)), \
                    patch.object(self.store, "client", return_value=client):
                with self.assertRaises(ValueError):
                    self.store.delete_document("selected")
                with self.assertRaises(FileNotFoundError):
                    self.store.delete_document("absent")
            self.assertEqual(col.ids, {"other"})
            self.assertTrue((folder / "source.pdf").exists())

    def test_cancel_path_never_calls_backend_delete(self):
        # The UI only invokes the backend inside the explicit confirmation branch.
        source = Path(__file__).parents[1].joinpath("app.py").read_text(encoding="utf-8")
        self.assertIn('confirm_col.button("Confirmer"', source)
        self.assertIn('cancel_col.button("Annuler"', source)
        confirm_branch = source.split('confirm_col.button("Confirmer"', 1)[1]
        self.assertIn("store.delete_document(doc_id)", confirm_branch.split('cancel_col.button("Annuler"', 1)[0])


if __name__ == "__main__":
    unittest.main()
