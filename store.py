"""Gestion des documents : ajout (ingestion + indexation), liste, chargement, suppression.

Chaque document a un dossier docs/<id>/ (source.pdf, chunks.jsonl, meta.json)
et sa propre collection dans la base vectorielle Chroma (chroma_db/).
"""
import json
import hashlib
import os
import re
import shutil
import time
import uuid
from collections import OrderedDict
from functools import lru_cache

import chromadb
from rank_bm25 import BM25Okapi

import models
from ingest_generic import ingest_pdf

DOCS_DIR = "docs"
CHROMA_PATH = "chroma_db"
INDEX_BATCH_SIZE = 64
DOCUMENT_CACHE_MAXSIZE = 1
_CACHE = OrderedDict()


def tokenize(s):
    return re.findall(r"\w+(?:[.,]\w+)*%?", s.lower())


@lru_cache(maxsize=1)
def client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


def list_documents():
    out = []
    if not os.path.isdir(DOCS_DIR):
        return out
    for d in os.listdir(DOCS_DIR):
        p = os.path.join(DOCS_DIR, d, "meta.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                meta = json.load(f)
            # A document is available only while its managed source PDF and
            # metadata still describe the same folder identity.
            if (meta.get("id") == d and os.path.isfile(os.path.join(DOCS_DIR, d, "source.pdf"))
                    and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,80}", d)):
                out.append(meta)
    out.sort(key=lambda m: m["name"].lower())
    return out


def add_document(pdf_bytes, filename, progress=None):
    """Ingère et indexe un PDF. progress(fraction, message) est facultatif."""
    def prog(f, m):
        if progress:
            progress(f, m)

    source_sha256 = hashlib.sha256(pdf_bytes).hexdigest()
    for existing in list_documents():
        existing_pdf = os.path.join(DOCS_DIR, existing["id"], "source.pdf")
        if existing.get("source_sha256") == source_sha256:
            prog(1.0, "Document déjà présent; index existant réutilisé")
            return existing
        if os.path.isfile(existing_pdf):
            with open(existing_pdf, "rb") as f:
                existing_sha256 = hashlib.sha256(f.read()).hexdigest()
            if existing_sha256 == source_sha256:
                prog(1.0, "Document déjà présent; index existant réutilisé")
                return existing

    base = os.path.splitext(os.path.basename(filename))[0]
    slug = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")[:30] or "doc"
    doc_id = f"{slug}-{uuid.uuid4().hex[:6]}"
    coll_name = f"doc_{doc_id}"
    folder = os.path.join(DOCS_DIR, doc_id)
    os.makedirs(folder, exist_ok=True)
    try:
        pdf_path = os.path.join(folder, "source.pdf")
        with open(pdf_path, "wb") as f:
            f.write(pdf_bytes)

        prog(0.02, "Lecture et découpage du PDF...")
        chunks, info = ingest_pdf(pdf_path, base)
        if not chunks:
            raise ValueError("Aucun texte extractible. Le PDF est probablement un scan "
                             "(l'OCR n'est pas géré dans ce projet).")

        embedder = models.get_embedder()
        n = len(chunks)
        col = client().get_or_create_collection(coll_name, metadata={"hnsw:space": "cosine"})
        for i in range(0, n, INDEX_BATCH_SIZE):
            sl = slice(i, min(i + INDEX_BATCH_SIZE, n))
            batch_chunks = chunks[sl]
            batch_texts = [f"passage: {c['context']}\n{c['text']}" for c in batch_chunks]
            prog(0.05 + 0.90 * i / n, f"Calcul des embeddings : {i}/{n} passages")
            vecs = embedder.encode(batch_texts, batch_size=16, normalize_embeddings=True).tolist()
            col.add(
                ids=[c["id"] for c in batch_chunks],
                embeddings=vecs,
                documents=[c["text"] for c in batch_chunks],
                metadatas=[{"document": c["document"], "zone": c["zone"], "article": c["article"],
                            "section": c["section"], "page_start": c["page_start"],
                            "page_end": c["page_end"]} for c in batch_chunks],
            )
            done = min(i + INDEX_BATCH_SIZE, n)
            prog(0.05 + 0.90 * done / n, f"Calcul et indexation : {done}/{n} passages")

        prog(0.97, "Finalisation de l'index...")
        with open(os.path.join(folder, "chunks.jsonl"), "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        meta = {"id": doc_id, "name": base, "filename": filename, "lang": info["lang"],
                "pages": info["pages"], "skipped_pages": info["skipped_pages"],
                "n_chunks": n, "collection": coll_name, "use_glossary": False,
                "source_sha256": source_sha256,
                "added": time.strftime("%Y-%m-%d %H:%M")}
        with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        prog(1.0, "Terminé")
        return meta
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        try:
            client().delete_collection(coll_name)
        except Exception:
            pass
        raise


def load_document(doc_id):
    """Charge (et met en cache) chunks, index BM25 et collection Chroma d'un document."""
    if doc_id in _CACHE:
        _CACHE.move_to_end(doc_id)
        return _CACHE[doc_id]
    folder = os.path.join(DOCS_DIR, doc_id)
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(folder, "chunks.jsonl"), encoding="utf-8") as f:
        chunks = [json.loads(l) for l in f if l.strip()]
    d = {
        "meta": meta,
        "chunks": chunks,
        "by_id": {c["id"]: c for c in chunks},
        "bm25": BM25Okapi([tokenize(c["context"] + " " + c["text"]) for c in chunks]),
        "col": client().get_collection(meta["collection"]),
    }
    _CACHE[doc_id] = d
    while len(_CACHE) > DOCUMENT_CACHE_MAXSIZE:
        _CACHE.popitem(last=False)
    return d


def delete_document(doc_id):
    """Delete one managed PDF and only the Chroma chunk IDs in its manifest."""
    if not isinstance(doc_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,80}", doc_id):
        raise ValueError("Identifiant de document invalide.")
    folder = os.path.realpath(os.path.join(DOCS_DIR, doc_id))
    docs_root = os.path.realpath(DOCS_DIR)
    if os.path.commonpath([folder, docs_root]) != docs_root:
        raise ValueError("Chemin du document hors du stockage géré.")
    meta_path = os.path.join(folder, "meta.json")
    source_path = os.path.join(folder, "source.pdf")
    chunks_path = os.path.join(folder, "chunks.jsonl")
    if not (os.path.isfile(meta_path) and os.path.isfile(source_path) and os.path.isfile(chunks_path)):
        raise FileNotFoundError("Document absent ou incomplet; aucune donnée supprimée.")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("id") != doc_id or meta.get("collection") != f"doc_{doc_id}":
        raise ValueError("Les métadonnées ne correspondent pas à ce document.")
    if meta.get("source_sha256"):
        with open(source_path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != meta["source_sha256"]:
                raise ValueError("Le PDF source ne correspond pas aux métadonnées.")

    with open(chunks_path, encoding="utf-8") as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    chunk_ids = [chunk["id"] for chunk in manifest]
    if not chunk_ids or len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Manifeste de passages invalide; aucune donnée supprimée.")

    col = client().get_collection(meta["collection"])
    # Check every requested ID exists in this document collection before delete.
    existing = col.get(ids=chunk_ids, include=["documents", "metadatas"])
    existing_ids = set(existing.get("ids", []))
    if existing_ids != set(chunk_ids):
        raise ValueError("Les passages Chroma ne correspondent pas au manifeste; suppression annulée.")
    stored_by_id = {chunk_id: (text, metadata)
                    for chunk_id, text, metadata in zip(
                        existing["ids"], existing["documents"], existing["metadatas"])}
    manifest_by_id = {chunk["id"]: chunk for chunk in manifest}
    for chunk_id in chunk_ids:
        stored_text, stored_meta = stored_by_id[chunk_id]
        source_chunk = manifest_by_id[chunk_id]
        if (stored_text != source_chunk.get("text")
                or stored_meta.get("document") != meta.get("name")):
            raise ValueError("Un passage Chroma ne correspond pas au PDF sélectionné.")
    col.delete(ids=chunk_ids)
    remaining = col.get(ids=chunk_ids, include=[])
    if remaining.get("ids"):
        raise RuntimeError("ChromaDB n'a pas confirmé la suppression des passages.")

    # Remove only files created and tracked by this store operation. Preserve
    # any unknown files (for example a user backup) placed in the document dir.
    for managed_path in (source_path, chunks_path, meta_path):
        os.remove(managed_path)
    try:
        os.rmdir(folder)
    except OSError:
        pass
    _CACHE.pop(doc_id, None)
    return len(chunk_ids)
