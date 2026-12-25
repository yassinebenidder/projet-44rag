"""Modèles lourds, chargés une seule fois (embeddings et reranker)."""
from functools import lru_cache

EMBED_MODEL = "intfloat/multilingual-e5-base"
from config import RERANK_MODEL


def _configure_cpu():
    import torch
    from config import CPU_THREADS

    torch.set_num_threads(CPU_THREADS)


@lru_cache(maxsize=1)
def get_embedder():
    _configure_cpu()
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def get_reranker():
    _configure_cpu()
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, max_length=384)
