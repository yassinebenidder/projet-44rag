"""Helpers indépendants pour organiser les passages rerankés."""


def deduplicate_ranked(ranked, by_id, limit):
    """Retient les premiers passages uniques par contexte et texte normalisés.

    Seules les répétitions exactes (à la casse et aux espaces près) sont
    fusionnées; des clauses similaires mais différentes restent disponibles.
    """
    if limit <= 0:
        return []
    unique, seen = [], set()
    for chunk_id, score in ranked:
        chunk = by_id[chunk_id]
        text = " ".join(chunk.get("text", "").casefold().split())
        context = " ".join(chunk.get("context", "").casefold().split())
        if not text:
            continue
        key = (context, text)
        if key in seen:
            continue
        seen.add(key)
        unique.append((chunk_id, score))
        if len(unique) >= limit:
            break
    return unique
