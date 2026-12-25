import re
import logging
from functools import lru_cache

from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0
logger = logging.getLogger(__name__)

# Glossaire propre au contrat Amazon (appliqué seulement si meta["use_glossary"] est vrai)
GLOSSARY = {
    r"\bbanknotes?\b": "notes",
    r"\bbonds?\b": "notes",
    r"\bdebentures?\b": "notes",
    r"\bbondholders?\b": "holders",
    r"\bsecurity holders?\b": "holders",
    r"\bfiduciary\b": "trustee",
    r"\bbasic change\b": "fundamental change",
    r"\bdefault events?\b": "event of default",
    r"\bcontract\b": "indenture",
    r"\btotal principal amount\b": "aggregate principal amount",
    r"\btotal amount\b": "aggregate principal amount",
    r"\bmain amount\b": "principal amount",
    r"\bprincipal total\b": "principal amount",
}

MT_MODELS = {"fr-en": "Helsinki-NLP/opus-mt-fr-en", "en-fr": "Helsinki-NLP/opus-mt-en-fr"}
_FR_STRONG_MARKER = re.compile(
    r"\b(?:combien|quel(?:le|s|les)?|quand|comment|pourquoi|où|qui|est-ce|peut-on|"
    r"peut-il|peut-elle|a-t-il|a-t-elle|sont-ils|sont-elles)\b|[àâçéèêëîïôûùüÿœ]",
    re.IGNORECASE,
)


@lru_cache(maxsize=2)
def _mt(direction):
    import torch
    from huggingface_hub import try_to_load_from_cache
    from safetensors.torch import load_file
    from transformers import MarianConfig, MarianMTModel, MarianTokenizer
    from config import CPU_THREADS

    torch.set_num_threads(CPU_THREADS)
    name = MT_MODELS[direction]
    tokenizer = MarianTokenizer.from_pretrained(name, local_files_only=True)

    if direction == "en-fr":
        # The main revision of opus-mt-en-fr contains a legacy pickle checkpoint.
        # PyTorch correctly rejects it with weights_only=True. Use the official,
        # verified safetensors conversion already present in the local HF cache;
        # never fall back to unsafe pickle loading.
        safe_revision = "c96fcd7f38a4c0d1ac9b61e255b47f3f7ff55e5e"
        safe_path = try_to_load_from_cache(name, "model.safetensors", revision=safe_revision)
        if isinstance(safe_path, str):
            config = MarianConfig.from_pretrained(name, local_files_only=True)
            state_dict = load_file(safe_path, device="cpu")
            model = MarianMTModel.from_pretrained(None, config=config, state_dict=state_dict).eval()
        else:
            # If that verified safe checkpoint is not cached, fail closed. The
            # caller's local Ollama translation fallback handles this case.
            model = MarianMTModel.from_pretrained(
                name, use_safetensors=True, local_files_only=True
            ).eval()
    else:
        model = MarianMTModel.from_pretrained(
            name, use_safetensors=True, local_files_only=True
        ).eval()
    return tokenizer, model


def translate(q, direction):
    tok, mt = _mt(direction)
    batch = tok([q], return_tensors="pt", padding=True)
    out = mt.generate(**batch, max_new_tokens=128)
    return tok.decode(out[0], skip_special_tokens=True)


def detect_lang(q):
    """'en' si la question est détectée comme anglaise, sinon 'fr' (le système gère fr et en)."""
    # langdetect is unreliable on short questions; strong French question words
    # and accented French characters provide a stable signal for this bilingual UI.
    if _FR_STRONG_MARKER.search(q):
        return "fr"
    try:
        language = detect(q)
        return language if language in ("en", "fr") else "en"
    except Exception:
        return "en"


def prepare_query(q, doc_lang="en", use_glossary=False):
    """Retourne (langue de la question, question originale, question pour la recherche).

    La question est traduite dans la langue du document quand c'est possible (fr <-> en).
    """
    q_lang = detect_lang(q)
    target = doc_lang if doc_lang in ("en", "fr") else q_lang
    if q_lang == target:
        return q_lang, q, q
    try:
        q_search = translate(q, f"{q_lang}-{target}")
    except Exception as exc:
        logger.warning(
            "Traduction %s vers %s indisponible; la recherche continue avec la question originale (%s).",
            q_lang, target, exc,
        )
        q_search = q
    if use_glossary and target == "en":
        for pat, rep in GLOSSARY.items():
            q_search = re.sub(pat, rep, q_search, flags=re.I)
    return q_lang, q, q_search
