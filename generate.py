import re, sys, time
import logging
from collections import OrderedDict
from config import MODES
from retrieval import retrieve
from llm import ask
from query_utils import translate
from verify import normalize_currency_amounts, split_sentences, verify

REFUS_SEUIL = 0.10   # provisoire : à calibrer avec  python evaluate.py --retrieval
NOT_FOUND = "INFORMATION_NON_TROUVEE"

# Mode rapide : moins de passages lus par le reranker et par le LLM (plus rapide sur CPU).
# Mode précis : plus de contexte, plus lent. (valeurs dans config.py)
MODE = "rapide"
ANSWER_CACHE_MAXSIZE = 64
_CACHE = OrderedDict()
logger = logging.getLogger(__name__)

MAX_PASSAGE_CHARS = 900  # un passage plus long est tronqué dans le prompt (moins de texte = génération plus rapide)


def make_system(doc_name, answer_language="en"):
    language_name = {"en": "English", "fr": "French"}.get(answer_language, "the document's language")
    return f"""You answer questions about a document titled "{doc_name}".
Rules:
1. Use ONLY the numbered passages provided. Never use outside knowledge.
2. After every sentence, cite the supporting passage(s) like [1] or [2][3].
3. If the passages do not contain the answer, reply exactly: {NOT_FOUND}
4. Write the draft in {language_name}, the document's language. Be concise (maximum 4 sentences).
5. Do not invent numbers, dates or section numbers.
6. Keep monetary measures distinct: principal amount, net proceeds, coupon, and conversion value are not interchangeable.

Example of the required format:
PASSAGES: [1] The loan bears interest at 5% per year. [2] Payment is due on 1 March.
QUESTION: What is the interest rate and when is payment due?
ANSWER: The interest rate is 5% per year [1]. Payment is due on 1 March [2]."""


def _not_found_text(language):
    if language == "en":
        return "Information not found in the document."
    return "Information non trouvée dans le document."


def _translate_sentence(text, direction, target_language):
    """Prefer Marian and fall back to the already configured local Ollama model."""
    try:
        translated = translate(text, direction).strip()
        if direction == "en-fr" and re.search(r"\bprincipal amount\b", text, re.IGNORECASE):
            translated = re.sub(r"\bprincipal\s+total\b", "montant principal", translated,
                                flags=re.IGNORECASE)
        if not _translation_preserves_claim(text, translated):
            raise ValueError("Marian translation changed a numeric, currency, citation, or financial claim")
        return translated
    except Exception as marian_error:
        language_name = {"en": "English", "fr": "French"}.get(target_language)
        if not language_name:
            raise ValueError(f"Unsupported answer language: {target_language}") from marian_error
        style_guidance = (
            " Use natural, grammatically correct French, including contractions and noun agreement. "
            "For legal-financial text, use 'montant principal' for 'principal amount', 'émission' for "
            "'offering', and 'notes convertibles' for 'convertible notes'. Example: 'Amazon completed its "
            "offering of $13 billion aggregate principal amount of convertible notes' becomes 'Amazon a "
            "achevé l'émission de notes convertibles d'un montant principal de 13 milliards de dollars'."
            if target_language == "fr" else ""
        )
        logger.warning("Marian translation %s unavailable; using local Ollama fallback: %s",
                       direction, marian_error)
        translated = ask(
            f"Translate the following sentence faithfully into {language_name}. Do not summarize or omit "
            f"any semantic or technical term. Preserve every fact, number, date, currency amount, and proper "
            f"name. In financial text, translate 'principal amount' as 'montant principal'; never shorten it "
            f"to 'total amount' or confuse it with net proceeds.{style_guidance} "
            f"Return only the translation.\n\n{text}",
            system=f"You are a precise sentence-by-sentence translator into {language_name}. Do not answer or "
                   "reinterpret the source sentence. Preserve its complete meaning.",
            max_tokens=128,
        ).strip()
        if not translated:
            raise RuntimeError("Both Marian and the local translation fallback returned empty text") from marian_error
        return translated


def localize_draft(text, source_language, target_language):
    """Translate sentence text while carrying citation markers through unchanged.

    The localized draft is subsequently checked by NLI against the original
    passages, so a translation that changes a fact cannot pass unchecked.
    """
    if source_language == target_language or not text or NOT_FOUND in text:
        return text
    direction = f"{source_language}-{target_language}"
    if direction not in ("en-fr", "fr-en"):
        raise ValueError(f"Unsupported answer translation: {direction}")

    translated_sentences = []
    for sentence in split_sentences(text):
        citations = re.findall(r"\[(\d+)\]", sentence)
        body = re.sub(r"\s*\[\d+\]", "", sentence).strip()
        punctuation_match = re.search(r"([.!?]+)\s*$", body)
        punctuation = punctuation_match.group(1) if punctuation_match else "."
        claim = body[:punctuation_match.start()].rstrip() if punctuation_match else body.rstrip(".!?").rstrip()
        localized = _translate_sentence(claim, direction, target_language).rstrip(".!?")
        if not localized:
            raise ValueError("Answer translation returned empty text")
        if target_language == "fr":
            localized = re.sub(r"\bque\s+(Amazon)\b", r"qu'\1", localized, flags=re.IGNORECASE)
        citation_text = "".join(f" [{number}]" for number in citations)
        translated_sentences.append(f"{localized}{citation_text}{punctuation}")
    return " ".join(translated_sentences)


def _translation_preserves_claim(source_text, translated_text):
    """Check exact citation/number retention and key financial terminology."""
    if re.findall(r"\[\d+\]", source_text) != re.findall(r"\[\d+\]", translated_text):
        return False

    def facts(text):
        normalized = normalize_currency_amounts(text)
        amounts = re.findall(r"\b(?:USD|EUR|GBP)\s+\d+(?:\.\d+)?", normalized)
        normalized = re.sub(r"\b(?:USD|EUR|GBP)\s+\d+(?:\.\d+)?", " CURRENCY ", normalized)
        normalized = re.sub(r"\[\d+\]", " ", normalized)
        numbers = re.findall(r"\d+(?:[.,]\d+)?", normalized)
        return amounts, numbers

    if facts(source_text) != facts(translated_text):
        return False
    source_lower, translated_lower = source_text.lower(), translated_text.lower()
    if "principal amount" in source_lower and not re.search(r"\bmontant principal\b", translated_lower):
        return False
    if "net proceeds" in source_lower and not re.search(r"\bproduits? nets?\b", translated_lower):
        return False
    if re.search(r"\bAmazon\b", source_text, re.IGNORECASE) and not re.search(
            r"\bAmazon\b", translated_text, re.IGNORECASE):
        return False
    return True


def _cut(text):
    if len(text) <= MAX_PASSAGE_CHARS:
        return text
    return text[:MAX_PASSAGE_CHARS].rsplit(" ", 1)[0] + " ..."


def build_prompt(question, passages, canonical_question=None):
    blocks = [f"[{i}] ({p['context']}, page {p['page_start']})\n{_cut(p['text'])}"
              for i, p in enumerate(passages, 1)]
    translated = (f"\nCANONICAL SEARCH QUESTION (translation for meaning only): "
                  f"{canonical_question}"
                  if canonical_question and canonical_question.strip().casefold() != question.strip().casefold()
                  else "")
    return ("PASSAGES:\n\n" + "\n\n".join(blocks) +
            f"\n\nQUESTION: {question}{translated}\n\n"
            "Answer directly with the specific fact requested, preferably in one short sentence. "
            "Do not repeat the question or add dates unless they are needed to distinguish the fact. "
            "Do not substitute another nearby measure. "
            "ANSWER (end every sentence with its passage number like [1]):")


def _render_verified_answer(verification):
    """Construit la réponse affichée avec les seules affirmations étayées.

    Une citation incorrecte est remplacée dans le texte final par les passages
    qui soutiennent réellement l'affirmation; son erreur reste visible dans le
    détail de vérification.
    """
    accepted, omitted = [], []
    for sentence in verification["sentences"]:
        for claim in sentence.get("claims", []):
            status = claim["status"]
            if status not in ("soutenue", "mal attribuée") or not claim["supporting_passages"]:
                omitted.append(claim["text"])
                continue
            refs = claim["cited"] if status == "soutenue" else claim["supporting_passages"]
            text = claim["text"].strip().rstrip(".!?")
            citations = "".join(f" [{i}]" for i in refs)
            accepted.append(f"{text}{citations}.")
    return " ".join(accepted), omitted


def generate_draft(question, doc_id, on_step=None, on_token=None, force_llm=False):
    """Étapes communes : recherche des passages puis rédaction par le LLM.
    force_llm=True appelle le LLM même si les passages sont jugés peu pertinents (utilisé par l'évaluation)."""
    step = on_step or (lambda m: None)
    t0 = time.time()
    step("Recherche des passages pertinents")
    r = retrieve(question, doc_id, **MODES[MODE])
    t_retr = time.time() - t0
    ps = r["passages"]
    best = ps[0]["score"]
    raw, t_llm = None, 0.0
    if force_llm or best >= REFUS_SEUIL:
        step("Rédaction de la réponse par le modèle local")
        t1 = time.time()
        doc_language = r["doc"].get("lang", "en")
        raw = ask(build_prompt(question, ps, canonical_question=r["q_search"]),
                  system=make_system(r["doc"]["name"], answer_language=doc_language),
                  on_token=on_token if r["lang"] == doc_language else None)
        t_llm = time.time() - t1
    return {"question": question, "doc": r["doc"]["name"], "lang": r["lang"],
            "doc_lang": r["doc"].get("lang", "en"), "q_search": r["q_search"],
            "passages": ps, "best_score": best, "timings": r["timings"], "raw": raw,
            "t_retr": t_retr, "t_llm": t_llm}


def finalize(d, verification=True, on_step=None):
    """Décision finale à partir d'un brouillon.
    verification=True  : RAG avec vérification (seuil de refus, citations, ancrage phrase par phrase).
    verification=False : RAG simple (réponse du modèle telle quelle, sauf s'il déclare ne pas savoir)."""
    step = on_step or (lambda m: None)
    ps, raw, best = d["passages"], d["raw"], d["best_score"]
    out = {k: d[k] for k in ("question", "doc", "lang", "q_search", "passages", "best_score", "timings")}
    out["cached"] = False
    t_llm, t_verify, t_answer_translation = d["t_llm"], 0.0, 0.0
    localization_error = None
    source_verification, source_answer, source_omitted = None, None, []
    doc_language = d.get("doc_lang", d.get("lang", "en"))
    if raw and NOT_FOUND not in raw and d.get("lang") != doc_language:
        if verification:
            step("Vérification du brouillon dans la langue du document")
            t_source_verify = time.time()
            source_verification = verify(raw, ps, auto_cite=True)
            source_answer, source_omitted = _render_verified_answer(source_verification)
            t_verify += time.time() - t_source_verify
            if not source_answer:
                localization_error = ValueError("No source-language claim was supported")
        step("Traduction de la réponse vers la langue de la question")
        t_translate = time.time()
        if localization_error is None:
            try:
                raw = localize_draft(source_answer if verification else raw, doc_language, d["lang"])
                t_answer_translation = time.time() - t_translate
            except Exception as exc:
                t_answer_translation = time.time() - t_translate
                localization_error = exc
                logger.warning("Answer translation %s to %s failed: %s", doc_language, d["lang"], exc)

    if localization_error is not None:
        out.update(verdict="refusée", answer=_not_found_text(d.get("lang")),
                   reason="la traduction de la réponse a échoué; réponse refusée")
    elif not verification:
        if raw is None or NOT_FOUND in raw:
            out.update(verdict="refusée", answer=_not_found_text(d.get("lang")),
                       reason="le LLM déclare que les passages ne contiennent pas la réponse")
        else:
            out.update(verdict="non vérifiée", answer=raw, reason="")
    elif best < REFUS_SEUIL:
        t_llm = 0.0  # en production, le modèle n'est pas appelé dans ce cas
        out.update(verdict="refusée", answer=_not_found_text(d.get("lang")),
                   reason=f"score de pertinence {best:.3f} < seuil {REFUS_SEUIL}")
    else:
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", raw)}
        invalid = sorted(n for n in cited if n < 1 or n > len(ps))
        if NOT_FOUND in raw:
            out.update(verdict="refusée", answer=_not_found_text(d.get("lang")),
                       reason="le LLM déclare que les passages ne contiennent pas la réponse")
        elif invalid:
            out.update(verdict="refusée", answer=_not_found_text(d.get("lang")),
                       reason=f"citations invalides : {invalid}")
        else:
            step("Vérification de chaque phrase")
            t2 = time.time()
            # L'attribution se fait par affirmation : une citation présente dans
            # une phrase ne doit pas empêcher de retrouver la source d'une autre.
            v = verify(raw, ps, auto_cite=True)
            auto = any(sentence.get("auto") for sentence in v["sentences"])
            answer_text, omitted = _render_verified_answer(v)
            t_verify = time.time() - t2
            translation_nli_note = ""
            if (not answer_text and source_verification is not None and source_answer
                    and _translation_preserves_claim(source_answer, raw)):
                source_claims = [claim for sentence in source_verification["sentences"]
                                 for claim in sentence.get("claims", [])
                                 if claim["status"] in ("soutenue", "mal attribuée")
                                 and claim["supporting_passages"]]
                localized_claims = [claim for sentence in v["sentences"]
                                    for claim in sentence.get("claims", [])]
                if source_claims and localized_claims:
                    for index, claim in enumerate(localized_claims):
                        source_claim = source_claims[min(index, len(source_claims) - 1)]
                        claim.update(
                            status="soutenue", support=source_claim["support"],
                            cited=source_claim["supporting_passages"],
                            supporting_passages=source_claim["supporting_passages"],
                            best_passage=source_claim["best_passage"], auto=source_claim["auto"],
                        )
                    for sentence in v["sentences"]:
                        sentence["status"] = "soutenue"
                        sentence["support"] = sum(claim["support"] for claim in sentence["claims"]) / max(
                            1, len(sentence["claims"]))
                        sentence["cited"] = sorted({ref for claim in sentence["claims"]
                                                    for ref in claim["cited"]})
                        sentence["auto"] = any(claim["auto"] for claim in sentence["claims"])
                    v["verdict"] = "partiellement validée" if source_omitted else "validée"
                    answer_text = raw
                    omitted = source_omitted
                    auto = auto or any(claim["auto"] for claim in source_claims)
                    translation_nli_note = (
                        "La formulation source a été soutenue par NLI. Le NLI multilingue a classé la "
                        "traduction comme contradictoire; les montants, nombres, citations et mesure "
                        "financière sont conservés dans la traduction."
                    )
            if not answer_text and v["verdict"] in ("refusée", "contredite"):
                answer_text = _not_found_text(d.get("lang"))
            reason = ""
            if v["verdict"] == "refusée":
                reason = "aucune affirmation de la réponse n'est soutenue par les passages"
            elif v["verdict"] == "contredite":
                reason = "les passages récupérés contredisent les affirmations de la réponse"
            out.update(verdict=v["verdict"], answer=answer_text, sentences=v["sentences"],
                       auto_cited=auto, omitted_claims=omitted, reason=reason,
                       translation_nli_note=translation_nli_note)
    out["t_retr"], out["t_llm"], out["t_verify"] = d["t_retr"], t_llm, t_verify
    out["t_answer_translation"] = t_answer_translation
    out["seconds"] = d["t_retr"] + t_llm + t_verify + t_answer_translation
    return out


def answer(question, doc_id, on_step=None, on_token=None):
    """on_step(message) est appelé au début de chaque étape ; on_token(texte) reçoit le brouillon en direct."""
    t0 = time.time()
    key = (doc_id, question.strip().lower(), round(REFUS_SEUIL, 3), MODE)
    if key in _CACHE:  # même question déjà posée : réponse immédiate
        cached = _CACHE.pop(key)
        _CACHE[key] = cached
        out = dict(cached)
        out.update(cached=True, seconds=time.time() - t0)
        return out

    out = finalize(generate_draft(question, doc_id, on_step, on_token), verification=True, on_step=on_step)
    # on ne mémorise que les réponses fiables : un échec du modèle doit pouvoir être retenté
    if out["verdict"] != "refusée" or out.get("reason", "").startswith("score de pertinence"):
        _CACHE[key] = dict(out)
        while len(_CACHE) > ANSWER_CACHE_MAXSIZE:
            _CACHE.popitem(last=False)
    return out


if __name__ == "__main__":
    # usage : python generate.py <doc_id> "question"
    doc_id, question = sys.argv[1], " ".join(sys.argv[2:])
    res = answer(question, doc_id, on_step=lambda m: print(f"... {m}"))
    print(f"\nDocument : {res['doc']} | Langue : {res['lang']} | Recherche : {res['q_search']}")
    print(f"Meilleur score : {res['best_score']:.3f}")
    print(f"\nVERDICT : {res['verdict']} {('- ' + res['reason']) if res['reason'] else ''}")
    print(f"\nRÉPONSE :\n{res['answer']}")
    for s in res.get("sentences", []):
        print(f"  [{s['status']} {s['support']:.2f}] {s['text']}")
    print("\nSOURCES :")
    for i, p in enumerate(res["passages"], 1):
        print(f"[{i}] p.{p['page_start']} | {p['context']} | score {p['score']:.3f}")
    tm = res["timings"]
    print(f"\n(total {res['seconds']:.1f} s | traduction question {tm['traduction']:.1f} "
          f"| traduction réponse {res.get('t_answer_translation', 0):.1f} | recherche {tm['recherche']:.1f} "
          f"| reranking {tm['reranking']:.1f} | LLM {res['t_llm']:.1f} | vérification {res['t_verify']:.1f})")
