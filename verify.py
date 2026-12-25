"""Vérification NLI des affirmations et de leurs citations.

Le modèle est chargé uniquement au premier appel : importer le module ne réserve
pas la mémoire nécessaire à mDeBERTa.
"""
import re
from decimal import Decimal, InvalidOperation
from functools import lru_cache

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
ENTAIL_SEUIL = 0.50  # seuil NLI provisoire, pas une probabilité de vérité
CONTRADICTION_SEUIL = 0.50  # score de classe NLI, pas une probabilité
NLI_BATCH_SIZE = 4

_NUMBER = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
_SCALE = r"trillions?|billions?|millions?|thousands?|milliards?|tn|bn|mn|m|k"
_CURRENCY_AMOUNT = re.compile(
    rf"(?P<symbol>[$€£])\s*(?P<number>{_NUMBER})\s*(?P<scale>{_SCALE})?(?!\w)",
    re.IGNORECASE,
)
_CURRENCY_WORD_AMOUNT = re.compile(
    rf"(?P<number>{_NUMBER})\s+(?P<scale>{_SCALE})\s+(?P<de>de\s+)?"
    r"(?P<currency>USD|EUR|GBP|dollars?|euros?|pounds?|livres?)\b",
    re.IGNORECASE,
)
_CURRENCY_CODES = {"$": "USD", "€": "EUR", "£": "GBP"}
_CURRENCY_SCALES = {
    "k": Decimal("1000"), "thousand": Decimal("1000"),
    "m": Decimal("1000000"), "mn": Decimal("1000000"), "million": Decimal("1000000"),
    "bn": Decimal("1000000000"), "billion": Decimal("1000000000"),
    "tn": Decimal("1000000000000"), "trillion": Decimal("1000000000000"),
    "milliard": Decimal("1000000000"), "milliards": Decimal("1000000000"),
}


def normalize_currency_amounts(text: str) -> str:
    """Canonicalise currency amounts for NLI without changing displayed text."""
    def format_amount(symbol, number, scale, decimal_comma=False):
        try:
            grouped = re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", number)
            normalized_number = number.replace(",", "") if grouped and not decimal_comma else number.replace(",", ".")
            amount = Decimal(normalized_number)
            amount *= _CURRENCY_SCALES.get((scale or "").lower(), Decimal("1"))
        except InvalidOperation:
            return None
        return f"{symbol} {format(amount.normalize(), 'f')}"

    def replace_symbol(match):
        value = format_amount(_CURRENCY_CODES[match.group("symbol")], match.group("number"), match.group("scale"))
        return value or match.group(0)

    def replace_word(match):
        currency = match.group("currency").lower()
        code = "USD" if currency in ("usd", "dollar", "dollars") else (
            "EUR" if currency in ("eur", "euro", "euros") else "GBP"
        )
        french_decimal = bool(match.group("de")) or match.group("scale").lower().startswith("milliard")
        value = format_amount(code, match.group("number"), match.group("scale"), french_decimal)
        return value or match.group(0)

    return _CURRENCY_WORD_AMOUNT.sub(replace_word, _CURRENCY_AMOUNT.sub(replace_symbol, text))


@lru_cache(maxsize=1)
def _load_nli():
    """Charge le modèle NLI à la demande, une seule fois par processus."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from config import NLI_CPU_THREADS

    torch.set_num_threads(NLI_CPU_THREADS)
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).eval()
    labels = {int(i): label.lower() for i, label in model.config.id2label.items()}
    class_ids = {}
    for index, label in labels.items():
        if label.startswith("entail"):
            class_ids["entailment"] = index
        elif label.startswith("neutral"):
            class_ids["neutral"] = index
        elif label.startswith("contrad"):
            class_ids["contradiction"] = index
    if set(class_ids) != {"entailment", "neutral", "contradiction"}:
        raise ValueError(f"Labels NLI inattendus : {labels}")
    return torch, tokenizer, model, class_ids


def entailment(premise: str, hypothesis: str) -> float:
    """Retourne le score softmax NLI pour une paire premise/hypothèse."""
    return entailment_scores([premise], hypothesis)[0]


def entailment_scores(premises: list[str], hypothesis: str) -> list[float]:
    """Retourne les scores entailment des passages pour compatibilité d'API."""
    return [scores["entailment"] for scores in nli_class_scores(premises, hypothesis)]


def nli_class_scores(premises: list[str], hypothesis: str) -> list[dict[str, float]]:
    """Retourne les trois scores NLI par passage, en lots de taille bornée."""
    if not premises:
        return []
    torch, tokenizer, model, class_ids = _load_nli()
    normalized_hypothesis = normalize_currency_amounts(hypothesis)
    normalized_premises = [normalize_currency_amounts(premise) for premise in premises]
    scores = []
    for start in range(0, len(normalized_premises), NLI_BATCH_SIZE):
        batch = normalized_premises[start:start + NLI_BATCH_SIZE]
        encoded = tokenizer(batch, [normalized_hypothesis] * len(batch), return_tensors="pt", padding=True,
                            truncation=True, max_length=512)
        with torch.inference_mode():
            logits = model(**encoded).logits
        batch_scores = torch.softmax(logits, dim=-1).tolist()
        scores.extend({label: float(row[index]) for label, index in class_ids.items()}
                      for row in batch_scores)
    return scores


def split_sentences(answer: str):
    """Sépare les phrases en gardant les références accolées à leur phrase."""
    text = re.sub(
        r"([.!?])\s*((?:\[\d+\]\s*)+)",
        lambda match: " " + match.group(2).strip() + match.group(1) + " ",
        answer,
    )
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


_CLAUSE_LINK = re.compile(
    r"\s*(?:;\s*|,\s+(?=(?:and|or|but|while|et|ou|mais|tandis que)\s+)|"
    r"\s+(?=(?:and|or|but|while|et|ou|mais|tandis que)\s+(?:the|a|an|these|those|they|it|he|she|"
    r"their|its|all|each|every|interest|principal|payment|payments|notes|les|des|ces|ils|elles|"
    r"il|elle|le|la|un|une|leur|leurs|tout|tous|chaque|intérêts|paiement|principal|"
    r"amazon|les porteurs|holders|l['’])\b))\s*",
    re.IGNORECASE,
)


def split_claims(sentence: str):
    """Divise prudemment une phrase composée en affirmations évaluables.

    Les coordinations nominales (par exemple « trustee and agent ») restent
    intactes; les séparateurs de propositions explicites sont privilégiés.
    """
    text = re.sub(r"\s*\[\d+\]", "", sentence).strip().rstrip(".!?")
    pieces = [piece.strip(" ,;:") for piece in _CLAUSE_LINK.split(text) if piece.strip(" ,;:")]
    if len(pieces) == 1:
        shared_second = re.search(
            r"\s+(?:and|et)\s+(?P<second>(?:mature|matures|matured|is|are|was|were|has|have|had|"
            r"carry|carries|pay|pays|paid|arrive|arrivent|porte|portent|est|sont|"
            r"sera|seront|comprend|comprennent|repr[eé]sente|repr[eé]sentent)\b.+)$",
            text, re.IGNORECASE,
        )
        first_predicate = re.search(
            r"\b(?:carry|carries|pay|pays|bear|bears|mature|matures|is|are|was|were|"
            r"has|have|had|arrive|arrivent|porte|portent|est|sont|comprend|comprennent|"
            r"représente|représentent)\b",
            text, re.IGNORECASE,
        )
        if shared_second and first_predicate:
            subject = text[:first_predicate.start()].strip()
            if re.match(r"^(?:the|these|those|les|ces|le|la|un|une)\b", subject, re.IGNORECASE):
                pieces = [text[:shared_second.start()].strip(),
                          f"{subject} {shared_second.group('second').strip()}"]
    if len(pieces) <= 1 or any(len(piece) < 18 for piece in pieces):
        return [text] if text else []
    return pieces


def _premise_sentences(text: str) -> list[str]:
    """Split a passage only for a second NLI look when adjacent facts conflict."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if len(part.split()) >= 4]


def verify(answer: str, passages: list, auto_cite: bool = False):
    """Évalue chaque affirmation contre tous les passages et vérifie ses citations.

    ``support`` et les scores des affirmations sont des scores NLI de classe,
    non calibrés et non interprétables comme probabilités de vérité.
    """
    sentences = []
    for sentence in split_sentences(answer):
        cited = sorted({int(value) for value in re.findall(r"\[(\d+)\]", sentence)})
        valid_cited = [index for index in cited if 1 <= index <= len(passages)]
        claims = []
        for claim_text in split_claims(sentence):
            class_scores = (nli_class_scores([passage["text"] for passage in passages], claim_text)
                            if passages else [])
            scores = [value["entailment"] for value in class_scores]
            contradiction_scores = [value["contradiction"] for value in class_scores]
            supporting = [i + 1 for i, value in enumerate(class_scores)
                          if value["entailment"] >= ENTAIL_SEUIL
                          and value["entailment"] > value["contradiction"]]
            contradicted = [i + 1 for i, value in enumerate(class_scores)
                            if value["contradiction"] >= CONTRADICTION_SEUIL
                            and value["contradiction"] > value["entailment"]]
            # A chunk can place a fact and a nearby, different measure (for
            # example principal amount and net proceeds) in adjacent sentences.
            # If a whole-chunk pair looks contradictory, retry that same source
            # passage sentence by sentence without changing thresholds or citation IDs.
            for index, value in enumerate(class_scores):
                if (value["contradiction"] < CONTRADICTION_SEUIL
                        or value["contradiction"] <= value["entailment"]):
                    continue
                fragments = _premise_sentences(passages[index]["text"])
                if len(fragments) < 2:
                    continue
                fragment_scores = nli_class_scores(fragments, claim_text)
                supported_fragment = [fragment for fragment in fragment_scores
                                      if fragment["entailment"] >= ENTAIL_SEUIL
                                      and fragment["entailment"] > fragment["contradiction"]]
                if supported_fragment:
                    if index + 1 not in supporting:
                        supporting.append(index + 1)
                    scores[index] = max(scores[index], max(item["entailment"] for item in supported_fragment))
            cited_supporting = [i for i in valid_cited if i in supporting]
            best_passage = max(range(len(scores)), key=scores.__getitem__) + 1 if scores else None
            best_score = max(scores, default=0.0)
            auto = False

            if supporting and cited_supporting:
                status = "soutenue"
                cited_for_claim = cited_supporting
            elif supporting and valid_cited:
                status = "mal attribuée"
                cited_for_claim = []
            elif supporting and auto_cite:
                status = "soutenue"
                cited_for_claim = [best_passage]
                auto = True
            elif supporting:
                status = "non citée"
                cited_for_claim = []
            elif contradicted:
                status = "contredite"
                cited_for_claim = []
            else:
                status = "non soutenue" if valid_cited else "non citée"
                cited_for_claim = []

            claims.append({
                "text": claim_text,
                "status": status,
                "support": best_score,
                "contradiction_score": max(contradiction_scores, default=0.0),
                "cited": cited_for_claim,
                "original_cited": valid_cited,
                "supporting_passages": supporting,
                "best_passage": best_passage,
                "auto": auto,
            })

        statuses = [claim["status"] for claim in claims]
        if statuses and all(status == "soutenue" for status in statuses):
            status = "soutenue"
        elif any(value in ("soutenue", "mal attribuée") for value in statuses):
            status = "partiellement soutenue" if any(
                value in ("non soutenue", "non citée", "contredite") for value in statuses
            ) else "mal attribuée"
        elif "contredite" in statuses:
            status = "contredite"
        elif "non soutenue" in statuses:
            status = "non soutenue"
        else:
            status = "non citée"

        support = sum(claim["support"] for claim in claims) / len(claims) if claims else 0.0
        cited_for_sentence = sorted({i for claim in claims for i in claim["cited"]})
        best_claim = max(claims, key=lambda claim: claim["support"], default={})
        sentences.append({
            "text": re.sub(r"\s*\[\d+\]", "", sentence).strip(),
            "cited": cited_for_sentence,
            "original_cited": valid_cited,
            "status": status,
            "support": support,
            "best_passage": best_claim.get("best_passage"),
            "auto": any(claim["auto"] for claim in claims),
            "claims": claims,
        })

    if sentences and all(sentence["status"] == "soutenue" for sentence in sentences):
        verdict = "validée"
    elif not any(claim["status"] in ("soutenue", "mal attribuée")
                  for sentence in sentences for claim in sentence["claims"]):
        verdict = "contredite" if any(claim["status"] == "contredite"
                                      for sentence in sentences for claim in sentence["claims"]) else "refusée"
    else:
        verdict = "partiellement validée"
    return {"verdict": verdict, "sentences": sentences}
