"""Évaluation du système (cahier des charges, section 11).

Étapes, dans l'ordre conseillé :

  python evaluate.py --check          Vérifie le jeu de test contre le document (rapide, aucun modèle chargé).
  python evaluate.py --retrieval      Recall@k, MRR et calibration du seuil de refus (quelques minutes).
  python evaluate.py --run            Évaluation complète, RAG simple contre RAG avec vérification (longue :
                                      environ 1 minute par question). Reprise possible avec --resume.
  python evaluate.py --annotations eval/results/annotations_<nom>.csv
                                      Précision / rappel de la détection d'affirmations non soutenues,
                                      après annotation manuelle du fichier produit par --run.

Options : --doc amazon  --questions eval/questions_amazon.json  --name essai1  --resume
          --limit 5  --mode-recherche rapide|précis  --seuil 0.15
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict

RESULTS_DIR = os.path.join("eval", "results")
NOT_FOUND = "INFORMATION_NON_TROUVEE"


# ---------- normalisation et comparaison de textes ----------
def norm(s):
    """Minuscules, apostrophes, espaces, séparateurs de milliers et virgule décimale normalisés."""
    s = s.lower()
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'),
                 ("\u00a0", " "), ("\u202f", " ")):
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", s)          # 1 000 -> 1000
    while re.search(r"(\d),(\d{3})(?!\d)", s):              # 1,000 -> 1000
        s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)                   # 0,75 -> 0.75
    s = re.sub(r"(\d) %", r"\1%", s)                        # 75 % -> 75%
    return s.strip()


def contains(text_norm, alt):
    """Vrai si l'alternative figure dans le texte déjà normalisé (mot entier pour les mots simples)."""
    a = norm(alt)
    if re.fullmatch(r"[\w\- ]+", a):
        return re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text_norm) is not None
    return a in text_norm


def answer_matches(q, answer):
    """Tous les groupes de mots-clés doivent être présents (dans chaque groupe, une alternative suffit)."""
    t = norm(answer)
    groups = q.get("reponse_contient", [])
    return bool(groups) and all(any(contains(t, alt) for alt in g) for g in groups)


def trap_triggered(q, answer):
    t = norm(answer)
    return any(contains(t, e) for e in q.get("erreur_si_contient", []))


def is_relevant(q, passage_text):
    t = norm(passage_text)
    return any(contains(t, ev) for ev in q.get("preuves", []))


# ---------- données ----------
def load_questions(path):
    with open(path, encoding="utf-8") as f:
        qs = json.load(f)
    for q in qs:
        for key in ("id", "question", "type", "langue"):
            assert key in q, f"champ '{key}' manquant dans {q.get('id', q)}"
    return qs


def load_chunks(doc):
    with open(os.path.join("docs", doc, "chunks.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def answerable(q):
    return q["type"] != "sans_reponse"


def pct(x, n):
    return f"{100 * x / n:.0f} %" if n else "n/a"


# ---------- 1. contrôle du jeu de test ----------
def cmd_check(args):
    qs, chunks = load_questions(args.questions), load_chunks(args.doc)
    normed = [(c, norm(c["text"])) for c in chunks]
    bad = 0
    print(f"{len(qs)} questions, {len(chunks)} passages dans le document '{args.doc}'\n")
    for q in qs:
        if answerable(q):
            parts, ok = [], True
            for ev in q["preuves"]:
                pages = sorted({c["page_start"] for c, t in normed if contains(t, ev)})
                if pages:
                    parts.append(f"« {ev[:40]} » : p.{', '.join(map(str, pages))}")
                else:
                    ok = False
                    parts.append(f"« {ev[:40]} » : INTROUVABLE")
            print(f"{q['id']} {'OK ' if ok else '[!]'} {q['question'][:55]}\n      {' | '.join(parts)}")
            bad += not ok
        else:
            hits = [(c["page_start"], s) for c, t in normed for s in q.get("absent_si_contient", []) if contains(t, s)]
            if hits:
                bad += 1
                print(f"{q['id']} [!] SANS RÉPONSE mais le document contient : "
                      + ", ".join(f"« {s} » p.{p}" for p, s in sorted(set(hits))) + f"\n      {q['question']}")
            else:
                print(f"{q['id']} OK  (sans réponse) {q['question'][:55]}")
    n_a = sum(answerable(q) for q in qs)
    print(f"\n{n_a} questions avec réponse, {len(qs) - n_a} sans réponse.")
    print("Tout est cohérent." if not bad else
          f"{bad} question(s) à corriger : modifiez 'preuves' (texte exact présent dans un passage) "
          "ou retirez/remplacez la question.")


# ---------- 2. récupération et calibration du seuil ----------
def analyse_retrieval(q, passages):
    rel = [is_relevant(q, p["text"]) for p in passages] if answerable(q) else []
    rank = next((i + 1 for i, r in enumerate(rel) if r), None)
    return {"relevant": rel, "rank": rank}


def retrieval_metrics(records, ks=(1, 3, 5)):
    """Calcule Recall@k, Precision@k et MRR sur les questions avec réponse.

    Chaque record contient la liste booléenne ``relevant`` dans l'ordre classé
    et le rang du premier passage pertinent (ou ``None``).
    """
    count = len(records)
    metrics = {}
    for k in ks:
        metrics[f"recall@{k}"] = (
            sum(record["rank"] is not None and record["rank"] <= k for record in records) / count
            if count else None
        )
        metrics[f"precision@{k}"] = (
            sum(sum(record["relevant"][:k]) / k for record in records) / count
            if count else None
        )
    metrics["mrr"] = (
        sum(1 / record["rank"] for record in records if record["rank"] is not None) / count
        if count else None
    )
    return metrics


def calibrate(scores_a, scores_u):
    rows = []
    for i in range(0, 101):
        t = i / 100
        faux_refus = sum(s < t for s in scores_a)
        bons_refus = sum(s < t for s in scores_u)
        acc = ((len(scores_a) - faux_refus) + bons_refus) / max(1, len(scores_a) + len(scores_u))
        rows.append({"seuil": t, "faux_refus": faux_refus, "refus_corrects": bons_refus, "exactitude": acc})
    best = max(r["exactitude"] for r in rows)
    ts = [r["seuil"] for r in rows if r["exactitude"] == best]
    return rows, best, ts[len(ts) // 2]


def calibration_notice(n_answerable, n_unanswerable):
    """Explique les limites d'un seuil choisi et évalué sur le même petit jeu."""
    notice = ("Seuil exploratoire uniquement : il est choisi et mesuré sur le même jeu, "
              "donc son exactitude ne prédit pas la performance sur de nouvelles questions.")
    if n_answerable < 30 or n_unanswerable < 10:
        notice += (" Échantillon réduit ("
                   f"{n_answerable} avec réponse, {n_unanswerable} sans réponse) : "
                   "le seuil est particulièrement instable.")
    return notice


def cmd_retrieval(args):
    import config
    from retrieval import retrieve
    qs = load_questions(args.questions)[: args.limit or None]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    mode = config.MODES[args.mode_recherche]
    k = 5
    recs = []
    for i, q in enumerate(qs, 1):
        t0 = time.time()
        r = retrieve(q["question"], args.doc, k=k, pool=max(k, mode["pool"]))
        an = analyse_retrieval(q, r["passages"])
        recs.append({"q": q, "best": r["passages"][0]["score"], "timings": r["timings"], **an})
        print(f"[{i}/{len(qs)}] {q['id']} meilleur score {recs[-1]['best']:.3f}"
              + (f" | 1er passage pertinent au rang {an['rank']}" if answerable(q) and an["rank"] else
                 " | AUCUN passage pertinent" if answerable(q) else " | (sans réponse)")
              + f" | {time.time() - t0:.1f} s")
    A = [r for r in recs if answerable(r["q"])]
    U = [r for r in recs if not answerable(r["q"])]
    metrics = retrieval_metrics(A)
    print(f"\n=== Récupération (mode {args.mode_recherche}, top-{k}, {len(A)} questions avec réponse) ===")
    print(" | ".join(f"{name.upper()} = {value:.3f}" for name, value in metrics.items())
                  if A else "Aucune question avec réponse à évaluer.")
    for label, key in (("Traduction", "traduction"), ("Recherche dense + BM25", "recherche"),
                       ("Reranking", "reranking")):
        value = mean([record["timings"].get(key) for record in recs])
        print(f"Temps moyen {label.lower()} : {value:.2f} s" if value is not None
              else f"Temps moyen {label.lower()} : n/a")
    manques = [r["q"]["id"] for r in A if r["rank"] is None]
    if manques:
        print("Sans passage pertinent dans le top-k :", ", ".join(manques))
    if A and U:
        rows, best, t = calibrate([r["best"] for r in A], [r["best"] for r in U])
        print(f"\n=== Exploration du seuil de refus ({len(A)} avec réponse, {len(U)} sans réponse) ===")
        print(calibration_notice(len(A), len(U)))
        print("seuil | faux refus | refus corrects")
        for row in rows[::10]:
            print(f" {row['seuil']:.2f} | {row['faux_refus']:>2}/{len(A)}      | {row['refus_corrects']:>2}/{len(U)}")
        print(f"\nSeuil candidat sur ce jeu : {t:.2f} (exactitude apparente {100 * best:.0f} %). "
              "Ne pas reporter comme seuil de production sans calibration sur un jeu séparé.")
        path = os.path.join(RESULTS_DIR, f"calibration_seuil_{args.name}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
            w.writeheader()
            w.writerows(rows)
        print("Tableau complet :", path)
    else:
        print("\nCalibration impossible : il faut des questions avec et sans réponse.")


# ---------- 3. évaluation complète ----------
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def average_stage_timings(records, mode=None):
    """Moyennes par étape; les champs absents restent n/a plutôt que d'être inventés."""
    timings = {
        "traduction": mean([r.get("timings", {}).get("traduction") for r in records]),
        "recherche dense + BM25": mean([r.get("timings", {}).get("recherche") for r in records]),
        "reranking": mean([r.get("timings", {}).get("reranking") for r in records]),
        "génération LLM": mean([r.get("t_llm") for r in records]),
    }
    if mode is not None:
        timings["vérification NLI"] = mean([
            r["modes"][mode].get("t_verify") for r in records if mode in r.get("modes", {})
        ])
    return timings


def claim_faithfulness(sentences):
    """Part des affirmations que le NLI relie à au moins un passage.

    Une citation mal attribuée compte comme contenu soutenu, car la métrique
    porte sur le contenu. La qualité de citation est rapportée séparément.
    """
    claims = [claim for sentence in sentences for claim in sentence.get("claims", [])]
    if not claims:
        return None
    supported = sum(claim["status"] in ("soutenue", "mal attribuée") for claim in claims)
    return supported / len(claims)


def evaluate_one(q, d, generate, verify_mod):
    raw = d["raw"]
    ps = d["passages"]
    an = analyse_retrieval(q, ps)
    cites = {int(n) for n in re.findall(r"\[(\d+)\]", raw)}
    refuse_llm = NOT_FOUND in raw
    ground = {"sentences": []} if refuse_llm else verify_mod.verify(raw, ps, auto_cite=True)
    sents = ground["sentences"]
    faith = claim_faithfulness(sents)

    modes = {}
    for mode, verification in (("simple", False), ("verif", True)):
        out = generate.finalize(d, verification=verification)
        accepted = out["verdict"] != "refusée"
        if answerable(q):
            trap = accepted and trap_triggered(q, out["answer"])
            correct = accepted and answer_matches(q, out["answer"]) and not trap
        else:
            trap, correct = False, not accepted
        modes[mode] = {"verdict": out["verdict"], "reason": out.get("reason", ""), "answer": out["answer"],
                       "accepted": accepted, "correct": correct, "piege": trap,
                       "seconds": out["seconds"], "t_verify": out["t_verify"]}
    return {"id": q["id"], "type": q["type"], "langue": q["langue"], "question": q["question"],
            "answerable": answerable(q), "best_score": d["best_score"], "rank": an["rank"],
            "raw": raw, "timings": d["timings"], "t_retr": d["t_retr"], "t_llm": d["t_llm"],
            "citations_valides": bool(cites) and all(1 <= n <= len(ps) for n in cites),
            "faith": faith,
            "phrases": [{"text": claim["text"], "status": claim["status"],
                         "support": round(claim["support"], 3)}
                        for sentence in sents for claim in sentence.get("claims", [])],
            "modes": modes}


def summarize(recs):
    out = {}
    A = [r for r in recs if r["answerable"]]
    U = [r for r in recs if not r["answerable"]]
    for mode in ("simple", "verif"):
        ma = [r["modes"][mode] for r in A]
        mu = [r["modes"][mode] for r in U]
        accepted = [x for x in ma + mu if x["accepted"]]
        out[mode] = {
            "correctes": (sum(x["correct"] for x in ma), len(A)),
            "faux_refus": (sum(not x["accepted"] for x in ma), len(A)),
            "refus_corrects": (sum(x["correct"] for x in mu), len(U)),
            "fiables": (sum(x["correct"] for x in ma), len(accepted)),
            "pieges": (sum(x["piege"] for x in ma), len(A)),
            "faith": mean([r["faith"] for r in recs if r["modes"][mode]["accepted"]]),
            "unsupported": mean([1 - r["faith"] for r in recs
                                  if r["modes"][mode]["accepted"] and r["faith"] is not None]),
            "temps": mean([r["modes"][mode]["seconds"] for r in recs]),
        }
    return out


def write_reports(name, recs, args):
    import config
    os.makedirs(RESULTS_DIR, exist_ok=True)
    S = summarize(recs)
    timing_simple = average_stage_timings(recs, "simple")
    timing_verif = average_stage_timings(recs, "verif")
    A = [r for r in recs if r["answerable"]]
    ranks = [r["rank"] for r in A]
    k = config.MODES[args.mode_recherche]["k"]
    seuil = args.seuil if args.seuil is not None else None

    def cell(mode, key):
        c, n = S[mode][key]
        return f"{c}/{n} ({pct(c, n)})"

    def fmt(x, suffix=""):
        return "n/a" if x is None else f"{x:.2f}{suffix}"

    md = [f"# Résultats d'évaluation : {name}", "",
          f"- Document : `{args.doc}` | questions : {len(recs)} ({len(A)} avec réponse, {len(recs) - len(A)} sans réponse)",
          f"- Mode de recherche : {args.mode_recherche} (k = {k}) | profil : {config.PROFIL} "
          f"(LLM {config.LLM_MODEL}, reranker {config.RERANK_MODEL})",
          f"- Date : {time.strftime('%Y-%m-%d %H:%M')}" + (f" | seuil de refus : {seuil}" if seuil is not None else ""),
          "", "## RAG simple contre RAG avec vérification", "",
          "| Métrique | RAG simple | RAG avec vérification |", "| --- | --- | --- |",
          f"| Réponses correctes (questions avec réponse) | {cell('simple', 'correctes')} | {cell('verif', 'correctes')} |",
          f"| Faux refus (réponse existante refusée) | {cell('simple', 'faux_refus')} | {cell('verif', 'faux_refus')} |",
          f"| Refus correct (questions sans réponse) | {cell('simple', 'refus_corrects')} | {cell('verif', 'refus_corrects')} |",
          f"| Fiabilité des réponses acceptées (correctes / acceptées) | {cell('simple', 'fiables')} | {cell('verif', 'fiables')} |",
          f"| Piège déclenché (réponse trompeuse acceptée) | {cell('simple', 'pieges')} | {cell('verif', 'pieges')} |",
          f"| Affirmations soutenues par le NLI (part des claims acceptés) | {fmt(S['simple']['faith'])} | {fmt(S['verif']['faith'])} |",
          f"| Affirmations non soutenues par le NLI (estimation, pas un taux de vérité) | "
          f"{fmt(S['simple']['unsupported'])} | {fmt(S['verif']['unsupported'])} |",
          f"| Temps moyen par question | {fmt(S['simple']['temps'], ' s')} | {fmt(S['verif']['temps'], ' s')} |",
          "", "## Temps moyen par étape", "",
          "| Étape | RAG simple | RAG avec vérification |", "| --- | ---: | ---: |",
          f"| Traduction | {fmt(timing_simple['traduction'], ' s')} | {fmt(timing_verif['traduction'], ' s')} |",
          f"| Recherche dense + BM25 | {fmt(timing_simple['recherche dense + BM25'], ' s')} | "
          f"{fmt(timing_verif['recherche dense + BM25'], ' s')} |",
          f"| Reranking | {fmt(timing_simple['reranking'], ' s')} | {fmt(timing_verif['reranking'], ' s')} |",
          f"| Génération LLM | {fmt(timing_simple['génération LLM'], ' s')} | "
          f"{fmt(timing_verif['génération LLM'], ' s')} |",
          f"| Vérification NLI | {fmt(timing_simple.get('vérification NLI'), ' s')} | "
          f"{fmt(timing_verif.get('vérification NLI'), ' s')} |",
          "", "## Récupération", "",
          f"- Recall@1 = {pct(sum(r == 1 for r in ranks), len(A))}",
          f"- Recall@{k} = {pct(sum(r is not None for r in ranks), len(A))}",
          f"- MRR = {(sum(1 / r for r in ranks if r) / len(A)) if A else 0:.3f}",
          f"- Réponses du modèle avec citations valides (avant vérification) : "
          f"{pct(sum(r['citations_valides'] for r in recs), len(recs))}",
          "", "## Réponses correctes par type de question", "",
          "| Type | RAG simple | RAG avec vérification |", "| --- | --- | --- |"]
    by_type = defaultdict(list)
    for r in recs:
        by_type[r["type"]].append(r)
    for t, rs in by_type.items():
        label = "refus correct" if t == "sans_reponse" else "correctes"
        md.append(f"| {t} ({label}, n = {len(rs)}) | {pct(sum(r['modes']['simple']['correct'] for r in rs), len(rs))} "
                  f"| {pct(sum(r['modes']['verif']['correct'] for r in rs), len(rs))} |")
    md += ["", "## Détail par question", "",
           "| Id | Type | RAG simple | RAG avec vérification | Remarque |", "| --- | --- | --- | --- | --- |"]
    for r in recs:
        def sym(m):
            return ("OK " if r["modes"][m]["correct"] else "ÉCHEC ") + f"({r['modes'][m]['verdict']})"
        note = r["modes"]["verif"]["reason"][:60] if not r["modes"]["verif"]["correct"] else ""
        md.append(f"| {r['id']} | {r['type']} | {sym('simple')} | {sym('verif')} | {note} |")
    md += ["", "## Limites de cette évaluation (à reprendre dans le rapport)", "",
           "- L'exactitude est évaluée par mots-clés : elle est approximative. Relisez les réponses de `details_*.jsonl`.",
           "- La faithfulness et le taux de claims non soutenus reposent sur une segmentation heuristique et le NLI; "
           "ils ne constituent pas des étiquettes de vérité humaine.",
           "- L'ancrage utilise le même modèle NLI que le vérificateur : la mesure n'est pas indépendante. "
           "Complétez par l'annotation manuelle (`--annotations`).",
           f"- Jeu de test de {len(recs)} questions sur un seul document : les écarts de quelques points ne sont pas significatifs."]
    with open(os.path.join(RESULTS_DIR, f"resume_{name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    with open(os.path.join(RESULTS_DIR, f"resultats_{name}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "type", "langue", "question", "mode", "verdict", "correct", "acceptee", "piege",
                    "reponse", "raison", "secondes", "meilleur_score", "rang_passage_pertinent",
                    "ancrage_nli", "exactitude_manuelle"])
        for r in recs:
            for m, x in r["modes"].items():
                w.writerow([r["id"], r["type"], r["langue"], r["question"], m, x["verdict"], int(x["correct"]),
                            int(x["accepted"]), int(x["piege"]), x["answer"], x["reason"], f"{x['seconds']:.1f}",
                            f"{r['best_score']:.3f}", r["rank"] or "", "" if r["faith"] is None else f"{r['faith']:.2f}", ""])

    with open(os.path.join(RESULTS_DIR, f"annotations_{name}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id_question", "question", "affirmation", "statut_systeme", "score_systeme", "etiquette_manuelle"])
        for r in recs:
            for s in r["phrases"]:
                w.writerow([r["id"], r["question"], s["text"], s["status"], s["support"], ""])
    print(f"\nRésumé : {os.path.join(RESULTS_DIR, f'resume_{name}.md')}")
    print(f"Tableau : {os.path.join(RESULTS_DIR, f'resultats_{name}.csv')}")
    print(f"À annoter : {os.path.join(RESULTS_DIR, f'annotations_{name}.csv')} "
          "(colonne etiquette_manuelle : oui si l'affirmation est soutenue par les sources, non sinon)")


def cmd_run(args):
    import config
    import generate
    import verify as verify_mod
    generate.MODE = args.mode_recherche
    if args.seuil is not None:
        generate.REFUS_SEUIL = args.seuil
    args.seuil = generate.REFUS_SEUIL
    qs = load_questions(args.questions)[: args.limit or None]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"details_{args.name}.jsonl")
    manifest_path = path + ".manifest.json"
    manifest = build_run_manifest(args, qs, config, generate)
    done = {}
    if os.path.exists(path):
        if args.resume:
            if not os.path.exists(manifest_path):
                sys.exit(f"Reprise refusée : manifeste absent pour {path}. "
                         "Choisissez un nouveau --name pour démarrer une évaluation distincte.")
            with open(manifest_path, encoding="utf-8") as f:
                previous = json.load(f)
            mismatches = compare_run_manifests(previous, manifest)
            if mismatches:
                sys.exit("Reprise refusée : la configuration ne correspond pas au run initial.\n  - "
                         + "\n  - ".join(mismatches)
                         + "\nChoisissez un nouveau --name pour démarrer une évaluation distincte.")
            with open(path, encoding="utf-8") as f:
                done = {r["id"]: r for r in map(json.loads, (l for l in f if l.strip()))}
            print(f"Reprise : {len(done)} question(s) déjà évaluée(s).")
        else:
            sys.exit(f"Le fichier {path} existe déjà : utilisez --resume pour reprendre, ou un autre --name.")
    else:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
    t_start = time.time()
    for i, q in enumerate(qs, 1):
        if q["id"] in done:
            continue
        print(f"[{i}/{len(qs)}] {q['id']} : {q['question']}")
        d = generate.generate_draft(q["question"], args.doc, force_llm=True)
        rec = evaluate_one(q, d, generate, verify_mod)
        done[q["id"]] = rec
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        m = rec["modes"]
        print(f"     simple : {m['simple']['verdict']} ({'OK' if m['simple']['correct'] else 'échec'}) | "
              f"vérif : {m['verif']['verdict']} ({'OK' if m['verif']['correct'] else 'échec'}) | "
              f"écoulé {(time.time() - t_start) / 60:.1f} min")
    recs = [done[q["id"]] for q in qs if q["id"] in done]
    write_reports(args.name, recs, args)


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_run_manifest(args, questions, config, generate):
    """Capture les entrées qui doivent rester fixes pendant une reprise d'évaluation."""
    root = os.path.dirname(os.path.abspath(__file__))
    code_files = (
        "app.py", "config.py", "evaluate.py", "generate.py", "ingest_generic.py",
        "llm.py", "models.py", "query_utils.py", "ranking_utils.py", "retrieval.py",
        "store.py", "verify.py",
    )
    document_dir = os.path.join(root, "docs", args.doc)
    document_files = ("meta.json", "source.pdf", "chunks.jsonl")
    document_hashes = {
        name: _sha256_file(os.path.join(document_dir, name))
        for name in document_files if os.path.isfile(os.path.join(document_dir, name))
    }
    lock_path = os.path.join(root, "requirements-lock.txt")
    return {
        "schema_version": 1,
        "document": args.doc,
        "document_sha256": document_hashes,
        "questions_sha256": _sha256_file(args.questions),
        "question_ids": [q["id"] for q in questions],
        "mode_recherche": args.mode_recherche,
        "seuil_refus": float(generate.REFUS_SEUIL),
        "profil": config.PROFIL,
        "llm_model": config.LLM_MODEL,
        "reranker_model": config.RERANK_MODEL,
        "python_version": sys.version.split()[0],
        "requirements_lock_sha256": _sha256_file(lock_path) if os.path.isfile(lock_path) else None,
        "code_sha256": {name: _sha256_file(os.path.join(root, name)) for name in code_files},
    }


def compare_run_manifests(previous, expected):
    """Retourne les clés incompatibles sans modifier le manifeste existant."""
    return [key for key in expected if previous.get(key) != expected[key]]


# ---------- 4. annotations manuelles ----------
def cmd_annotations(args):
    rows = []
    with open(args.annotations, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            lab = r["etiquette_manuelle"].strip().lower().replace("_", " ")
            if lab in ("oui", "soutenue", "1"):
                supported = True
            elif lab in ("non", "non soutenue", "0"):
                supported = False
            else:
                continue
            rows.append({"supported": supported, "status": r["statut_systeme"], "score": float(r["score_systeme"])})
    if not rows:
        sys.exit("Aucune ligne annotée : remplissez la colonne etiquette_manuelle (oui / non).")
    unsupported = [r for r in rows if not r["supported"]]
    print(f"{len(rows)} affirmations annotées, dont {len(unsupported)} non soutenues par les sources.\n")

    def prf(flag):
        tp = sum(flag(r) and not r["supported"] for r in rows)
        fp = sum(flag(r) and r["supported"] for r in rows)
        fn = sum(not flag(r) and not r["supported"] for r in rows)
        p = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        return tp, fp, fn, p, rc, (2 * p * rc / (p + rc) if p + rc else 0)

    tp, fp, fn, p, rc, f1 = prf(lambda r: r["status"] in ("non soutenue", "non citée", "contredite"))
    print("Détection des affirmations non soutenues, avec le vérificateur actuel :")
    print(f"  vrais positifs {tp} | faux positifs {fp} | faux négatifs {fn}")
    print(f"  précision = {100 * p:.0f} %   rappel = {100 * rc:.0f} %   F1 = {100 * f1:.0f} %")
    print("\nSeuil NLI | précision | rappel | F1   (affirmation signalée si score < seuil)")
    best = (0, 0.5)
    for i in range(1, 19):
        t = i * 0.05
        _, _, _, pp, rr, ff = prf(lambda r, t=t: r["score"] < t)
        best = max(best, (ff, t))
        print(f"   {t:.2f}   |   {100 * pp:3.0f} %   | {100 * rr:3.0f} %  | {100 * ff:3.0f} %")
    print(f"\nSeuil exploratoire sur ces annotations : {best[1]:.2f} (F1 = {100 * best[0]:.0f} %).")
    print("Ne pas reporter ce seuil dans verify.py sans validation sur un jeu indépendant.")
    if len(unsupported) < 10:
        print("Attention : moins de 10 affirmations non soutenues annotées, ces chiffres sont très fragiles.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--retrieval", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--annotations", metavar="CSV")
    ap.add_argument("--doc", default="amazon")
    ap.add_argument("--questions", default=os.path.join("eval", "questions_amazon.json"))
    ap.add_argument("--name", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode-recherche", default="rapide", choices=["rapide", "précis"])
    ap.add_argument("--seuil", type=float, default=None, help="seuil de refus (remplace celui de generate.py)")
    args = ap.parse_args()
    if args.check:
        cmd_check(args)
    elif args.retrieval:
        cmd_retrieval(args)
    elif args.run:
        cmd_run(args)
    else:
        cmd_annotations(args)


if __name__ == "__main__":
    main()
