import html
import json
from pathlib import Path
import re
import time

import requests
import streamlit as st

import config

st.set_page_config(page_title="DocProof", page_icon="📄", layout="wide")

AUDIT_LOG = "audit_log.jsonl"

THEME_PATH = Path(__file__).parent / "assets" / "theme.css"
st.markdown(f"<style>{THEME_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement des modèles (1 à 2 minutes la première fois)...")
def load():
    """Charge les composants légers; les modèles restent différés jusqu'à leur usage."""
    import store
    import generate  # les modèles seront chargés au premier appel de chaque étape
    return generate, store


generate, store = load()
esc = html.escape


# ---------- utilitaires ----------
def log_event(kind, res, extra=None):
    """Journal d'audit (F12) : une ligne JSON par question ou signalement."""
    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind,
        "doc_id": res.get("doc_id"), "doc": res.get("doc"), "question": res.get("asked"),
        "verdict": res.get("verdict"), "reason": res.get("reason"), "answer": res.get("answer"),
        "best_score": round(res.get("best_score", 0), 4), "seconds": round(res.get("seconds", 0), 1),
        "sentences": [{"text": s["text"], "status": s["status"], "support": round(s["support"], 3)}
                      for s in res.get("sentences", [])],
        "sources": [{"id": p["id"], "page": p["page_start"], "section": p["section"],
                     "score": round(p["score"], 4)} for p in res.get("passages", [])],
    }
    if extra:
        rec.update(extra)
    with open(AUDIT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_log(n=50):
    try:
        with open(AUDIT_LOG, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
    except FileNotFoundError:
        return []
    return rows[-n:][::-1]


def tokens(s):
    return set(re.findall(r"\w{3,}", s.lower()))


def highlight(text, claims):
    """Surligne les phrases du passage qui correspondent le mieux aux affirmations de la réponse."""
    sents = [s for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]
    marked = set()
    for claim in claims:
        ct = tokens(claim)
        if not ct or not sents:
            continue
        scores = [len(ct & tokens(s)) / len(ct) for s in sents]
        j = max(range(len(sents)), key=scores.__getitem__)
        if scores[j] >= 0.30:
            marked.add(j)
    return " ".join(f"<mark>{esc(s)}</mark>" if i in marked else esc(s) for i, s in enumerate(sents))


def cite_badges(text):
    return re.sub(r"\[(\d+)\]", r'<span class="cite">\1</span>', esc(text))


def kpi(label, value, bar=None):
    b = f'<div class="bar"><div class="bar-fill" style="width:{bar:.0f}%"></div></div>' if bar is not None else ""
    return f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{b}</div>'


# ---------- sélection du document ----------
if "_select_doc" in st.session_state:
    st.session_state["doc_id"] = st.session_state.pop("_select_doc")

docs = store.list_documents()
names = {d["id"]: d["name"] for d in docs}
doc_id = None

with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">✦</div><div><div class="brand-name">DocProof</div>'
                '<div class="brand-sub">Assistant RAG documentaire avec vérification des sources</div></div></div>', unsafe_allow_html=True)
    if st.session_state.get("_delete_notice"):
        st.success(st.session_state.pop("_delete_notice"))
    st.markdown("### 📄 Documents")
    if docs:
        ids = [d["id"] for d in docs]
        if st.session_state.get("doc_id") not in ids:
            st.session_state["doc_id"] = ids[0]
        doc_id = st.selectbox("Document interrogé", ids, key="doc_id", format_func=lambda i: names[i])
        st.markdown(f'<div class="doc-active"><span class="doc-dot"></span><span>Document actif · '
                    f'{esc(names[doc_id])}</span></div>', unsafe_allow_html=True)

    if docs:
        if st.button("Supprimer ce PDF", key="request_delete_pdf", type="secondary"):
            st.session_state["_confirm_delete_doc_id"] = doc_id
        if st.session_state.get("_confirm_delete_doc_id") == doc_id:
            with st.container(border=True):
                st.markdown("**Confirmer la suppression**")
                st.caption("Voulez-vous vraiment supprimer ce document ? Cette action est irréversible.")
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button("Confirmer", key="confirm_delete_pdf", type="primary"):
                    try:
                        store.delete_document(doc_id)
                    except Exception as e:
                        st.error(f"Échec de la suppression : {e}")
                    else:
                        st.session_state.pop("_confirm_delete_doc_id", None)
                        st.session_state.pop("result", None)
                        st.session_state.pop("q", None)
                        st.session_state["_delete_notice"] = "PDF et passages associés supprimés."
                        st.rerun()
                if cancel_col.button("Annuler", key="cancel_delete_pdf"):
                    st.session_state.pop("_confirm_delete_doc_id", None)
                    st.rerun()

    with st.expander("➕ Ajouter un PDF", expanded=not docs):
        up = st.file_uploader("PDF", type="pdf", label_visibility="collapsed")
        st.caption("Indexation sur CPU : environ 1 minute pour 60 passages "
                   "(6 minutes pour 120 pages). PDF avec texte uniquement, pas de scans.")
        if up is not None and st.button("Indexer ce PDF", type="primary"):
            bar = st.progress(0.0, text="Démarrage...")
            try:
                meta = store.add_document(up.getvalue(), up.name,
                                          progress=lambda f, m: bar.progress(min(float(f), 1.0), text=m))
            except Exception as e:
                bar.empty()
                st.error(f"Échec de l'indexation : {e}")
            else:
                st.session_state["_select_doc"] = meta["id"]
                st.rerun()

    with st.expander("⚙️ Réglages"):
        generate.MODE = st.radio("Mode de recherche", list(generate.MODES), horizontal=True,
                                 help="Rapide : 3 passages lus par le modèle. Précis : 4 passages et une recherche "
                                      "plus large, mais plus lent sur CPU.")
        generate.REFUS_SEUIL = st.slider("Seuil de refus (score du reranker)", 0.0, 1.0, 0.10, 0.01,
                                         help="Sous ce score, le système refuse de répondre sans appeler le LLM.")
    st.caption("Tout fonctionne en local : aucun document ni question ne quitte cet ordinateur.")

# ---------- tableau de bord ----------
total_chunks = sum(int(document.get("n_chunks", 0)) for document in docs)
total_pages = sum(int(document.get("pages", 0)) for document in docs)
st.markdown('<section class="welcome"><div class="eyebrow">Votre espace documentaire</div>'
            '<h1>DocProof</h1>'
            '<p>Assistant RAG documentaire avec vérification des sources. Interrogez vos PDF en langage naturel. Chaque réponse est reliée à ses passages sources '
            'et contrôlée avant affichage.</p></section>', unsafe_allow_html=True)
metric_cols = st.columns(3)
metric_cols[0].metric("Documents indexés", len(docs))
metric_cols[1].metric("Passages disponibles", f"{total_chunks:,}".replace(",", " "))
metric_cols[2].metric("Pages documentées", f"{total_pages:,}".replace(",", " "))
st.markdown('<div class="section-heading"><h2>Une réponse documentée, de bout en bout</h2>'
            '<span>Recherche hybride · citations · vérification NLI</span></div>', unsafe_allow_html=True)
feature_cols = st.columns(3)
features = [("⌕", "Recherche hybride", "Combine recherche vectorielle et BM25, puis reclasse les passages pertinents."),
            ("✓", "Sources vérifiées", "Les affirmations sont vérifiées avec NLI et reliées aux pages sources."),
            ("◈", "Traitement local", "Les documents et les questions restent dans votre environnement local.")]
for column, (icon, title, description) in zip(feature_cols, features):
    column.markdown(f'<div class="feature-card"><div class="feature-icon">{icon}</div>'
                    f'<div class="feature-title">{title}</div><div class="feature-copy">{description}</div></div>',
                    unsafe_allow_html=True)

if not docs:
    st.info("Aucun document indexé. Ouvrez « Ajouter un PDF » dans la barre latérale.")
    st.stop()

meta = next(d for d in docs if d["id"] == doc_id)
st.markdown(f'<div class="section-heading"><h2>Document interrogé · {esc(meta["name"])}</h2>'
            f'<span>{meta["pages"]} pages · {meta["n_chunks"]} passages · {esc(meta["lang"])}</span></div>',
            unsafe_allow_html=True)
if meta["lang"] not in ("en", "fr"):
    st.warning("La langue de ce document n'est ni le français ni l'anglais : "
               "les questions ne sont pas traduites et la qualité de la recherche peut baisser.")

# ---------- question ----------
run_now = False
if doc_id == "amazon":
    st.caption("Exemples")
    ex_cols = st.columns(4)
    for col, ex in zip(ex_cols, ["Quel est le taux d'intérêt des obligations ?",
                                 "What happens in case of a fundamental change?",
                                 "Qui est le trustee ?",
                                 "Combien d'employés Amazon a-t-elle ?"]):
        if col.button(ex, key=f"ex_{ex}"):
            st.session_state["q"] = ex
            run_now = True

st.markdown('<div class="section-heading"><h2>Posez votre question</h2>'
            '<span>Réponse avec citations et contrôle des sources</span></div>', unsafe_allow_html=True)
with st.form("ask", border=False):
    c_in, c_btn = st.columns([5, 1], vertical_alignment="bottom")
    question = c_in.text_input("Votre question", key="q",
                               placeholder="Posez votre question en français ou en anglais")
    submitted = c_btn.form_submit_button("Poser la question", type="primary")

if (submitted or run_now) and question.strip():
    t_start = time.time()
    with st.status("Analyse de la question...", expanded=True) as status:
        def on_step(msg):
            status.write(f"{msg}... (démarré à {time.time() - t_start:.0f} s)")
        draft = status.empty()

        def on_token(text):
            draft.markdown(f"*Brouillon en cours de rédaction :* {text}")
        try:
            res = generate.answer(question.strip(), doc_id, on_step=on_step, on_token=on_token)
        except requests.exceptions.Timeout:
            status.update(label="Délai de génération dépassé", state="error")
            st.error("La génération a dépassé 35 s. Essayez une question plus courte ou le mode Rapide.")
            res = None
        except requests.exceptions.ConnectionError:
            status.update(label="Ollama injoignable", state="error")
            st.error("Impossible de joindre Ollama. Ouvrez l'application Ollama (icône de lama près de l'horloge), "
                     "puis reposez la question.")
            res = None
        else:
            label = "Réponse déjà calculée" if res.get("cached") else f"Terminé en {res['seconds']:.0f} s"
            status.update(label=label, state="complete", expanded=False)
    if res is not None:
        res["doc_id"], res["asked"] = doc_id, question.strip()
        st.session_state["result"], st.session_state["flagged"] = res, False
        log_event("answer", res)

# ---------- résultat ----------
res = st.session_state.get("result")
tab_ans, tab_ver, tab_src, tab_tech, tab_hist = st.tabs(
    ["Réponse", "Vérification", "Sources", "Détails techniques", "Historique"])

if res and res.get("doc_id") == doc_id:
    sents = res.get("sentences", [])
    verdict = res["verdict"]
    avg = sum(s["support"] for s in sents) / len(sents) if sents else None
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", res["answer"])}

    with tab_ans:
        st.markdown(f'<div class="chat-user"><div class="chat-label">Votre question</div>'
                    f'{esc(res["asked"])}</div>', unsafe_allow_html=True)
        st.markdown('<div class="chat-label">DOCPROOF · RÉPONSE CONTRÔLÉE</div>', unsafe_allow_html=True)
        if verdict == "validée":
            st.markdown('<div class="verdict v-ok"><div class="v-icon">✔</div><div><div class="v-title">Réponse validée</div>'
                        '<div class="v-sub">Chaque phrase est soutenue par les passages cités.</div></div></div>',
                        unsafe_allow_html=True)
        elif verdict == "partiellement validée":
            bad = sum(1 for s in sents if s["status"] != "soutenue")
            st.markdown(f'<div class="verdict v-warn"><div class="v-icon">!</div><div><div class="v-title">Réponse partiellement validée</div>'
                        f'<div class="v-sub">{bad} phrase(s) sur {len(sents)} à vérifier : voir l\'onglet Vérification.</div></div></div>',
                        unsafe_allow_html=True)
        else:
            title = "Réponse contredite" if verdict == "contredite" else "Réponse refusée"
            st.markdown(f'<div class="verdict v-bad"><div class="v-icon">✖</div><div><div class="v-title">{title}</div>'
                        f'<div class="v-sub">{esc(res.get("reason") or "aucune phrase soutenue par les sources")}</div></div></div>',
                        unsafe_allow_html=True)

        if res["answer"].strip():
            st.markdown(f'<div class="card answer">{cite_badges(res["answer"])}</div>', unsafe_allow_html=True)
        else:
            st.warning("Aucune affirmation n'a été retenue dans la réponse affichée.")
        if res.get("translation_nli_note"):
            st.info(res["translation_nli_note"])
        if res.get("omitted_claims"):
            st.caption(f"{len(res['omitted_claims'])} affirmation(s) non soutenue(s) ou contredite(s) ont été écartées. "
                       "Le détail et les raisons sont visibles dans l'onglet Vérification.")
        if res.get("auto_cited"):
            st.caption("Une ou plusieurs affirmations n'avaient pas de citation exploitable : le vérificateur a "
                       "attribué les passages qui les soutiennent et les affiche dans le détail.")

        k = [kpi("Score NLI", f"{avg:.2f}" if avg is not None else "n/a"),
             kpi("Score de classement", f"{res['best_score']:.2f}"),
             kpi("Temps de réponse", f"{res['seconds']:.0f} s" + (" (cache)" if res.get("cached") else "")),
             kpi("Langue de la question", esc(res["lang"]))]
        st.markdown('<div class="kpis">' + "".join(k) + "</div>", unsafe_allow_html=True)
        st.caption("Le score NLI est la sortie softmax de la classe d'implication du modèle. Il n'est pas calibré "
                   "et ne représente pas une probabilité de vérité.")

        if st.button("🚩 Signaler une réponse erronée", disabled=st.session_state.get("flagged", False)):
            log_event("flag", res)
            st.session_state["flagged"] = True
            st.toast("Signalement enregistré dans le journal d'audit.")

    with tab_ver:
        if sents:
            style = {"soutenue": ("b-ok", "Soutenue"), "partiellement soutenue": ("b-warn", "Partiellement soutenue"),
                     "mal attribuée": ("b-warn", "Citation incorrecte"),
                     "contredite": ("b-bad", "Contredite"),
                     "non soutenue": ("b-bad", "Non soutenue"), "non citée": ("b-bad", "Non citée")}
            rows = ""
            for s in sents:
                cls, lab = style[s["status"]]
                if s.get("claims"):
                    for claim in s["claims"]:
                        claim_cls, claim_lab = style[claim["status"]]
                        if claim.get("auto"):
                            claim_lab += " · citation attribuée automatiquement"
                        elif claim["status"] == "mal attribuée":
                            claim_lab += " · référence finale corrigée"
                        cited_text = ", ".join(f"[{i}]" for i in claim["original_cited"]) or "aucune"
                        support_text = ", ".join(f"[{i}]" for i in claim["supporting_passages"]) or "aucun"
                        rows += (f'<div class="srow"><span class="badge {claim_cls}">{claim_lab}</span>'
                                 f'<div class="stext">{esc(claim["text"])}'
                                 f'<div class="v-sub">Cité : {esc(cited_text)} · Passages soutenants : {esc(support_text)}</div></div>'
                                 f'<div class="sscore">Score NLI {claim["support"]:.2f}</div></div>')
            st.markdown(f'<div class="card">{rows}</div>', unsafe_allow_html=True)
            st.caption("Soutenue : au moins un passage cité soutient l'affirmation. Partiellement soutenue : "
                       "seule une partie de la phrase est soutenue. Citation incorrecte : un autre passage soutient "
                       "l'affirmation, mais pas la référence fournie. Contredite : au moins un passage présente une "
                       "information incompatible avec l'affirmation. Non soutenue : aucun passage récupéré ne "
                       "l'implique. Les scores NLI ne sont pas calibrés et ne représentent pas des probabilités de vérité.")
        else:
            st.info("Pas de vérification phrase par phrase : la réponse a été refusée avant cette étape.")

    with tab_src:
        st.markdown(f'<div class="section-heading"><h2>Passages retrouvés dans {esc(res["doc"])}</h2>'
                    '<span>Pages et scores issus de la recherche</span></div>', unsafe_allow_html=True)
        for i, p in enumerate(res["passages"], 1):
            claims = [claim["text"] for s in sents for claim in s.get("claims", [])
                      if i in claim["supporting_passages"]]
            tag = '<span class="src-tag">✔ citée dans la réponse</span>' if i in cited else ""
            where = esc(" › ".join(x for x in (p["article"], p["section"]) if x))
            pages = f'{p["page_start"]}-{p["page_end"]}' if p["page_end"] != p["page_start"] else f'{p["page_start"]}'
            st.markdown(
                f'<div class="card {"src-cited" if i in cited else ""}"><div class="src-head">'
                f'<div><span class="rank">{i}</span>{esc(res["doc"])} · page {pages} · {where}</div>'
                f'<div>{tag} &nbsp; pertinence {p["score"]:.2f}</div></div>'
                f'<div class="src-text">{highlight(p["text"], claims)}</div></div>',
                unsafe_allow_html=True)
        st.caption("Les phrases surlignées sont celles du passage qui correspondent le mieux aux affirmations "
                   "de la réponse (comparaison de mots, plus fiable quand la réponse et le document sont dans la même langue).")

    with tab_tech:
        st.markdown(
            f"- **Document** : {esc(res['doc'])}\n"
            f"- **Requête utilisée pour la recherche** : {esc(res['q_search'])}\n"
            f"- **Meilleur score du reranker** : {res['best_score']:.3f} (seuil de refus : {generate.REFUS_SEUIL:.2f})\n"
            f"- **Temps** : total {res['seconds']:.1f} s{' (réponse en cache)' if res.get('cached') else ''}\n"
            f"    - traduction de la question : {res.get('timings', {}).get('traduction', 0):.1f} s\n"
            f"    - traduction de la réponse : {res.get('t_answer_translation', 0):.1f} s\n"
            f"    - recherche (vectorielle + BM25) : {res.get('timings', {}).get('recherche', 0):.1f} s\n"
            f"    - reranking : {res.get('timings', {}).get('reranking', 0):.1f} s\n"
            f"    - génération (LLM) : {res.get('t_llm', 0):.1f} s\n"
            f"    - vérification des phrases : {res.get('t_verify', 0):.1f} s\n"
            f"- **Mode** : {generate.MODE}\n"
            f"- **Profil** : {config.PROFIL}\n"
            f"- **Modèles** : multilingual-e5-base (embeddings), {config.RERANK_MODEL} (reranking), "
            f"mDeBERTa NLI (vérification), {config.LLM_MODEL} via Ollama (génération)")
else:
    with tab_ans:
        st.markdown('<div class="card" style="color:#51606f">Posez une question sur le document sélectionné. '
                    'La réponse s\'affichera ici avec son verdict, ses citations et les passages sources.</div>',
                    unsafe_allow_html=True)

with tab_hist:
    rows = [r for r in read_log(100) if r.get("kind") == "answer"][:15]
    if rows:
        st.dataframe(
            [{"Heure": r["time"], "Document": r["doc"], "Question": r["question"],
              "Verdict": r["verdict"], "Temps (s)": r["seconds"]} for r in rows],
            hide_index=True)
        st.caption(f"Journal complet (réponses et signalements) : fichier {AUDIT_LOG}.")
    else:
        st.info("Aucune question posée pour le moment.")

st.markdown('<div class="foot">Projet de fin d\'année · RAG documentaire avec vérification des sources · '
            'Les réponses doivent être contrôlées grâce aux passages cités.</div>', unsafe_allow_html=True)
