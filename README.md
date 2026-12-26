# DocProof

Assistant RAG documentaire avec vérification des sources

Application locale de questions-réponses sur des PDF, avec recherche hybride
(Chroma + BM25), reranking, génération locale par Ollama et vérification NLI
des affirmations et des citations.

## Corpus Amazon

Le PDF `amazone_10k.pdf` et `docs/amazon/source.pdf` ont la même empreinte
SHA-256. Leur contenu est un rapport Form 8-K avec ses exhibits, et non un
rapport Form 10-K. Le nom affiché dans les métadonnées est `Amazon 8-K
2026-12-04`.

Le corpus Amazon existant contient 378 chunks. `ingest.py`, le parseur spécialisé
utilisé pour ce corpus, reproduit ces 378 chunks à l'identique. Le parseur
générique d'import de l'application produit une segmentation différente de 411
chunks. L'application compare l'empreinte du PDF importé et réutilise le
document existant si le fichier est identique; elle ne crée donc pas une
deuxième version de ce corpus.

## Prérequis

- Python 3.12.
- Windows et un environnement CPU; le profil `leger` limite embeddings et
  reranker à deux threads et le NLI à quatre threads maximum. Aucun GPU n'est requis.
- Ollama local avec le modèle de génération choisi dans `config.py`.
- Les poids Hugging Face des embeddings, du reranker, du NLI et de la traduction
  sont chargés au premier usage. Les PDF scannés ne sont pas pris en charge :
  l'OCR n'est pas intégré.

## Installation sous Windows

```powershell
python --version # doit afficher Python 3.12.x
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
python -m pip check
```

Le fichier `requirements.txt` fixe les dépendances directes et
`requirements-lock.txt` fixe l'environnement Python résolu et validé avec
Python 3.12 sous Windows. Si `.venv` existe mais que son interpréteur indique
que `pyvenv.cfg` manque, relancer `python -m venv .venv` avec Python 3.12 : cette
commande recrée les fichiers de l'environnement sans supprimer le dossier.
Si PowerShell bloque l'activation, lancer les commandes avec
`\.venv\Scripts\python.exe -m ...` sans activer l'environnement.

## Modèles locaux

Pour le profil `leger` actuel :

```powershell
ollama pull qwen2.5:1.5b
hf download intfloat/multilingual-e5-base
hf download cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
hf download MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
hf download Helsinki-NLP/opus-mt-fr-en
hf download Helsinki-NLP/opus-mt-en-fr model.safetensors --revision c96fcd7f38a4c0d1ac9b61e255b47f3f7ff55e5e
```

Ces commandes téléchargent les poids des modèles. Vérifier l'espace disque
disponible avant de les lancer. Le projet ne remplace pas Ollama par un service
externe. La langue de la question est conservée pour l'affichage final. Si la
traduction Marian de la réponse est indisponible, Ollama reçoit explicitement
la langue cible et traduit localement;
NLI vérifie ensuite la réponse localisée contre les passages d'origine. Si NLI
multilingue contredit cette formulation, l'application vérifie d'abord la
formulation dans la langue du document et contrôle les nombres, les citations
et les principaux termes financiers avant de l'afficher avec un avertissement.
Si Marian et Ollama ne peuvent pas traduire, l'application refuse la réponse
dans la langue de la question.

## Lancement

```powershell
python -m streamlit run app.py
```

L'application lit les documents sous `docs/` et l'index persistant dans
`chroma_db/`. Les imports de PDF distincts utilisent le parseur générique.

## Évaluation

Vérifier que les preuves du jeu de questions existent dans le corpus :

```powershell
python evaluate.py --check
```

Mesurer la récupération :

```powershell
python evaluate.py --retrieval
```

Lancer l'évaluation complète (elle appelle les modèles locaux et écrit des
résultats sous `eval/results/`) :

```powershell
python evaluate.py --run --name essai_local
```

Le meilleur seuil calculé sur ce jeu reste exploratoire et ne doit pas être
reporté dans le vérificateur sans validation sur des annotations indépendantes.

## 🏗️ Architecture du projet

Le diagramme suivant présente l'architecture globale de notre application RAG, depuis l'importation des documents PDF jusqu'à la génération et l'évaluation des réponses.

![Architecture du projet RAG](docs/architecture.png)
