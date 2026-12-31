```text
███╗   ██╗ ██████╗ ████████╗ █████╗ ██████╗ ███████╗███╗   ██╗███████╗
████╗  ██║██╔═══██╗╚══██╔══╝██╔══██╗██╔══██╗██╔════╝████╗  ██║██╔════╝
██╔██╗ ██║██║   ██║   ██║   ███████║██████╔╝█████╗  ██╔██╗ ██║█████╗  
██║╚██╗██║██║   ██║   ██║   ██╔══██║██╔══██╗██╔══╝  ██║╚██╗██║██╔══╝  
██║ ╚████║╚██████╔╝   ██║   ██║  ██║██████╔╝███████╗██║ ╚████║███████╗
╚═╝  ╚═══╝ ╚═════╝    ╚═╝   ╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝  ╚═══╝╚══════╝
                                                                     
══════════════════════════════════════════════════════════════════════
 Research Knowledge Base                    by  The Performer  ◆
══════════════════════════════════════════════════════════════════════
```

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-177%20r%C3%A9ussis-brightgreen.svg)]()
[![Coverage](https://img.shields.io/badge/couverture-89%25-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/Licence-MIT-yellow.svg)](./LICENSE)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://notabene-by-theperformer.streamlit.app/)

[English Version](./README.md) | **Version Française**

**Assistant intelligent de recherche académique — local par défaut, open-source.**

> 🎯 **Démo en ligne disponible** : Testez NotaBene directement sans installation sur [**notabene-by-theperformer.streamlit.app**](https://notabene-by-theperformer.streamlit.app/) — corpus pré-indexé d'articles fondateurs en RAG & NLP, propulsé par Google Gemini 2.5 Flash.
> 
> *Note : Sur le forfait gratuit de Streamlit Cloud, l'application peut mettre 1 à 2 minutes à démarrer lors du premier accès (démarrage à froid / cold start).*

NotaBene transforme une pile de PDF et de pages web en une base de connaissances personnelle, interrogeable par recherche sémantique, avec résumé structuré et questions-réponses sourcées (RAG) — le tout exécutable 100% en local et gratuitement, avec la possibilité optionnelle de brancher une API externe pour une meilleure qualité de génération.

![Vue d'ensemble de l'application NotaBene](img/Overview.png)

## Pourquoi NotaBene

Pendant la rédaction d'un mémoire de recherche (état de l'art sur l'analyse des bugs de concurrence), un problème récurrent : les sources s'accumulent, mais retrouver *quel document parlait de quelle idée* devient vite ingérable. NotaBene résout ce problème en transformant les documents en une base vectorielle exploitable pour la recherche et la rédaction.

## Fonctionnalités

- **Ingestion** de fichiers PDF et de pages web
- **Découpage** du texte en chunks cohérents (respect des frontières de paragraphes/phrases), chacun rattaché à sa ou ses pages d'origine pour des citations précises (`p. 7`, `pp. 7–8`)
- **Indexation sémantique** via embeddings multilingues (`intfloat/multilingual-e5-base`)
- **Recherche par sens**, pas seulement par mot-clé, avec filtrage par type de source
- **Résumé structuré** orienté recherche (problème / méthode / résultat / limites)
- **Questions-réponses sourcées (RAG)** : chaque réponse cite explicitement ses sources, à la page près
- **Citations vérifiées** : chaque phrase que le modèle prétend citer est recherchée dans la source, sans aucun modèle : ✓ vérifiée, ≈ approchante ou ✗ introuvable (probablement inventée), et localisée à sa page exacte
- **Déduplication** automatique par hash de contenu (évite de ré-indexer un document déjà traité)
- **Moteur de génération interchangeable** : Ollama en local par défaut (gratuit, privé), ou une clé API externe compatible OpenAI si tu préfères une meilleure qualité/vitesse
- **Trois interfaces** : une CLI complète (`notab`), une interface web locale (Streamlit) pour qui n'est pas à l'aise avec un terminal, et une API HTTP documentée (FastAPI)

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌────────────────────┐
│  Ingestion  │ --> │  Traitement  │ --> │ Bibliothèque SQLite │  source de vérité :
│ PDF / Web   │     │ chunking,    │     │ documents, pages    │  métadonnées + texte
│             │     │ embeddings   │     └─────────┬──────────┘
└─────────────┘     └──────────────┘               │ notab reindex
                                                   v
                                          ┌────────────────────┐
                                          │ Index vectoriel     │  dérivé, reconstructible
                                          │ (ChromaDB)          │
                                          └─────────┬──────────┘
                     ┌──────────────┐               │
                     │  Génération  │ <─────────────┘
                     │  (Ollama ou  │
                     │  API externe)│
                     │ résumé, RAG  │
                     └──────────────┘
                              │
                    ┌─────────┴─────────┐
                    │                   │
             ┌─────────────┐     ┌─────────────┐
             │  CLI notab  │     │  UI Streamlit│
             └─────────────┘     └─────────────┘
```

Chaque module (`ingestion`, `processing`, `storage`, `generation`) est indépendant, testé isolément (tests unitaires avec mocks) et testé en intégration (pipelines bout-en-bout). La couche `services` les assemble en traitements métier : l'import d'un document (déduplication → extraction → découpage → embeddings → stockage) est écrit une seule fois, dans `notabene/services/ingestion.py`, et signale sa progression par une fonction de rappel, sans jamais rien afficher lui-même. La CLI, l'interface web et le script de corpus de démo sont des couches de présentation fines au-dessus.

Le stockage sépare **ce qui est précieux** de **ce qui se recalcule**. La bibliothèque SQLite (`notabene/library`) est la source de vérité : les métadonnées de chaque document et son texte extrait, page par page, dans un schéma versionné. ChromaDB n'est qu'un index vectoriel qui en dérive : `notab reindex` le reconstruit depuis la bibliothèque sans rien retélécharger ni réextraire, par exemple après un changement de taille de passage. Un import écrit d'abord l'index puis la bibliothèque, et retire les passages ajoutés si l'écriture dans la bibliothèque échoue : un document n'est donc jamais trouvable sans être enregistré.

Les réponses du LLM sont **structurées et validées**, et non découpées par expressions régulières. Résumés et réponses RAG sont décrits par des modèles Pydantic (`SummaryPayload`, `RAGPayload`) ; `generation/structured.py` en tire un schéma JSON portable que le moteur impose quand il le peut (`format` d'Ollama, `response_format` des API compatibles OpenAI), valide la réponse et, en cas d'échec, redemande une fois au modèle en lui montrant les erreurs. Une réponse RAG liste, pour chaque source citée, les passages que le modèle dit avoir recopiés mot pour mot.

Ces citations sont ensuite **vérifiées, pas crues sur parole**. `processing/quote_matching.py` cherche chacune dans le passage auquel elle est attribuée, après avoir normalisé les deux textes comme l'exige l'extraction PDF (ligatures, accents stockés à part, mots coupés en fin de ligne, casse et ponctuation). Une citation est ✓ *vérifiée* quand ses mots se suivent dans la source (chaque morceau, dans l'ordre, pour une citation coupée par « … »), ≈ *approchante* quand au moins 80 % d'entre eux s'y retrouvent (coupée ou légèrement reformulée) et qu'aucune négation ni aucun nombre ne diffère, car « non significatif » cité « significatif » dit le contraire. Sinon elle est ✗ *introuvable*, sauf si elle figure mot pour mot dans une autre source de la réponse : elle est alors signalée ⚠ comme mal attribuée plutôt qu'inventée. Les deux interfaces affichent le statut. Une citation trouvée est ensuite localisée dans le texte des pages de la bibliothèque : un passage à cheval sur deux pages est cité à sa page exacte. Chaque réponse indique sa part de citations vérifiées, une métrique pour l'évaluation à venir. Sur le corpus de démo, 298 citations fidèles sur 300 sont vérifiées, et 300 sur 300 tirées d'un autre document sont rejetées.

Le module `generation` repose sur une interface commune (`GenerationBackend`), avec deux implémentations interchangeables : `OllamaBackend` (local) et `APIBackend` (tout fournisseur compatible OpenAI — OpenAI, Groq, Mistral, DeepSeek, ou OpenRouter pour accéder à Claude/Gemini/autres via une seule clé).

## Stack technique

| Composant | Outil | Rôle |
|---|---|---|
| Extraction PDF | PyMuPDF | Texte + métadonnées |
| Extraction web | trafilatura | Contenu principal nettoyé |
| Chunking | Implémentation maison | Découpage paragraphe → phrase → fenêtre fixe |
| Embeddings | sentence-transformers (`multilingual-e5-base`) | Vecteurs sémantiques normalisés |
| Bibliothèque de documents | SQLite (`sqlite3`, bibliothèque standard) | Source de vérité : métadonnées et texte des pages |
| Base vectorielle | ChromaDB | Index reconstructible, similarité cosinus |
| Génération LLM | Ollama (local) ou API compatible OpenAI | Résumé structuré, génération RAG |
| Sortie structurée | Pydantic v2 + JSON Schema | Réponses du LLM validées, un nouvel essai correctif |
| CLI | Typer + Rich | Interface en ligne de commande |
| Interface web | Streamlit | Interface graphique locale |
| API HTTP | FastAPI + Uvicorn | Routes REST, documentation OpenAPI sur `/docs` |

Tout tourne en local par défaut, sans clé API ni service payant obligatoire.

## Installation

Prérequis : Python ≥ 3.10.

```bash
git clone https://github.com/ThePerformer0/notabene.git
cd notabene
python -m venv venv
source venv/bin/activate   # Windows : venv\Scripts\activate
pip install -e ".[dev]"
```

### Option A — Moteur de génération local (Ollama, gratuit et privé)

Installe [Ollama](https://ollama.com), lance-le, puis récupère un modèle :
```bash
ollama serve
ollama pull llama3.1:8b
```

### Option B — Moteur de génération via API externe

Aucune installation supplémentaire. Il te faut une clé API d'un fournisseur compatible OpenAI (OpenAI, Groq, Mistral, DeepSeek, ou [OpenRouter](https://openrouter.ai) pour accéder à Claude, Gemini et d'autres modèles via une seule clé). Renseigne-la soit via la variable d'environnement `NOTABENE_API_KEY`, soit directement dans la CLI ou l'interface web au moment de l'utiliser.

**Note pour Claude ou Gemini** : une clé API native Anthropic ou Google ne fonctionne pas directement ici (format de requête différent) — passe par OpenRouter avec ta clé OpenRouter et le nom de modèle correspondant (ex. `anthropic/claude-3.5-sonnet`).

## Utilisation — CLI

```bash
# Indexer un PDF
notab add pdf chemin/vers/article.pdf

# Indexer une page web
notab add web https://example.com/article

# Recherche sémantique
notab search "détection de race conditions par analyse statique" --top-k 5

# Résumé structuré d'un document (fichier ou document_id déjà indexé), backend Ollama par défaut
notab summarize chemin/vers/article.pdf

# Idem avec un backend API externe
notab summarize chemin/vers/article.pdf --backend api --api-key sk-... --model gpt-4o-mini

# Question-réponse sourcée sur l'ensemble des documents indexés
notab ask "Quelles approches existent pour la détection de race conditions ?"

# Lister les documents, avec leur nombre de pages et de passages
notab list

# Supprimer un document (l'identifiant raccourci affiché par `notab list` suffit)
notab remove <document_id>

# Reconstruire l'index vectoriel depuis la bibliothèque (sans retéléchargement ni réextraction)
notab reindex
```

> **Mise à jour depuis une version sans bibliothèque SQLite ?** Les documents indexés auparavant restent trouvables par la recherche, mais n'apparaissent dans la liste et les résumés qu'après un nouvel import (`notab add pdf <fichier>`) ; aucune commande ne les supprime.

## Utilisation — Interface web locale

```bash
streamlit run notabene/webapp/app.py
```

Ouvre une interface dans le navigateur avec 5 onglets (Ajouter, Rechercher, Question RAG, Résumé, Bibliothèque) et un panneau latéral pour choisir et configurer le moteur de génération. Contrairement à la CLI où chaque commande est un processus qui démarre puis meurt, l'interface Streamlit garde le modèle d'embedding chargé en mémoire tout au long de la session — nettement plus rapide à l'usage pour des actions répétées.

### Question-réponse sourcée (RAG)
Chaque réponse s'appuie strictement sur les passages pertinents de vos documents indexés et liste les sources associées :

![Question-réponse sourcée RAG](img/Question-Answering%20Generation.png)

### Résumé structuré de document
Synthèse d'un article en 4 quadrants d'analyse (Problème, Méthode, Résultat clé, Limites) :

## Utilisation — API HTTP

Les mêmes services sont exposés par une API REST, pour un front web ou tout autre client :

```bash
notab serve            # http://127.0.0.1:8000, documentation interactive sur /docs
```

| Méthode | Chemin | Rôle |
|---|---|---|
| `GET` | `/health` | État de la bibliothèque, de l'index vectoriel et du modèle |
| `GET` | `/documents` | Liste des documents |
| `GET` | `/documents/{id}` | Métadonnées d'un document |
| `POST` | `/documents` | Envoi d'un PDF (champ multipart `file`) : 201 s'il est indexé, 200 s'il l'était déjà |
| `DELETE` | `/documents/{id}` | Suppression d'un document et de ses chunks |
| `POST` | `/documents/{id}/summary` | Résumé structuré |
| `POST` | `/ask` | Réponse sourcée, ses sources et la vérification de chaque citation |

Toutes les erreurs ont la même forme, `{"error": {"code": "...", "message": "..."}}`, avec un `code` stable (`document_not_found`, `pdf_unreadable`, `llm_unavailable`...) et un message générique qui ne révèle jamais de chemin du serveur.

Le serveur se configure par variables d'environnement, jamais par les requêtes, pour qu'aucune clé API ne passe par un navigateur : `NOTABENE_LLM_BACKEND` (`ollama` ou `api`), `NOTABENE_LLM_MODEL`, `NOTABENE_API_KEY`, `NOTABENE_API_BASE_URL`, `NOTABENE_OLLAMA_HOST`, `NOTABENE_LIBRARY_PATH`, `NOTABENE_CHROMA_DIR`, `NOTABENE_MAX_UPLOAD_MB` (50 par défaut).

Une API locale est joignable par toutes les pages web ouvertes dans le navigateur, et CORS seul n'empêche ni un formulaire POST envoyé par un autre site, ni une attaque par DNS rebinding. Le serveur ne répond donc qu'aux noms d'hôte de `NOTABENE_ALLOWED_HOSTS` (la machine locale par défaut), refuse les requêtes qui modifient des données quand elles viennent d'une page dont l'origine n'est pas dans `NOTABENE_CORS_ORIGINS`, et coupe un envoi dès qu'il dépasse la limite de taille, avant de l'écrire sur disque.

---

## 🚀 Déploiement de la démo publique (Streamlit Community Cloud)

NotaBene peut être déployé en mode démo public et sécurisé (lecture seule, corpus pré-indexé) sur [Streamlit Community Cloud](https://share.streamlit.io) avec l'endpoint gratuit Google Gemini compatible OpenAI.

### 1. Obtenir une clé API Gemini gratuite
1. Rendez-vous sur [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Cliquez sur **"Create API key"** et copiez votre clé.

### 2. Constituer le corpus de démonstration
Depuis la racine du projet dans votre environnement virtuel :
```bash
python scripts/build_demo_corpus.py
```
Le script télécharge et indexe 5 articles fondateurs depuis arXiv dans `demo_data/chroma_db` (Lewis et al. RAG, Vaswani et al. Attention, GPT-3, LLaMA, LLaMA 2).

### 3. Committer et pousser la base vectorielle
```bash
git add .gitignore demo_data/
git commit -m "feat: add pre-indexed demo corpus"
git push origin main
```

### 4. Déployer sur Streamlit Cloud
1. Sur [share.streamlit.io](https://share.streamlit.io), créez une nouvelle application pointant vers `notabene/webapp/app.py`.
2. Dans **Advanced Settings > Secrets**, configurez :
   ```toml
   NOTABENE_API_KEY = "votre-clé-gemini"
   NOTABENE_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
   NOTABENE_API_MODEL = "gemini-2.5-flash"
   NOTABENE_DEMO_MODE = "1"
   ```
3. Cliquez sur **"Deploy!"**.
 
> ⏳ **Temps de chargement initial** : Sur l'hébergement gratuit Streamlit Cloud, l'application est mise en veille après inactivité. Le tout premier chargement peut prendre 1 à 2 minutes le temps de provisionner la machine et d'initialiser le modèle d'embeddings.

---

## Tests

```bash
pytest --cov=notabene -v
```

La suite compte plus de 170 tests (unitaires + intégration), avec une couverture globale d'environ 90%. Convention du projet : aucun appel réseau, base de données réelle, ou chargement de modèle réel dans les tests unitaires (tout est mocké) ; les tests nécessitant un vrai modèle d'embedding ou un serveur Ollama réel sont désactivés par défaut et activables via des variables d'environnement (`NOTABENE_RUN_MODEL_TESTS`, `NOTABENE_RUN_OLLAMA_TESTS`).

## Limites connues

- Pas d'OCR : un PDF scanné sans couche texte n'est pas exploitable tel quel.
- Le chunking est basé sur le nombre de caractères, pas sur le nombre de tokens du modèle d'embedding — un raffinement futur pourrait aligner la taille des chunks sur la fenêtre de contexte exacte du modèle.
- La qualité du résumé et des réponses RAG dépend directement du modèle utilisé (local ou API) ; un modèle local plus petit ira plus vite mais avec une qualité de synthèse moindre.
- Pas de recherche hybride (mots-clés + vecteurs) pour l'instant — la recherche est purement sémantique.
- Usage mono-utilisateur local, sans authentification ni gestion multi-bibliothèques ; l'interface Streamlit n'est pas conçue pour un déploiement public multi-utilisateurs en l'état.
- `notab summarize` envoie le texte complet du document en un seul prompt — pour un document très long, ça peut dépasser la fenêtre de contexte du modèle utilisé.

## Feuille de route

- Vitrine web publique sur corpus de démonstration (sans upload libre, pour respecter les contraintes de ressources d'un hébergement gratuit)
- Aide à la rédaction (génération de brouillons d'état de l'art à partir d'un sous-ensemble de documents)
- Tags automatiques et regroupement thématique
- OCR pour les PDF scannés
- Découpage aligné sur le nombre de tokens plutôt que le nombre de caractères

## Licence

Voir [LICENSE](./LICENSE).
