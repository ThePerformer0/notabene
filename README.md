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

**Assistant intelligent de recherche académique — 100% local, open-source.**

NotaBene transforme une pile de PDF et de pages web en une base de connaissances personnelle, interrogeable par recherche sémantique, avec résumé structuré et questions-réponses sourcées (RAG) — le tout exécuté localement, sans service cloud payant.

## Pourquoi NotaBene

Pendant la rédaction d'un mémoire de recherche (état de l'art sur l'analyse des bugs de concurrence), un problème récurrent : les sources s'accumulent, mais retrouver *quel document parlait de quelle idée* devient vite ingérable. NotaBene résout ce problème en transformant les documents en une base vectorielle exploitable pour la recherche et la rédaction.

## Fonctionnalités

- **Ingestion** de fichiers PDF et de pages web
- **Découpage** du texte en chunks cohérents (respect des frontières de paragraphes/phrases)
- **Indexation sémantique** via embeddings multilingues (`intfloat/multilingual-e5-base`)
- **Recherche par sens**, pas seulement par mot-clé, avec filtrage par type de source
- **Résumé structuré** orienté recherche (problème / méthode / résultat / limites) via un LLM local
- **Questions-réponses sourcées (RAG)** : chaque réponse cite explicitement ses sources, sans jamais inventer d'information absente des documents indexés
- **Déduplication** automatique par hash de contenu (évite de ré-indexer un document déjà traité)

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Ingestion  │ --> │  Traitement  │ --> │    Stockage      │
│ PDF / Web   │     │ chunking,    │     │  vectoriel local │
│             │     │ embeddings   │     │   (ChromaDB)     │
└─────────────┘     └──────────────┘     └─────────────────┘
                                                   │
                     ┌──────────────┐              │
                     │  Génération  │ <────────────┘
                     │ (Ollama LLM) │
                     │ résumé, RAG  │
                     └──────────────┘
                              │
                     ┌──────────────┐
                     │   CLI notab  │
                     └──────────────┘
```

Chaque module (`ingestion`, `processing`, `storage`, `generation`) est indépendant, testé isolément (tests unitaires avec mocks) et testé en intégration (pipelines bout-en-bout).

## Stack technique

| Composant | Outil | Rôle |
|---|---|---|
| Extraction PDF | PyMuPDF | Texte + métadonnées |
| Extraction web | trafilatura | Contenu principal nettoyé |
| Chunking | Implémentation maison | Découpage paragraphe → phrase → fenêtre fixe |
| Embeddings | sentence-transformers (`multilingual-e5-base`) | Vecteurs sémantiques normalisés |
| Base vectorielle | ChromaDB | Stockage et recherche par similarité cosinus |
| LLM local | Ollama (`llama3.1:8b`) | Résumé structuré, génération RAG |
| CLI | Typer + Rich | Interface en ligne de commande |

Tout tourne en local, sans clé API ni service payant.

## Installation

Prérequis : Python ≥ 3.10, [Ollama](https://ollama.com) installé et lancé (`ollama serve`), un modèle tiré localement (`ollama pull llama3.1:8b`).

```bash
git clone https://github.com/ThePerformer0/notabene.git
cd notabene
python -m venv venv
source venv/bin/activate   # Windows : venv\Scripts\activate
pip install -e ".[dev]"
```

## Utilisation

```bash
# Indexer un PDF
notab add pdf chemin/vers/article.pdf

# Indexer une page web
notab add web https://example.com/article

# Recherche sémantique
notab search "détection de race conditions par analyse statique" --top-k 5

# Résumé structuré d'un document (fichier ou document_id déjà indexé)
notab summarize chemin/vers/article.pdf

# Question-réponse sourcée sur l'ensemble des documents indexés
notab ask "Quelles approches existent pour la détection de race conditions ?"

# Lister les documents indexés
notab list

# Supprimer un document
notab remove <document_id>
```

## Tests

```bash
pytest --cov=notabene -v
```

La suite compte plus de 130 tests (unitaires + intégration), avec une couverture globale d'environ 92%. Convention du projet : aucun appel réseau ou chargement de modèle réel dans les tests unitaires (tout est mocké) ; les tests nécessitant un vrai modèle d'embedding ou un serveur Ollama réel sont désactivés par défaut et activables via des variables d'environnement (`NOTABENE_RUN_MODEL_TESTS`, `NOTABENE_RUN_OLLAMA_TESTS`).

## Limites connues

- Pas d'OCR : un PDF scanné sans couche texte n'est pas exploitable tel quel.
- Le chunking est basé sur le nombre de caractères, pas sur le nombre de tokens du modèle d'embedding — un raffinement futur pourrait aligner la taille des chunks sur la fenêtre de contexte exacte du modèle.
- La qualité du résumé et des réponses RAG dépend directement du modèle Ollama utilisé ; un modèle plus petit ira plus vite mais avec une qualité de synthèse moindre.
- Pas de recherche hybride (mots-clés + vecteurs) pour l'instant — la recherche est purement sémantique.
- Usage mono-utilisateur, sans authentification ni gestion multi-bibliothèques.

## Feuille de route

- Interface Streamlit de démonstration publique
- Aide à la rédaction (génération de brouillons d'état de l'art à partir d'un sous-ensemble de documents)
- Tags automatiques et regroupement thématique
- OCR pour les PDF scannés

## Licence

Voir [LICENSE](./LICENSE).