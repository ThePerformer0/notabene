#!/usr/bin/env python3
"""Script de constitution du corpus de démonstration NotaBene.

Ce script est un utilitaire ponctuel à exécuter manuellement une fois par le
développeur avant de déployer l'app sur Streamlit Community Cloud.  Il n'est
PAS un module du package ``notabene`` — il est conçu pour être lancé depuis
la racine du projet :

    python scripts/build_demo_corpus.py

Il télécharge 5 articles arXiv fondateurs du domaine RAG/NLP/LLM (libres de
droits, redistribution autorisée par arXiv) et les ingère dans le répertoire
ChromaDB dédié ``demo_data/chroma_db`` (séparé du répertoire de données
personnelles ``data/chroma_db``).
"""

from __future__ import annotations

import logging
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import requests

# Ajoute la racine du projet au path pour pouvoir importer notabene
# même sans `pip install -e .` dans l'environnement courant.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from notabene.ingestion import (
    PDFCorruptedError,
    PDFEmptyContentError,
    PDFEncryptedError,
)
from notabene.library import Library, LibraryError
from notabene.processing import EmbeddingError
from notabene.services import IngestionProgress, IngestionStep, ingest_pdf
from notabene.storage import (
    StorageError,
    get_chroma_client,
    get_or_create_collection,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEMO_PERSIST_DIR: str = "demo_data/chroma_db"
"""Répertoire ChromaDB dédié à la démo — NE PAS mélanger avec data/chroma_db."""

DEMO_LIBRARY_PATH: str = "demo_data/notabene.db"
"""Bibliothèque SQLite de la démo (source de vérité du corpus)."""

_REQUEST_TIMEOUT_S: float = 60.0
"""Timeout en secondes pour le téléchargement de chaque PDF arXiv."""

_RETRY_DELAY_S: float = 3.0
"""Délai entre les tentatives de téléchargement (évite le throttling arXiv)."""

_USER_AGENT: str = "NotaBene-DemoBuilder/0.1 (Academic Research; github.com/ThePerformer0/notabene)"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_demo_corpus")


@dataclass
class DemoDocument:
    """Représente un document arXiv à ingérer dans le corpus de démo.

    Attributes:
        arxiv_id: Identifiant arXiv (ex: ``"2005.11401"``).
        title: Titre du papier (utilisé pour l'affichage console et les métadonnées).
        authors: Auteurs principaux (chaîne libre).
    """

    arxiv_id: str
    title: str
    authors: str

    @property
    def pdf_url(self) -> str:
        """URL de téléchargement direct du PDF arXiv."""
        return f"https://arxiv.org/pdf/{self.arxiv_id}"

    @property
    def abstract_url(self) -> str:
        """URL de la page de résumé arXiv (référence bibliographique)."""
        return f"https://arxiv.org/abs/{self.arxiv_id}"


# ---------------------------------------------------------------------------
# Corpus : 5 articles fondateurs RAG / NLP / LLM (libres, redistribuables)
# ---------------------------------------------------------------------------

DEMO_DOCUMENTS: list[DemoDocument] = [
    DemoDocument(
        arxiv_id="2005.11401",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        authors="Lewis et al. (2020)",
    ),
    DemoDocument(
        arxiv_id="1706.03762",
        title="Attention Is All You Need",
        authors="Vaswani et al. (2017)",
    ),
    DemoDocument(
        arxiv_id="2005.14165",
        title="Language Models are Few-Shot Learners (GPT-3)",
        authors="Brown et al. (2020)",
    ),
    DemoDocument(
        arxiv_id="2302.13971",
        title="LLaMA: Open and Efficient Foundation Language Models",
        authors="Touvron et al. (2023)",
    ),
    DemoDocument(
        arxiv_id="2307.09288",
        title="LLaMA 2: Open Foundation and Fine-Tuned Chat Models",
        authors="Touvron et al. (2023)",
    ),
]


# ---------------------------------------------------------------------------
# Téléchargement
# ---------------------------------------------------------------------------


def _download_pdf(doc: DemoDocument, dest_path: Path) -> bool:
    """Télécharge le PDF arXiv dans ``dest_path``.

    Args:
        doc: Document arXiv à télécharger.
        dest_path: Chemin de destination sur le disque.

    Returns:
        ``True`` si le téléchargement a réussi, ``False`` sinon.
    """
    logger.info("Téléchargement : %s  (%s)", doc.title, doc.pdf_url)
    try:
        response = requests.get(
            doc.pdf_url,
            timeout=_REQUEST_TIMEOUT_S,
            headers={"User-Agent": _USER_AGENT},
            allow_redirects=True,
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as err:
        logger.error("  ✗ Échec du téléchargement : %s", err)
        return False

    dest_path.write_bytes(response.content)
    size_kb = len(response.content) / 1024
    logger.info("  ✓ PDF téléchargé (%.1f Ko) → %s", size_kb, dest_path)
    return True


# ---------------------------------------------------------------------------
# Pipeline d'ingestion
# ---------------------------------------------------------------------------


_PROGRESS_MESSAGES: dict[IngestionStep, str] = {
    IngestionStep.CHECKING_INDEX: "  → Vérification de l'index…",
    IngestionStep.EXTRACTING: "  → Extraction du texte PDF…",
    IngestionStep.CHUNKING: "  → Découpage en chunks (%(char_count)s caractères)…",
    IngestionStep.EMBEDDING: "  → Génération des embeddings pour %(chunk_count)s chunks…",
    IngestionStep.STORING: "  → Stockage dans ChromaDB…",
}


def _log_progress(progress: IngestionProgress) -> None:
    """Journalise chaque étape du pipeline d'ingestion."""
    logger.info(
        _PROGRESS_MESSAGES[progress.step],
        {"char_count": progress.char_count, "chunk_count": progress.chunk_count},
    )


def _ingest_document(
    doc: DemoDocument,
    pdf_path: Path,
    collection: object,
    library: Library,
) -> bool:
    """Ingère un PDF téléchargé dans la bibliothèque et la collection ChromaDB de démo.

    Args:
        doc: Métadonnées du document arXiv.
        pdf_path: Chemin vers le PDF téléchargé.
        collection: Collection ChromaDB cible.
        library: Bibliothèque SQLite de démo.

    Returns:
        ``True`` si l'ingestion a réussi (ou si le document était déjà indexé), ``False`` sinon.
    """
    try:
        result = ingest_pdf(
            pdf_path,
            collection,  # type: ignore[arg-type]
            library,
            source=doc.abstract_url,
            default_title=doc.title,
            default_author=doc.authors,
            on_progress=_log_progress,
        )
    except (PDFCorruptedError, PDFEncryptedError, PDFEmptyContentError) as err:
        logger.error("  ✗ Extraction PDF échouée : %s", err)
        return False
    except EmbeddingError as err:
        logger.error("  ✗ Embedding échoué : %s", err)
        return False
    except StorageError as err:
        logger.error("  ✗ Stockage ChromaDB échoué : %s", err)
        return False
    except LibraryError as err:
        logger.error("  ✗ Enregistrement dans la bibliothèque échoué : %s", err)
        return False

    if result.already_indexed:
        logger.info("  ⚡ Déjà indexé (hash: %s…) — ignoré.", result.document_id[:12])
    else:
        logger.info("  ✓ Indexé avec succès (%d chunks, ID: %s…)", result.chunk_count, result.document_id[:12])
    return True


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------


def main() -> None:
    """Point d'entrée du script de constitution du corpus de démo."""
    print()
    print("=" * 65)
    print("  NotaBene — Constitution du corpus de démonstration")
    print(f"  Répertoire cible : {DEMO_PERSIST_DIR}")
    print("=" * 65)
    print()

    # Initialise le client ChromaDB dédié démo
    logger.info("Initialisation de ChromaDB dans '%s'…", DEMO_PERSIST_DIR)
    client = get_chroma_client(DEMO_PERSIST_DIR)
    collection = get_or_create_collection(client)
    library = Library(DEMO_LIBRARY_PATH)

    success_count = 0
    failure_count = 0

    for i, doc in enumerate(DEMO_DOCUMENTS, start=1):
        print()
        print(f"[{i}/{len(DEMO_DOCUMENTS)}] {doc.title}")
        print(f"         Auteurs : {doc.authors}")
        print(f"         arXiv   : {doc.abstract_url}")

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            downloaded = _download_pdf(doc, tmp_path)
            if not downloaded:
                failure_count += 1
                continue

            ok = _ingest_document(doc, tmp_path, collection, library)
            if ok:
                success_count += 1
            else:
                failure_count += 1
        finally:
            tmp_path.unlink(missing_ok=True)

        # Pause polie entre chaque téléchargement pour ne pas surcharger arXiv
        if i < len(DEMO_DOCUMENTS):
            logger.debug("Pause %.1f s avant le prochain téléchargement…", _RETRY_DELAY_S)
            time.sleep(_RETRY_DELAY_S)

    print()
    print("=" * 65)
    print(f"  Résultat : {success_count} succès, {failure_count} échec(s)")
    print(f"  Corpus stocké dans : {Path(DEMO_PERSIST_DIR).resolve()}")
    print("=" * 65)
    print()

    if failure_count > 0:
        print("  ⚠  Certains documents n'ont pas pu être indexés.")
        print("     Vérifiez la connexion réseau et relancez le script.")
        sys.exit(1)

    print("  ✓  Corpus de démonstration prêt.")
    print("     Commitez 'demo_data/' puis déployez sur Streamlit Cloud.")
    print()


if __name__ == "__main__":
    main()
