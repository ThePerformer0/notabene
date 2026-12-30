"""Base interface and protocol definition for text generation backends in NotaBene."""

from typing import Any, Protocol


class GenerationBackend(Protocol):
    """Interface commune pour tout moteur de génération de texte (local ou API)."""

    @property
    def model_name(self) -> str:
        """Nom du modèle utilisé par ce backend."""
        ...

    def is_available(self) -> bool:
        """Vérification rapide et légère de la disponibilité du backend
        (PAS un appel de génération complet)."""
        ...

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Envoie un prompt système + utilisateur, retourne la réponse texte brute.

        Avec ``json_schema``, le backend demande au modèle une réponse JSON
        conforme à ce schéma, quand le fournisseur sait l'imposer. La réponse
        reste à valider par l'appelant (voir ``generation.structured``).

        Raises:
            GenerationError (ou sous-classe) en cas d'échec — voir
            exceptions.py pour la hiérarchie précise attendue par backend.
        """
        ...
