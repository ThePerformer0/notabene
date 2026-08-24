"""Base interface and protocol definition for text generation backends in NotaBene."""

from typing import Protocol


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

    def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        """Envoie un prompt système + utilisateur, retourne la réponse texte brute.

        Raises:
            GenerationError (ou sous-classe) en cas d'échec — voir
            exceptions.py pour la hiérarchie précise attendue par backend.
        """
        ...
