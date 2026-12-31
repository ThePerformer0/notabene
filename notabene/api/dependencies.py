"""FastAPI dependencies giving the routes their resources.

Routes declare what they need (``LibraryDep``, ``CollectionDep``...) and
FastAPI calls these functions per request, so the routes never reach for a
global and tests can swap the resources of a whole application at once.
"""

from typing import Annotated

from chromadb.api.models.Collection import Collection
from fastapi import Depends, Request

from notabene.api.errors import ApiError
from notabene.api.resources import Resources
from notabene.generation import GenerationBackend
from notabene.library import Library


def get_resources(request: Request) -> Resources:
    """Return the resources of the application serving the request."""
    return request.app.state.resources


ResourcesDep = Annotated[Resources, Depends(get_resources)]


def get_library(resources: ResourcesDep) -> Library:
    return resources.library()


def get_collection(resources: ResourcesDep) -> Collection:
    return resources.collection()


def get_available_backend(resources: ResourcesDep) -> GenerationBackend:
    """Return the LLM backend, or answer 503 when it cannot be reached.

    Checked before any work, so a question is not embedded and searched for
    nothing.
    """
    backend = resources.backend()
    if not backend.is_available():
        raise ApiError(503, "llm_unavailable", "The language model is not reachable.")
    return backend


LibraryDep = Annotated[Library, Depends(get_library)]
CollectionDep = Annotated[Collection, Depends(get_collection)]
BackendDep = Annotated[GenerationBackend, Depends(get_available_backend)]
