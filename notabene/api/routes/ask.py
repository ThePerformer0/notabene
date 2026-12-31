"""Questions answered from the indexed documents, with checked quotes."""

import logging

from fastapi import APIRouter

from notabene.api.dependencies import BackendDep, ResourcesDep
from notabene.api.schemas import AskIn, AskOut, ErrorOut
from notabene.generation import answer_with_rag
from notabene.library import LibraryError
from notabene.services import locate_quote_pages

logger = logging.getLogger("notabene.api")

router = APIRouter(tags=["questions"])


@router.post(
    "/ask",
    response_model=AskOut,
    responses={503: {"model": ErrorOut, "description": "The language model or the index is not available"}},
)
def ask(body: AskIn, resources: ResourcesDep, backend: BackendDep) -> AskOut:
    """Answer a question from the most relevant passages, citing them as [Source N].

    Every quote of the answer is checked against its source: verified,
    approximate, not found, or found in another source (misattributed).
    """
    results = resources.retrieve(body.question, body.top_k, body.source_type)
    answer = answer_with_rag(question=body.question, search_results=results, backend=backend)
    try:
        library = resources.library()
    except LibraryError as err:  # quotes keep the pages of their chunk
        logger.warning("Library unavailable to locate quote pages: %s", err)
    else:
        answer = locate_quote_pages(answer, library)
    return AskOut.from_answer(answer)
