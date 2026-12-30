"""Validated JSON outputs from any generation backend.

Free-text answers parsed with regular expressions break as soon as a model
changes its wording. Here the expected answer is described by a Pydantic
model: its JSON schema is sent to the backend (which constrains the output
when it can), and the reply is validated against the model. An invalid reply
is retried once, with the validation errors shown to the model, before a
clear :class:`StructuredOutputError` is raised.
"""

import copy
import json
import logging
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from notabene.generation.base import GenerationBackend
from notabene.generation.exceptions import StructuredOutputError

logger = logging.getLogger("notabene.generation.structured")

DEFAULT_MAX_ATTEMPTS: int = 2
"""First attempt plus one correction attempt."""

_MAX_ERRORS_SHOWN: int = 5

ModelT = TypeVar("ModelT", bound=BaseModel)


_LOCAL_ONLY_KEYWORDS: frozenset[str] = frozenset(
    {"title", "description", "default", "minLength", "maxLength", "minimum", "maximum", "pattern"}
)
"""Schema keywords checked locally by Pydantic but not sent to the model.

Providers support different subsets of JSON Schema (Gemini's
OpenAI-compatible endpoint rejects some keywords); the schema sent only fixes
the structure, so that it is accepted everywhere. Field meanings are
explained in the prompt instead.
"""


def json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """Return a portable JSON schema describing the structure of ``model``.

    Nested models are inlined (no ``$defs``/``$ref``) and the keywords in
    :data:`_LOCAL_ONLY_KEYWORDS` are removed; Pydantic still enforces them
    when the reply is validated. The top-level ``title`` is kept: it names
    the schema (``response_format`` requires a name).
    """
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def clean(node: Any) -> Any:
        if isinstance(node, list):
            return [clean(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            return clean(copy.deepcopy(definitions[name]))
        cleaned: dict[str, Any] = {}
        for key, value in node.items():
            if key == "properties":
                # Keys of "properties" are field names, not keywords: keep them all.
                cleaned[key] = {name: clean(sub) for name, sub in value.items()}
            elif key not in _LOCAL_ONLY_KEYWORDS:
                cleaned[key] = clean(value)
        return cleaned

    portable = clean(schema)
    portable["title"] = schema.get("title", model.__name__)
    return portable


def json_object_candidates(raw: str) -> list[str]:
    """Return every complete JSON object found in a model reply, in order.

    Models without enforced output sometimes wrap the object in a Markdown
    fence, think aloud before it, or add a note after it, possibly with braces
    or example objects of their own. Each ``{`` is tried with a real JSON
    decoder; nested objects are not listed separately. The caller validates
    the candidates in order and keeps the first that matches.
    """
    decoder = json.JSONDecoder()
    candidates: list[str] = []
    position = raw.find("{")
    while position != -1:
        try:
            _value, end = decoder.raw_decode(raw, position)  # starts with "{": always an object
        except json.JSONDecodeError:
            position = raw.find("{", position + 1)
            continue
        candidates.append(raw[position:end])
        position = raw.find("{", end)
    return candidates


def _validate_reply(raw: str, output_model: type[ModelT]) -> ModelT:
    """Validate the first JSON object of the reply that matches the model.

    Raises:
        ValidationError: The error of the last candidate, the one most likely
            meant as the answer (earlier objects are usually examples or
            reasoning), or of the whole reply when it holds no JSON object.
    """
    candidates = json_object_candidates(raw)
    last_error: ValidationError | None = None
    for candidate in candidates:
        try:
            return output_model.model_validate_json(candidate)
        except ValidationError as err:
            last_error = err
    if last_error is not None:
        raise last_error
    return output_model.model_validate_json(raw.strip())  # no object: let Pydantic describe the problem


def _describe_errors(error: ValidationError) -> str:
    lines = []
    for detail in error.errors()[:_MAX_ERRORS_SHOWN]:
        location = ".".join(str(part) for part in detail["loc"]) or "(racine)"
        lines.append(f"- {location} : {detail['msg']}")
    return "\n".join(lines)


def generate_structured(
    backend: GenerationBackend,
    system_prompt: str,
    user_prompt: str,
    output_model: type[ModelT],
    *,
    temperature: float = 0.1,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> tuple[ModelT, str]:
    """Ask the backend for a reply matching ``output_model`` and validate it.

    Args:
        backend: Generation backend.
        system_prompt: Instructions, including a description of the expected fields.
        user_prompt: The content to work on.
        output_model: Pydantic model the reply must validate against.
        temperature: Sampling temperature.
        max_attempts: Total number of attempts (at least 1).

    Returns:
        The validated model instance and the raw reply it was parsed from.

    Raises:
        StructuredOutputError: If no attempt produced a valid reply.
        GenerationError: Backend failures propagate unchanged.
    """
    schema = json_schema_for(output_model)
    prompt = user_prompt
    raw = ""
    last_error: ValidationError | None = None

    for attempt in range(1, max(1, max_attempts) + 1):
        raw = backend.chat(system_prompt, prompt, temperature=temperature, json_schema=schema)
        try:
            return _validate_reply(raw, output_model), raw
        except ValidationError as err:
            last_error = err
            logger.warning(
                "Invalid %s reply from '%s' (attempt %d/%d): %d error(s)",
                output_model.__name__,
                backend.model_name,
                attempt,
                max_attempts,
                err.error_count(),
            )
            prompt = (
                f"{user_prompt}\n\n"
                "ATTENTION : ta réponse précédente n'était pas un JSON valide pour le format demandé.\n"
                f"Erreurs :\n{_describe_errors(err)}\n"
                "Réponds uniquement avec un objet JSON conforme, sans texte autour."
            )

    assert last_error is not None
    raise StructuredOutputError(output_model.__name__, raw, _describe_errors(last_error), cause=last_error)
