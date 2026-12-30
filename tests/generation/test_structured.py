"""Tests for validated JSON outputs (notabene.generation.structured)."""

import json
from typing import Any

from pydantic import BaseModel, Field
import pytest

from notabene.generation.exceptions import StructuredOutputError
from notabene.generation.structured import generate_structured, json_object_candidates, json_schema_for


class Inner(BaseModel):
    value: int = Field(ge=0)


class Outer(BaseModel):
    name: str
    items: list[Inner]


class ScriptedBackend:
    """Backend returning scripted replies and recording each call."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return "scripted"

    def is_available(self) -> bool:
        return True

    def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.1, json_schema: Any = None) -> str:
        self.calls.append({"system": system_prompt, "user": user_prompt, "temperature": temperature, "schema": json_schema})
        return self.replies.pop(0)


class Titled(BaseModel):
    title: str = Field(description="a field literally named title", min_length=1)
    tags: list[str] = Field(default_factory=list)


def test_json_schema_inlines_nested_models() -> None:
    schema = json_schema_for(Outer)

    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text
    assert schema["properties"]["items"]["items"]["properties"]["value"]["type"] == "integer"


def test_json_schema_keeps_only_portable_keywords() -> None:
    """Constraints stay local (Pydantic); the schema sent only fixes the structure."""
    schema = json_schema_for(Titled)

    assert schema["title"] == "Titled"  # top-level name, needed by response_format
    assert set(schema["properties"]) == {"title", "tags"}  # a field named "title" is kept
    title_field = schema["properties"]["title"]
    assert title_field == {"type": "string"}
    assert "default" not in json.dumps(schema["properties"]["tags"])
    assert schema["required"] == ["title"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": 1}', ['{"a": 1}']),
        ('```json\n{"a": {"b": 2}}\n```', ['{"a": {"b": 2}}']),
        ('Voici : {"a": 1} Bonne lecture.', ['{"a": 1}']),
        ('```json\n{"a": 1}\n```\n(voir {Source 1})', ['{"a": 1}']),
        ('<think>format {x} puis {"ex": 0}</think>{"a": 1}', ['{"ex": 0}', '{"a": 1}']),
        ("  pas de JSON  ", []),
        ("} inversé {", []),
    ],
)
def test_json_object_candidates(raw: str, expected: list[str]) -> None:
    assert json_object_candidates(raw) == expected


def test_the_first_candidate_matching_the_model_is_used() -> None:
    backend = ScriptedBackend('Exemple : {"name": 1}. Réponse : {"name": "n", "items": []}')

    parsed, _ = generate_structured(backend, "sys", "user", Outer)

    assert parsed.name == "n"
    assert len(backend.calls) == 1


def test_valid_first_reply_is_returned_with_its_raw_text() -> None:
    reply = '{"name": "n", "items": [{"value": 3}]}'
    backend = ScriptedBackend(reply)

    parsed, raw = generate_structured(backend, "sys", "user", Outer, temperature=0.4)

    assert parsed == Outer(name="n", items=[Inner(value=3)])
    assert raw == reply
    assert backend.calls == [{"system": "sys", "user": "user", "temperature": 0.4, "schema": json_schema_for(Outer)}]


def test_invalid_reply_is_retried_with_the_errors_shown() -> None:
    backend = ScriptedBackend('{"name": "n", "items": [{"value": -1}]}', '{"name": "n", "items": []}')

    parsed, _ = generate_structured(backend, "sys", "user", Outer)

    assert parsed.items == []
    retry = backend.calls[1]["user"]
    assert retry.startswith("user\n\n")
    assert "items.0.value" in retry
    assert backend.calls[1]["system"] == "sys"


def test_error_after_the_last_attempt_carries_the_last_reply() -> None:
    backend = ScriptedBackend("nope", '{"name": 5}')

    with pytest.raises(StructuredOutputError) as err:
        generate_structured(backend, "sys", "user", Outer)

    assert err.value.raw_response == '{"name": 5}'
    assert err.value.expected == "Outer"
    assert "name" in err.value.details and "items" in err.value.details


@pytest.mark.parametrize(("attempts", "expected_calls"), [(1, 1), (3, 3), (0, 1)])
def test_number_of_attempts(attempts: int, expected_calls: int) -> None:
    backend = ScriptedBackend(*["invalid"] * 3)

    with pytest.raises(StructuredOutputError):
        generate_structured(backend, "sys", "user", Outer, max_attempts=attempts)

    assert len(backend.calls) == expected_calls


def test_each_retry_restarts_from_the_original_prompt() -> None:
    """Corrections must not pile up: the third prompt holds one correction, for the second reply."""
    backend = ScriptedBackend('{"name": 1}', '{"items": []}', '{"name": "n", "items": []}')

    generate_structured(backend, "sys", "user", Outer, max_attempts=3)

    third = backend.calls[2]["user"]
    assert third.count("ATTENTION") == 1
    assert "- name :" in third  # error of the second reply (name missing)
    assert "items :" not in third  # error of the first reply only (items missing)


def test_retry_shows_the_errors_of_the_last_object_of_the_reply() -> None:
    """Earlier objects are usually examples; the last one is the attempted answer."""
    backend = ScriptedBackend(
        'Exemple : {"other": true}. Réponse : {"name": "n", "items": [{"value": -5}]}',
        '{"name": "n", "items": []}',
    )

    generate_structured(backend, "sys", "user", Outer)

    retry = backend.calls[1]["user"]
    assert "items.0.value" in retry
    assert "- name :" not in retry  # error of the example object only
