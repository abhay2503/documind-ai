"""OpenRouter provider tests. Every HTTP request goes to a fake transport: no real API calls."""

import json

import httpx
import openai
import pytest
from pydantic import BaseModel

import openrouter
from errors import REQUEST_REJECTED, SERVICE_UNAVAILABLE, TOO_LARGE, classify
from mapreduce import MAP_MAX_OUTPUT, call_with_retry


class Summary(BaseModel):
    overview: str
    keyPoints: list[str]


def completion(content):
    return {
        "id": "gen-1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class FakeOpenRouter:
    """Records each request and answers with the next prepared response."""

    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def __call__(self, request):
        self.requests.append(request)
        status, body, headers = self.responses.pop(0)
        return httpx.Response(status, json=body, headers=headers)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))

    @property
    def last_body(self):
        return json.loads(self.requests[-1].content)


def ok(content):
    return (200, completion(content), {})


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("OPENROUTER_MAP_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_REDUCE_MODEL", raising=False)


def test_missing_api_key_fails_clearly(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        openrouter.map_model()


def test_map_model_sends_haiku_request_to_openrouter():
    fake = FakeOpenRouter(ok("- note one\n- note two"))
    llm = openrouter.map_model(http_client=fake.client())

    answer = llm.invoke([("system", "rules"), ("human", "part of a document")])

    assert answer.content == "- note one\n- note two"
    request = fake.requests[0]
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-or-test"
    body = fake.last_body
    assert body["model"] == "anthropic/claude-haiku-5.5"
    assert body["max_tokens"] == MAP_MAX_OUTPUT
    assert "max_completion_tokens" not in body
    assert "temperature" not in body   # Haiku 5.5 rejects non-default sampling settings


def test_reduce_model_returns_validated_structured_output():
    fake = FakeOpenRouter(ok(json.dumps({"overview": "It is short.", "keyPoints": ["a", "b"]})))
    llm = openrouter.reduce_model(Summary, http_client=fake.client())

    result = llm.invoke([("human", "notes")])

    assert result == Summary(overview="It is short.", keyPoints=["a", "b"])
    body = fake.last_body
    assert body["model"] == "qwen/qwen3.5-27b"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["provider"] == {"require_parameters": True}


def test_models_can_be_changed_in_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_MAP_MODEL", "x/map")
    monkeypatch.setenv("OPENROUTER_REDUCE_MODEL", "x/reduce")
    fake = FakeOpenRouter(ok("notes"), ok(json.dumps({"overview": "o", "keyPoints": []})))

    openrouter.map_model(http_client=fake.client()).invoke("t")
    assert fake.last_body["model"] == "x/map"
    openrouter.reduce_model(Summary, http_client=fake.client()).invoke("t")
    assert fake.last_body["model"] == "x/reduce"


@pytest.mark.parametrize("status, expected", [
    (400, REQUEST_REJECTED), (401, SERVICE_UNAVAILABLE), (402, SERVICE_UNAVAILABLE), (404, SERVICE_UNAVAILABLE),
    (413, TOO_LARGE), (429, None), (502, None),
])
def test_openrouter_http_errors_are_classified(status, expected):
    fake = FakeOpenRouter((status, {"error": {"message": "x", "code": status}}, {}))
    llm = openrouter.map_model(http_client=fake.client(), max_retries=0)

    with pytest.raises(openai.APIStatusError) as caught:
        llm.invoke("t")

    assert classify(caught.value) == expected


def test_openrouter_429_is_retried_after_retry_after_header():
    fake = FakeOpenRouter(
        (429, {"error": {"message": "rate limited", "code": 429}}, {"retry-after": "7"}),
        ok("notes"),
    )
    llm = openrouter.map_model(http_client=fake.client(), max_retries=0)
    waits = []

    result, retries = call_with_retry(lambda text: llm.invoke(text).content, "t", sleep=waits.append)

    assert result == "notes" and retries == 1
    assert waits == [7.0]
    assert len(fake.requests) == 2


def test_openrouter_5xx_is_retried_and_a_permanent_4xx_is_not():
    fake = FakeOpenRouter((503, {"error": {"message": "x", "code": 503}}, {}), ok("notes"))
    llm = openrouter.map_model(http_client=fake.client())
    assert call_with_retry(lambda t: llm.invoke(t).content, "t", sleep=lambda s: None) == ("notes", 1)

    fake = FakeOpenRouter((401, {"error": {"message": "bad key", "code": 401}}, {}), ok("never"))
    llm = openrouter.map_model(http_client=fake.client())
    with pytest.raises(openai.AuthenticationError):
        call_with_retry(lambda t: llm.invoke(t).content, "t", sleep=lambda s: None)
    assert len(fake.requests) == 1


def test_the_sdk_does_not_add_its_own_hidden_retries():
    fake = FakeOpenRouter((429, {"error": {"message": "x", "code": 429}}, {}), ok("notes"))
    llm = openrouter.map_model(http_client=fake.client())          # default options
    with pytest.raises(openai.RateLimitError):
        llm.invoke("t")
    assert len(fake.requests) == 1


def test_map_requests_skip_amazon_bedrock_by_default(monkeypatch):
    monkeypatch.delenv("OPENROUTER_MAP_IGNORE_PROVIDERS", raising=False)
    fake = FakeOpenRouter(ok("n"))
    openrouter.map_model(http_client=fake.client()).invoke("t")
    assert fake.last_body["provider"] == {"ignore": ["amazon-bedrock"]}
    assert "order" not in fake.last_body["provider"]               # no provider selection of our own


def test_ignored_providers_are_configurable(monkeypatch):
    monkeypatch.setenv("OPENROUTER_MAP_IGNORE_PROVIDERS", "")
    fake = FakeOpenRouter(ok("n"))
    openrouter.map_model(http_client=fake.client()).invoke("t")
    assert "provider" not in fake.last_body


def test_map_output_cap_can_be_removed():
    fake = FakeOpenRouter(ok("summary"))
    openrouter.map_model(max_tokens=None, http_client=fake.client()).invoke("t")
    assert "max_tokens" not in fake.last_body
    assert "max_completion_tokens" not in fake.last_body
