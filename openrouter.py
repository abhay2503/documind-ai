"""
OpenRouter = one API key, many LLMs, behind an OpenAI-compatible API.

    map_model()            MAP step:    one part of a long document -> plain-text notes (fast, cheap model)
    reduce_model(Schema)   REDUCE step: the whole text or the notes  -> Schema object (stronger model)

This is the ONLY file that knows about OpenRouter. mapreduce.py just receives functions,
so switching provider again means changing only this file (and its settings in .env).

Errors are the OpenAI SDK's (openai.APIStatusError): they have .status_code and .response.headers,
which is what errors.classify and mapreduce's 429 retry already read.
"""

import os

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from mapreduce import MAP_MAX_OUTPUT

BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MAP_MODEL = "anthropic/claude-haiku-5.5"
DEFAULT_REDUCE_MODEL = "qwen/qwen3.5-27b"


def _api_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (put it in .env or the Lambda environment)")
    return key


def _chat(model, **options):
    # No temperature: some models (e.g. Claude Haiku 5.5) only accept the default sampling settings
    # max_retries=0: the SDK would retry 429/5xx by itself. mapreduce.call_with_retry is the ONLY retry
    # (bounded: 3 retries, Retry-After respected), so a call can never retry 3 x 3 times.
    options.setdefault("max_retries", 0)
    return ChatOpenAI(model=model, api_key=SecretStr(_api_key()), base_url=BASE_URL, **options)


def map_model(model=None, **options):
    """Plain-text model for the MAP step. Short answers, so the token budget holds."""
    model = model or os.environ.get("OPENROUTER_MAP_MODEL") or DEFAULT_MAP_MODEL
    # Sent as OpenRouter's own "max_tokens" (supported by every model there): LangChain would rename
    # max_tokens to "max_completion_tokens", which not every OpenRouter model supports
    max_tokens = options.pop("max_tokens", MAP_MAX_OUTPUT)
    extra_body = {"max_tokens": max_tokens} if max_tokens else {}
    # Never route to these OpenRouter providers (default: Amazon Bedrock, while our AWS account has its
    # Bedrock Error 002 issue). Everything else is left to OpenRouter's own routing and fallback.
    ignored = [p.strip() for p in os.environ.get("OPENROUTER_MAP_IGNORE_PROVIDERS", "amazon-bedrock").split(",")
               if p.strip()]
    if ignored:
        extra_body["provider"] = {"ignore": ignored}
    return _chat(model, extra_body=extra_body, **options)


def reduce_model(schema, model=None, **options):
    """Structured model for the final call: .invoke(messages) returns a validated `schema` object."""
    model = model or os.environ.get("OPENROUTER_REDUCE_MODEL") or DEFAULT_REDUCE_MODEL
    # require_parameters: OpenRouter only sends the request to a provider that supports
    # response_format/json_schema for this model (otherwise it could silently ignore it)
    llm = _chat(model, extra_body={"provider": {"require_parameters": True}}, **options)
    # json_schema + strict: the answer must match `schema` exactly
    return llm.with_structured_output(schema, method="json_schema", strict=True)
