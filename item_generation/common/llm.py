"""LLM clients, JSON parsing, and retry behavior shared by all sources."""

import json
import os
import re
import time
from pathlib import Path

import anthropic
import tqdm
from dotenv import load_dotenv
from openai import OpenAI

try:
    from together import Together
except ImportError:  # Together is an optional provider.
    Together = None


REPO_ROOT = Path(__file__).resolve().parents[2]


def make_client(provider: str):
    load_dotenv(REPO_ROOT / ".env")
    provider = provider.lower()
    if provider == "anthropic":
        return anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    if provider == "openai":
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    if provider == "together":
        if Together is None:
            raise ImportError("together package not installed")
        return Together(api_key=os.getenv("TOGETHER_API_KEY"))
    if provider == "fireworks":
        return OpenAI(
            base_url="https://api.fireworks.ai/inference/v1",
            api_key=os.getenv("FIREWORKS_API_KEY"),
        )
    if provider == "local":
        return OpenAI(
            base_url=os.getenv("LOCAL_BASE_URL", "http://127.0.0.1:8000/v1"),
            api_key=os.getenv("LOCAL_API_KEY", "local-dev-key"),
        )
    raise ValueError(f"Unknown provider: {provider!r}")


class TokenLimitError(RuntimeError):
    """The call hit an enforced token limit before producing an answer. Not
    retried: the same call would hit the same limit, and the tokens are billed."""


def call_llm(client, model, provider, system, user, max_tokens, temperature=0,
             reasoning_effort=None, hard_max_tokens=None):
    if provider.lower() == "anthropic":
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        if not response.content:
            raise ValueError(f"Empty Anthropic response: stop_reason={response.stop_reason}")
        return response.content[0].text

    kwargs = {"response_format": {"type": "json_object"}}
    if "gpt-5" in model:
        kwargs["reasoning_effort"] = "minimal"
    else:
        kwargs["temperature"] = temperature
        # Opt-in. Note max_tokens is NOT sent on this path, so this is the only
        # lever on a reasoning model's hidden thinking (GLM-5.3 on Together
        # honours "low"; it spends ~94% of generation output on reasoning).
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
    # max_tokens above is historical and NOT sent on this path; only an explicit
    # hard_max_tokens is. Opt-in, so callers that never set one keep their
    # existing behaviour.
    if hard_max_tokens:
        kwargs["max_tokens"] = hard_max_tokens
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        **kwargs,
    )
    choice = response.choices[0]
    if hard_max_tokens and "length" in str(choice.finish_reason).lower():
        raise TokenLimitError(f"hit max_tokens={hard_max_tokens} before finishing")
    return choice.message.content


def parse_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)


def retry(fn, *, attempts=3, verbose=False, what=""):
    for attempt in range(attempts):
        try:
            return fn()
        except TokenLimitError:
            raise
        except Exception as exc:
            rate_limited = any(
                marker in str(exc).lower()
                for marker in ("rate limit", "rate_limit", "429", "too many requests")
            )
            wait = (30 if rate_limited else 5) * (2 ** attempt)
            if verbose:
                tqdm.tqdm.write(
                    f"  {what} error (attempt {attempt + 1}): "
                    f"{str(exc)[:160]} — retry in {wait}s"
                )
            if attempt < attempts - 1:
                time.sleep(wait)
    return None


_parse_json = parse_json
_retry = retry
