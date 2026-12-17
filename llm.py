"""Second opinion from an LLM on Groq. Optional: everything works without a key.

Configuration (environment variables, or Streamlit secrets on Community Cloud):
    GROQ_API_KEY   required to enable the second opinion
    GROQ_MODEL     optional, defaults to openai/gpt-oss-120b

The model only reads the article. It has no web search, so it can't verify recent
events; it judges plausibility, sourcing and tone from what it already knows.
"""

import json
import os

DEFAULT_MODEL = "openai/gpt-oss-120b"
MAX_ARTICLE_CHARS = 3000      # keeps one request well inside the free tier's tokens/minute
TIMEOUT_SECONDS = 30

SYSTEM_PROMPT = (
    "You assess news articles for signs of misinformation. You cannot browse the web. "
    "Judge only from the text and your general knowledge: are the claims plausible, are "
    "sources named, is the language sensational or manipulative, are there internal "
    "contradictions? If you can't tell, say uncertain rather than guessing."
)

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["real", "fake", "uncertain"]},
        "confidence": {"type": "number"},
        "red_flags": {"type": "array", "items": {"type": "string"}},
        "reasoning": {"type": "string"},
    },
    "required": ["verdict", "confidence", "red_flags", "reasoning"],
    "additionalProperties": False,
}


class LLMUnavailable(Exception):
    """No API key, a network or quota problem, or a reply that couldn't be used."""


def model_name() -> str:
    return os.environ.get("GROQ_MODEL") or DEFAULT_MODEL


def is_configured() -> bool:
    return bool(os.environ.get("GROQ_API_KEY"))


def second_opinion(text: str) -> dict:
    """Ask the LLM for a verdict, a confidence (0-1), red flags and a short reasoning."""
    if not is_configured():
        raise LLMUnavailable("GROQ_API_KEY is not set.")
    from groq import Groq, GroqError

    article = text.strip()[:MAX_ARTICLE_CHARS]
    try:
        client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=TIMEOUT_SECONDS, max_retries=1)
        response = client.chat.completions.create(
            model=model_name(),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Article:\n\n{article}"},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "assessment", "strict": True, "schema": RESPONSE_SCHEMA},
            },
            temperature=0,
            max_completion_tokens=1500,
        )
        result = json.loads(response.choices[0].message.content)
    except GroqError as error:
        raise LLMUnavailable(_friendly(error)) from error
    except (json.JSONDecodeError, TypeError, IndexError) as error:
        raise LLMUnavailable("The model's reply couldn't be read.") from error

    result["confidence"] = max(0.0, min(1.0, float(result["confidence"])))
    result["model"] = model_name()
    return result


def _friendly(error: Exception) -> str:
    status = getattr(error, "status_code", None)
    if status == 429:
        return "The Groq free-tier limit has been reached. Try again in a minute, or tomorrow."
    if status in (401, 403):
        return "The Groq API key was rejected."
    if status == 404:
        return f"The model {model_name()} isn't available on this Groq account."
    return f"Groq request failed: {type(error).__name__}."
