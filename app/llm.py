"""One place for talking to Claude: the client, error handling and structured (JSON) replies."""

from functools import lru_cache
from typing import TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from app.config import get_settings

ModelT = TypeVar("ModelT", bound=BaseModel)


class LLMError(Exception):
    """A problem the user can fix, such as a missing or wrong API key."""


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    api_key = get_settings().anthropic_api_key
    if not api_key:
        raise LLMError("ANTHROPIC_API_KEY is missing. Add it to your .env file.")
    return anthropic.Anthropic(api_key=api_key)


def ask_for_json(
    system: str, prompt: str, output_model: type[ModelT], max_tokens: int = 2048, model: str | None = None
) -> ModelT | None:
    """Ask Claude for a reply shaped like output_model (structured outputs enforce the shape).

    Returns None if Claude declines or gets cut off, so callers can fall back safely.
    """
    try:
        response = get_client().messages.parse(
            model=model or get_settings().anthropic_model,
            max_tokens=max_tokens,  # Claude may think before answering, and thinking tokens count here too
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=output_model,
            output_config={"effort": "low"},  # cheapest and fastest level; enough for short support tasks
        )
    except anthropic.AuthenticationError:
        raise LLMError("Anthropic rejected the API key. Check ANTHROPIC_API_KEY in your .env file.") from None
    except anthropic.RateLimitError:
        raise LLMError("Too many requests to Anthropic. Wait a minute and try again.") from None
    except anthropic.APIConnectionError:
        raise LLMError("Could not reach the Anthropic API. Check your internet connection.") from None
    except anthropic.APIStatusError as error:
        raise LLMError(f"Anthropic API error {error.status_code}: {error.message}") from None
    except ValidationError:
        # The reply was not complete JSON, e.g. Claude refused or hit max_tokens mid-answer.
        return None

    if response.stop_reason != "end_turn":  # e.g. "refusal" or "max_tokens"
        return None
    return response.parsed_output
