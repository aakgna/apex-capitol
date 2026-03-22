"""
Anthropic Claude API wrapper with retry logic.
Uses claude-opus-4-6 with adaptive thinking for all agent calls.
"""
import json
import time
import os
from typing import Any, Optional

import anthropic
from dotenv import load_dotenv

from config import CLAUDE_MODEL, CLAUDE_MAX_TOKENS, CLAUDE_MAX_RETRIES
from utils.logger import get_logger

load_dotenv()
logger = get_logger(__name__)

_client: Optional[anthropic.Anthropic] = None


def get_client() -> anthropic.Anthropic:  # type: ignore[return]
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client


def ask_claude(
    prompt: str,
    system: str = "You are a quantitative financial analyst. Always respond with valid JSON.",
    max_tokens: int = CLAUDE_MAX_TOKENS,
    retries: int = CLAUDE_MAX_RETRIES,
) -> dict[str, Any]:
    """
    Send a prompt to Claude and parse the JSON response.
    On any error returns a neutral fallback so the pipeline never crashes.
    """
    client = get_client()

    for attempt in range(retries):
        try:
            response = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=max_tokens,
                thinking={"type": "adaptive"},
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            # Extract text from content blocks (thinking blocks come first)
            text = ""
            for block in response.content:
                if block.type == "text":
                    text = block.text
                    break

            # Strip markdown code fences if present
            text = text.strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            text = text.strip()

            return json.loads(text)

        except json.JSONDecodeError as e:
            logger.warning(f"Claude JSON parse error (attempt {attempt+1}): {e}")
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
        except anthropic.RateLimitError:
            logger.warning(f"Rate limited. Waiting 60s (attempt {attempt+1})")
            time.sleep(60)
        except anthropic.APIError as e:
            logger.error(f"Claude API error (attempt {attempt+1}): {e}")
            if attempt < retries - 1:
                time.sleep(2 ** attempt)

    # Fallback neutral response
    logger.error("Claude call failed after all retries. Returning neutral HOLD.")
    return {
        "signal":     "HOLD",
        "confidence": 0.5,
        "reasoning":  "API unavailable — neutral fallback",
        "data":       {},
    }
