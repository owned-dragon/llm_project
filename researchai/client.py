from __future__ import annotations
from typing import Optional
import os

from google import genai

from .config import get_api_key
from . import DEFAULT_MODEL, FALLBACK_MODEL
from .prompts import build_prompt


def configure(key_override: Optional[str] = None) -> str:
    """No-op configurator: rely on GEMINI_API_KEY from .env/environment."""
    # Always read from environment/.env; do not mutate environment here
    key = get_api_key(None)
    return key


def _get_client() -> genai.Client:
    """Create a google-genai client using the API key from .env/environment."""
    key = get_api_key(None)
    return genai.Client(api_key=key)



def _extract_text(resp) -> str:
    """Safely extract text from a google-genai response."""
    try:
        t = getattr(resp, "text", None)
        if t:
            return t
    except Exception:
        pass
    # Fallbacks for potential structured responses
    try:
        candidates = getattr(resp, "candidates", None) or []
        for cand in candidates:
            parts = getattr(getattr(cand, "content", None), "parts", None) or []
            for part in parts:
                t = getattr(part, "text", None)
                if t:
                    return t
    except Exception:
        pass
    return ""


def run_inference(
    query: str,
    mode: str,
    url: Optional[str],
    doc_text: Optional[str],
    model_name: str = DEFAULT_MODEL,
    temperature: float = 0.3,
    top_p: float = 0.95,
    top_k: int = 40,
    max_output_tokens: int = 2048,
    system_instruction: Optional[str] = None,
) -> str:
    prompt = build_prompt(query, mode, url, doc_text)
    client = _get_client()
    # Note: The minimal call path for google-genai does not accept generation_config in this environment.

    # Include system instruction by prefixing the prompt when direct field is unavailable
    if system_instruction:
        full_contents = f"[System Instruction]\n{system_instruction}\n\n[User]\n{prompt}"
    else:
        full_contents = prompt

    try:
        resp = client.models.generate_content(model=model_name, contents=full_contents)
        text = _extract_text(resp)
        if text:
            return text
        return "Model returned no text. Try adjusting parameters or switching model."
    except Exception as e:
        # Fallback to FALLBACK_MODEL
        if model_name != FALLBACK_MODEL:
            try:
                resp = client.models.generate_content(model=FALLBACK_MODEL, contents=full_contents)
                text = _extract_text(resp)
                if text:
                    return f"[Fallback to {FALLBACK_MODEL}]\n\n{text}"
            except Exception:
                pass
        return f"Error from model: {e}"
