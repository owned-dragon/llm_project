from __future__ import annotations
from typing import Optional

import google.generativeai as genai

from .config import get_api_key
from . import DEFAULT_MODEL, FALLBACK_MODEL
from .prompts import build_prompt


def configure(key_override: Optional[str] = None) -> str:
    key = get_api_key(key_override)
    genai.configure(api_key=key)
    return key


def make_model(model_name: str, system_instruction: Optional[str] = None):
    try:
        return genai.GenerativeModel(model_name=model_name, system_instruction=system_instruction)
    except Exception:
        return genai.GenerativeModel(model_name=FALLBACK_MODEL, system_instruction=system_instruction)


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
    model = make_model(model_name, system_instruction)
    gen_cfg = {
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "max_output_tokens": int(max_output_tokens),
    }
    try:
        resp = model.generate_content(prompt, generation_config=gen_cfg)
        return resp.text
    except Exception as e:
        return f"Error from model: {e}"
