from __future__ import annotations
from typing import Optional

from . import APP_NAME
from .ingestion import format_url_note, format_docs_note


def build_prompt(query: str, mode: str, url: Optional[str] = None, doc_text: Optional[str] = None) -> str:
    audience = (
        "undergraduate students and beginners" if mode == "Student" else "researchers and advanced readers"
    )
    goals = {
        "Student": (
            "Explain step-by-step with simple language, examples, and key definitions. "
            "Provide a short summary and 3-5 study questions at the end. "
            "If appropriate, show formulas in readable plain text."
        ),
        "Research": (
            "Provide concise, rigorous analysis, highlight assumptions, methods, and limitations. "
            "Offer potential follow-up ideas and related concepts. Summarize key takeaways in bullet points."
        ),
    }

    url_note = format_url_note(url)
    doc_note = format_docs_note(doc_text)

    lines = [
        f"You are {APP_NAME} assisting {audience}.",
        "",
        "Task/Question:",
        query,
        "",
        "Guidelines:",
        goals.get(mode, goals["Research"]),
        "",
        "Output Requirements:",
        "- Use clear headings and short paragraphs.",
        "- If steps are appropriate, format them as numbered steps.",
        "- If referencing external facts, mention likely sources or how to verify.",
    ]
    if url_note:
        lines.append(url_note)
    if doc_note:
        lines.append(doc_note)
    return "\n".join(str(x) for x in lines)
