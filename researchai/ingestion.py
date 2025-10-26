from __future__ import annotations
import textwrap
from io import BytesIO

import requests

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None


def fetch_url_text(url: str, max_chars: int = 8000) -> str:
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        text = resp.text
        if len(text) > max_chars:
            text = text[:max_chars] + "... [truncated]"
        return text
    except Exception as e:
        return f"[Unable to fetch URL: {e}]"


def extract_text_from_pdf(file_bytes: bytes, max_chars: int = 200000) -> str:
    if PdfReader is None:
        return "[PDF support not available: install pypdf]"
    try:
        reader = PdfReader(BytesIO(file_bytes))
        texts: list[str] = []
        for page in reader.pages:
            try:
                t = page.extract_text() or ""
            except Exception:
                t = ""
            if t:
                texts.append(t)
            if sum(len(x) for x in texts) > max_chars:
                break
        out = "\n\n".join(texts)
        if len(out) > max_chars:
            out = out[:max_chars] + "... [truncated]"
        return out or "[No extractable text found in PDF]"
    except Exception as e:
        return f"[Failed to read PDF: {e}]"


def read_uploaded_files(files) -> str:
    if not files:
        return ""
    blobs: list[str] = []
    for f in files:
        name = getattr(f, "name", "uploaded")
        suffix = (name.split(".")[-1] or "").lower()
        try:
            data = f.read()
        except Exception:
            data = getattr(f, "getvalue", lambda: b"")()
        if suffix == "pdf":
            blobs.append(extract_text_from_pdf(data))
        else:
            try:
                blobs.append(data.decode("utf-8", errors="replace"))
            except Exception:
                blobs.append("[Unsupported file encoding]")
    combined = "\n\n".join(blobs)
    if len(combined) > 200000:
        combined = combined[:200000] + "... [truncated]"
    return combined


def format_url_note(url: str | None) -> str:
    if not url:
        return ""
    txt = fetch_url_text(url)
    return "\n" + f"Content from URL ({url}):" + "\n\n" + textwrap.dedent(txt)


def format_docs_note(doc_text: str | None) -> str:
    if not doc_text:
        return ""
    return "\n" + "Content from uploaded documents:" + "\n\n" + textwrap.dedent(doc_text)


def read_uploaded_files_with_markers(files) -> str:
    """Read files but preserve source markers for citations.

    - For PDFs, prefix each page with a header: === [filename] p.<N> ===
    - For TXTs, prefix the whole file with: === [filename] ===
    """
    if not files:
        return ""
    parts: list[str] = []
    for f in files:
        name = getattr(f, "name", "uploaded")
        suffix = (name.split(".")[-1] or "").lower()
        try:
            data = f.read()
        except Exception:
            data = getattr(f, "getvalue", lambda: b"")()
        if suffix == "pdf" and PdfReader is not None:
            try:
                reader = PdfReader(BytesIO(data))
                for i, page in enumerate(reader.pages, start=1):
                    try:
                        t = page.extract_text() or ""
                    except Exception:
                        t = ""
                    if t:
                        parts.append(f"\n=== [{name}] p.{i} ===\n{t}")
            except Exception:
                parts.append(f"\n=== [{name}] ===\n[Failed to read PDF]")
        else:
            try:
                txt = data.decode("utf-8", errors="replace")
            except Exception:
                txt = "[Unsupported file encoding]"
            parts.append(f"\n=== [{name}] ===\n{txt}")

    combined = "\n\n".join(parts).strip()
    if len(combined) > 200000:
        combined = combined[:200000] + "... [truncated]"
    return combined
