import os
import textwrap
from typing import Optional

import requests
import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv
from io import BytesIO

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None

# Import shared package components (multi-file structure)
from researchai import (
    APP_NAME as PKG_APP_NAME,
    DEFAULT_MODEL as PKG_DEFAULT_MODEL,
    FALLBACK_MODEL as PKG_FALLBACK_MODEL,
    DEFAULT_GENERATION_CONFIG as PKG_DEFAULT_GEN,
)
from researchai.client import configure as client_configure, run_inference as client_run_inference
from researchai.ingestion import read_uploaded_files as pkg_read_uploaded_files

APP_NAME = PKG_APP_NAME
DEFAULT_MODEL = PKG_DEFAULT_MODEL
FALLBACK_MODEL = PKG_FALLBACK_MODEL

DEFAULT_GENERATION_CONFIG = PKG_DEFAULT_GEN


def configure_api(key: Optional[str] = None) -> str:
    # Load .env once at startup
    load_dotenv()
    return client_configure(key)


def make_model(model_name: str, system_instruction: Optional[str] = None):
    try:
        return genai.GenerativeModel(model_name=model_name, system_instruction=system_instruction)
    except Exception:
        return genai.GenerativeModel(model_name=FALLBACK_MODEL, system_instruction=system_instruction)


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
        texts = []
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
    """Combine text from uploaded PDFs and TXTs.
    Returns a single text blob limited in size.
    """
    if not files:
        return ""
    blobs = []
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

    url_note = ""
    if url:
        url_text = fetch_url_text(url)
        url_note = "\n" + f"Content from URL ({url}):" + "\n\n" + textwrap.dedent(url_text)

    doc_note = ""
    if doc_text:
        doc_note = "\n" + "Content from uploaded documents:" + "\n\n" + textwrap.dedent(doc_text)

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


def run_inference(
    query: str,
    mode: str,
    url: Optional[str],
    doc_text: Optional[str],
    model_name: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_output_tokens: int,
    system_instruction: Optional[str],
) -> str:
    return client_run_inference(
        query=query,
        mode=mode,
        url=url,
        doc_text=doc_text,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_output_tokens=max_output_tokens,
        system_instruction=system_instruction,
    )


def init_state():
    if "history" not in st.session_state:
        st.session_state.history = []


def main():
    st.set_page_config(page_title=f"{APP_NAME}", page_icon="🔬", layout="wide")
    init_state()

    st.title(f"{APP_NAME} — Gemini-powered Research Assistant")
    st.write(
        "Use this app for both student-friendly explanations and general research analysis."
    )

    with st.sidebar:
        st.header("Configuration")
        key_input = st.text_input("GEMINI_API_KEY", type="password", help="API key is not stored server-side")
        set_key = st.button("Set API Key")
        if set_key and key_input:
            os.environ["GEMINI_API_KEY"] = key_input
            st.success("API key set for this session.")

        st.subheader("Model & Mode")
        model_name = st.selectbox("Model", [DEFAULT_MODEL, FALLBACK_MODEL], index=0)
        mode = st.selectbox("Mode", ["Student", "Research"], index=1)

        st.subheader("Optional Context")
        url = st.text_input("URL to summarize/analyze (optional)")
        system_instruction = st.text_area("System instruction (optional)", height=80)
        uploaded = st.file_uploader(
            "Upload research papers (PDF/TXT)", type=["pdf", "txt"], accept_multiple_files=True
        )

        st.subheader("Generation Controls")
        temperature = st.slider("Temperature", 0.0, 1.0, DEFAULT_GENERATION_CONFIG["temperature"], 0.05)
        top_p = st.slider("Top-p", 0.1, 1.0, DEFAULT_GENERATION_CONFIG["top_p"], 0.05)
        top_k = st.slider("Top-k", 1, 100, DEFAULT_GENERATION_CONFIG["top_k"], 1)
        max_tokens = st.slider("Max output tokens", 256, 8192, DEFAULT_GENERATION_CONFIG["max_output_tokens"], 256)

        st.markdown("---")
        st.caption("Tip: set GEMINI_API_KEY as an environment variable to skip entering it each time.")

    query = st.text_area(
        "Ask a question or describe your research task",
        height=160,
        placeholder="e.g., Provide a rigorous yet concise overview of diffusion models and open research directions",
    )

    cols = st.columns([1, 1])
    with cols[0]:
        run = st.button("Run ResearchAI", type="primary")
    with cols[1]:
        clear = st.button("Clear History")

    if clear:
        st.session_state.history = []
        st.toast("History cleared")

    if run:
        try:
            configure_api(key_input if key_input else None)
        except Exception as e:
            st.error(str(e))
            st.stop()

        if not query.strip():
            st.warning("Please enter a query.")
            st.stop()

        # Prepare uploaded document text
        doc_text = pkg_read_uploaded_files(uploaded) if uploaded else ""

        with st.spinner("Running..."):
            answer = run_inference(
                query=query,
                mode=mode,
                url=url or None,
                doc_text=doc_text or None,
                model_name=model_name,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_output_tokens=max_tokens,
                system_instruction=system_instruction or None,
            )

        st.session_state.history.append({
            "query": query,
            "mode": mode,
            "url": url,
            "docs": "Yes" if (uploaded and len(uploaded) > 0) else "No",
            "answer": answer,
        })

    if st.session_state.history:
        st.subheader("Results")
        for i, item in enumerate(reversed(st.session_state.history), start=1):
            with st.expander(f"Result {i}: Mode={item['mode']} | URL={(item['url'] or 'None')} | Docs={item.get('docs','No')}"):
                st.markdown("### Query")
                st.write(item["query"])
                st.markdown("### Answer")
                st.markdown(item["answer"] or "(empty)")

    st.markdown("---")
    with st.expander("Help & Tips"):
        st.markdown(
            "- Student mode: Step-by-step, simple language, examples, study questions.\n"
            "- Research mode: Concise, rigorous, highlights assumptions, limitations, and follow-ups.\n"
            "- URL support performs a basic HTML fetch to include source text into the prompt. Verify critical claims.\n"
            "- Keep your API key secret; do not commit it."
        )


if __name__ == "__main__":
    main()
