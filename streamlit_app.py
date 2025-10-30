# Basic stopword set used in simple text analytics
STOPWORDS = set("""
    the a an and or of in on for to from with without within between among into onto over under again
    is are was were be being been by as at that this these those which who whom whose what when where why how
    we you they he she it them his her their our your my mine yours ours theirs its if else then than not no
    using use used based study research paper method methods results discussion conclusion abstract
""".split())
import os
import json
import tempfile
import re
import textwrap
from typing import Optional

import requests
import streamlit as st
from dotenv import load_dotenv
from io import BytesIO
from streamlit.components.v1 import html
from pyvis.network import Network
from visualizer import plot_from_gemini, parse_gemini_chart_json
from sections.quiz import render_quiz
from sections.dashboards import render_dashboards
from sections.notebooklm import render_notebooklm_features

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
from researchai.ingestion import (
    read_uploaded_files as pkg_read_uploaded_files,
    read_uploaded_files_with_markers as pkg_read_with_markers,
)

APP_NAME = PKG_APP_NAME
DEFAULT_MODEL = PKG_DEFAULT_MODEL
FALLBACK_MODEL = PKG_FALLBACK_MODEL

DEFAULT_GENERATION_CONFIG = PKG_DEFAULT_GEN


def configure_api(key: Optional[str] = None) -> str:
    # Load .env once at startup
    load_dotenv()
    return client_configure(key)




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


def summarize_documents(doc_text: str, model_name: str) -> str:
    """Create a short summary for uploaded documents using the LLM."""
    if not doc_text.strip():
        return ""
    summary_instruction = (
        "Provide a concise summary of the uploaded document content: "
        "- 4-6 bullet points capturing the main ideas\n"
        "- List 5 key terms or concepts\n"
        "- Keep under 150 words"
    )
    return client_run_inference(
        query="Summarize the uploaded document succinctly.",
        mode="Research",
        url=None,
        doc_text=doc_text,
        model_name=model_name,
        temperature=0.2,
        top_p=0.9,
        top_k=20,
        max_output_tokens=600,
        system_instruction=summary_instruction,
    )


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


def summarize_history(history: list[dict], model_name: str) -> str:
    """Summarize the prior Q&A turns to a compact context window."""
    if not history:
        return ""
    # Build a compact plain-text transcript capped in size
    lines = []
    for i, turn in enumerate(history, start=1):
        q = (turn.get("query", "") or "").strip()
        a = (turn.get("answer", "") or "").strip()
        if len(q) > 600:
            q = q[:600] + "..."
        if len(a) > 800:
            a = a[:800] + "..."
        lines.append(f"Turn {i}\nQ: {q}\nA: {a}")
    transcript = "\n\n".join(lines)
    instruction = (
        "Summarize the conversation so far into 5-7 crisp bullets capturing tasks, decisions, "
        "assumptions, and unresolved items. Keep under 150 words."
    )
    try:
        return client_run_inference(
            query="Summarize prior turns.",
            mode="Research",
            url=None,
            doc_text=transcript,
            model_name=model_name,
            temperature=0.1,
            top_p=0.9,
            top_k=20,
            max_output_tokens=400,
            system_instruction=instruction,
        )
    except Exception:
        return ""

def init_state():
    if "history" not in st.session_state:
        st.session_state.history = []
    if "doc_summary" not in st.session_state:
        st.session_state.doc_summary = ""
    if "doc_summary_combined" not in st.session_state:
        st.session_state.doc_summary_combined = ""
    if "doc_summaries" not in st.session_state:
        st.session_state.doc_summaries = {}
    if "last_upload_sig" not in st.session_state:
        st.session_state.last_upload_sig = ""
    if "conv_summary" not in st.session_state:
        st.session_state.conv_summary = ""
    if "_last_hist_count" not in st.session_state:
        st.session_state._last_hist_count = 0
    if "quiz" not in st.session_state:
        st.session_state.quiz = []
    if "quiz_loading" not in st.session_state:
        st.session_state.quiz_loading = False
    if "topic_graph" not in st.session_state:
        st.session_state.topic_graph = {"nodes": [], "edges": []}
    if "topic_graph_loading" not in st.session_state:
        st.session_state.topic_graph_loading = False
    if "chart_data" not in st.session_state:
        st.session_state.chart_data = None
    if "chart_explanation" not in st.session_state:
        st.session_state.chart_explanation = ""
    if "chart_suggestions" not in st.session_state:
        st.session_state.chart_suggestions = []
    if "chart_choice" not in st.session_state:
        st.session_state.chart_choice = None
    if "cached_doc_text" not in st.session_state:
        st.session_state.cached_doc_text = ""
    if "citation_index" not in st.session_state:
        st.session_state.citation_index = {}
    if "current_citation" not in st.session_state:
        st.session_state.current_citation = None
    if "current_citation_snippet" not in st.session_state:
        st.session_state.current_citation_snippet = ""
    # Voice features removed


def main():
    st.set_page_config(page_title=f"{APP_NAME}", page_icon="🔬", layout="wide")
    init_state()

    st.title(f"{APP_NAME} — AI-powered Research Assistant")
    st.write(
        "Use this app for both student-friendly explanations and general research analysis."
    )

    # Global CSS tweaks for cleaner, larger section titles
    st.markdown(
        """
        <style>
        h2, .stMarkdown h2 { font-size: 2rem !important; margin-top: 0.5rem; }
        h3, .stMarkdown h3 { font-size: 1.4rem !important; }
        .stButton>button { padding: 0.4rem 0.9rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Top-level placeholder for IMPORTANT loadings (e.g., document loading)
    upload_placeholder = st.empty()
    # Top-level placeholder for citation jumps
    citation_jump = st.empty()

    with st.sidebar:
        st.header("Configuration")
        st.caption("Using API_KEY from .env/environment.")

        st.subheader("Model & Mode")
        critical_answers = st.checkbox("Enable critical answers (use Pro)", value=False)
        model_name = "gemini-2.5-pro" if critical_answers else "gemini-2.5-flash"
        mode = st.selectbox("Mode", ["Student", "Research"], index=1)

        st.subheader("Optional Context")
        url = st.text_input("URL to summarize/analyze (optional)")
        system_instruction = st.text_area("System instruction (optional)", height=80)
        uploaded = st.file_uploader(
            "Upload research papers (PDF/TXT)", type=["pdf", "txt"], accept_multiple_files=True
        )

        with st.expander("Fine-tuned Controls", expanded=False):
            temperature = st.slider("Temperature", 0.0, 1.0, DEFAULT_GENERATION_CONFIG["temperature"], 0.05)
            top_p = st.slider("Top-p", 0.1, 1.0, DEFAULT_GENERATION_CONFIG["top_p"], 0.05)
            top_k = st.slider("Top-k", 1, 100, DEFAULT_GENERATION_CONFIG["top_k"], 1)
            max_tokens = st.slider("Max output tokens", 256, 8192, DEFAULT_GENERATION_CONFIG["max_output_tokens"], 256)

        st.markdown("---")
        st.caption("Tip: set API_KEY as an environment variable to skip entering it each time.")

        st.markdown("---")
        section = st.radio("Section", ["Chat", "NotebookLM", "Quiz", "Dashboards"], index=0, horizontal=True)

    # Cancel summaries as soon as we switch away from Chat
    if section != "Chat":
        st.session_state.doc_summary = ""
        st.session_state.doc_summary_combined = ""
        st.session_state.conv_summary = ""

    # Chat UI only when Chat section is selected
    if section == "Chat":
        # 1) Summarize with AI
        st.subheader("Summarize with AI")
        cols_sum = st.columns([1, 1, 2])
        with cols_sum[0]:
            summarize_click = st.button("Summarize with AI", key="btn_summarize")
        with cols_sum[1]:
            clear = st.button("Clear History", key="btn_clear_hist")
        if clear:
            st.session_state.history = []
            st.toast("History cleared")
        if summarize_click:
            try:
                configure_api(None)
                text_to_sum = st.session_state.cached_doc_text or (pkg_read_with_markers(uploaded) if uploaded else "")
                if not text_to_sum:
                    st.info("Upload PDFs/TXTs to summarize.")
                else:
                    with st.spinner("Summarizing documents..."):
                        st.session_state.doc_summary = summarize_documents(text_to_sum, model_name)
                        st.session_state.doc_summary_combined = st.session_state.doc_summary
                        st.session_state.doc_summaries = {}
            except Exception as e:
                st.error(f"Summarization failed: {e}")
        if st.session_state.doc_summary:
            st.markdown("### Document summary (combined)")
            st.markdown(st.session_state.doc_summary_combined or st.session_state.doc_summary)

        st.markdown("---")

        # 2) Ask a question
        st.subheader("Ask a question")
        query = st.text_area(
            "Question or research task",
            height=160,
            placeholder="e.g., Provide a rigorous yet concise overview of diffusion models and open research directions",
        )
        run = st.button("Run ResearchAI", type="primary")

        # (Removed) Cross-Domain Quick Analysis block
    else:
        query = ""
        run = False

    # On upload change: cache combined doc text only (no auto-summarize)
    uploads_sig = "" if not uploaded else ";".join(sorted([f.name for f in uploaded]))
    if uploaded and uploads_sig != st.session_state.last_upload_sig:
        try:
            # Prominent, top-of-page loading panel
            with upload_placeholder.container():
                st.markdown("## ⏳ Loading documents...")
                p = st.progress(0)
                p.progress(10)
                cached_text = pkg_read_with_markers(uploaded)
                p.progress(70)
                st.session_state.cached_doc_text = cached_text or ""
                st.session_state.last_upload_sig = uploads_sig
                # Build citation index: map (filename,page) -> snippet
                import re
                idx = {}
                current_key = None
                buf = []
                for line in (cached_text or "").splitlines():
                    m = re.match(r"^=== \[(.+?)\] p\.(\d+) ===\s*$", line.strip())
                    if m:
                        # flush previous
                        if current_key is not None:
                            idx[current_key] = "\n".join(buf)[:1200]
                        fname, page = m.group(1), m.group(2)
                        current_key = (fname, page)
                        buf = []
                    else:
                        buf.append(line)
                if current_key is not None and buf:
                    idx[current_key] = "\n".join(buf)[:1200]
                st.session_state.citation_index = idx
                p.progress(100)
                st.success("Documents loaded and cached.")
        except Exception as e:
            st.info(f"Upload detected but could not cache documents: {e}")
        finally:
            # Keep the status visible for a moment; will be replaced on next actions
            pass

    # Show citation jump panel if set
    if st.session_state.current_citation and st.session_state.current_citation_snippet:
        with citation_jump.container():
            fname, page = st.session_state.current_citation
            st.markdown(f"## 🔖 Citation: {fname} p.{page}")
            st.code(st.session_state.current_citation_snippet)
            if st.button("Close citation", key="btn_close_citation"):
                st.session_state.current_citation = None
                st.session_state.current_citation_snippet = ""

    # (Removed) Global summary displays to avoid duplication; summaries are shown only inside Chat UI

    # NotebookLM Section (routing)
    if section == "NotebookLM":
        render_notebooklm_features(uploaded, mode, model_name, top_p, top_k, max_tokens)

    # Quiz Section (routing)
    if section == "Quiz":
        render_quiz(uploaded, url, mode, model_name, top_p, top_k, max_tokens)

    # Dashboards Section (AI-generated multi-tile)
    if section == "Dashboards":
        render_dashboards(
            uploaded=uploaded,
            history=st.session_state.history,
            doc_summary=(st.session_state.doc_summary_combined or st.session_state.doc_summary),
            mode=mode,
            model_name=model_name,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
        )

    # (delegated) Visualizations handled entirely in sections.visualizations

    if section == "Chat" and run:
        try:
            configure_api(None)
        except Exception as e:
            st.error(str(e))
            st.stop()

        if not query.strip():
            st.warning("Please enter a query.")
            st.stop()

        with st.spinner("Running ResearchAI..."):
            # Prepare context text and auto-instruction for citations
            auto_instruction = ""
            if uploaded:
                # Reuse cached doc text collected at upload time
                doc_text = st.session_state.cached_doc_text or pkg_read_with_markers(uploaded)
                auto_instruction = (
                    "When referencing facts, include inline citations using the provided source markers, "
                    "e.g., [filename p.N] that match the === [filename] p.N === headers. "
                    "After answering, list 2-3 non-trivial insights or cross-paper connections when applicable."
                )
            else:
                doc_text = ""
            # If a URL is provided, request URL-style citations as well
            if (url or "").strip():
                auto_instruction = (auto_instruction + "\n" +
                    "If using the URL context, include inline citations like [URL] and quote short supporting snippets.").strip()

            # Update conversation summary if history changed
            if len(st.session_state.history) != st.session_state._last_hist_count:
                st.session_state.conv_summary = summarize_history(st.session_state.history, model_name)
                st.session_state._last_hist_count = len(st.session_state.history)

            # Merge auto and user system instructions
            recap_first = (
                "At the very top of your answer, include a brief 1-2 sentence recap connecting this response "
                "to the prior discussion and user goals."
            )
            conv_context = ("Conversation so far (summary):\n" + st.session_state.conv_summary) if st.session_state.conv_summary else ""
            merged_system_instruction = (
                "\n\n".join(x for x in [auto_instruction, system_instruction or "", conv_context, recap_first] if x).strip()
            )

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
                system_instruction=(merged_system_instruction or None),
            )

            st.session_state.history.append({
                "query": query,
                "mode": mode,
                "url": url,
                "docs": "Yes" if (uploaded and len(uploaded) > 0) else "No",
                "answer": answer,
            })

            # Refresh conversation summary right after adding the new turn
            try:
                st.session_state.conv_summary = summarize_history(st.session_state.history, model_name)
                st.session_state._last_hist_count = len(st.session_state.history)
            except Exception:
                pass

    if section == "Chat" and st.session_state.history:
        st.subheader("Results")
        for i, item in enumerate(reversed(st.session_state.history), start=1):
            with st.expander(f"{item['query']}"):
                st.write(item["query"])
                st.markdown("### Answer")
                st.markdown(item["answer"] or "(empty)")
                # Parse citations like [filename p.N] and render jump buttons
                import re
                ans_text = item.get("answer") or ""
                cites = re.findall(r"\[([^\]\n]+) p\.(\d+)\]", ans_text)
                if cites:
                    st.markdown("#### Citations")
                    seen = set()
                    cols = st.columns(min(4, len(cites)))
                    col_idx = 0
                    for fn, pg in cites:
                        key = (fn, pg)
                        if key in seen:
                            continue
                        seen.add(key)
                        with cols[col_idx % len(cols)]:
                            if st.button(f"{fn} p.{pg}", key=f"cite_{i}_{fn}_{pg}"):
                                snippet = st.session_state.citation_index.get(key) or "(No snippet available)"
                                st.session_state.current_citation = key
                                st.session_state.current_citation_snippet = snippet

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
