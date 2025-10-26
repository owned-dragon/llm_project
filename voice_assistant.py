from __future__ import annotations
from typing import List, Tuple, Optional
import re

import streamlit as st

# Lightweight embedding stack: sentence-transformers + faiss
try:
    from sentence_transformers import SentenceTransformer
    import faiss  # type: ignore
except Exception:
    SentenceTransformer = None  # type: ignore
    faiss = None  # type: ignore


def _chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks: List[str] = []
    i = 0
    while i < len(text):
        end = min(len(text), i + chunk_size)
        chunk = text[i:end]
        chunks.append(chunk)
        if end == len(text):
            break
        i = end - overlap
        if i < 0:
            i = 0
    return chunks


def load_documents(doc_text: str, model_name: str = "all-MiniLM-L6-v2") -> Tuple[int, int]:
    """Parse and embed text into a FAISS index stored in session_state.
    Returns: (num_chunks, dim)
    """
    if SentenceTransformer is None or faiss is None:
        st.info("Embeddings not available. Please install sentence-transformers and faiss-cpu.")
        return (0, 0)

    chunks = _chunk_text(doc_text or "")
    if not chunks:
        return (0, 0)

    model = getattr(st.session_state, "_embed_model", None)
    if model is None or getattr(st.session_state, "_embed_model_name", "") != model_name:
        model = SentenceTransformer(model_name)
        st.session_state._embed_model = model
        st.session_state._embed_model_name = model_name

    emb = model.encode(chunks, normalize_embeddings=True)
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb.astype("float32"))

    st.session_state.voice_chunks = chunks
    st.session_state.voice_index = index
    return (len(chunks), dim)


def analyze_context(query: str, top_k: int = 5) -> str:
    """Retrieve top-k chunks relevant to query from FAISS; concatenates them."""
    if not query.strip():
        return ""
    index = st.session_state.get("voice_index")
    chunks = st.session_state.get("voice_chunks") or []
    model: Optional[SentenceTransformer] = getattr(st.session_state, "_embed_model", None)
    if index is None or model is None or not chunks:
        # Fallback to cached doc text
        return st.session_state.get("cached_doc_text") or ""
    q = model.encode([query], normalize_embeddings=True).astype("float32")
    D, I = index.search(q, top_k)
    idxs = [int(i) for i in I[0] if 0 <= int(i) < len(chunks)]
    ctx = "\n\n".join(chunks[i] for i in idxs)
    return ctx


def start_voice_session() -> bool:
    """Placeholder hook for starting a voice session; UI handled in Streamlit.
    Returns True if session is active in session_state."""
    return bool(st.session_state.get("voice_chat_active"))
