import json
from typing import List, Dict, Any

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

from researchai.client import configure as configure_api, run_inference
from researchai.ingestion import read_uploaded_files_with_markers as pkg_read_with_markers


def _read_each_file(uploaded_files) -> List[dict]:
    texts = []
    for f in (uploaded_files or []):
        try:
            # Read each file individually with markers for filename
            single = pkg_read_with_markers([f])
            texts.append({"name": f.name, "text": single or ""})
        except Exception:
            texts.append({"name": f.name, "text": ""})
    return texts


def _parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{"); end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end+1])
            except Exception:
                pass
    return {}


def extract_domain_insights(per_file: List[dict], *, mode: str, model_name: str, top_p: float, top_k: int, max_tokens: int) -> List[Dict[str, Any]]:
    """Ask the LLM to extract domain label, top topics, entities, and sentiment per document."""
    try:
        configure_api(None)
    except Exception:
        pass
    instruction = (
        "For EACH document, extract: domain (one of finance/health/education/tech/science or similar), "
        "topics (5-12 key topics as short phrases), entities (5-15 named entities), and sentiment scores as {pos,neu,neg} in 0-1. "
        "Return STRICT JSON ONLY as {insights:[{name, domain, topics:[...], entities:[...], sentiment:{pos,neu,neg}}]}."
    )
    # Build concise context preserving boundaries
    context = "\n\n".join([f"=== {x['name']} ===\n" + (x["text"][:6000] or "") for x in per_file])
    text = run_inference(
        query="Extract domain insights for each file",
        mode=mode,
        url=None,
        doc_text=context,
        model_name=model_name,
        temperature=0.2,
        top_p=top_p,
        top_k=top_k,
        max_output_tokens=min(max_tokens, 3072),
        system_instruction=instruction,
    )
    data = _parse_json(text)
    return data.get("insights") or []


def compare_domains(insights: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute topic frequencies per domain, average sentiment per domain, and domain-topic overlaps."""
    # Aggregate per domain
    domain_topics: Dict[str, list] = {}
    domain_sent: Dict[str, list] = {}
    for item in insights:
        d = str(item.get("domain") or "unknown").strip() or "unknown"
        topics = [t.strip() for t in (item.get("topics") or []) if isinstance(t, str) and t.strip()]
        sent = item.get("sentiment") or {}
        domain_topics.setdefault(d, []).extend(topics)
        domain_sent.setdefault(d, []).append({
            "pos": float(sent.get("pos", 0.0) or 0.0),
            "neu": float(sent.get("neu", 0.0) or 0.0),
            "neg": float(sent.get("neg", 0.0) or 0.0),
        })

    # Topic frequency per domain
    topic_freq: Dict[str, Dict[str, int]] = {}
    for d, lst in domain_topics.items():
        freq: Dict[str, int] = {}
        for t in lst:
            freq[t] = freq.get(t, 0) + 1
        # keep top 8
        topic_freq[d] = dict(sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:8])

    # Average sentiment per domain
    sentiment_avg: Dict[str, Dict[str, float]] = {}
    for d, items in domain_sent.items():
        if not items:
            sentiment_avg[d] = {"pos": 0.0, "neu": 0.0, "neg": 0.0}
            continue
        pos = sum(x["pos"] for x in items)/len(items)
        neu = sum(x["neu"] for x in items)/len(items)
        neg = sum(x["neg"] for x in items)/len(items)
        sentiment_avg[d] = {"pos": pos, "neu": neu, "neg": neg}

    # Overlap (Jaccard) between domains using topic sets
    domains = list(domain_topics.keys())
    sets = {d: set(domain_topics.get(d, [])) for d in domains}
    overlap = pd.DataFrame(0.0, index=domains, columns=domains)
    for i in domains:
        for j in domains:
            a = sets.get(i, set()); b = sets.get(j, set())
            union = len(a.union(b)) or 1
            inter = len(a.intersection(b))
            overlap.loc[i, j] = inter/union

    return {
        "topic_freq": topic_freq,
        "sentiment_avg": sentiment_avg,
        "overlap": overlap,
        "domains": domains,
    }


def visualize_cross_domain(findings: Dict[str, Any], selected_domains: List[str]):
    if not findings:
        return
    domains = findings.get("domains") or []
    if not selected_domains:
        selected_domains = domains

    # Topic frequency bars
    st.markdown("### Topic Frequency by Domain")
    rows = []
    tf = findings.get("topic_freq") or {}
    for d in selected_domains:
        for t, c in (tf.get(d) or {}).items():
            rows.append({"domain": d, "topic": t, "count": c})
    if rows:
        df = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(10, max(3, 0.35 * len(df["topic"].unique()))))
        sns.barplot(data=df, x="count", y="topic", hue="domain", ax=ax, orient="h")
        ax.set_xlabel("Count"); ax.set_ylabel("Topic"); ax.set_title("Top Topics")
        ax.grid(True, linestyle='--', alpha=0.3)
        st.pyplot(fig, clear_figure=True)
    else:
        st.info("No topics found to plot.")

    # Sentiment heatmap
    st.markdown("### Sentiment by Domain")
    sa = findings.get("sentiment_avg") or {}
    if sa:
        sdf = pd.DataFrame.from_dict(sa, orient="index").loc[selected_domains]
        fig, ax = plt.subplots(figsize=(6, max(2.5, 0.4*len(selected_domains))))
        sns.heatmap(sdf, cmap="RdYlGn", annot=True, fmt=".2f", vmin=0, vmax=1, ax=ax)
        ax.set_title("Avg Sentiment (0-1)")
        st.pyplot(fig, clear_figure=True)
    else:
        st.info("No sentiment data available.")

    # Domain overlap heatmap
    st.markdown("### Domain Topic Overlap")
    ov: pd.DataFrame = findings.get("overlap")
    if isinstance(ov, pd.DataFrame) and not ov.empty:
        # subset to selected domains if any
        ov2 = ov.loc[selected_domains, selected_domains]
        fig, ax = plt.subplots(figsize=(6, max(2.5, 0.35*len(selected_domains))))
        sns.heatmap(ov2, cmap="Blues", annot=True, fmt=".2f", vmin=0, vmax=1, ax=ax)
        ax.set_title("Jaccard Overlap of Topics")
        st.pyplot(fig, clear_figure=True)
    else:
        st.info("No overlap data available.")


def render_cross_domain(uploaded, mode: str, model_name: str, top_p: float, top_k: int, max_tokens: int):
    st.markdown("## Cross-Domain Analysis")
    st.caption("Upload 2+ files from different domains (finance, health, education, etc.). Extract topics/entities/sentiment, compare, and summarize.")

    if not (uploaded and len(uploaded) >= 2):
        st.info("Please upload at least two PDF/TXT files to run cross-domain analysis.")
        return

    per_file = _read_each_file(uploaded)

    cols = st.columns([1, 1, 1])
    with cols[0]:
        btn_extract = st.button("Extract Insights", type="primary")
    with cols[1]:
        btn_compare = st.button("Compare & Visualize", disabled=(st.session_state.get("cda_insights") is None))
    with cols[2]:
        btn_summary = st.button("🧠 Unified Summary", disabled=(st.session_state.get("cda_insights") is None))

    # Domain filter
    current_domains = sorted({str(i.get("domain","unknown")) for i in (st.session_state.get("cda_insights") or []) if i})
    selected_domains = st.multiselect("Filter domains", options=current_domains, default=current_domains)

    if btn_extract:
        try:
            st.session_state.cda_insights = None
            st.session_state.cda_findings = None
            progress = st.progress(0)
            progress.progress(5)
            insights = extract_domain_insights(per_file, mode=mode, model_name=model_name, top_p=top_p, top_k=top_k, max_tokens=max_tokens)
            progress.progress(70)
            st.session_state.cda_insights = insights
            st.success("Insights extracted.")
            progress.progress(100)
        except Exception as e:
            st.error(f"Extraction failed: {e}")

    if btn_compare:
        try:
            if not st.session_state.get("cda_insights"):
                st.warning("Extract insights first.")
            else:
                findings = compare_domains(st.session_state.cda_insights)
                st.session_state.cda_findings = findings
        except Exception as e:
            st.error(f"Comparison failed: {e}")

    # Visualize if findings already computed
    if st.session_state.get("cda_findings"):
        visualize_cross_domain(st.session_state.cda_findings, selected_domains)

    if btn_summary and st.session_state.get("cda_insights"):
        try:
            configure_api(None)
            with st.spinner("Generating unified cross-domain summary..."):
                exp = run_inference(
                    query="Summarize cross-domain insights",
                    mode=mode,
                    url=None,
                    doc_text=json.dumps({"insights": st.session_state.cda_insights}),
                    model_name=model_name,
                    temperature=0.2,
                    top_p=top_p,
                    top_k=top_k,
                    max_output_tokens=min(max_tokens, 1024),
                    system_instruction=(
                        "Write a unified summary highlighting overlaps, contrasts, correlations, and unique strengths across domains. "
                        "Keep it concise (150-220 words)."
                    ),
                )
            st.markdown("### Unified Cross-Domain Summary")
            st.markdown(exp)
        except Exception as e:
            st.error(f"Failed to summarize: {e}")
