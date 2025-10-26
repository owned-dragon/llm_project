import json
import re
import tempfile
from typing import List, Optional

import streamlit as st
from streamlit.components.v1 import html
from pyvis.network import Network

from researchai.client import configure as configure_api, run_inference
from researchai.ingestion import read_uploaded_files_with_markers as pkg_read_with_markers
from visualizer import plot_from_gemini, parse_gemini_chart_json

# Shared basic stopwords
STOPWORDS = set(
    """
    the a an and or of in on for to from with without within between among into onto over under again
    is are was were be being been by as at that this these those which who whom whose what when where why how
    we you they he she it them his her their our your my mine yours ours theirs its if else then than not no
    using use used based study research paper method methods results discussion conclusion abstract
    """.split()
)


def _build_context_text(uploaded, history: List[dict], doc_summary: str, source: str) -> str:
    if source == "Uploaded docs" and uploaded:
        return pkg_read_with_markers(uploaded)
    if history:
        parts = []
        for turn in history[-8:]:
            parts.append(f"Q: {turn.get('query','')[:400]}")
            parts.append(f"A: {turn.get('answer','')[:800]}")
        return "\n".join(parts)
    return doc_summary or ""


def _render_concept_graph(keyword_filter: str):
    """Render the concept graph from session state."""
    tg = st.session_state.get("topic_graph") or {"nodes": [], "edges": []}
    if tg["nodes"]:
        # Filter
        allowed_nodes = {n["id"] for n in tg["nodes"]}
        if keyword_filter:
            kw = keyword_filter.lower()
            allowed_nodes = {n["id"] for n in tg["nodes"] if kw in n["label"].lower()}
        deg = {}
        for e in tg["edges"]:
            deg[e["source"]] = deg.get(e["source"], 0) + 1
            deg[e["target"]] = deg.get(e["target"], 0) + 1

        net = Network(height="600px", width="100%", directed=False, notebook=False)
        net.set_options(
            """
            {
              "nodes": { "font": { "size": 16 }, "shape": "dot", "scaling": { "min": 5, "max": 35 } },
              "edges": { "smooth": true, "color": { "color": "#888", "highlight": "#2b8a3e" }, "width": 1 },
              "physics": { "barnesHut": { "gravitationalConstant": -30000, "centralGravity": 0.2, "springLength": 120 } },
              "interaction": { "hover": true, "tooltipDelay": 100 }
            }
            """
        )
        for n in tg["nodes"]:
            if n["id"] in allowed_nodes:
                net.add_node(
                    n["id"], label=n["label"], value=max(1, n["weight"]),
                    title=f"{n['label']} (degree: {deg.get(n['id'], 0)})"
                )
        for e in tg["edges"]:
            if e["source"] in allowed_nodes and e["target"] in allowed_nodes:
                net.add_edge(
                    e["source"], e["target"], value=max(1, e["weight"]), title=f"weight: {e['weight']}"
                )
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as f:
                net.write_html(f.name, notebook=False)
                f.seek(0)
                html_content = f.read().decode("utf-8")
            html(html_content, height=640)
        except Exception as e:
            st.info(f"Could not render interactive graph: {e}")


def _parse_generic_json(text: str) -> dict:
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


def render_visualizations(uploaded, history: list, doc_summary: str, mode: str, model_name: str, top_p: float, top_k: int, max_tokens: int):
    st.markdown("## Auto Visualizations")
    st.caption("Default extracts only key items. You can optionally add a short description to guide a specific chart.")
    cols = st.columns([1, 1, 1, 1])
    with cols[0]:
        source = st.selectbox("Source", ["Uploaded docs", "Conversation"], index=0)
    with cols[1]:
        chart_type = st.selectbox(
            "Chart type",
            [
                "simple_keywords",
                "concept_graph",
                "bar",
                "line",
                "scatter",
                "pie",
                "heatmap",
                "box",
                "violin",
            ],
            index=0,
            help="AI extracts data from context. 'simple_keywords' gives a quick bar chart of 2-8 key terms.",
        )
    with cols[2]:
        user_hint = st.text_input(
            "Refine with prompt (optional)",
            placeholder="e.g., focus on quarterly profits; compare 2-3 top categories",
            help="If provided, AI will use this to guide extraction for the selected chart type",
        )
    with cols[3]:
        btn_generate = st.button("Generate Visualization", type="primary")
    
    keyword_filter = st.text_input("Keyword filter (for concept graph)", value="") if chart_type == "concept_graph" else ""

    context_text = _build_context_text(uploaded, history, doc_summary, source)

    if btn_generate:
        try:
            configure_api(None)
            if chart_type == "simple_keywords":
                instruction = (
                    "You are a keyword extraction agent. Identify 2-8 MOST IMPORTANT keywords or key phrases from the context (keypoints only). "
                    "Return STRICT JSON ONLY: {\"viz\":\"chart\", \"type\":\"bar\", "
                    "\"x\": [list of 2-8 keywords], \"y\": [relevance scores 1-100 for each keyword], "
                    "\"x_label\":\"Keywords\", \"y_label\":\"Relevance\", \"title\":\"Key Topics\"}. "
                    "Keywords should be short (1-3 words), human-readable. No prose or markdown."
                )
            elif chart_type == "concept_graph":
                instruction = (
                    "You are a visualization agent. Extract ONLY THE MOST IMPORTANT 5-12 key topics (nodes) and their relationships (edges) from the context. "
                    "Return STRICT JSON ONLY: {\"viz\":\"concept_graph\", \"nodes\":[{\"id\":str,\"label\":str,\"weight\":int}], "
                    "\"edges\":[{\"source\":str,\"target\":str,\"weight\":int,\"type\":\"rel\"}]}. "
                    "No markdown or commentary. IDs should be short, labels readable, weights 1-5."
                )
            else:
                instruction = (
                    f"You are a data extraction agent. Analyze the context and extract ONLY THE TOP 5-8 most important items suitable for a {chart_type} chart. "
                    "Return STRICT JSON ONLY: {\"viz\":\"chart\", \"type\": \"" + chart_type + "\", "
                    "\"x\": [list of x values], \"y\": [list of y values], "
                    "\"x_label\": \"Human-readable X-axis label\", \"y_label\": \"Human-readable Y-axis label\", "
                    "\"title\": \"Descriptive chart title\"}. "
                    "For multi-column charts, use \"columns\": {col_name: [values]}. "
                    "For heatmap, you can use \"z\": [[matrix]] or x/y/value. "
                    "Ensure x and y are of equal length. Extract real data from the context. No prose or markdown."
                )
            with st.spinner("Analyzing and creating a visualization..."):
                text = run_inference(
                    query=(
                        (user_hint.strip() if user_hint else "")
                        or f"Extract data from the context for a {chart_type} visualization"
                    ),
                    mode=mode,
                    url=None,
                    doc_text=context_text or None,
                    model_name=model_name,
                    temperature=0.2,
                    top_p=top_p,
                    top_k=top_k,
                    max_output_tokens=min(max_tokens, 2048),
                    system_instruction=instruction,
                )
            payload = _parse_generic_json(text)
            viz_kind = str(payload.get("viz", "")).lower()
            if viz_kind == "concept_graph":
                # Normalize and store to session
                nodes = []
                for n in (payload.get("nodes") or []):
                    try:
                        nid = str(n.get("id") or n.get("label") or "").strip()
                        if not nid:
                            continue
                        nodes.append({
                            "id": nid,
                            "label": str(n.get("label") or nid)[:80],
                            "weight": int(n.get("weight") or 1),
                        })
                    except Exception:
                        continue
                edges = []
                for e in (payload.get("edges") or []):
                    try:
                        s = str(e.get("source") or "").strip()
                        t = str(e.get("target") or "").strip()
                        if not s or not t:
                            continue
                        edges.append({
                            "source": s,
                            "target": t,
                            "weight": int(e.get("weight") or 1),
                            "type": str(e.get("type") or "rel"),
                        })
                    except Exception:
                        continue
                st.session_state.topic_graph = {"nodes": nodes, "edges": edges}
                st.session_state.chart_data = None
            else:
                # Chart payload -> ensure x/y are present
                if "x" not in payload or "y" not in payload:
                    if "columns" not in payload:
                        st.warning("AI did not return x/y data. Try again or check your context.")
                        return
                # Ensure labels
                if "x_label" not in payload:
                    payload["x_label"] = "X-Axis"
                if "y_label" not in payload:
                    payload["y_label"] = "Y-Axis"
                if "title" not in payload:
                    payload["title"] = f"{chart_type.capitalize()} Chart"
                st.session_state.chart_data = payload
                st.session_state.topic_graph = {"nodes": [], "edges": []}
            st.session_state.chart_explanation = ""
        except Exception as e:
            st.error(f"Failed to generate visualization: {e}")

    # Render whichever is available
    if st.session_state.get("topic_graph", {}).get("nodes"):
        _render_concept_graph(keyword_filter)
    elif st.session_state.get("chart_data"):
        try:
            fig = plot_from_gemini(st.session_state.chart_data)
            st.pyplot(fig, clear_figure=True)
        except Exception as e:
            st.error(f"Failed to render chart: {e}")

    # Explain button
    cols_e = st.columns([1])
    with cols_e[0]:
        btn_explain = st.button("📊 Explain this visualization", disabled=(not (st.session_state.get("chart_data") or st.session_state.get("topic_graph",{}).get("nodes"))))
    if btn_explain:
        try:
            configure_api(None)
            exp_instr = "Explain the visualization in 3-5 concise bullets: what it shows, key trends/outliers, and takeaways."
            doc = (
                json.dumps(st.session_state.chart_data)
                if st.session_state.get("chart_data")
                else json.dumps(st.session_state.get("topic_graph"))
            )
            with st.spinner("Explaining visualization..."):
                exp = run_inference(
                    query="Explain this visualization",
                    mode=mode,
                    url=None,
                    doc_text=doc,
                    model_name=model_name,
                    temperature=0.2,
                    top_p=top_p,
                    top_k=top_k,
                    max_output_tokens=600,
                    system_instruction=exp_instr,
                )
            st.session_state.chart_explanation = exp
        except Exception as e:
            st.error(f"Failed to explain visualization: {e}")

    if st.session_state.get("chart_explanation"):
        st.markdown("### Visualization Explanation")
        st.markdown(st.session_state.chart_explanation)
