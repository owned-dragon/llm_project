import json
import streamlit as st
from typing import List
from streamlit.components.v1 import html
from pyvis.network import Network

from researchai.client import configure as configure_api, run_inference
from researchai.ingestion import read_uploaded_files_with_markers as pkg_read_with_markers
from visualizer import plot_from_gemini
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Optional

try:
    import plotly.express as px
    import plotly.graph_objects as go
except Exception:
    px = None
    go = None
try:
    import folium
except Exception:
    folium = None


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


def _parse_json_object(text: str) -> dict:
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                pass
    return {}


def _render_kpi(tile: dict):
    metrics = tile.get("metrics") or []
    if not isinstance(metrics, list) or not metrics:
        st.info("No KPI metrics provided.")
        return
    cols = st.columns(min(4, max(1, len(metrics))))
    for i, m in enumerate(metrics):
        with cols[i % len(cols)]:
            label = str(m.get("label") or "Metric")
            value = m.get("value")
            delta = m.get("delta")
            
            # Format value if it's a number and has a format hint
            format_type = m.get("format", "")
            if isinstance(value, (int, float)):
                if format_type == "currency" or format_type == "dollar":
                    value = f"${value:,.2f}"
                elif format_type == "percentage" or format_type == "percent":
                    value = f"{value:.1f}%"
                elif format_type == "number":
                    value = f"{value:,.0f}"
                elif isinstance(value, float):
                    value = f"{value:,.2f}"
                else:
                    value = f"{value:,}"
            
            # Format delta if it's a number
            if delta and isinstance(delta, (int, float)):
                delta = f"{delta:+.1f}%" if abs(delta) < 100 else f"{delta:+,.0f}"
            
            try:
                st.metric(label, value, delta)
            except Exception:
                delta_str = f" ({delta})" if delta else ""
                st.write(f"{label}: {value}{delta_str}")


def _render_trend(tile: dict):
    x = tile.get("x") or []
    y = tile.get("y") or []
    title = tile.get("title") or "Trend"
    x_label = tile.get("x_label") or "Time"
    y_label = tile.get("y_label") or "Value"
    # Normalize x to hashable/primitives
    def _norm_x(val):
        if isinstance(val, dict):
            for k in ("date","time","timestamp","label","x","name"):
                if k in val:
                    return str(val[k])
            return json.dumps(val, ensure_ascii=False)[:50]
        return val
    x = [ _norm_x(v) for v in (x if isinstance(x, list) else [x]) ]
    # Coerce y to numeric
    y = pd.to_numeric(pd.Series(y if isinstance(y, list) else [y]), errors="coerce").tolist()
    # Trim to equal length and drop NaNs
    n = min(len(x), len(y))
    x = x[:n]; y = y[:n]
    xy = [(xi, yi) for xi, yi in zip(x, y) if pd.notna(yi)]
    if not xy:
        st.info("No trend data to plot."); return
    x, y = zip(*xy)
    if px:
        fig = px.line(x=list(x), y=list(y), labels={"x": x_label, "y": y_label}, title=title)
        st.plotly_chart(fig, use_container_width=True)
        return
    fig, ax = plt.subplots(figsize=(8,4))
    sns.lineplot(x=list(range(len(y))) if len(set(range(len(y))))!=len(x) else list(x), y=list(y), marker='o', ax=ax)
    ax.set_title(title); ax.set_xlabel(x_label); ax.set_ylabel(y_label)
    ax.grid(True, linestyle='--', alpha=0.4)
    st.pyplot(fig, clear_figure=True)


def _render_category(tile: dict):
    x = tile.get("x") or []
    y = tile.get("y") or []
    title = tile.get("title") or "Category Comparison"
    x_label = tile.get("x_label") or "Category"
    y_label = tile.get("y_label") or "Value"
    # Normalize x labels
    def _norm_cat(val):
        if isinstance(val, dict):
            for k in ("label","name","category","x"):
                if k in val:
                    return str(val[k])
            return json.dumps(val, ensure_ascii=False)[:50]
        return val
    x = [ _norm_cat(v) for v in (x if isinstance(x, list) else [x]) ]
    y = pd.to_numeric(pd.Series(y if isinstance(y, list) else [y]), errors="coerce").tolist()
    n = min(len(x), len(y))
    x = x[:n]; y = y[:n]
    xy = [(xi, yi) for xi, yi in zip(x, y) if pd.notna(yi)]
    if not xy:
        st.info("No category data to plot."); return
    x, y = zip(*xy)
    if px:
        fig = px.bar(x=list(x), y=list(y), labels={"x": x_label, "y": y_label}, title=title)
        st.plotly_chart(fig, use_container_width=True)
        return
    fig, ax = plt.subplots(figsize=(8,5))
    sns.barplot(x=list(x), y=list(y), ax=ax)
    ax.set_title(title); ax.set_xlabel(x_label); ax.set_ylabel(y_label)
    for i, v in enumerate(y):
        try:
            # Format the value for display
            if isinstance(v, float):
                display_val = f"{v:,.1f}" if v < 1000 else f"{v:,.0f}"
            else:
                display_val = f"{v:,}" if isinstance(v, int) else str(v)
            ax.text(i, v, display_val, ha='center', va='bottom', fontsize=9, fontweight='bold')
        except Exception: pass
    st.pyplot(fig, clear_figure=True)


def _render_correlation(tile: dict):
    # Prefer correlation matrix via 'columns' or 'matrix'
    cols = tile.get("columns")
    matrix = tile.get("matrix")
    title = tile.get("title") or "Correlation"
    if cols and isinstance(cols, dict):
        df = pd.DataFrame(cols)
        num = df.select_dtypes(include=["number", "float", "int"])
        if num.empty or num.shape[1] == 0:
            st.info("Not enough numeric data for correlation heatmap.")
            return
        corr = num.corr(numeric_only=True)
        if corr.empty or corr.shape[0] == 0:
            st.info("Correlation matrix is empty.")
            return
        fig, ax = plt.subplots(figsize=(6,5))
        sns.heatmap(corr, cmap="coolwarm", annot=True, fmt=".2f", ax=ax)
        ax.set_title(title)
        st.pyplot(fig, clear_figure=True)
        return
    if matrix and isinstance(matrix, list):
        if len(matrix) == 0 or all((not row) for row in matrix):
            st.info("Empty correlation matrix.")
            return
        df = pd.DataFrame(matrix)
        fig, ax = plt.subplots(figsize=(6,5))
        sns.heatmap(df, cmap="coolwarm", annot=True, fmt=".2f", ax=ax)
        ax.set_title(title)
        st.pyplot(fig, clear_figure=True)
        return
    # Fallback: scatter
    x = tile.get("x") or []
    y = tile.get("y") or []
    if px and len(x)==len(y) and len(x)>0:
        fig = px.scatter(x=x, y=y, title=title)
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(6,5))
        sns.scatterplot(x=x, y=y, ax=ax)
        ax.set_title(title)
        st.pyplot(fig, clear_figure=True)


def _render_distribution(tile: dict):
    title = tile.get("title") or "Distribution"
    x = tile.get("x"); y = tile.get("y")
    cols = tile.get("columns")
    fig, ax = plt.subplots(figsize=(8,4))
    if cols and isinstance(cols, dict):
        df = pd.DataFrame(cols)
        sns.histplot(data=df, ax=ax)
    elif y and isinstance(y, list) and (not x or len(x)!=len(y)):
        sns.histplot(y, kde=True, ax=ax)
    elif x and y and len(x)==len(y):
        sns.boxplot(x=x, y=y, ax=ax)
    else:
        st.info("No distribution data provided."); return
    ax.set_title(title)
    st.pyplot(fig, clear_figure=True)


def _render_geo(tile: dict):
    title = tile.get("title") or "Geo"
    # Expect either columns with 'iso_code' or 'location' + 'value'
    cols = tile.get("columns")
    if px and cols and isinstance(cols, dict):
        df = pd.DataFrame(cols)
        if "iso_code" in df.columns and "value" in df.columns:
            fig = px.choropleth(df, locations="iso_code", color="value", hover_name=df.get("location"), title=title)
            st.plotly_chart(fig, use_container_width=True)
            return
        if "location" in df.columns and "value" in df.columns:
            fig = px.choropleth(df, locations="location", locationmode="country names", color="value", title=title)
            st.plotly_chart(fig, use_container_width=True)
            return
    if folium and cols and isinstance(cols, dict) and "lat" in cols and "lon" in cols and "value" in cols:
        df = pd.DataFrame(cols)
        m = folium.Map(location=[df["lat"].mean(), df["lon"].mean()], zoom_start=2)
        for _, r in df.iterrows():
            folium.CircleMarker(location=[r["lat"], r["lon"]], radius=5, popup=str(r["value"])).add_to(m)
        from streamlit_folium import st_folium
        st_folium(m, width=None)
        return
    st.info("No geo data provided.")


def _render_concept_graph_tile(tile: dict):
    nodes = tile.get("nodes") or []
    edges = tile.get("edges") or []
    if not nodes:
        st.info("No nodes to render for concept graph tile.")
        return
    # Degree map
    deg = {}
    for e in edges:
        s = e.get("source"); t = e.get("target")
        if not s or not t:
            continue
        deg[s] = deg.get(s, 0) + 1
        deg[t] = deg.get(t, 0) + 1
    net = Network(height="520px", width="100%", directed=False, notebook=False)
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
    for n in nodes:
        nid = str(n.get("id") or n.get("label") or "").strip()
        if not nid:
            continue
        label = str(n.get("label") or nid)[:80]
        val = int(n.get("weight") or 1)
        net.add_node(nid, label=label, value=max(1, val), title=f"{label} (degree: {deg.get(nid,0)})")
    for e in edges:
        s = str(e.get("source") or "").strip()
        t = str(e.get("target") or "").strip()
        if not s or not t:
            continue
        w = int(e.get("weight") or 1)
        net.add_edge(s, t, value=max(1, w), title=f"weight: {w}")
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(delete=False, suffix=".html") as f:
        net.write_html(f.name, notebook=False)
        f.seek(0)
        html_content = f.read().decode("utf-8")
    html(html_content, height=560)


def render_dashboards(uploaded, history: list, doc_summary: str, mode: str, model_name: str, top_p: float, top_k: int, max_tokens: int):
    st.markdown("## AI Dashboards")
    st.caption("AI generates a compact dashboard (2–4 tiles) with key insights from your papers.")
    cols = st.columns([1, 2, 1])
    with cols[0]:
        source = st.selectbox("Source", ["Uploaded docs", "Conversation"], index=0)
    with cols[1]:
        user_hint = st.text_input(
            "Describe focus (optional)",
            placeholder="e.g., top methodologies vs results; timeline of key years; 3 strongest contributions",
        )
    with cols[2]:
        gen_label = "Generating..." if st.session_state.get("dashboard_loading") else "Generate Dashboard"
        btn = st.button(gen_label, type="primary", disabled=st.session_state.get("dashboard_loading", False))

    context_text = _build_context_text(uploaded, history, doc_summary, source)

    if btn:
        try:
            st.session_state.dashboard_loading = True
            progress = st.progress(0)
            progress.progress(5)
            configure_api(None)
            progress.progress(15)
            instruction = (
                "You are a dashboard designer for research papers. Create a dashboard JSON with EXACTLY these six tiles: "
                "KPI, Trend, Category, Correlation, Distribution, Geo. Return STRICT JSON ONLY as an object with keys: "
                "{\"kpi\":{metrics:[{label:str,value:number,delta?:number,format?:str}]}, "
                " \"trend\":{x:[], y:[], x_label:str, y_label:str, title:str}, "
                " \"category\":{x:[], y:[], x_label:str, y_label:str, title:str}, "
                " \"correlation\":{columns?:{col:[...]}, matrix?:[[...]], title:str}, "
                " \"distribution\":{columns?:{col:[...]}, x?:[], y?:[], title:str}, "
                " \"geo\":{columns?:{iso_code?:[], location?:[], value?:[], lat?:[], lon?:[]}, title:str} }. "
                "CRITICAL REQUIREMENTS: "
                "1. KPI metrics MUST have REAL numeric values (not placeholders). Use actual numbers from the data. "
                "2. For KPI format field, use: 'currency' for dollars, 'percentage' for %, 'number' for counts. "
                "3. Delta should be a numeric change value (positive or negative). "
                "4. All labels must be clear and human-readable (e.g., 'Total Revenue', 'Success Rate', 'Publications'). "
                "5. For arrays, include 2-8 top items with real data points. "
                "6. Ensure all text and numbers are visible and meaningful. No prose or markdown."
            )
            q = (user_hint.strip() if user_hint else "Generate a compact dashboard from the context")
            with st.spinner("Designing dashboard..."):
                text = run_inference(
                    query=q,
                    mode=mode,
                    url=None,
                    doc_text=context_text or None,
                    model_name=model_name,
                    temperature=0.2,
                    top_p=top_p,
                    top_k=top_k,
                    max_output_tokens=min(max_tokens, 4096),
                    system_instruction=instruction,
                )
            progress.progress(60)
            doc = _parse_json_object(text)
            # Normalize into a fixed order tile list
            expected_keys = ["kpi","trend","category","correlation","distribution","geo"]
            tiles = []
            for k in expected_keys:
                if isinstance(doc.get(k), dict):
                    t = doc[k].copy()
                    t["kind"] = k
                    tiles.append(t)
            if not tiles:
                st.warning("Could not parse a dashboard. Please try again.")
            else:
                st.session_state.dashboard_tiles = tiles
                st.session_state.dashboard_explanation = ""
            progress.progress(85)
        except Exception as e:
            st.error(f"Dashboard generation failed: {e}")
        finally:
            progress.progress(100)
            st.session_state.dashboard_loading = False

    tiles = st.session_state.get("dashboard_tiles") or []
    if tiles:
        # Render in a 2-column grid
        for i in range(0, len(tiles), 2):
            row = tiles[i:i+2]
            cols_r = st.columns(len(row))
            for j, tile in enumerate(row):
                with cols_r[j]:
                    kind = str(tile.get("kind") or "chart").lower()
                    title = tile.get("title") or kind.title()
                    st.markdown(f"#### {title}")
                    if kind == "kpi":
                        _render_kpi(tile)
                    elif kind == "trend":
                        _render_trend(tile)
                    elif kind == "category":
                        _render_category(tile)
                    elif kind == "correlation":
                        _render_correlation(tile)
                    elif kind == "distribution":
                        _render_distribution(tile)
                    elif kind == "geo":
                        _render_geo(tile)
                    else:
                        st.write("Unknown tile type.")
                st.caption(" ")

        if st.button("📊 Explain this dashboard"):
            try:
                configure_api(None)
                with st.spinner("Summarizing dashboard insights..."):
                    exp = run_inference(
                        query="Explain this dashboard",
                        mode=mode,
                        url=None,
                        doc_text=json.dumps({"dashboard": tiles}),
                        model_name=model_name,
                        temperature=0.2,
                        top_p=top_p,
                        top_k=top_k,
                        max_output_tokens=800,
                        system_instruction=(
                            "Explain the dashboard in 4-6 bullets: what each tile shows, key trends, relationships, and takeaways."
                        ),
                    )
                st.session_state.dashboard_explanation = exp
            except Exception as e:
                st.error(f"Failed to explain dashboard: {e}")

        if st.session_state.get("dashboard_explanation"):
            st.markdown("### Dashboard Explanation")
            st.markdown(st.session_state.dashboard_explanation)
