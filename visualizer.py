import json
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _to_dataframe(data: Dict[str, Any]) -> pd.DataFrame:
    """
    Convert an LLM JSON-like dict into a DataFrame suited for plotting.
    Expected keys for most charts: type, x, y, optional series, title, x_label, y_label.
    Special handling for:
      - pie: expects labels (x) and values (y)
      - heatmap: supports either a 2D matrix under key 'z' or long-form with x,y,value
    """
    # If the model returns strings, try to coerce numeric when sensible
    def _coerce(vals: List[Any]) -> List[Any]:
        out = []
        for v in vals:
            try:
                if isinstance(v, (int, float)):
                    out.append(v)
                else:
                    vv = float(str(v))
                    out.append(vv)
            except Exception:
                out.append(v)
        return out

    chart = str(data.get("type", "bar")).lower()

    # If a 'columns' dict is provided, use it directly (multi-column support)
    if isinstance(data.get("columns"), dict):
        try:
            return pd.DataFrame(data["columns"])
        except Exception:
            pass

    # Heatmap matrix-style
    if chart == "heatmap" and isinstance(data.get("z"), list):
        z = data.get("z")
        x = data.get("x") or list(range(len(z[0]) if z and isinstance(z[0], list) else 0))
        y = data.get("y") or list(range(len(z)))
        # Build DataFrame in long form for flexibility
        records = []
        for i, row in enumerate(z):
            for j, v in enumerate(row):
                records.append({"x": x[j] if j < len(x) else j, "y": y[i] if i < len(y) else i, "value": v})
        return pd.DataFrame.from_records(records)

    # Long form: require x and y
    x = data.get("x", [])
    y = data.get("y", [])
    if not isinstance(x, list) or not isinstance(y, list) or len(x) != len(y):
        raise ValueError("Invalid or mismatched x/y arrays for plotting")

    # Coerce y to numeric if possible
    y = _coerce(y)

    df = pd.DataFrame({"x": x, "y": y})

    # Optional 'value' for heatmap (long form)
    if "value" in data and isinstance(data.get("value"), list) and len(data["value"]) == len(x):
        df["value"] = data["value"]

    # Optional 'hue' / series
    if "series" in data and isinstance(data.get("series"), list) and len(data["series"]) == len(x):
        df["series"] = data["series"]

    return df


def plot_from_gemini(data: Dict[str, Any]) -> plt.Figure:
    """
    Render a matplotlib/seaborn chart from LLM-structured data.
    Supports chart types: bar, line, scatter, pie, heatmap.
    Returns the matplotlib Figure for embedding in Streamlit.
    """
    chart = str(data.get("type", "bar")).lower()
    title = data.get("title", "AI-Generated Visualization")
    x_label = data.get("x_label", "X-Axis")
    y_label = data.get("y_label", "Y-Axis")

    # Prepare DataFrame
    df = _to_dataframe(data)

    # Set style
    sns.set_theme(style="whitegrid")

    if chart == "pie":
        # Expect df with columns x (labels) and y (values)
        labels = df["x"].astype(str).tolist()
        values = pd.to_numeric(df["y"], errors="coerce").fillna(0).tolist()
        fig, ax = plt.subplots(figsize=(8, 6))
        wedges, texts, autotexts = ax.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=140,
            wedgeprops={"linewidth": 1, "edgecolor": "white"},
            textprops={"color": "#222"},
        )
        ax.set_title(title)
        ax.axis("equal")
        return fig

    if chart == "heatmap":
        fig, ax = plt.subplots(figsize=(8, 6))
        if "value" in df.columns:
            # Long-form heatmap: pivot
            pivot = df.pivot_table(index="y", columns="x", values="value", aggfunc="mean")
            sns.heatmap(pivot, cmap="coolwarm", annot=True, fmt=".2f", ax=ax)
        else:
            # Already long-form from z matrix
            pivot = df.pivot_table(index="y", columns="x", values="value", aggfunc="mean")
            sns.heatmap(pivot, cmap="coolwarm", annot=False, ax=ax)
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        return fig

    # Specialized: box and violin plots (distribution)
    if chart in {"box", "violin"}:
        fig, ax = plt.subplots(figsize=(9, 6))
        if "x" in df.columns and "y" in df.columns:
            if chart == "box":
                sns.boxplot(data=df, x="x", y="y", ax=ax)
            else:
                sns.violinplot(data=df, x="x", y="y", ax=ax, inner="quartile")
        else:
            # If multiple columns provided, melt into long format
            melted = df.melt(var_name="variable", value_name="value")
            if chart == "box":
                sns.boxplot(data=melted, x="variable", y="value", ax=ax)
            else:
                sns.violinplot(data=melted, x="variable", y="value", ax=ax, inner="quartile")
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        return fig

    # Specialized: pairplot (seaborn) over multiple numeric columns
    if chart == "pairplot":
        # Use entire df; if only x/y present, still works but minimal
        g = sns.pairplot(df.select_dtypes(include=["number", "float", "int"]).copy())
        g.fig.suptitle(title, y=1.02)
        return g.fig

    # Specialized: scatter_matrix (pandas)
    if chart == "scatter_matrix":
        from pandas.plotting import scatter_matrix
        num_df = df.select_dtypes(include=["number", "float", "int"]).copy()
        if num_df.empty and set(["x","y"]).issubset(df.columns):
            # Try coercing x/y to numeric
            num_df = pd.DataFrame({
                "x": pd.to_numeric(df["x"], errors="coerce"),
                "y": pd.to_numeric(df["y"], errors="coerce"),
            })
        axes = scatter_matrix(num_df, figsize=(8, 6), diagonal='kde')
        fig = axes[0,0].figure
        fig.suptitle(title)
        return fig

    # Default: standard xy charts
    fig, ax = plt.subplots(figsize=(9, 6))

    if chart == "bar":
        if "series" in df.columns:
            sns.barplot(data=df, x="x", y="y", hue="series", ax=ax, palette="mako")
        else:
            sns.barplot(data=df, x="x", y="y", ax=ax, palette="mako")
        for i, v in enumerate(df["y" ]):
            try:
                ax.text(i, v, f"{v}", ha="center", va="bottom", fontsize=9)
            except Exception:
                pass

    elif chart == "line":
        if "series" in df.columns:
            sns.lineplot(data=df, x="x", y="y", hue="series", marker="o", ax=ax)
        else:
            sns.lineplot(data=df, x="x", y="y", marker="o", ax=ax)

    elif chart == "scatter":
        if "series" in df.columns:
            sns.scatterplot(data=df, x="x", y="y", hue="series", ax=ax)
        else:
            sns.scatterplot(data=df, x="x", y="y", ax=ax)

    else:
        # Fallback: bar
        sns.barplot(data=df, x="x", y="y", ax=ax, palette="mako")

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig


def parse_gemini_chart_json(text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from LLM text output."""
    try:
        return json.loads(text)
    except Exception:
        # Try to find the first JSON object
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                pass
        raise ValueError("Could not parse chart JSON from model output")
