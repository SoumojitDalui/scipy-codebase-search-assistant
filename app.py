from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


st.set_page_config(
    page_title="Codebase Search Assistant",
    page_icon="🔎",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero-shell {
        position: relative;
    }
    .hero-help-toggle {
        position: absolute;
        opacity: 0;
        pointer-events: none;
    }
    .hero-title {
        color: #f7f8fb;
        font-size: 3rem;
        font-weight: 700;
        line-height: 1.05;
        margin: 0;
    }
    .hero-title-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }
    .hero-help-button {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-height: 2.5rem;
        padding: 0.32rem 0.95rem;
        border-radius: 8px;
        border: 1px solid rgba(250, 250, 250, 0.18);
        background: rgba(32, 35, 44, 0.92);
        color: #f7f8fb;
        font-size: 0.95rem;
        font-weight: 600;
        cursor: pointer;
        user-select: none;
        white-space: nowrap;
    }
    .hero-help-button:hover {
        background: rgba(40, 44, 54, 0.96);
    }
    .hero-subtitle {
        color: #b5becd;
        font-size: 1.02rem;
        max-width: 62rem;
        margin-top: 0;
        margin-bottom: 1.35rem;
    }
    .stat-card {
        background: linear-gradient(180deg, rgba(33, 37, 46, 0.96), rgba(24, 26, 34, 0.96));
        border: 1px solid rgba(103, 122, 155, 0.22);
        border-radius: 18px;
        padding: 12px 16px;
        min-height: 0;
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.03);
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        gap: 6px;
    }
    .stat-label {
        color: #91a0b6;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 0;
        line-height: 1.1;
    }
    .stat-value {
        color: #f7f8fb;
        font-size: 1.55rem;
        font-weight: 700;
        line-height: 1.05;
        margin: 0;
    }
    .stat-subvalue {
        color: #8ab8ff;
        font-size: 0.84rem;
        margin: 0;
        line-height: 1.2;
    }
    .result-card {
        background: rgba(38, 39, 48, 0.78);
        border-left: 4px solid #4da3ff;
        border-radius: 14px;
        padding: 16px 18px;
        margin: 0 0 12px 0;
    }
    .result-card-title {
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 6px;
    }
    .result-card-meta {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #8ab8ff;
        margin-bottom: 10px;
    }
    .result-card-body {
        color: #e7eaf0;
        line-height: 1.55;
        font-size: 0.98rem;
    }
    .result-divider {
        width: 1px;
        min-height: 100%;
        background: rgba(103, 122, 155, 0.3);
        margin: 0 auto;
    }
    .field-label-wrap {
        margin: 0 0 0.25rem 0;
    }
    .help-button-wrap {
        min-height: 3.15rem;
        display: flex;
        align-items: center;
    }
    .field-label {
        color: rgb(250, 250, 250);
        font-size: 0.875rem;
        font-weight: 600;
        line-height: 1.4;
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
        margin: 0;
    }
    .field-help {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 1rem;
        height: 1rem;
        border-radius: 999px;
        border: 1px solid rgba(148, 163, 184, 0.55);
        color: rgb(250, 250, 250);
        font-size: 0.72rem;
        line-height: 1;
        cursor: help;
        opacity: 0.85;
    }
    .detail-label {
        color: #91a0b6;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 0 0 0.35rem 0;
        line-height: 1.1;
    }
    .detail-score-value {
        color: #f7f8fb;
        font-size: 3.75rem;
        font-weight: 700;
        height: 54.4px;
        line-height: 54.4px;
        margin-top: 0.2rem;
    }
    .detail-score-value-compact {
        display: none;
    }
    @media (max-width: 1179px) {
        .detail-score-value {
            font-weight: 400;
        }
        .detail-score-value-full {
            display: none;
        }
        .detail-score-value-compact {
            display: block;
        }
    }
    @media (max-width: 767px) {
        .detail-score-value {
            margin-bottom: 0.5rem;
        }
    }
    .help-section {
        margin: 0 0 0.8rem 0;
    }
    .help-section:last-child {
        margin-bottom: 0;
    }
    .help-section-title {
        color: #f7f8fb;
        font-size: 1rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .help-section-list {
        margin: 0;
        padding-left: 1.1rem;
        color: #dbe2ee;
    }
    .help-section-list li {
        margin: 0 0 0.35rem 0;
        line-height: 1.4;
    }
    .st-key-mode_simple_button_desktop button,
    .st-key-mode_advanced_button_desktop button,
    .st-key-mode_simple_button_mobile button,
    .st-key-mode_advanced_button_mobile button {
        min-height: 40px;
        padding: 0.32rem 0.7rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .st-key-mode_button_row,
    .st-key-mode_button_row_mobile {
        flex-wrap: nowrap !important;
        align-items: stretch;
    }
    .st-key-mode_button_simple,
    .st-key-mode_button_advanced,
    .st-key-mode_button_simple_mobile,
    .st-key-mode_button_advanced_mobile {
        flex: 1 1 0 !important;
        min-width: 0 !important;
    }
    .st-key-mode_simple_button_desktop button,
    .st-key-mode_simple_button_mobile button {
        border-top-right-radius: 0 !important;
        border-bottom-right-radius: 0 !important;
    }
    .st-key-mode_advanced_button_desktop button,
    .st-key-mode_advanced_button_mobile button {
        border-top-left-radius: 0 !important;
        border-bottom-left-radius: 0 !important;
    }
    .hero-help-modal-shell {
        position: fixed;
        inset: 0;
        display: none;
        align-items: center;
        justify-content: center;
        z-index: 999;
    }
    .hero-help-toggle:checked ~ .hero-help-modal-shell {
        display: flex;
    }
    .hero-help-modal-backdrop {
        position: absolute;
        inset: 0;
        background: rgba(8, 10, 14, 0.74);
        cursor: pointer;
    }
    .hero-help-modal {
        position: relative;
        width: fit-content;
        max-width: 90vw;
        max-height: 82vh;
        overflow: auto;
        padding: 1.1rem 1.2rem;
        border-radius: 16px;
        border: 1px solid rgba(103, 122, 155, 0.24);
        background: linear-gradient(180deg, rgba(25, 29, 38, 0.98), rgba(19, 22, 29, 0.98));
        box-shadow: 0 24px 80px rgba(0, 0, 0, 0.45);
    }
    .hero-help-modal-title {
        color: #f7f8fb;
        font-size: 1.15rem;
        font-weight: 700;
        margin: 0 0 0.85rem 0;
    }
    .st-key-desktop_controls {
        display: block;
    }
    .st-key-mobile_controls {
        display: none;
    }
    .st-key-search_controls {
        border: 1px solid rgba(103, 122, 155, 0.28);
        border-radius: 16px;
        padding: 1rem;
    }
    @media (max-width: 1179px) {
        .st-key-search_controls {
            padding-top: 0.25rem;
        }
        .st-key-desktop_controls {
            display: none;
        }
        .st-key-mobile_controls {
            display: block;
            margin-top: 0 !important;
            padding-top: 0 !important;
        }
        .st-key-mobile_controls > div[data-testid="stVerticalBlock"] {
            margin-top: 0 !important;
            padding-top: 0 !important;
        }
        .st-key-mobile_query_field {
            margin-top: 0 !important;
            padding-top: 0 !important;
        }
        .st-key-mobile_query_field,
        .st-key-mobile_example_field,
        .st-key-mobile_mode_field {
            margin: 0 !important;
            padding: 0 !important;
        }
        .st-key-mobile_query_field .field-label-wrap,
        .st-key-mobile_example_field .field-label-wrap,
        .st-key-mobile_mode_field .field-label-wrap {
            margin: 0 0 0.18rem 0;
        }
    }
    @media (min-width: 1180px) {
        .help-section-list li {
            white-space: nowrap;
        }
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        margin-top: 24px;
        margin-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        border: none !important;
        border-radius: 0;
        padding: 10px 14px 12px 14px;
    }
    .stTabs [aria-selected="true"] {
        background: transparent !important;
        border: none !important;
    }
    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 10px;
    }
    .stTabs [data-baseweb="tab-border"] {
        display: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
DOCS_PATH = DATA_DIR / "docs_chunks.jsonl"
CODE_PATH = DATA_DIR / "code_chunks.jsonl"
EXAMPLE_QUERIES = [
    "How do I use scipy.optimize.minimize with the Nelder-Mead method?",
    "What boundary options does signal.convolve2d support?",
    "How do I set the parameters for ndimage.gaussian_filter?",
]
MODULE_OPTIONS = [
    "All modules",
    "optimize",
    "signal",
    "sparse",
    "stats",
    "ndimage",
    "linalg",
    "spatial",
]
MODE_OPTIONS = ["Simple", "Advanced"]
SIMPLE_MODE_MIN_BEST_SCORE = 0.20


def _normalize_text(value: str) -> str:
    return " ".join(value.replace("\n", " ").split())


def _build_preview(text: str, query: str, window: int = 220) -> str:
    normalized = _normalize_text(text)
    if not normalized:
        return ""
    lowered = normalized.lower()
    query_terms = [term for term in query.lower().split() if term]
    positions = [lowered.find(term) for term in query_terms if lowered.find(term) != -1]
    if not positions:
        return normalized[:window]
    start = max(0, min(positions) - window // 3)
    end = min(len(normalized), start + window)
    snippet = normalized[start:end]
    if start > 0:
        snippet = "... " + snippet
    if end < len(normalized):
        snippet = snippet + " ..."
    return snippet


@st.cache_data(show_spinner=False)
def load_chunks(path: Path, source: str) -> list[dict]:
    chunks = []
    with path.open(encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            payload = json.loads(line)
            file_path = payload.get("file", "")
            text = payload.get("text", "")
            chunks.append(
                {
                    "id": idx,
                    "source": source,
                    "file": file_path,
                    "text": text,
                    "search_text": f"{file_path.replace('/', ' ')}\n{text}",
                }
            )
    return chunks


@st.cache_resource(show_spinner=False)
def build_index(chunks: tuple[str, ...]) -> tuple[TfidfVectorizer, object]:
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=60000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(chunks)
    return vectorizer, matrix


def filter_by_module(results: list[dict], module: str) -> list[dict]:
    if module == "All modules":
        return results
    marker = f"/{module}/"
    filtered = [item for item in results if marker in item["file"] or module in item["file"]]
    return filtered or results


def search_corpus(
    query: str,
    chunks: list[dict],
    vectorizer: TfidfVectorizer,
    matrix,
    top_k: int,
    module: str,
) -> list[dict]:
    q_vec = vectorizer.transform([query])
    scores = linear_kernel(q_vec, matrix).ravel()
    ranked_idx = np.argsort(scores)[::-1]
    results = []
    for idx in ranked_idx:
        score = float(scores[idx])
        if score <= 0:
            continue
        item = dict(chunks[idx])
        item["score"] = score
        item["preview"] = _build_preview(item["text"], query)
        results.append(item)
        if len(results) >= top_k * 8:
            break
    results = filter_by_module(results, module)
    return results[:top_k]


def reciprocal_rank_fusion(doc_results: list[dict], code_results: list[dict], top_k: int) -> list[dict]:
    k0 = 60
    fused = {}
    for source_results in (doc_results, code_results):
        for rank, item in enumerate(source_results, start=1):
            key = (item["source"], item["id"])
            payload = dict(item)
            payload["rrf_score"] = fused.get(key, {}).get("rrf_score", 0.0) + 1.0 / (k0 + rank)
            fused[key] = payload
    ranked = sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)
    return ranked[:top_k]


def render_result_card(
    item: dict,
    rank: int,
    score_key: str = "score",
    show_source_in_header: bool = False,
) -> None:
    title = item["file"]
    if show_source_in_header:
        title = f"{title}  `{item['source'].upper()} match`"
    score = item.get(score_key, 0.0)
    with st.expander(title, expanded=rank <= 2):
        chunk_col, divider_col, score_col = st.columns([5, 0.08, 1], vertical_alignment="top")
        with chunk_col:
            st.markdown('<div class="detail-label">Chunk</div>', unsafe_allow_html=True)
            st.code(item["text"], language="python")
        with divider_col:
            st.markdown('<div class="result-divider"></div>', unsafe_allow_html=True)
        with score_col:
            st.markdown(
                (
                    f'<div class="detail-label">Score</div>'
                    f'<div class="detail-score-value detail-score-value-full">{score:.3f}</div>'
                    f'<div class="detail-score-value detail-score-value-compact">{score:.2f}</div>'
                ),
                unsafe_allow_html=True,
            )


def render_normal_result_card(item: dict, rank: int) -> None:
    title = item["file"]
    preview = html.escape(item["preview"])
    source = html.escape(item["source"].upper())
    title = html.escape(title)
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-card-title">{title}</div>
            <div class="result-card-meta">{source} match</div>
            <div class="result-card-body">{preview}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_example_query() -> None:
    selected = st.session_state.get("example_query", "")
    if selected:
        st.session_state["query_input"] = selected


def set_mode(mode: str) -> None:
    st.session_state["mode_select"] = mode


def sync_query(source_key: str) -> None:
    value = st.session_state.get(source_key, "")
    st.session_state["query_input"] = value
    st.session_state["query_input_desktop"] = value
    st.session_state["query_input_mobile"] = value


def sync_example(source_key: str) -> None:
    value = st.session_state.get(source_key, "")
    st.session_state["example_query"] = value
    st.session_state["example_query_desktop"] = value
    st.session_state["example_query_mobile"] = value
    if value:
        st.session_state["query_input"] = value
        st.session_state["query_input_desktop"] = value
        st.session_state["query_input_mobile"] = value


def set_mode_and_sync(mode: str) -> None:
    st.session_state["mode_select"] = mode

HELP_CONTENT = """
<div class="help-section">
  <div class="help-section-title">Search Modes</div>
  <ul class="help-section-list">
    <li><code>Simple</code> mode gives one combined ranked list and hides low-confidence matches.</li>
    <li><code>Advanced</code> mode exposes separate <code>Docs</code>, <code>Code</code>, and <code>Hybrid</code> retrieval views.</li>
  </ul>
</div>
<div class="help-section">
  <div class="help-section-title">Search Controls</div>
  <ul class="help-section-list">
    <li><code>Query</code> searches the indexed SciPy corpus with TF-IDF retrieval.</li>
    <li><code>Example query</code> loads a ready-made prompt so the app can be tested quickly.</li>
    <li><code>Module focus</code> narrows advanced retrieval to one SciPy area like <code>optimize</code> or <code>signal</code>.</li>
    <li><code>Results per tab</code> controls how many matches each advanced tab returns.</li>
  </ul>
</div>
<div class="help-section">
  <div class="help-section-title">Result Views</div>
  <ul class="help-section-list">
    <li><code>Docs</code> searches only the documentation chunk index.</li>
    <li><code>Code</code> searches only the source-code chunk index.</li>
    <li><code>Hybrid</code> runs both retrieval pipelines and fuses the ranked lists with reciprocal-rank fusion.</li>
  </ul>
</div>
<div class="help-section">
  <div class="help-section-title">Scoring</div>
  <ul class="help-section-list">
    <li>Scores are strongest within the current retrieval view.</li>
    <li><code>Hybrid</code> does not simply pick the highest raw score from docs or code; it combines ranking positions from both lists.</li>
    <li>In <code>Simple</code> mode, weak matches are hidden below the confidence threshold.</li>
  </ul>
</div>
<div class="help-section">
  <div class="help-section-title">Result Rows</div>
  <ul class="help-section-list">
    <li>Clicking a row expands the indexed chunk used for that match.</li>
    <li>In <code>Hybrid</code>, the header badge shows whether the match came from docs or code.</li>
  </ul>
</div>
"""


def render_stat_card(label: str, value: str, subvalue: str = "") -> None:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{html.escape(label)}</div>
            <div class="stat-value">{html.escape(value)}</div>
            <div class="stat-subvalue">{html.escape(subvalue)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


docs = load_chunks(DOCS_PATH, "docs")
code = load_chunks(CODE_PATH, "code")
doc_vectorizer, doc_matrix = build_index(tuple(item["search_text"] for item in docs))
code_vectorizer, code_matrix = build_index(tuple(item["search_text"] for item in code))

st.session_state.setdefault("query_input", "")
st.session_state.setdefault("example_query", "")
st.session_state.setdefault("mode_select", "Simple")
st.session_state.setdefault("query_input_desktop", st.session_state["query_input"])
st.session_state.setdefault("query_input_mobile", st.session_state["query_input"])
st.session_state.setdefault("example_query_desktop", st.session_state["example_query"])
st.session_state.setdefault("example_query_mobile", st.session_state["example_query"])

st.markdown(
    f"""
    <div class="hero-shell">
      <input id="hero-help-toggle" class="hero-help-toggle" type="checkbox" />
      <div class="hero-title-row">
        <div class="hero-title">Codebase Search Assistant</div>
        <label for="hero-help-toggle" class="hero-help-button">Help</label>
      </div>
      <div class="hero-subtitle">Search a curated SciPy documentation and source-code corpus with separate docs, code, and hybrid ranking views.</div>
      <div class="hero-help-modal-shell">
        <label for="hero-help-toggle" class="hero-help-modal-backdrop"></label>
        <div class="hero-help-modal">
          <div class="hero-help-modal-title">Help</div>
          {HELP_CONTENT}
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(key="search_controls"):
    with st.container(key="desktop_controls"):
        desktop_query_col, desktop_example_col, desktop_mode_col = st.columns([3, 2.4, 1.8])
        with desktop_query_col:
            st.markdown(
                '<div class="field-label-wrap"><label class="field-label">Query <span class="field-help" title="Try searching for an API, usage example, or concept. Press Enter to update results.">?</span></label></div>',
                unsafe_allow_html=True,
            )
            query = st.text_input(
                "Query",
                key="query_input_desktop",
                label_visibility="collapsed",
                on_change=sync_query,
                args=("query_input_desktop",),
            )
        with desktop_example_col:
            st.markdown(
                '<div class="field-label-wrap"><label class="field-label">Example query</label></div>',
                unsafe_allow_html=True,
            )
            st.selectbox(
                "Example query",
                [""] + EXAMPLE_QUERIES,
                index=0,
                key="example_query_desktop",
                on_change=sync_example,
                args=("example_query_desktop",),
                label_visibility="collapsed",
            )
        with desktop_mode_col:
            st.markdown(
                '<div class="field-label-wrap"><label class="field-label">Mode</label></div>',
                unsafe_allow_html=True,
            )
            current_mode = st.session_state.get("mode_select", "Simple")
            with st.container(horizontal=True, gap=None, key="mode_button_row"):
                with st.container(key="mode_button_simple"):
                    if st.button(
                        "Simple",
                        key="mode_simple_button_desktop",
                        use_container_width=True,
                        type="primary" if current_mode == "Simple" else "secondary",
                    ):
                        set_mode_and_sync("Simple")
                        st.rerun()
                with st.container(key="mode_button_advanced"):
                    if st.button(
                        "Advanced",
                        key="mode_advanced_button_desktop",
                        use_container_width=True,
                        type="primary" if current_mode == "Advanced" else "secondary",
                    ):
                        set_mode_and_sync("Advanced")
                        st.rerun()

    with st.container(key="mobile_controls"):
        with st.container(key="mobile_query_field"):
            st.markdown(
                '<div class="field-label-wrap"><label class="field-label">Query <span class="field-help" title="Try searching for an API, usage example, or concept. Press Enter to update results.">?</span></label></div>',
                unsafe_allow_html=True,
            )
            st.text_input(
                "Query",
                key="query_input_mobile",
                label_visibility="collapsed",
                on_change=sync_query,
                args=("query_input_mobile",),
            )
        with st.container(key="mobile_example_field"):
            st.markdown(
                '<div class="field-label-wrap"><label class="field-label">Example query</label></div>',
                unsafe_allow_html=True,
            )
            st.selectbox(
                "Example query",
                [""] + EXAMPLE_QUERIES,
                index=0,
                key="example_query_mobile",
                on_change=sync_example,
                args=("example_query_mobile",),
                label_visibility="collapsed",
            )
        with st.container(key="mobile_mode_field"):
            st.markdown(
                '<div class="field-label-wrap"><label class="field-label">Mode</label></div>',
                unsafe_allow_html=True,
            )
            current_mode = st.session_state.get("mode_select", "Simple")
            with st.container(horizontal=True, gap=None, key="mode_button_row_mobile"):
                with st.container(key="mode_button_simple_mobile"):
                    if st.button(
                        "Simple",
                        key="mode_simple_button_mobile",
                        use_container_width=True,
                        type="primary" if current_mode == "Simple" else "secondary",
                    ):
                        set_mode_and_sync("Simple")
                        st.rerun()
                with st.container(key="mode_button_advanced_mobile"):
                    if st.button(
                        "Advanced",
                        key="mode_advanced_button_mobile",
                        use_container_width=True,
                        type="primary" if current_mode == "Advanced" else "secondary",
                    ):
                        set_mode_and_sync("Advanced")
                        st.rerun()

    mode = st.session_state.get("mode_select", "Simple")
    query = st.session_state.get("query_input", "")
    example_query = st.session_state.get("example_query", "")

    if mode == "Advanced":
        advanced_col1, advanced_col2 = st.columns([1.2, 1.2])
        with advanced_col1:
            top_k = st.slider(
                "Results per tab",
                min_value=3,
                max_value=10,
                value=5,
                help="Controls how many matches are shown in each advanced tab.",
            )
        with advanced_col2:
            module = st.selectbox(
                "Module focus",
                MODULE_OPTIONS,
                index=0,
                help="Narrow retrieval to a SciPy module family while keeping the same query.",
            )
    else:
        top_k = 5
        module = "All modules"

if mode == "Advanced":
    stat1, stat2 = st.columns(2)
    with stat1:
        render_stat_card("Doc Chunks", f"{len(docs):,}", "Documentation search corpus")
    with stat2:
        render_stat_card("Code Chunks", f"{len(code):,}", "Source-code search corpus")

if not query:
    st.stop()

doc_results = search_corpus(query, docs, doc_vectorizer, doc_matrix, top_k, module)
code_results = search_corpus(query, code, code_vectorizer, code_matrix, top_k, module)
hybrid_results = reciprocal_rank_fusion(doc_results, code_results, top_k)
best_raw_score = max(
    doc_results[0]["score"] if doc_results else 0.0,
    code_results[0]["score"] if code_results else 0.0,
)

if mode == "Simple":
    st.subheader("Search Results")
    st.write("The app combines documentation and code matches into one ranked list.")
    if best_raw_score < SIMPLE_MODE_MIN_BEST_SCORE:
        st.warning(
            "No confident match found for this query. Try a more specific API name, module, or usage example."
        )
    else:
        for rank, item in enumerate(hybrid_results, start=1):
            render_normal_result_card(item, rank)
else:
    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    card1, card2, card3 = st.columns(3)
    with card1:
        render_stat_card(
            "Docs",
            f"{len(doc_results)}",
            f"Best score {round(doc_results[0]['score'], 3) if doc_results else 0.0}",
        )
    with card2:
        render_stat_card(
            "Code",
            f"{len(code_results)}",
            f"Best score {round(code_results[0]['score'], 3) if code_results else 0.0}",
        )
    with card3:
        render_stat_card(
            "Hybrid",
            f"{len(hybrid_results)}",
            f"Best score {round(hybrid_results[0]['rrf_score'], 3) if hybrid_results else 0.0}",
        )

    tab_docs, tab_code, tab_hybrid = st.tabs(["Docs", "Code", "Hybrid"])

    with tab_docs:
        for rank, item in enumerate(doc_results, start=1):
            render_result_card(item, rank)

    with tab_code:
        for rank, item in enumerate(code_results, start=1):
            render_result_card(item, rank)

    with tab_hybrid:
        for rank, item in enumerate(hybrid_results, start=1):
            render_result_card(item, rank, score_key="rrf_score", show_source_in_header=True)
