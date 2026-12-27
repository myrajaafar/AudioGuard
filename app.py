"""app.py - AudioGuard: Streamlit UI (Modules 1 + 2).

Run:  streamlit run app.py
"""

import glob
import os
import tempfile

import numpy as np
import streamlit as st

from fingerprint import analyze_query, build_database
from ai_detector import DEFAULT_MODEL, is_ai

BASE = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(BASE, "database", "audio")
QUERY_DIR = os.path.join(BASE, "test_queries")
AI_DIR = os.path.join(BASE, "ai_test")

st.set_page_config(page_title="AudioGuard", page_icon="🎵", layout="wide")


# --- cached resources ------------------------------------------------------
@st.cache_resource
def get_database():
    """Fingerprints of the local reference library (built once)."""
    return build_database(DB_DIR)


def _save_upload(upload) -> str:
    """Write an UploadedFile to a temp file and return its path."""
    suffix = os.path.splitext(upload.name)[1] or ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(upload.getvalue())
    tmp.close()
    return tmp.name


def _pick_sample(folder: str, label: str) -> str:
    """Dropdown of bundled sample clips; returns '' when nothing picked."""
    files = sorted(glob.glob(os.path.join(folder, "*.wav")))
    names = [os.path.basename(f) for f in files]
    choice = st.selectbox(label, ["— upload your own —"] + names)
    if choice.startswith("—"):
        return ""
    return files[names.index(choice)]


def _bar_chart(values: dict, threshold: float):
    """Horizontal bar chart of per-clip scores with the threshold line."""
    import matplotlib.pyplot as plt

    names = list(values)[::-1]
    scores = [values[n] for n in names]
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(names) + 1.4), dpi=120)
    colors = ["#2eb872" if s >= threshold else "#a0a8b4" for s in scores]
    ax.barh(names, scores, color=colors, height=0.6)
    ax.axvline(threshold, color="#e04040", linestyle="--", linewidth=1.4,
               label=f"threshold = {threshold:.2f}")
    ax.set_xlim(0, 1)
    ax.set_xlabel("similarity score")
    for y, s in enumerate(scores):
        ax.text(min(s + 0.02, 0.97), y, f"{s:.3f}", va="center", fontsize=9)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


# ==========================================================================
# Module 1: audio plagiarism detection
# ==========================================================================
def tab_plagiarism():
    st.header("1 · Audio plagiarism detection")
    st.caption(
        "Every clip is cut into overlapping 2 s windows; each window gets a "
        "256-bit perceptual hash (DCT of the log-mel spectrogram) plus an "
        "MFCC/chroma feature vector. A query window is compared with every "
        "reference window: score = 0.5·hash similarity + 0.5·feature "
        "cosine similarity. Segments at or above the threshold are flagged."
    )

    db = get_database()
    st.info(f"Reference library: **{len(db)} clips** "
            f"({', '.join(c.name for c in db)}) · fingerprints cached")

    col_cfg, col_run = st.columns([2, 1], gap="large")
    with col_cfg:
        threshold = st.slider(
            "Flagging threshold", 0.50, 0.95, 0.75, 0.01,
            help="A segment is flagged as plagiarised when its best "
                 "similarity score reaches this value.",
        )
    with col_run:
        uploaded = st.file_uploader("Upload a query clip",
                                    type=["wav", "mp3", "flac", "ogg"])
    sample = _pick_sample(QUERY_DIR, "…or pick a bundled test query")
    query_path = _save_upload(uploaded) if uploaded else sample
    if not query_path:
        st.warning("Upload a file or pick a sample query to start.")
        return

    if st.button("🔍 Analyze", type="primary"):
        with st.spinner("fingerprinting windows …"):
            res = analyze_query(query_path, db, threshold=threshold)
        st.session_state["plag"] = res
        st.session_state["query_path"] = query_path

    res = st.session_state.get("plag")
    if res is None:
        return

    st.divider()
    flagged = res.flagged_count > 0
    if flagged:
        st.error(
            f"**PLAGIARISM FLAGGED** — {res.flagged_count}/{len(res.segments)} "
            f"segments match `{res.best_match}` (best score "
            f"**{res.best_score:.3f}**, coverage **{res.coverage:.0%}**)."
        )
    else:
        st.success(
            f"**NO MATCH** — best similarity {res.best_score:.3f} against "
            f"`{res.best_match}` stays below {res.threshold:.2f} "
            f"(coverage {res.coverage:.0%})."
        )

    left, right = st.columns(2)
    with left:
        st.markdown("**Query**")
        if os.path.exists(query_path):
            st.audio(open(query_path, "rb").read(), format="audio/wav")
    with right:
        best = os.path.join(DB_DIR, res.best_match)
        st.markdown(f"**Best match: {res.best_match}**")
        if os.path.exists(best):
            st.audio(open(best, "rb").read(), format="audio/wav")

    chart, table = st.columns([3, 2])
    with chart:
        st.markdown("**Score per reference clip**")
        st.pyplot(_bar_chart(res.per_clip, res.threshold), clear_figure=True)
    with table:
        st.markdown("**Segment detail**")
        rows = [
            {
                "segment": f"{s.start:.1f}–{s.end:.1f} s",
                "best match": s.match,
                "score": round(s.score, 3),
                "match @": f"{s.match_at:.0f} s in ref",
                "flagged": "YES" if s.flagged else "no",
            }
            for s in res.segments
        ]
        st.dataframe(rows, width="stretch", hide_index=True)


# ==========================================================================
# Module 2: AI-generated / deepfake voice detection
# ==========================================================================
def tab_ai():
    st.header("2 · AI-generated voice detection")
    st.caption(
        "A pretrained wav2vec2 audio-classification model "
        f"(`{DEFAULT_MODEL}`) estimates whether a clip is genuine human "
        "speech or synthetic / manipulated speech. The output is a "
        "probabilistic prediction, not proof of origin."
    )

    uploaded = st.file_uploader("Upload a speech clip",
                                type=["wav", "mp3", "flac", "ogg"],
                                key="ai_up")
    sample = _pick_sample(os.path.join(AI_DIR, "real"),
                          "…or pick a bundled sample")
    if sample == "":
        sample = _pick_sample(os.path.join(AI_DIR, "ai"),
                              "…or a bundled AI-generated sample")
    path = _save_upload(uploaded) if uploaded else sample
    if not path:
        st.warning("Upload a file or pick a sample to start.")
        return

    if st.button("🎙️ Classify", type="primary"):
        with st.spinner("loading model & running inference "
                        "(first run downloads ~360 MB) …"):
            result = is_ai(path)
        st.session_state["ai"] = result
        st.session_state["ai_path"] = path

    result = st.session_state.get("ai")
    if result is None:
        return

    st.divider()
    conf = result["confidence"]
    if result["is_ai"]:
        st.error(f"**AI-GENERATED / DEEPFAKE LIKELY** — model says "
                 f"`{result['prediction']}` with **{conf:.1%}** confidence.")
    else:
        st.success(f"**LIKELY REAL SPEECH** — model says "
                   f"`{result['prediction']}` with **{conf:.1%}** confidence.")
    st.progress(conf, text=f"confidence in top label: {conf:.1%}")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Clip under analysis**")
        st.audio(open(st.session_state["ai_path"], "rb").read(),
                 format="audio/wav")
    with right:
        st.markdown("**Full model output**")
        st.dataframe(
            [
                {"label": r["label"], "score": round(r["score"], 4)}
                for r in result["scores"]
            ],
            width="stretch", hide_index=True,
        )

    st.caption(
        "Disclaimer: like any classifier this model can be wrong — always "
        "combine its output with human judgement (see report, "
        "Limitations & perspectives)."
    )


# ==========================================================================
tabs = st.tabs(["🛡️ Audio plagiarism", "🤖 AI voice detection"])
with tabs[0]:
    tab_plagiarism()
with tabs[1]:
    tab_ai()
