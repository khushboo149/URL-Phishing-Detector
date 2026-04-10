# ============================================================
# PHISHING URL DETECTOR — STREAMLIT APP
# app.py  |  Cyber Dark Theme
# ============================================================
# Run:  streamlit run app.py
# Requires: model.pkl  scaler.pkl  features.pkl  eval_results.pkl
# ============================================================

import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from urllib.parse import urlparse
import warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ─────────────────────────────────────────────
st.set_page_config(
    page_title="Phishing Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── CYBER DARK CSS ──────────────────────────────────────────
st.markdown("""
<style>
  /* ── Base ── */
  html, body, .stApp,
  [data-testid="stAppViewContainer"],
  [data-testid="stHeader"],
  [data-testid="stToolbar"],
  section.main > div { background-color: #0d1117 !important; }

  /* ── Typography ── */
  html, body, [class*="css"], p, span, label, div, h1, h2, h3, li {
    color: #e6edf3 !important;
    font-family: 'Courier New', Courier, monospace !important;
  }

  /* ── Tab bar ── */
  .stTabs [data-baseweb="tab-list"] {
    background-color: #161b22 !important;
    border-bottom: 1px solid #30363d !important;
    border-radius: 8px 8px 0 0 !important;
    gap: 0 !important;
  }
  .stTabs [data-baseweb="tab"] {
    color: #8b949e !important;
    background-color: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 10px 22px !important;
    font-family: 'Courier New', monospace !important;
    font-size: 13px !important;
  }
  .stTabs [aria-selected="true"] {
    color: #58a6ff !important;
    border-bottom: 2px solid #58a6ff !important;
    background-color: transparent !important;
  }

  /* ── Text input ── */
  .stTextInput > div > div > input {
    background-color: #161b22 !important;
    border: 1px solid #30363d !important;
    color: #e6edf3 !important;
    border-radius: 6px !important;
    font-family: 'Courier New', monospace !important;
    font-size: 14px !important;
  }
  .stTextInput > div > div > input:focus {
    border-color: #58a6ff !important;
    box-shadow: 0 0 0 2px rgba(88,166,255,0.15) !important;
  }

  /* ── Button ── */
  .stButton > button {
    background-color: #238636 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 10px 28px !important;
    font-family: 'Courier New', monospace !important;
    font-size: 13px !important;
    width: 100% !important;
    letter-spacing: 0.03em !important;
  }
  .stButton > button:hover { background-color: #2ea043 !important; }

  /* ── Metrics ── */
  [data-testid="stMetric"] {
    background-color: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
    padding: 14px 18px !important;
  }
  [data-testid="stMetricValue"] {
    color: #58a6ff !important;
    font-family: 'Courier New', monospace !important;
    font-size: 20px !important;
  }
  [data-testid="stMetricLabel"] { color: #8b949e !important; font-size: 11px !important; }

  /* ── Dataframe ── */
  [data-testid="stDataFrame"] { border: 1px solid #30363d !important; border-radius: 8px !important; }
  .dvn-scroller { background-color: #161b22 !important; }

  /* ── Expander ── */
  .streamlit-expanderHeader {
    background-color: #161b22 !important;
    border: 1px solid #30363d !important;
    color: #e6edf3 !important;
    border-radius: 6px !important;
  }
  .streamlit-expanderContent {
    background-color: #161b22 !important;
    border: 1px solid #30363d !important;
    border-top: none !important;
  }

  /* ── Code blocks ── */
  code, .stCode { background-color: #161b22 !important; border: 1px solid #21262d !important; }

  /* ── Misc ── */
  hr { border-color: #21262d !important; }
  .stSpinner > div > div { border-top-color: #58a6ff !important; }
  .stAlert { background-color: #161b22 !important; border: 1px solid #30363d !important; }
  [data-testid="stCaption"] { color: #484f58 !important; }
</style>
""", unsafe_allow_html=True)

# ─── HELPERS ─────────────────────────────────────────────────
def card(content_html, border_color="#30363d", bg="#161b22", padding="1rem"):
    return f"""<div style="border:1px solid {border_color};border-radius:8px;
                padding:{padding};background:{bg};margin-bottom:0.8rem;">
                {content_html}</div>"""

def badge(text, color):
    return f"<span style='background:{color}22;color:{color};border:1px solid {color}55;\
             border-radius:4px;padding:2px 8px;font-size:11px;font-family:monospace;'>{text}</span>"

# ─── LOAD MODEL ──────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    try:
        model    = joblib.load("model.pkl")
        scaler   = joblib.load("scaler.pkl")
        features = joblib.load("features.pkl")
        return model, scaler, features
    except FileNotFoundError:
        return None, None, None

@st.cache_data
def load_eval():
    try:
        return joblib.load("eval_results.pkl")
    except FileNotFoundError:
        return None

model, scaler, feature_names = load_artifacts()
feature_names = list(feature_names)
eval_data = load_eval()

# ─── FEATURE EXTRACTION ──────────────────────────────────────
def extract_features(url: str) -> dict:
    """Extract URL-based features matching training feature names."""
    try:
        raw = url.strip()
        full = raw if raw.startswith(("http://", "https://")) else "http://" + raw
        parsed = urlparse(full)

        domain = parsed.netloc or raw
        path   = parsed.path or ""
        query  = parsed.query or ""

        domain_clean = domain.replace("www.", "")
        parts  = domain_clean.split(".")
        is_ip  = (len(parts) == 4 and all(p.isdigit() for p in parts))

        obf_chars  = url.count('%')
        url_len    = len(url)
        domain_len = len(domain)
        tld        = parts[-1] if len(parts) > 1 else ""
        subdomains = max(0, len(parts) - 2)

        feature_map = {
            # URL structure
            'URLLength':             url_len,
            'DomainLength':          domain_len,
            'TLDLength':             len(tld),
            'NoOfSubDomain':         subdomains,
            'IsDomainIP':            int(is_ip),
            # Obfuscation
            'HasObfuscation':        int('%' in url or '@' in url or '//' in path),
            'NoOfObfuscatedChar':    obf_chars,
            'ObfuscationRatio':      obf_chars / max(url_len, 1),
            # Security
            'IsHTTPS':               int(raw.startswith("https")),
            # Content proxies (cannot fetch page — use URL-level heuristics)
            'LineOfCode':            min(url_len * 1.5, 500),       # proxy
            'LargestLineLength':     url_len,
            'HasTitle':              int(len(domain) > 4 and '.' in domain and not is_ip),
            'DomainTitleMatchScore': max(0, 1 - subdomains * 0.15) if not is_ip else 0.1,
            'URLTitleMatchScore':    max(0, 1 - url_len / 300),
            'URLSimilarityIndex':    max(0, 1 - url_len / 200),
            # Extra features that may be in the dataset
            'NoOfLettersInURL':      sum(c.isalpha() for c in url),
            'NoOfDegitsInURL':       sum(c.isdigit() for c in url),
            'NoOfSpecialCharsInURL': sum(not c.isalnum() for c in url),
            'SpacialCharRatioInURL': sum(not c.isalnum() for c in url) / max(url_len, 1),
            'LetterRatioInURL':      sum(c.isalpha() for c in url) / max(url_len, 1),
            'DigitRatioInURL':       sum(c.isdigit() for c in url) / max(url_len, 1),
            'NoOfQMarkInURL':        url.count('?'),
            'NoOfAmpersandInURL':    url.count('&'),
            'NoOfEqualInURL':        url.count('='),
            'NoOfDashInURL':         url.count('-'),
            'NoOfUnderscoreInURL':   url.count('_'),
            'NoOfTildeInURL':        url.count('~'),
            'NoOfPercentInURL':      url.count('%'),
            'NoOfAtInURL':           url.count('@'),
            'NoOfHashInURL':         url.count('#'),
            'NoOfDotInURL':          url.count('.'),
            'NoOfSlashInURL':        url.count('/'),
            'NoOfStarInURL':         url.count('*'),
        }
        return feature_map
    except Exception:
        return None

# ─── SHAP BAR PLOT (dark) ────────────────────────────────────
def plot_shap_bars(shap_vals, feat_names):
    matplotlib.rcParams.update({
        'figure.facecolor':  '#0d1117',
        'axes.facecolor':    '#0d1117',
        'axes.edgecolor':    '#21262d',
        'text.color':        '#e6edf3',
        'axes.labelcolor':   '#8b949e',
        'xtick.color':       '#8b949e',
        'ytick.color':       '#8b949e',
        'font.family':       'monospace',
        'grid.color':        '#21262d',
    })
    colors = ['#f85149' if v > 0 else '#3fb950' for v in shap_vals]
    fig, ax = plt.subplots(figsize=(8, max(4, len(feat_names) * 0.5)), facecolor='#0d1117')
    ax.set_facecolor('#0d1117')
    y_pos = np.arange(len(feat_names))
    bars  = ax.barh(y_pos, shap_vals, color=colors, alpha=0.88,
                    edgecolor='#21262d', linewidth=0.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feat_names, fontsize=10, color='#c9d1d9')
    ax.set_xlabel("SHAP value  (→ Phishing  |  ← Legitimate)", fontsize=9, color='#8b949e')
    ax.set_title("// model explanation — why this verdict?", fontsize=11, color='#58a6ff', pad=14)
    ax.axvline(0, color='#30363d', linewidth=1, linestyle='--')
    for spine in ax.spines.values():
        spine.set_color('#21262d')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#21262d', linewidth=0.4, alpha=0.7)
    for bar, val in zip(bars, shap_vals):
        offset = 0.004
        ax.text(val + (offset if val >= 0 else -offset),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}", va='center',
                ha='left' if val >= 0 else 'right',
                fontsize=8.5, color='#e6edf3')
    plt.tight_layout()
    return fig

# ─── CONFUSION MATRIX PLOT ───────────────────────────────────
def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(4.5, 3.5), facecolor='#0d1117')
    ax.set_facecolor('#0d1117')
    labels = np.array([['TN', 'FP'], ['FN', 'TP']])
    colors_mat = [['#1f6b36', '#6e2020'], ['#6e2020', '#1f6b36']]
    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j - 0.5, 1 - i - 0.5), 1, 1,
                         facecolor=colors_mat[i][j], edgecolor='#0d1117', linewidth=2))
            ax.text(j, 1 - i, f"{labels[i,j]}\n{cm[i][j]:,}",
                    ha='center', va='center', fontsize=12, color='#e6edf3',
                    fontfamily='monospace', fontweight='bold')
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Predicted\nLegit', 'Predicted\nPhishing'],
                       fontsize=9, color='#8b949e', fontfamily='monospace')
    ax.set_yticklabels(['Phishing\nActual', 'Legit\nActual'],
                       fontsize=9, color='#8b949e', fontfamily='monospace')
    ax.set_title("// confusion matrix", fontsize=11, color='#58a6ff', pad=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    plt.tight_layout()
    return fig

# ─── HEADER ──────────────────────────────────────────────────
st.markdown(card("""
  <p style='color:#58a6ff!important;font-size:22px;font-weight:bold;margin:0 0 4px;'>
    🛡️ phishing_detector.py
  </p>
  <p style='color:#8b949e!important;font-size:12px;margin:0;'>
    // Random Forest + SHAP &nbsp;·&nbsp; PhiUSIIL Dataset (UCI, 2024) &nbsp;·&nbsp; v2.0
  </p>
""", border_color="#30363d"), unsafe_allow_html=True)

# ─── MODEL NOT FOUND ─────────────────────────────────────────
if model is None:
    st.error("⚠️ **model.pkl not found.** Run `python train_model.py` first, then restart the app.")
    st.stop()

# ─── TABS ────────────────────────────────────────────────────
tab_scan, tab_metrics = st.tabs(["  🔍  URL Scanner  ", "  📊  Model Metrics  "])

# ══════════════════════════════════════════════════════════════
# TAB 1 — URL SCANNER
# ══════════════════════════════════════════════════════════════
with tab_scan:
    st.markdown("<br>", unsafe_allow_html=True)

    # Input row
    col_in, col_btn = st.columns([4, 1])
    with col_in:
        st.markdown("<p style='color:#8b949e!important;font-size:12px;margin-bottom:4px;'>"
                    "// enter target URL</p>", unsafe_allow_html=True)
        url_input = st.text_input("url", placeholder="https://www.example.com",
                                  label_visibility="collapsed")
    with col_btn:
        st.markdown("<p style='color:#0d1117!important;font-size:12px;margin-bottom:4px;'>"
                    "&nbsp;</p>", unsafe_allow_html=True)
        analyze_btn = st.button("$ analyze")

    # Sample URLs
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e!important;font-size:12px;margin-bottom:6px;'>"
                "// sample targets</p>", unsafe_allow_html=True)
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown("<p style='color:#3fb950!important;font-size:11px;margin:0 0 2px;'>"
                    "[+] legitimate</p>", unsafe_allow_html=True)
        st.code("https://www.github.com")
        st.code("https://www.wikipedia.org")
    with sc2:
        st.markdown("<p style='color:#f85149!important;font-size:11px;margin:0 0 2px;'>"
                    "[!] suspicious</p>", unsafe_allow_html=True)
        st.code("http://paypa1-login.verify-account.xyz")
        st.code("http://192.168.1.1/admin%20login%20verify")

    # ── ANALYSIS ─────────────────────────────────────────────
    if analyze_btn and url_input.strip():
        url = url_input.strip()
        st.markdown("<hr>", unsafe_allow_html=True)

        with st.spinner("// scanning..."):
            raw_features = extract_features(url)
            if raw_features is None:
                st.error("[ERROR] Could not parse URL.")
                st.stop()

            # Build feature vector matching training columns
            feat_row = {}
            for f in feature_names:
                feat_row[f] = raw_features.get(f, 0)

            feat_df     = pd.DataFrame([feat_row])[feature_names]
            feat_scaled = pd.DataFrame(scaler.transform(feat_df), columns=feature_names)

            prediction  = model.predict(feat_scaled)[0]
            probability = model.predict_proba(feat_scaled)[0]
            confidence  = probability[prediction] * 100

            explainer  = shap.TreeExplainer(model)
            shap_out   = explainer.shap_values(feat_scaled)
            # RF returns list [class0_vals, class1_vals]
            shap_vals  = shap_out[1][0] if isinstance(shap_out, list) else shap_out[0]

        # ── Verdict banner ─────────────────────────────────
        if prediction == 1:
            st.markdown(card("""
              <p style='color:#f85149!important;font-size:20px;font-weight:bold;
                         text-align:center;margin:0;letter-spacing:0.05em;'>
                [!] PHISHING DETECTED
                              unsafe_allow_html=True
              </p>""",
              border_color="#f85149", bg="#1a0a0a"), unsafe_allow_html=True)
        else:
            st.markdown(card("""
              <p style='color:#3fb950!important;font-size:20px;font-weight:bold;
                         text-align:center;margin:0;letter-spacing:0.05em;'>
                [✓] LEGITIMATE URL
                              unsafe_allow_html=True
              </p>""",
              border_color="#3fb950", bg="#0a1a0a"), unsafe_allow_html=True)

        # ── Probability metrics ────────────────────────────
        st.markdown("<p style='color:#8b949e!important;font-size:12px;margin-top:0.8rem;'>"
                    "// probability breakdown</p>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Legitimate",  f"{probability[0]*100:.1f}%")
        with m2:
            st.metric("Phishing",    f"{probability[1]*100:.1f}%")
        with m3:
            st.metric("Confidence",  f"{confidence:.1f}%")

        # ── SHAP bars ──────────────────────────────────────
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<p style='color:#58a6ff!important;font-size:13px;'>"
                    "// shap explanation — feature contributions</p>", unsafe_allow_html=True)
        st.caption("red bars → push toward phishing  |  green bars → push toward legitimate")

        shap_vals = np.array(shap_vals).flatten()

        sorted_idx = np.argsort(np.abs(shap_vals))[::-1][:12]

        feature_names = list(feature_names)  # ensure list

        top_feats = [feature_names[int(i)] for i in sorted_idx]
        top_shap = shap_vals[sorted_idx]
        fig_shap    = plot_shap_bars(top_shap, top_feats)
        st.pyplot(fig_shap)
        plt.close()

        # ── Extracted features table ────────────────────────
        with st.expander("// extracted URL features + SHAP values"):
            impact_label = lambda v: (
                "🔴 phishing signal" if v > 0.01 else
                "🟢 legit signal"    if v < -0.01 else
                "⚪ neutral"
            )
            display_df = pd.DataFrame([{
                "feature":    f,
                "value":      (f"{feat_row.get(f, 0):.4f}"
                               if isinstance(feat_row.get(f, 0), float)
                               else str(feat_row.get(f, 0))),
                "shap_value": f"{shap_vals[i]:+.4f}",
                "impact":     impact_label(shap_vals[i]),
            } for i, f in enumerate(feature_names)])
            st.dataframe(display_df, use_container_width=True, hide_index=True)

    elif analyze_btn:
        st.warning("// no URL provided — please enter a URL above")

# ══════════════════════════════════════════════════════════════
# TAB 2 — MODEL METRICS
# ══════════════════════════════════════════════════════════════
with tab_metrics:
    st.markdown("<br>", unsafe_allow_html=True)

    if eval_data is None:
        st.error("⚠️ eval_results.pkl not found. Run `python train_model.py` first.")
    else:
        st.markdown("<p style='color:#58a6ff!important;font-size:14px;font-weight:bold;'>"
                    "// model performance on held-out test set</p>", unsafe_allow_html=True)

        # ── Core metrics ──────────────────────────────────
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("Accuracy",  f"{eval_data['accuracy']*100:.2f}%")
        mc2.metric("Precision", f"{eval_data['precision']*100:.2f}%")
        mc3.metric("Recall",    f"{eval_data['recall']*100:.2f}%")
        mc4.metric("F1-Score",  f"{eval_data['f1']*100:.2f}%")
        mc5.metric("ROC-AUC",   f"{eval_data['roc_auc']:.4f}")

        st.markdown("<hr>", unsafe_allow_html=True)

        # ── Confusion matrix + class report ───────────────
        cm_col, info_col = st.columns([1, 1])

        with cm_col:
            st.markdown("<p style='color:#8b949e!important;font-size:12px;'>"
                        "// confusion matrix</p>", unsafe_allow_html=True)
            fig_cm = plot_confusion_matrix(eval_data['cm'])
            st.pyplot(fig_cm)
            plt.close()

        with info_col:
            st.markdown("<p style='color:#8b949e!important;font-size:12px;'>"
                        "// metric definitions</p>", unsafe_allow_html=True)
            defs = {
                "Accuracy":  "% of all URLs correctly classified",
                "Precision": "Of predicted phishing, % actually phishing",
                "Recall":    "Of actual phishing, % correctly caught",
                "F1-Score":  "Harmonic mean of precision & recall",
                "ROC-AUC":   "Area under the ROC curve (1.0 = perfect)",
                "TN":        "True Negatives — legit correctly rejected",
                "FP":        "False Positives — legit wrongly flagged",
                "FN":        "False Negatives — phishing missed (critical!)",
                "TP":        "True Positives — phishing correctly caught",
            }
            for k, v in defs.items():
                st.markdown(
                    f"<p style='margin:4px 0;font-size:12px;'>"
                    f"<span style='color:#58a6ff!important;'>{k}</span>"
                    f"<span style='color:#484f58!important;'> — </span>"
                    f"<span style='color:#8b949e!important;'>{v}</span></p>",
                    unsafe_allow_html=True
                )

        # ── Feature importance ─────────────────────────────
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<p style='color:#58a6ff!important;font-size:13px;'>"
                    "// feature importance (Random Forest gini)</p>", unsafe_allow_html=True)

        importances = model.feature_importances_
        fi_df = pd.DataFrame({
            'feature':    feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)

        matplotlib.rcParams.update({
            'figure.facecolor': '#0d1117', 'axes.facecolor': '#0d1117',
            'text.color': '#e6edf3',       'axes.labelcolor': '#8b949e',
            'xtick.color': '#8b949e',      'ytick.color': '#c9d1d9',
            'font.family': 'monospace',    'grid.color': '#21262d',
        })
        fig_fi, ax_fi = plt.subplots(figsize=(9, max(4, len(feature_names) * 0.45)),
                                     facecolor='#0d1117')
        ax_fi.set_facecolor('#0d1117')
        y_pos = np.arange(len(fi_df))
        bars  = ax_fi.barh(y_pos, fi_df['importance'], color='#388bfd',
                            alpha=0.85, edgecolor='#21262d', linewidth=0.4)
        ax_fi.set_yticks(y_pos)
        ax_fi.set_yticklabels(fi_df['feature'], fontsize=9.5)
        ax_fi.set_xlabel("Gini Importance", fontsize=9, color='#8b949e')
        ax_fi.set_title("// feature importance — Random Forest", fontsize=11,
                         color='#58a6ff', pad=12)
        for spine in ax_fi.spines.values():
            spine.set_color('#21262d')
        ax_fi.spines['top'].set_visible(False)
        ax_fi.spines['right'].set_visible(False)
        ax_fi.tick_params(axis='y', length=0)
        ax_fi.grid(axis='x', color='#21262d', linewidth=0.4, alpha=0.7)
        for bar, val in zip(bars, fi_df['importance']):
            ax_fi.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                       f"{val:.4f}", va='center', ha='left',
                       fontsize=8, color='#8b949e')
        plt.tight_layout()
        st.pyplot(fig_fi)
        plt.close()

        # ── SHAP global summary if saved ───────────────────
        import os
        if os.path.exists("shap_summary.png"):
            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown("<p style='color:#58a6ff!important;font-size:13px;'>"
                        "// global shap summary (test-set sample)</p>", unsafe_allow_html=True)
            st.image("shap_summary.png", use_container_width=True)

# ─── FOOTER ──────────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<p style='text-align:center;color:#484f58!important;font-size:11px;'>
// Random Forest + SHAP &nbsp;·&nbsp; PhiUSIIL Phishing URL Dataset (UCI, 2024)<br>
// explainable AI — cybersecurity project
</p>
""", unsafe_allow_html=True)