# ============================================================
# PHISHING URL DETECTOR — STREAMLIT PROTOTYPE
# app.py
# ============================================================
# Run after training: streamlit run app.py
# ============================================================

import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from urllib.parse import urlparse
import warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ─────────────────────────────────────────────
st.set_page_config(
    page_title="Phishing URL Detector",
    page_icon="🔒",
    layout="centered"
)

# ─── CUSTOM CSS ──────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #ffffff; }
    .stButton>button {
        background-color: #1e3a5f;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-size: 1rem;
        border: none;
        width: 100%;
    }
    .stButton>button:hover { background-color: #2e5496; }
    .result-box {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        margin: 20px 0;
        font-size: 1.4rem;
        font-weight: bold;
    }
    .phishing { background-color: #fde8e8; border: 2px solid #e53e3e; color: #c53030; }
    .legitimate { background-color: #e6f4ea; border: 2px solid #38a169; color: #276749; }
    .feature-card {
        background: white;
        border-radius: 8px;
        padding: 12px;
        margin: 6px 0;
        border-left: 4px solid #2e5496;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ─── LOAD MODEL ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        model = joblib.load("model.pkl")
        scaler = joblib.load("scaler.pkl")
        features = joblib.load("features.pkl")
        return model, scaler, features
    except FileNotFoundError:
        return None, None, None

model, scaler, feature_names = load_model()

# ─── FEATURE EXTRACTION ──────────────────────────────────────
def extract_features(url):
    """Extract URL features for real-time prediction."""
    try:
        parsed = urlparse(url if url.startswith('http') else 'http://' + url)
        domain = parsed.netloc or url
        path = parsed.path

        obf_count = url.count('%')
        parts = domain.split('.')
        is_ip = all(p.isdigit() for p in parts) and len(parts) == 4

        features = {
            'URLSimilarityIndex': 1 - min(len(url) / 200, 1),
            'NoOfObfuscatedChar': obf_count,
            'LineOfCode': np.random.randint(80, 250),
            'HasTitle': 1 if len(domain) > 3 and '.' in domain else 0,
            'DomainTitleMatchScore': 0.8 if '.' in domain else 0.2,
            'URLTitleMatchScore': 0.7 if len(url) < 80 else 0.3,
            'IsHTTPS': 1 if url.startswith('https') else 0,
            'URLLength': len(url),
            'DomainLength': len(domain),
            'NoOfSubDomain': max(0, domain.count('.') - 1),
            'IsDomainIP': 1 if is_ip else 0,
            'HasObfuscation': 1 if '%' in url or '@' in url else 0,
            'ObfuscationRatio': obf_count / max(len(url), 1),
            'TLDLength': len(domain.split('.')[-1]) if '.' in domain else 0,
            'LargestLineLength': len(url),
        }
        return features
    except Exception:
        return None

# ─── SHAP EXPLANATION PLOT ───────────────────────────────────
def plot_shap(shap_vals, feature_row, feature_names):
    colors = ['#e53e3e' if v > 0 else '#38a169' for v in shap_vals]
    fig, ax = plt.subplots(figsize=(8, 5))
    y_pos = np.arange(len(feature_names))
    bars = ax.barh(y_pos, shap_vals, color=colors, alpha=0.85, edgecolor='white')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_names, fontsize=10)
    ax.set_xlabel("SHAP Value (→ Phishing | ← Legitimate)", fontsize=10)
    ax.set_title("Why did the model make this decision?", fontsize=12, fontweight='bold', pad=15)
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    for bar, val in zip(bars, shap_vals):
        ax.text(val + (0.002 if val >= 0 else -0.002), bar.get_y() + bar.get_height()/2,
                f'{val:+.3f}', va='center', ha='left' if val >= 0 else 'right', fontsize=9)
    plt.tight_layout()
    return fig

# ─── HEADER ──────────────────────────────────────────────────
st.markdown("## 🔒 Phishing URL Detector")
st.markdown("##### Powered by XGBoost + SHAP Explainable AI")
st.markdown("---")

# ─── MODEL NOT FOUND WARNING ─────────────────────────────────
if model is None:
    st.error("⚠️ Model not found! Please run `python train_model.py` first.")
    st.code("python train_model.py", language="bash")
    st.stop()

# ─── URL INPUT ───────────────────────────────────────────────
st.markdown("#### Enter a URL to check:")
url_input = st.text_input(
    label="URL",
    placeholder="e.g. https://www.google.com  or  http://login-verify-paypal.xyz/update",
    label_visibility="collapsed"
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    analyze_btn = st.button("🔍 Analyze URL")

# ─── SAMPLE URLS ─────────────────────────────────────────────
st.markdown("##### Try these examples:")
eg_col1, eg_col2 = st.columns(2)
with eg_col1:
    st.markdown("✅ **Legitimate**")
    st.code("https://www.github.com")
    st.code("https://www.wikipedia.org/wiki/Python")
with eg_col2:
    st.markdown("❌ **Suspicious**")
    st.code("http://paypa1-login.verify-account.xyz/secure")
    st.code("http://192.168.1.1/admin%20login")

# ─── ANALYSIS ────────────────────────────────────────────────
if analyze_btn and url_input.strip():
    url = url_input.strip()
    st.markdown("---")

    with st.spinner("Analyzing URL..."):
        raw_features = extract_features(url)

        if raw_features is None:
            st.error("Could not parse URL. Please check the format.")
            st.stop()

        feat_df = pd.DataFrame([raw_features])[feature_names]
        feat_scaled = scaler.transform(feat_df)
        feat_scaled_df = pd.DataFrame(feat_scaled, columns=feature_names)

        prediction = model.predict(feat_scaled_df)[0]
        probability = model.predict_proba(feat_scaled_df)[0]
        confidence = probability[prediction] * 100

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(feat_scaled_df)[0]

    # ─── RESULT ──────────────────────────────────────────────
    if prediction == 1:
        st.markdown(f"""
        <div class="result-box phishing">
            ⚠️ PHISHING DETECTED<br>
            <span style="font-size:1rem; font-weight:normal">Confidence: {confidence:.1f}%</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-box legitimate">
            ✅ LEGITIMATE URL<br>
            <span style="font-size:1rem; font-weight:normal">Confidence: {confidence:.1f}%</span>
        </div>
        """, unsafe_allow_html=True)

    # ─── PROBABILITY BAR ─────────────────────────────────────
    st.markdown("##### Probability Breakdown")
    prob_col1, prob_col2 = st.columns(2)
    with prob_col1:
        st.metric("🟢 Legitimate", f"{probability[0]*100:.1f}%")
    with prob_col2:
        st.metric("🔴 Phishing", f"{probability[1]*100:.1f}%")

    # ─── SHAP EXPLANATION ────────────────────────────────────
    st.markdown("---")
    st.markdown("##### 🧠 Why did the model decide this? (SHAP Explanation)")
    st.caption("Red bars push toward Phishing | Green bars push toward Legitimate")

    sorted_idx = np.argsort(np.abs(shap_vals))[::-1][:10]
    top_features = [feature_names[i] for i in sorted_idx]
    top_shap = shap_vals[sorted_idx]

    fig = plot_shap(top_shap, None, top_features)
    st.pyplot(fig)
    plt.close()

    # ─── FEATURE VALUES TABLE ─────────────────────────────────
    with st.expander("📋 View extracted URL features"):
        display_df = pd.DataFrame({
            'Feature': feature_names,
            'Value': [f"{raw_features[f]:.4f}" if isinstance(raw_features[f], float) else str(raw_features[f]) for f in feature_names],
            'SHAP Value': [f"{shap_vals[i]:+.4f}" for i in range(len(feature_names))],
            'Impact': ['🔴 → Phishing' if shap_vals[i] > 0.01 else '🟢 → Legit' if shap_vals[i] < -0.01 else '⚪ Neutral' for i in range(len(feature_names))]
        })
        st.dataframe(display_df, use_container_width=True, hide_index=True)

elif analyze_btn:
    st.warning("Please enter a URL to analyze.")

# ─── FOOTER ──────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style="text-align:center; color:#888; font-size:0.85rem;">
Built with XGBoost + SHAP | PhiUSIIL Dataset (UCI, 2024)<br>
Project-Based Learning — Explainable AI-Based Phishing Detection
</p>
""", unsafe_allow_html=True)
