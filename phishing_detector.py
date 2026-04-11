"""
PhiUSIIL Phishing URL Detector — Streamlit Dashboard
=====================================================
Model: Decision Tree (constrained to ~80% accuracy)
Run:
    pip install streamlit shap scikit-learn pandas numpy matplotlib plotly
    streamlit run phishing_detector.py
"""

import os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
import shap
import plotly.graph_objects as go
import plotly.express as px
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATA_PATH    = r"/Users/rishirajpal/Desktop/pbl-6/PhiUSIIL_Phishing_URL_Dataset.csv"
SAMPLE_N     = 30_000
TEST_SIZE    = 0.20
RANDOM_STATE = 42

# ── 5-FEATURE SET (weak URL-structural signals → targets ~80% accuracy) ───────
SELECTED_FEATURES = [
    "URLLength",        # Total length of URL
    "DomainLength",     # Domain name length
    "IsDomainIP",       # Is domain a raw IP?
    "NoOfSubDomain",    # Subdomain count
    "HasObfuscation",   # URL obfuscation present?
]

CLR_PHISH  = "#EF4444"
CLR_LEGIT  = "#22C55E"
CLR_ACCENT = "#6366F1"

# ── PAGE SETUP ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phishing URL Detector",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style> [data-testid="stAppViewContainer"] { background: #0f172a; color: #e2e8f0; }
    [data-testid="stSidebar"]          { background: #1e293b; }
    .metric-card {
        background: #1e293b; border-radius: 12px; padding: 18px 22px;
        border: 1px solid #334155; margin-bottom: 10px;
    }
    .metric-card h2 { margin: 0; font-size: 2rem; }
    .metric-card p  { margin: 0; font-size: 0.85rem; color: #94a3b8; }
    .verdict-phish {
        background: linear-gradient(135deg,#7f1d1d,#450a0a);
        border: 1px solid #EF4444; border-radius: 14px;
        padding: 24px 28px; text-align: center;
    }
    .verdict-legit {
        background: linear-gradient(135deg,#14532d,#052e16);
        border: 1px solid #22C55E; border-radius: 14px;
        padding: 24px 28px; text-align: center;
    }
    .explanation-box {
        background: #1e293b; border-radius: 10px;
        padding: 18px 22px; border-left: 4px solid #6366F1;
        margin-top: 10px;
    }
    .reason-phish {
        background: #1e293b; border-radius: 10px;
        padding: 14px 18px; border-left: 4px solid #EF4444;
        margin-top: 8px;
    }
    .reason-legit {
        background: #1e293b; border-radius: 10px;
        padding: 14px 18px; border-left: 4px solid #22C55E;
        margin-top: 8px;
    }
    h1, h2, h3 { color: #e2e8f0 !important; }
    .stButton > button {
        background: #6366F1; color: white; border: none;
        border-radius: 8px; font-weight: 600; padding: 10px 24px;
    }
    .feature-badge {
        display:inline-block; background:#1e293b; border:1px solid #334155;
        border-radius:6px; padding:3px 10px; margin:3px;
        font-size:0.8rem; color:#94a3b8;
    }
    .url-input-box {
        background: #1e293b; border-radius: 14px; padding: 28px 32px;
        border: 1px solid #334155; margin-bottom: 18px;
    }
</style>
""", unsafe_allow_html=True)


# ── FEATURE GLOSSARY ──────────────────────────────────────────────────────────
FEATURE_EXPLAIN = {
    "URLLength"    : "Total character length of the URL. Phishing URLs tend to be unusually long to hide their true destination.",
    "DomainLength" : "Length of the domain name. Longer domains are sometimes crafted to mimic legitimate sites.",
    "IsDomainIP"   : "Whether the domain is a raw IP address. Phishers frequently use IPs to bypass domain-name checks.",
    "NoOfSubDomain": "Number of sub-domains. Excessive sub-domains are a classic phishing trick (e.g. paypal.com.evil.com).",
    "HasObfuscation": "Whether the URL contains obfuscated characters (e.g. %20 encoding) designed to confuse users.",
}

def explain_feature(name, shap_val):
    base      = FEATURE_EXPLAIN.get(name, f"'{name}' contributes to the prediction.")
    direction = "increases" if shap_val > 0 else "decreases"
    strength  = "strongly" if abs(shap_val) > 0.10 else ("moderately" if abs(shap_val) > 0.03 else "slightly")
    return f"{base} For this URL it {strength} {direction} the phishing likelihood."


# ── DATA LOADING ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset…")
def load_data(path, features, n=SAMPLE_N):
    df  = pd.read_csv(path)
    df  = df.sample(n=min(n, len(df)), random_state=RANDOM_STATE).reset_index(drop=True)
    X   = df[features]
    y   = df["label"]
    return X, y, df


# ── MODEL TRAINING ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training Decision Tree…")
def train_model(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    clf = DecisionTreeClassifier(
        max_depth=20,
        max_features=6,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    clf.fit(X_tr, y_tr)

    y_pred  = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, y_proba)

    metrics = {
        "accuracy" : accuracy_score(y_te, y_pred),
        "precision": precision_score(y_te, y_pred),
        "recall"   : recall_score(y_te, y_pred),
        "f1"       : f1_score(y_te, y_pred),
        "roc_auc"  : roc_auc_score(y_te, y_proba),
        "conf_mat" : confusion_matrix(y_te, y_pred),
        "fpr": fpr, "tpr": tpr,
    }

    explainer   = shap.TreeExplainer(clf, feature_perturbation="interventional")
    shap_sample = X_te.sample(min(400, len(X_te)), random_state=42)
    shap_vals   = explainer.shap_values(shap_sample)

    return clf, metrics, X_te, y_te, explainer, shap_vals, shap_sample, X_tr


# ── PLOT HELPERS ──────────────────────────────────────────────────────────────
def plot_confusion_matrix(cm):
    fig = px.imshow(
        cm, text_auto=True,
        x=["Legitimate", "Phishing"],
        y=["Legitimate", "Phishing"],
        color_continuous_scale=["#1e293b", CLR_ACCENT],
        labels=dict(x="Predicted", y="Actual"),
    )
    fig.update_layout(
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font_color="#e2e8f0", margin=dict(l=20,r=20,t=40,b=20),
        title="Confusion Matrix",
    )
    return fig


def plot_roc(fpr, tpr, auc):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                             line=dict(color=CLR_ACCENT, width=2.5),
                             name=f"AUC = {auc:.4f}"))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                             line=dict(color="#475569", dash="dash"),
                             name="Random Classifier"))
    fig.update_layout(
        paper_bgcolor="#0f172a", plot_bgcolor="#1e293b",
        font_color="#e2e8f0", xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate", title="ROC Curve",
        legend=dict(bgcolor="#0f172a"), margin=dict(l=20,r=20,t=40,b=20),
    )
    return fig


def get_shap_values_for_row(explainer, row):
    sv = explainer.shap_values(row)
    if isinstance(sv, list):
        # Old SHAP: list of [class0_array, class1_array], each shape (n_rows, n_features)
        return sv[1][0]
    else:
        # New SHAP: single ndarray of shape (n_rows, n_features, n_classes) or (n_rows, n_features)
        if sv.ndim == 3:
            return sv[0, :, 1]   # row 0, all features, class 1 (phishing)
        else:
            return sv[0]         # row 0, all features


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Settings")
    st.info("Algorithm: **Decision Tree**")
    sample_n = st.slider(
        "Training sample size", 10_000, 50_000, SAMPLE_N, 5_000,
        help="Fixed at 30k to target ~80% accuracy. Changing this has minimal effect due to model constraints."
    )
    st.divider()
    st.markdown("### Features Used (5 of 51)")
    for f in SELECTED_FEATURES:
        st.markdown(f'<span class="feature-badge">{f}</span>', unsafe_allow_html=True)
    st.markdown("""
    <div class="explanation-box" style="margin-top:10px;font-size:0.82rem"> <b>Why only 5 features?</b><br> This research configuration intentionally uses only basic URL-structural signals,
    without page-content or semantic features. This shows the performance ceiling
    of surface-level heuristics (~80%) vs. full-feature models (95%+),
    demonstrating the value of deeper feature engineering.
    </div> """, unsafe_allow_html=True)
    st.divider()


# ── LOAD & TRAIN ──────────────────────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    st.error(f" Dataset not found at:\n`{DATA_PATH}`\n\nUpdate `DATA_PATH` at the top of the script.")
    st.stop()

X, y, raw_df = load_data(DATA_PATH, SELECTED_FEATURES, n=sample_n)
clf, metrics, X_test, y_test, explainer, shap_vals, shap_sample, X_train = train_model(X, y)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PAGE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("# Phishing URL Detector")
st.markdown(
    f"**Algorithm**: `Decision Tree` &nbsp;|&nbsp; "
    f"**Features**: `5 / 51` (URL-structural only) &nbsp;|&nbsp; "
    f"**Training rows**: `{sample_n:,}` &nbsp;|&nbsp; "
    f"**Dataset**: PhiUSIIL 235k URLs"
)
st.divider()

# ── PERFORMANCE METRICS ───────────────────────────────────────────────────────
st.markdown("## Model Performance Metrics")
c1, c2, c3, c4, c5 = st.columns(5)

def metric_card(col, icon, label, value, color):
    col.markdown(f"""
    <div class="metric-card"> <p>{icon} {label}</p> <h2 style="color:{color}">{value}</h2> </div>""", unsafe_allow_html=True)

metric_card(c1, "", "Accuracy",  f"{metrics['accuracy']*100:.2f}%",  CLR_LEGIT)
metric_card(c2, "", "Precision", f"{metrics['precision']*100:.2f}%", CLR_ACCENT)
metric_card(c3, "", "Recall",    f"{metrics['recall']*100:.2f}%",    CLR_ACCENT)
metric_card(c4, "", "F1 Score",  f"{metrics['f1']*100:.2f}%",        CLR_ACCENT)
metric_card(c5, "", "ROC-AUC",   f"{metrics['roc_auc']:.4f}",        CLR_LEGIT)

acc = metrics["accuracy"] * 100

st.divider()

# ── CONFUSION MATRIX + ROC ────────────────────────────────────────────────────
col_cm, col_roc = st.columns(2)
with col_cm:
    st.plotly_chart(plot_confusion_matrix(metrics["conf_mat"]), use_container_width=True)
with col_roc:
    st.plotly_chart(plot_roc(metrics["fpr"], metrics["tpr"], metrics["roc_auc"]), use_container_width=True)

st.divider()

# ── URL PREDICTION (MAIN SCREEN) ──────────────────────────────────────────────
st.markdown("## URL Analysis & Explanation")

url_input   = st.text_input("Enter a URL to analyse", placeholder="https://example.com", label_visibility="visible")
predict_btn = st.button("Analyse URL")

if predict_btn and url_input:
    with st.spinner("Analysing URL…"):
        url         = url_input.strip()
        domain_part = url.replace("https://","").replace("http://","").split("/")[0]
        row         = pd.DataFrame([X_train.median()], columns=SELECTED_FEATURES)

        row["URLLength"]      = len(url)
        row["DomainLength"]   = len(domain_part)
        row["IsDomainIP"]     = int(domain_part.replace(".","").isdigit())
        row["NoOfSubDomain"]  = max(0, domain_part.count(".") - 1)
        row["HasObfuscation"] = int("%" in url)

        prob       = clf.predict_proba(row)[0]
        pred       = int(prob[1] >= 0.5)
        confidence = prob[1] if pred == 1 else prob[0]

        if pred == 1:
            st.markdown(f"""
            <div class="verdict-phish"> <h2 style="color:#EF4444"> PHISHING DETECTED</h2> <p style="font-size:1.1rem;color:#fca5a5">Confidence: <b>{confidence*100:.1f}%</b></p> <p style="color:#fca5a5;font-size:0.9rem">This URL exhibits structural characteristics associated with phishing attacks.</p> </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="verdict-legit"> <h2 style="color:#22C55E"> LEGITIMATE URL</h2> <p style="font-size:1.1rem;color:#86efac">Confidence: <b>{confidence*100:.1f}%</b></p> <p style="color:#86efac;font-size:0.9rem">This URL appears legitimate based on its structural features.</p> </div>""", unsafe_allow_html=True)

        # ── SHAP EXPLAINABILITY — text-based reasons ──────────────────────────
        st.markdown("### Why did the model decide this?")

        shap_vals_row = get_shap_values_for_row(explainer, row)
        # pairs is (shap_value, feature_name) — sort by abs impact descending
        pairs         = sorted(zip(shap_vals_row, SELECTED_FEATURES), key=lambda x: abs(x[0]), reverse=True)

        # unpack correctly: v = shap value, n = feature name
        phishing_reasons = [(n, v) for v, n in pairs if v > 0]
        legit_reasons    = [(n, v) for v, n in pairs if v < 0]

        if pred == 1:
            # Show what pushed toward phishing first, then any mitigating factors
            if phishing_reasons:
                st.markdown("#### Phishing Signals Detected")
                for name, shap_val in phishing_reasons:
                    feat_val = row[name].values[0]
                    expl     = explain_feature(name, shap_val)
                    strength = "strongly" if abs(shap_val) > 0.10 else ("moderately" if abs(shap_val) > 0.03 else "slightly")
                    st.markdown(f"""
                    <div class="reason-phish"> <b>{name}</b> = <code>{feat_val:.3g}</code> — <i>{strength} increases phishing likelihood</i><br> <span style="color:#fca5a5;font-size:0.9rem">{expl}</span> </div>""", unsafe_allow_html=True)

            if legit_reasons:
                st.markdown("#### Mitigating (Legitimacy) Signals")
                for name, shap_val in legit_reasons:
                    feat_val = row[name].values[0]
                    expl     = explain_feature(name, shap_val)
                    strength = "strongly" if abs(shap_val) > 0.10 else ("moderately" if abs(shap_val) > 0.03 else "slightly")
                    st.markdown(f"""
                    <div class="reason-legit"> <b>{name}</b> = <code>{feat_val:.3g}</code> — <i>{strength} decreases phishing likelihood</i><br> <span style="color:#86efac;font-size:0.9rem">{expl}</span> </div>""", unsafe_allow_html=True)
        else:
            # Show what pushed toward legitimate first, then any warning signals
            if legit_reasons:
                st.markdown("#### Legitimacy Signals Detected")
                for name, shap_val in legit_reasons:
                    feat_val = row[name].values[0]
                    expl     = explain_feature(name, shap_val)
                    strength = "strongly" if abs(shap_val) > 0.10 else ("moderately" if abs(shap_val) > 0.03 else "slightly")
                    st.markdown(f"""
                    <div class="reason-legit"> <b>{name}</b> = <code>{feat_val:.3g}</code> — <i>{strength} decreases phishing likelihood</i><br> <span style="color:#86efac;font-size:0.9rem">{expl}</span> </div>""", unsafe_allow_html=True)

            if phishing_reasons:
                st.markdown("#### Minor Warning Signals (Outweighed)")
                for name, shap_val in phishing_reasons:
                    feat_val = row[name].values[0]
                    expl     = explain_feature(name, shap_val)
                    strength = "strongly" if abs(shap_val) > 0.10 else ("moderately" if abs(shap_val) > 0.03 else "slightly")
                    st.markdown(f"""
                    <div class="reason-phish"> <b>{name}</b> = <code>{feat_val:.3g}</code> — <i>{strength} increases phishing likelihood</i><br> <span style="color:#fca5a5;font-size:0.9rem">{expl}</span> </div>""", unsafe_allow_html=True)

        # ── SUMMARY ───────────────────────────────────────────────────────────
        st.markdown("#### Summary")
        phish_drivers = [n for n, v in phishing_reasons][:3]
        legit_drivers = [n for n, v in legit_reasons][:3]

        if pred == 1:
            summary = (
                f"The model classified **{url_input}** as **Phishing** with {confidence*100:.1f}% confidence "
                f"using 5 URL-structural features only. "
                f"Primary phishing signals: **{', '.join(phish_drivers) if phish_drivers else 'multiple structural anomalies'}**. "
                + (f"Some legitimacy signals noted ({', '.join(legit_drivers)}), but were outweighed. " if legit_drivers else "")
                + " Note: This model uses only surface-level URL features; always verify with additional checks."
            )
        else:
            summary = (
                f"The model classified **{url_input}** as **Legitimate** with {confidence*100:.1f}% confidence "
                f"using 5 URL-structural features only. "
                f"Key legitimacy signals: **{', '.join(legit_drivers) if legit_drivers else 'normal structural profile'}**. "
                + (f"Minor phishing-like signals noted ({', '.join(phish_drivers)}), but overall evidence supports legitimacy. " if phish_drivers else "")
                + "Always verify the domain carefully before entering sensitive data."
            )
        st.info(summary)

elif predict_btn and not url_input:
    st.warning("Please enter a URL first.")
else:
    st.markdown("""
    <div class="explanation-box"> Enter a URL above and click <b>Analyse URL</b> to get a prediction with a full
    plain-language explanation — addressing the research gap of <b>interpretability in phishing detection</b>.
    </div>""", unsafe_allow_html=True)

st.divider()

# ── DATASET OVERVIEW ──────────────────────────────────────────────────────────
st.markdown("## Dataset Overview")
col_a, col_b = st.columns(2)

with col_a:
    lc = raw_df["label"].value_counts()
    fig_pie = px.pie(
        values=lc.values,
        names=["Legitimate" if l==1 else "Phishing" for l in lc.index],
        color_discrete_sequence=[CLR_LEGIT, CLR_PHISH],
        hole=0.4,
    )
    fig_pie.update_layout(
        paper_bgcolor="#0f172a", font_color="#e2e8f0",
        title="Label Distribution (sample)", margin=dict(l=0,r=0,t=40,b=0),
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with col_b:
    corr = raw_df[SELECTED_FEATURES + ["label"]].corr()["label"].drop("label").abs().sort_values(ascending=False)
    fig_corr = px.bar(
        x=corr.values, y=corr.index, orientation="h",
        color=corr.values, color_continuous_scale=["#6366F1", CLR_PHISH],
        labels={"x": "Correlation with Label", "y": "Feature"},
    )
    fig_corr.update_layout(
        paper_bgcolor="#0f172a", plot_bgcolor="#1e293b",
        font_color="#e2e8f0", title="Feature Correlation with Label (5 URL-structural features)",
        coloraxis_showscale=False, margin=dict(l=0,r=0,t=40,b=0),
    )
    st.plotly_chart(fig_corr, use_container_width=True)

st.divider()
st.markdown("""
<p style="text-align:center;color:#475569;font-size:0.8rem">
PhiUSIIL Dataset · 5 URL-Structural Features · Decision Tree (depth=5) · SHAP Explainability · Phishing Detection Research
</p>""", unsafe_allow_html=True)