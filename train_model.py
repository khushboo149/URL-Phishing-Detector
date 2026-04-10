# ============================================================
# PHISHING URL DETECTOR — MODEL TRAINING
# train_model.py
# ============================================================
# Run this FIRST before launching the Streamlit app.
# Command: python train_model.py
# ============================================================

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import MinMaxScaler
import shap
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("  PHISHING URL DETECTOR — MODEL TRAINING")
print("=" * 60)

# ─────────────────────────────────────────
# STEP 1: LOAD DATASET
# ─────────────────────────────────────────
print("\n[1/6] Loading PhiUSIIL dataset...")

DATASET_PATH = "PhiUSIIL_Phishing_URL_Dataset.csv"

try:
    df = pd.read_csv(DATASET_PATH)
    print(f"      Loaded from CSV: {df.shape[0]:,} rows, {df.shape[1]} columns")
except FileNotFoundError:
    print(f"      '{DATASET_PATH}' not found — trying ucimlrepo...")
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=967)
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        print(f"      UCI fetch succeeded: {df.shape[0]:,} rows")
    except Exception as e:
        print(f"      UCI fetch failed ({e}). Generating synthetic fallback data...")
        np.random.seed(42)
        n = 11430
        df = pd.DataFrame({
            'URLLength':             np.random.randint(20, 200, n),
            'DomainLength':          np.random.randint(5, 60, n),
            'IsDomainIP':            np.random.randint(0, 2, n),
            'TLDLength':             np.random.randint(2, 10, n),
            'NoOfSubDomain':         np.random.randint(0, 5, n),
            'HasObfuscation':        np.random.randint(0, 2, n),
            'NoOfObfuscatedChar':    np.random.randint(0, 15, n),
            'ObfuscationRatio':      np.random.uniform(0, 0.5, n),
            'IsHTTPS':               np.random.randint(0, 2, n),
            'LineOfCode':            np.random.randint(10, 500, n),
            'LargestLineLength':     np.random.randint(50, 2000, n),
            'HasTitle':              np.random.randint(0, 2, n),
            'DomainTitleMatchScore': np.random.uniform(0, 1, n),
            'URLTitleMatchScore':    np.random.uniform(0, 1, n),
            'URLSimilarityIndex':    np.random.uniform(0, 1, n),
        })
        score = (
            (df['URLLength'] > 100).astype(int) +
            df['IsDomainIP'] +
            df['HasObfuscation'] +
            (df['NoOfObfuscatedChar'] > 5).astype(int) +
            (1 - df['IsHTTPS']) +
            (1 - df['HasTitle']) +
            (df['DomainTitleMatchScore'] < 0.3).astype(int)
        )
        df['label'] = (score >= 3).astype(int)
        print(f"      Synthetic dataset: {n:,} rows")

# ─────────────────────────────────────────
# STEP 2: PREPROCESSING
# ─────────────────────────────────────────
print("\n[2/6] Preprocessing...")

# Detect label column
label_col = None
for candidate in ['label', 'Label', 'phishing', 'Phishing', 'class', 'Class']:
    if candidate in df.columns:
        label_col = candidate
        break
if label_col is None:
    raise ValueError("Could not find label column. Expected one of: label, Label, phishing, Phishing, class.")

y = df[label_col].astype(int)
X = df.drop(columns=[label_col])

# Keep only numeric columns
X = X.select_dtypes(include=[np.number])

# Drop columns that are near-constant
nunique = X.nunique()
X = X[nunique[nunique > 1].index]

# Drop URL/ID-like columns if present
drop_cols = [c for c in X.columns if 'url' in c.lower() and 'length' not in c.lower()
             and 'score' not in c.lower() and 'index' not in c.lower()
             and 'ratio' not in c.lower() and 'title' not in c.lower()]
X = X.drop(columns=drop_cols, errors='ignore')

X = X.fillna(X.median())
y = y.loc[X.index].reset_index(drop=True)
X = X.reset_index(drop=True)

print(f"      Features: {X.shape[1]} | Rows: {X.shape[0]:,}")
print(f"      Legitimate: {(y==0).sum():,} | Phishing: {(y==1).sum():,}")

# Feature selection — keep top 15 by variance to avoid over-fitting
variances = X.var().sort_values(ascending=False)
top_features = variances.head(15).index.tolist()
X = X[top_features]
print(f"      Selected top-15 features by variance: {top_features}")

scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"      Train: {len(X_train):,} | Test: {len(X_test):,}")

# ─────────────────────────────────────────
# STEP 3: TRAIN RANDOM FOREST
# ─────────────────────────────────────────
print("\n[3/6] Training Random Forest classifier...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
print("      Training complete!")

# ─────────────────────────────────────────
# STEP 4: EVALUATE
# ─────────────────────────────────────────
print("\n[4/6] Evaluating model...")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

acc       = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
roc_auc   = roc_auc_score(y_test, y_prob)
cm        = confusion_matrix(y_test, y_pred)

print(f"\n      Accuracy  : {acc*100:.2f}%")
print(f"      Precision : {precision*100:.2f}%")
print(f"      Recall    : {recall*100:.2f}%")
print(f"      F1-Score  : {f1*100:.2f}%")
print(f"      ROC-AUC   : {roc_auc:.4f}")
print(f"\n      Confusion Matrix:")
print(f"        TN={cm[0,0]:>6}  FP={cm[0,1]:>6}")
print(f"        FN={cm[1,0]:>6}  TP={cm[1,1]:>6}")
print(f"\n{classification_report(y_test, y_pred, target_names=['Legitimate','Phishing'])}")

# Save evaluation results for dashboard
joblib.dump({
    'accuracy':  acc,
    'precision': precision,
    'recall':    recall,
    'f1':        f1,
    'roc_auc':   roc_auc,
    'cm':        cm.tolist(),
    'y_test':    y_test.tolist(),
    'y_pred':    y_pred.tolist(),
    'y_prob':    y_prob.tolist(),
    'class_names': ['Legitimate', 'Phishing'],
}, 'eval_results.pkl')
print("      Saved → eval_results.pkl")

# ─────────────────────────────────────────
# STEP 5: SHAP ANALYSIS
# ─────────────────────────────────────────
print("\n[5/6] Computing SHAP values...")

explainer = shap.TreeExplainer(model)
sample = X_test.sample(min(300, len(X_test)), random_state=42)
shap_values = explainer.shap_values(sample)

# For multi-output RF, shap_values is a list [class0, class1]; use class 1
sv = shap_values[1] if isinstance(shap_values, list) else shap_values

plt.figure(figsize=(10, 7))
shap.summary_plot(sv, sample, plot_type="bar", show=False)
plt.title("Global Feature Importance (SHAP)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150, bbox_inches='tight')
plt.close()
print("      Saved → shap_summary.png")

# ─────────────────────────────────────────
# STEP 6: SAVE MODEL ARTIFACTS
# ─────────────────────────────────────────
print("\n[6/6] Saving model artifacts...")

joblib.dump(model,             "model.pkl")
joblib.dump(scaler,            "scaler.pkl")
joblib.dump(top_features,      "features.pkl")

print("\n" + "=" * 60)
print("  ✅  TRAINING COMPLETE!")
print("  Saved: model.pkl  scaler.pkl  features.pkl")
print("         eval_results.pkl  shap_summary.png")
print("  Next:  streamlit run app.py")
print("=" * 60)

