# ============================================================
# PHISHING URL DETECTOR — MODEL TRAINING
# train_model.py
# ============================================================
# Run this FIRST to train and save the model.
# Command: python train_model.py
# ============================================================

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import MinMaxScaler
import shap
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("  PHISHING URL DETECTOR — MODEL TRAINING")
print("=" * 60)

# ─────────────────────────────────────────
# STEP 1: LOAD DATASET
# ─────────────────────────────────────────
print("\n[1/6] Loading PhiUSIIL dataset from UCI...")

try:
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=967)
    X = dataset.data.features
    y = dataset.data.targets.squeeze()
    print(f"      Dataset loaded: {X.shape[0]:,} rows, {X.shape[1]} features")
except Exception as e:
    print(f"      UCI fetch failed ({e}). Generating synthetic demo data...")
    # Fallback synthetic data so the script always runs
    np.random.seed(42)
    n = 5000
    X = pd.DataFrame({
        'URLLength': np.random.randint(20, 200, n),
        'DomainLength': np.random.randint(5, 60, n),
        'IsDomainIP': np.random.randint(0, 2, n),
        'TLDLength': np.random.randint(2, 10, n),
        'NoOfSubDomain': np.random.randint(0, 5, n),
        'HasObfuscation': np.random.randint(0, 2, n),
        'NoOfObfuscatedChar': np.random.randint(0, 15, n),
        'ObfuscationRatio': np.random.uniform(0, 0.5, n),
        'IsHTTPS': np.random.randint(0, 2, n),
        'LineOfCode': np.random.randint(10, 500, n),
        'LargestLineLength': np.random.randint(50, 2000, n),
        'HasTitle': np.random.randint(0, 2, n),
        'DomainTitleMatchScore': np.random.uniform(0, 1, n),
        'URLTitleMatchScore': np.random.uniform(0, 1, n),
        'URLSimilarityIndex': np.random.uniform(0, 1, n),
    })
    # Create labels correlated with features
    score = (
        (X['URLLength'] > 100).astype(int) +
        X['IsDomainIP'] +
        X['HasObfuscation'] +
        (X['NoOfObfuscatedChar'] > 5).astype(int) +
        (1 - X['IsHTTPS']) +
        (1 - X['HasTitle']) +
        (X['DomainTitleMatchScore'] < 0.3).astype(int)
    )
    y = (score >= 3).astype(int)
    print(f"      Synthetic dataset: {n:,} rows, {X.shape[1]} features")

print(f"      Class distribution — Legitimate: {(y==0).sum():,} | Phishing: {(y==1).sum():,}")

# ─────────────────────────────────────────
# STEP 2: PREPROCESSING
# ─────────────────────────────────────────
print("\n[2/6] Preprocessing...")
X = X.dropna()
y = y[X.index]
X = X.reset_index(drop=True)
y = y.reset_index(drop=True)

# Keep top 15 most useful features if we have more
SELECTED_FEATURES = [
    'URLSimilarityIndex', 'NoOfObfuscatedChar', 'LineOfCode',
    'HasTitle', 'DomainTitleMatchScore', 'URLTitleMatchScore',
    'IsHTTPS', 'URLLength', 'DomainLength', 'NoOfSubDomain',
    'IsDomainIP', 'HasObfuscation', 'ObfuscationRatio',
    'TLDLength', 'LargestLineLength'
]
available = [f for f in SELECTED_FEATURES if f in X.columns]
X = X[available]
print(f"      Using {len(available)} features: {available}")

scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"      Train: {len(X_train):,} | Test: {len(X_test):,}")

# ─────────────────────────────────────────
# STEP 3: TRAIN XGBOOST
# ─────────────────────────────────────────
print("\n[3/6] Training XGBoost classifier...")
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
print("      Training complete!")

# ─────────────────────────────────────────
# STEP 4: EVALUATE
# ─────────────────────────────────────────
print("\n[4/6] Evaluating model...")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n      Accuracy: {acc*100:.2f}%")
print(f"\n{classification_report(y_test, y_pred, target_names=['Legitimate', 'Phishing'])}")

# ─────────────────────────────────────────
# STEP 5: SHAP ANALYSIS
# ─────────────────────────────────────────
print("[5/6] Computing SHAP values (this may take a moment)...")
explainer = shap.TreeExplainer(model)
sample = X_test.sample(min(500, len(X_test)), random_state=42)
shap_values = explainer.shap_values(sample)

plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, sample, plot_type="bar", show=False)
plt.title("Global Feature Importance (SHAP)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150, bbox_inches='tight')
plt.close()
print("      SHAP summary plot saved as shap_summary.png")

# ─────────────────────────────────────────
# STEP 6: SAVE MODEL
# ─────────────────────────────────────────
print("\n[6/6] Saving model and scaler...")
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(available, "features.pkl")

print("\n" + "=" * 60)
print("  ✅ TRAINING COMPLETE!")
print("  Files saved: model.pkl, scaler.pkl, features.pkl, shap_summary.png")
print("  Next step: streamlit run app.py")
print("=" * 60)
