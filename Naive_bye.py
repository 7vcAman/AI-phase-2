# ============================================================
# LUNG CANCER PREDICTION – PHASE 2
# NAÏVE BAYES CLASSIFIER + PERFORMANCE EVALUATION
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

# =========================
# 1. LOAD DATASET
# =========================

df = pd.read_csv("Lungs_Cancer.csv")

# Convert target variable YES/NO → 1/0
df["LUNG_CANCER"] = df["LUNG_CANCER"].map({"YES": 1, "NO": 0})

# One-Hot Encoding for categorical features
df = pd.get_dummies(df, drop_first=True)

X = df.drop(columns=["LUNG_CANCER"])
y = df["LUNG_CANCER"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 2. NAÏVE BAYES CLASSIFIER
# =========================

nb_model = GaussianNB()
nb_model.fit(X_train, y_train)

y_train_pred_nb = nb_model.predict(X_train)
y_test_pred_nb = nb_model.predict(X_test)

# =========================
# 3. DECISION TREE (COMPARISON)
# =========================

dt_model = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_model.fit(X_train, y_train)

y_test_pred_dt = dt_model.predict(X_test)

# =========================
# 4. PERFORMANCE METRICS
# =========================

def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),      # Sensitivity
        "Specificity": tn / (tn + fp),
        "F1-Score": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_pred)
    }

nb_metrics = calculate_metrics(y_test, y_test_pred_nb)
dt_metrics = calculate_metrics(y_test, y_test_pred_dt)

# =========================
# 5. RESULTS TABLE
# =========================

results_df = pd.DataFrame([
    {"Model": "Naïve Bayes", **nb_metrics},
    {"Model": "Decision Tree", **dt_metrics}
])

print("\nPHASE 2 – MODEL PERFORMANCE COMPARISON\n")
print(results_df.round(3).to_string(index=False))

# =========================
# 6. CONFUSION MATRIX (NAÏVE BAYES)
# =========================

cm = confusion_matrix(y_test, y_test_pred_nb)

plt.figure(figsize=(5,4))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xticks([0,1], ["No Cancer", "Cancer"])
plt.yticks([0,1], ["No Cancer", "Cancer"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="red")

plt.title("Confusion Matrix – Naïve Bayes")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

print("\n✅ Phase 2 completed successfully")
