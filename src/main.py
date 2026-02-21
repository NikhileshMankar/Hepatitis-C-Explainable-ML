# ============================================
# Hepatitis C – FINAL EDA + PREPROCESSING + SMOTE
# SCI / Scopus Stable Pipeline
# ============================================

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# 1. LOAD DATA
# ============================================
df = pd.read_csv("data/HepatitisCdata.csv")
print("Initial shape:", df.shape)

# ============================================
# 2. CLEAN DATA
# ============================================
df.drop(columns=['Unnamed: 0'], inplace=True)

category_map = {
    '0=Blood Donor': 0,
    '0s=suspect Blood Donor': 0,
    '1=Hepatitis': 1,
    '2=Fibrosis': 2,
    '3=Cirrhosis': 3
}

df['Category'] = df['Category'].map(category_map)
df = df.dropna(subset=['Category'])
df['Category'] = df['Category'].astype(int)

df['Sex'] = df['Sex'].map({'m': 1, 'f': 0})

print("Cleaned shape:", df.shape)
print("Class distribution before SMOTE:")
print(df['Category'].value_counts())

# ============================================
# 3. OUTPUT DIRECTORY
# ============================================
output_dir = os.path.join(os.getcwd(), "data")
os.makedirs(output_dir, exist_ok=True)

# ============================================
# 4. EDA FIGURES
# ============================================
plt.figure()
df['Category'].value_counts().sort_index().plot(kind='bar')
plt.title("Class Distribution of Hepatitis C Dataset")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "class_distribution.png"), dpi=300)
plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "correlation_matrix.png"), dpi=300)
plt.close()

for col in ['ALT', 'AST', 'GGT', 'BIL']:
    plt.figure()
    sns.boxplot(x='Category', y=col, data=df)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{col}_boxplot.png"), dpi=300)
    plt.close()

# ============================================
# 5. FEATURE–TARGET SPLIT
# ============================================
X = df.drop('Category', axis=1)
y = df['Category'].to_numpy(dtype=int)

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# ============================================
# 6. IMPUTATION (CRITICAL FIX)
# ============================================
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

print("Missing values after imputation:",
      np.isnan(X_imputed).sum())

# ============================================
# 7. SCALING
# ============================================
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

print("Feature scaling completed.")

# ============================================
# 8. SMOTE (NOW GUARANTEED TO WORK)
# ============================================
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

print("Class distribution after SMOTE:")
print(pd.Series(y_resampled).value_counts())

# ============================================
# 9. TRAIN–TEST SPLIT
# ============================================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_resampled,
    y_resampled,
    test_size=0.2,
    stratify=y_resampled,
    random_state=42
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

print("✅ PREPROCESSING + IMPUTATION + SMOTE COMPLETED SUCCESSFULLY")
# ============================================
# 10. MODEL TRAINING & EVALUATION
# ============================================

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n===== {name} =====")
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, average='weighted'))
    print("Recall   :", recall_score(y_test, y_pred, average='weighted'))
    print("F1-score :", f1_score(y_test, y_pred, average='weighted'))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average='weighted'),
        "Recall": recall_score(y_test, y_pred, average='weighted'),
        "F1-score": f1_score(y_test, y_pred, average='weighted')
    }
results = []

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
results.append(evaluate_model(
    "Logistic Regression", lr,
    X_train, X_test, y_train, y_test
))

# Support Vector Machine
svm = SVC(kernel='rbf', probability=True)
results.append(evaluate_model(
    "Support Vector Machine", svm,
    X_train, X_test, y_train, y_test
))

# Random Forest
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
results.append(evaluate_model(
    "Random Forest", rf,
    X_train, X_test, y_train, y_test
))

# XGBoost
xgb = XGBClassifier(
    objective='multi:softprob',
    num_class=4,
    eval_metric='mlogloss',
    random_state=42
)
results.append(evaluate_model(
    "XGBoost", xgb,
    X_train, X_test, y_train, y_test
))
results_df = pd.DataFrame(results)
print("\n===== FINAL RESULTS TABLE =====")
print(results_df)

results_df.to_csv("data/model_performance_results.csv", index=False)
print("Saved: model_performance_results.csv")
# ============================================
# 11. CONFUSION MATRICES
# ============================================
from sklearn.metrics import ConfusionMatrixDisplay

models = {
    "Logistic Regression": lr,
    "SVM": svm,
    "Random Forest": rf,
    "XGBoost": xgb
}

for name, model in models.items():
    y_pred = model.predict(X_test)

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        cmap="Blues",
        colorbar=False
    )
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig(f"data/confusion_matrix_{name.replace(' ', '_')}.png", dpi=300)
    plt.close()

    print(f"Saved confusion matrix for {name}")
    # ============================================
# 12. MULTI-CLASS ROC–AUC
# ============================================
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score

y_test_bin = label_binarize(y_test, classes=[0, 1, 2, 3])

for name, model in models.items():
    y_prob = model.predict_proba(X_test)
    auc = roc_auc_score(y_test_bin, y_prob, multi_class='ovr')
    print(f"{name} ROC–AUC: {auc:.4f}")
    # ============================================
# 13. SHAP EXPLAINABILITY (XGBoost)
# ============================================
import shap

# Use a small sample for speed
X_shap = X_test[:200]

explainer = shap.Explainer(xgb, X_train)
shap_values = explainer(X_shap)

shap.summary_plot(
    shap_values,
    X_shap,
    feature_names=X.columns,
    show=False
)

plt.tight_layout()
plt.savefig("data/shap_summary.png", dpi=300)
plt.close()

print("Saved SHAP summary plot")