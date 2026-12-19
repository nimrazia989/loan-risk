
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

RANDOM_STATE = 42
OUT = "loan_risk_outputs"
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid")

# 1. Load data from UCI
print("Downloading Statlog German Credit dataset from UCI...")
dataset = fetch_ucirepo(id=144)
X = dataset.data.features.copy()
y_raw = dataset.data.targets.copy()
y = pd.to_numeric(y_raw.iloc[:, 0], errors="coerce").map({1: "Good", 2: "Bad"})
if y.isna().any():
    raise ValueError("Unexpected target labels found.")
print("Dataset shape:", X.shape)
print("Class counts:\n", y.value_counts())

# 2. Explore and save class distribution graph
plt.figure(figsize=(6, 4))
sns.countplot(x=y, order=["Good", "Bad"])
plt.title("Distribution of Credit Risk Classes")
plt.xlabel("Credit risk")
plt.ylabel("Number of customers")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "class_distribution.png"), dpi=160)
plt.close()

# 3. Split before preprocessing to prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
cat_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
num_cols = [c for c in X_train.columns if c not in cat_cols]
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("numeric", num_pipe, num_cols),
    ("categorical", cat_pipe, cat_cols)
])

# 4. Train models
models = {
    "Decision Tree": Pipeline([
        ("preprocess", preprocessor),
        ("model", DecisionTreeClassifier(
            criterion="gini", max_depth=5, min_samples_leaf=10,
            class_weight="balanced", random_state=RANDOM_STATE
        ))
    ]),
    "SVM": Pipeline([
        ("preprocess", preprocessor),
        ("model", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"))
    ])
}
predictions = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)

# 5. Evaluate with Bad as the positive class
rows = []
for name, pred in predictions.items():
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision (Bad)": precision_score(y_test, pred, pos_label="Bad", zero_division=0),
        "Recall (Bad)": recall_score(y_test, pred, pos_label="Bad", zero_division=0),
        "F1-score (Bad)": f1_score(y_test, pred, pos_label="Bad", zero_division=0)
    })
results = pd.DataFrame(rows).set_index("Model")
print("\nMODEL COMPARISON\n", results.round(3))
results.to_csv(os.path.join(OUT, "model_comparison.csv"))

for name, pred in predictions.items():
    print(f"\n{name.upper()} CLASSIFICATION REPORT")
    print(classification_report(y_test, pred, labels=["Good", "Bad"], zero_division=0))

# 6. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test, pred, labels=["Good", "Bad"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Good", "Bad"], yticklabels=["Good", "Bad"], ax=ax)
    ax.set_title(name + " Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_matrices.png"), dpi=160)
plt.close()

# 7. Metric comparison graph
results.plot(kind="bar", figsize=(10, 5), ylim=(0, 1), rot=0)
plt.title("Decision Tree vs SVM: Test Performance")
plt.ylabel("Score")
plt.xlabel("Model")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "model_comparison.png"), dpi=160)
plt.close()

# 8. Decision tree visualization
fitted_pre = models["Decision Tree"].named_steps["preprocess"]
feature_names = fitted_pre.get_feature_names_out()
plt.figure(figsize=(22, 10))
plot_tree(models["Decision Tree"].named_steps["model"],
          feature_names=feature_names, class_names=["Bad", "Good"],
          filled=True, rounded=True, max_depth=3, fontsize=8)
plt.title("Decision Tree (first three levels)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "decision_tree.png"), dpi=160)
plt.close()

print(f"\nDone. Graphs and CSV saved in: {OUT}")
print("Reminder: this is an educational model, not a real lending decision system.")

