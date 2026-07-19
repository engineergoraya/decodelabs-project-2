"""
Project 2: Data Classification Using AI
========================================
Iris Species Classification with K-Nearest Neighbors (KNN)

Pipeline (IPO Framework):
  INPUT   -> Load the Iris dataset, scale the features
  PROCESS -> Train/Test split, tune K (elbow method), train KNN
  OUTPUT  -> Confusion matrix + classification report (Precision/Recall/F1)

Author : DecodeLabs Industrial Training Kit - Batch 2026
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # allows saving plots without a display / GUI
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
)

# Reproducibility: fixing the seed means we get the same split every run
RANDOM_STATE = 42
OUT = "outputs"


def section(title):
    """Print a clean section header to the console."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ----------------------------------------------------------------------
# 1. INPUT  --  Load and understand the dataset
# ----------------------------------------------------------------------
section("1. INPUT - Loading the Iris Dataset")

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="species")

print(f"Samples : {X.shape[0]}")
print(f"Features: {X.shape[1]}  -> {list(X.columns)}")
print(f"Classes : {len(iris.target_names)} -> {list(iris.target_names)}")
print("\nClass balance (samples per species):")
print(y.map(dict(enumerate(iris.target_names))).value_counts().to_string())
print("\nFirst 5 rows:")
print(X.head().to_string())

# Save the raw data to CSV so it is visible in the repo
full = X.copy()
full["species"] = y.map(dict(enumerate(iris.target_names)))
full.to_csv(f"{OUT}/iris_data.csv", index=False)

# --- Exploratory plot: pairplot coloured by species ---
sns.pairplot(full, hue="species", corner=True, plot_kws={"s": 25})
plt.suptitle("Iris Features by Species", y=1.02)
plt.savefig(f"{OUT}/01_pairplot.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"\n[saved] {OUT}/01_pairplot.png")


# ----------------------------------------------------------------------
# 2. FEATURE SCALING  --  the "Gatekeeper Rule"
# ----------------------------------------------------------------------
section("2. FEATURE SCALING - StandardScaler (mean=0, variance=1)")

# KNN is distance-based, so features on larger scales would dominate.
# StandardScaler puts every feature on the same footing.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # X is a DataFrame -> names retained

print("Before scaling (means):", np.round(X.mean().values, 2))
print("After  scaling (means):", np.round(X_scaled.mean(axis=0), 2))
print("After  scaling (std)  :", np.round(X_scaled.std(axis=0), 2))


# ----------------------------------------------------------------------
# 3. PROCESS  --  Train / Test split (80 / 20) with shuffle + stratify
# ----------------------------------------------------------------------
section("3. PROCESS - Train/Test Split (80/20)")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,  # keeps class balance in both sets
)
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing  samples: {X_test.shape[0]}")


# ----------------------------------------------------------------------
# 4. TUNING K  --  the Elbow Method
# ----------------------------------------------------------------------
section("4. TUNING - Choosing the best K")

# We use 5-fold cross-validation on the TRAINING set instead of judging K
# on a single small test set. This gives a far more stable choice of K.
k_values = range(1, 26)
cv_scores = []
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train, y_train, cv=5, scoring="accuracy")
    cv_scores.append(scores.mean())

best_k = k_values[int(np.argmax(cv_scores))]
print(f"Best K = {best_k}  (5-fold CV accuracy = {max(cv_scores):.3f})")

plt.figure(figsize=(8, 4.5))
plt.plot(list(k_values), cv_scores, marker="o", color="#1F3864")
plt.axvline(best_k, color="#E8560F", linestyle="--", label=f"Best K = {best_k}")
plt.title("Choosing K - Cross-Validated Accuracy vs. Number of Neighbors")
plt.xlabel("K value")
plt.ylabel("5-fold CV accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{OUT}/02_k_tuning.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"[saved] {OUT}/02_k_tuning.png")


# ----------------------------------------------------------------------
# 5. TRAIN THE FINAL MODEL  --  Instantiate -> Fit -> Predict
# ----------------------------------------------------------------------
section(f"5. MODEL - Training KNN (K={best_k})")

model = KNeighborsClassifier(n_neighbors=best_k)   # INSTANTIATE
model.fit(X_train, y_train)                         # FIT
predictions = model.predict(X_test)                 # PREDICT
print("Model trained and predictions generated.")


# ----------------------------------------------------------------------
# 6. OUTPUT VALIDATION  --  Confusion Matrix + F1 / Precision / Recall
# ----------------------------------------------------------------------
section("6. OUTPUT - Validation")

acc = accuracy_score(y_test, predictions)
f1_macro = f1_score(y_test, predictions, average="macro")

print(f"Accuracy      : {acc:.3f}")
print(f"F1 (macro)    : {f1_macro:.3f}\n")
print("Classification Report:")
print(classification_report(y_test, predictions, target_names=iris.target_names))

# Confusion matrix heatmap
cm = confusion_matrix(y_test, predictions)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=iris.target_names, yticklabels=iris.target_names,
)
plt.title(f"Confusion Matrix (K={best_k})")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(f"{OUT}/03_confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"[saved] {OUT}/03_confusion_matrix.png")


# ----------------------------------------------------------------------
# 7. PREDICT ON NEW, UNSEEN DATA
# ----------------------------------------------------------------------
section("7. DEMO - Predicting a brand-new flower")

# A made-up measurement: [sepal_len, sepal_wid, petal_len, petal_wid]
new_flower = pd.DataFrame(
    [[5.9, 3.0, 5.1, 1.8]], columns=iris.feature_names
)
new_scaled = scaler.transform(new_flower)  # MUST use the same scaler
pred = model.predict(new_scaled)[0]
print(f"Input measurements : {new_flower.values.tolist()[0]}")
print(f"Predicted species  : {iris.target_names[pred]}")

section("DONE")
print("All outputs saved in the 'outputs/' folder.")
