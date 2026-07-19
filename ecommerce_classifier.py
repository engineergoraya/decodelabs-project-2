"""
Project 2 - BONUS: Data Classification on a Real E-Commerce Dataset
====================================================================
Same KNN pipeline as the Iris project, but applied to a messier,
real-world dataset (1,200 online orders).

Goal: predict the OrderStatus (Shipped / Delivered / Cancelled /
Returned / Pending) from the order's numeric + categorical features.

This shows the SAME skills as the Iris project on harder data, and
demonstrates the "Accuracy Mirage" idea from the brief - on a real
dataset accuracy alone is misleading, so we lean on the confusion
matrix and F1 score.

Author : DecodeLabs Industrial Training Kit - Batch 2026
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
)

RANDOM_STATE = 42
OUT = "outputs"
DATA = "data/ecommerce_orders.xlsx"


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ----------------------------------------------------------------------
# 1. INPUT - Load and understand the dataset
# ----------------------------------------------------------------------
section("1. INPUT - Loading the E-Commerce Dataset")

df = pd.read_excel(DATA)
print(f"Rows: {df.shape[0]}   Columns: {df.shape[1]}")
print("\nTarget = OrderStatus. Class balance:")
print(df["OrderStatus"].value_counts().to_string())

# The target we want to predict
target = "OrderStatus"

# Features: pick columns that could plausibly relate to the status.
# We drop pure identifiers (OrderID, CustomerID, TrackingNumber) - they
# carry no predictive pattern and would just add noise.
numeric_features = ["Quantity", "UnitPrice", "ItemsInCart", "TotalPrice"]
categorical_features = ["Product", "PaymentMethod", "ReferralSource"]

# CouponCode has missing values -> fill with the label "NONE"
df["CouponCode"] = df["CouponCode"].fillna("NONE")
categorical_features.append("CouponCode")

X = df[numeric_features + categorical_features]
y = df[target]

print(f"\nUsing {len(numeric_features)} numeric + "
      f"{len(categorical_features)} categorical features.")


# ----------------------------------------------------------------------
# 2. PREPROCESSING - scale numbers, one-hot encode categories
# ----------------------------------------------------------------------
section("2. PREPROCESSING - Scaling + One-Hot Encoding")

# A ColumnTransformer applies the right transform to the right columns:
#   - numeric   -> StandardScaler (the Gatekeeper Rule)
#   - categorical -> OneHotEncoder (turn text into 0/1 columns)
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)
print("Numeric   -> StandardScaler")
print("Categorical -> OneHotEncoder")


# ----------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT (80 / 20)
# ----------------------------------------------------------------------
section("3. PROCESS - Train/Test Split (80/20)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print(f"Training samples: {len(X_train)}")
print(f"Testing  samples: {len(X_test)}")


# ----------------------------------------------------------------------
# 4. TUNE K with cross-validation
# ----------------------------------------------------------------------
section("4. TUNING - Choosing the best K")

k_values = range(1, 26)
cv_scores = []
for k in k_values:
    pipe = Pipeline([
        ("prep", preprocess),
        ("knn", KNeighborsClassifier(n_neighbors=k)),
    ])
    scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
    cv_scores.append(scores.mean())

best_k = k_values[int(np.argmax(cv_scores))]
print(f"Best K = {best_k}  (5-fold CV accuracy = {max(cv_scores):.3f})")

plt.figure(figsize=(8, 4.5))
plt.plot(list(k_values), cv_scores, marker="o", color="#1F3864")
plt.axvline(best_k, color="#E8560F", linestyle="--", label=f"Best K = {best_k}")
plt.title("E-Commerce: Choosing K")
plt.xlabel("K value")
plt.ylabel("5-fold CV accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{OUT}/bonus_01_k_tuning.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"[saved] {OUT}/bonus_01_k_tuning.png")


# ----------------------------------------------------------------------
# 5. TRAIN FINAL MODEL
# ----------------------------------------------------------------------
section(f"5. MODEL - Training KNN (K={best_k})")

model = Pipeline([
    ("prep", preprocess),
    ("knn", KNeighborsClassifier(n_neighbors=best_k)),
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Model trained.")


# ----------------------------------------------------------------------
# 6. OUTPUT VALIDATION
# ----------------------------------------------------------------------
section("6. OUTPUT - Validation")

acc = accuracy_score(y_test, predictions)
f1_macro = f1_score(y_test, predictions, average="macro")

print(f"Accuracy   : {acc:.3f}")
print(f"F1 (macro) : {f1_macro:.3f}\n")
print("Classification Report:")
print(classification_report(y_test, predictions))

# NOTE (Accuracy Mirage): OrderStatus in this synthetic dataset is
# essentially random with respect to the order features, so the model
# performs near the chance level (~20% for 5 balanced classes). That is
# the correct, honest result - it teaches that a model can only learn a
# pattern if one actually exists in the data.

labels = sorted(y.unique())
cm = confusion_matrix(y_test, predictions, labels=labels)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
            xticklabels=labels, yticklabels=labels)
plt.title(f"E-Commerce Confusion Matrix (K={best_k})")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(f"{OUT}/bonus_02_confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"[saved] {OUT}/bonus_02_confusion_matrix.png")

section("DONE")
print("Bonus outputs saved in the 'outputs/' folder.")
