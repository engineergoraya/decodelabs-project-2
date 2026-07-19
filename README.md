# Data Classification Using AI — KNN Classifier

**DecodeLabs Industrial Training Kit — Project 2 (Batch 2026)**

A supervised-learning project that trains, tests and validates a
**K-Nearest Neighbors (KNN)** classifier. The main project classifies the
three Iris flower species; a bonus script applies the same pipeline to a
real-world e-commerce orders dataset.

## The Pipeline (IPO Framework)

| Stage | What happens |
|-------|--------------|
| **INPUT** | Load the dataset, explore it, and scale features with `StandardScaler` |
| **PROCESS** | 80/20 train–test split, tune **K** with 5-fold cross-validation, train KNN |
| **OUTPUT** | Validate with a confusion matrix and Precision / Recall / **F1 score** |

## Results (Iris)

- Best K = **6** (chosen by cross-validation)
- Test accuracy = **93.3%**, macro F1 = **0.93**
- `setosa` is perfectly separated; the small overlap is between
  `versicolor` and `virginica` — exactly what the biology predicts.

## Project Structure

```
iris-classification-knn/
├── iris_classifier.py        # MAIN project — Iris KNN classifier
├── ecommerce_classifier.py   # BONUS — same pipeline on real order data
├── requirements.txt          # Python dependencies
├── README.md
├── data/
│   └── ecommerce_orders.xlsx # dataset for the bonus script
└── outputs/                  # generated plots + CSV (created on run)
```

## How to Run

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. run the main Iris project
python iris_classifier.py

# 3. (optional) run the bonus e-commerce project
python ecommerce_classifier.py
```

All charts and the exported data are written to the `outputs/` folder.

## Key Skills Demonstrated

Data handling · feature scaling · train/test splitting · supervised
learning · KNN · hyperparameter tuning (elbow / cross-validation) ·
model evaluation (confusion matrix, precision, recall, F1).

---
*Built as part of the DecodeLabs AI Engineering track.*
