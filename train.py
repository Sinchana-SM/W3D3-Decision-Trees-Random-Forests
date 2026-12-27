"""W3D3: Decision Trees and Random Forests."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "breast_cancer.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def classification_metrics(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y, proba),
    }


def main():
    data = pd.read_csv(DATA_PATH)
    X = data.drop(columns="target")
    y = data["target"]  # 0 = malignant, 1 = benign

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Demonstrate overfitting: compare training and test accuracy by depth.
    depth_rows = []
    for depth in [1, 2, 3, 4, 5, 8, None]:
        candidate = DecisionTreeClassifier(
            criterion="gini", max_depth=depth, random_state=42
        )
        candidate.fit(X_train, y_train)
        depth_rows.append({
            "max_depth": "None" if depth is None else depth,
            "train_accuracy": accuracy_score(y_train, candidate.predict(X_train)),
            "test_accuracy": accuracy_score(y_test, candidate.predict(X_test)),
        })
    depth_table = pd.DataFrame(depth_rows)
    depth_table.to_csv(OUT / "tree_depth_comparison.csv", index=False)

    # Tuned tree: shallow depth and minimum leaf size constrain complexity.
    models = {
        "Decision Tree (tuned)": DecisionTreeClassifier(
            criterion="gini", max_depth=4, min_samples_leaf=5, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            max_features="sqrt", random_state=42, n_jobs=-1
        ),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append({"Model": name, **classification_metrics(model, X_test, y_test)})

        disp = ConfusionMatrixDisplay.from_estimator(
            model, X_test, y_test, display_labels=["malignant", "benign"],
            cmap="Blues", values_format="d"
        )
        disp.ax_.set_title(f"{name}: Confusion Matrix")
        disp.figure_.tight_layout()
        safe_name = "decision_tree" if name.startswith("Decision") else "random_forest"
        disp.figure_.savefig(OUT / f"confusion_matrix_{safe_name}.png", dpi=160)
        plt.close(disp.figure_)

    comparison = pd.DataFrame(results).sort_values("F1", ascending=False)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    print("\\nMODEL COMPARISON")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\\nTREE DEPTH / OVERFITTING CHECK")
    print(depth_table.to_string(index=False))

    # Visualize the fitted shallow decision tree.
    tree = models["Decision Tree (tuned)"]
    fig, ax = plt.subplots(figsize=(22, 12))
    plot_tree(
        tree, feature_names=list(X.columns),
        class_names=["malignant", "benign"], filled=True,
        rounded=True, impurity=True, proportion=True, fontsize=7, ax=ax
    )
    ax.set_title("Tuned Decision Tree (Gini Impurity, max_depth=4)")
    fig.tight_layout()
    fig.savefig(OUT / "decision_tree.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Show the most important Random Forest features.
    forest = models["Random Forest"]
    importance = pd.Series(
        forest.feature_importances_, index=X.columns
    ).sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(9, 7))
    importance.plot(kind="barh", ax=ax)
    ax.set(title="Random Forest — Top 15 Feature Importances",
           xlabel="Importance", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png", dpi=160)
    plt.close(fig)

    print(f"\\nSaved tables and plots to: {OUT}")


if __name__ == "__main__":
    main()
