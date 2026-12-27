# W3D3 — Decision Trees & Random Forests

A complete, reproducible Scikit-Learn practical using the Wisconsin Diagnostic
Breast Cancer dataset bundled in `data/`. This is an educational classification
exercise, not a medical diagnostic tool.

## Learning goals
- Understand Gini impurity and entropy / information gain.
- Train and visualize a Decision Tree.
- Compare an unrestricted tree with depth-limited trees to demonstrate overfitting control.
- Train a Random Forest and compare models on the same held-out test set.
- Review accuracy, precision, recall, F1 and ROC-AUC.
- Inspect feature importance.

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the practical
```powershell
python src/train.py
```
Generated files are saved in `outputs/`:
- `model_comparison.csv` — model metrics
- `tree_depth_comparison.csv` — train/test accuracy by tree depth
- `decision_tree.png` — visualized tuned decision tree
- `feature_importance.png` — Random Forest feature importance
- `confusion_matrix_*.png` — confusion matrix for each model

## Run tests
```powershell
python -m unittest discover -s tests -v
```

## Concepts
- **Gini impurity:** `1 - sum(p_i ** 2)`. A node is pure when all samples belong
  to one class (Gini = 0).
- **Entropy:** `-sum(p_i * log2(p_i))`. Information gain is parent entropy minus
  the weighted child entropies after a split.
- **Overfitting:** a very deep tree can memorize training examples. Limiting
  `max_depth` and using `min_samples_leaf` can improve generalization.
- **Random Forest:** an ensemble of trees trained on bootstrap samples with
  feature randomness; predictions are aggregated to reduce variance.

## Git tasks
Replace `YOUR_NAME` with your GitHub username/name:
```bash
git checkout -b feat/aiml-W3-YOUR_NAME
git add .
git commit -m "feat: add decision tree training and evaluation"
git add outputs README.md tests
git commit -m "feat: decision trees and random forests — tune and compare"
git push -u origin feat/aiml-W3-YOUR_NAME
```
Copy this project folder into your public repository before running Git commands.
