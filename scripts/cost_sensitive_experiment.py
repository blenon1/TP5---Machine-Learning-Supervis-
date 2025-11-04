# scripts/cost_sensitive_experiment.py
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import precision_recall_curve, f1_score
import matplotlib.pyplot as plt
from .base import BaseExperiment

class CostSensitiveExperiment(BaseExperiment):
    # Exercice 4 — DecisionTree + class_weight + seuil optimal

    def run(self):
        X, y = load_breast_cancer(return_X_y=True)
        clf = DecisionTreeClassifier(random_state=42)
        clf_bal = DecisionTreeClassifier(class_weight='balanced', random_state=42)
        clf.fit(X, y)
        clf_bal.fit(X, y)

        y_proba = clf_bal.predict_proba(X)[:, 1]
        prec, rec, thr = precision_recall_curve(y, y_proba)
        f1_scores = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
        best_idx = np.argmax(f1_scores[:-1])
        best_thr = thr[best_idx]

        self.results.append({"model": "DecisionTree_balanced", "best_threshold": best_thr, "best_f1": f1_scores[best_idx]})
        self.save_results("cost_sensitive_results.csv")

        plt.figure(figsize=(12, 6))
        plot_tree(clf_bal, filled=True, max_depth=3)
        plt.savefig(f"{self.outputs_dir}/tree_balanced.png")
        plt.close()
