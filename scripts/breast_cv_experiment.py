# scripts/breast_cv_experiment.py
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from .base import BaseExperiment
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

class BreastCancerCVExperiment(BaseExperiment):
    # Exercice 3 — Rééquilibrage + validation croisée

    def run(self):
        X, y = load_breast_cancer(return_X_y=True)
        strategies = {
            "Baseline": None,
            "RandomOverSampler": RandomOverSampler(random_state=42),
            "SMOTE": SMOTE(random_state=42),
            "RandomUnderSampler": RandomUnderSampler(random_state=42)
        }
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        for name, sampler in strategies.items():
            steps = []
            if sampler:
                steps.append(("sampling", sampler))
            steps.append(("model", RandomForestClassifier(random_state=42)))
            pipe = Pipeline(steps)

            f1 = cross_val_score(pipe, X, y, cv=cv, scoring="f1")
            auc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
            self.results.append({
                "strategy": name,
                "f1_mean": f1.mean(),
                "auc_mean": auc.mean()
            })

        df = self.save_results("breast_cv_results.csv")
        sns.barplot(data=df, x="strategy", y="f1_mean")
        plt.title("Comparaison des F1 (CV)")
        plt.savefig(f"{self.outputs_dir}/breast_cv_f1.png")
        plt.close()
