# scripts/wine_experiment.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import RandomOverSampler, SMOTE
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from .base import BaseExperiment

class WineQualityExperiment(BaseExperiment):
    #Exercice 1 & 2 — Wine Quality + rééchantillonnage

    #Initialisation
    def __init__(self, csv_path, sigmas=[6,7,8]):
        super().__init__()
        self.csv_path = csv_path
        self.sigmas = sigmas
        self.df = pd.read_csv(csv_path, sep=';')

    #Fonction d'entrainement
    def _train_eval(self, X_train, X_test, y_train, y_test, tag):
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:,1]
        metrics = {
            "tag": tag,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_proba)
        }
        cm = confusion_matrix(y_test, y_pred)
        ConfusionMatrixDisplay(cm).plot()
        plt.title(tag)
        plt.savefig(f"{self.outputs_dir}/cm_{tag}.png")
        plt.close()
        return metrics

    #Fonction d'exécution
    def run(self):
        for sigma in self.sigmas:
            work = self.df.copy()
            work["good"] = (work["quality"] >= sigma).astype(int)
            X = work.drop(columns=["quality", "good"])
            y = work["good"]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )

            # Baseline
            self.results.append(self._train_eval(X_train, X_test, y_train, y_test, f"sigma{sigma}_baseline"))

            # RandomOverSampler
            ros = RandomOverSampler(random_state=42)
            X_ros, y_ros = ros.fit_resample(X_train, y_train)
            self.results.append(self._train_eval(X_ros, X_test, y_ros, y_test, f"sigma{sigma}_ROS"))

            # SMOTE
            sm = SMOTE(random_state=42)
            X_sm, y_sm = sm.fit_resample(X_train, y_train)
            self.results.append(self._train_eval(X_sm, X_test, y_sm, y_test, f"sigma{sigma}_SMOTE"))

        self.save_results("wine_experiment_results.csv")
