# scripts/base.py
import os
import pandas as pd
from abc import ABC, abstractmethod

class BaseExperiment(ABC):
    # Classe de base pour les TPs ML (chargement, sauvegarde, utilitaires)

    def __init__(self, outputs_dir="outputs"):
        self.outputs_dir = outputs_dir
        os.makedirs(outputs_dir, exist_ok=True)
        self.results = []

    def save_results(self, filename="results.csv"):
        # Sauvegarde des résultats dans outputs/.
        df = pd.DataFrame(self.results)
        path = os.path.join(self.outputs_dir, filename)
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"Résultats enregistrés : {path}")
        return df

    @abstractmethod
    def run(self):
        # Méthode principale à implémenter dans chaque sous-classe.
        pass
