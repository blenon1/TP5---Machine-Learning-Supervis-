# scripts/main.py
from scripts.wine_experiment import WineQualityExperiment
from scripts.breast_cv_experiment import BreastCancerCVExperiment
from scripts.cost_sensitive_experiment import CostSensitiveExperiment

if __name__ == "__main__":
    print("Résultats")
    print("Ex.1 & 2 — Wine Quality")
    WineQualityExperiment("data/winequality-red.csv").run()

    print("Ex.3 — Breast Cancer (Validation croisée)")
    BreastCancerCVExperiment().run()

    print("Ex.4 — Decision Tree cost-sensitive")
    CostSensitiveExperiment().run()
