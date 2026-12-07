"""
Entraîne le modèle final (ANN optimisé par Taguchi) et le sauvegarde pour l'application.

Utilisation :  python entrainer_modele.py
Fichiers créés :
  - modele.joblib            -> le modèle entraîné (+ noms des variables + patientes de référence pour SHAP)
  - patientes_exemple.csv    -> 86 patientes jamais vues par le modèle (pour la démonstration)
"""
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier

# 1. Données (1 = maligne, 0 = bénigne)
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = 1 - data.target

# 2. On garde 15 % des patientes de côté : le modèle ne les verra jamais
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=0)

# 3. Modèle final : configuration choisie par la méthode de Taguchi (voir le notebook)
modele = make_pipeline(
    PowerTransformer(),                       # normalisation Yeo-Johnson
    MLPClassifier(hidden_layer_sizes=(30,),   # 30 neurones cachés
                  activation="tanh",
                  alpha=0.1,                  # régularisation L2
                  solver="lbfgs",
                  max_iter=2000,
                  random_state=0))
modele.fit(X_train, y_train)
print(f"Accuracy sur les {len(X_test)} patientes jamais vues : {modele.score(X_test, y_test) * 100:.2f} %")

# 4. Sauvegarde du modèle + 100 patientes de référence (utilisées par SHAP pour expliquer)
joblib.dump({"modele": modele,
             "variables": list(data.feature_names),
             "reference": X_train.sample(100, random_state=0)},
            "modele.joblib")

# 5. Sauvegarde des patientes de démonstration (avec leur vrai diagnostic)
exemples = X_test.copy()
exemples.insert(0, "diagnostic_reel", ["Maligne" if v == 1 else "Bénigne" for v in y_test])
exemples.insert(0, "id_patiente", range(1, len(exemples) + 1))
exemples.to_csv("patientes_exemple.csv", index=False)

print("Fichiers créés : modele.joblib et patientes_exemple.csv")
