"""
Application web Flask : aide au diagnostic du cancer du sein (WDBC)
Modèle : réseau de neurones (ANN) optimisé par la méthode de Taguchi + explication SHAP (XAI).

Lancer en local :  python app.py   puis ouvrir http://localhost:5000
"""
import io
import base64

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # dessiner les graphiques sans écran (serveur)
import matplotlib.pyplot as plt
import shap
from flask import Flask, render_template, request, jsonify

app = Flask(__name__, template_folder=".")

# ---------- 1. Chargement du modèle (une seule fois, au démarrage du serveur) ----------
contenu = joblib.load("modele.joblib")
modele = contenu["modele"]
variables = contenu["variables"]          # les 30 noms de variables
reference = contenu["reference"]          # 100 patientes de référence pour SHAP

exemples = pd.read_csv("patientes_exemple.csv")   # 86 patientes jamais vues par le modèle
medianes = reference.median()                     # valeurs par défaut du formulaire


def proba_maligne(x):
    # Probabilité que la tumeur soit maligne (utilisée par SHAP)
    return modele.predict_proba(pd.DataFrame(x, columns=variables))[:, 1]

explainer = shap.Explainer(proba_maligne, shap.maskers.Independent(reference.values),
                           feature_names=variables)


# ---------- 2. Fonctions utiles ----------
def predire(patiente):
    # patiente = DataFrame d'une ligne avec les 30 variables -> résultat sous forme de dictionnaire
    proba = float(modele.predict_proba(patiente[variables])[0, 1])
    return {"probabilite_maligne": round(proba * 100, 1),
            "prediction": "Maligne" if proba >= 0.5 else "Bénigne",
            "cas_limite": 0.3 <= proba <= 0.7}


def graphique_shap(patiente):
    # Crée le graphique SHAP (waterfall) et le renvoie sous forme d'image texte (base64)
    valeurs_shap = explainer(patiente[variables].values)
    plt.figure()
    shap.plots.waterfall(valeurs_shap[0], max_display=10, show=False)
    tampon = io.BytesIO()
    plt.savefig(tampon, format="png", bbox_inches="tight", dpi=110)
    plt.close("all")
    return base64.b64encode(tampon.getvalue()).decode()


# ---------- 3. Pages du site ----------
@app.route("/", methods=["GET", "POST"])
def accueil():
    resultat, image, diagnostic_reel = None, None, None
    mode = request.form.get("mode", "exemple")
    numero = int(request.form.get("numero", 1))
    valeurs = {v: float(medianes[v]) for v in variables}

    if request.method == "POST":
        if mode == "exemple":
            patiente = exemples[exemples["id_patiente"] == numero]
            diagnostic_reel = patiente["diagnostic_reel"].iloc[0]
            valeurs = {v: float(patiente[v].iloc[0]) for v in variables}
        else:  # saisie manuelle
            valeurs = {v: float(request.form.get(v, medianes[v])) for v in variables}
            patiente = pd.DataFrame([valeurs])

        resultat = predire(patiente)
        image = graphique_shap(patiente)

    return render_template("index.html", variables=variables, valeurs=valeurs,
                           ids=exemples["id_patiente"].tolist(), numero=numero, mode=mode,
                           resultat=resultat, image=image, diagnostic_reel=diagnostic_reel)


# ---------- 4. API JSON (pour une autre application) ----------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    # Reçoit un JSON {"mean radius": 17.99, ...} avec les 30 variables et renvoie la prédiction
    donnees = request.get_json(silent=True) or {}
    manquantes = [v for v in variables if v not in donnees]
    if manquantes:
        return jsonify({"erreur": "variables manquantes", "liste": manquantes}), 400
    return jsonify(predire(pd.DataFrame([donnees])))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
