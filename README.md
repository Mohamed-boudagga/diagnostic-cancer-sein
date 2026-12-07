# Déploiement Flask — Diagnostic du cancer du sein (ANN + Taguchi + SHAP)

Application web **Flask** qui utilise le modèle final du notebook (ANN optimisé par la méthode de Taguchi) pour :
- prédire si une tumeur est **maligne** ou **bénigne**, avec sa probabilité ;
- **expliquer** chaque décision avec SHAP (XAI) ;
- signaler les **cas limites** (probabilité entre 30 % et 70 %) ;
- fournir une **API JSON** (`POST /api/predict`).

## Contenu du dossier
| Fichier | Rôle |
|---|---|
| `app.py` | Le serveur Flask : chargement du modèle, page web, API |
| `templates/index.html` | La page web (formulaire + résultat) |
| `entrainer_modele.py` | Entraîne le modèle et crée `modele.joblib` et `patientes_exemple.csv` |
| `modele.joblib` | Le modèle déjà entraîné |
| `patientes_exemple.csv` | 86 patientes jamais vues par le modèle (démonstration) |
| `requirements.txt` | Bibliothèques, avec des versions fixées |
| `render.yaml` | Configuration automatique pour Render |

## 1. Tester en local
```bash
pip install -r requirements.txt
python app.py
```
Ouvrez http://localhost:5000

> Si vous ré-entraînez le modèle (`python entrainer_modele.py`), gardez **la même version de scikit-learn** que dans `requirements.txt`. Sinon, le fichier `modele.joblib` peut ne pas se charger sur Render.

## 2. Mettre le code sur GitHub
1. Créez un **nouveau dépôt** sur https://github.com (bouton **+ → New repository**), en **Public**, sans README.
2. Cliquez sur le lien **« uploading an existing file »**.
3. Ouvrez le dossier décompressé, sélectionnez **tout son contenu** (Ctrl + A), y compris le dossier `templates`, et **glissez-le** dans la page.
4. Cliquez sur **Commit changes**.
5. Vérifiez qu'on voit à la racine du dépôt : `templates/`, `app.py`, `entrainer_modele.py`, `modele.joblib`, `patientes_exemple.csv`, `requirements.txt`, `render.yaml`, `README.md`.

## 3. Déployer sur Render
1. Créez un compte sur https://render.com avec **Sign up with GitHub**.
2. **Méthode automatique (recommandée)** : **New → Blueprint**, choisissez le dépôt, puis **Apply** (ou **Deploy Blueprint**). Render lit `render.yaml` et configure tout.
3. **Méthode manuelle** (si besoin) : **New → Web Service**, choisissez le dépôt, puis :
   - **Runtime** : Python 3
   - **Build Command** : `pip install -r requirements.txt`
   - **Start Command** : `gunicorn app:app --workers 1 --timeout 120`
   - **Instance Type** : Free
   - **Environment Variables** : `PYTHON_VERSION` = `3.13.1`
4. Attendez la fin de la construction (environ 3 à 5 minutes), jusqu'au message *Your service is live*.
5. Votre lien public ressemble à : `https://diagnostic-cancer-sein-flask.onrender.com`

## Points importants (offre gratuite)
- Le service **s'endort après 15 minutes sans visite** ; le réveil prend jusqu'à environ 1 minute.
  → **Ouvrez le lien quelques minutes avant la soutenance.**
- Mémoire utilisée : environ 335 Mo (la limite gratuite est de 512 Mo).
- En cas d'erreur, ouvrez l'onglet **Logs** de Render et lisez les dernières lignes.

## Utiliser l'API
```bash
curl -X POST https://<votre-lien>.onrender.com/api/predict \
     -H "Content-Type: application/json" \
     -d '{"mean radius": 17.99, "mean texture": 10.38, "...": "... (les 30 variables)"}'
```
Réponse : `{"prediction": "Maligne", "probabilite_maligne": 99.8, "cas_limite": false}`

*Outil pédagogique : il ne remplace pas l'avis d'un médecin.*
