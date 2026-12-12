# 🛡️ Scam Radar — Spam & Phishing Message Detection (Projet 7, NLP)

GHAICH Mohamed · GHOUICHAT Mouad · BELLA Abdellah — Master Science et Ingénierie de données

**Idée :** on entraîne un détecteur **uniquement sur des SMS anglais** (UCI, 2012), puis on teste s'il reconnaît des **arnaques françaises d'aujourd'hui**. On compare deux approches :

| | Représentation | Classifieur |
|---|---|---|
| **A** | TF-IDF (mots 1-2 grammes + n-grammes de caractères 2-5) | Régression logistique |
| **B** | Embeddings multilingues `paraphrase-multilingual-MiniLM-L12-v2` (gelés) | Régression logistique |

## Installation

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Le plus simple

1. Installer Python 3.12 si ce n'est pas déjà fait.
2. Double-cliquer sur **`lancer_app.bat`**.
   - Au premier lancement, il crée un `.venv`, installe les dépendances et télécharge le modèle MiniLM (~470 Mo). Comptez quelques minutes.
   - Ensuite, le site s'ouvre sur http://localhost:8000.
3. Garder la fenêtre ouverte pendant l'utilisation : la fermer arrête le site.

Sur le PC de Mohamed, le script utilise `D:\scam-radar-env`, parce que le disque C: est plein.

## À la main


```powershell
.venv\Scripts\python train_eval.py
```

Cette commande entraîne les modèles puis écrit les résultats dans `models/` et `reports/`. Au premier lancement, elle télécharge aussi le modèle MiniLM (~470 Mo).

```powershell
.venv\Scripts\python server.py
```

Cette commande ouvre le site sur http://localhost:8000. Une ancienne version Streamlit reste disponible : `streamlit run app_streamlit.py`.

```powershell
.venv\Scripts\python -m pytest -q
```

Cette commande lance les tests.

## Contenu

```
data/sms_uci.tsv            UCI SMS Spam Collection (copie fournie dans les TPs du cours)
data/challenge_set.csv      98 messages FICTIFS EN/FR (jamais utilisés à l'entraînement)
src/preprocess.py           normalisation (<url>, <money>, <phone>), tokenisation
src/redflags.py             indices suspects par règles (affichés, sans effet sur la prédiction)
src/models.py               modèles A et B, mots les plus informatifs
src/explain.py              explication par occlusion (influence de chaque mot)
train_eval.py               entraînement + évaluation + figures
notebooks/train_eval.ipynb  même analyse, version notebook, avec l'analyse d'erreurs
server.py                   serveur web FastAPI (API /api/analyze, /api/score, /api/results)
web/                        site : index.html, style.css, app.js
app_streamlit.py            ancienne version Streamlit
reports/                    metrics.json, predictions.csv, top_words.json, figures PNG
```

## Données

- **UCI SMS Spam Collection** : Almeida, T.A., Gómez Hidalgo, J.M. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* ACM DocEng. https://archive.ics.uci.edu/dataset/228/sms+spam+collection
  - 5 574 messages, dont 5 158 uniques après dédoublonnage, et ~13 % de spam.
  - Split stratifié 80/20, `random_state=42`.
- **Challenge set** : messages inventés par l'équipe.
  - Contenu : arnaques modernes (colis, banque, emploi, crypto, proche en détresse…), messages légitimes « pièges » (OTP, notifications bancaires, amis « urgent ») et cas camouflés (leetspeak, lettres espacées, emojis).
  - 98 messages au total : 74 dans le lot v1, puis 24 « cas difficiles » dans le lot v2.
  - Le lot v2 (colonne `batch`) a été **ajouté après la 1re évaluation** pour exposer un biais (voir ci-dessous).
  - **Limite :** il est petit, donc ses chiffres sont indicatifs, pas une preuve statistique.

## Résultats (F1 de la classe spam, seuil 0,5)

| Jeu de test | A — TF-IDF | B — Embeddings | A sans jetons (ablation) |
|---|---|---|---|
| UCI test (EN, 1 032) | **0,957** | 0,903 | 0,941 |
| Challenge EN (33) | **0,824** | 0,778 | 0,560 |
| Challenge FR (65) | **0,778** | 0,765 | 0,244 |
| Cas difficiles (32) | 0,412 | 0,625 | **0,696** |

**Ce qu'on en tire :**
- **Anglais :** A est le meilleur.
- **Français :** A et B sont proches, mais A s'appuie surtout sur les jetons `<url>`/`<money>`/`<phone>`, qui ne dépendent pas de la langue. Sans ces jetons, son recall en français tombe à 0,14.
- **Cas difficiles** (arnaque sans lien ni montant, message légitime avec lien ou montant) :
  - A s'effondre.
  - B dépend moins de ces indices : sur les 9 arnaques françaises sans lien ni montant, il en détecte 5, contre 4 pour l'ablation et 3 pour A. Il fait toutefois encore des fausses alertes.
  - L'ablation a le meilleur F1 ici parce qu'elle ne produit aucune fausse alerte, mais elle rate la plupart des arnaques en français.
  - Les effectifs sont petits : ce sont des tendances, pas des preuves.
- **Accuracy trompeuse :** un modèle qui répond toujours « ham » obtient 87,6 % d'accuracy sur UCI test.
