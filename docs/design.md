# Scam Radar — Design (Projet 7 : Spam and Phishing Message Detection)

Équipe : GHAICH Mohamed, GHOUICHAT Mouad, BELLA Abdellah — date de l'en-tête du sujet : 15/12/2026 (supposée être la présentation).

## 1. Intention

Construire un détecteur de spam/phishing pour messages courts (SMS) qui :
- va **au-delà du TP 5.1.1** du cours (le prof y fait déjà UCI SMS Spam + TF-IDF + NB/SVM) ;
- raconte une histoire claire à l'oral : *« On a entraîné uniquement sur des SMS anglais de 2012. Est-ce que ça détecte une arnaque française de 2026 ? »* ;
- reste simple, rapide à construire (≈ 2 jours), tourne sur CPU.

## 2. Objectifs / non-objectifs / anti-objectifs

**Objectifs**
- Classifier un message en `ham` / `spam` avec une probabilité, en **anglais et en français**.
- Comparer deux approches avec des métriques adaptées au déséquilibre de classes.
- Mettre en évidence les **indices linguistiques suspects** dans l'app (mots surlignés + red flags).
- Analyser les **fausses alertes et détections manquées** avec exemples.

**Non-objectifs**
- Darija (écarté par l'équipe).
- Analyse des URL réelles (pas de requête réseau vers les liens).
- Fine-tuning de transformers (DistilBERT, etc.) : trop lent sur CPU pour le délai.
- Slides de la présentation : à faire après l'app (hors de ce design).

**Anti-objectifs** (échec même si ça « marche »)
- Un projet qui n'est que le TP du prof recopié.
- Annoncer des chiffres sur le français comme s'ils étaient statistiquement solides (le challenge set est petit : le dire).
- Une app qui donne un verdict sans expliquer pourquoi.

## 3. Données

1. **UCI SMS Spam Collection** (Almeida & Hidalgo, 2011) — 5 574 SMS anglais, 13 % spam. Copie locale déjà fournie dans les TPs : `Chapter-5_TPs/smsspamcollection.tsv` (colonnes `label, message, length, punct`). Citer le dataset dans le rapport et l'app.
   - Split stratifié 80/20, `random_state=42`. Dédoublonnage avant split (UCI contient des doublons exacts, sinon fuite train→test).
2. **Challenge set fait main** — `data/challenge_set.csv`, ≈ 80 messages **fictifs écrits par l'équipe** (aucune donnée réelle) :
   - colonnes : `text, label (ham/spam), lang (en/fr), category, note`
   - ~50 FR + ~30 EN ; dans chaque langue ~moitié spam, ~moitié ham.
   - catégories spam : colis bloqué, banque/carte suspendue, faux emploi, crypto/investissement, gain/loterie, faux remboursement impôts/CNSS.
   - catégories ham « pièges » : vrais messages de banque/livreur légitimes, codes OTP, promo d'un vrai commerçant, messages entre amis avec « urgent », « gratuit », liens.
   - quelques cas adversariaux : `FR33 PR1ZE`, mots coupés `c a d e a u`, emojis.
   - **Jamais utilisé pour l'entraînement** : uniquement évaluation et démo.

## 4. Pipeline NLP

`texte → prétraitement → représentation → modèle → probabilité + explication`

- **Prétraitement** (léger, commun) : minuscules, normalisation des URL → token `<URL>`, numéros de téléphone → `<PHONE>`, montants → `<MONEY>`. Pas de stemming pour B (les embeddings gèrent la forme brute).
- **Modèle A — TF-IDF + Logistic Regression** (ch. 4–5 du cours)
  `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)` + mots, plus `char_wb` n-grams (2–5) pour résister à l'obfuscation (`FR33`). `LogisticRegression(class_weight="balanced")`.
- **Modèle B — Embeddings multilingues + Logistic Regression**
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (gelé, CPU) → vecteur 384-d → `LogisticRegression(class_weight="balanced")`.
  Argument : l'espace d'embeddings aligne les langues, donc un classifieur entraîné en anglais transfère au français (transfert zero-shot cross-lingue).
- **Red flags par règles** (indépendants du modèle, ch. 3 Matchers) : regex + spaCy `Matcher` pour liens courts (bit.ly…), urgence (« urgent », « dernier délai », « within 24h »), argent/gain, demande de code/mot de passe/coordonnées bancaires, numéro surtaxé, MAJUSCULES excessives. Affichés à côté du verdict ; **ne modifient pas** la prédiction (sinon on ne peut plus évaluer les modèles proprement).

## 5. Évaluation

Sur **UCI test (EN)** et sur **challenge set (FR et EN séparément)**, pour A et B :
- precision, recall, F1 de la classe spam ; PR-AUC ; matrice de confusion. (L'accuracy seule est trompeuse à 13 % de spam : le montrer.)
- seuil par défaut 0,5 ; montrer la courbe precision–recall et dire quel seuil on choisirait (une fausse alerte sur un message de banque légitime coûte moins qu'un phishing manqué, mais trop de fausses alertes = l'utilisateur ignore l'outil).
- **Mots les plus informatifs** (coefficients de A) : top 20 spam / top 20 ham — répond à « identify informative words ».
- **Analyse d'erreurs** : lister les FP et FN de chaque modèle, les regrouper par cause (vocabulaire hors domaine, langue, obfuscation, ham qui ressemble à du spam…).
- Résultat attendu (hypothèse à vérifier, pas à présenter d'avance) : A ≈ B sur UCI EN ; A s'effondre sur FR ; B transfère partiellement.
- **Résultat réel :** l'hypothèse était fausse au départ. A tenait en français grâce aux jetons `<url>`/`<money>`. On a donc ajouté une ablation et un jeu « cas difficiles » (lot v2, ajouté après la 1re évaluation, signalé comme tel). Voir README.

Tout dans `notebooks/train_eval.ipynb`, qui sauvegarde les modèles (`models/*.joblib`) et les résultats (`reports/metrics.json`, figures PNG) que l'app relit.

## 6. Application Streamlit — « Scam Radar »

Locale (`streamlit run app.py`), 3 onglets :

1. **Analyser un message**
   - zone de texte + boutons d'exemples (EN/FR, dont cas difficiles) ;
   - pour A et B côte à côte : verdict, jauge de probabilité ;
   - **texte surligné** : chaque mot coloré selon sa contribution (rouge = pousse vers spam, vert = vers ham). Méthode unique pour les deux modèles : *occlusion* (retirer le mot, mesurer la baisse de probabilité) — simple, comparable, explicable à l'oral ;
   - liste des **red flags** détectés.
2. **Essaie de le piéger** : on part d'un spam, l'utilisateur le modifie (leet, espaces, synonymes, traduction) et voit la probabilité de A et B évoluer en direct ; historique des tentatives.
3. **Résultats & erreurs** : tableau des métriques, matrices de confusion, top mots, et explorateur des FP/FN (filtre par modèle, langue, catégorie).

```
┌ Scam Radar ───────────────────────────────────────────┐
│ [Analyser] [Piéger le modèle] [Résultats & erreurs]   │
│ ┌───────────────────────────────────────────────────┐ │
│ │ Votre colis est bloqué. Payez 12 DH: bit.ly/xx    │ │
│ └───────────────────────────────────────────────────┘ │
│  TF-IDF+LR : HAM  18 %  ▓▓░░░░░░░░                   │
│  Embeddings: SPAM 91 %  ▓▓▓▓▓▓▓▓▓░                   │
│  Votre [colis] est [bloqué]. [Payez] 12 DH: [<URL>]   │
│  ⚑ lien court  ⚑ demande de paiement  ⚑ urgence       │
└───────────────────────────────────────────────────────┘
```

## 7. Approches considérées

| Approche | Pour | Contre | Décision |
|---|---|---|---|
| TF-IDF + NB/SVM seul (= TP du prof) | trivial | rien de nouveau, anglais seulement | rejeté seul, gardé comme baseline A |
| **TF-IDF+LR vs embeddings multilingues+LR, test FR zero-shot** | histoire claire, rapide sur CPU, couvre ch. 3-5 | challenge set FR petit | **retenu** |
| Fine-tuning DistilBERT / XLM-R | meilleur score probable | GPU, temps, plus dur à expliquer | rejeté (délai) |
| LSTM Keras (ch. 7) | lien au cours | inférieur aux 2 autres sur 5k SMS, pas multilingue | rejeté ; mentionnable en perspective |
| Darija | original | pas de données, modèles faibles | écarté par l'équipe |

## 8. Contraintes

- Python 3.12 (installé), CPU uniquement, Windows. Libs : pandas, scikit-learn, sentence-transformers, spaCy (`en_core_web_sm` non requis : Matcher sur `spacy.blank`), streamlit, matplotlib, joblib.
- Le modèle MiniLM (~470 Mo) est téléchargé une fois depuis Hugging Face (à faire avant la démo, pas en direct).
- Tous les messages du challenge set sont fictifs.

## 9. Laissé au constructeur

- Liste exacte des red flags / regex et des exemples de démo.
- Mise en page et couleurs de l'app.
- Hyperparamètres (C, n-grams) : petit grid search si le temps le permet.
- Structure :
  ```
  scam-radar/
    data/ (smsspamcollection.tsv copié, challenge_set.csv)
    notebooks/train_eval.ipynb
    src/ preprocess.py, models.py, explain.py, redflags.py
    models/  reports/
    app.py  requirements.txt  README.md
  ```
