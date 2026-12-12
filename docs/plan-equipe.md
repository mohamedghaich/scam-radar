# Scam Radar — Plan du projet NLP (Projet 7 : Spam and Phishing Message Detection)

**Équipe :** GHAICH Mohamed, GHOUICHAT Mouad, BELLA Abdellah
**Date limite :** 15 décembre 2026
**Statut :** implémenté (12/12) — voir `README.md` pour les résultats

---

## 1. L'idée en une phrase

> On entraîne un détecteur de spam **uniquement sur des SMS anglais de 2012**, puis on teste s'il reconnaît des **arnaques françaises d'aujourd'hui** (colis bloqué, banque, faux emploi…). On compare deux approches et on montre laquelle « comprend » vraiment le message.

**Pourquoi ce choix :** le prof a déjà fait SMS Spam + TF-IDF + Naive Bayes dans le TP 5.1.1. Refaire la même chose ne suffit pas. Notre valeur ajoutée :
- le passage de l'anglais au français (zero-shot) ;
- l'explication visuelle des décisions ;
- l'analyse des erreurs.

---

## 2. Données

| Jeu de données | Contenu | Usage |
|---|---|---|
| **UCI SMS Spam Collection** (Almeida & Hidalgo, 2011) | 5 574 SMS anglais, ~13 % spam. Déjà fourni dans les TPs (`smsspamcollection.tsv`). | Entraînement + test (split stratifié 80/20, après suppression des doublons). |
| **Challenge set fait main** | 98 messages **fictifs** écrits par nous : 65 en français, 33 en anglais, moitié spam / moitié ham (lot v1 de 74 + lot v2 de 24 cas difficiles). | **Uniquement test et démo**, jamais d'entraînement. |

**Contenu du challenge set :**
- **Spam :** colis bloqué, carte bancaire suspendue, faux emploi, crypto, gain/loterie, faux remboursement.
- **Ham « pièges » :** vrais messages de banque ou de livreur, codes OTP, promos légitimes, messages entre amis contenant « urgent » ou « gratuit ».
- **Cas difficiles :** obfuscation (`FR33 PR1ZE`, `c a d e a u`), emojis.

Colonnes du fichier : `text, label, lang, category, note`.

---

## 3. Pipeline NLP

```
Texte → Prétraitement → Représentation → Modèle → Probabilité + explication
```

1. **Prétraitement :** minuscules, remplacement des liens par `<URL>`, des numéros par `<PHONE>` et des montants par `<MONEY>`.
2. **Deux modèles comparés :**

| | Modèle A — classique | Modèle B — moderne |
|---|---|---|
| Représentation | TF-IDF (mots 1-2 grammes + n-grammes de caractères) | Embeddings multilingues `paraphrase-multilingual-MiniLM-L12-v2` (pré-entraîné, non modifié) |
| Classifieur | Régression logistique | Régression logistique |
| Lien au cours | Chapitres 4 et 5 | Embeddings (chapitre 4), notion de transfert |
| Atout | Rapide, mots importants lisibles | Comprend le sens, même dans une autre langue |
| Hypothèse de départ | Bon en anglais, échoue en français | Transfère en partie au français |
| **Résultat obtenu** | Meilleur en anglais ; en français, réussit surtout grâce aux liens et montants (`<url>`, `<money>`) | Meilleur sur les cas difficiles (arnaque sans lien, message légitime avec montant) |

3. **Red flags par règles** (chapitre 3, spaCy Matcher + regex) : lien court, urgence, demande d'argent ou de code, numéro surtaxé, majuscules excessives. Ils sont **affichés à côté du verdict mais ne changent pas la prédiction**, pour garder une évaluation propre des modèles.

---

## 4. Évaluation

Elle porte sur trois jeux de test :
- **UCI test (anglais)**
- **Challenge set en français**
- **Challenge set en anglais**

**Ce qu'on mesure et montre :**
- **Métriques :** precision, recall et F1 de la classe spam, PR-AUC, matrice de confusion. On montre aussi pourquoi l'accuracy seule est trompeuse avec 13 % de spam.
- **Seuil de décision :** courbe precision-recall. Le choix est un compromis : rater une arnaque est grave, mais trop de fausses alertes et l'utilisateur ignore l'outil.
- **Mots les plus informatifs :** top 20 spam et top 20 ham, tirés des coefficients du modèle A.
- **Analyse des erreurs :** on liste les fausses alertes et les détections manquées, puis on les classe par cause :
  - langue ;
  - vocabulaire nouveau ;
  - obfuscation ;
  - message légitime qui ressemble à du spam.

**Limite assumée :** le challenge set est petit (98 messages). Les chiffres en français sont une indication, pas une preuve statistique, et on le dira à l'oral.

---

## 5. Application — Streamlit (en local)

**Onglet 1 — Analyser un message**
- On colle un message, ou on clique un exemple.
- Verdict et pourcentage de risque des modèles A et B, côte à côte.
- **Mots surlignés :** rouge s'ils poussent vers spam, vert vers ham. Méthode : on retire chaque mot et on mesure l'effet sur la probabilité.
- Liste des red flags détectés.

**Onglet 2 — Piéger le modèle**
- On part d'un spam, on le modifie (leetspeak, espaces, synonymes, traduction).
- La probabilité de chaque modèle change en direct, avec un historique des tentatives.

**Onglet 3 — Résultats & erreurs**
- Métriques, matrices de confusion et mots les plus informatifs.
- Explorateur des erreurs, filtrable par modèle, langue et catégorie.

```
┌ Scam Radar ───────────────────────────────────────────┐
│ [Analyser] [Piéger le modèle] [Résultats & erreurs]   │
│ ┌───────────────────────────────────────────────────┐ │
│ │ Votre colis est bloqué. Payez 12 DH: bit.ly/xx    │ │
│ └───────────────────────────────────────────────────┘ │
│  Modèle A (TF-IDF) : HAM  18 %  ▓▓░░░░░░░░           │
│  Modèle B (Embed.) : SPAM 91 %  ▓▓▓▓▓▓▓▓▓░           │
│  Votre [colis] est [bloqué]. [Payez] 12 DH: [<URL>]   │
│  ⚑ lien court  ⚑ demande de paiement  ⚑ urgence       │
└───────────────────────────────────────────────────────┘
```
*(Ces chiffres illustrent l'interface, ce ne sont pas des résultats.)*

**Outils :** Python, pandas, scikit-learn, sentence-transformers, spaCy, Streamlit, matplotlib. Tout tourne sur CPU, sans GPU.

---

## 6. Ce qu'on ne fait pas (et pourquoi)

| Option | Raison du rejet |
|---|---|
| Darija | Pas de données étiquetées, modèles faibles. Écarté par l'équipe. |
| Fine-tuning BERT / XLM-R | Nécessite un GPU et du temps, plus difficile à expliquer. |
| LSTM (chapitre 7) | Moins bon sur 5 000 SMS et pas multilingue. On peut le citer en perspective. |
| Analyse réelle des liens | Hors sujet NLP et risqué (ouvrir des liens d'arnaque). |

---

## 7. Répartition des tâches (proposition)

| Membre | Tâches |
|---|---|
| **Membre 1** | **Données :** préparation d'UCI, écriture du challenge set (98 messages FR/EN), statistiques descriptives. |
| **Membre 2** | **Modèles et évaluation :** modèles A et B, métriques, courbes, mots informatifs, analyse des erreurs (notebook). |
| **Membre 3** | **Application :** Streamlit (3 onglets), surlignage des mots, red flags, exemples de démo. |
| **Tous** | Slides, répétition de la démo, choix des cas difficiles à montrer. |

*Les noms sont à attribuer ensemble.*

---

## 8. Planning

| Quand | Objectif |
|---|---|
| **Sam. 12/12** | Validation du plan. Mise en place du projet, préparation d'UCI, début du challenge set. |
| **Dim. 13/12** | Modèles A et B entraînés et évalués, challenge set terminé, analyse des erreurs. |
| **Lun. 14/12** | Application complète, slides, répétition de la démo, modèles téléchargés à l'avance. |
| **Mar. 15/12** | Présentation. |

---

## 9. Points à valider par l'équipe

1. L'idée centrale : entraîner en anglais et tester en français.
2. Les deux modèles comparés (TF-IDF + régression logistique contre embeddings multilingues + régression logistique).
3. Les red flags affichés, mais sans effet sur la prédiction.
4. La répartition des tâches et le planning.
5. Le 15/12 est bien la date de la présentation.
