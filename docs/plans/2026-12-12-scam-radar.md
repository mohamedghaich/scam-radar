# Scam Radar Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a spam/phishing SMS detector trained on English UCI data, evaluated on English + French, with a visual Streamlit app.

**Architecture:** `src/` holds pure functions: preprocessing, red flags, models, explanation. A `train_eval.py` script, mirrored by a notebook, trains models A and B, then writes `models/*.joblib` and `reports/` (metrics.json, predictions.csv, PNGs). `app.py` only loads those artifacts.

**Tech Stack:** Python 3.12, pandas, scikit-learn, sentence-transformers (paraphrase-multilingual-MiniLM-L12-v2, CPU), regex, Streamlit, Plotly, pytest.

**Spec:** `docs/design.md` (team version: `docs/plan-equipe.md`)

## Global Constraints
- CPU only, Windows, venv at `scam-radar/.venv`.
- Train **only** on UCI, deduplicated, stratified 80/20 split, `random_state=42`.
- The challenge set is fictitious and never used for training.
- Red flags never change a prediction.
- UI text in French.

## Review Focus
- Empty or whitespace-only input → the app shows a hint and does not crash (`analyze("")`).
- A message of only a URL or emojis → valid probability, no crash in occlusion explanation.
- A very long message (>100 words) → occlusion explanation stays fast (cap the number of tokens explained).
- Text with accents (é, à) → tokenization keeps them (`"bloqué"` is one token).
- Embedding model not downloaded yet → clear error message in the app, not a stack trace.

---

### Task 1: Setup + data
**Files:** `requirements.txt`, `data/sms_uci.tsv` (copied from the TP), `data/challenge_set.csv`, `src/data.py`, `tests/test_data.py`
**Produces:**
- `load_uci() -> DataFrame[text,label]` (deduplicated, label ∈ {ham, spam})
- `split_uci(df) -> (train, test)`
- `load_challenge() -> DataFrame[text,label,lang,category,note]`

- [ ] Tests:
  - no duplicate texts;
  - spam rate between 0.10 and 0.16;
  - the split is stratified;
  - the challenge set has ≥40 FR, ≥25 EN, both labels per language.
- [ ] Implement, then run pytest → PASS.

### Task 2: Preprocessing + red flags
**Files:** `src/preprocess.py`, `src/redflags.py`, `tests/test_preprocess.py`
**Produces:**
- `normalize(text) -> str`: lowercase, URL → `<url>`, phone → `<phone>`, money → `<money>`
- `tokenize(text) -> list[str]`: words, accents kept
- `detect_flags(text) -> list[Flag(name, label_fr, matches)]`

- [ ] Tests:
  - `normalize("Win £1000 at bit.ly/x")` contains `<money>` and `<url>`;
  - `tokenize("colis bloqué")` returns `["colis", "bloqué"]`;
  - flags on a FR/EN sample include `short_link`, `urgency`, `money`, `credentials`;
  - `detect_flags("")` returns `[]`.

### Task 3: Models + explanation
**Files:** `src/models.py`, `src/explain.py`, `tests/test_models.py`
**Produces:**
- `build_tfidf_model() -> Pipeline`: word 1-2 grams + char_wb 2-5, LR with `class_weight="balanced"`
- `EmbeddingModel` (fit, predict_proba; encoder loaded lazily)
- `explain(model, text, max_tokens=60) -> list[(token, weight)]`: occlusion (prob(text) − prob(text without the token))

- [ ] Tests on tiny toy data:
  - both models fit and predict probabilities in [0, 1];
  - `explain` returns one weight per token;
  - the spammy token has the largest weight;
  - the empty string returns `[]`.

### Task 4: Train + evaluate
**Files:** `train_eval.py`, `notebooks/train_eval.ipynb`, outputs in `models/` and `reports/`

- [ ] Run once to produce:
  - `models/tfidf.joblib` and `models/embed.joblib`;
  - `reports/metrics.json`: per model × {uci_test, challenge_en, challenge_fr}, with P/R/F1, PR-AUC, accuracy and confusion matrix;
  - `reports/predictions.csv`;
  - `reports/top_words.json`;
  - PR curves as PNG.
- [ ] Check that metrics exist for all 6 combinations, then save the numbers.

### Task 5: Streamlit app
**Files:** `app.py`
- [ ] Tab **Analyser**:
  - example buttons;
  - Plotly gauge per model;
  - highlighted tokens;
  - flag badges.
- [ ] Tab **Piéger**:
  - editable message, live probabilities;
  - history kept in `st.session_state`.
- [ ] Tab **Résultats & erreurs**:
  - metrics table, confusion matrices, PR curves, top words;
  - error explorer with filters.
- [ ] Verify in the browser: an EN spam, a FR spam, an empty input and an adversarial input.
