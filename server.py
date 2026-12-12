"""Scam Radar — serveur web (FastAPI) : sert la page web/ et une petite API autour des modèles.

Lancer :  python server.py   puis ouvrir http://localhost:8000
"""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn import metrics

from src.explain import explain
from src.models import spam_proba
from src.redflags import detect_flags

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
MODEL_KEYS = ["tfidf", "embed"]

app = FastAPI(title="Scam Radar")
MODELS = {k: joblib.load(ROOT / "models" / f"{k}.joblib") for k in MODEL_KEYS}
for m in MODELS.values():
    spam_proba(m, ["warm-up"])  # charge l'encodeur MiniLM une fois

PREDS = pd.read_csv(ROOT / "reports" / "predictions.csv").fillna({"note": ""})
SUMMARY = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
TOP_WORDS = json.loads((ROOT / "reports" / "top_words.json").read_text(encoding="utf-8"))

# Combinaison A+B (moyenne des probabilités), évaluée sur les mêmes jeux de test
_w = PREDS[PREDS.model.isin(MODEL_KEYS)].pivot_table(
    index=["dataset", "text", "label", "lang", "category", "note", "batch"], columns="model", values="proba_spam"
).reset_index()
_w["proba_spam"] = _w[MODEL_KEYS].mean(axis=1)
PREDS = pd.concat([PREDS, _w.drop(columns=MODEL_KEYS).assign(model="combined")], ignore_index=True)


class Message(BaseModel):
    text: str


@lru_cache(maxsize=512)
def _analyze(text: str) -> dict:
    out = {"models": {}}
    for k, m in MODELS.items():
        out["models"][k] = {
            "p": float(spam_proba(m, [text])[0]),
            "tokens": [[t, round(w, 4)] for t, w in explain(m, text)],
        }
    out["p"] = float(np.mean([v["p"] for v in out["models"].values()]))
    out["flags"] = [{"name": f.name, "label": f.label_fr, "matches": f.matches} for f in detect_flags(text)]
    return out


@app.post("/api/analyze")
def analyze(msg: Message):
    text = msg.text.strip()[:2000]
    if not text:
        return {"empty": True}
    return _analyze(text)


@app.post("/api/score")
def score(msg: Message):
    """Version rapide (sans explication), pour le mode « piéger »."""
    text = msg.text.strip()[:2000]
    if not text:
        return {"empty": True}
    return {k: float(spam_proba(m, [text])[0]) for k, m in MODELS.items()}


def _metrics(g: pd.DataFrame, thr: float) -> dict:
    y = (g.label == "spam").astype(int)
    pred = (g.proba_spam >= thr).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(g)),
        "precision": metrics.precision_score(y, pred, zero_division=0),
        "recall": metrics.recall_score(y, pred, zero_division=0),
        "f1": metrics.f1_score(y, pred, zero_division=0),
        "pr_auc": metrics.average_precision_score(y, g.proba_spam),
        "accuracy": metrics.accuracy_score(y, pred),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


@app.get("/api/results")
def results(threshold: float = Query(0.5, ge=0.01, le=0.99)):
    table = {}
    for (k, d), g in PREDS.groupby(["model", "dataset"]):
        table.setdefault(k, {})[d] = _metrics(g, threshold)
    ch = PREDS[PREDS.dataset.isin(["challenge_fr", "challenge_en"]) & PREDS.model.isin(MODEL_KEYS)]
    errors = []
    for _, r in ch.iterrows():
        pred = "spam" if r.proba_spam >= threshold else "ham"
        if pred != r.label:
            errors.append({"model": r.model, "lang": r.lang, "text": r.text, "label": r.label,
                           "p": round(float(r.proba_spam), 3), "category": r.category, "note": r.note,
                           "batch": r.batch})
    return {
        "threshold": threshold,
        "table": table,
        "baseline_accuracy": SUMMARY["baseline_all_ham_accuracy_uci_test"],
        "data": SUMMARY["data"],
        "top_words": {k: v[:12] for k, v in TOP_WORDS.items()},
        "errors": errors,
    }


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/reports", StaticFiles(directory=ROOT / "reports"), name="reports")
app.mount("/", StaticFiles(directory=WEB), name="web")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
