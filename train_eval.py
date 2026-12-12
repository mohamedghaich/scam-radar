"""Entraîne les modèles A (TF-IDF+LR) et B (embeddings multilingues+LR) sur UCI (anglais),
puis les évalue sur : UCI test (EN), challenge set EN, challenge set FR.

Sorties : models/*.joblib, reports/metrics.json, reports/predictions.csv,
          reports/top_words.json, reports/*.png
Usage : python train_eval.py
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn import metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import hard_slice, load_challenge, load_uci, split_uci  # noqa: E402
from src.models import EmbeddingModel, build_tfidf_model, spam_proba, top_words  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODELS, REPORTS = ROOT / "models", ROOT / "reports"
MODEL_NAMES = {"tfidf": "A — TF-IDF + LR", "embed": "B — Embeddings multilingues + LR",
               "tfidf_nocue": "A sans jetons <url>/<money>/<phone> (ablation)"}
DATASETS = ["uci_test", "challenge_en", "challenge_fr", "challenge_hard"]


def evaluate(y_true, proba, threshold=0.5) -> dict:
    y = (np.asarray(y_true) == "spam").astype(int)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "n_spam": int(y.sum()),
        "accuracy": metrics.accuracy_score(y, pred),
        "precision": metrics.precision_score(y, pred, zero_division=0),
        "recall": metrics.recall_score(y, pred, zero_division=0),
        "f1": metrics.f1_score(y, pred, zero_division=0),
        "pr_auc": metrics.average_precision_score(y, proba),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    uci = load_uci()
    train, test = split_uci(uci)
    ch = load_challenge()
    print(f"UCI : {len(uci)} messages uniques | train {len(train)} | test {len(test)}")
    print(f"Challenge : {len(ch)} messages ({(ch.lang == 'fr').sum()} FR, {(ch.lang == 'en').sum()} EN)")

    datasets = {
        "uci_test": test.assign(lang="en", category="uci", note="", batch="uci"),
        "challenge_en": ch[ch.lang == "en"],
        "challenge_fr": ch[ch.lang == "fr"],
        "challenge_hard": hard_slice(ch),
    }
    print(f"Cas difficiles (spam sans lien/montant, ham avec) : {len(datasets['challenge_hard'])}")

    models = {"tfidf": build_tfidf_model(), "embed": EmbeddingModel(),
              "tfidf_nocue": build_tfidf_model(use_placeholders=False)}
    results, preds, timing = {}, [], {}
    for key, model in models.items():
        t0 = time.time()
        model.fit(train["text"].tolist(), train["label"].tolist())
        timing[key] = {"train_s": round(time.time() - t0, 1)}
        joblib.dump(model, MODELS / f"{key}.joblib")
        results[key] = {}
        for dname, df in datasets.items():
            t0 = time.time()
            p = spam_proba(model, df["text"].tolist())
            timing[key][f"predict_{dname}_s"] = round(time.time() - t0, 2)
            results[key][dname] = evaluate(df["label"], p)
            preds.append(pd.DataFrame({
                "model": key, "dataset": dname, "text": df["text"].values, "label": df["label"].values,
                "lang": df["lang"].values, "category": df["category"].values, "note": df["note"].values,
                "batch": df["batch"].values if "batch" in df else "uci",
                "proba_spam": p, "pred": np.where(p >= 0.5, "spam", "ham"),
            }))
        print(f"[{key}] entraîné en {timing[key]['train_s']} s")

    # Baseline « tout ham » : montre pourquoi l'accuracy seule est trompeuse
    baseline_acc = float((test["label"] == "ham").mean())

    summary = {"models": MODEL_NAMES, "results": results, "timing": timing,
               "baseline_all_ham_accuracy_uci_test": baseline_acc,
               "data": {"uci_unique": len(uci), "train": len(train), "test": len(test),
                        "challenge_fr": int((ch.lang == 'fr').sum()), "challenge_en": int((ch.lang == 'en').sum())}}
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.concat(preds).to_csv(REPORTS / "predictions.csv", index=False)
    (REPORTS / "top_words.json").write_text(
        json.dumps(top_words(models["tfidf"], k=25), indent=2, ensure_ascii=False), encoding="utf-8")

    # Tableau récapitulatif
    rows = [{"modèle": k, "jeu": d, **{m: round(v[m], 3) for m in ("precision", "recall", "f1", "pr_auc", "accuracy")}}
            for k, r in results.items() for d, v in r.items()]
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Baseline 'tout ham' sur UCI test : accuracy = {baseline_acc:.3f}")

    save_figures(pd.concat(preds))


def save_figures(preds: pd.DataFrame):
    """Figures PNG pour les slides (l'app redessine les siennes avec Plotly)."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, dname in zip(axes, DATASETS):
        for key, color in (("tfidf", "#d1495b"), ("embed", "#00798c"), ("tfidf_nocue", "#999999")):
            d = preds[(preds.model == key) & (preds.dataset == dname)]
            y = (d.label == "spam").astype(int)
            prec, rec, _ = metrics.precision_recall_curve(y, d.proba_spam)
            ap = metrics.average_precision_score(y, d.proba_spam)
            ax.plot(rec, prec, color=color, lw=2, label=f"{MODEL_NAMES[key]} (AP={ap:.2f})")
        ax.set_title(dname)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(REPORTS / "pr_curves.png", dpi=150)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, key in enumerate(["tfidf", "embed"]):
        for j, dname in enumerate(DATASETS):
            d = preds[(preds.model == key) & (preds.dataset == dname)]
            metrics.ConfusionMatrixDisplay.from_predictions(
                d.label, d.pred, labels=["ham", "spam"], ax=axes[i, j], colorbar=False, cmap="Blues")
            axes[i, j].set_title(f"{key} — {dname}", fontsize=10)
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrices.png", dpi=150)


if __name__ == "__main__":
    main()
