"""Scam Radar — application de démo (Streamlit).

Lancer :  streamlit run app.py   (après : python train_eval.py)
"""
import html
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn import metrics

from src.explain import explain
from src.models import spam_proba
from src.redflags import detect_flags

ROOT = Path(__file__).resolve().parent
MODEL_LABELS = {"tfidf": "A · TF-IDF + LR", "embed": "B · Embeddings multilingues + LR"}
MODEL_SUB = {"tfidf": "mots & n-grammes de caractères", "embed": "MiniLM multilingue (sens de la phrase)"}
DATASET_LABELS = {"uci_test": "UCI test (EN)", "challenge_en": "Challenge EN", "challenge_fr": "Challenge FR",
                  "challenge_hard": "Cas difficiles"}
ALL_MODELS = {**MODEL_LABELS, "tfidf_nocue": "A sans jetons (ablation)"}
COLORS = {"tfidf": "#d1495b", "embed": "#00798c", "tfidf_nocue": "#9aa0a6"}
RED, GREEN, INK = "#d1495b", "#2a9d8f", "#1d2433"

EXAMPLES = {
    "🇫🇷 Colis bloqué": "Votre colis est bloqué au centre de tri. Payez 12 DH de frais de douane ici : bit.ly/colis-ma24",
    "🇫🇷 Banque — code": "Votre banque : votre accès sera bloqué aujourd'hui. Envoyez-nous le code reçu par SMS pour le maintenir.",
    "🇫🇷 Faux emploi": "Recrutement : travail à domicile, 800 DH par jour, sans expérience. Contactez-nous sur WhatsApp au 06 12 34 56 78",
    "🇬🇧 Classic spam": "WINNER!! You have been selected to receive a £900 prize reward! To claim call 09061701461. Valid 12 hours only.",
    "🇬🇧 Delivery scam": "Your parcel could not be delivered due to an unpaid customs fee of $1.99. Pay now: parcel-track-help.com",
    "🪤 OTP légitime": "Votre code de vérification est 482913. Ne le communiquez à personne.",
    "🪤 Ami « urgent »": "Urgent : rappelle-moi quand tu peux, on doit finir les slides du projet avant ce soir !",
    "🪤 Leetspeak": "FR33 PR1ZE!!! U hav b33n ch0sen, txt W1N to 80888 n0w",
}

st.set_page_config(page_title="Scam Radar", page_icon="🛡️", layout="wide")

st.markdown(f"""
<style>
.block-container {{padding-top: 2rem; max-width: 1250px;}}
.hero h1 {{font-size: 2.3rem; margin-bottom: 0; color: {INK};}}
.hero p {{color: #5b6475; margin-top: .2rem; font-size: 1.02rem;}}
.card {{border: 1px solid #e6e8ee; border-radius: 14px; padding: 1rem 1.2rem; background: #fff;}}
.verdict {{display:inline-block; padding: .25rem .8rem; border-radius: 999px; font-weight: 700; color: #fff; letter-spacing: .03em;}}
.model-title {{font-weight: 700; font-size: 1.05rem; color: {INK}; margin-bottom: 0;}}
.model-sub {{color: #7a8394; font-size: .85rem; margin-top: 0;}}
.hl {{line-height: 2.1; font-size: 1.02rem;}}
.hl span {{padding: .12rem .28rem; border-radius: 6px; margin: 0 .05rem;}}
.flag {{display:inline-block; background:#fff4e5; border:1px solid #f4c27a; color:#8a4b00; border-radius: 999px;
        padding:.2rem .7rem; margin: .2rem .3rem .2rem 0; font-size:.9rem;}}
.flag small {{color:#a8743a;}}
.legend span {{padding:.1rem .45rem; border-radius:6px; font-size:.85rem;}}
.muted {{color:#7a8394; font-size:.88rem;}}
</style>
""", unsafe_allow_html=True)


# ---------- chargement ----------
@st.cache_resource(show_spinner="Chargement des modèles…")
def load_models():
    models, errors = {}, {}
    for key in MODEL_LABELS:
        path = ROOT / "models" / f"{key}.joblib"
        if not path.exists():
            errors[key] = "modèle absent : lancez d'abord `python train_eval.py`"
            continue
        try:
            m = joblib.load(path)
            spam_proba(m, ["warm-up"])  # charge l'encodeur pour B
            models[key] = m
        except Exception as exc:  # ex. encodeur non téléchargé, pas d'internet
            errors[key] = f"{type(exc).__name__}: {exc}"
    return models, errors


@st.cache_data
def load_reports():
    rep = ROOT / "reports"
    if not (rep / "predictions.csv").exists():
        return None, None, None
    preds = pd.read_csv(rep / "predictions.csv").fillna({"note": ""})
    summary = json.loads((rep / "metrics.json").read_text(encoding="utf-8"))
    tw = json.loads((rep / "top_words.json").read_text(encoding="utf-8"))
    return preds, summary, tw


models, model_errors = load_models()
preds, summary, top_w = load_reports()


@st.cache_data(show_spinner=False, max_entries=500)
def proba(key: str, text: str) -> float:
    return float(spam_proba(models[key], [text])[0])


@st.cache_data(show_spinner=False, max_entries=200)
def explain_cached(key: str, text: str):
    return explain(models[key], text)


# ---------- helpers ----------
def gauge(p: float, threshold: float) -> go.Figure:
    color = RED if p >= threshold else GREEN
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(p * 100, 1), number={"suffix": " %", "font": {"size": 34, "color": color}},
        gauge={"axis": {"range": [0, 100], "tickwidth": 0, "tickcolor": "#ccc"},
               "bar": {"color": color, "thickness": .3},
               "bgcolor": "#f3f4f7", "borderwidth": 0,
               "threshold": {"line": {"color": INK, "width": 3}, "thickness": .8, "value": threshold * 100}}))
    fig.update_layout(height=150, margin=dict(l=25, r=25, t=10, b=0))
    return fig


def highlight(weights: list[tuple[str, float]]) -> str:
    if not weights:
        return ""
    scale = max(0.05, max(abs(w) for _, w in weights))
    out = []
    for tok, w in weights:
        a = min(1.0, abs(w) / scale) * 0.75
        rgb = "209,73,91" if w > 0 else "42,157,143"
        tip = f"{'+' if w >= 0 else ''}{w * 100:.1f} pts"
        style = f"background: rgba({rgb},{a:.2f});" if a > 0.06 else ""
        out.append(f'<span style="{style}" title="{tip}">{html.escape(tok)}</span>')
    return '<div class="hl">' + " ".join(out) + "</div>"


def verdict_badge(p: float, threshold: float) -> str:
    if p >= threshold:
        return f'<span class="verdict" style="background:{RED}">SPAM / ARNAQUE</span>'
    return f'<span class="verdict" style="background:{GREEN}">LÉGITIME</span>'


def flags_html(text: str) -> str:
    flags = detect_flags(text)
    if not flags:
        return '<span class="muted">Aucun indice suspect détecté par les règles.</span>'
    return "".join(
        f'<span class="flag">⚑ {f.label_fr} <small>· {html.escape(", ".join(f.matches[:3]))}</small></span>'
        for f in flags)


def compute_metrics(df: pd.DataFrame, thr: float) -> dict:
    y = (df.label == "spam").astype(int)
    pred = (df.proba_spam >= thr).astype(int)
    return {"Precision": metrics.precision_score(y, pred, zero_division=0),
            "Recall": metrics.recall_score(y, pred, zero_division=0),
            "F1": metrics.f1_score(y, pred, zero_division=0),
            "PR-AUC": metrics.average_precision_score(y, df.proba_spam),
            "Accuracy": metrics.accuracy_score(y, pred)}


# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### ⚙️ Réglages")
    threshold = st.slider("Seuil de décision (spam si P ≥ seuil)", 0.05, 0.95, 0.50, 0.05,
                          help="Plus bas : on rate moins d'arnaques mais plus de fausses alertes.")
    st.markdown("---")
    st.markdown("### 🧭 Pipeline")
    st.markdown("""
1. **Texte** du SMS
2. **Prétraitement** : minuscules, liens → `<url>`, montants → `<money>`, numéros → `<phone>`
3. **Représentation**
   - A : TF-IDF (mots + n-grammes de caractères)
   - B : embeddings multilingues MiniLM
4. **Modèle** : régression logistique
5. **Sortie** : probabilité + explication par occlusion + red flags (règles)
""")
    st.markdown("---")
    st.markdown("### 📚 Données")
    st.markdown("""
- **UCI SMS Spam Collection** (Almeida & Hidalgo, 2011) — SMS **anglais**, seul jeu d'entraînement.
- **Challenge set** : 98 messages **fictifs** EN/FR écrits par l'équipe, jamais vus à l'entraînement.
""")
    st.caption("Projet 7 — NLP · GHAICH · GHOUICHAT · BELLA")


# ---------- header ----------
st.markdown("""
<div class="hero">
  <h1>🛡️ Scam Radar</h1>
  <p>Détection de spam & phishing dans les SMS. Entraîné <b>uniquement sur des SMS anglais</b> —
  est-ce qu'il reconnaît une arnaque <b>en français</b> ?</p>
</div>""", unsafe_allow_html=True)

for key, err in model_errors.items():
    st.error(f"Modèle {MODEL_LABELS[key]} indisponible — {err}")
if not models:
    st.stop()

tab1, tab2, tab3 = st.tabs(["🔍 Analyser un message", "🎯 Piéger le modèle", "📊 Résultats & erreurs"])

# ======================= TAB 1 =======================
with tab1:
    if "msg" not in st.session_state:
        st.session_state.msg = EXAMPLES["🇫🇷 Colis bloqué"]

    st.markdown("**Exemples** — cliquez pour charger (🪤 = cas piège)")
    cols = st.columns(4)
    for i, (name, txt) in enumerate(EXAMPLES.items()):
        if cols[i % 4].button(name, use_container_width=True, key=f"ex{i}"):
            st.session_state.msg = txt

    text = st.text_area("Message à analyser", key="msg", height=110,
                        placeholder="Collez ici un SMS…")

    if not text.strip():
        st.info("✍️ Collez ou écrivez un message pour lancer l'analyse.")
    else:
        cols = st.columns(len(models))
        for col, (key, model) in zip(cols, models.items()):
            with col:
                with st.container(border=True):
                    p = proba(key, text)
                    st.markdown(f'<p class="model-title">{MODEL_LABELS[key]}</p>'
                                f'<p class="model-sub">{MODEL_SUB[key]}</p>', unsafe_allow_html=True)
                    st.plotly_chart(gauge(p, threshold), use_container_width=True, key=f"g_{key}")
                    st.markdown(verdict_badge(p, threshold), unsafe_allow_html=True)
                    st.markdown("**Pourquoi ?** mots qui poussent vers spam / vers légitime")
                    with st.spinner("Calcul de l'influence de chaque mot…"):
                        w = explain_cached(key, text)
                    st.markdown(highlight(w), unsafe_allow_html=True)
                    top = sorted(w, key=lambda x: -abs(x[1]))[:4]
                    st.caption(" · ".join(f"{t} ({'+' if v >= 0 else ''}{v * 100:.0f} pts)" for t, v in top if abs(v) > 0.005)
                               or "Aucun mot n'a d'influence notable.")

        st.markdown('<div class="legend muted">Légende : <span style="background:rgba(209,73,91,.55)">pousse vers spam</span> '
                    '<span style="background:rgba(42,157,143,.55)">pousse vers légitime</span> — '
                    'influence = baisse de probabilité quand on retire le mot (survolez un mot).</div>',
                    unsafe_allow_html=True)
        st.markdown("#### ⚑ Indices suspects (règles linguistiques)")
        st.markdown(flags_html(text), unsafe_allow_html=True)
        st.caption("Les règles sont indépendantes des modèles : elles aident l'utilisateur à comprendre, "
                   "mais ne changent pas la prédiction.")

# ======================= TAB 2 =======================
LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "A": "4", "E": "3", "I": "1", "O": "0", "S": "5"})
TRICKS = {
    "🔢 Leetspeak": lambda t: t.translate(LEET),
    "↔️ Espacer les lettres": lambda t: re.sub(r"\b(\w{4,})\b", lambda m: " ".join(m.group(1)), t, count=3),
    "🔗 Retirer les liens": lambda t: re.sub(r"\S*\.(?:ly|com|net|org|top|info|biz|pro|click|fr|ma)\S*", "", t).strip(),
    "🔡 Tout en minuscules": lambda t: t.lower(),
    "😊 Ajouter « bisous »": lambda t: t + " bisous, à demain 😊",
}

with tab2:
    st.markdown("Partez d'une arnaque et modifiez-la pour **faire tomber la probabilité sous le seuil**. "
                "Quel modèle résiste le mieux ?")
    if "trap" not in st.session_state:
        st.session_state.trap = EXAMPLES["🇬🇧 Classic spam"]
        st.session_state.history = []

    c1, c2 = st.columns([2, 1])
    with c2:
        starts = [k for k in EXAMPLES if not k.startswith("🪤")]
        start = st.selectbox("Point de départ", starts, index=starts.index("🇬🇧 Classic spam"))
        if st.button("↺ Recommencer avec ce message", use_container_width=True):
            st.session_state.trap = EXAMPLES[start]
            st.session_state.history = []
        st.markdown("**Astuces automatiques**")
        for name, fn in TRICKS.items():
            if st.button(name, use_container_width=True, key=f"t_{name}"):
                st.session_state.trap = fn(st.session_state.trap)
    with c1:
        trap = st.text_area("Message modifié", key="trap", height=130)

    if trap.strip():
        probs = {k: proba(k, trap) for k in models}
        hist = st.session_state.history
        if not hist or hist[-1]["message"] != trap:
            hist.append({"message": trap, **probs})
        mcols = st.columns(len(probs))
        for col, (k, p) in zip(mcols, probs.items()):
            delta = (p - hist[0][k]) * 100 if len(hist) > 1 else None
            col.metric(MODEL_LABELS[k], f"{p * 100:.1f} %", None if delta is None else f"{delta:+.1f} pts",
                       delta_color="inverse")
            col.markdown("🎉 **Piégé !** (sous le seuil)" if p < threshold else "🛡️ Toujours détecté", unsafe_allow_html=True)

        if len(hist) > 1:
            fig = go.Figure()
            for k, color in (("tfidf", RED), ("embed", "#00798c")):
                if k in probs:
                    fig.add_trace(go.Scatter(y=[h[k] * 100 for h in hist], mode="lines+markers",
                                             name=MODEL_LABELS[k], line=dict(color=color, width=3)))
            fig.add_hline(y=threshold * 100, line_dash="dash", line_color=INK, annotation_text="seuil")
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="P(spam) %",
                              xaxis_title="tentative", yaxis_range=[0, 100], legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig, use_container_width=True)
            with st.expander("Historique des tentatives"):
                st.dataframe(pd.DataFrame(hist).rename(columns=MODEL_LABELS), use_container_width=True)

# ======================= TAB 3 =======================
with tab3:
    if preds is None:
        st.warning("Pas encore de résultats : lancez `python train_eval.py`.")
        st.stop()

    st.markdown(f"Métriques recalculées au **seuil = {threshold:.2f}** (modifiable dans la barre latérale). "
                "Classe positive = **spam**.")
    rows = []
    for (k, d), g in preds.groupby(["model", "dataset"]):
        rows.append({"Modèle": ALL_MODELS.get(k, k), "Jeu de test": DATASET_LABELS.get(d, d), "n": len(g),
                     **{m: round(v, 3) for m, v in compute_metrics(g, threshold).items()}})
    table = pd.DataFrame(rows)
    order = list(DATASET_LABELS.values())
    morder = list(ALL_MODELS.values())
    table["_o"] = table["Jeu de test"].map(order.index)
    table["_m"] = table["Modèle"].map(morder.index)
    table = table.sort_values(["_o", "_m"]).drop(columns=["_o", "_m"])
    st.dataframe(table.style.background_gradient(subset=["F1", "Recall", "Precision", "PR-AUC"], cmap="RdYlGn", vmin=0, vmax=1)
                 .format(precision=3), use_container_width=True, hide_index=True, height=35 * (len(table) + 1) + 3)

    base = summary.get("baseline_all_ham_accuracy_uci_test")
    if base:
        st.info(f"⚠️ **Le piège de l'accuracy** : un « modèle » qui répond toujours *légitime* obtient "
                f"**{base * 100:.1f} %** d'accuracy sur UCI test… et ne détecte **aucun** spam. "
                "D'où l'usage de la precision, du recall, du F1 et de la PR-AUC.")

    st.success("""**Ce qu'on a appris**
- **En anglais (UCI)**, le TF-IDF (A) est le meilleur : les mots du spam de 2012 sont très typiques.
- **En français**, A et B ont des scores proches… mais A « triche » : sans les jetons `<url>`/`<money>`/`<phone>`
  (ablation, en gris), son recall en français s'effondre. Il repère *un lien ou un montant*, pas le sens du message.
- **Cas difficiles** (arnaque sans lien ni montant, message légitime avec lien ou montant) : A est le plus mauvais,
  piégé par les liens et montants. B est moins dépendant de ces indices (arnaques FR sans lien détectées : 5/9 pour B,
  4/9 pour l'ablation, 3/9 pour A), mais fait encore des fausses alertes. L'ablation n'en fait aucune ici, mais rate
  la plupart des arnaques françaises en général : aucun modèle ne suffit seul. Effectifs petits → tendances, pas preuves.
- ⚠️ Challenge set petit et écrit par nous ; les cas difficiles (lot v2) ont été ajoutés **après** une 1re évaluation pour exposer ce biais.""")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### F1 par jeu de test")
        fig = go.Figure()
        for k, color in COLORS.items():
            t = table[table["Modèle"] == ALL_MODELS[k]]
            fig.add_trace(go.Bar(x=t["Jeu de test"], y=t["F1"], name=ALL_MODELS[k], marker_color=color,
                                 text=t["F1"].round(2), textposition="outside"))
        fig.update_layout(barmode="group", height=360, yaxis_range=[0, 1.12], margin=dict(l=10, r=10, t=60, b=10),
                          legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("##### Courbes precision–recall")
        dsel = st.radio("Jeu", list(DATASET_LABELS), format_func=DATASET_LABELS.get, horizontal=True, key="pr_ds")
        fig = go.Figure()
        for k, color in COLORS.items():
            g = preds[(preds.model == k) & (preds.dataset == dsel)]
            if g.empty:
                continue
            pr, rc, _ = metrics.precision_recall_curve((g.label == "spam").astype(int), g.proba_spam)
            fig.add_trace(go.Scatter(x=rc, y=pr, name=ALL_MODELS[k], line=dict(color=color, width=3,
                                     dash="dot" if k == "tfidf_nocue" else "solid")))
        fig.update_layout(height=290, xaxis_title="Recall", yaxis_title="Precision", yaxis_range=[0, 1.05],
                          margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Matrices de confusion")
    cm_cols = st.columns(4)
    for col, d in zip(cm_cols, DATASET_LABELS):
        with col:
            st.markdown(f"**{DATASET_LABELS[d]}**")
            for k in MODEL_LABELS:
                g = preds[(preds.model == k) & (preds.dataset == d)]
                if g.empty:
                    continue
                pred = np.where(g.proba_spam >= threshold, "spam", "ham")
                cm = metrics.confusion_matrix(g.label, pred, labels=["ham", "spam"])
                fig = go.Figure(go.Heatmap(z=cm, x=["prédit ham", "prédit spam"], y=["vrai ham", "vrai spam"],
                                           colorscale=[[0, "#f3f4f7"], [1, "#00798c" if k == "embed" else RED]],
                                           showscale=False, text=cm, texttemplate="%{text}", textfont={"size": 18}))
                fig.update_layout(height=190, margin=dict(l=10, r=10, t=28, b=10), title=dict(text=MODEL_LABELS[k], font=dict(size=12)),
                                  yaxis_autorange="reversed")
                st.plotly_chart(fig, use_container_width=True, key=f"cm_{d}_{k}")

    st.markdown("##### Mots les plus informatifs (coefficients du modèle A)")
    c1, c2 = st.columns(2)
    for col, cls, color in ((c1, "spam", RED), (c2, "ham", GREEN)):
        words = top_w[cls][:15][::-1]
        fig = go.Figure(go.Bar(x=[abs(v) for _, v in words], y=[w for w, _ in words], orientation="h", marker_color=color))
        fig.update_layout(height=420, title=f"→ {cls}", margin=dict(l=10, r=10, t=35, b=10))
        col.plotly_chart(fig, use_container_width=True)

    st.markdown("##### 🔎 Explorateur d'erreurs")
    f1, f2, f3 = st.columns(3)
    m_sel = f1.selectbox("Modèle", list(ALL_MODELS), format_func=ALL_MODELS.get)
    d_sel = f2.selectbox("Jeu", list(DATASET_LABELS), format_func=DATASET_LABELS.get, index=2)
    e_sel = f3.selectbox("Type d'erreur", ["Toutes", "Fausses alertes (ham → spam)", "Arnaques manquées (spam → ham)"])
    g = preds[(preds.model == m_sel) & (preds.dataset == d_sel)].copy()
    g["prédit"] = np.where(g.proba_spam >= threshold, "spam", "ham")
    err = g[g["prédit"] != g.label]
    if e_sel.startswith("Fausses"):
        err = err[err.label == "ham"]
    elif e_sel.startswith("Arnaques"):
        err = err[err.label == "spam"]
    st.caption(f"{len(err)} erreur(s) sur {len(g)} messages")
    st.dataframe(err[["text", "label", "prédit", "proba_spam", "category", "note", "batch"]]
                 .rename(columns={"text": "message", "label": "vrai", "proba_spam": "P(spam)", "category": "catégorie"})
                 .sort_values("P(spam)"),
                 use_container_width=True, hide_index=True,
                 column_config={"P(spam)": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                "message": st.column_config.TextColumn(width="large")})
