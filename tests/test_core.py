import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_challenge, load_uci, split_uci
from src.explain import explain
from src.models import build_tfidf_model, spam_proba, top_words
from src.preprocess import normalize, tokenize
from src.redflags import detect_flags


# --- données ---
def test_uci_dedup_and_rate():
    df = load_uci()
    assert df["text"].duplicated().sum() == 0
    rate = (df["label"] == "spam").mean()
    assert 0.10 < rate < 0.16


def test_split_stratified():
    tr, te = split_uci(load_uci())
    assert abs((tr.label == "spam").mean() - (te.label == "spam").mean()) < 0.01
    assert set(tr.text).isdisjoint(set(te.text))


def test_challenge_set_shape():
    ch = load_challenge()
    assert (ch.lang == "fr").sum() >= 40 and (ch.lang == "en").sum() >= 25
    for lang in ("fr", "en"):
        assert set(ch[ch.lang == lang].label) == {"ham", "spam"}


# --- prétraitement ---
def test_normalize_tokens():
    out = normalize("Win £1000 at bit.ly/x now")
    assert "<money>" in out and "<url>" in out


def test_normalize_phone_and_dh():
    out = normalize("Payez 12 DH au 06 12 34 56 78")
    assert "<money>" in out and "<phone>" in out


def test_tokenize_keeps_accents():
    assert tokenize("colis bloqué") == ["colis", "bloqué"]


# --- red flags ---
def test_flags_fr():
    names = {f.name for f in detect_flags(
        "URGENT : votre carte bancaire est suspendue, envoyez le code ici bit.ly/x avant minuit, 12 DH")}
    assert {"short_link", "urgency", "money", "credentials", "threat"} <= names


def test_flags_obfuscation():
    names = {f.name for f in detect_flags("FR33 PR1ZE!!! txt W1N to 80888")}
    assert {"obfuscation", "premium_number"} <= names


def test_flags_empty_and_benign():
    assert detect_flags("") == []
    assert detect_flags("   ") == []
    assert detect_flags("Ok je t'appelle dans 5 minutes") == []


# --- modèle + explication ---
TOY_X = ["win a free prize now", "free cash prize claim now", "claim your prize",
         "see you at lunch", "call me later", "lunch tomorrow ok"] * 3
TOY_Y = ["spam", "spam", "spam", "ham", "ham", "ham"] * 3


@pytest.fixture(scope="module")
def toy_model():
    return build_tfidf_model().fit(TOY_X, TOY_Y)


def test_tfidf_proba_range(toy_model):
    p = spam_proba(toy_model, ["free prize", "lunch later"])
    assert np.all((p >= 0) & (p <= 1)) and p[0] > p[1]


def test_explain_spammy_word(toy_model):
    exp = explain(toy_model, "hello prize friend")
    assert [t for t, _ in exp] == ["hello", "prize", "friend"]
    assert max(exp, key=lambda x: x[1])[0] == "prize"


def test_explain_edge_cases(toy_model):
    assert explain(toy_model, "") == []
    assert explain(toy_model, "   ") == []
    assert len(explain(toy_model, "🎁 bit.ly/x")) == 2
    long = " ".join(["word"] * 150)
    exp = explain(toy_model, long, max_tokens=60)
    assert len(exp) == 150 and all(w == 0.0 for _, w in exp[60:])


def test_top_words(toy_model):
    tw = top_words(toy_model, k=3)
    assert len(tw["spam"]) == 3 and tw["spam"][0][1] > 0 > tw["ham"][0][1]


# --- définition des « cas difficiles » (au cœur du résultat principal) ---
def test_struct_cue_and_hard_slice():
    import pandas as pd
    from src.data import hard_slice
    from src.preprocess import has_struct_cue
    assert has_struct_cue("Payez 12 DH ici") and has_struct_cue("voir bit.ly/x")
    assert not has_struct_cue("rappelle-moi stp")
    df = pd.DataFrame({"text": ["Répondez OUI pour gagner", "Payez 12 DH ici", "Le resto est à 150 DH", "ok à demain"],
                       "label": ["spam", "spam", "ham", "ham"]})
    assert list(hard_slice(df).text) == ["Répondez OUI pour gagner", "Le resto est à 150 DH"]
