"""Chargement des données : UCI SMS Spam Collection + challenge set fait main."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 42


def load_uci() -> pd.DataFrame:
    """UCI SMS Spam (Almeida & Hidalgo, 2011), dédoublonné. Colonnes : text, label (ham/spam)."""
    df = pd.read_csv(DATA / "sms_uci.tsv", sep="\t")
    df = df.rename(columns={"message": "text"})[["text", "label"]]
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    # UCI contient des doublons exacts : on les retire pour éviter une fuite train -> test.
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    return df


def split_uci(df: pd.DataFrame, test_size: float = 0.2):
    """Split stratifié 80/20 reproductible."""
    train, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=SEED
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def load_challenge() -> pd.DataFrame:
    """Challenge set fictif (EN/FR), uniquement pour l'évaluation et la démo."""
    df = pd.read_csv(DATA / "challenge_set.csv")
    df["note"] = df["note"].fillna("")
    df["batch"] = df["batch"].fillna("v1")
    return df


def hard_slice(df: pd.DataFrame) -> pd.DataFrame:
    """Cas difficiles : spam SANS lien/montant/numéro, ou message légitime AVEC l'un d'eux.
    Sert à vérifier si un modèle comprend le texte ou se contente de repérer un lien / un montant."""
    from .preprocess import has_struct_cue
    cue = df["text"].map(has_struct_cue)
    return df[((df["label"] == "spam") & ~cue) | ((df["label"] == "ham") & cue)]
