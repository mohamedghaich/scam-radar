"""Prétraitement léger commun aux deux modèles."""
import re

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|top|info|biz|pro|click|xyz|fr|ma|ly|co|uk|io|me|gl|gd)\b(?:/\S*)?)",
    re.IGNORECASE,
)
MONEY_RE = re.compile(
    r"([£$€]\s?\d[\d.,]*|\b\d[\d.,\s]*\d?\s?(?:dh|dhs|mad|euros?|eur|usd|dollars?|pounds?)\b|\b\d[\d.,]*\s?[€$£])",
    re.IGNORECASE,
)
PHONE_RE = re.compile(r"(\+?\d[\d .-]{7,}\d)")
WORD_RE = re.compile(r"<\w+>|\w+", re.UNICODE)


def normalize(text: str) -> str:
    """Minuscules + remplacement des URL, montants et numéros par des jetons génériques."""
    text = str(text)
    text = URL_RE.sub(" <url> ", text)
    text = MONEY_RE.sub(" <money> ", text)
    text = PHONE_RE.sub(" <phone> ", text)
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def normalize_many(texts):
    """Version vectorisée (utilisée dans le Pipeline scikit-learn, doit être picklable)."""
    return [normalize(t) for t in texts]


def normalize_many_nocue(texts):
    """Ablation : même normalisation mais les jetons <url>/<money>/<phone> sont supprimés."""
    return [re.sub(r"\s+", " ", re.sub(r"<\w+>", " ", normalize(t))).strip() for t in texts]


def has_struct_cue(text: str) -> bool:
    """Le message contient-il un indice « structurel » indépendant de la langue (lien, montant, numéro) ?"""
    return bool(re.search(r"<url>|<money>|<phone>", normalize(text)))


def tokenize(text: str) -> list[str]:
    """Découpe en mots (accents conservés, jetons <url>/<money>/<phone> gardés entiers)."""
    return WORD_RE.findall(text)
