"""Indices suspects détectés par règles (FR + EN).

Ils sont affichés à côté du verdict mais ne modifient JAMAIS la prédiction des modèles :
on garde ainsi une évaluation propre de ce que les modèles ont appris.
"""
import re
from dataclasses import dataclass, field

from .preprocess import MONEY_RE, URL_RE


@dataclass
class Flag:
    name: str
    label_fr: str
    matches: list[str] = field(default_factory=list)


def _rx(*words: str) -> re.Pattern:
    return re.compile(r"(?:" + "|".join(words) + r")", re.IGNORECASE)


RULES: list[tuple[str, str, re.Pattern]] = [
    ("short_link", "Lien raccourci", _rx(r"\bbit\.ly\S*", r"\btinyurl\.com\S*", r"\bgoo\.gl\S*", r"\bt\.co/\S*", r"\bcutt\.ly\S*", r"\bis\.gd\S*", r"\bow\.ly\S*")),
    ("suspicious_domain", "Domaine douteux", _rx(r"\b[\w-]+\.(?:top|click|xyz|info|biz|pro)\b\S*")),
    ("urgency", "Urgence / pression", _rx(
        r"\burgent\w*", r"\bimmédiatement\b", r"\bvite\b", r"\bdernier (?:avis|délai)\b", r"\bfinal notice\b",
        r"\bexpire\w*", r"\b(?:sous|within|dans les) \d+ ?h(?:ours?|eures?)?\b", r"\b\d+ ?h(?:ours)?\b(?= pour| to)",
        r"\bavant minuit\b", r"\bce soir\b(?=.*(?:expire|cadeau|offre))", r"\bnow\b", r"\bmaintenant\b",
        r"\btoday only\b", r"\bplaces limitées\b", r"\blimited\b", r"\baujourd'hui\b(?=.*bloqu)")),
    ("money", "Argent / gain promis", _rx(
        MONEY_RE.pattern, r"\bgagn\w*", r"\bwin\b", r"\bwon\b", r"\bwinner\b", r"\bprize\b", r"\bcash\b",
        r"\bcadeau\w*", r"\bgift ?card\b", r"\bbon d'achat\b", r"\bremboursement\b", r"\brefund\b", r"\bprêt\b")),
    ("credentials", "Demande de code / données", _rx(
        r"\bcode\b", r"\bmot de passe\b", r"\bpassword\b", r"\bidentifiants?\b", r"\bcoordonnées bancaires\b",
        r"\bcarte bancaire\b", r"\bbank details\b", r"\bbilling details\b", r"\bverify your identity\b",
        r"\bconfirmez votre identité\b", r"\bpin\b", r"\bmettez à jour\b", r"\bupdate your\b")),
    ("threat", "Menace / blocage", _rx(
        r"\bsuspendu\w*", r"\bbloqu\w*", r"\bsuspended\b", r"\bsuspension\b", r"\blocked\b", r"\bcoupure\b",
        r"\bretourné\b", r"\bmajoration\b", r"\bamende\b")),
    ("premium_number", "Numéro court / surtaxé", _rx(
        r"\b(?:txt|text|send|envoyez|répondez)\b[^.]{0,20}\b(?:to|au)\s?\d{4,6}\b", r"\b\d{4,5}\b(?=\s?\(\d+ ?dh)",
        r"\bcall 0[89]\d{6,}\b", r"\b0(?:8|9)\d{8,}\b")),
    ("shouting", "Majuscules / ponctuation excessive", re.compile(r"\b[A-ZÉÈÀ]{4,}\b(?:\W+\b[A-ZÉÈÀ]{3,}\b)+|!{2,}")),
    ("obfuscation", "Texte camouflé", re.compile(
        r"\b\w*[A-Za-z][013457@]\w*[A-Za-z]\w*\b|\b[A-Za-z]+[013457]{2,}\b|[A-Za-z]@[A-Za-z]|(?:\b\w\s){4,}\w\b")),
]


def detect_flags(text: str) -> list[Flag]:
    """Retourne les indices suspects trouvés dans le texte (liste vide si aucun)."""
    if not text or not text.strip():
        return []
    flags = []
    for name, label, rx in RULES:
        found = [m.group(0).strip() for m in rx.finditer(text) if m.group(0).strip()]
        if name == "obfuscation":
            # ignore les simples nombres ou références type n°48213 / 12h30
            found = [f for f in found if re.search(r"[A-Za-z]", f) and not re.fullmatch(r"\d+[a-zA-Z]{1,2}\d*", f)]
        if found:
            flags.append(Flag(name, label, list(dict.fromkeys(found))[:5]))
    return flags


def mask_urls(text: str) -> str:
    """Utilitaire d'affichage : remplace les URL pour ne jamais afficher de lien cliquable."""
    return URL_RE.sub("[lien]", text)
