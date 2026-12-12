"""Explication par occlusion : quel est l'effet de chaque mot sur la probabilité de spam ?

poids(mot) = P(spam | message) - P(spam | message sans ce mot)
> 0 : le mot pousse vers spam ; < 0 : il pousse vers ham.
Même méthode pour les deux modèles, donc les explications sont comparables.
"""
import re

from .models import spam_proba


def explain(model, text: str, max_tokens: int = 60) -> list[tuple[str, float]]:
    """Retourne [(mot, poids)] dans l'ordre du texte. Au-delà de max_tokens, poids = 0."""
    tokens = re.findall(r"\S+", text or "")
    if not tokens:
        return []
    n = min(len(tokens), max_tokens)
    variants = [text] + [" ".join(tokens[:i] + tokens[i + 1:]) for i in range(n)]
    probs = spam_proba(model, variants)
    base = probs[0]
    weights = [float(base - p) for p in probs[1:]] + [0.0] * (len(tokens) - n)
    return list(zip(tokens, weights))
