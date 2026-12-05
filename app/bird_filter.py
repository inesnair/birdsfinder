"""Pré-filtre : y a-t-il un oiseau sur la photo ?

Avant de chercher QUELLE espèce, on vérifie qu'il s'agit bien d'un oiseau.
Sans ce filtre, une photo de ciel ou de singe recevait quand même un nom d'espèce
(le softmax répartit toujours 100 % entre les 10 espèces connues).

Modèle utilisé : MobileNetV3, pré-entraîné sur ImageNet, utilisé TEL QUEL (aucun
réentraînement). ImageNet a 1000 classes, dont 59 classes d'oiseaux. On additionne
leurs probabilités : c'est le « score oiseau » (entre 0 et 1).
Les poids (~20 Mo) sont téléchargés par torchvision au premier appel, puis gardés en cache.
"""
from functools import lru_cache

from PIL import Image

from app import config

# Indices des 59 classes d'oiseaux dans ImageNet (du coq au grand-duc, du tétras au cygne noir,
# de la cigogne blanche à l'albatros)
BIRD_CLASSES = list(range(7, 25)) + list(range(80, 101)) + list(range(127, 147))


class FilterNotAvailable(RuntimeError):
    """torch absent ou poids du MobileNet impossibles à télécharger."""


@lru_cache(maxsize=1)
def _load():
    """Charge MobileNetV3 une seule fois, puis le garde en mémoire."""
    try:
        import torch
        from torchvision import models

        weights = models.MobileNet_V3_Large_Weights.DEFAULT
        model = models.mobilenet_v3_large(weights=weights).eval()
        return torch, model, weights.transforms()
    except Exception as exc:  # pas de torch, pas d'internet au 1er lancement...
        raise FilterNotAvailable(f"Pré-filtre oiseau indisponible ({exc}).") from exc


def bird_score(image: Image.Image) -> float:
    """Probabilité qu'il y ait un oiseau sur la photo (somme des 59 classes d'oiseaux ImageNet)."""
    torch, model, transform = _load()
    x = transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    return float(probs[BIRD_CLASSES].sum())


def is_bird(score: float) -> bool:
    return score >= config.BIRD_THRESHOLD
