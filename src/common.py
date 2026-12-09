"""
Ce qui est partagé entre l'entraînement (train_cnn.py) et l'API (app/inference.py).

Le modèle doit recevoir les photos exactement de la même façon à l'entraînement
et dans l'API : même taille, même normalisation. Je garde donc ces réglages ici, à un seul endroit.
"""
import torch.nn as nn
from torchvision import models, transforms

# Les modèles pré-entraînés ont appris sur ImageNet. Ils attendent des photos de 224 x 224 pixels,
# normalisées avec la moyenne et l'écart-type des couleurs d'ImageNet.
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Les 3 architectures que j'ai comparées
MODEL_NAMES = ["resnet18", "efficientnet_b0", "convnext_tiny"]


def eval_transform():
    """Préparation d'une photo pour la validation, le test et l'API (rien d'aléatoire)."""
    return transforms.Compose([
        transforms.Resize(256),                  # le plus petit côté passe à 256 pixels
        transforms.CenterCrop(IMG_SIZE),         # je garde le carré central de 224 x 224
        transforms.ToTensor(),                   # photo -> tableau de 3 x 224 x 224 nombres entre 0 et 1
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_model(name, n_classes, pretrained=True):
    """Charge un réseau pré-entraîné et remplace sa dernière couche (la « tête »).

    La dernière couche d'origine choisit entre les 1 000 catégories d'ImageNet.
    Je la remplace par une couche neuve qui choisit entre mes n_classes espèces : c'est le transfer learning.
    Renvoie le modèle et sa tête (la tête est entraînée seule pendant la phase 1).
    """
    weights = "DEFAULT" if pretrained else None
    if name == "resnet18":
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
        tete = model.fc
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
        tete = model.classifier
    elif name == "convnext_tiny":
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, n_classes)
        tete = model.classifier
    else:
        raise ValueError(f"Modèle inconnu : {name}. Choix possibles : {MODEL_NAMES}")
    return model, tete
