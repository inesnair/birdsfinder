"""
Script d'entrainement pour le réutiliser dans les 2 dataset antille et métropole
Idée : je pars d'un réseau déjà entraîné sur ImageNet (1,2 million de photos) et je
lui apprends à reconnaître MES espèces d'oiseaux.

Les étapes :
  1. lire les photos et les découper en 3 jeux (train / validation / test)
  2. préparer le modèle (je remplace sa dernière couche)
  3. phase 1 : entraîner seulement la nouvelle dernière couche
  4. phase 2 : entraîner tout le réseau, plus doucement (fine-tuning)
  5. noter le meilleur modèle une seule fois sur le test
  6. enregistrer les résultats

Exemple (depuis le dossier birdsfinder) :
    python -m src.train_cnn --model convnext_tiny --epochs 12 --seed 42 --data dossier_photos --out runs --mlflow
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.common import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, MODEL_NAMES, build_model, eval_transform

matplotlib.use("Agg")  # dessiner les graphiques dans des fichiers, sans ouvrir de fenêtre
import matplotlib.pyplot as plt  # noqa: E402

# Mes réglages, les mêmes pour les 3 modèles comparés
BATCH = 32           # nombre de photos traitées en même temps
LR = 0.001           # learning rate de la phase 1 (divisé par 10 en phase 2)
EPOQUES_GELEES = 3   # durée de la phase 1, en époques
PATIENCE = 4         # early stopping : j'arrête après 4 époques sans progrès en validation

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/raw", help="dossier des photos, un sous-dossier par espèce")
parser.add_argument("--model", default="resnet18", choices=MODEL_NAMES)
parser.add_argument("--epochs", type=int, default=12, help="nombre maximum d'époques")
parser.add_argument("--seed", type=int, default=42, help="graine du hasard")
parser.add_argument("--out", default="runs", help="dossier des résultats")
parser.add_argument("--mlflow", action="store_true", help="enregistrer l'entraînement dans MLflow")
parser.add_argument("--label_smoothing", type=float, default=0.0, help="0 = désactivé ; 0.1 = la bonne espèce vaut 90 %")
args = parser.parse_args()

# Même graine = même découpage et mêmes tirages au hasard = mêmes résultats
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

device = "cuda" if torch.cuda.is_available() else "cpu"   # cuda = carte graphique de Colab
dossier = Path(args.out) / args.model
dossier.mkdir(parents=True, exist_ok=True)
print(f"Appareil : {device} | modèle : {args.model}")


# ----- 1. Les données -----
# ImageFolder lit dossier/<espèce>/*.jpg : le nom du sous-dossier devient l'étiquette.
photos = datasets.ImageFolder(args.data)
especes = photos.classes
etiquettes = photos.targets
print(f"{len(etiquettes)} images, {len(especes)} espèces")

# Découpage 70 % / 15 % / 15 %, en gardant la même proportion de chaque espèce dans chaque jeu.
# Le notebook 03 refait exactement ce découpage : ne pas le modifier.
numeros = list(range(len(etiquettes)))
train_ids, reste_ids = train_test_split(numeros, test_size=0.30, stratify=etiquettes, random_state=args.seed)
val_ids, test_ids = train_test_split(reste_ids, test_size=0.50,
                                     stratify=[etiquettes[i] for i in reste_ids], random_state=args.seed)

# Augmentation de données pour le train : à chaque époque, la même photo est un peu différente.
# Pas de changement de teinte : la couleur de l'oiseau est un indice important.
transfo_train = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

train_set = Subset(datasets.ImageFolder(args.data, transform=transfo_train), train_ids)
val_set = Subset(datasets.ImageFolder(args.data, transform=eval_transform()), val_ids)
test_set = Subset(datasets.ImageFolder(args.data, transform=eval_transform()), test_ids)

train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=2)
val_loader = DataLoader(val_set, batch_size=BATCH, num_workers=2)
test_loader = DataLoader(test_set, batch_size=BATCH, num_workers=2)
print(f"train={len(train_set)} | val={len(val_set)} | test={len(test_set)}")


# ----- 2. Le modèle -----
model, tete = build_model(args.model, len(especes))
model = model.to(device)

# La loss : la mesure d'erreur que l'entraînement fait baisser (CrossEntropy = classification).
loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)


def entrainer(loader, optimizer):
    """Une époque d'apprentissage : le modèle voit toutes les photos du train et corrige ses poids."""
    model.train()
    somme_loss, bons, total = 0.0, 0, 0
    for images, vraies in loader:
        images, vraies = images.to(device), vraies.to(device)
        scores = model(images)              # un score par espèce
        loss = loss_fn(scores, vraies)      # l'erreur
        optimizer.zero_grad()               # j'efface les calculs du paquet précédent
        loss.backward()                     # la part de chaque poids dans l'erreur
        optimizer.step()                    # je corrige un peu chaque poids
        somme_loss += loss.item() * len(images)
        bons += (scores.argmax(dim=1) == vraies).sum().item()
        total += len(images)
    return somme_loss / total, bons / total


def evaluer(loader):
    """Mesure sans apprendre : loss, accuracy, top-3, et l'espèce prédite pour chaque photo."""
    model.eval()
    somme_loss, bons, bons_top3, total = 0.0, 0, 0, 0
    vraies_especes, predites = [], []
    with torch.no_grad():
        for images, vraies in loader:
            images, vraies = images.to(device), vraies.to(device)
            scores = model(images)
            somme_loss += loss_fn(scores, vraies).item() * len(images)
            top3 = scores.topk(3, dim=1).indices                       # les 3 espèces les mieux notées
            bons += (top3[:, 0] == vraies).sum().item()                # la 1re est la bonne
            bons_top3 += (top3 == vraies.unsqueeze(1)).any(dim=1).sum().item()   # la bonne est dans les 3
            total += len(images)
            vraies_especes += vraies.tolist()
            predites += top3[:, 0].tolist()
    return somme_loss / total, bons / total, bons_top3 / total, vraies_especes, predites


if args.mlflow:
    import mlflow
    mlflow.set_experiment("birdsfinder-cnn")
    mlflow.start_run(run_name=args.model)
    mlflow.log_params({"model": args.model, "epochs": args.epochs, "seed": args.seed, "batch": BATCH,
                       "lr": LR, "epoques_gelees": EPOQUES_GELEES, "patience": PATIENCE,
                       "label_smoothing": args.label_smoothing,
                       "n_classes": len(especes), "n_train": len(train_set)})


# ----- 3 et 4. L'entraînement en 2 phases -----
# Phase 1 : je gèle tout le réseau et seule la nouvelle tête apprend.
# Elle part au hasard : ses grosses erreurs du début abîmeraient ce que le réseau sait déjà.
for poids in model.parameters():
    poids.requires_grad = False
for poids in tete.parameters():
    poids.requires_grad = True
optimizer = torch.optim.AdamW(tete.parameters(), lr=LR)

historique = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_topk": []}
meilleure_acc, meilleure_epoque, sans_progres = -1.0, 0, 0

for epoque in range(args.epochs):
    # Phase 2 : je dégèle tout le réseau, avec un learning rate 10 fois plus petit (fine-tuning)
    if epoque == EPOQUES_GELEES:
        print(">>> Phase 2 : on dégèle tout le réseau (fine-tuning)")
        for poids in model.parameters():
            poids.requires_grad = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR / 10)

    debut = time.time()
    train_loss, train_acc = entrainer(train_loader, optimizer)
    val_loss, val_acc, val_top3, _, _ = evaluer(val_loader)

    historique["train_loss"].append(train_loss)
    historique["train_acc"].append(train_acc)
    historique["val_loss"].append(val_loss)
    historique["val_acc"].append(val_acc)
    historique["val_topk"].append(val_top3)
    print(f"époque {epoque + 1:2d}/{args.epochs} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
          f"val loss {val_loss:.3f} acc {val_acc:.3f} top3 {val_top3:.3f} | {time.time() - debut:.0f}s")
    if args.mlflow:
        mlflow.log_metrics({"train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss,
                            "val_acc": val_acc, "val_topk": val_top3}, step=epoque)

    # Je garde le meilleur modèle en validation, pas forcément le dernier
    if val_acc > meilleure_acc:
        meilleure_acc, meilleure_epoque, sans_progres = val_acc, epoque, 0
        torch.save({"state_dict": model.state_dict(), "classes": especes,
                    "model": args.model, "img_size": IMG_SIZE}, dossier / "best.pt")
    else:
        # Early stopping : j'arrête si la validation ne progresse plus
        sans_progres += 1
        if sans_progres >= PATIENCE and epoque >= EPOQUES_GELEES:
            print(f"Early stopping : plus d'amélioration depuis {PATIENCE} époques.")
            break


# ----- 5. La note finale, une seule fois, sur le test -----
# Le test n'a servi à aucune décision : c'est la note honnête.
model.load_state_dict(torch.load(dossier / "best.pt", map_location=device)["state_dict"])
test_loss, test_acc, test_top3, vraies_especes, predites = evaluer(test_loader)
rapport = classification_report(vraies_especes, predites, labels=range(len(especes)),
                                target_names=especes, output_dict=True, zero_division=0)


# ----- 6. Les résultats, dans <out>/<modèle>/ -----
metriques = {"model": args.model, "best_epoch": meilleure_epoque + 1, "val_acc": meilleure_acc,
             "test_loss": test_loss, "test_acc": test_acc, "test_top3": test_top3,
             "macro_f1": rapport["macro avg"]["f1-score"], "n_classes": len(especes)}
(dossier / "metrics.json").write_text(json.dumps(metriques, indent=2))
(dossier / "history.json").write_text(json.dumps(historique, indent=2))
(dossier / "classification_report.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False))

# Courbes d'apprentissage : train contre validation
fig, (gauche, droite) = plt.subplots(1, 2, figsize=(11, 4))
gauche.plot(historique["train_loss"], label="train")
gauche.plot(historique["val_loss"], label="validation")
gauche.set_title("Loss (plus bas = mieux)")
droite.plot(historique["train_acc"], label="train")
droite.plot(historique["val_acc"], label="validation")
droite.set_title("Accuracy")
for graphique in (gauche, droite):
    graphique.set_xlabel("époque")
    graphique.legend()
fig.tight_layout()
fig.savefig(dossier / "curves.png", dpi=130)

# Matrice de confusion : ligne = vraie espèce, colonne = espèce prédite
fig, ax = plt.subplots(figsize=(8, 8))
ConfusionMatrixDisplay.from_predictions(vraies_especes, predites, labels=range(len(especes)),
                                        display_labels=especes, normalize="true", cmap="Blues",
                                        xticks_rotation=90, values_format=".2f", ax=ax)
ax.set_xlabel("espèce prédite")
ax.set_ylabel("espèce réelle")
fig.tight_layout()
fig.savefig(dossier / "confusion_matrix.png", dpi=130)

if args.mlflow:
    mlflow.log_metrics({"test_acc": test_acc, "test_top3": test_top3, "macro_f1": metriques["macro_f1"]})
    mlflow.log_artifacts(str(dossier))
    mlflow.end_run()

print(f"\nTEST : accuracy {test_acc:.3f} | top3 {test_top3:.3f} | macro-F1 {metriques['macro_f1']:.3f}")
print(f"Fichiers dans {dossier}/")
