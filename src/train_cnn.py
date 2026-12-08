"""
Script d'entrainement pour le réutiliser dans les 2 dataset antille et métropole
Idée : je pars d'un réseau déjà entraîné sur ImageNet (1,2 million de photos) et je
lui apprends à reconnaître MES espèces d'oiseaux.».

Le script fait 6 étapes, dans l'ordre :
  1. lire les photos et les découper en 3 jeux (train / validation / test)
  2. préparer le modèle (on remplace sa dernière couche)
  3. phase 1 : entraîner seulement la nouvelle dernière couche (le reste est « gelé »)
  4. phase 2 : entraîner tout le réseau, plus doucement (le « fine-tuning »)
  5. évaluer une seule fois sur le test (photos jamais vues)
  6. enregistrer les résultats (modèle, scores, courbes, matrice de confusion)

Commande (depuis le dossier birdsfinder) :
    python -m src.train_cnn --model convnext_tiny --epochs 12 --seed 42 --data dossier_photos --out runs --mlflow
"""
import argparse
import json
import random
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

matplotlib.use("Agg")  # pour dessiner les graphiques dans des fichiers, sans fenêtre
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Réglages : les mêmes pour tous les modèles comparés (sinon la comparaison n'est pas juste)
# ---------------------------------------------------------------------------
BATCH = 32           # nombre de photos traitées d'un coup
LR = 0.001           # learning rate (taille des corrections) de la phase 1 ; divisé par 10 en phase 2
EPOQUES_GELEES = 3   # phase 1 : pendant 3 époques, seule la nouvelle dernière couche apprend
PATIENCE = 5         # early stopping : on arrête après 4 époques sans progrès en validation

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/raw", help="dossier des photos, 1 sous-dossier par espèce")
parser.add_argument("--model", default="resnet18", choices=MODEL_NAMES)
parser.add_argument("--epochs", type=int, default=12, help="nombre maximum d'époques")
parser.add_argument("--seed", type=int, default=42, help="graine du hasard (résultats reproductibles)")
parser.add_argument("--out", default="runs", help="dossier où enregistrer les résultats")
parser.add_argument("--mlflow", action="store_true", help="enregistrer l'expérience dans MLflow")
parser.add_argument("--label_smoothing", type=float, default=0.0, help="lissage des étiquettes : 0 = désactivé, 0.1 = la bonne espèce vaut 90 %")
args = parser.parse_args()

# Graine : même graine = même découpage et mêmes tirages au hasard = mêmes résultats
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

device = "cuda" if torch.cuda.is_available() else "cpu"  # cuda = carte graphique (GPU), bien plus rapide
dossier = Path(args.out) / args.model
dossier.mkdir(parents=True, exist_ok=True)
print(f"Appareil : {device} | modèle : {args.model}")


# ---------------------------------------------------------------------------
# 1. LES DONNÉES : photos -> nombres, découpées en 3 jeux
# ---------------------------------------------------------------------------
# ImageFolder lit dossier/<espèce>/*.jpg : le nom du sous-dossier devient l'étiquette.
# Les espèces sont numérotées dans l'ordre alphabétique (0, 1, 2...).
photos = datasets.ImageFolder(args.data)
especes = photos.classes
etiquettes = photos.targets
print(f"{len(etiquettes)} photos, {len(especes)} espèces")

# Découpage 70 % train / 15 % validation / 15 % test.
# stratify = chaque espèce garde la même proportion dans les 3 jeux.
# export_onnx.py et le notebook 03 refont exactement ce découpage : ne pas le modifier.
numeros = list(range(len(etiquettes)))
train_ids, reste_ids = train_test_split(numeros, test_size=0.30, stratify=etiquettes, random_state=args.seed)
reste_etiquettes = [etiquettes[i] for i in reste_ids]
val_ids, test_ids = train_test_split(reste_ids, test_size=0.50, stratify=reste_etiquettes, random_state=args.seed)

# Transformations pour le TRAIN : augmentation de données
# À chaque époque, la même photo est un peu différente (recadrée, retournée, plus ou moins lumineuse) :
# le modèle apprend moins « par cœur ». Puis : photo -> tableau de 3 x 224 x 224 nombres, normalisés.
transfo_train = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
# Validation et test : aucune transformation au hasard (on veut des mesures stables).
# C'est aussi le traitement que l'API applique à la photo d'un utilisateur.
transfo_eval = eval_transform()

train_set = Subset(datasets.ImageFolder(args.data, transform=transfo_train), train_ids)
val_set = Subset(datasets.ImageFolder(args.data, transform=transfo_eval), val_ids)
test_set = Subset(datasets.ImageFolder(args.data, transform=transfo_eval), test_ids)

# Les DataLoader servent les photos par paquets de 32 (le train est mélangé à chaque époque)
train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=2)
val_loader = DataLoader(val_set, batch_size=BATCH, num_workers=2)
test_loader = DataLoader(test_set, batch_size=BATCH, num_workers=2)
print(f"train = {len(train_set)} | validation = {len(val_set)} | test = {len(test_set)}")


# ---------------------------------------------------------------------------
# 2. LE MODÈLE : transfer learning
# ---------------------------------------------------------------------------
# build_model (src/common.py) charge le réseau pré-entraîné sur ImageNet et remplace sa dernière
# couche (1000 catégories ImageNet) par une couche neuve à 10 sorties, une par espèce : la « tête ».
model, tete = build_model(args.model, len(especes))
model = model.to(device)

# La loss = la mesure d'erreur que l'entraînement fait baisser.
# CrossEntropy : la loss standard pour classer en plusieurs catégories.
loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

def une_epoque(loader, optimizer=None):
    """Passe une fois sur toutes les photos du loader et renvoie (loss, accuracy, top-3).

    Avec un optimizer : le modèle APPREND (train).
    Sans optimizer : on MESURE seulement, les poids ne bougent pas (validation, test).
    """
    apprendre = optimizer is not None
    model.train(apprendre)
    somme_loss, bons, bons_top3, total = 0.0, 0, 0, 0
    with torch.set_grad_enabled(apprendre):
        for images, vraies in loader:                # un paquet de 32 photos et leurs vraies espèces
            images, vraies = images.to(device), vraies.to(device)
            scores = model(images)                   # a) le modèle donne un score par espèce
            loss = loss_fn(scores, vraies)           # b) on mesure l'erreur
            if apprendre:
                optimizer.zero_grad()                # c) on efface les calculs du paquet précédent
                loss.backward()                      # d) rétropropagation : la part de chaque poids dans l'erreur
                optimizer.step()                     # e) on corrige un peu chaque poids
            top3 = scores.topk(3, dim=1).indices     # les 3 espèces les mieux notées
            bons += (top3[:, 0] == vraies).sum().item()
            bons_top3 += (top3 == vraies.unsqueeze(1)).any(dim=1).sum().item()
            somme_loss += loss.item() * len(images)
            total += len(images)
    return somme_loss / total, bons / total, bons_top3 / total


if args.mlflow:
    import mlflow
    mlflow.set_experiment("birdsfinder-cnn")
    mlflow.start_run(run_name=args.model)
    mlflow.log_params({"model": args.model, "epochs": args.epochs, "seed": args.seed, "batch": BATCH,
                       "lr": LR, "epoques_gelees": EPOQUES_GELEES, "patience": PATIENCE,
                       "label_smoothing": args.label_smoothing,
                       "n_classes": len(especes), "n_train": len(train_set)})


# ---------------------------------------------------------------------------
# 3 et 4. L'ENTRAÎNEMENT, en 2 phases
# ---------------------------------------------------------------------------
# Phase 1 : on GÈLE le réseau (ses poids ne bougent plus) et seule la tête apprend.
# Pourquoi : la tête part au hasard. ses grosses erreurs du début abimeraient le reste du réseau.
for poids in model.parameters():
    poids.requires_grad = False
for poids in tete.parameters():
    poids.requires_grad = True
optimizer = torch.optim.AdamW(tete.parameters(), lr=LR)

historique = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_topk": []}
meilleure_acc, meilleure_epoque, epoques_sans_progres = -1.0, 0, 0

for epoque in range(args.epochs):
    # Phase 2 (à partir de la 4e époque) : on DÉGÈLE tout le réseau, avec un learning rate 10 fois
    # plus petit, pour ajuster finement ce qu'il a appris sur ImageNet à nos oiseaux : le fine-tuning.
    if epoque == EPOQUES_GELEES:
        print("Phase 2 : on dégèle tout le réseau (fine-tuning)")
        for poids in model.parameters():
            poids.requires_grad = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR / 10)

    train_loss, train_acc, _ = une_epoque(train_loader, optimizer)   # le modèle apprend
    val_loss, val_acc, val_top3 = une_epoque(val_loader)              # on mesure, sans apprendre

    historique["train_loss"].append(train_loss)
    historique["train_acc"].append(train_acc)
    historique["val_loss"].append(val_loss)
    historique["val_acc"].append(val_acc)
    historique["val_topk"].append(val_top3)
    print(f"époque {epoque + 1:2d}/{args.epochs} | train : loss {train_loss:.3f} acc {train_acc:.3f} | "
          f"validation : loss {val_loss:.3f} acc {val_acc:.3f} top3 {val_top3:.3f}")
    if args.mlflow:
        mlflow.log_metrics({"train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss,
                            "val_acc": val_acc, "val_topk": val_top3}, step=epoque)

    # Garde-fou 1 : on enregistre le MEILLEUR modèle (en validation), pas forcément le dernier
    if val_acc > meilleure_acc:
        meilleure_acc, meilleure_epoque, epoques_sans_progres = val_acc, epoque, 0
        torch.save({"state_dict": model.state_dict(), "classes": especes,
                    "model": args.model, "img_size": IMG_SIZE}, dossier / "best.pt")
    else:
        # Garde-fou 2 : early stopping, on arrête si la validation ne progresse plus
        epoques_sans_progres += 1
        if epoques_sans_progres >= PATIENCE and epoque >= EPOQUES_GELEES:
            print(f"Early stopping : pas de progrès depuis {PATIENCE} époques.")
            break


# ---------------------------------------------------------------------------
# 5. L'ÉVALUATION FINALE, une seule fois, sur le test (photos jamais vues)
# ---------------------------------------------------------------------------
# On recharge le meilleur modèle. Le test n'a servi à AUCUNE décision : c'est la note honnête.
model.load_state_dict(torch.load(dossier / "best.pt", map_location=device)["state_dict"])
test_loss, test_acc, test_top3 = une_epoque(test_loader)

# Espèce prédite pour chaque photo de test (pour le rapport par espèce et la matrice de confusion)
vraies_especes, especes_predites = [], []
with torch.no_grad():
    for images, vraies in test_loader:
        especes_predites += model(images.to(device)).argmax(dim=1).cpu().tolist()
        vraies_especes += vraies.tolist()
rapport = classification_report(vraies_especes, especes_predites, labels=range(len(especes)),
                                target_names=especes, output_dict=True, zero_division=0)


# ---------------------------------------------------------------------------
# 6. ENREGISTRER LES RÉSULTATS dans <out>/<modèle>/
# ---------------------------------------------------------------------------
metriques = {"model": args.model, "best_epoch": meilleure_epoque + 1, "val_acc": meilleure_acc,
             "test_loss": test_loss, "test_acc": test_acc, "test_top3": test_top3,
             "macro_f1": rapport["macro avg"]["f1-score"], "n_classes": len(especes)}
(dossier / "metrics.json").write_text(json.dumps(metriques, indent=2))
(dossier / "history.json").write_text(json.dumps(historique, indent=2))
(dossier / "classification_report.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False))

# Courbes d'apprentissage : loss et accuracy, train contre validation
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

# Matrice de confusion : ligne = vraie espèce, colonne = espèce prédite (en proportion de chaque ligne)
fig, ax = plt.subplots(figsize=(8, 8))
ConfusionMatrixDisplay.from_predictions(vraies_especes, especes_predites, labels=range(len(especes)),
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