# BirdsFinder

Application d'identification d'oiseaux des Antilles françaises et d'Europe, avec deux façons de faire :

1. **Photo** : un CNN fine-tuné (ConvNeXt-Tiny, deep learning) donne les 3 espèces les plus probables avec un pourcentage de confiance.
2. **Chat** : sans photo, l'utilisateur décrit l'oiseau en répondant à des questions ; un modèle de ML classique (Naive Bayes) propose des espèces et choisit la question suivante la plus utile. Mode chat disponible pour les Antilles.

Projet réalisé pour la formation Développeur Concepteur IA (RNCP38616, blocs 03 et 05).

## Comment ça marche

```
Site React (GitHub Pages) ──► API FastAPI (Google Cloud Run, Paris)
                                 1. pré-filtre : est-ce un oiseau ?
                                 2. CNN de la zone : top 3 des espèces
                                 3. confiance < 80 % : bascule vers le mode chat
```

Sur le site, le compte et l'ornithotèque fonctionnent en mode démo : tout reste dans le navigateur.

- 10 espèces par zone (Antilles, Europe), un modèle par zone.
- Les modèles sont entraînés sur Google Colab (notebooks 01 et 02) ; le modèle du chat est entraîné en local (notebook 03).
- RGPD : [`docs/rgpd/registre_traitements.md`](docs/rgpd/registre_traitements.md).

## Lancer l'API en local

```bash
git lfs install            # une seule fois, avant le clone (pour récupérer les modèles)
git clone https://github.com/inesnair/birdsfinder.git && cd birdsfinder
python -m venv .venv
.venv\Scripts\activate     # Windows ; sous Linux / Mac : source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Puis **http://localhost:8000/docs** (documentation interactive). La collection Bruno du dossier `bruno/` rejoue la démo (photo facile, photo piège, pas d'oiseau, chat, erreurs).

Avec Docker : `docker build -t birdsfinder . && docker run -p 8000:8000 birdsfinder`.

## Mise en ligne de l'API (Google Cloud Run)

L'API tourne sur Google Cloud Run, région Paris. Elle a été déployée depuis Cloud Shell avec `bash deploy/cloudrun.sh` : Google construit l'image Docker à partir du `Dockerfile`, puis la met en ligne.

## Les modèles

| Zone (`region`) | Modèle photo | Noms des espèces | Modèle chat |
|---|---|---|---|
| `antilles` (par défaut) | `models/best.pt` | `data/classes.json` | `models/chat_antilles.joblib` |
| `europe` | `models/best_europe.pt` | `data/classes_europe.json` | pas de mode chat |

Une zone sans fichier modèle répond 503 avec un message clair, sans empêcher l'autre de fonctionner.

## API

| Route | Description |
|---|---|
| `GET /health` | État du service et présence des modèles |
| `GET /regions` | Zones proposées et disponibilité de leur modèle |
| `POST /predict/image?region=antilles` | Photo (champ `file`) → pré-filtre, top 3 des espèces, confiance, `uncertain: true` sous 80 % |
| `GET /chat/questions?region=antilles` | Les questions du mode chat et leurs réponses possibles |
| `POST /chat?region=antilles` | `{"reponses": {"couleur_dessus": "noir", ...}}` → top 3, confiance, question suivante (`termine: true` quand c'est sûr, après au moins 3 réponses) |
| `GET /stats` | Nombre de requêtes, prédictions incertaines, temps de réponse moyen |

`POST /predict/image` en 3 étapes :

1. **Pré-filtre** (`app/bird_filter.py`) : un MobileNetV3 pré-entraîné sur ImageNet, utilisé tel quel, additionne les probabilités de ses classes d'oiseaux. Sous 0,2 (seuil choisi après mesure), la réponse contient `"is_bird": false` et aucune espèce.
2. **CNN de la zone** : top 3 des espèces.
3. **Seuil de bascule** : sous 80 % pour la 1re espèce, `"uncertain": true` et le site propose le mode chat.

Chaque réponse contient la mention « réponse générée par une IA » (`disclaimer`), aussi affichée sur le site.

Erreurs : 400 (fichier qui n'est pas une image, réponse de chat impossible), 413 (fichier trop lourd), 503 (modèle absent).

## Entraîner les modèles

| Notebook | Rôle | Où |
|---|---|---|
| `01_antilles_10especes` / `01_europe_10especes` | construire le dataset : choix des espèces, téléchargement (GBIF / iNaturalist), nettoyage | Colab |
| `02_entrainement_antilles` / `02_entrainement_europe` | entraîner et comparer ResNet18, EfficientNet-B0 et ConvNeXt-Tiny sur 3 graines, choisir le modèle | Colab (GPU) |
| `03_mode_chat` | Bloc 03 : observations simulées, comparaison de 5 algorithmes, test humain | VS Code en local |

Le script d'entraînement des notebooks 02 :

```bash
pip install -r requirements-train.txt
python -m src.train_cnn --model convnext_tiny --epochs 12 --seed 42 --data dossier_photos --out runs --mlflow
```

Les entraînements sont suivis dans MLflow (`mlflow ui`).

## Tests et CI

```bash
pip install -r requirements-ci.txt
pytest -q
```

Les tests utilisent un modèle factice (pas besoin des vrais modèles). La CI GitHub Actions lance le lint, les tests et la construction de l'image Docker à chaque push. Un second workflow, lancé à la main, publie le site sur GitHub Pages.

## Structure

```
app/          API FastAPI : main.py (routes), inference.py (modèle photo), bird_filter.py (pré-filtre), chat.py (mode chat), config.py
src/          build_antilles_dataset.py (dataset), train_cnn.py + common.py (entraînement),
              generate_observations.py + chat_model.py + chat_attributes.py (mode chat),
              make_classes_json.py (noms des espèces pour l'API)
notebooks/    01 dataset, 02 entraînement, 03 mode chat
models/       modèles entraînés (Git LFS)
data/         noms des espèces, fiches et observations du mode chat
bruno/        collection de requêtes pour la démo
frontend/     site React
deploy/       cloudrun.sh (mise en ligne de l'API sur Cloud Run)
tests/        tests pytest
docs/rgpd/    registre des traitements
```

## Données et licences

Photos issues d'iNaturalist via GBIF (observations validées, licences CC0, CC-BY et CC-BY-NC). L'auteur et la licence de chaque photo sont gardés dans le fichier `metadata.csv` de chaque dataset. Usage pédagogique uniquement.
