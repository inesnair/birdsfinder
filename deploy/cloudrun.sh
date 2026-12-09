#!/usr/bin/env bash
# Met l'API BirdsFinder en ligne sur Google Cloud Run (région Paris).
#
# À lancer dans Cloud Shell (bouton >_ en haut de console.cloud.google.com), le bon projet sélectionné :
#   git clone https://github.com/inesnair/birdsfinder && cd birdsfinder && bash deploy/cloudrun.sh
#
# Relancer la même commande (après un git pull) publie une nouvelle version.
#
# Mot de passe de la page /docs : à régler UNE fois dans Cloud Shell, jamais dans ce fichier ni sur GitHub :
#   gcloud run services update birdsfinder-api --region europe-west9 --update-env-vars DOCS_PASSWORD=ton_mot_de_passe
# (--update-env-vars ci-dessous ne touche qu'aux variables listées : le mot de passe n'est pas effacé.)
set -euo pipefail

REGION=europe-west9          # Paris : données en France, région « faible CO2 », quota gratuit
SERVICE=birdsfinder-api
FRONT=https://inesnair.github.io

PROJECT=$(gcloud config get-value project 2>/dev/null || true)
if [ -z "$PROJECT" ]; then
  echo "Aucun projet sélectionné : gcloud config set project <ID_DU_PROJET>" && exit 1
fi
echo "Projet : $PROJECT  |  Région : $REGION"

# 1. Les modèles (.pt, .joblib) sont dans Git LFS : il faut les vrais fichiers, pas les pointeurs
if ! git lfs version >/dev/null 2>&1; then
  sudo apt-get update -qq   # liste des paquets à jour (sinon erreur 404 au téléchargement)
  sudo apt-get install -y -qq git-lfs
fi
git lfs install --local >/dev/null
git lfs pull
if [ "$(stat -c%s models/best.pt)" -lt 1000000 ]; then
  echo "models/best.pt n'est pas téléchargé (Git LFS)." && exit 1
fi

# 2. Services Google nécessaires (une seule fois, sans effet ensuite)
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# 3. Construction de l'image (Dockerfile) et mise en ligne
#    2 Go de mémoire (torch + ConvNeXt + MobileNet), 0 instance quand personne ne s'en sert (gratuit),
#    2 au maximum (plafond de coût).
gcloud run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --memory 2Gi --cpu 1 --cpu-boost \
  --concurrency 4 --min-instances 0 --max-instances 2 \
  --timeout 120 \
  --allow-unauthenticated \
  --update-env-vars "CORS_ORIGINS=$FRONT,FRONT_URL=$FRONT/birdsfinder/,MODEL_VERSION=convnext-tiny-antilles-v2" \
  --quiet

URL=$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')
echo
echo "API en ligne : $URL"
echo "Vérification (le 1er appel peut prendre ~20 s, le temps que le serveur démarre) :"
curl -s --max-time 90 "$URL/health" && echo
echo "Documentation interactive : $URL/docs"
