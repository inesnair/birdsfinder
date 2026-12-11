"""Réglages de l'API, modifiables par variables d'environnement (utile avec Docker)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Modèle Antilles (nommage historique conservé : models/best.pt + data/classes.json)
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "models" / "best.pt"))
CLASSES_JSON = Path(os.getenv("CLASSES_JSON", BASE_DIR / "data" / "classes.json"))

# Modèle Europe (France métropolitaine)
MODEL_PATH_EUROPE = Path(os.getenv("MODEL_PATH_EUROPE", BASE_DIR / "models" / "best_europe.pt"))
CLASSES_JSON_EUROPE = Path(os.getenv("CLASSES_JSON_EUROPE", BASE_DIR / "data" / "classes_europe.json"))

# Zones proposées : identifiant -> libellé affiché dans l'interface
REGION_LABELS = {
    "antilles": "Antilles françaises",
    "europe": "Europe (France métropolitaine)",
}
DEFAULT_REGION = os.getenv("DEFAULT_REGION", "antilles")

# Front React compilé (frontend/dist) : servi par l'API s'il existe (démo Colab / local)
FRONTEND_DIST = Path(os.getenv("FRONTEND_DIST", BASE_DIR / "frontend" / "dist"))
# Origines autorisées à appeler l'API depuis un autre site (ex. "https://inesnair.github.io"), séparées par des virgules
# Adresse du vrai site (GitHub Pages) : la racine de l'API y redirige quand le front n'est pas embarqué
FRONT_URL = os.getenv("FRONT_URL", "")
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
# Version affichée de chaque modèle : une par zone (avant, la même version « antilles » s'affichait en Métropole)
MODEL_VERSIONS = {
    "antilles": os.getenv("MODEL_VERSION_ANTILLES", "convnext-tiny-antilles-v2"),
    "europe": os.getenv("MODEL_VERSION_EUROPE", "convnext-tiny-europe-v1"),
}
# Scores des modèles déployés sur leurs photos de test (notebooks 02) : affichés par le site (pages Espèces, À propos)
METRICS_JSON = Path(os.getenv("METRICS_JSON", BASE_DIR / "data" / "metriques_modeles.json"))
# En ligne : on charge les modèles dès le démarrage du serveur (en arrière-plan),
# pour que la 1re photo après une période sans visite n'attende pas leur chargement
PRECHARGER_MODELES = os.getenv("PRECHARGER_MODELES", "0") == "1"

# Page /docs (Swagger) protégée par un identifiant et un mot de passe.
# Mot de passe vide (en local) = /docs ouvert. En ligne, il est réglé dans Cloud Run, jamais dans le code.
DOCS_USER = os.getenv("DOCS_USER", "ines")
DOCS_PASSWORD = os.getenv("DOCS_PASSWORD", "")

TOP_K = int(os.getenv("TOP_K", "3"))                                   # nb d'espèces renvoyées
# Seuil de bascule : si la 1re espèce (top 1) a moins de 80 % de confiance, on passe en mode chat.
# 50 % laissait passer des espèces inconnues (frégate prise pour un héron à 63 %).
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.8"))
# Pré-filtre (app/bird_filter.py) : en dessous de ce score, la photo n'est pas un oiseau.
# 0,2 choisi après mesure : photos sans oiseau ≤ 0,025 (iguane, chien, ciel, clé, porte), vrais oiseaux ≥ 0,46 (ibis)
BIRD_THRESHOLD = float(os.getenv("BIRD_THRESHOLD", "0.2"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))

# Mention de transparence (AI Act, art. 50) : renvoyée avec chaque résultat et affichée par le front
AI_DISCLAIMER = (
    "Réponse générée automatiquement par une intelligence artificielle. Elle peut être inexacte : "
    "vérifie avec un guide d'identification ou une association naturaliste avant de t'y fier."
)

# Mode chat (Bloc 03) : un modèle scikit-learn par zone, entraîné dans le notebook 03
CHAT_MODEL_PATH = Path(os.getenv("CHAT_MODEL_PATH", BASE_DIR / "models" / "chat_antilles.joblib"))
CHAT_MODEL_PATH_EUROPE = Path(os.getenv("CHAT_MODEL_PATH_EUROPE", BASE_DIR / "models" / "chat_europe.joblib"))
CHAT_STOP_THRESHOLD = float(os.getenv("CHAT_STOP_THRESHOLD", "0.8"))  # 1re espèce assez sûre : on s'arrête
CHAT_MIN_GAIN = float(os.getenv("CHAT_MIN_GAIN", "0.02"))  # gain d'information minimal pour poser une question
CHAT_MIN_REPONSES = int(os.getenv("CHAT_MIN_REPONSES", "3"))  # au moins 3 vraies réponses avant de conclure
# Réponse donnée par moins de 10 % des observateurs de l'espèce (d'après les fiches) = elle ne lui correspond pas
CHAT_SEUIL_INCOHERENCE = float(os.getenv("CHAT_SEUIL_INCOHERENCE", "0.10"))
# En dessous, le questionnaire ne dit pas « probablement » : il dit qu'il ne peut pas trancher
CHAT_CONFIANCE_MIN = float(os.getenv("CHAT_CONFIANCE_MIN", "0.5"))


def region_files(region: str) -> tuple[Path, Path]:
    """(fichier modèle, fichier classes.json) d'une zone. Lu à chaque appel (utile pour les tests)."""
    if region == "europe":
        return MODEL_PATH_EUROPE, CLASSES_JSON_EUROPE
    if region == "antilles":
        return MODEL_PATH, CLASSES_JSON
    raise KeyError(region)


def chat_model_file(region: str) -> Path:
    """Fichier du modèle de chat d'une zone. Lu à chaque appel (utile pour les tests)."""
    if region == "europe":
        return CHAT_MODEL_PATH_EUROPE
    if region == "antilles":
        return CHAT_MODEL_PATH
    raise KeyError(region)
