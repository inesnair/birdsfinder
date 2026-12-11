"""API BirdsFinder (FastAPI) : identification d'oiseaux par photo (et bientôt par chat)."""
import io
import json
import logging
import secrets
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from app import chat as chat_mode
from app import bird_filter, config, inference

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("birdsfinder")

app = FastAPI(
    title="BirdsFinder",
    version="0.1.0",
    description="Identifie un oiseau à partir d'une photo (deep learning) ou d'une description (chat).",
    docs_url=None,       # /docs et /openapi.json sont redéfinis plus bas, avec un mot de passe
    redoc_url=None,
    openapi_url=None,
)

# ---------- Page /docs protégée par un mot de passe ----------
acces_docs = HTTPBasic(auto_error=False)


def verifier_acces_docs(identifiants: HTTPBasicCredentials | None = Depends(acces_docs)):
    """En ligne, /docs demande l'identifiant et le mot de passe. En local (pas de mot de passe réglé), c'est ouvert."""
    if not config.DOCS_PASSWORD:
        return
    bon_acces = (
        identifiants is not None
        and secrets.compare_digest(identifiants.username.encode(), config.DOCS_USER.encode())
        and secrets.compare_digest(identifiants.password.encode(), config.DOCS_PASSWORD.encode())
    )
    if not bon_acces:
        raise HTTPException(status_code=401, detail="Accès réservé", headers={"WWW-Authenticate": "Basic"})


@app.get("/docs", include_in_schema=False, dependencies=[Depends(verifier_acces_docs)])
def docs():
    return get_swagger_ui_html(openapi_url="/openapi.json", title="BirdsFinder - API")


@app.get("/openapi.json", include_in_schema=False, dependencies=[Depends(verifier_acces_docs)])
def openapi_schema():
    return app.openapi()


STATIC_DIR = Path(__file__).parent / "static"

if config.CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])

# Front React compilé (npm run build) : servi par l'API, sinon page de démo historique.
if (config.FRONTEND_DIST / "index.html").exists():
    for sub in ("assets", "ort"):
        if (config.FRONTEND_DIST / sub).is_dir():
            app.mount(f"/{sub}", StaticFiles(directory=config.FRONTEND_DIST / sub), name=f"front-{sub}")

# Compteurs simples pour le monitoring (consultables sur /stats).
STATS = {"image_requests": 0, "not_bird": 0, "uncertain": 0, "total_latency_ms": 0.0, "by_region": {}, "chat_requests": 0}


# ---------- Schémas (contrat de l'API) ----------
class SpeciesScore(BaseModel):
    species_id: str
    name_fr: str
    scientific_name: str | None = None
    confidence: float  # entre 0 et 1


class ImagePredictionResponse(BaseModel):
    region: str  # zone dont le modèle a répondu (antilles, europe)
    is_bird: bool  # verdict du pré-filtre
    bird_score: float  # probabilité qu'il y ait un oiseau (pré-filtre MobileNet ImageNet)
    predictions: list[SpeciesScore]  # vide si ce n'est pas un oiseau
    uncertain: bool  # top 1 sous le seuil de bascule -> le front passe en mode chat
    suggestion: str | None = None
    disclaimer: str = config.AI_DISCLAIMER


class ChatRequest(BaseModel):
    """Toutes les réponses déjà données (le serveur ne garde rien entre deux tours).

    Clé = attribut (voir GET /chat/questions), valeur = un des choix, ou « je ne sais pas ».
    """
    reponses: dict[str, str] = {}


class ChatQuestion(BaseModel):
    attribut: str
    texte: str
    choix: list[str]


class ChatResponse(BaseModel):
    region: str
    predictions: list[SpeciesScore]       # top-3
    question_suivante: ChatQuestion | None
    termine: bool
    nb_reponses: int                       # réponses utiles (hors « je ne sais pas »)
    message: str
    gains: dict[str, float]                # gain d'information de chaque question encore possible (en bits)
    incoherences: list[str] = []           # réponses qui ne correspondent pas à la 1re espèce
    disclaimer: str = config.AI_DISCLAIMER


# ---------- Dépendances : la zone et son modèle (remplaçables dans les tests) ----------
def region_dependency(region: str | None = Query(None, description="antilles ou europe")) -> str:
    region = region or config.DEFAULT_REGION
    if region not in config.REGION_LABELS:
        raise HTTPException(
            status_code=400,
            detail=f"Zone inconnue : « {region} ». Zones disponibles : {', '.join(config.REGION_LABELS)}.",
        )
    return region


def predictor_dependency(region: str = Depends(region_dependency)):
    try:
        return inference.get_predictor(region)
    except inference.ModelNotAvailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def bird_filter_dependency():
    """Renvoie la fonction qui calcule le score oiseau (remplacée par une fausse dans les tests)."""
    try:
        bird_filter._load()
    except bird_filter.FilterNotAvailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return bird_filter.bird_score


def chat_engine_dependency(region: str = Depends(region_dependency)):
    try:
        return chat_mode.get_engine(region)
    except chat_mode.ChatModelNotAvailable as exc:
        # Le détail technique va dans les logs ; l'utilisateur reçoit une phrase qu'il peut comprendre
        logger.warning("questionnaire indisponible region=%s : %s", region, exc)
        raise HTTPException(
            status_code=503,
            detail=f"Le questionnaire n'est pas encore disponible pour la zone {config.REGION_LABELS[region]}.",
        ) from exc


def _question(engine, attribut: str) -> ChatQuestion:
    return ChatQuestion(attribut=attribut, texte=engine.questions[attribut],
                        choix=engine.valeurs[attribut] + [chat_mode.JE_NE_SAIS_PAS])


# ---------- Préchargement des modèles (démarrage à froid sur Cloud Run) ----------
def _precharger():
    """Charge tous les modèles une fois. Une erreur ici n'est pas grave : la route concernée la redira."""
    debut = time.perf_counter()
    for region in config.REGION_LABELS:
        try:
            inference.get_predictor(region)
        except inference.ModelNotAvailable as exc:
            logger.warning("préchargement photo region=%s : %s", region, exc)
        try:
            chat_mode.get_engine(region)
        except chat_mode.ChatModelNotAvailable:
            pass  # pas de questionnaire pour cette zone
    try:
        bird_filter._load()
    except bird_filter.FilterNotAvailable as exc:
        logger.warning("préchargement pré-filtre : %s", exc)
    logger.info("modèles préchargés en %.1f s", time.perf_counter() - debut)


@app.on_event("startup")
def precharger_modeles():
    """En ligne (PRECHARGER_MODELES=1), le serveur charge les modèles dès qu'il démarre, en arrière-plan.
    Le site appelle /manifest à l'ouverture de la page : le serveur se réveille et charge les modèles
    pendant que l'utilisateur choisit sa photo."""
    if config.PRECHARGER_MODELES:
        threading.Thread(target=_precharger, daemon=True).start()


# ---------- Routes ----------
@app.get("/", include_in_schema=False)
def home():
    front = config.FRONTEND_DIST / "index.html"
    if not front.exists() and config.FRONT_URL:
        return RedirectResponse(config.FRONT_URL)
    return FileResponse(front if front.exists() else STATIC_DIR / "index.html")


@app.get("/manifest")
def manifest():
    """Même format que manifest.json publié sur le Hugging Face Hub : utilisé par le front en mode "api"."""
    regions_out = {}
    metriques = {}
    if config.METRICS_JSON.exists():
        metriques = json.loads(config.METRICS_JSON.read_text(encoding="utf-8"))
    for region, label in config.REGION_LABELS.items():
        model_path, classes_json = config.region_files(region)
        if not model_path.exists() or not classes_json.exists():
            continue
        names = json.loads(classes_json.read_text(encoding="utf-8"))
        scores = metriques.get(region)
        # Ordre des classes = ordre alphabétique des dossiers (ImageFolder), comme à l'entraînement
        classes = [
            {"id": slug, "fr": names[slug].get("fr", slug), "sci": names[slug].get("sci") or slug.replace("_", " ")}
            for slug in sorted(names)
        ]
        regions_out[region] = {
            "label": label,
            "version": config.MODEL_VERSIONS[region],
            "architecture": "ConvNeXt-Tiny",
            "img_size": 224,
            "resize": 256,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "classes": classes,
            "chat": config.chat_model_file(region).exists(),  # le questionnaire existe-t-il pour cette zone ?
        }
        if scores:
            regions_out[region]["metrics"] = scores
    return {"updated_at": None, "regions": regions_out}


@app.get("/health")
def health():
    found = {region: config.region_files(region)[0].exists() for region in config.REGION_LABELS}
    return {
        "status": "ok",
        "model_file_found": found.get(config.DEFAULT_REGION, False),  # modèle de la zone par défaut
        "regions": found,
    }


@app.get("/regions")
def regions():
    """Zones proposées dans l'interface, et si leur modèle est présent sur le serveur."""
    return [
        {
            "id": region,
            "label": label,
            "model_file_found": config.region_files(region)[0].exists(),
            "default": region == config.DEFAULT_REGION,
        }
        for region, label in config.REGION_LABELS.items()
    ]


@app.get("/stats")
def stats():
    n = STATS["image_requests"]
    return {
        "image_requests": n,
        "not_bird": STATS["not_bird"],
        "uncertain_predictions": STATS["uncertain"],
        "avg_latency_ms": round(STATS["total_latency_ms"] / n, 1) if n else None,
        "by_region": STATS["by_region"],
        "chat_requests": STATS["chat_requests"],
    }


@app.post("/predict/image", response_model=ImagePredictionResponse)
async def predict_image(
    file: UploadFile = File(...),
    region: str = Depends(region_dependency),
    predictor=Depends(predictor_dependency),
    bird_score=Depends(bird_filter_dependency),
):
    """Use case 1 : une photo -> les espèces les plus probables avec un pourcentage de confiance.

    1. Pré-filtre : si ce n'est pas un oiseau, on s'arrête là (pas de nom d'espèce inventé).
    2. CNN de la zone : top 3 des espèces.
    3. Si le top 1 est sous le seuil de bascule (80 %), `uncertain: true` : le front passe en mode chat.

    `?region=antilles` ou `?region=europe` choisit le modèle (par défaut : DEFAULT_REGION).
    """
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier doit être une image (jpg, png...).")
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Image trop lourde (max {config.MAX_UPLOAD_MB} Mo).")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Image illisible.") from exc

    start = time.perf_counter()
    STATS["image_requests"] += 1
    STATS["by_region"][region] = STATS["by_region"].get(region, 0) + 1

    # 1. Pré-filtre : est-ce un oiseau ?
    score = await run_in_threadpool(bird_score, image)
    if not bird_filter.is_bird(score):
        STATS["not_bird"] += 1
        STATS["total_latency_ms"] += (time.perf_counter() - start) * 1000
        logger.info("predict region=%s pas un oiseau (score=%.3f)", region, score)
        return ImagePredictionResponse(
            region=region, is_bird=False, bird_score=round(score, 4), predictions=[], uncertain=False,
            suggestion="Je ne vois pas d'oiseau sur cette photo. Essaie une photo où l'oiseau est bien visible.",
        )

    # 2. Espèce
    predictions = await run_in_threadpool(predictor.predict, image, config.TOP_K)
    latency_ms = (time.perf_counter() - start) * 1000

    # 3. Seuil de bascule vers le mode chat
    uncertain = predictions[0].confidence < config.CONFIDENCE_THRESHOLD
    STATS["uncertain"] += int(uncertain)
    STATS["total_latency_ms"] += latency_ms
    logger.info("predict region=%s top1=%s conf=%.3f latency_ms=%.0f", region, predictions[0].species_id,
                predictions[0].confidence, latency_ms)

    return ImagePredictionResponse(
        region=region,
        is_bird=True,
        bird_score=round(score, 4),
        predictions=[
            SpeciesScore(species_id=p.species_id, name_fr=p.name_fr,
                         scientific_name=p.scientific_name, confidence=round(p.confidence, 4))
            for p in predictions
        ],
        uncertain=uncertain,
        suggestion=(f"Moins de {config.CONFIDENCE_THRESHOLD:.0%} de confiance : décris l'oiseau en mode chat (POST /chat)."
                    if uncertain else None),
    )


@app.get("/chat/questions", response_model=list[ChatQuestion])
def chat_questions(engine=Depends(chat_engine_dependency)):
    """Les 12 questions du mode chat et leurs réponses possibles."""
    return [_question(engine, a) for a in engine.attributs]


@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    region: str = Depends(region_dependency),
    engine=Depends(chat_engine_dependency),
):
    """Use case 2 : identification par description (ML classique, Bloc 03).

    1er appel avec `{"reponses": {}}` : l'API renvoie la question la plus utile à poser.
    Ensuite, renvoyer toutes les réponses à chaque tour jusqu'à `termine: true`.
    """
    try:
        result = engine.tour(request.reponses)
    except chat_mode.InvalidAnswer as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    STATS["chat_requests"] += 1
    top, conf = result.predictions[0]
    logger.info("chat region=%s reponses=%d top1=%s conf=%.3f question=%s", region, result.nb_reponses,
                top["id"], conf, result.question)
    return ChatResponse(
        region=region,
        predictions=[
            SpeciesScore(species_id=e["id"], name_fr=e["fr"], scientific_name=e.get("sci"), confidence=round(p, 4))
            for e, p in result.predictions[: config.TOP_K]
        ],
        question_suivante=_question(engine, result.question) if result.question else None,
        termine=result.termine,
        nb_reponses=result.nb_reponses,
        message=chat_mode.phrase(result),
        gains=result.gains,
        incoherences=result.incoherences,
    )


# Déclarée en dernier : sinon elle intercepterait /health, /manifest, /stats...
@app.get("/{name}", include_in_schema=False)
def front_file(name: str):
    """Logo et icônes du front (frontend/public), servis à la racine comme sur GitHub Pages."""
    if name not in {"favicon.svg", "favicon.png", "logo.png", "apple-touch-icon.png"}:
        raise HTTPException(status_code=404)
    icon = config.FRONTEND_DIST / name
    if not icon.exists():
        raise HTTPException(status_code=404)
    return FileResponse(icon)
