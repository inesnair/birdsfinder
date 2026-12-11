"""Tests de l'API avec un prédicteur factice : pas besoin de torch ni de modèle entraîné."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config, inference
from app.inference import Prediction
from app.main import STATS, app, bird_filter_dependency, predictor_dependency


class FakePredictor:
    def __init__(self, top_confidence: float):
        self.top = top_confidence

    def predict(self, image, top_k):
        rest = (1 - self.top) / 2
        return [
            Prediction("mesange_bleue", "Mésange bleue", "Cyanistes caeruleus", self.top),
            Prediction("mesange_noire", "Mésange noire", "Periparus ater", rest),
            Prediction("mesange_nonnette", "Mésange nonnette", "Poecile palustris", rest),
        ][:top_k]


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (30, 120, 200)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def client():
    use_bird_score(0.95)  # par défaut, le faux pré-filtre voit un oiseau
    yield TestClient(app)
    app.dependency_overrides.clear()


def use_bird_score(score: float):
    app.dependency_overrides[bird_filter_dependency] = lambda: (lambda image: score)


def use_fake(confidence: float):
    app.dependency_overrides[predictor_dependency] = lambda: FakePredictor(confidence)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_confident(client):
    use_fake(0.9)
    response = client.post("/predict/image", files={"file": ("oiseau.png", png_bytes(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 3
    assert body["predictions"][0]["name_fr"] == "Mésange bleue"
    assert body["predictions"][0]["confidence"] == 0.9
    assert body["uncertain"] is False
    assert body["suggestion"] is None


def test_predict_uncertain_suggests_chat(client):
    use_fake(0.3)
    response = client.post("/predict/image", files={"file": ("oiseau.png", png_bytes(), "image/png")})
    body = response.json()
    assert body["uncertain"] is True
    assert "chat" in body["suggestion"]


def test_rejects_non_image(client):
    use_fake(0.9)
    response = client.post("/predict/image", files={"file": ("note.txt", b"bonjour", "text/plain")})
    assert response.status_code == 400


def test_rejects_corrupted_image(client):
    use_fake(0.9)
    response = client.post("/predict/image", files={"file": ("faux.png", b"pas une image", "image/png")})
    assert response.status_code == 400


def test_returns_503_when_model_missing(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "absent.pt")
    inference.get_predictor.cache_clear()
    response = client.post("/predict/image", files={"file": ("oiseau.png", png_bytes(), "image/png")})
    assert response.status_code == 503
    assert "Modèle introuvable" in response.json()["detail"]


def test_stats_count_requests(client):
    use_fake(0.9)
    before = STATS["image_requests"]
    client.post("/predict/image", files={"file": ("oiseau.png", png_bytes(), "image/png")})
    assert client.get("/stats").json()["image_requests"] == before + 1


def test_response_contains_default_region(client):
    use_fake(0.9)
    response = client.post("/predict/image", files={"file": ("oiseau.png", png_bytes(), "image/png")})
    assert response.json()["region"] == config.DEFAULT_REGION


def test_predict_with_europe_region(client):
    use_fake(0.9)
    response = client.post("/predict/image?region=europe", files={"file": ("oiseau.png", png_bytes(), "image/png")})
    assert response.status_code == 200
    assert response.json()["region"] == "europe"
    assert STATS["by_region"]["europe"] >= 1


def test_unknown_region_is_rejected(client):
    use_fake(0.9)
    response = client.post("/predict/image?region=mars", files={"file": ("oiseau.png", png_bytes(), "image/png")})
    assert response.status_code == 400
    assert "Zone inconnue" in response.json()["detail"]


def test_europe_model_missing_gives_503_but_antilles_unaffected(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_PATH_EUROPE", tmp_path / "absent_europe.pt")
    inference.get_predictor.cache_clear()
    response = client.post("/predict/image?region=europe", files={"file": ("oiseau.png", png_bytes(), "image/png")})
    assert response.status_code == 503
    assert "absent_europe.pt" in response.json()["detail"]


def test_regions_lists_availability(client, monkeypatch, tmp_path):
    present = tmp_path / "antilles.pt"
    present.write_bytes(b"x")
    monkeypatch.setattr(config, "MODEL_PATH", present)
    monkeypatch.setattr(config, "MODEL_PATH_EUROPE", tmp_path / "absent.pt")
    body = {r["id"]: r for r in client.get("/regions").json()}
    assert body["antilles"]["model_file_found"] is True
    assert body["europe"]["model_file_found"] is False
    assert sum(r["default"] for r in body.values()) == 1


def test_manifest_lists_regions_with_models(client, monkeypatch, tmp_path):
    model = tmp_path / "europe.pt"
    model.write_bytes(b"x")
    classes = tmp_path / "classes_europe.json"
    classes.write_text(
        '{"Turdus_merula": {"fr": "Merle noir", "sci": "Turdus merula"}, "Erithacus_rubecula": {"fr": "Rougegorge familier"}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "MODEL_PATH_EUROPE", model)
    monkeypatch.setattr(config, "CLASSES_JSON_EUROPE", classes)
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "absent.pt")
    body = client.get("/manifest").json()
    assert list(body["regions"]) == ["europe"]
    europe = body["regions"]["europe"]
    assert [c["id"] for c in europe["classes"]] == ["Erithacus_rubecula", "Turdus_merula"]  # ordre alphabétique
    assert europe["classes"][0]["sci"] == "Erithacus rubecula"
    assert europe["version"] == config.MODEL_VERSIONS["europe"]   # une version par zone, pas celle des Antilles


def test_manifest_gives_scores_and_chat_availability(client, monkeypatch, tmp_path):
    model = tmp_path / "antilles.pt"
    model.write_bytes(b"x")
    classes = tmp_path / "classes.json"
    classes.write_text('{"Coereba_flaveola": {"fr": "Sucrier à ventre jaune"}}', encoding="utf-8")
    scores = tmp_path / "metriques.json"
    scores.write_text('{"antilles": {"test_acc": 0.881, "test_top3": 0.993}}', encoding="utf-8")
    chat = tmp_path / "chat_antilles.joblib"
    chat.write_bytes(b"x")
    monkeypatch.setattr(config, "MODEL_PATH", model)
    monkeypatch.setattr(config, "CLASSES_JSON", classes)
    monkeypatch.setattr(config, "METRICS_JSON", scores)
    monkeypatch.setattr(config, "CHAT_MODEL_PATH", chat)
    monkeypatch.setattr(config, "MODEL_PATH_EUROPE", tmp_path / "absent.pt")
    antilles = client.get("/manifest").json()["regions"]["antilles"]
    assert antilles["metrics"]["test_acc"] == 0.881
    assert antilles["chat"] is True


def test_real_species_names_are_the_same_for_photo_and_chat():
    # Même nom pour une espèce dans le mode photo et dans le questionnaire
    import csv
    import json

    noms_photo = {k: v["fr"] for k, v in json.loads(config.CLASSES_JSON.read_text(encoding="utf-8")).items()}
    chemin = config.BASE_DIR / "data" / "bloc03" / "observations_simulees_antilles.csv"
    with chemin.open(encoding="utf-8") as f:
        noms_chat = {ligne["espece_id"]: ligne["nom_fr"] for ligne in csv.DictReader(f)}
    for espece, nom in noms_chat.items():
        assert noms_photo[espece] == nom, espece


# ---------- Pré-filtre « est-ce un oiseau ? » et seuil de bascule ----------
def test_not_a_bird_gives_no_species(client):
    use_fake(0.9)
    use_bird_score(0.1)  # photo de ciel, de singe...
    before = STATS["not_bird"]
    body = client.post("/predict/image", files={"file": ("ciel.png", png_bytes(), "image/png")}).json()
    assert body["is_bird"] is False
    assert body["predictions"] == []
    assert "pas d'oiseau" in body["suggestion"]
    assert STATS["not_bird"] == before + 1


def test_bird_gives_species_and_score(client):
    use_fake(0.9)
    body = client.post("/predict/image", files={"file": ("oiseau.png", png_bytes(), "image/png")}).json()
    assert body["is_bird"] is True
    assert body["bird_score"] == 0.95
    assert len(body["predictions"]) == 3


def test_switch_threshold_is_80_percent(client):
    use_fake(0.63)  # la frégate prise pour un héron à 63 % doit basculer en mode chat
    assert client.post("/predict/image", files={"file": ("o.png", png_bytes(), "image/png")}).json()["uncertain"] is True
    use_fake(0.8)
    assert client.post("/predict/image", files={"file": ("o.png", png_bytes(), "image/png")}).json()["uncertain"] is False


def test_response_contains_ai_disclaimer(client):
    use_fake(0.9)
    body = client.post("/predict/image", files={"file": ("oiseau.png", png_bytes(), "image/png")}).json()
    assert "intelligence artificielle" in body["disclaimer"]


def test_docs_ouvert_sans_mot_de_passe(client, monkeypatch):
    monkeypatch.setattr(config, "DOCS_PASSWORD", "")
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_docs_protege_par_mot_de_passe(client, monkeypatch):
    monkeypatch.setattr(config, "DOCS_USER", "ines")
    monkeypatch.setattr(config, "DOCS_PASSWORD", "secret-de-test")
    assert client.get("/docs").status_code == 401
    assert client.get("/openapi.json").status_code == 401
    assert client.get("/docs", auth=("ines", "mauvais")).status_code == 401
    assert client.get("/docs", auth=("ines", "secret-de-test")).status_code == 200
    assert client.get("/openapi.json", auth=("ines", "secret-de-test")).status_code == 200
    # Les routes utilisées par le site restent ouvertes
    assert client.get("/health").status_code == 200
