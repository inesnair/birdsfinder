"""
Empreinte carbone de BirdsFinder, mesurée avec CodeCarbon.

Usage (sur le PC, environnement virtuel activé, modèle dans models/best.pt) :
    pip install codecarbon
    python -m src.mesure_carbone chemin/vers/photos --region antilles

Chaque photo suit exactement le chemin de l'API : pré-filtre « oiseau ? » puis CNN de la zone.
Le chargement des modèles n'est pas compté (il n'a lieu qu'une fois au démarrage de l'API) :
on mesure le coût d'UNE identification, c'est le chiffre utile pour une appli.
Résultat : affiché à l'écran + une ligne ajoutée à reports/emissions.csv.

Le mix électrique français est utilisé (country_iso_code="FRA") : mesure hors ligne, reproductible.

Pour l'entraînement (Colab), entourer la cellule d'entraînement :
    from codecarbon import EmissionsTracker
    tracker = EmissionsTracker(project_name="birdsfinder-entrainement", output_dir="reports")
    tracker.start()
    ...  # entraînement
    print(tracker.stop(), "kg CO2e")
"""
import argparse
import time
from pathlib import Path

from PIL import Image

from app import bird_filter, inference

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", help="dossier de photos (sous-dossiers acceptés)")
    ap.add_argument("--region", default="antilles")
    ap.add_argument("--max", type=int, default=200, help="nombre maximum de photos")
    args = ap.parse_args()

    from codecarbon import OfflineEmissionsTracker

    photos = sorted(p for p in Path(args.photos).rglob("*") if p.suffix.lower() in EXTENSIONS)[: args.max]
    if not photos:
        raise SystemExit(f"Aucune photo trouvée dans {args.photos}")

    # Chargement des modèles AVANT la mesure
    predictor = inference.get_predictor(args.region)
    bird_filter._load()

    Path("reports").mkdir(exist_ok=True)
    tracker = OfflineEmissionsTracker(
        project_name=f"birdsfinder-inference-{args.region}",
        country_iso_code="FRA",
        output_dir="reports",
        log_level="error",
    )
    tracker.start()
    start = time.perf_counter()
    oiseaux = 0
    for path in photos:
        image = Image.open(path).convert("RGB")
        if bird_filter.is_bird(bird_filter.bird_score(image)):
            predictor.predict(image, 3)
            oiseaux += 1
    duree = time.perf_counter() - start
    kg = tracker.stop()
    energie_kwh = tracker.final_emissions_data.energy_consumed

    n = len(photos)
    print(f"{n} photos analysées ({oiseaux} reconnues comme oiseaux) en {duree:.1f} s")
    print(f"Énergie       : {energie_kwh * 1000:.3f} Wh")
    print(f"Émissions     : {kg * 1000:.3f} g CO2e au total")
    print(f"Par photo     : {kg * 1e6 / n:.2f} mg CO2e ({duree / n * 1000:.0f} ms)")
    print(f"Pour 1000 identifications : {kg * 1e6 / n:.1f} g CO2e")
    print("Détail : reports/emissions.csv")


if __name__ == "__main__":
    main()
