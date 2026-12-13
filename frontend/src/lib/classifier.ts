// Reconnaissance d'une photo : elle est envoyée à l'API FastAPI (POST /predict/image).
import { config } from "../config";
import type { RegionModel, Species } from "./manifest";

export interface Prediction {
  species: Species;
  confidence: number;
}

/** isBird : verdict du pré-filtre « est-ce un oiseau ? ». */
export interface ClassifyResult {
  isBird: boolean;
  predictions: Prediction[];
}

export async function classify(model: RegionModel, file: Blob, topK = 3): Promise<ClassifyResult> {
  const form = new FormData();
  form.append("file", file, "photo.jpg");
  const response = await fetch(`${config.apiBaseUrl}/predict/image?region=${encodeURIComponent(model.id)}`, {
    method: "POST",
    body: form,
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `L'API a répondu ${response.status}.`);
  const byId = new Map(model.classes.map((s) => [s.id, s]));
  const predictions = (body.predictions as { species_id: string; name_fr: string; scientific_name?: string; confidence: number }[])
    .slice(0, topK)
    .map((p) => ({
      species: byId.get(p.species_id) ?? { id: p.species_id, fr: p.name_fr, sci: p.scientific_name ?? "" },
      confidence: p.confidence,
    }));
  return { isBird: body.is_bird !== false, predictions };
}
