// Mention de transparence (AI Act, art. 50) : l'utilisateur doit savoir que la réponse vient d'une IA.
import { config } from "../config";

export function AiDisclaimer() {
  return <p className="ai-disclaimer">{config.aiDisclaimer}</p>;
}
