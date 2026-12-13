// Mode chat : l'utilisateur décrit l'oiseau en répondant à des questions (modèle scikit-learn, POST /chat).
// L'API ne garde rien entre deux tours : on lui renvoie toutes les réponses à chaque fois.
import { useEffect, useState } from "react";
import { config } from "../config";
import type { RegionModel } from "../lib/manifest";
import { pct } from "./format";
import { AiDisclaimer } from "./AiDisclaimer";

interface ChatTurn {
  predictions: { species_id: string; name_fr: string; scientific_name?: string; confidence: number }[];
  question_suivante: { attribut: string; texte: string; choix: string[] } | null;
  termine: boolean;
  nb_reponses: number;
  message: string;
}

export function ChatMode({ region }: { region: RegionModel }) {
  const [reponses, setReponses] = useState<Record<string, string>>({});
  const [turn, setTurn] = useState<ChatTurn | null>(null);
  const [error, setError] = useState<string | null>(null);

  // À chaque nouvelle réponse : on demande la question suivante (ou le résultat final)
  useEffect(() => {
    if (config.inference !== "api") return;
    setError(null);
    fetch(`${config.apiBaseUrl}/chat?region=${encodeURIComponent(region.id)}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ reponses }),
    })
      .then(async (r) => {
        const body = await r.json().catch(() => ({}));
        if (r.status === 503) throw new Error(body.detail || "Le questionnaire n'est pas disponible pour le moment.");
        if (!r.ok) {
          console.error("mode chat", r.status, body);   // le détail technique reste dans la console
          throw new Error("Le questionnaire n'a pas pu répondre. Réessaie dans un instant.");
        }
        setTurn(body as ChatTurn);
      })
      .catch((e: Error) =>
        setError(e instanceof TypeError ? "Impossible de joindre le serveur. Vérifie ta connexion et réessaie." : e.message),
      );
  }, [reponses, region.id]);

  if (config.inference !== "api") {
    return <div className="notice plain"><p>Le mode chat a besoin de l'API du projet (build avec VITE_INFERENCE=api).</p></div>;
  }
  if (error) return <div className="notice danger"><p>{error}</p></div>;
  if (!turn) return <p className="hint">Préparation des questions…</p>;

  const question = turn.question_suivante;
  return (
    <div className="chat">
      <p className="chat-message">
        {/* Avant la 1re réponse, le modèle ne sait rien : on n'annonce pas d'espèce */}
        {turn.nb_reponses === 0 && !turn.termine
          ? "Réponds à quelques questions, je cherche l'oiseau avec toi."
          : turn.message}
      </p>

      {question && !turn.termine && (
        <div className="chat-question">
          <p><strong>{question.texte}</strong></p>
          <div className="chat-choices">
            {question.choix.map((c) => (
              <button key={c} type="button" className="btn secondary small"
                onClick={() => setReponses({ ...reponses, [question.attribut]: c })}>
                {c}
              </button>
            ))}
          </div>
        </div>
      )}

      {turn.termine && (
        <>
          {/* Que des « je ne sais pas » : aucune espèce n'est proposée */}
          {turn.nb_reponses > 0 && (
          <ol className="alternatives" aria-label="Espèces les plus probables">
            {turn.predictions.map((p) => (
              <li key={p.species_id}>
                <span className="alt-name">{p.name_fr} <em>{p.scientific_name}</em></span>
                <span>{pct(p.confidence)}</span>
              </li>
            ))}
          </ol>
          )}
          <button type="button" className="btn ghost small" onClick={() => setReponses({})}>
            Recommencer les questions
          </button>
        </>
      )}
      <AiDisclaimer />
    </div>
  );
}
