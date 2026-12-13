/// <reference types="vite/client" />
// Réglages lus au moment du build (variables VITE_*, voir .env.example).
const env = import.meta.env;

export const config = {
  apiBaseUrl: ((env.VITE_API_BASE_URL as string) || "").replace(/\/$/, ""),
  controllerName: (env.VITE_CONTROLLER_NAME as string) || "Inès (projet BirdsFinder, formation Alyra)",
  contactEmail: (env.VITE_CONTACT_EMAIL as string) || "",
  baseUrl: (env.BASE_URL as string) || "/",
  /** Seuil de bascule : en dessous de 80 % pour la 1re espèce, on passe en mode chat (même seuil que l'API). */
  uncertainThreshold: 0.8,
  /** Mention de transparence (AI Act, art. 50), identique à celle renvoyée par l'API. */
  aiDisclaimer:
    "Réponse générée automatiquement par une intelligence artificielle. Elle peut être inexacte : " +
    "vérifie avec un guide d'identification ou une association naturaliste avant de t'y fier.",
};
