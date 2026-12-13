# Registre des traitements de BirdsFinder (article 30 du RGPD)

Projet de formation, version de démonstration. Mise à jour : 13 décembre 2026.
Toute évolution doit être reportée ici **et** dans la page Confidentialité de l'application (`frontend/src/pages/Privacy.tsx`).

**Responsable du traitement :** Inès, porteuse du projet BirdsFinder (formation Alyra). Contact : adresse définie dans `VITE_CONTACT_EMAIL`.

## Principes de conception (article 25 : protection des données dès la conception et par défaut)

| Principe | Mise en œuvre |
|---|---|
| Minimisation | Identification sans compte. La photo est envoyée à l'API, analysée en mémoire puis oubliée : elle n'est jamais enregistrée. |
| Par défaut | Case « lieu » décochée par défaut ; jamais de lieu pour un import depuis un ordinateur. |
| Pas de serveur de comptes | Mode démo : le compte est fictif, l'ornithotèque et les corrections restent dans le navigateur de la personne (stockage local). Rien n'est envoyé à un serveur. |
| Pas de métadonnées | Photos de correction redessinées puis réencodées (EXIF, GPS et appareil supprimés), 1024 px au plus. |
| Droits en libre-service | Export JSON et suppression des données depuis la page Compte. |
| Pas de traceurs | Aucune mesure d'audience ni publicité ; stockage local strictement nécessaire : pas de bandeau cookies requis. |
| Transparence (AI Act, art. 50) | Chaque résultat indique qu'il est généré par une IA et peut être inexact. |

## Traitements

### T1. Identification d'un oiseau (photo ou questionnaire)
- **Finalité :** proposer l'espèce d'un oiseau photographié ou décrit.
- **Données :** aucune donnée conservée. La photo (ou les réponses au questionnaire) est envoyée à l'API sur Google Cloud Run (région Paris), traitée en mémoire puis oubliée, sans journalisation de l'image.
- **Base légale :** sans objet (pas de collecte). Données techniques (adresse IP) vues par les hébergeurs du site et de l'API.

### T2. Compte et ornithotèque (mode démo)
- **Finalité :** montrer les parcours amateur et professionnel sans vrai compte.
- **Données :** profil fictif, liste des oiseaux identifiés (espèce, confiance, date, note libre), lieu facultatif, corrections proposées.
- **Où :** uniquement dans le navigateur de la personne ; elle peut tout exporter ou tout supprimer depuis la page Compte.
- **Lieu des observations :** latitude et longitude seulement si la case est cochée (position du téléphone ou position inscrite dans la photo) ; jamais pour un import depuis un ordinateur.

## Sous-traitants et transferts

| Prestataire | Rôle | Localisation des données | Encadrement |
|---|---|---|---|
| Google Cloud Run | Hébergement de l'API (analyse en mémoire) | UE (Paris) | DPA Google Cloud |
| GitHub (Microsoft) | Hébergement du site, journaux techniques | Monde | Data Privacy Framework / DPA GitHub |

## Analyse d'impact (AIPD)

Pas d'AIPD obligatoire : pas de traitement à grande échelle, pas de données sensibles, pas de profilage, aucune donnée personnelle conservée par le projet.

## Droits des personnes

Les données du mode démo restent sur l'appareil : la personne les exporte ou les supprime elle-même. Pour toute question : l'adresse de contact, réponse sous un mois. Réclamation possible auprès de la CNIL.
