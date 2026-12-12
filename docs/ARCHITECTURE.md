# Architecture de Voyagini v2

## Vue d'ensemble

```
message ─► Langue (Naive Bayes, n-grammes de caractères)
        ─► Intention (35 intentions, hors sujet inclus ; modèle retenu : models/v2/selection.json)
        ─► Entités (LOC, DATE, DURATION, BUDGET, TRAVELERS ; règles + encodeur fine-tuné)
        ─► Dialogue (mémoire du voyage, question ciblée, transfert à un conseiller)
        ─► Données réelles (API)      ─┐
        ─► Recherche documentaire (RAG) ├─► Génération (LLM + secours) ou réponse hors-ligne
                                        ─┘
```

| Couche | Fichier | Rôle |
|---|---|---|
| Configuration | `src/config.py`, `.env` | chemins, taxonomie (`INTENTS`), entités ; clés API uniquement dans `.env` |
| Texte | `src/text_utils.py`, `src/resources.py` | normalisation arabe/latin, tokenisation avec positions, gazetteer |
| Langue | `src/language_detection.py` | Naive Bayes sur n-grammes de caractères (5 classes) |
| Intention | `src/intent_models.py` | MLP NumPy fait main, k-NN, encodeur fine-tuné ; représentations TF-IDF ou encodeur gelé |
| Entités | `src/entities.py` (+ `src/ner.py`) | règles v2 + encodeur fine-tuné en tokens BIO + hybride |
| Filtre voyage / hors voyage | `src/travel_filter.py` | modèle binaire e5 fine-tuné + fusion avec le classifieur d'intentions + règle achat / vente (derja) ; Isolation Forest en second avis optionnel |
| Pipeline | `src/pipeline.py` | enchaîne langue → intention → filtre (aligne l'intention sur sa décision) → entités → plan d'appel API |
| Dialogue | `src/dialogue.py` | slots (destination, origine, date, durée, budget, voyageurs), question, transfert |
| API | `src/integrations/` | météo, change, géographie, Wikipedia, statut de vol ; cache disque, logs sans clé |
| RAG | `src/rag.py`, `scripts/build_kb.py` | documents → segments → embeddings e5 → index NumPy → recherche |
| Réponse | `src/responder.py`, `src/llm.py` | orchestration, prompt, secours entre LLM, réponse hors-ligne |
| Profils | `src/profiles.py` | mémoire durable par pseudo (conversation, profil), effaçable |
| Faits destinations | `src/destination_facts.py` | climat du mois + niveau de prix vs Tunisie -> classement de destinations |
| Import documents | `src/kb_import.py` | .pdf / .docx / .md / .txt -> `data/kb/agence/` + réindexation ; documents fictifs désactivables |
| Suivi | `src/monitoring.py` | lecture des journaux et de l'activité (onglet 📈 Suivi) |
| Assistant carte | `src/hotel_assistant.py` | question -> filtres (règles puis LLM validé) + hôtels OSM recommandés ; noms inventés rejetés |
| Interface | `app/streamlit_app.py` | chat, carte des hôtels, destinations, outils, modèles, évaluation humaine |
| Journal | `src/logging_setup.py` | `logs/voyagini.log` (rotation), jamais de clé ni de texte de message |

## Décisions et leurs raisons

**Un filtre voyage / hors voyage dédié (12/12), en plus des 35 intentions.** Au départ, le hors-sujet n'était qu'une intention parmi 35 ; mesuré, ce choix laissait passer 86 % des « faux amis » (« acheter une voiture à Sousse »). Un modèle binaire entraîné sur ces pièges, fusionné avec le classifieur d'intentions, en rejette 85 % (test, 100 pièges) ; le pipeline aligne ensuite l'intention sur la décision du filtre. Le MLP garde la structure hiérarchique : une tête catégorie et une tête intention, l'intention étant choisie parmi les enfants de la catégorie prédite.

**Aucune régression logistique** (demande explicite). Candidats comparés : MLP NumPy fait main sur TF-IDF, k-NN et MLP sur embeddings gelés (multilingual-e5-small, paraphrase-multilingual-MiniLM), multilingual-e5-small fine-tuné. Le modèle retenu est celui qui a le meilleur F1 macro sur la **validation** ; le test et le challenge ne servent qu'à rapporter les scores.

**Un seul encodeur pré-entraîné (multilingual-e5-small)** pour les intentions, les entités et le RAG : un seul téléchargement (~470 Mo), un modèle multilingue (dont l'arabe), assez petit pour tourner sur CPU.

**Base vectorielle NumPy.** Mesuré sur 1 053 segments : 0,24 ms par recherche (FAISS : 0,03 ms, mêmes résultats). L'encodage de la question coûte ~9 ms. FAISS et ChromaDB n'apportent rien à cette taille.

**« Je ne sais pas » dans le RAG.** Un seuil de score ne sépare pas les questions sans réponse : avec e5, les scores sont trop resserrés (0/5 rejetées sur le test). La règle retenue : quand la destination demandée n'a pas de guide dans la base, le bot dit qu'il n'a pas l'information au lieu de citer une autre ville.

**Jamais de prix simulé.** Aucune API gratuite accessible ne fournit de prix ni de disponibilités de vols ou d'hôtels (Amadeus Self-Service a fermé le 17/07/2026). Le bot le dit et propose un conseiller. Les documents de l'agence de démonstration ne contiennent aucun prix.

**Séparation train / test par famille de LLM.** Le train est généré par gpt-oss (Groq) et le test par Gemini, avec une consigne de style différente. `scripts/build_dataset.py` vérifie automatiquement qu'aucune famille de modèles n'est commune aux deux. Le challenge est écrit à la main.

## Flux d'une réponse (`Voyagini.respond`)

1. `pipeline.analyze` : langue, intention (+ 3 meilleures hypothèses), entités avec positions.
2. Message court et peu sûr (≤ 4 mots, confiance < 0,55) : l'intention précédente est reprise (« et en septembre ? »).
3. `update_slots` : les entités remplissent les slots, qui sont conservés d'un message à l'autre.
4. Salutation, remerciement, hors sujet : réponse directe, sans LLM ni API.
5. Modèle peu sûr (< 0,4) entre deux intentions aux traitements différents : il propose les deux options (« 1 ou 2 ») ; la réponse « 1 » ou « 2 » est reconnue au message suivant.
6. Sinon : une question au plus sur l'information indispensable manquante ; données réelles ; extraits RAG (limités au guide de la destination si elle est connue) ; génération par le LLM avec règles strictes (citer [n], ne rien inventer) ; à défaut de LLM, réponse hors-ligne construite avec les mêmes données.
7. Vérification des chiffres : tout prix, température, taux ou pourcentage de la réponse du LLM doit figurer dans les données fournies ; sinon une réécriture, puis la réponse hors ligne.
8. Réservation, annulation, demande explicite ou deux messages incompris : transfert à un conseiller, avec un résumé du voyage, enregistré dans `data/feedback/handoff.jsonl` (démonstration).

## Sécurité et données

- Clés API : `.env` (ignoré par git) ou barre latérale (session seulement) ; jamais dans le code, les logs ni les messages d'erreur (`BaseConnector` masque la clé).
- Cache des réponses d'API dans `data/cache/` (durée de vie par connecteur), ignoré par git.
- Règles d'usage respectées : Nominatim (User-Agent, 1 requête/s, cache 30 jours), Wikimedia (respect de `Retry-After`).
- Le chatbot rappelle de ne jamais saisir de numéro de carte ni de passeport dans la conversation.
