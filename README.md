# Voyagini v2 — chatbot multilingue d'agence de voyage
**Mini-projet GLSI3 · ISTIC 2026-2027**

[![tests](https://github.com/mohamedademhattay/voyagini/actions/workflows/tests.yml/badge.svg)](https://github.com/mohamedademhattay/voyagini/actions/workflows/tests.yml)

| Intention F1, challenge écrit à la main | Intention F1, test indépendant | Pièges hors voyage rejetés | Entités F1, test |
|---|---|---|---|
| 0,40 → **0,83** | 0,24 → **0,71** | 14 % → **85 %** | 0,55 → **0,80** |

Avant (v1) → après (v2), mêmes jeux ; écarts significatifs (McNemar p < 10⁻¹⁴), stables sur 4 graines aléatoires.
Détail et limites : [rapport final](docs/RAPPORT_FINAL.md).

| Conversation en tunisien (arabizi), données réelles | Filtre voyage / hors voyage | Rigueur de l'évaluation dans l'app |
|---|---|---|
| ![Chat en arabizi](docs/images/chat_arabizi.jpg) | ![Analyse d'un piège](docs/images/analyse_piege.jpg) | ![Onglet Modèles](docs/images/rigueur_modeles.jpg) |

Voyagini comprend les messages en **français, anglais, arabe standard, tunisien en graphie arabe et tunisien en graphie latine (arabizi)**. Pour chaque message, il :
1. détecte la langue ;
2. reconnaît l'**intention** parmi 35 (salutation, recherche ou réservation de vol, hôtel, voyage organisé, circuit, disponibilité, conditions de réservation, annulation, visa, transport, météo, change… ou hors sujet) ;
3. extrait les **entités** : lieux, dates, durées, budget, nombre de voyageurs ;
4. **se souvient du voyage** d'un message à l'autre et pose **une** question quand une information indispensable manque ;
5. consulte des **données réelles** (météo, change, géographie, Wikipedia, hôtels OpenStreetMap, statut de vol) et une **base documentaire (RAG)** dont il cite les sources ;
6. rédige la réponse avec un LLM (Groq, avec secours Gemini), ou sans LLM en mode hors ligne ;
7. transmet à un **conseiller humain** une réservation, une annulation ou une demande explicite.

Autres fonctions :
- **Demande de précision** : quand le modèle hésite (confiance < 0,4) entre deux intentions qui mènent à des traitements différents, il propose les deux (« répondez 1 ou 2 ») au lieu de deviner.
- **Vérification des chiffres** : un prix, une température, un taux ou un pourcentage écrit par le LLM doit figurer dans les données fournies. Sinon, le LLM réécrit sa réponse ; s'il recommence, la réponse hors ligne prend le relais.
- **Réponses en flux** (affichées au fil de l'écriture) et **saisie vocale** (micro, transcription Whisper par Groq ou OpenAI).
- **Mémoire durable** par pseudo : dernière conversation et profil (destinations demandées, budget, voyageurs) pour personnaliser les réponses. Le client peut effacer ses données.
- **Formulaire de devis** pré-rempli après un transfert vers un conseiller.
- **Recommandation par climat et niveau de prix** : climat moyen du mois (Open-Meteo, 2021-2025) et niveau de prix par rapport à la Tunisie (Banque mondiale). C'est un indice, jamais un prix.
- **Documents de l'agence** (onglet 📚 Documents) : import .pdf, .docx, .md ou .txt ; ils passent avant les documents fictifs, désactivables.
- **Suivi d'usage** (onglet 📈 Suivi) : intentions, langues, modes de réponse, temps de réponse, transferts, devis, avis.

Sur la **carte des hôtels**, un assistant IA répond à une question en langage naturel (« un 4 étoiles à Djerba avec un site web ») : il applique les filtres à la carte et entoure en or les hôtels recommandés, choisis uniquement parmi les hôtels réels d'OpenStreetMap (`src/hotel_assistant.py`).

> **Honnêteté** : tous les scores de ce document sont mesurés par les scripts du projet. Le chatbot **n'invente jamais de prix ni de disponibilités** : aucune API gratuite accessible n'en fournit (Amadeus Self-Service a fermé le 17/07/2026), il le dit et propose un conseiller.

Documents : [audit et plan](docs/AUDIT_ET_PLAN.md) · [architecture](docs/ARCHITECTURE.md) · [rapport final avant/après](docs/RAPPORT_FINAL.md) · [démo de soutenance](docs/DEMO.md) · [kit d'évaluation humaine](docs/KIT_EVALUATION_HUMAINE.md)

---

## 1. Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac : source .venv/bin/activate
pip install -r requirements.txt   # avec GPU NVIDIA : installer d'abord torch CUDA (voir requirements.txt)
copy .env.example .env            # puis renseigner GROQ_API_KEY (gratuit) ; les API de données n'ont pas besoin de clé
```
Python 3.11 recommandé. Au premier lancement, l'encodeur `intfloat/multilingual-e5-small` (~470 Mo) est téléchargé depuis Hugging Face.

## 2. Commandes

| Étape | Commande |
|---|---|
| Générer des données par LLM (reprise automatique, respecte les quotas) | `python scripts/generate_llm_data.py --provider groq --model openai/gpt-oss-120b --styles casual` |
| Jeu challenge écrit à la main + réponses de référence + dataset v2 | `python scripts/build_challenge_v2.py` · `python scripts/generate_responses.py` · `python scripts/build_dataset.py` |
| Entraîner et comparer tous les modèles (langue, intention, entités) | `python scripts/train_nlu.py` (options `--only intent`, `--candidates ft_e5`) |
| Base documentaire du RAG (Wikivoyage, visas, agence de démonstration) | `python scripts/build_kb.py` |
| Évaluer le RAG (recherche brute, puis chemin complet du chatbot) | `python -m evaluation.rag_eval` · `python -m evaluation.rag_system_eval` |
| Distance des hôtels à la mer (trait de côte OSM) | `python scripts/compute_coast.py` |
| Climat et niveau de prix par destination | `python scripts/build_destination_facts.py` |
| Évaluation humaine (après notation dans l'interface) | `python -m evaluation.human_eval_report` |
| Test externe (écrit par une autre personne, voir `docs/GUIDE_ANNOTATION.md`) | `python -m evaluation.external_test` |
| Filtre voyage / hors voyage (modèle binaire, fusion, Isolation Forest) | `python scripts/train_travel_filter.py` · `python scripts/tune_filter_fusion.py --w-binaire 0.5` · `python scripts/combine_filter_if.py` |
| Évaluer le filtre (jeux connus, test aveugle, ablation) | `python -m evaluation.filter_eval` · `python -m evaluation.filter_blind_eval` · `python -m evaluation.filter_ablation` |
| Tableau avant / après, puis rigueur statistique et erreurs | `python -m evaluation.compare_before_after` · `python -m evaluation.statistics` · `python -m evaluation.error_analysis` |
| Stabilité (autres graines aléatoires) | `python scripts/seed_stability.py` |
| Tests | `python -m pytest -q tests` |
| Interface | `streamlit run app/streamlit_app.py` |

Sous Windows, `lancer_projet.bat` enchaîne installation, entraînement (si nécessaire) et interface. Les mêmes étapes existent comme tâches VS Code.

### Reproduire les modèles depuis un clone
Les modèles fine-tunés (~470 Mo chacun) ne sont pas dans git. Après l'installation, avec un GPU (≈ 45 min sur une
RTX 2050) ou un CPU (plusieurs heures) :
```bash
python scripts/build_dataset.py                       # dataset v2 depuis les réponses LLM gardées (data/v2/llm_raw)
python scripts/train_nlu.py                           # langue, intentions, entités -> models/v2/
python scripts/train_travel_filter.py                 # filtre binaire -> models/v2/travel_binary/
python scripts/tune_filter_fusion.py --w-binaire 0.5  # fusion avec le classifieur d'intentions
python scripts/build_kb.py --index                    # index du RAG (si absent)
python -m pytest -q                                   # 91 tests ; sans les modèles, ceux qui les chargent sont ignorés
```
Les données ne sont pas régénérées par LLM : les réponses brutes sont versionnées, la reconstruction est
déterministe (graine 42). L'intégration continue (`.github/workflows/tests.yml`) lance les tests sans modèles.

## 3. Organisation

```
data/raw/            CSV fourni (1 000 lignes) et enrichissements v1
data/v2/             llm_raw/ (réponses brutes des LLM, provenance), dataset_v2.csv, test_gen.tsv,
                     challenge_v2.tsv (écrit à la main), rag_questions.tsv, responses.json
data/kb/             base documentaire : wikivoyage/, visas/, agence_demo/ (fictif), index.npz
models/v2/           lang_nb.joblib, intent_*.joblib, intent_ft_e5/, ner_e5/, selection.json
src/                 config, text_utils, resources, ner (règles), entities, language_detection,
                     intent_models, pipeline, dialogue, rag, responder, llm, logging_setup,
                     integrations/ (météo, change, géographie, Wikipedia, vols), hotels, destinations
scripts/             generate_llm_data, build_challenge_v2, generate_responses, build_dataset, train_nlu, build_kb
evaluation/          eval_v2 (métriques communes), rag_eval, compare_before_after
reports/v2/          results.json, benchmark.md, comparison_before_after.md, rag_eval.json, data_report.json, figures/
reports/v1/          résultats du système précédent (historique)
tests/               pytest, aucun appel réseau (API et LLM simulés)
```

## 4. Données

Dataset v2 (`data/v2/dataset_v2.csv`) : colonnes `text, language, intent, category, entities (positions exactes), response, split, source, generator, style, created, group`. Détails mesurés dans `reports/v2/data_report.json`.

- **Sources** : messages générés par LLM (consigne par intention × langue × style, entités demandées puis vérifiées dans le texte), CSV fourni nettoyé, phrases écrites à la main de la v1, copies avec fautes de frappe (train uniquement).
- **Séparation stricte** : le train et la validation viennent de gpt-oss (Groq), le test de **Gemini**, avec une consigne différente. Le script vérifie qu'aucune famille de modèles n'est commune aux deux. Tout exemple du train trop proche (cosinus ≥ 0,9) d'un exemple du test ou du challenge est retiré. Un même texte avec deux intentions différentes est retiré.
- **Challenge v2** : 183 phrases écrites à la main (94 du challenge v1, relabellisées, et 89 nouvelles), jamais vues à l'entraînement.
- **Nettoyage des étiquettes de langue** : le LLM écrit parfois en français quand on lui demande de l'anglais, ou en arabe standard au lieu du tunisien. Des règles déterministes corrigent ces étiquettes (245 corrections, détaillées dans le rapport de données).
- **Taille** : 17 621 exemples (train 13 938, validation 1 382, test 2 048 + 100 pièges hors voyage, ancien test 153), dont 3 622 en tunisien latin, et des messages « contrastifs » entre intentions voisines. 45 lots (style détaillé, arabe et tunisien en lettres arabes) n'ont pas été générés, faute de quota Groq gratuit (200 000 jetons par jour et par modèle) ; `generate_llm_data.py` reprend automatiquement.

## 5. Modèles retenus et résultats

Aucune régression logistique (demande explicite). Le modèle de chaque module est choisi sur la **validation** ; le test et le challenge ne servent qu'à rapporter les scores.

- Comparaison complète : [`reports/v2/benchmark.md`](reports/v2/benchmark.md)
- Avant / après : [`reports/v2/comparison_before_after.md`](reports/v2/comparison_before_after.md)
- RAG : [`reports/v2/rag_eval.json`](reports/v2/rag_eval.json)
- Synthèse et lecture critique : [`docs/RAPPORT_FINAL.md`](docs/RAPPORT_FINAL.md)

## 6. API externes

| Besoin | Fournisseur | Clé |
|---|---|---|
| Météo | Open-Meteo (ou OpenWeatherMap avec clé) | non |
| Change | Frankfurter v2 (taux de référence des banques centrales, dont le dinar) ; ExchangeRate-API avec clé | non |
| Géographie | Nominatim / OpenStreetMap (1 requête/s, cache 30 jours) | non |
| Informations touristiques | Wikipedia (fr, en, ar) + guides Wikivoyage dans le RAG | non |
| Hôtels | OpenStreetMap (liste, sans prix) | non |
| Statut d'un vol | Aviationstack (100 requêtes/mois gratuites) ; clé dans `.env` ou dans la barre latérale | `AVIATIONSTACK_API_KEY` |
| Voix → texte | Whisper (Groq ou OpenAI) | clé LLM Groq / OpenAI |
| Climat moyen par mois | Open-Meteo, archives | non |
| Niveau de prix par pays | Banque mondiale (PA.NUS.PPP / PA.NUS.FCRF) | non |
| Distance à la mer | trait de côte OpenStreetMap (Overpass) | non |
| Prix et disponibilités vols/hôtels | aucun fournisseur gratuit accessible | — |

Les réponses des API sont mises en cache dans `data/cache/` et journalisées dans `logs/voyagini.log`, sans les clés.

## 7. Tests

`python -m pytest -q tests` (91 tests) : filtre voyage / hors voyage, entités, dialogue, API (réponses simulées), RAG, gradient du MLP vérifié numériquement, répondeur (faux LLM local), interface Streamlit (faux module). Aucun test n'appelle Internet.
