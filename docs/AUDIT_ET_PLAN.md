# Audit du chatbot Voyagini et plan d'amélioration

*Audit réalisé le 10/12/2026 sur le commit `009c222`. Tous les chiffres ci-dessous ont été mesurés ou relus dans le dépôt, aucun n'est estimé.*

## 1. État actuel : ce qui existe et fonctionne

| Élément | Implémentation | État |
|---|---|---|
| Interface | Streamlit (`app/streamlit_app.py`, 534 lignes, 6 onglets) | fonctionne |
| Langue (5 classes : fr, en, ar, tn_ar, tn_lat) | n-grammes de caractères + LogReg | F1 challenge 0,989 |
| Filtre voyage / hors voyage | TF-IDF + LogReg binaire | F1 challenge 0,964 |
| Classification | 10 catégories / 23 sous-catégories, MLP NumPy + LogReg | F1 challenge 0,853 (cat.) / **0,672 (sous-cat.)** |
| NER | règles + gazetteer (~150 lieux) + LogReg BIO, LOC et DATE seulement | F1 challenge 0,984 |
| LLM | Groq / Gemini / OpenAI / Claude / Ollama, secours automatique | fonctionne (clés Groq et Gemini présentes dans `.env`) |
| API réelles | Open-Meteo, ExchangeRate (accès libre), OSM Overpass (896 hôtels) | fonctionnent |
| Vols / hôtels (prix, dispo) | `travel_offers.py` | **non implémenté** (renvoie `not_implemented`) |
| Mémoire | reprise du dernier lieu cité + 6 derniers échanges envoyés au LLM | partielle |
| Tests | 48 tests pytest | **48/48 au vert** (mesuré, 15 s) |
| Environnement | Python 3.11, torch 2.5.1 + CUDA disponible, transformers 4.49, spaCy 3.8 | — |

Le projet est déjà sérieux sur la rigueur expérimentale : contrôle anti-fuite entre splits, jeu « challenge » écrit à la main, scores non mesurés marqués comme tels. **Ces acquis sont conservés.**

## 2. Problèmes identifiés

### 2.1 Intentions manquantes (le plus bloquant)
La taxonomie ne couvre pas une partie de ce qu'un client d'agence demande. Résultats mesurés sur le pipeline actuel (`analyze()`) :

| Message | Résultat actuel | Attendu |
|---|---|---|
| « Bonjour » | voyage → *activities / museum_attraction* | salutation |
| « Hello! » | **hors voyage** (requête inconnue), langue *tn_lat* | salutation, en |
| « السلام عليكم » | hors voyage (inconnue) | salutation |
| « Merci beaucoup » | hors voyage, langue *tn_lat* | remerciement, fr |
| « Je voudrais annuler ma réservation » | *transport / flight_search* | annulation |
| « Comment modifier la date de mon billet ? » | **hors voyage** (0,07) | modification |
| « Quelles sont les conditions de réservation ? » | **hors voyage** (0,37) | conditions de réservation |
| « Je veux parler à un agent humain » | *car_rental / car_rental_search* | transfert vers un humain |
| « Quel est le meilleur moyen d'aller de Tunis à Sousse ? » | *flight_price* | transport terrestre |
| « c'est combien le tour de Tozeur ? » | *flight_price* | prix d'un circuit |

Aucune catégorie n'existe pour : salutations / politesse, réservation (vol, hôtel), voyages organisés et circuits, disponibilité, conditions de réservation, annulation / modification, demande d'agent humain.

### 2.2 Entités manquantes
Le NER ne connaît que **LOC** et **DATE**. Pour « Je veux voyager en Turquie en août avec un budget de 1 500 € », le budget n'est pas extrait ; pour « 2 adultes et 1 enfant », le nombre de voyageurs non plus. Le lieu d'origine et la destination ne sont pas distingués (« Tunis Paris »). « Tunisian » est extrait comme lieu.

### 2.3 Dataset trop petit et trop répétitif
- 1 000 lignes fournies, **632 textes uniques**, 853 après nettoyage ; ~2 templates par sous-catégorie et par langue.
- Conséquence mesurée : sous-catégorie F1 0,99 sur le test (templates déjà vus) contre **0,67 sur le challenge**. Les modèles apprennent les gabarits, pas le sens.
- La catégorie change de devises n'a que 12 exemples d'entraînement.
- Le format ne contient ni réponse attendue, ni entités budget/voyageurs, ni provenance détaillée.

### 2.4 Pas de base documentaire (RAG absent)
Aucune offre, aucun circuit, aucune politique d'annulation ni FAQ n'existe dans le projet. Le LLM répond avec ses connaissances générales : il ne peut pas citer de source, ni dire « je ne sais pas » de façon fiable.

### 2.5 Fragilités techniques
- Robustesse aux fautes : TF-IDF de caractères aide, mais une phrase sans mot connu est rejetée (« Hello! »).
- Mémoire de conversation : seul le **lieu** est repris ; ni dates, ni budget, ni nombre de voyageurs. Pas de formulaire d'informations à compléter (« slot filling »).
- Pas d'API REST : la logique n'est accessible que via Streamlit.
- Pas de logs applicatifs (`logging` n'est utilisé nulle part), pas de cache des appels externes (sauf les hôtels OSM).
- La clé LLM peut être saisie dans la barre latérale : acceptable en local, à éviter en déploiement.
- Dossier `models/` : 2,2 Go, dont XLM-R fine-tuné (1,1 Go par modèle) pour un gain de +0,02 F1 sur la catégorie.

## 3. Comparaison des approches pour la compréhension du langage

| Approche | Avantages | Inconvénients | Verdict |
|---|---|---|---|
| TF-IDF + LogReg (actuel) | < 3 ms, 1,5 Mo, interprétable | ne comprend pas les paraphrases ; 0,67 en sous-catégorie | **référence « avant »** |
| Embeddings multilingues pré-entraînés (ex. `multilingual-e5-small`, 118 M param., ~470 Mo) + LogReg | comprend les paraphrases et l'arabe ; **le même modèle sert au RAG** ; entraînement en secondes | ~10–20 ms CPU ; dialecte tunisien latin mal couvert par le pré-entraînement | **candidat principal** |
| Fine-tuning complet d'un petit encodeur (e5-small / XLM-R) | meilleur score attendu | plus long, plus gros ; XLM-R n'a gagné que +0,02 ici | à mesurer, retenu seulement si le gain le justifie |
| LLM en zéro-shot pour classer | aucune donnée nécessaire | 300–1 000 ms, quota, non déterministe | rejeté comme classifieur principal (sert à générer des données et à rédiger) |

Le choix final sera fait **sur les scores mesurés** (test indépendant + challenge), pas a priori.

**Base vectorielle** : pour quelques milliers de segments, une recherche cosinus NumPy exacte prend moins d'une milliseconde. FAISS sera mesuré à côté ; ChromaDB ajoute un serveur/une base SQLite et de nombreuses dépendances pour aucun gain à cette échelle. Choix attendu : NumPy (ou FAISS si la mesure le justifie).

## 4. Plan de travail priorisé

| # | Étape | Contenu | Livrable |
|---|---|---|---|
| **P1** | Nouvelle taxonomie d'intentions | ajouter : `greeting`, `thanks_goodbye`, `booking` (vol/hôtel), `package_tour` (voyages organisés, circuits), `availability`, `booking_conditions`, `cancellation_modification`, `human_agent`, `transport` terrestre distinct ; garder `out_of_scope` | `src/config.py`, doc |
| **P2** | Dataset enrichi 5 000–15 000 exemples | génération par LLM (Groq/Gemini déjà configurés) + paraphrases + fautes de frappe injectées + 5 langues ; colonnes `intent, text, entities, response, language, category, source` ; dédoublonnage (exact + quasi-doublons), contrôle de cohérence, provenance par ligne ; **test = jeu écrit à la main jamais vu par le LLM générateur** | `data/v2/`, `scripts/build_dataset.py`, rapport qualité |
| **P3** | Modèles NLU | benchmark : TF-IDF+LogReg (avant) / embeddings e5 + LogReg / fine-tuning ; NER étendu à BUDGET, NB_VOYAGEURS, ORIGINE/DESTINATION, DURÉE (règles + modèle) ; réglage des hyperparamètres sur la validation | `scripts/train_nlu.py`, modèles, rapport |
| **P4** | Dialogue | état de conversation (destination, dates, budget, voyageurs…), question ciblée quand une information manque, transfert vers un humain, réponses non répétitives | `src/dialogue.py` |
| **P5** | RAG | base documentaire → découpage → embeddings (même modèle que P3) → index → recherche → réponse citant ses sources, « je n'ai pas l'information » sous un seuil de similarité | `src/rag/`, `data/kb/` |
| **P6** | API externes | Wikipedia/Wikivoyage (attractions), Nominatim/GeoNames (géographie), Frankfurter (devises, BCE), Open-Meteo déjà présent ; **vols/hôtels : Amadeus / Aviationstack activés uniquement si vous fournissez une clé** — sinon le bot le dit, jamais de prix simulé ; cache disque avec durée de vie | `src/integrations/` |
| **P7** | Backend | API REST FastAPI (`/chat`, `/analyze`, `/health`) partageant le même cœur que Streamlit ; `logging` ; config centralisée `.env` ; gestion d'erreurs | `api/` |
| **P8** | Évaluation finale | tests (intentions, entités, contexte, API simulées, RAG, ambiguïtés), tableau avant/après mesuré, README et doc d'architecture | `reports/`, `docs/` |

Ordre d'exécution : P1 → P2 → P3 (le cœur de « l'intelligence »), puis P4 + P5, puis P6, P7, P8. Chaque étape est testée avant la suivante.

## 5. Décisions validées (10/12/2026)

- **RAG** : sources publiques (Wikivoyage / Wikipedia, pages officielles) + offres et politiques d'une **agence de démonstration**, marquées « fictif » dans chaque document et dans chaque réponse qui les cite.
- **Vols / hôtels** : connecteurs Amadeus et Aviationstack implémentés, inactifs sans clé ; sans clé, le bot dit qu'il ne peut pas donner de prix ni de disponibilités.
- **Backend** : Streamlit seul, pas de FastAPI (P7 se limite aux logs, au cache, à la config et aux erreurs).

## 6. État d'avancement (11/12/2026)

| Étape | État |
|---|---|
| P1 taxonomie (35 intentions, 5 entités) | fait |
| P2 dataset v2 | fait : 17 621 exemples (11-12/12) |
| P3 modèles NLU, sans régression logistique (demande du 10/12) | fait : voir [rapport final](RAPPORT_FINAL.md) |
| P4 dialogue | fait (mémoire du voyage, question ciblée, reprise d'intention, transfert) |
| P5 RAG | fait (1 053 segments, sources citées) |
| P6 API | fait (Amadeus abandonné : portail fermé le 17/07/2026) |
| P7 logs, cache, config | fait (FastAPI écarté sur décision) |
| P8 tests et rapport | fait : 91 tests au vert, [rapport final](RAPPORT_FINAL.md) |
| 19 améliorations (11/12) | faites, dont filtre explicite avec Isolation Forest en option ; notes humaines et test externe à faire par des personnes |

Décision complémentaire du 10/12 : suppression de tout le code et des modèles v1 (récupérables au commit `009c222`).

## 7. Points soumis à décision (historique)

1. **Base documentaire de l'agence (RAG).** Le dépôt ne contient aucune offre, aucun circuit, aucune politique d'annulation. Sans vos documents réels, je ne peux pas inventer d'offres présentées comme vraies.
2. **API vols / hôtels.** Amadeus et Aviationstack exigent la création d'un compte et d'une clé, que vous seul pouvez créer. Le code sera prêt et s'activera dès que la clé est dans `.env`.
3. **API REST.** Ajout de FastAPI (une dépendance) à côté de Streamlit.
4. **Génération de données par LLM.** Utilise le quota gratuit de vos clés Groq / Gemini déjà présentes (quelques centaines d'appels).
