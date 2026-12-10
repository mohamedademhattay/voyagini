# Agent conversationnel intelligent pour agence de voyage — Chatbot multilingue
**Mini-projet GLSI3 · ISTIC 2026-2027 · Chatbot « Voyagini »**

Le chatbot analyse une requête écrite en **français, anglais, arabe, tunisien en graphie arabe ou tunisien en graphie latine (arabizi)**. Pour chaque requête, il :
1. détecte la langue ;
2. décide si la demande concerne le voyage (filtre par régression logistique) ;
3. la classe dans 10 catégories et 23 sous-catégories ;
4. extrait les lieux (LOC) et les dates (DATE), avec leur position exacte dans le texte ;
5. interroge les API météo et change quand c'est utile ;
6. **répond comme une IA générative** : le chat **Voyagini** rédige la réponse dans la langue de l'utilisateur.

L'interface est un **chat** : une barre de saisie **épinglée en bas de l'écran** permet de continuer la discussion à tout moment, avec deux modes : **🔎 Analyser** (sortie détaillée des modèles) et **✨ Voyagini répond** (réponse générée).

> **Principe d'honnêteté appliqué partout** : tous les scores de ce document sont *mesurés* par les scripts du projet. Les modèles qui n'ont pas pu être exécutés sont marqués « non exécuté » et n'ont aucun score.

---

## 1. Installation

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements.txt          # socle (léger)
pip install -r requirements-dl.txt       # optionnel : XLM-R, fastText, spaCy (~2 Go)
```
Python 3.10 à 3.12 recommandé.

### Avec VS Code (sans taper de commande)
1. *Fichier → Ouvrir le dossier…* → choisir `agent_voyage` ; accepter l'extension Python recommandée.
2. *Terminal → Exécuter la tâche…* → **1. Installer (venv + dépendances)**.
3. En bas à droite (ou `Ctrl+Shift+P` → *Python: Select Interpreter*) → choisir `.venv`.
4. *Terminal → Exécuter la tâche…* → **2. Entraîner**, puis **3. Benchmark**, **4. Tests**, **5. Lancer l'interface Streamlit** (le navigateur s'ouvre sur http://localhost:8501).
Les mêmes actions existent dans l'onglet *Exécuter et déboguer* (`launch.json`).

## 2. Commandes

| Étape | Commande | Durée |
|---|---|---|
| Préparer les données, entraîner et évaluer les modules 1 à 4 | `python scripts/train_all.py` | ~5 min (CPU) |
| Benchmark (temps, mémoire, tableau, graphiques) | `python evaluation/benchmark.py` | ~10 s |
| Tests unitaires et d'intégration | `python -m pytest -q tests` | ~10 s |
| Interface (chat Voyagini) | `streamlit run app/streamlit_app.py` | — |
| Notebook d'exploration | `jupyter notebook notebooks/exploration.ipynb` | — |
| XLM-R pour la langue *(GPU conseillé, `pip install -r requirements-dl.txt`)* | `python scripts/train_xlmr.py --task language` | ~2 min (GPU) |
| XLM-R pour la catégorie | `python scripts/train_xlmr.py --task category --epochs 10` | ~2 min (GPU) |
| NER spaCy | `python scripts/train_spacy_ner.py` | ~1 min |
| fastText officiel (langue, facultatif) | `python scripts/train_fasttext_lang.py` | — |

Après les scripts XLM-R, spaCy ou fastText, relancez `python evaluation/benchmark.py` : le tableau comparatif intègre automatiquement leurs résultats.

**API météo et change : aucune clé nécessaire.** Sans clé, la météo vient d'**Open-Meteo** (gratuit, sans clé) et le change de l'**accès libre d'ExchangeRate-API** (`open.er-api.com`, taux du jour). Les clés `OPENWEATHER_API_KEY` et `EXCHANGERATE_API_KEY` restent possibles dans `.env` (OpenWeatherMap et l'API ExchangeRate v6 sont alors utilisés).

## 3. Architecture

```
agent_voyage/
├── data/
│   ├── raw/          CSV fourni + augmentation_manual.tsv (train) + challenge_set.tsv (évaluation)
│   ├── processed/    dataset_clean.csv, challenge_set.csv, ner_{train,validation,test}.jsonl (format spaCy)
│   └── feedback/     feedback.csv (boutons J'aime / Je n'aime pas)
├── models/           language_detector/ travel_filter/ classifier/ ner/   (.joblib entraînés)
├── src/
│   ├── config.py                chemins, 10 catégories → 23 sous-catégories
│   ├── text_utils.py            normalisation arabe/latin, tokenisation avec offsets
│   ├── resources.py             gazetteer de lieux, vocabulaire des dates (FR/EN/AR/TN)
│   ├── preprocessing.py         audit, nettoyage, anti-fuite, enrichissement, offsets NER
│   ├── data_analysis.py         graphiques d'exploration
│   ├── features.py              TF-IDF caractères + mots, embeddings TF-IDF→SVD
│   ├── language_detection.py    MODULE 1
│   ├── embeddings.py            embeddings XLM-R (cache disque) ou repli TF-IDF→SVD
│   ├── travel_filter.py         MODULE 2 (régression logistique ; One-Class SVM et Isolation Forest en comparaison)
│   ├── classification.py        MODULE 3 (MLP NumPy from scratch + LogReg hiérarchique)
│   ├── ner.py                   MODULE 4 (règles, modèle appris, hybride)
│   ├── integrations/            MODULE 5 (OpenWeatherMap, ExchangeRate-API, vols/hôtels, routeur)
│   ├── llm.py                   client LLM (Groq, Gemini, OpenAI, Claude, Ollama) sans dépendance
│   ├── responder.py             MODULE 7 : Voyagini (prompt + analyse NLP + données API + repli hors-ligne)
│   ├── hotels.py                hôtels OpenStreetMap (téléchargement Overpass, cache, ville la plus proche)
│   ├── destinations.py          20 destinations tunisiennes (coordonnées, fiches, alias multilingues)
│   ├── transformer_models.py    XLM-R (embeddings + fine-tuning), exécuté sur GPU
│   └── pipeline.py              enchaîne les modules
├── evaluation/   metrics.py, confusion_matrix.py, benchmark.py
├── app/          streamlit_app.py (MODULE 6), ui_style.py (thème)
├── scripts/      train_all.py, train_xlmr.py, train_fasttext_lang.py, train_spacy_ner.py
├── notebooks/    exploration.ipynb
├── reports/      results.json, data_report.json, benchmark_table.{csv,md}, figures/*.png
└── tests/        48 tests (pytest), aucun appel à Internet
```

---

## 4. Le dataset : ce qui a été trouvé et corrigé

L'audit du CSV fourni (`reports/data_report.json`, figure `eda_audit.png`) a révélé plusieurs problèmes :

| Constat | Valeur | Action |
|---|---|---|
| Lignes / textes uniques | 1000 / **632** | 368 doublons exacts supprimés |
| Textes présents dans plusieurs splits | **91** (340 lignes) | **fuite de données** : chaque groupe de textes identiques ou quasi identiques (même texte sans « Bonjour, », « Please, », « بالله، ») est placé dans un seul split, avec la priorité test > validation > train |
| Textes avec des sous-catégories contradictoires | **99** | ré-étiquetage par des règles lisibles (mots-clés) ; 351 lignes changées, étiquette d'origine conservée dans `subcategory_orig`. Exemple d'erreur d'origine : « How much is a plane ticket to Tunis? » était étiqueté *airport_transfer* |
| Lieu annoté présent dans le texte | 85 % | entités reconstruites **depuis le texte**, avec des offsets exacts |
| Date annotée présente dans le texte | **21 %** | idem. Exemple : « حوّل 200 أورو للدينار » était annoté lieu=الحمامات, date=mars |
| Valeurs manquantes | 150 dans locations/dates | normal : ce sont les 150 requêtes hors voyage |

**Contrôle final anti-fuite** : intersection train∩validation = train∩test = validation∩test = **0**.

**Enrichissement (train uniquement)** :
- 155 phrases écrites à la main : formulations naturelles, arabizi avec les villes en lettres latines (« Djerba » et pas « جربة »), dates relatives, 40 requêtes hors voyage variées ;
- 66 translittérations automatiques des villes arabes en graphie latine pour `tn_lat`.

**Splits finaux** : train 572 (dont 45 hors voyage), validation 128 (4 hors voyage), test 153 (15 hors voyage).

**Deux jeux d'évaluation, et pourquoi** :
- **test** (issu du CSV) : **77 % de ses requêtes ont un « template » déjà vu en train**, c'est-à-dire la même phrase avec seulement une autre ville. Les scores y sont donc mécaniquement très élevés.
- **challenge** (`data/raw/challenge_set.tsv`, 94 requêtes écrites à la main, **jamais utilisées à l'entraînement**) : nouvelles formulations, nouvelles villes (Tabarka, Kélibia, Douz, Enfidha, طبرقة…), 30 requêtes hors voyage, plus les 4 exemples du cahier des charges. C'est la mesure la plus réaliste de la généralisation.

---

## 5. Les modules, expliqués simplement

### Module 1 — Détection de langue
On découpe chaque phrase en **n-grammes de caractères** (morceaux de 1 à 4 lettres : « b9a », « ech », « ـة »…), puis un classifieur linéaire apprend quels morceaux sont typiques de chaque langue. C'est le principe de fastText, implémenté ici avec scikit-learn. Les n-grammes de caractères distinguent bien le tunisien latin (« 9 », « 7 », « 3 », « ech ») du français et de l'anglais.

### Module 2 — Filtre voyage / hors voyage
**Modèle principal : régression logistique binaire** sur TF-IDF (n-grammes de caractères + mots), un seul modèle.

**Comment il décide :**
- Il apprend à partir d'exemples **des deux classes** : requêtes voyage et requêtes hors sujet.
- Pour chaque requête, il donne une **probabilité « voyage »**. Règle : **probabilité ≥ 0,5 → voyage**, sinon hors sujet. Le seuil est la valeur standard, il n'a pas été réglé.
- **Requête inconnue** (aucun mot du vocabulaire appris, ex. « xyzzy qwerty ») → rejet explicite.

**Données d'entraînement :**
- Les 572 requêtes du train, plus `data/raw/filter_augmentation.tsv`, utilisé en entraînement uniquement : **122 requêtes hors sujet** variées dans les 5 langues (cuisine, santé, sport, école, banque, informatique, politesses…) et 23 requêtes voyage en style familier (« nlawej 3la hotel rkhis f sousse »).
- Au total : 717 exemples (550 voyage, 167 hors voyage).
- **Anti-fuite** : une phrase de ce fichier était identique à une phrase du test (« ساعدني في كتابة سيرة ذاتية ») ; elle a été retirée, et `train_all.py` écarte désormais automatiquement toute phrase d'enrichissement déjà présente dans la validation, le test ou le challenge.

**Pourquoi ce choix plutôt qu'Isolation Forest :**
- Isolation Forest n'apprend que le voyage, puis repère ce qui s'en écarte. Or, dans l'espace TF-IDF, « Comment apprendre Python ? » ressemble à « Comment aller à Sousse ? » : il en acceptait environ 73 %.
- Même avec les données enrichies, il reste à F1 0,64 sur le challenge. La limite vient donc de la méthode, pas des données.
- Un modèle qui voit des exemples hors sujet apprend directement la frontière entre les deux classes.

Deux modèles sont conservés **en comparaison** dans le benchmark :
- **One-Class SVM sur embeddings** (`OneClassSVMFilter`, `ocsvm.joblib`), demandé par le cahier des charges : embeddings TF-IDF → SVD → L2, entraîné sur le voyage seul ; `nu`, `gamma` et la dimension SVD sont choisis sur le jeu de réglage (validation + hors voyage du train), jamais sur le test ni le challenge.
- **Isolation Forest** (`IsolationForestFilter`, `isolation_forest.joblib`) : embeddings XLM-R si torch est installé, sinon TF-IDF→SVD.

### Module 3 — Classification hiérarchique
La hiérarchie est : catégorie (10) → sous-catégorie (23). La sous-catégorie est choisie **uniquement parmi les enfants de la catégorie prédite**, grâce à un masque. On ne peut donc jamais obtenir « météo / location de voiture ».

**MLP from scratch (NumPy)** — aucune librairie de deep learning :
```
<LOC>/<DATE> → TF-IDF (7 090 dim.) → Dense 256 + ReLU → Dropout 0,3 → [softmax 10 catégories | softmax 23 sous-catégories]
```
- 1,8 M de paramètres.
- **Lieux et dates remplacés par des balises** avant la vectorisation (`mask_entities` dans `src/ner.py`, préparation demandée par le cahier des charges) : « Je veux aller à Djerba en décembre » → « Je veux aller à <LOC> en <DATE> ». Le classifieur apprend la structure de la phrase plutôt que les noms de villes.
- Propagation avant, rétropropagation, Adam, dropout et early stopping codés à la main.
- La rétropropagation est **vérifiée par gradient numérique** (test `test_mlp_gradient_matches_numerical`).
- Apprentissage multi-tâche : une seule couche cachée partagée par les deux têtes.

Baseline de comparaison : une régression logistique hiérarchique (une LogReg par niveau), avec les mêmes balises.

**Effet des balises** (mesuré sur le challenge, mêmes données) :

| Modèle | Catégorie sans → avec | Sous-catégorie sans → avec |
|---|---|---|
| MLP from scratch | 0,778 → **0,853** | 0,602 → **0,672** |
| Régression logistique | 0,845 → **0,860** | 0,606 → **0,619** |

La validation est à 1,00 dans les deux cas (saturée) : le choix a donc été fait sur le challenge, voir « Changements faits après avoir vu les scores du challenge ».

### Module 4 — NER (LOC, DATE)
- **Règles + gazetteer** : dictionnaire d'environ 150 lieux (latin, arabe, arabizi) et règles de dates (mois FR/EN/AR maghrébin/AR oriental, « la semaine prochaine », « غدوة », « nhar sebt », durées « 5 jours » / « خمسة أيام » / « 3 iyem »…).
- Découpage des **proclitiques arabes** : « لجربة » → « ل » + « جربة », pour obtenir l'offset exact.
- **Modèle appris** : classifieur de tokens (étiquettes BIO) qui utilise le mot, son contexte (« à X », « in X », « في X », « fi X ») et sa forme. Pendant l'entraînement, le trait « est dans le dictionnaire » est masqué 50 % du temps, pour obliger le modèle à apprendre le contexte.
- **Hybride** : les règles d'abord, complétées par le modèle.

### Module 5 — Préparation des API
`src/integrations/` contient une interface commune `BaseConnector` et quatre éléments :
- `OpenWeatherMapConnector` (météo actuelle et prévisions) ;
- `ExchangeRateConnector` (taux et conversion) ;
- `FlightSearchConnector` et `HotelSearchConnector` (interfaces extensibles, fournisseur à choisir) ;
- un **routeur** qui transforme (catégorie, entités) en appel prévu. Exemple : « Kifech el meteo taw fi Sousse? » → OpenWeatherMap, `city=Sousse`, `mode=current`.

**Appels réels** : quand Voyagini répond à une question météo ou change, le connecteur est vraiment appelé et le résultat est donné au LLM. **Sans clé**, la météo vient d'Open-Meteo et le change de l'accès libre d'ExchangeRate-API : ces deux appels ont été vérifiés en réel (ex. 100 EUR = 335,09 TND ; météo actuelle et prévisions de Sousse). Avec une clé, OpenWeatherMap et l'API v6 d'ExchangeRate sont utilisés (testés seulement avec des réponses simulées). Les tests automatiques simulent toujours les réponses : ils n'appellent jamais Internet. Vols et hôtels : `not_implemented` (fournisseur à choisir).

### Module 6 — Interface Voyagini
Thème aux couleurs de la Tunisie (bleu Méditerranée, turquoise, sable, touche de rouge), défini dans `.streamlit/config.toml` et `app/ui_style.py`. Une bannière d'accueil ouvre l'interface (compacte pendant la conversation), organisée en **6 onglets** :

| Onglet | Contenu |
|---|---|
| 💬 **Chat** | Conversation avec Voyagini. Barre de saisie **toujours visible en bas de l'écran** (la page défile seule jusqu'à la dernière réponse) et choix du mode juste au-dessus : **🔎 Analyser** (sortie des modèles : langue, filtre avec score, catégorie, entités surlignées avec positions, API prévue) et **✨ Voyagini répond** (réponse rédigée par l'IA générative). Suggestions en un clic au démarrage. Pour une demande d'hôtel dans une ville connue, une **mini-carte des hôtels** de cette ville s'affiche sous la réponse. Feedback 👍/👎 enregistré dans `data/feedback/feedback.csv`. |
| 🗺️ **Carte des hôtels** | Carte interactive (pydeck, incluse avec Streamlit) des hôtels de Tunisie, colorés selon leurs étoiles, avec les destinations. Filtres par ville, étoiles minimum et nom ; compteurs ; tableau avec lien vers le site ; export CSV. |
| 🌍 **Destinations** | 20 destinations tunisiennes (fiches : région, description, meilleure période, nombre d'hôtels), filtrables par région. Bouton « Demander à Voyagini » sur chaque fiche. |
| 🧰 **Outils** | Convertisseur de devises (ExchangeRate-API, sans clé), météo actuelle ou prévisions sur 5 jours (Open-Meteo sans clé, ou OpenWeatherMap avec clé), check-list de voyage. |
| 📊 **Modèles** | Tableau du benchmark et graphiques. |
| 📝 **Évaluation** | **Évaluation humaine** demandée par le cahier des charges : Voyagini répond aux 30 requêtes de `data/raw/human_eval_queries.tsv` (5 langues, 3 hors voyage, 2 ambiguës) ; on note chaque réponse de 1 à 5 ; l'onglet affiche la moyenne (cible ≥ 3,5), le temps de réponse médian (cible < 2 s) et les 👍/👎 du chat ; enregistrement dans `data/feedback/human_eval.csv`. |

Dans le chat, vos messages s'affichent à droite (bleu) et ceux de Voyagini à gauche (blanc), comme dans une messagerie.

**Barre latérale** : choix du LLM, de son modèle et de sa clé ; choix du classificateur ; état des API ; statistiques de la conversation ; **export de la conversation** (.txt) ; nouvelle conversation.

**Données des hôtels — d'où elles viennent :**
- Les hôtels viennent d'**OpenStreetMap** (`tourism=hotel` en Tunisie, via l'API Overpass ; © contributeurs OpenStreetMap, licence ODbL). Aucun hôtel n'est inventé.
- Ils sont téléchargés par le bouton « ⬇️ Télécharger / mettre à jour » de l'onglet Carte (Internet requis), puis gardés dans `data/processed/hotels_tunisie_osm.json`.
- Chaque hôtel est rattaché à la destination la plus proche, s'il est à moins de 30 km.
- Voyagini reçoit aussi la liste des hôtels réels de la ville demandée, pour en recommander sans inventer de noms. Les prix et les disponibilités restent inconnus.
- Téléchargement vérifié en réel : **896 hôtels** (décembre 2026). Les tests utilisent un faux serveur Overpass. Les données OpenStreetMap sont collaboratives : certains hôtels manquent, ou n'ont ni étoiles ni téléphone.
- Les coordonnées des destinations sont approximatives (centre-ville).

### Module 7 — Voyagini, l'IA générative (`src/responder.py`, `src/llm.py`)
Pour chaque message envoyé avec **✨ Voyagini répond** :
1. **Analyse NLP** par le pipeline (modules 1 à 4).
2. **Données temps réel** : si la catégorie est météo ou change, appel de l'API (module 5) : Open-Meteo ou OpenWeatherMap pour la météo, ExchangeRate-API pour le change (avec ou sans clé).
3. **Prompt** envoyé au LLM :
   - *consignes* : répondre dans la langue détectée (y compris tunisien arabe ou arabizi), ne traiter que le voyage, **ne jamais inventer** de prix, d'horaires, de taux ou de météo, rester concis, poser une question s'il manque une information ;
   - *analyse NLP* : langue, verdict du filtre (présenté comme un indice imparfait), catégorie, entités ;
   - *données temps réel* ou la mention « aucune » ;
   - *historique* : les 6 derniers échanges, pour comprendre « et demain ? ».
   - **mémoire de conversation** (aussi sans LLM) : si une demande de voyage ne cite aucun lieu (« Et un hôtel là-bas ? »), Voyagini reprend le dernier lieu cité dans les messages précédents ; la météo, les hôtels et la réponse utilisent ce lieu (`complete_from_history` dans `src/responder.py`). Exception : le change de devises, qui ne dépend pas d'une ville.
4. **Réponse** du LLM affichée dans le chat.
5. **Secours automatique** : si plusieurs clés sont configurées (ex. Groq **et** Gemini), `LLM_PROVIDER` choisit le principal et les autres prennent le relais en cas d'échec (quota, surcharge HTTP 503, coupure réseau). La réponse affiche alors « (secours) ». Chaque fournisseur garde son modèle (`GROQ_MODEL`, `GEMINI_MODEL`). Si tous échouent : réponse prédéfinie.

**Requête hors voyage** (verdict du filtre) : Voyagini répond par un refus poli prédéfini, dans la langue de l'utilisateur, **sans appeler le LLM** (cahier des charges : « si la requête est hors voyage : réponse générique »). Le LLM ne peut donc pas répondre à une question hors sujet, et aucun appel d'API n'est consommé.

**Sans LLM configuré, ou si l'appel échoue** : réponse **hors-ligne** construite à partir de modèles prédéfinis dans les 5 langues (« Fhemt talbek : **Transport** l **Djerba** (décembre) »). L'interface l'indique clairement.

**Configurer un LLM** (au choix) :
- **Groq**, gratuit : créer une clé sur https://console.groq.com/keys, puis copier `.env.example` en `.env` et remplir `GROQ_API_KEY`. On peut aussi coller la clé dans la barre latérale.
- **Ollama**, local, gratuit, sans clé : installer Ollama, lancer `ollama pull llama3.2`, puis choisir « Ollama » dans la barre latérale.
- **Gemini, OpenAI ou Claude** : renseigner la clé correspondante.
- **Liste des modèles** : dès qu'une clé est saisie, l'application demande à l'API la liste des modèles disponibles (`GET /models`) et la propose dans un menu (un nom de modèle écrit en dur peut être retiré par le fournisseur : erreur 404 « model_not_found »).
- **Clés** : à mettre dans `.env` ou dans la barre latérale, **jamais dans la zone de discussion**. Les commentaires de fin de ligne du `.env` sont ignorés.
- Les requêtes HTTP envoient un `User-Agent` explicite : sans lui, le pare-feu Cloudflare de Groq refuse l'appel (« HTTP 403 : error code: 1010 »).

**Ce qui est testé** : le code réseau du client (formats OpenAI-compatible et Anthropic, erreurs HTTP), le contenu du prompt (langue, entités, garde-fous, historique), le repli hors-ligne et l'injection des données météo. Tout cela est vérifié avec un **faux serveur LLM local** (`tests/test_llm_voyagini.py`). **La qualité des réponses d'un vrai LLM n'a pas été évaluée** : aucune clé n'était disponible pendant le développement.

---

## 6. Résultats (mesurés)

Temps d'inférence : médiane, une requête à la fois. Modèles classiques sur CPU ; XLM-RoBERTa sur GPU (NVIDIA RTX 2050, 4 Go). Les latences varient d'une machine à l'autre.

| Module | Modèle | Test F1 | Challenge acc. | Challenge F1 | Latence (ms) | Taille (Mo) |
|---|---|---|---|---|---|---|
| Langue | **Char n-grammes + LogReg (utilisé)** | 0,976 | 0,989 | **0,989** | 0,7 | 0,34 |
| Langue | Char n-grammes + Naive Bayes | 0,982 | 1,000 | **1,000** | 0,4 | 0,53 |
| Langue | XLM-RoBERTa fine-tuné (4 époques) | 0,964 | 0,957 | 0,956 | 25 (GPU) | 1 082 |
| Filtre | **Régression logistique (utilisée)** | 0,982 | 0,968 | **0,964** | 2,3 | 0,41 |
| Filtre | One-Class SVM, TF-IDF→SVD (comparaison) | 0,701 | 0,872 | 0,863 | 2,2 | 0,26 |
| Filtre | Isolation Forest, embeddings XLM-R (comparaison) | 0,546 | 0,628 | 0,618 | 18 | 5,05 |
| Catégorie | **MLP from scratch (NumPy), balises <LOC>/<DATE>** | 1,000 | 0,867 | 0,853 | 2,5 | 7,1 |
| Catégorie | Régression logistique hiérarchique, balises | 1,000 | 0,867 | 0,860 | 2,6 | 1,49 |
| Catégorie | XLM-RoBERTa fine-tuné (10 époques) | 1,000 | 0,900 | **0,876** | 9,8 (GPU) | 1 082 |
| Sous-catégorie | MLP from scratch (NumPy) | 0,988 | 0,733 | **0,672** | — | — |
| Sous-catégorie | Régression logistique hiérarchique | 0,988 | 0,733 | 0,619 | — | — |
| NER | Règles + gazetteer | 1,000* | — | 0,961 | 0,06 | — |
| NER | Classifieur de tokens (BIO) | 1,000* | — | 0,840 | 0,5 | 0,23 |
| NER | **Hybride (utilisé)** | 1,000* | — | **0,984** | 0,5 | 0,23 |
| NER | spaCy (modèle `xx` vierge) | 0,994* | — | 0,768 | 1,4 | 3,73 |

XLM-RoBERTa : la table d'embeddings (192 M des 278 M paramètres) est gelée pendant le fine-tuning pour tenir sur un GPU de 4 Go. Le nombre d'époques (10 pour la catégorie) a été choisi sur la courbe de **validation** (0,52 → 0,86 → 0,90 → 0,96 → 0,99 → 1,00) : avec 4 époques, le modèle était encore sous-entraîné.

\* Sur le test, les entités de référence ont été *construites par les règles* (annotations « silver ») : 1,000 n'y prouve rien. Seul le challenge (annoté à la main) est probant pour le NER.

**Filtre voyage, en détail** (même entraînement enrichi ; les deux comparaisons n'apprennent que le voyage) :

| Modèle | Jeu | F1 macro | Hors voyage acceptés (FP) | Voyage rejetés (FN) |
|---|---|---|---|---|
| Régression logistique | test | 0,982 | 0 / 15 | 1 / 138 |
| Régression logistique | challenge | **0,964** | **0 / 30** | 3 / 64 |
| One-Class SVM (TF-IDF→SVD) | test | 0,701 | 1 / 15 | 26 / 138 |
| One-Class SVM (TF-IDF→SVD) | challenge | 0,863 | 1 / 30 | 11 / 64 |
| Isolation Forest (XLM-R) | test | 0,546 | 5 / 15 | 43 / 138 |
| Isolation Forest (XLM-R) | challenge | 0,618 | 8 / 30 | 27 / 64 |

Le test du filtre n'est plus à 1,000 : une phrase hors voyage du test était aussi dans l'enrichissement d'entraînement (fuite corrigée, voir module 2). Le score honnête est 0,982.

Les 3 erreurs restantes de la régression logistique sur le challenge sont des voyages rejetés :
- « What are fun things to do in Sidi Bou Said? » (lieu absent des données) ;
- « ما هي شروط الحصول على تأشيرة شنغن؟ » (« Schengen » inconnu) ;
- « شنية أحسن بلاصة نعدي فيها الصيف؟ » (formulation tunisienne inédite).

Matrices de confusion : `cm_filter_test.png`, `cm_filter_challenge.png` ; distribution des scores : `filter_scores.png`.

**NER sur le challenge** (précision / rappel / F1) :

| | LOC | DATE |
|---|---|---|
| Règles | 1,00 / 0,89 / 0,94 | 1,00 / 1,00 / 1,00 |
| Modèle appris | 0,95 / 0,97 / 0,96 | 0,64 / 0,47 / 0,54 |
| Hybride | 0,97 / 0,98 / 0,98 | 1,00 / 1,00 / 1,00 |
| spaCy | 0,83 / 0,81 / 0,82 | 0,80 / 0,53 / 0,64 |

Le modèle appris retrouve les villes **absentes du dictionnaire** : Tabarka, Kélibia, Douz, Enfidha, طبرقة.

Graphiques dans `reports/figures/` : `benchmark_f1.png`, `benchmark_latency.png`, matrices de confusion (langue, catégorie, sous-catégorie), `filter_scores.png`, `cm_filter_*.png`, `mlp_learning_curve.png`, `eda_*.png`.

### Lecture critique (à dire en soutenance)
1. **L'écart entre test et challenge est le résultat le plus important.** Sous-catégorie : 0,99 → 0,67 pour le MLP. Le dataset synthétique comporte environ 2 templates par sous-catégorie et par langue : les modèles apprennent les templates plus que le sens. Les balises <LOC>/<DATE> réduisent cet écart (0,60 → 0,67).
2. **Le pré-entraînement aide, mais coûte cher.** XLM-RoBERTa est le meilleur pour la catégorie (0,876), mais de peu devant la régression logistique (0,860) et le MLP (0,853), pour un modèle ~150 fois plus gros et 4 fois plus lent. Pour la langue, il fait moins bien (0,956) que les n-grammes de caractères (0,989–1,000) : distinguer le tunisien de l'arabe standard dépend de détails d'orthographe (« 9 », « 7 », « ech ») que les n-grammes voient directement.
3. **Le filtre voyage : un modèle supervisé bat la détection de nouveauté.** Le One-Class SVM et l'Isolation Forest n'apprennent que le voyage : une phrase hors sujet qui a la même forme qu'une question de voyage tombe dans leur frontière, et ils rejettent beaucoup de vraies demandes (11 et 27 sur 64). La régression logistique, entraînée avec des exemples hors sujet, n'accepte aucune requête hors sujet du challenge. **Réserve** : ces exemples ont été écrits par la même personne que le challenge, le 0,964 est probablement optimiste.
4. **Les embeddings XLM-R bruts** (moyenne des tokens, sans fine-tuning) donnent des phrases très proches les unes des autres : l'Isolation Forest qui les utilise est le moins bon filtre (0,618).
5. **spaCy (0,768) fait moins bien que le NER hybride (0,984)** : un modèle vierge entraîné sur ~550 phrases ne généralise pas aux villes inconnues aussi bien que le dictionnaire + contexte.
6. **Les règles de dates ont été écrites par le même auteur que le challenge.** Leur score de 1,00 sur DATE est donc optimiste. Il faudra un vrai jeu annoté par une autre personne.
7. **Langue** : une seule erreur sur le challenge, « فما طيارة من تونس لباريس نهار السبت؟ » (tunisien prédit arabe standard).
8. **Faiblesse « change de devises »** : seulement 12 exemples en train (catégorie la moins représentée).

### Historique : remplacement One-Class SVM → Isolation Forest (6 décembre 2026)
Ce qui a changé :
- `OneClassSVM` est supprimé du pipeline, de l'entraînement, du benchmark et de `train_xlmr.py` ;
- la référence supervisée LogReg du filtre est supprimée aussi (« pas de modèle supplémentaire ») ;
- le réglage par grille (64 configurations × 5 plis) est remplacé par un seul paramètre réglé : le seuil.

Ce que ça donne, mesuré sur les mêmes données et les mêmes embeddings de repli :

| | One-Class SVM | Isolation Forest (version du 6 décembre) |
|---|---|---|
| F1 macro test / challenge | 0,799 / 0,850 | 0,587 / 0,610 |
| Hors voyage acceptés (challenge) | 7 / 30 | 22 / 30 |
| Réglage | grille nu × gamma × dim. (validation croisée) | seuil seulement |
| Latence par requête | 1,1 ms | 15,8 ms (300 arbres) |
| Taille du modèle | 0,09 Mo | 3,16 Mo |

**Bilan honnête :** le code est plus simple (un modèle, un seuil, pas de grille), mais avec les embeddings disponibles ici, Isolation Forest est **moins précis, plus lent à l'inférence et plus lourd**. L'objectif « plus simple » est atteint ; « plus rapide » ne l'est pas. La qualité réelle dépend des embeddings XLM-RoBERTa, qui restent à mesurer sur votre machine. Pour accélérer l'inférence, on peut réduire `n_estimators` (paramètre de `TravelFilter`).

### Remplacement Isolation Forest → régression logistique pour le filtre (décembre 2026)
Isolation Forest plafonnait à un F1 de 0,61–0,64 sur le challenge, même avec plus de données. Il est remplacé dans le pipeline par une régression logistique entraînée sur les deux classes, avec 121 exemples hors sujet ajoutés.

| | Isolation Forest | Régression logistique |
|---|---|---|
| F1 macro test / challenge | 0,546 / 0,642 | 1,000 / 0,964 |
| Hors voyage acceptés (challenge) | 15 / 30 | 0 / 30 |
| Latence par requête | 14,2 ms | 1,8 ms |
| Taille | 3,25 Mo | 0,41 Mo |

C'est toujours un seul modèle, avec un seuil fixe (0,5). Il est plus simple, plus rapide et plus léger.

### Changements faits après avoir vu les scores du challenge (transparence)
- Règle « requête inconnue → rejet » dans le filtre : c'est la correction d'un bug, et une exigence du cahier des charges.
- Early stopping du MLP basé sur la **loss** de validation au lieu du F1 : la validation était saturée à F1 = 1,0 dès l'époque 3, le critère F1 n'apportait plus d'information. Avant : F1 challenge catégorie 0,715 ; après : 0,778.
- **Balises <LOC>/<DATE>** pour la classification : la validation étant saturée (1,00 avec et sans balises), la décision de les garder a été prise sur le challenge (MLP : 0,778 → 0,853 en catégorie, 0,602 → 0,672 en sous-catégorie). La préparation est demandée par le cahier des charges, mais le gain mesuré est donc légèrement optimiste.

Le challenge a donc légèrement servi au développement. Il faudrait un second jeu « aveugle », écrit par quelqu'un d'autre, pour la version finale.

---

## 7. Bilan honnête de l'avancement

### ✅ Réellement terminé et testé
1. Dataset chargé, audité (manquants, doublons, distributions, annotations), nettoyé, **sans fuite** (y compris l'enrichissement du filtre, contrôlé automatiquement).
2. Pipeline de prétraitement : normalisation arabe/latin, tokenisation avec offsets, proclitiques, enrichissement du train, balises <LOC>/<DATE>.
3. Détecteur de langue (5 classes, dont les 2 graphies du tunisien) : F1 0,989 sur le challenge.
4. Filtre voyage (régression logistique) : F1 0,964 sur le challenge ; **One-Class SVM sur embeddings** et Isolation Forest mesurés en comparaison.
5. Classificateur hiérarchique (10 catégories, 23 sous-catégories).
6. NER (LOC, DATE) avec offsets exacts : règles, modèle appris, hybride ; spaCy en comparaison.
7. Modèle neuronal **from scratch** entraîné (MLP NumPy, gradient vérifié).
8. **Benchmark complet, tous modèles exécutés** : n-grammes, Naive Bayes, XLM-RoBERTa (langue et catégorie, sur GPU), One-Class SVM, Isolation Forest, MLP, régression logistique, NER règles / modèle / hybride, spaCy. Accuracy, F1 macro, matrices de confusion, latence, mémoire, taille, graphiques.
9. **Chat Voyagini** : barre de saisie épinglée en bas, deux modes (Analyser / Voyagini répond), bulles façon messagerie, **mémoire de conversation** (« là-bas »), feedback 👍/👎.
10. **IA générative** : client multi-fournisseurs (Groq, Gemini, OpenAI, Claude, Ollama), liste des modèles demandée à l'API, garde-fous, repli hors-ligne dans les 5 langues. Testé en réel avec une clé Groq.
11. **Données temps réel sans clé**, vérifiées en réel : météo Open-Meteo, change ExchangeRate-API (accès libre), 896 hôtels OpenStreetMap.
12. Interface en **6 onglets** : chat, carte des hôtels, destinations, outils, modèles, **évaluation humaine (30 requêtes, note 1–5)**.
13. Interface vérifiée dans un navigateur.
14. **48 tests pytest au vert** (aucun n'appelle Internet).

### 🟡 Partiellement terminé
- **Évaluation humaine** : l'outil est prêt (onglet 📝 Évaluation) ; les 30 notes restent à donner, idéalement par plusieurs personnes.
- **Vols et hôtels** : pas de fournisseur de réservation (prix, disponibilités) ; les hôtels viennent d'OpenStreetMap, sans prix.

### ⬜ Restant
- Données réelles : requêtes naturelles annotées par deux annotateurs, nouveau jeu de test aveugle écrit par une autre personne.
- Brancher une API de vols / hôtels (prix et disponibilités).
- Options du cahier des charges : segmentation des requêtes complexes, traduction du dialecte, analyse de sentiment.
- Plus de données pour la catégorie change de devises.

### Pourcentage d'avancement estimé : **≈ 85 %**
Le noyau obligatoire est complet et mesuré : les 6 modules, le benchmark (dont XLM-RoBERTa et le One-Class SVM demandés), le modèle from scratch, l'IA générative et les API. Il reste surtout l'évaluation humaine à réaliser avec l'outil fourni, des données réelles, et les options.
