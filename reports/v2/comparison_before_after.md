| Critère | Jeu d'évaluation | Avant (v1, commit 009c222) | Après (v2) |
|---|---|---|---|
| Accuracy (intention) | challenge v2 (180 phrases écrites à la main) | 0.4778 | 0.8444 |
| Precision macro (intention) | challenge v2 (180 phrases écrites à la main) | 0.3902 | 0.8662 |
| Recall macro (intention) | challenge v2 (180 phrases écrites à la main) | 0.4903 | 0.8479 |
| F1 macro (intention) | challenge v2 (180 phrases écrites à la main) | 0.3995 | 0.8312 |
| Accuracy sur les seules intentions connues du v1 | challenge v2 (180 phrases écrites à la main) | 0.7748 | 0.8919 |
| F1 entités (toutes étiquettes) | challenge v2 (180 phrases écrites à la main) | 0.8338 | 0.8703 |
| Temps d'analyse médian par message (ms) | challenge v2 (180 phrases écrites à la main) | 7.42 | 30.43 |
| Accuracy (intention) | test indépendant (2048 phrases, Gemini) | 0.2744 | 0.7026 |
| Precision macro (intention) | test indépendant (2048 phrases, Gemini) | 0.2504 | 0.7444 |
| Recall macro (intention) | test indépendant (2048 phrases, Gemini) | 0.2739 | 0.7032 |
| F1 macro (intention) | test indépendant (2048 phrases, Gemini) | 0.2443 | 0.7077 |
| Accuracy sur les seules intentions connues du v1 | test indépendant (2048 phrases, Gemini) | 0.3994 | 0.71 |
| F1 entités (toutes étiquettes) | test indépendant (2048 phrases, Gemini) | 0.5491 | 0.781 |
| Temps d'analyse médian par message (ms) | test indépendant (2048 phrases, Gemini) | 7.98 | 30.39 |
| Accuracy (intention) | ancien test du CSV fourni (153) | 0.9869 | 0.9739 |
| Precision macro (intention) | ancien test du CSV fourni (153) | 0.9914 | 0.9905 |
| Recall macro (intention) | ancien test du CSV fourni (153) | 0.9896 | 0.9676 |
| F1 macro (intention) | ancien test du CSV fourni (153) | 0.9895 | 0.9758 |
| Accuracy sur les seules intentions connues du v1 | ancien test du CSV fourni (153) | 0.9869 | 0.9739 |
| Temps d'analyse médian par message (ms) | ancien test du CSV fourni (153) | 7.85 | 28.15 |
| Taille du dataset | — | 1000 lignes fournies, 632 textes uniques ; 853 après enrichissement (train 572) | 17621 (train 13938, validation 1382, test 2148) |
| Intentions couvertes | — | 23 sous-catégories + filtre voyage | 35 intentions (hors sujet inclus) |
| Entités | — | LOC, DATE | LOC, DATE, DURATION, BUDGET, TRAVELERS |
| RAG : hit@3 (questions écrites à la main, moitié test) | — | pas de RAG | 0.842 |
| Modèles à régression logistique | — | 4 | 0 |
