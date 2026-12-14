# Données générées le 14/12/2026, NON intégrées au dataset en service

Style `everyday_neg` (scripts/generate_llm_data.py) : 10 appels Groq gpt-oss-120b, ~260 messages hors voyage
de la vie courante (recettes, courses, achats au souk ou dans la boutique d'un hôtel, réparations), en 5 langues.
But : corriger « donne moi une recette de couscous » et « nheb nechri ghala min hotel fi sousse ».

Un réentraînement avec ces données (binaire + intentions + Isolation Forest) a été mesuré puis **rejeté** :
critères fixés avant la mesure non remplis (phrase 2 de l'utilisateur classée voyage en mode par défaut,
F1 du filtre sur le test 0,798 -> 0,741, contrôles 15/16 -> 14/16, exactitude des intentions sur le test
0,703 -> 0,683). Détails : docs/RAPPORT_FINAL.md, section du 14/12.

Pour les réintégrer : les replacer dans data/v2/llm_raw/ puis relancer scripts/build_dataset.py.
