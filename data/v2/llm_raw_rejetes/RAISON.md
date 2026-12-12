# Appels LLM écartés du dataset

`groq__*__tn_lat__short__0.json` (34 fichiers, gpt-oss-20b, 12/12/2026) : messages courts en arabizi souvent
incohérents (ex. « 7omti b7al 3as », « t7eb 5la5 b7al 5oun »), tous étiquetés comme demandes de voyage.
Mesuré : avec eux, le filtre binaire ne rejetait plus que 25 % des pièges hors voyage en arabizi (contre 75 à 95 %
dans les autres langues), le modèle ayant appris « arabizi court = voyage ». Gardés ici pour la traçabilité ;
build_dataset.py ne lit que data/v2/llm_raw/.

`groq__*__tn_ar__motive_pos__0.json` écrits par gpt-oss-20b (12/12 soir) : derja en lettres arabes mêlée de
marocain (« بغيت ») et de mots déformés (« الدّجّارّة », « السّبّيت »). Écartés pour la même raison ; à
regénérer avec gpt-oss-120b.
