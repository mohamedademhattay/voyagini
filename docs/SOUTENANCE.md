# Préparer la soutenance : questions probables du jury et réponses

Chiffres vérifiés le 15/12/2026 avec les modèles en service (sources : `docs/RAPPORT_FINAL.md`, `reports/v2/`).
La démo pas à pas est dans `docs/DEMO.md`.

## Le pitch (30 secondes)
Voyagini est un assistant d'agence de voyage tunisienne qui comprend le français, l'anglais, l'arabe et le
tunisien (en lettres arabes et en arabizi). Une chaîne NLP entraînée par nos soins fait le travail : langue,
filtre voyage / hors voyage, 35 intentions et entités. Les réponses s'appuient sur des données réelles (météo,
change, hôtels OpenStreetMap, base documentaire avec sources), jamais sur des prix inventés.

## Chiffres à connaître par cœur
| Quoi | Chiffre |
|---|---|
| Intentions (35 classes), test | exactitude 0,703 · F1 macro 0,708 (challenge écrit à la main : 0,844) |
| Entités (LOC, DATE, DURATION, BUDGET, TRAVELERS) | F1 0,804 sur le test, 0,887 sur le challenge |
| Filtre, pièges du test rejetés | 14 % (ancien filtre) → 74 % (mode par défaut) / 85 % (binaire + intentions) |
| Filtre, test aveugle n° 2 (184 messages, figé avant) | F1 0,778 (ancien filtre : 0,665) |
| Tests automatiques | 95, intégration continue GitHub Actions |

## Questions probables

**« Pourquoi pas une régression logistique ? »**
Elle était exclue par la consigne. Nous avons comparé un MLP sur TF-IDF, un k-NN et un MLP sur des embeddings
gelés, puis un e5-small fine-tuné. Le choix s'est fait sur la validation seule, et le fine-tuné a gagné.

**« Vos données sont générées par un LLM : n'est-ce pas circulaire ? »**
- Le train vient de gpt-oss (Groq). Le test vient d'une autre famille de modèles (Gemini), avec une autre consigne.
- Les quasi-doublons entre train et test sont supprimés (intersection 0).
- Il existe un challenge écrit à la main et deux tests aveugles créés après les réglages.
- Des données jugées mauvaises (arabizi de gpt-oss-20b) ont été rejetées et archivées avec la raison.

**« Comment savez-vous que l'amélioration n'est pas due au hasard ? »**
Nous avons utilisé des intervalles de confiance par bootstrap et le test de McNemar (p < 10⁻¹⁴ pour le filtre).
La stabilité a été vérifiée sur 4 graines, avec une ablation du filtre (`reports/v2/statistics.json`).

**« Pourquoi un modèle binaire ET une Isolation Forest ? »**
- Le modèle binaire est supervisé : il apprend des pièges (« acheter une voiture à Sousse »).
- L'Isolation Forest ne voit que des voyages : elle repère ce qui est atypique.
- Son score est calibré en probabilité (régression isotone), puis fusionné avec le binaire.
- Honnêtement, son apport est faible (+0,01 de F1) : un modèle à une seule classe ne rattrape presque aucune erreur
  d'un modèle qui partage sa représentation. Nous l'avons mesuré et documenté. Les autres modes restent sélectionnables.

**« Pourquoi avoir rejeté vos derniers réentraînements ? »**
Les critères étaient fixés avant la mesure : les phrases de référence doivent être justes, et rien ne doit
reculer sur le test. Deux réentraînements (13/12 et 14/12) déplaçaient les erreurs au lieu de les réduire, par
exemple en rejetant plus de pièges tout en perdant des intentions. Nous avons donc gardé les modèles qui
gagnaient. Tout est dans le rapport.

**« Quelle est la plus grande faiblesse ? »**
- **L'arabizi** : environ 50 % d'exactitude en intentions, car c'est la langue la plus variable à l'écrit.
- **Le tunisien en lettres arabes et l'arabe marocain** au test aveugle du filtre.
- **Les recettes** (« recette de couscous ») tombent dans l'intention voyage `local_food` en mode par défaut.

La piste : des données écrites par de vrais locuteurs, que des données générées ne remplacent pas.

**« Le chatbot invente-t-il des prix ? »**
Non. Aucun prix, aucune disponibilité ni aucune réservation n'est simulé. Les chiffres viennent des API
(Frankfurter, Open-Meteo, OpenStreetMap). Sinon, le bot oriente vers un conseiller. L'agence de démo de la base
documentaire est marquée fictive.

**« Et si l'API du LLM tombe ? »**
Une chaîne de secours prend le relais : gpt-oss-120b, puis gpt-oss-20b (quota séparé), puis Gemini. En dernier
recours, une réponse hors ligne s'appuie sur la NLP et les API. L'utilisateur voit un message clair, et le détail
technique va au journal.

**« Où sont les clés API ? »**
Dans un fichier `.env` local, jamais commité (`.gitignore`). Rien ne se trouve dans le frontend.

## À faire avant la soutenance (seulement par des personnes)
1. **Évaluation humaine.** Deux personnes notent `evaluation/fiches/fiche_a_noter.csv`, puis on lance
   `python -m evaluation.human_eval_report`. Voir `docs/KIT_EVALUATION_HUMAINE.md`.
2. **Test externe.** Une personne extérieure écrit environ 100 phrases (même kit, partie B).
3. **Répétition.** Faire la démo deux fois en entier, sur la machine de la soutenance, avec Internet.
