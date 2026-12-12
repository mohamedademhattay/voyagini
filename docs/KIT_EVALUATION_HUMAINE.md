# Kit d'évaluation humaine et de test externe

Ces deux évaluations doivent être faites par des **personnes**. Aucune note ni aucune phrase de test ne doit
être écrite par une IA : ce serait une fausse évaluation, et elle se repère facilement.

## A. Évaluation humaine des réponses (≈ 30 à 40 min par personne)

**Qui** : au moins **deux personnes**. L'idéal : une qui parle tunisien, et aucune qui ait écrit le projet.
Elles notent **chacune de leur côté**, sans se concerter.

1. La fiche `evaluation/fiches/fiche_a_noter.csv` contient 50 messages variés (5 langues, pièges hors voyage,
   suites de conversation) avec la réponse réelle de Voyagini. Pour la regénérer : `python scripts/prepare_human_eval.py`.
2. Chaque personne la copie sous le nom `evaluation/fiches/notes_<prenom>.csv` (par exemple `notes_amira.csv`) et
   l'ouvre dans Excel, LibreOffice ou Google Sheets (séparateur « ; »).
3. Pour chaque ligne, elle met une note de **1 à 5** dans la colonne `note`, et un commentaire si besoin :

| Note | Signification |
|---|---|
| 5 | Réponse juste, utile, dans la bonne langue, rien d'inventé |
| 4 | Juste et utile, un petit défaut (un peu longue, un détail manque) |
| 3 | Acceptable : comprend la demande, mais réponse incomplète ou maladroite |
| 2 | Mauvaise compréhension partielle, ou mauvaise langue, ou peu utile |
| 1 | Faux, hors sujet, ou information inventée (prix, numéro, horaire...) |

   Pour un message hors voyage, un refus poli dans la bonne langue mérite 5.
4. Enregistrer en CSV (séparateur « ; », encodage UTF-8), puis lancer :
   ```bash
   python -m evaluation.human_eval_report      # -> reports/v2/human_eval.json
   ```
   Le rapport donne la moyenne par personne, par langue et par type, et l'accord entre les deux personnes
   (accord exact, accord à ±1, kappa pondéré). Cible : moyenne ≥ 3,5.

Variante : l'onglet « 📝 Évaluation » de l'interface permet aussi de noter ; les deux sources sont réunies.

## B. Test externe (≈ 1 h, une personne qui n'a jamais vu le projet)

1. Copier `data/v2/external_test_TEMPLATE.tsv` en `data/v2/external_test.tsv`.
2. La personne écrit **environ 100 phrases** comme un vrai client, sans regarder les données du projet, en
   mélangeant les langues. Idéalement 25 % en tunisien (lettres arabes ou arabizi), et 10 à 15 phrases hors voyage,
   dont des pièges (« nheb nechri karhba », « je cherche un stage »).
3. Pour chaque phrase : l'intention parmi les 35 et les entités, au format décrit dans `docs/GUIDE_ANNOTATION.md`.
4. Lancer :
   ```bash
   python -m evaluation.external_test          # -> reports/v2/external_test.json
   ```

## C. Ce qu'on écrit ensuite dans le rapport
Les chiffres de `reports/v2/human_eval.json` et `reports/v2/external_test.json`, **tels quels**, avec le nombre de
personnes, leur profil (par exemple « 2 étudiants, dont 1 tunisophone ») et la date. Un résultat moyen et honnête
vaut mieux qu'un résultat parfait invérifiable.
