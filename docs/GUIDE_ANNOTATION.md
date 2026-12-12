# Guide d'annotation : test externe et évaluation humaine

Ce guide est destiné à une personne **qui n'a pas participé au projet**. Son regard extérieur donne une mesure vraiment indépendante de Voyagini.

## 1. Test externe (`data/v2/external_test.tsv`)

Copiez `data/v2/external_test_TEMPLATE.tsv` en `data/v2/external_test.tsv`. Écrivez une demande par ligne, séparée par des **tabulations**, en imaginant de vrais clients d'agence. Visez **100 à 200 phrases** dans les 5 langues : français, anglais, arabe standard, tunisien en lettres arabes, tunisien en lettres latines (arabizi).

| Colonne | Contenu |
|---|---|
| `text` | le message du client, tel qu'il l'écrirait (fautes comprises) |
| `language` | `fr`, `en`, `ar`, `tn_ar` ou `tn_lat` |
| `intent` | une intention de la liste ci-dessous (ou `ambiguous` si la demande est vraiment indécidable) |
| `entities` | `ETIQUETTE:texte exact` séparés par `|` ; étiquettes `LOC`, `DATE`, `DURATION`, `BUDGET`, `TRAVELERS` ; texte recopié **exactement** depuis le message |

Exemple : `Je veux réserver un vol Tunis-Rome le 3 mars pour 2 adultes` → `flight_booking` → `LOC:Tunis|LOC:Rome|DATE:3 mars|TRAVELERS:2 adultes`

### Les 35 intentions

| Groupe | Intentions |
|---|---|
| Conversation | `greeting` (bonjour), `thanks_goodbye` (merci, au revoir), `human_agent` (parler à un conseiller, réclamation) |
| Hors sujet | `out_of_scope` (tout ce qui n'est pas du voyage) |
| Transport | `flight_search`, `flight_price`, `flight_status` (retard, suivi d'un vol), `ground_transport` (train, bus, louage, ferry), `airport_transfer` |
| Réservation | `flight_booking`, `hotel_booking` (l'**acte** de réserver), `availability` (reste-t-il des places), `booking_conditions` (acompte, paiement, pièces), `cancellation_modification` |
| Hébergement | `hotel_search`, `hotel_price`, `hotel_amenities` (piscine, wifi…) |
| Voyages organisés | `package_tour` (séjour tout compris, vol + hôtel), `guided_circuit` (circuit en plusieurs étapes avec guide) |
| Météo | `weather_current`, `weather_forecast` |
| Change | `currency_conversion` (convertir un montant), `exchange_rate` (connaître un taux) |
| Activités | `tourist_activities`, `museum_attraction` |
| Destinations | `destination_recommendation` (où partir ?), `destination_info` (infos sur un lieu précis) |
| Documents | `visa_requirements`, `travel_documents` (passeport, assurance, autorisation parentale) |
| Restauration | `restaurant_search`, `local_food` |
| Location de voiture | `car_rental_search`, `car_rental_price` |
| Planification | `itinerary` (programme jour par jour), `trip_budget` (combien prévoir) |

Règles utiles :
- « chercher » un vol ou un hôtel donne `*_search` ; « réserver » ou « confirmer » donne `*_booking` ;
- un montant à convertir est un `BUDGET` ; « une semaine » est une `DURATION`, « la semaine prochaine » une `DATE` ;
- n'annotez que ce qui est **écrit** dans le message.

Ensuite : `python -m evaluation.external_test` (résultats dans `reports/v2/external_test.json`).

## 2. Évaluation humaine (onglet « 📝 Évaluation »)

1. Cliquez sur « Générer les 30 réponses de Voyagini ».
2. Notez chaque réponse de 1 à 5 :
   - **5** : correcte, utile, dans la bonne langue, sans information inventée ;
   - **4** : correcte avec un petit défaut (style, longueur) ;
   - **3** : utile mais incomplète ou maladroite ;
   - **2** : peu utile ou partiellement fausse ;
   - **1** : fausse, hors sujet, mauvaise langue ou information inventée (prix, horaires…).
3. Indiquez vos initiales et enregistrez.
4. **Idéalement, deux personnes notent les mêmes réponses, chacune de son côté.**

Ensuite : `python -m evaluation.human_eval_report`. Le rapport donne la moyenne (cible ≥ 3,5) et l'accord entre les deux évaluateurs (accord exact, accord à ±1 point, kappa pondéré), dans `reports/v2/human_eval.json`.
