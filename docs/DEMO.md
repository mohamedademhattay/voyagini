# Démo de soutenance (≈ 3 minutes)

Lancer `lancer_projet.bat` (ou `streamlit run app/streamlit_app.py`), ouvrir http://localhost:8501.
Résultats vérifiés le 15/12/2026 avec les modèles en service, filtre en mode par défaut (binaire + Isolation Forest) (`python -m evaluation...` pour les chiffres).

## 1. Comprendre (onglet 💬 Chat, mode « 🔎 Analyser ») — 1 min
| Message | Ce que l'on montre |
|---|---|
| `Réservez-moi un vol Tunis Istanbul le 5 août pour 2 adultes` | français : flight_booking (96 %), entités LOC ×2, DATE, TRAVELERS |
| `Je cherche un hôtel 4 étoiles à Hammamet pour 3 nuits en juillet pour 2 adultes` | 4 types d'entités (LOC, DURATION, DATE, TRAVELERS) |
| `Do I need a visa for Canada with a Tunisian passport?` | anglais : visa_requirements (98 %) |
| `Kifech el meteo taw fi Sousse?` | arabizi : langue tn_lat, weather_current, LOC Sousse |
| `فما سيركوي في الصحراء من دوز؟` | derja en lettres arabes : activités, LOC دوز |

## 2. Filtrer le hors voyage — 40 s
| Message | Résultat |
|---|---|
| `nheb nechri karhba min souk bahdha sousse` | ⛔ hors voyage (acheter une voiture) |
| `nheb nekri karhba fi sousse lel weekend` | ✅ voyage (louer une voiture pour le week-end) : une seule lettre de différence |
| `nheb nechri ghala min hotel fi sousse` | ⛔ hors voyage |
| `Je cherche un stage à Tunis` | ⛔ hors voyage (emploi, pas de déplacement), refus poli sans appeler le LLM |
| `Je veux acheter une voiture d'occasion à Sfax` | ⛔ hors voyage (même piège en français) |
Dire : 14 % → 74 % des pièges rejetés (85 % en mode binaire + intentions, sélectionnable dans la barre latérale) ; test aveugle (créé après les réglages) : limites expliquées dans le rapport.

## 3. Répondre avec des données réelles (mode « Voyagini répond ») — 1 min
- `Convertis 100 euros en dinars tunisiens` : taux réel du jour (Frankfurter), chiffre vérifié contre la source.
- `Kifech el meteo taw fi Sousse?` : météo réelle (Open-Meteo), réponse en arabizi.
- `Do Tunisians need a visa for Canada?` : réponse tirée de la base documentaire, avec sa source [1].
- Onglet 🗺️ Carte : « un 4 étoiles à Djerba près de la mer » → hôtels OpenStreetMap réels entourés en or.

## 4. Montrer la rigueur — 20 s
Onglet 📊 Modèles ou `docs/RAPPORT_FINAL.md` : avant / après avec intervalles de confiance (McNemar p < 10⁻¹⁴),
stabilité sur 4 graines, ablation du filtre, test aveugle, analyse d'erreurs.

## Limite à montrer honnêtement (si on vous la demande)
- `donne moi une recette de couscous` : acceptée en mode par défaut, car elle tombe dans l'intention voyage
  `local_food` (gastronomie locale), une vraie zone grise. Le mode « binaire + intentions » la rejette.
- `Nheb nemchi l Djerba fi décembre m3a marti` : l'intention (flight_search, 49 %) est hésitante ; l'arabizi reste la
  langue la plus difficile (exactitude 52 % sur le test). Les entités sont justes (Djerba, décembre) depuis le
  nettoyage des entités coupées au milieu d'un mot.
- Test aveugle du filtre : les voyages d'affaires ou d'études sont encore trop souvent refusés (rapport, section 5.3).
