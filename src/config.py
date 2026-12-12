"""Configuration centrale du projet : chemins, labels et graine aléatoire."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Signature HTTP envoyée aux API externes. Sans elle, urllib envoie "Python-urllib/3.x",
# que certains pare-feu (Cloudflare devant Groq) bloquent : HTTP 403 "error code: 1010".
USER_AGENT = "agent-voyage-GLSI3/1.0 (projet etudiant)"

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FEEDBACK_DIR = ROOT / "data" / "feedback"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_CSV = DATA_RAW / "dataset_agent_voyage_multilingue_1000.csv"
AUGMENT_TSV = DATA_RAW / "augmentation_manual.tsv"
CHALLENGE_TSV = DATA_RAW / "challenge_set.tsv"

SEED = 42

LANGUAGES = ["fr", "en", "ar", "tn_ar", "tn_lat"]
LANGUAGE_NAMES = {
    "fr": "Français",
    "en": "Anglais",
    "ar": "Arabe standard",
    "tn_ar": "Dialecte tunisien (graphie arabe)",
    "tn_lat": "Dialecte tunisien (graphie latine / arabizi)",
}

# Hiérarchie catégorie -> sous-catégories (10 catégories, 23 sous-catégories)
HIERARCHY = {
    "transport": ["flight_search", "flight_price", "train_bus", "airport_transfer"],
    "accommodation": ["hotel_search", "hotel_price", "hotel_amenities"],
    "weather": ["weather_current", "weather_forecast"],
    "currency": ["currency_conversion", "exchange_rate"],
    "activities": ["tourist_activities", "museum_attraction"],
    "destination": ["destination_recommendation", "destination_info"],
    "documents": ["visa_requirements", "travel_documents"],
    "food": ["restaurant_search", "local_food"],
    "car_rental": ["car_rental_search", "car_rental_price"],
    "travel_planning": ["itinerary", "trip_budget"],
}
CATEGORIES = list(HIERARCHY.keys())
SUBCATEGORIES = [s for subs in HIERARCHY.values() for s in subs]
SUB_TO_CAT = {s: c for c, subs in HIERARCHY.items() for s in subs}

CATEGORY_NAMES_FR = {
    "transport": "Transport",
    "accommodation": "Hébergement",
    "weather": "Météo",
    "currency": "Change de devises",
    "activities": "Activités touristiques",
    "destination": "Destinations",
    "documents": "Documents et visas",
    "food": "Restaurants et gastronomie",
    "car_rental": "Location de voitures",
    "travel_planning": "Planification de voyage",
}

NER_LABELS = ["O", "B-LOC", "I-LOC", "B-DATE", "I-DATE"]

# ---------------------------------------------------------------- taxonomie v2 (intentions)
# Une seule étiquette par message : l'intention. La catégorie s'en déduit (INTENT_TO_CAT).
# Le hors-sujet est une intention comme les autres : plus besoin d'un filtre séparé.
# Chaque description sert à la fois de documentation et de consigne pour la génération de données.
INTENTS = {
    "conversation": {
        "greeting": "salutation ou prise de contact (bonjour, salut, ça va ?)",
        "thanks_goodbye": "remerciement, satisfaction ou au revoir",
        "human_agent": "demande à parler à un conseiller humain, à être rappelé, réclamation, contacter l'agence",
    },
    "out_of_scope": {
        "out_of_scope": "question sans rapport avec le voyage (cuisine à la maison, maths, santé, sport, informatique, politique...)",
    },
    "transport": {
        "flight_search": "chercher un vol ou des vols entre deux villes",
        "flight_price": "prix d'un billet d'avion",
        "flight_status": "statut, horaire, retard ou suivi d'un vol précis",
        "ground_transport": "train, bus, louage, ferry, métro ou meilleur moyen d'aller d'une ville à une autre",
        "airport_transfer": "navette ou taxi entre l'aéroport et l'hôtel ou la ville",
    },
    "booking": {
        "flight_booking": "réserver un billet d'avion (acte de réservation, pas une simple recherche)",
        "hotel_booking": "réserver une chambre d'hôtel (acte de réservation)",
        "availability": "disponibilité : reste-t-il des places, des chambres, du stock pour une date",
        "booking_conditions": "conditions de réservation : acompte, paiement, pièces à fournir, délais",
        "cancellation_modification": "annuler ou modifier une réservation, un billet, une date, remboursement",
    },
    "accommodation": {
        "hotel_search": "chercher un hôtel ou un hébergement",
        "hotel_price": "prix d'une nuit d'hôtel",
        "hotel_amenities": "équipements d'un hôtel (piscine, wifi, petit-déjeuner, parking, animaux)",
    },
    "packages": {
        "package_tour": "voyage organisé, séjour tout compris, formule avec vol + hôtel, omra",
        "guided_circuit": "circuit touristique, excursion guidée, tour de plusieurs étapes (désert, ksour...)",
    },
    "weather": {
        "weather_current": "météo actuelle d'une ville",
        "weather_forecast": "prévisions météo pour des jours à venir",
    },
    "currency": {
        "currency_conversion": "convertir un montant d'une devise à une autre",
        "exchange_rate": "taux de change entre deux devises",
    },
    "activities": {
        "tourist_activities": "activités et choses à faire sur place",
        "museum_attraction": "musées, monuments, sites à visiter, horaires et entrées",
    },
    "destination": {
        "destination_recommendation": "conseil de destination selon un budget, une période ou des goûts",
        "destination_info": "informations générales sur une destination (langue, sécurité, meilleure période)",
    },
    "documents": {
        "visa_requirements": "visa nécessaire ou non, démarches de visa",
        "travel_documents": "passeport, carte d'identité, assurance voyage, autorisation parentale",
    },
    "food": {
        "restaurant_search": "trouver un restaurant",
        "local_food": "plats et spécialités locales",
    },
    "car_rental": {
        "car_rental_search": "louer une voiture",
        "car_rental_price": "prix d'une location de voiture",
    },
    "travel_planning": {
        "itinerary": "construire un programme ou un itinéraire jour par jour",
        "trip_budget": "estimer le budget total d'un voyage",
    },
}
INTENT_LIST = [i for d in INTENTS.values() for i in d]
INTENT_TO_CAT = {i: c for c, d in INTENTS.items() for i in d}
CATEGORY_LIST = list(INTENTS)
CATEGORY_NAMES_FR_V2 = {**CATEGORY_NAMES_FR, "conversation": "Conversation", "out_of_scope": "Hors sujet",
                        "booking": "Réservation", "packages": "Voyages organisés et circuits"}
# Ancienne étiquette (dataset fourni) -> intention v2
LEGACY_SUB_TO_INTENT = {"train_bus": "ground_transport"}

# Entités v2 : lieux, dates, durées, budget, nombre de voyageurs
ENTITY_LABELS = ["LOC", "DATE", "DURATION", "BUDGET", "TRAVELERS"]
DATA_V2 = ROOT / "data" / "v2"
KB_DIR = ROOT / "data" / "kb"
CACHE_DIR = ROOT / "data" / "cache"
