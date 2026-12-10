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
