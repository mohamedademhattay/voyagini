"""Villes et destinations touristiques de Tunisie (coordonnées approximatives du centre-ville).

Sert à : (1) rattacher chaque hôtel OpenStreetMap à la ville la plus proche, (2) l'onglet « Destinations »,
(3) relier une entité LOC détectée par le NER (ex. « جربة », « Djerba ») à la carte.
"""
from .text_utils import normalize_token

# nom, latitude, longitude, région, emoji, description courte, meilleure période, alias (toutes graphies)
DESTINATIONS = [
    ("Tunis", 36.8065, 10.1815, "Nord", "🕌", "La capitale : médina classée à l'UNESCO, souks et musée du Bardo.",
     "mars–juin, sept.–nov.", ["tunis", "tounes", "تونس"]),
    ("Sidi Bou Said", 36.8708, 10.3417, "Nord", "💙", "Village blanc et bleu perché au-dessus du golfe de Tunis.",
     "avril–octobre", ["sidi bou said", "سيدي بو سعيد"]),
    ("Carthage", 36.8528, 10.3233, "Nord", "🏛️", "Site archéologique punique et romain inscrit à l'UNESCO.",
     "toute l'année", ["carthage", "قرطاج"]),
    ("Bizerte", 37.2744, 9.8739, "Nord", "⚓", "Vieux port, plages et lac au nord du pays.", "juin–septembre",
     ["bizerte", "bizerta", "بنزرت"]),
    ("Tabarka", 36.9544, 8.7580, "Nord-Ouest", "🌲", "Côte boisée, corail et plongée près de la frontière algérienne.",
     "mai–septembre", ["tabarka", "طبرقة"]),
    ("Hammamet", 36.4000, 10.6167, "Cap Bon", "🏖️", "Station balnéaire, plages de sable fin et petite médina.",
     "mai–octobre", ["hammamet", "الحمامات"]),
    ("Nabeul", 36.4561, 10.7376, "Cap Bon", "🏺", "Capitale de la poterie et du Cap Bon.", "mai–octobre",
     ["nabeul", "نابل"]),
    ("Kélibia", 36.8476, 11.0939, "Cap Bon", "🏰", "Fort dominant la mer et plages parmi les plus claires du pays.",
     "juin–septembre", ["kelibia", "kélibia", "قليبية"]),
    ("Sousse", 35.8256, 10.6360, "Sahel", "🌅", "Médina classée à l'UNESCO, ribat et plages animées.",
     "mai–octobre", ["sousse", "soussa", "سوسة"]),
    ("Monastir", 35.7643, 10.8113, "Sahel", "🛡️", "Ribat, mausolée Bourguiba et marina.", "mai–octobre",
     ["monastir", "المنستير"]),
    ("Mahdia", 35.5047, 11.0622, "Sahel", "🐟", "Presqu'île calme, port de pêche et plages.", "juin–septembre",
     ["mahdia", "المهدية"]),
    ("Kairouan", 35.6781, 10.0963, "Centre", "🕌", "Ville sainte : Grande Mosquée et médina classée à l'UNESCO.",
     "octobre–avril", ["kairouan", "kairwan", "القيروان"]),
    ("El Jem", 35.2967, 10.7128, "Centre", "🏟️", "Amphithéâtre romain parmi les mieux conservés au monde (UNESCO).",
     "octobre–mai", ["el jem", "الجم"]),
    ("Sfax", 34.7406, 10.7603, "Sud-Est", "🏙️", "Deuxième ville du pays, médina authentique, porte des îles Kerkennah.",
     "avril–octobre", ["sfax", "صفاقس"]),
    ("Djerba", 33.8750, 10.8575, "Sud-Est", "🏝️", "Île du sud : plages, Houmt Souk et synagogue de la Ghriba.",
     "avril–octobre", ["djerba", "jerba", "جربة"]),
    ("Zarzis", 33.5039, 11.1122, "Sud-Est", "🌴", "Plages et oliveraies face à Djerba.", "mai–octobre",
     ["zarzis", "جرجيس"]),
    ("Gabès", 33.8815, 10.0982, "Sud", "🌿", "Oasis maritime unique en Méditerranée.", "octobre–avril",
     ["gabes", "gabès", "قابس"]),
    ("Matmata", 33.5442, 9.9681, "Sud", "🏜️", "Habitations troglodytes berbères.", "octobre–avril",
     ["matmata", "مطماطة"]),
    ("Douz", 33.4500, 9.0167, "Sud", "🐪", "Porte du Sahara : dunes, méharées et festival du Sahara.",
     "octobre–avril", ["douz", "دوز"]),
    ("Tozeur", 33.9197, 8.1335, "Sud-Ouest", "🌴", "Oasis et palmeraie, chott el-Jérid et décors de cinéma.",
     "octobre–avril", ["tozeur", "توزر"]),
]

CITY_COORDS = {d[0]: (d[1], d[2]) for d in DESTINATIONS}
_ALIASES = {normalize_token(a): d[0] for d in DESTINATIONS for a in d[7]}


def city_from_text(text):
    """« جربة », « Jerba », « DJERBA » -> « Djerba » ; None si la ville n'est pas connue."""
    return _ALIASES.get(normalize_token(text.strip()))
