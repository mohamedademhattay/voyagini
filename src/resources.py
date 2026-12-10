"""Ressources linguistiques : dictionnaire de lieux (gazetteer) et vocabulaire temporel.

Choix assumé : certaines petites villes (Tabarka, Kélibia, Douz, Enfidha, Sidi Bou Said, طبرقة)
ne sont PAS dans le gazetteer. Elles apparaissent dans le jeu "challenge" pour mesurer si le
modèle NER appris arrive à reconnaître des lieux qu'aucun dictionnaire ne contient.
"""
from .text_utils import normalize_token, tokenize

LOCATIONS = [
    # Tunisie (latin / arabe / arabizi)
    "Tunis", "Tounes", "تونس", "Tunisie", "Tunisia",
    "Djerba", "Jerba", "جربة",
    "Sousse", "Soussa", "سوسة",
    "Hammamet", "الحمامات",
    "Tozeur", "توزر",
    "Monastir", "المنستير",
    "Sfax", "صفاقس",
    "Nabeul", "نابل",
    "Bizerte", "Bizerta", "بنزرت",
    "Kairouan", "Kairwan", "القيروان",
    "Mahdia", "المهدية",
    "Gabès", "قابس",
    "Carthage", "قرطاج",
    "Médenine", "مدنين",
    "Tataouine", "تطاوين",
    "Gafsa", "قفصة",
    "Kasserine", "القصرين",
    "Béja", "باجة",
    "Jendouba", "جندوبة",
    "Le Kef", "الكاف",
    "Zaghouan", "زغوان",
    "Ariana", "أريانة",
    "Kébili", "قبلي",
    # Monde
    "Paris", "باريس",
    "Rome", "Roma", "روما",
    "Istanbul", "إسطنبول", "اسطنبول",
    "Marseille", "مرسيليا",
    "Madrid", "مدريد",
    "Londres", "London", "لندن",
    "Lisbonne", "Lisbon", "لشبونة",
    "Barcelone", "Barcelona", "برشلونة",
    "Berlin", "برلين",
    "Dubaï", "Dubai", "دبي",
    "Le Caire", "Cairo", "القاهرة",
    "Casablanca", "الدار البيضاء",
    "Marrakech", "مراكش",
    "Alger", "Algiers",
    "Tripoli", "طرابلس",
    "Milan", "ميلانو",
    "Lyon", "ليون",
    "New York", "نيويورك",
    "Montréal", "مونتريال",
    "Bruxelles", "Brussels", "بروكسل",
    "Amsterdam", "أمستردام",
    "Genève", "Geneva", "جنيف",
    "Doha", "الدوحة",
    # Pays
    "France", "فرنسا",
    "Italie", "Italy", "إيطاليا",
    "Turquie", "Turkey", "Turkia", "تركيا",
    "Espagne", "Spain", "إسبانيا",
    "Canada", "كندا",
    "Maroc", "Morocco", "المغرب",
    "Algérie", "Algeria", "الجزائر",
    "Égypte", "Egypt", "مصر",
    "Allemagne", "Germany", "ألمانيا",
]

MONTHS = [
    "janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
    "octobre", "novembre", "décembre",
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december",
    "جانفي", "فيفري", "مارس", "أفريل", "ماي", "جوان", "جويلية", "أوت", "سبتمبر", "أكتوبر",
    "نوفمبر", "ديسمبر", "يناير", "فبراير", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس",
    "janfi", "fivri", "jwan", "jwilia",
]
WEEKDAYS = [
    "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد",
    "sebt", "a7ad", "tnin", "thleth", "arb3a", "khmis", "jem3a",
]
RELATIVE_SINGLE = [
    "demain", "après-demain", "tomorrow", "tonight", "غدا", "غدوة", "ghodwa", "ghodwe",
    "الويكاند",
]
SEASONS = [
    "été", "hiver", "printemps", "automne", "summer", "winter", "spring", "autumn",
    "الصيف", "الشتاء", "الربيع", "الخريف", "sif", "chta", "rbi3",
]
DURATION_SINGLE = ["أسبوع", "أسبوعين", "يومين", "جمعة", "jem3a", "weekend", "week-end"]
NUMBER_WORDS = [
    "un", "une", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "dix", "quinze",
    "a", "one", "two", "three", "four", "five", "seven", "ten",
    "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "عشرة", "زوز",
]
DURATION_UNITS = [
    "jour", "jours", "nuit", "nuits", "semaine", "semaines",
    "day", "days", "night", "nights", "week", "weeks",
    "أيام", "ليال", "ليالي", "أسابيع", "iyem", "lyeli",
]
RANGE_WORDS = ["au", "à", "-", "to", "إلى", "الى", "l"]

# Expressions multi-mots (tuples de mots normalisés)
RELATIVE_PHRASES = [
    "la semaine prochaine", "semaine prochaine", "le mois prochain", "mois prochain",
    "ce week-end", "le week-end prochain", "week-end prochain", "cet été", "l'été prochain",
    "été prochain", "next week", "next month", "next weekend", "this weekend", "the weekend",
    "next summer", "this summer", "next year", "الأسبوع القادم", "الشهر القادم",
    "نهاية الأسبوع", "الصيف القادم", "بعد غد", "الجمعة الجاية", "الشهر الجاي",
    "jem3a jeya", "chhar jey", "el weekend", "el weekend hedha", "l weekend", "ba3d ghodwa",
]

N = normalize_token
LOC_VOCAB = {}
for name in LOCATIONS:
    key = tuple(N(t) for t, _, _ in tokenize(name))
    LOC_VOCAB[key] = name
MONTH_SET = {N(m) for m in MONTHS}
WEEKDAY_SET = {N(w) for w in WEEKDAYS}
SINGLE_DATE_SET = {N(w) for w in RELATIVE_SINGLE + SEASONS + DURATION_SINGLE} | MONTH_SET
NUMBER_SET = {N(w) for w in NUMBER_WORDS}
UNIT_SET = {N(w) for w in DURATION_UNITS}
RANGE_SET = {N(w) for w in RANGE_WORDS}
PHRASE_SET = {tuple(N(t) for t, _, _ in tokenize(p)) for p in RELATIVE_PHRASES}

# Vocabulaire utilisé pour couper les proclitiques arabes (لجربة -> ل + جربة)
SPLIT_VOCAB = {k[0] for k in LOC_VOCAB if len(k) == 1} | SINGLE_DATE_SET | WEEKDAY_SET | UNIT_SET


def tok(text):
    """Tokenisation standard du projet (avec découpage des proclitiques connus)."""
    return tokenize(text, split_vocab=SPLIT_VOCAB)
