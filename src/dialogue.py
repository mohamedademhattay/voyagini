"""Gestion de la conversation : mémoire des informations du voyage, question ciblée, transfert à un humain.

État d'une conversation (DialogueState) :
- slots : destination, origin, date, duration, budget, travelers — remplis à partir des entités de
  chaque message et CONSERVÉS d'un message à l'autre (« et un hôtel là-bas ? » réutilise la destination) ;
- last_intent : dernière intention de voyage, reprise pour un message court et peu clair (« et demain ? ») ;
- asked : slots déjà demandés (on ne repose pas deux fois la même question).

Règles :
- une seule question par réponse, sur l'information la plus utile qui manque pour l'intention ;
- réservation, annulation, réclamation, demande explicite : transfert à un conseiller avec un résumé ;
- deux messages de suite mal compris : proposition de parler à un conseiller.
"""
import json
import re
from dataclasses import dataclass, field
from datetime import datetime

from .config import FEEDBACK_DIR

SLOTS = ("destination", "origin", "date", "duration", "budget", "travelers")
ORIGIN_CUE = re.compile(r"(?:\bde|\bdepuis|\bfrom|\bmen|\bmin|من)\s*$", re.IGNORECASE)
REQUIRED = {
    "flight_search": ["destination", "date", "origin"], "flight_price": ["destination", "date", "origin"],
    "flight_booking": ["destination", "date", "origin", "travelers"],
    "hotel_search": ["destination", "date"], "hotel_price": ["destination", "date"],
    "hotel_booking": ["destination", "date", "duration", "travelers"], "availability": ["destination", "date"],
    "package_tour": ["destination", "date", "travelers", "budget"],
    "guided_circuit": ["destination", "date", "travelers"],
    "destination_recommendation": ["date", "budget", "travelers"],
    "trip_budget": ["destination", "duration", "travelers"], "itinerary": ["destination", "duration"],
    "weather_current": ["destination"], "weather_forecast": ["destination"],
    "car_rental_search": ["destination", "date"], "car_rental_price": ["destination", "duration"],
    "ground_transport": ["destination"], "airport_transfer": ["destination"],
    "restaurant_search": ["destination"], "tourist_activities": ["destination"], "museum_attraction": ["destination"],
    "local_food": ["destination"], "destination_info": ["destination"], "visa_requirements": ["destination"],
}
HANDOFF_INTENTS = {"human_agent", "flight_booking", "hotel_booking", "cancellation_modification"}
LOCATION_FREE = {"currency_conversion", "exchange_rate", "greeting", "thanks_goodbye", "out_of_scope",
                 "human_agent", "booking_conditions", "cancellation_modification", "flight_status"}
NON_TRAVEL = {"greeting", "thanks_goodbye", "out_of_scope", "human_agent"}

QUESTIONS = {  # deux formulations par question, en alternance (réponses moins répétitives)
    "destination": {"fr": ["Quelle destination vous intéresse ?", "Vous pensez à quelle ville ou quel pays ?"],
                    "en": ["Which destination do you have in mind?", "Where would you like to go?"],
                    "ar": ["ما هي الوجهة التي تهمك؟", "إلى أي مدينة أو بلد تريد السفر؟"],
                    "tn_ar": ["وين تحب تمشي؟", "شنية الوجهة اللي في بالك؟"],
                    "tn_lat": ["Win t7eb temchi?", "Chnowa el destination elli fi balek?"]},
    "origin": {"fr": ["Vous partiriez de quelle ville ?", "Quelle est votre ville de départ ?"],
               "en": ["Which city would you leave from?", "What is your departure city?"],
               "ar": ["من أي مدينة ستنطلق؟", "ما هي مدينة المغادرة؟"],
               "tn_ar": ["منين باش تخرج؟", "شنية المدينة اللي باش تسافر منها؟"],
               "tn_lat": ["Mnin bech tokhrej?", "Chnowa el ville elli bech tsafer menha?"]},
    "date": {"fr": ["À quelles dates souhaitez-vous partir ?", "Vous voyagez à quelle période ?"],
             "en": ["What dates are you thinking of?", "When would you like to travel?"],
             "ar": ["ما هي تواريخ السفر؟", "متى ترغب في السفر؟"],
             "tn_ar": ["وقتاش تحب تسافر؟", "شنية التواريخ اللي تناسبك؟"],
             "tn_lat": ["Wa9tech t7eb tsafer?", "Chnowa el dates elli yensbouk?"]},
    "duration": {"fr": ["Pour combien de jours ou de nuits ?", "Combien de temps dure le séjour ?"],
                 "en": ["For how many days or nights?", "How long will you stay?"],
                 "ar": ["لكم يوما أو ليلة؟", "كم ستدوم الإقامة؟"],
                 "tn_ar": ["قداش من يوم ولا ليلة؟", "قداش باش تقعد؟"],
                 "tn_lat": ["9addech men nhar wala lila?", "9addech bech to93od?"]},
    "budget": {"fr": ["Quel budget prévoyez-vous ?", "Avez-vous un budget maximum, par personne ou au total ?"],
               "en": ["What budget do you have in mind?", "Do you have a maximum budget, per person or in total?"],
               "ar": ["ما هي الميزانية المتوقعة؟", "هل لديك ميزانية قصوى للشخص أو إجمالية؟"],
               "tn_ar": ["قداش الميزانية متاعك؟", "عندك ميزانية قصوى؟"],
               "tn_lat": ["9addech el budget mte3ek?", "3andek budget max?"]},
    "travelers": {"fr": ["Combien de voyageurs (adultes et enfants) ?", "Vous partez à combien ?"],
                  "en": ["How many travellers (adults and children)?", "How many people are travelling?"],
                  "ar": ["كم عدد المسافرين (كبار وأطفال)؟", "كم شخصا سيسافر؟"],
                  "tn_ar": ["قداش من واحد باش تسافروا؟", "كبار وصغار، قداش من واحد؟"],
                  "tn_lat": ["9addech men wa7ed bech tsafrou?", "Kbar w sghar, 9addech men wa7ed?"]},
}
SLOT_NAMES = {"fr": {"destination": "destination", "origin": "départ", "date": "dates", "duration": "durée",
                     "budget": "budget", "travelers": "voyageurs"},
              "en": {"destination": "destination", "origin": "from", "date": "dates", "duration": "length",
                     "budget": "budget", "travelers": "travellers"}}


@dataclass
class DialogueState:
    slots: dict = field(default_factory=dict)
    last_intent: str = ""
    asked: set = field(default_factory=set)
    misunderstood: int = 0
    turns: int = 0
    variant: int = 0
    pending_choice: list = field(default_factory=list)  # 2 intentions proposées quand le modèle hésite
    profile_note: str = ""  # profil du client connu (src/profiles.py), transmis au LLM pour personnaliser

    def summary(self, lang="fr", keys=None):
        """Résumé des informations mémorisées ; keys : seulement celles utiles à l'intention."""
        names = SLOT_NAMES["en" if lang == "en" else "fr"]
        keys = keys or SLOTS
        return ", ".join(f"{names[k]} : {self.slots[k]}" for k in SLOTS if k in keys and self.slots.get(k))


def update_slots(state, text, entities, intent):
    """Range les entités du message dans les slots (la plus récente l'emporte)."""
    locs = [e for e in entities if e["label"] == "LOC"]
    for e in locs:
        before = text[max(0, e["start"] - 8):e["start"]]
        is_origin = bool(ORIGIN_CUE.search(before)) or (
            len(locs) >= 2 and e is locs[0] and intent.startswith("flight") and not re.search(r"\bà\s*$|\bto\s*$", before))
        state.slots["origin" if is_origin else "destination"] = e["text"]
    for lab, slot in (("DATE", "date"), ("DURATION", "duration"), ("BUDGET", "budget"), ("TRAVELERS", "travelers")):
        vals = [e["text"] for e in entities if e["label"] == lab]
        if vals:
            state.slots[slot] = " – ".join(vals) if slot == "date" else vals[-1]
            state.asked.discard(slot)


def missing_slot(state, intent):
    for s in REQUIRED.get(intent, []):
        if not state.slots.get(s) and s not in state.asked:
            return s
    return None


def question(slot, lang, state):
    q = QUESTIONS[slot].get(lang, QUESTIONS[slot]["fr"])
    state.variant += 1
    return q[state.variant % len(q)]


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.IGNORECASE)


def validate_quote(form):
    """Formulaire de demande de devis -> liste d'erreurs (vide si valide)."""
    errors = []
    if len(form.get("name", "").strip()) < 2:
        errors.append("nom")
    contact = form.get("contact", "").strip()
    if not (EMAIL_RE.match(contact) or len(re.sub(r"\D", "", contact)) >= 8):
        errors.append("e-mail ou téléphone valide")
    if not form.get("destination", "").strip():
        errors.append("destination")
    return errors


def save_quote(form, state):
    """Démonstration : demande de devis enregistrée localement (data/feedback/devis.jsonl), avec le résumé du
    voyage. L'agence réelle doit brancher ici son canal (e-mail, CRM)."""
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"time": datetime.now().isoformat(timespec="seconds"), **{k: str(v).strip() for k, v in form.items()},
           "slots": state.slots, "intent": state.last_intent}
    with open(FEEDBACK_DIR / "devis.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def save_handoff(state, lang, last_message):
    """Démonstration : la demande de transfert est enregistrée localement (data/feedback/handoff.jsonl).
    L'agence réelle doit brancher ici son canal (e-mail, CRM, ticket)."""
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"time": datetime.now().isoformat(timespec="seconds"), "language": lang, "intent": state.last_intent,
           "slots": state.slots, "last_message": last_message}
    with open(FEEDBACK_DIR / "handoff.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# ---------------------------------------------------------------- demande de précision (modèle peu sûr)
# Seuil choisi sur la VALIDATION (scripts : voir docs/RAPPORT_FINAL.md) : sous 0,4 de confiance, 10,7 % des
# messages, le modèle n'a raison que dans 65 % des cas, mais la bonne intention est dans ses 2 premières
# hypothèses dans 84 % des cas -> on propose ces 2 options au lieu de deviner. Mesuré sur la validation avec
# needs_choice : question posée pour 4,2 % des messages ; accuracy sur les autres 0,864 (modèle seul : 0,849).
CLARIFY_THRESHOLD = 0.4
INTENT_LABELS = {
    "fr": {"greeting": "dire bonjour", "thanks_goodbye": "remercier / dire au revoir",
           "human_agent": "parler à un conseiller", "out_of_scope": "une question hors voyage",
           "flight_search": "chercher un vol", "flight_price": "connaître le prix d'un vol",
           "flight_status": "suivre un vol", "ground_transport": "un trajet en train, bus ou louage",
           "airport_transfer": "un transfert aéroport", "flight_booking": "réserver un vol",
           "hotel_booking": "réserver un hôtel", "availability": "vérifier une disponibilité",
           "booking_conditions": "les conditions de réservation", "cancellation_modification": "annuler ou modifier",
           "hotel_search": "chercher un hôtel", "hotel_price": "le prix d'un hôtel",
           "hotel_amenities": "les équipements d'un hôtel", "package_tour": "un voyage organisé",
           "guided_circuit": "un circuit guidé", "weather_current": "la météo actuelle",
           "weather_forecast": "les prévisions météo", "currency_conversion": "convertir une somme",
           "exchange_rate": "un taux de change", "tourist_activities": "des activités sur place",
           "museum_attraction": "des sites et musées", "destination_recommendation": "une idée de destination",
           "destination_info": "des informations sur une destination", "visa_requirements": "un visa",
           "travel_documents": "des documents de voyage", "restaurant_search": "un restaurant",
           "local_food": "la cuisine locale", "car_rental_search": "louer une voiture",
           "car_rental_price": "le prix d'une location de voiture", "itinerary": "un programme jour par jour",
           "trip_budget": "le budget du voyage"},
    "en": {"greeting": "say hello", "thanks_goodbye": "say thanks / goodbye", "human_agent": "talk to an advisor",
           "out_of_scope": "a non-travel question", "flight_search": "find a flight", "flight_price": "a flight price",
           "flight_status": "track a flight", "ground_transport": "a train, bus or shared taxi",
           "airport_transfer": "an airport transfer", "flight_booking": "book a flight",
           "hotel_booking": "book a hotel", "availability": "check availability",
           "booking_conditions": "booking conditions", "cancellation_modification": "cancel or change a booking",
           "hotel_search": "find a hotel", "hotel_price": "a hotel price", "hotel_amenities": "hotel amenities",
           "package_tour": "a package holiday", "guided_circuit": "a guided tour",
           "weather_current": "current weather", "weather_forecast": "a weather forecast",
           "currency_conversion": "convert an amount", "exchange_rate": "an exchange rate",
           "tourist_activities": "things to do", "museum_attraction": "sights and museums",
           "destination_recommendation": "a destination idea", "destination_info": "destination information",
           "visa_requirements": "a visa", "travel_documents": "travel documents",
           "restaurant_search": "a restaurant", "local_food": "local food", "car_rental_search": "rent a car",
           "car_rental_price": "a car rental price", "itinerary": "a day-by-day plan", "trip_budget": "a trip budget"},
    "ar": {"greeting": "التحية", "thanks_goodbye": "الشكر / الوداع", "human_agent": "التحدث مع مستشار",
           "out_of_scope": "سؤال خارج السفر", "flight_search": "البحث عن رحلة طيران", "flight_price": "سعر تذكرة",
           "flight_status": "متابعة رحلة", "ground_transport": "قطار أو حافلة أو لواج", "airport_transfer": "نقل من المطار",
           "flight_booking": "حجز رحلة طيران", "hotel_booking": "حجز فندق", "availability": "التحقق من التوفر",
           "booking_conditions": "شروط الحجز", "cancellation_modification": "إلغاء أو تعديل حجز",
           "hotel_search": "البحث عن فندق", "hotel_price": "سعر فندق", "hotel_amenities": "مرافق الفندق",
           "package_tour": "رحلة منظمة", "guided_circuit": "جولة سياحية مع مرشد", "weather_current": "الطقس الحالي",
           "weather_forecast": "توقعات الطقس", "currency_conversion": "تحويل مبلغ", "exchange_rate": "سعر الصرف",
           "tourist_activities": "أنشطة سياحية", "museum_attraction": "معالم ومتاحف",
           "destination_recommendation": "اقتراح وجهة", "destination_info": "معلومات عن وجهة",
           "visa_requirements": "التأشيرة", "travel_documents": "وثائق السفر", "restaurant_search": "مطعم",
           "local_food": "الأكل المحلي", "car_rental_search": "كراء سيارة", "car_rental_price": "سعر كراء سيارة",
           "itinerary": "برنامج يومي", "trip_budget": "ميزانية الرحلة"},
}
CHOICE_TEXT = {
    "fr": "Je veux être sûr de bien vous comprendre : vous souhaitez **1.** {a} ou **2.** {b} ? "
          "Répondez 1 ou 2, ou reformulez si c'est autre chose.",
    "en": "Just to be sure I understand: do you want **1.** {a} or **2.** {b}? Reply 1 or 2, or rephrase if it's "
          "something else.",
    "ar": "حتى أفهمك جيدا: هل تقصد **1.** {a} أم **2.** {b}؟ أجب بـ 1 أو 2، أو أعد صياغة طلبك إن كان شيئا آخر.",
    "tn_ar": "باش نفهمك مليح: تحب **1.** {a} ولا **2.** {b}؟ جاوب بـ 1 ولا 2، ولا عاود قول طلبك كان حاجة أخرى.",
    "tn_lat": "Bech nefhmek mli7 : t7eb **1.** {a} wala **2.** {b} ? Jaweb b 1 wala 2, wala 3awed 9oul talbek ken "
              "7aja okhra.",
}
CHOICE_TOKENS = {"1": 0, "2": 1, "un": 0, "deux": 1, "one": 0, "two": 1, "a": 0, "b": 1, "wa7ed": 0, "zouz": 1,
                 "واحد": 0, "اثنان": 1, "زوز": 1, "le premier": 0, "le deuxième": 1, "le second": 1,
                 "the first": 0, "the second": 1, "1.": 0, "2.": 1}


def intent_label(intent, lang):
    table = INTENT_LABELS.get({"tn_ar": "ar", "tn_lat": "fr"}.get(lang, lang), INTENT_LABELS["fr"])
    return table.get(intent, intent)


# Chercher / réserver le même service : traitement quasi identique -> pas de question (on garde la 1re
# hypothèse). Testé puis écarté : préférer « chercher » quand l'écart est faible fait BAISSER l'accuracy en
# validation (0,864 -> 0,841) : dans ces cas serrés, la bonne réponse est plus souvent la réservation.
SAME_SERVICE = {"flight_booking": "flight_search", "hotel_booking": "hotel_search"}


def needs_choice(top3):
    """Les 2 premières hypothèses mènent-elles à des traitements différents ? (sinon inutile de demander)"""
    from .config import INTENT_TO_CAT
    if len(top3) < 2:
        return False
    a, b = top3[0][0], top3[1][0]
    if SAME_SERVICE.get(a) == b or SAME_SERVICE.get(b) == a:
        return False
    booking = {"flight_booking", "hotel_booking", "cancellation_modification", "human_agent", "out_of_scope"}
    return INTENT_TO_CAT[a] != INTENT_TO_CAT[b] or bool({a, b} & booking)


def choice_answer(text, state):
    """« 1 », « le deuxième », « zouz »... -> intention choisie parmi state.pending_choice, sinon None."""
    if not state.pending_choice:
        return None
    t = text.strip().casefold().rstrip(" .!?؟")
    k = CHOICE_TOKENS.get(t)
    return state.pending_choice[k] if k is not None and k < len(state.pending_choice) else None
