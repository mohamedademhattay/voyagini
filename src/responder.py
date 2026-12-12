"""Voyagini v2 : réponse à un message (NLU + dialogue + données réelles + RAG + génération).

Étapes pour chaque message :
1. Analyse (src/pipeline.py) : langue, intention (35, hors sujet inclus), entités (lieux, dates, durée,
   budget, voyageurs).
2. Dialogue (src/dialogue.py) : les informations du voyage sont mémorisées d'un message à l'autre ;
   un message court et peu clair reprend l'intention précédente ; une seule question si une
   information indispensable manque ; transfert à un conseiller si nécessaire.
3. Données réelles, jamais simulées : météo (Open-Meteo), change (Frankfurter), géographie (Nominatim),
   résumé Wikipedia, hôtels OpenStreetMap, statut de vol (Aviationstack, avec clé). Les prix et
   disponibilités de vols et d'hôtels ne sont fournis par aucune API accessible : on le dit.
4. RAG (src/rag.py) : extraits de la base documentaire (Wikivoyage, visas, agence de démonstration),
   cités avec leurs sources ; sous le seuil de pertinence, on dit qu'on ne sait pas.
5. Génération : LLM (avec secours automatique entre fournisseurs) ou, sans LLM, réponse hors-ligne
   construite à partir des mêmes données.
"""
import logging
import re
import time

from .config import CATEGORY_NAMES_FR_V2, INTENT_TO_CAT
from .dialogue import (CHOICE_TEXT, CLARIFY_THRESHOLD, HANDOFF_INTENTS, NON_TRAVEL, REQUIRED, choice_answer,
                       intent_label, needs_choice, DialogueState, missing_slot, question,
                       save_handoff, update_slots)
from .llm import LLMClient, LLMError, friendly_error

log = logging.getLogger("voyagini.chat")

LANG_INSTRUCTION = {
    "fr": "en français", "en": "in English", "ar": "باللغة العربية الفصحى",
    "tn_ar": "بالدارجة التونسية مكتوبة بالحروف العربية",
    "tn_lat": "en dialecte tunisien écrit en lettres latines (arabizi, ex. « 3aslema, nheb n3awnek »)",
}
# Exemples de style pour le dialecte (constaté : sans eux, le LLM mélange arabizi, anglais et arabe standard)
LANG_STYLE = {
    "tn_lat": ("Style attendu (tunisien en lettres latines, chiffres 3, 7, 9, 5 pour ع, ح, ق, خ ; mots techniques en "
               "français comme le font les Tunisiens ; JAMAIS d'anglais ni de lettres arabes) :\n"
               "« Ahla bik ! El météo fi Sousse taw 16 °C, ciel dégagé. »\n"
               "« Ma3andich les prix taw, ama conseiller ynajjem yab3athlek devis. »\n"
               "« 9olli 9addech men wa7ed bech tsafrou ? »"),
    "tn_ar": ("الأسلوب المطلوب (دارجة تونسية بالحروف العربية، بلا إنقليزية):\n"
              "« أهلا بيك! الطقس في سوسة توا 16 درجة والسماء صافية. »\n"
              "« ما عنديش الأسوام توا، أما مستشار ينجم يبعثلك devis. »\n"
              "« قللي قداش من واحد باش تسافروا؟ »"),
}
WIKI_LANG = {"fr": "fr", "en": "en", "ar": "ar", "tn_ar": "ar", "tn_lat": "fr"}

SYSTEM_PROMPT = """Tu es Voyagini, l'assistant conversationnel d'une agence de voyage tunisienne.
Règles :
1. Réponds {lang}, la langue de l'utilisateur.
2. Appuie-toi d'abord sur les « Données temps réel » et les « Extraits documentaires » fournis.
   Les numéros [1], [2] désignent UNIQUEMENT les extraits documentaires : n'en écris aucun s'il n'y a pas
   d'extrait. Une donnée temps réel se cite par le nom de sa source (ex. « selon Wikipedia », « Open-Meteo »).
   Si l'information demandée n'y figure pas, dis clairement que tu ne l'as pas, puis donne au plus un
   conseil général prudent.
3. N'invente JAMAIS de prix, d'horaires, de disponibilités, de taux de change, de météo, de règle de visa, ni de
   coordonnées (téléphone, e-mail, adresse, site web) : pour contacter l'agence, dis qu'un conseiller recontactera.
   Si aucun prix n'est fourni, dis que tu n'as pas accès aux prix en temps réel et propose un conseiller.
4. Les extraits marqués « CONTENU FICTIF DE DÉMONSTRATION » viennent d'une agence de démonstration :
   présente-les comme un exemple de l'agence, sans les présenter comme des offres réelles garanties.
5. Pour les visas, rappelle de vérifier auprès de l'ambassade ou du consulat.
6. Sois chaleureux, naturel, concret et concis (120 mots maximum). Ne répète pas mot pour mot tes réponses
   précédentes. Ne recommence pas par une salutation à chaque message.
7. {question_rule}"""

TEXTS = {
    "greeting": {"fr": ["Bonjour et bienvenue ! Je suis Voyagini 🧳 Où aimeriez-vous partir ?",
                        "Bonjour ! Vol, hôtel, circuit, météo, visa… dites-moi comment je peux vous aider."],
                 "en": ["Hello and welcome! I'm Voyagini 🧳 Where would you like to go?",
                        "Hi! Flights, hotels, tours, weather, visas… how can I help?"],
                 "ar": ["مرحبا بك! أنا Voyagini 🧳 إلى أين تود السفر؟", "أهلا! رحلات، فنادق، طقس، تأشيرات… كيف أساعدك؟"],
                 "tn_ar": ["عسلامة! أنا Voyagini 🧳 وين تحب تسافر؟", "أهلا بيك! طيارة، أوتيل، سيركوي، فيزا… كيفاش نعاونك؟"],
                 "tn_lat": ["3aslema! Ena Voyagini 🧳 Win t7eb tsafer?",
                            "Ahla bik! Vol, hotel, circuit, visa… kifech n3awnek?"]},
    "thanks_goodbye": {"fr": ["Avec plaisir ! Bon voyage et à bientôt 👋", "Merci à vous ! Je reste disponible si besoin."],
                       "en": ["You're welcome! Have a great trip 👋", "Thank you! I'm here if you need anything else."],
                       "ar": ["بكل سرور! رحلة سعيدة 👋", "شكرا لك! أنا في الخدمة متى احتجت."],
                       "tn_ar": ["بالسلامة، سفرة مبروكة 👋", "يعيشك! كان تحتاج حاجة أنا هنا."],
                       "tn_lat": ["Bslema, safra mabrouka 👋", "Ya3ychek! Ken t7tej 7aja ena houni."]},
    "decline": {"fr": "Je suis Voyagini, spécialisé dans le voyage 🧳 Je ne peux pas répondre à cette question, mais je "
                      "peux vous aider pour un vol, un hôtel, un circuit, la météo, le change ou un visa !",
                "en": "I'm Voyagini, a travel assistant 🧳 I can't help with that, but I can help with flights, hotels, "
                      "tours, weather, currency exchange or visas!",
                "ar": "أنا Voyagini، مساعد مختص في السفر 🧳 لا أستطيع الإجابة عن هذا السؤال، لكن يمكنني مساعدتك في "
                      "الطيران أو الفنادق أو الرحلات أو الطقس أو الصرف أو التأشيرات!",
                "tn_ar": "أنا Voyagini، نعاون كان في السفر 🧳 ما نجمش نجاوب على السؤال هذا، أما نجم نعاونك في طيارة، "
                         "أوتيل، سيركوي، الطقس، الصرف ولا الفيزا!",
                "tn_lat": "Ena Voyagini, n3awen ken fel safar 🧳 Ma najjamch njewbek 3al so2al hedha, ama najjem "
                          "n3awnek fi vol, hotel, circuit, météo, change wala visa!"},
    "handoff": {"fr": "Je transmets votre demande à un conseiller de l'agence, qui vous recontactera.",
                "en": "I'm passing your request to an agency advisor, who will get back to you.",
                "ar": "سأحيل طلبك إلى أحد مستشاري الوكالة، وسيتواصل معك.",
                "tn_ar": "باش نبعث طلبك لمستشار في الوكالة، ويرجعلك.",
                "tn_lat": "Bech nab3eth talbek l conseiller fel agence, w yarja3lek."},
    "handoff_demo": {"fr": "(Démonstration : la demande est enregistrée localement ; l'agence réelle doit brancher son "
                           "canal de contact.)",
                     "en": "(Demo: the request is saved locally; the real agency must connect its contact channel.)"},
    "no_price": {"fr": "Je n'ai pas accès aux prix ni aux disponibilités en temps réel : un conseiller vous enverra un "
                       "devis daté.",
                 "en": "I don't have access to real-time prices or availability: an advisor will send you a dated quote.",
                 "ar": "لا أملك وصولا إلى الأسعار أو التوفر في الوقت الحقيقي: سيرسل لك مستشار عرض سعر مؤرخا.",
                 "tn_ar": "ما عنديش الأسوام والبلايص الفارغة في الوقت هذا: مستشار باش يبعثلك devis.",
                 "tn_lat": "Ma3andich les prix w el disponibilité taw: conseiller bech yab3athlek devis."},
    "understood": {"fr": "J'ai bien compris : **{cat}**{slots}.", "en": "Got it: **{cat}**{slots}.",
                   "ar": "فهمت طلبك: **{cat}**{slots}.", "tn_ar": "فهمت طلبك: **{cat}**{slots}.",
                   "tn_lat": "Fhemt talbek : **{cat}**{slots}."},
    "no_doc": {"fr": "Je n'ai pas trouvé cette information dans ma base documentaire.",
               "en": "I couldn't find this information in my knowledge base.",
               "ar": "لم أجد هذه المعلومة في قاعدة المعارف.", "tn_ar": "ما لقيتش المعلومة هذي عندي.",
               "tn_lat": "Ma l9itech el ma3louma hedhi 3andi."},
    "unclear": {"fr": "Je ne suis pas sûr d'avoir compris. Vous pouvez reformuler, ou je peux vous mettre en relation "
                      "avec un conseiller.",
                "en": "I'm not sure I understood. Could you rephrase, or shall I connect you with an advisor?",
                "ar": "لست متأكدا من أنني فهمت. هل يمكنك إعادة الصياغة، أو أحولك إلى مستشار؟",
                "tn_ar": "ما فهمتكش مليح. عاود قولها بطريقة أخرى، ولا نحولك لمستشار؟",
                "tn_lat": "Ma fhemtekch mli7. 3awed 9oulha, wala n7awlek l conseiller?"},
}
OFFLINE_NOTE = ("ℹ️ *Mode hors-ligne : aucune IA générative n'est configurée ; réponse construite à partir des "
                "données et documents trouvés. Ajoutez une clé LLM (Groq est gratuit) pour des réponses rédigées.*")

CATEGORY_NAMES = {"en": {"transport": "transport", "booking": "booking", "accommodation": "accommodation", "packages": "tours",
              "weather": "weather", "currency": "currency exchange", "activities": "activities",
              "destination": "destinations", "documents": "documents & visas", "food": "food",
              "car_rental": "car rental", "travel_planning": "trip planning"},
       "ar": {"transport": "النقل", "booking": "الحجز", "accommodation": "الإقامة", "packages": "الرحلات المنظمة",
              "weather": "الطقس", "currency": "الصرف", "activities": "الأنشطة", "destination": "الوجهات",
              "documents": "الوثائق والتأشيرات", "food": "الأكل", "car_rental": "كراء السيارات",
              "travel_planning": "تخطيط الرحلة"}}




def category_name(cat, lang):
    names = CATEGORY_NAMES.get("ar" if lang in ("ar", "tn_ar") else ("en" if lang == "en" else ""), {})
    return names.get(cat) or CATEGORY_NAMES_FR_V2.get(cat, cat)


# Noms courants (anglais, autres graphies) -> titre du guide Wikivoyage (français)
GUIDE_ALIASES = {k.casefold(): v for k, v in {
    "cairo": "Le Caire", "caire": "Le Caire", "barcelona": "Barcelone", "lisbon": "Lisbonne", "london": "Londres",
    "athens": "Athènes", "athenes": "Athènes", "dubai": "Dubaï", "brussels": "Bruxelles", "geneva": "Genève",
    "geneve": "Genève", "montreal": "Montréal", "marrakesh": "Marrakech", "cappadocia": "Cappadoce",
    "malta": "Malte", "sharm el sheikh": "Charm el-Cheikh", "sharm": "Charm el-Cheikh", "rome": "Rome",
    "roma": "Rome", "praha": "Prague", "jerba": "Djerba", "tunisia": "Tunisie", "tounes": "Tunis",
}.items()}

RAG_INTENTS = {"destination_info", "destination_recommendation", "tourist_activities", "museum_attraction",
               "local_food", "restaurant_search", "visa_requirements", "travel_documents", "booking_conditions",
               "cancellation_modification", "package_tour", "guided_circuit", "itinerary", "ground_transport",
               "airport_transfer", "trip_budget", "car_rental_search", "availability", "flight_booking",
               "hotel_booking", "hotel_search", "hotel_price", "hotel_amenities", "flight_search", "human_agent"}
AGENCY_INTENTS = {"human_agent", "booking_conditions", "cancellation_modification", "package_tour", "guided_circuit",
                  "availability", "flight_booking", "hotel_booking"}
NO_PRICE_INTENTS = {"flight_search", "flight_price", "flight_booking", "hotel_price", "hotel_booking",
                    "availability", "car_rental_price", "package_tour", "guided_circuit", "trip_budget"}
CURRENCIES = {"EUR": r"€|euro|eur\b|يورو|أورو|اورو", "USD": r"\$|dollar|usd\b|دولار", "GBP": r"£|pound|livre|gbp\b|جنيه",
              "TND": r"dinar|dt\b|tnd\b|دينار|د\.ت", "TRY": r"lira|lire|try\b|ليرة", "MAD": r"dirham|mad\b|درهم",
              "CAD": r"canadien|canadian|cad\b", "CHF": r"franc suisse|swiss franc|chf\b", "SAR": r"riyal|ريال|sar\b",
              "AED": r"aed\b|émirati|emirati"}


def detect_currencies(text):
    """Devise de départ = celle collée au montant (« 250 euros », « for 1 200 dollars »), sinon la première citée.
    « Convertis 250 euros en dinars » -> ("EUR", "TND", 250.0)."""
    found = sorted((m.start(), m.end(), code) for code, pat in CURRENCIES.items()
                   for m in [re.search(pat, text, re.IGNORECASE)] if m)
    amount = re.search(r"\d+(?:[  .,]\d{3})*(?:[.,]\d+)?", text)
    value = float(re.sub(r"[  .,](?=\d{3}\b)", "", amount.group()).replace(",", ".")) if amount else None
    if amount and found:
        base = min(found, key=lambda f: min(abs(f[0] - amount.end()), abs(amount.start() - f[1])))[2]
    else:
        base = found[0][2] if found else "EUR"
    target = next((c for _, _, c in found if c != base), "TND" if base != "TND" else "EUR")
    return base, target, value


# ---------------------------------------------------------------- vérification des chiffres
# Un chiffre « sensible » (prix, température, pourcentage, taux) écrit par le LLM doit apparaître dans ce qui
# lui a été fourni (données temps réel, extraits, messages de l'utilisateur, informations mémorisées).
NUM = r"\d{1,3}(?:[ \u00a0\u202f.,]\d{3})+(?!\d)(?:[.,]\d+)?|\d+(?:[.,]\d+)?"  # espaces : normale, insécable, fine
UNIT = (r"€|\$|£|%|°\s?C?|euros?|eur\b|dinars?|dt\b|tnd\b|dollars?|usd\b|livres?|pounds?|lires?|try\b|mad\b|"
        r"دينار|دنانير|يورو|أورو|دولار|درجة|بالمائة")
SENSITIVE = re.compile(rf"(?:(?:€|\$|£)\s?({NUM}))|(?:({NUM})\s?(?:{UNIT}))", re.IGNORECASE)
ANY_NUM = re.compile(NUM)
# Numéro de téléphone (y compris partiellement masqué « +216 71 xxx xxx ») : jamais accepté s'il n'est pas fourni
PHONE = re.compile(r"(?:\+|00)\d{2,3}[\s.\-]?(?:[\dxX]{2,4}[\s.\-]?){2,4}")


def to_float(x):
    x = re.sub(r"[ \u00a0\u202f]", "", x)
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", x):  # 1.500 / 1,500 = mille cinq cents
        x = re.sub(r"[.,]", "", x)
    return float(x.replace(",", "."))


def unsupported_numbers(answer, sources):
    """Chiffres sensibles de la réponse absents des sources (tolérance : arrondi d'une unité ou 1 %)."""
    known = []
    for src in sources:
        for m in ANY_NUM.finditer(src or ""):
            try:
                known.append(to_float(m.group()))
            except ValueError:
                pass
    bad = []
    for m in SENSITIVE.finditer(answer):
        raw = m.group(1) or m.group(2)
        try:
            v = to_float(raw)
        except ValueError:
            continue
        if not any(abs(v - k) <= max(0.6, 0.01 * abs(k)) for k in known):
            bad.append(m.group().strip())
    joined = " ".join(src or "" for src in sources)
    for m in PHONE.finditer(answer):
        if re.sub(r"\D", "", m.group()) not in re.sub(r"\D", "", joined) or "x" in m.group().lower():
            bad.append(m.group().strip(" .-"))
    return bad


def format_live(kind, d):
    if kind == "weather":
        if "forecast" in d:
            items = "; ".join(f"{f['datetime']} : {f['temperature_c']:.0f} °C, {f['description']}" for f in d["forecast"][:5])
            return f"Prévisions ({d.get('source', 'météo')}) pour {d['city']} : {items}"
        return (f"Météo actuelle ({d.get('source', 'météo')}) à {d['city']} : {d['temperature_c']:.0f} °C, "
                f"{d['description']}, humidité {d['humidity']} %")
    if kind == "currency":
        s = f"Taux de référence du {d.get('updated', '')} ({d['source']}) : 1 {d['base']} = {d['rate']} {d['target']}"
        if "converted" in d:
            s += f" ; conversion indicative = {d['converted']} {d['target']}"
        return s + " (les banques et bureaux de change appliquent leur propre taux)"
    if kind == "geo":
        return f"Géographie ({d['source']}) : {d['display_name']}"
    if kind == "wiki":
        return f"Résumé {d['source']} — {d['title']} : {d['extract'][:600]} ({d['url']})"
    if kind == "flight":
        dep, arr = d["departure"], d["arrival"]
        return (f"Statut du vol {d['flight']} ({d.get('airline') or ''}, source {d['source']}) : {d['status']} ; "
                f"départ {dep.get('airport')} prévu {dep.get('scheduled')}, estimé {dep.get('estimated')}, "
                f"retard {dep.get('delay') or 0} min ; arrivée {arr.get('airport')} prévue {arr.get('scheduled')}, "
                f"estimée {arr.get('estimated')}")
    return ""


class Voyagini:
    def __init__(self, pipeline, llm=None, hotels=None, fallbacks=(), retriever=None, max_history_turns=6):
        self.pipeline = pipeline
        self.llm = llm or LLMClient("none")
        self.fallbacks = [f for f in fallbacks if f.is_configured]
        self.hotels = hotels  # DataFrame OpenStreetMap (src/hotels.py) ou None
        self.retriever = retriever  # src/rag.Retriever ou None (RAG désactivé)
        self.max_history_turns = max_history_turns

    # ------------------------------------------------------------ dialogue
    def resolve_intent(self, analysis, state):
        """Reprise de l'intention précédente quand le message continue la même demande :
        - réponse à une question du bot (« nous sommes 2 adultes », « en août ») : le message apporte
          surtout des informations de voyage (entités) et n'est pas une nouvelle demande claire ;
        - message court et peu sûr (« et demain ? », « w ghodwa ? »)."""
        chosen = choice_answer(analysis["query"], state)
        state.pending_choice = []
        if chosen:  # réponse « 1 » / « 2 » à une demande de précision
            analysis["intent_source"] = "choix de l'utilisateur"
            return chosen
        it, ents = analysis["intent"], analysis["entities"]
        words = len(analysis["query"].split())
        ongoing = state.last_intent and state.last_intent not in NON_TRAVEL
        covered = sum(e["end"] - e["start"] for e in ents) / max(1, len(analysis["query"]))
        slot_answer = bool(ents) and words <= 7 and covered >= 0.25 and (
            it["intent"] in {"greeting", "thanks_goodbye", "out_of_scope", state.last_intent}
            or it["confidence"] < 0.6)
        short_unsure = words <= 4 and it["confidence"] < 0.55 and it["intent"] not in (
            "greeting", "thanks_goodbye", "human_agent")
        if ongoing and (slot_answer or short_unsure):
            analysis["intent_source"] = "contexte"
            return state.last_intent
        analysis["intent_source"] = "modèle"
        return it["intent"]

    # ------------------------------------------------------------ données réelles
    def live_facts(self, intent, analysis, state, lang):
        facts, notes = [], []
        router = self.pipeline.router
        dest = state.slots.get("destination")
        text = analysis["query"]
        try:
            if intent.startswith("weather") and dest:
                r = router.weather.call(city=router.canonical(dest),
                                        mode="current" if intent == "weather_current" else "forecast")
                (facts if r.status == "ok" else notes).append(format_live("weather", r.data) if r.status == "ok" else r.message)
            elif intent in ("currency_conversion", "exchange_rate"):
                base, target, amount = detect_currencies(text)
                r = router.currency.call(base=base, target=target,
                                         amount=amount if intent == "currency_conversion" else None)
                (facts if r.status == "ok" else notes).append(format_live("currency", r.data) if r.status == "ok" else r.message)
            elif intent == "flight_status":
                from .integrations.travel_offers import find_flight_number
                r = router.flight_status.call(flight=find_flight_number(text))
                if r.status == "ok":
                    facts.append(format_live("flight", r.data))
                else:
                    notes.append(r.message)
            if (INTENT_TO_CAT.get(intent) == "accommodation" or intent == "hotel_booking") and dest:
                h = self.hotel_list(dest)
                if h:
                    facts.append(h)
            if intent in ("destination_recommendation", "trip_budget", "package_tour", "itinerary"):
                # climat du mois et niveau de prix comparé (faits mesurés, jamais un prix de voyage)
                from .destination_facts import country_from_text, facts_text, month_from_text
                month = month_from_text(state.slots.get("date", "")) or month_from_text(text)
                country = country_from_text(dest) if dest else None
                if month and (not dest or country):  # destination précise déjà choisie : pas de comparatif
                    f = facts_text(month, country, with_budget=bool(state.slots.get("budget")))
                    if f:
                        facts.append(f)
            if intent in ("destination_info", "destination_recommendation") and dest:
                g = router.geo.call(query=router.canonical(dest), lang=WIKI_LANG.get(lang, "fr"))
                if g.status == "ok":
                    facts.append(format_live("geo", g.data))
                w = router.wiki.call(title=dest, lang=WIKI_LANG.get(lang, "fr"))
                if w.status == "ok":
                    facts.append(format_live("wiki", w.data))
        except Exception as e:  # une API en panne ne doit jamais casser la conversation
            log.warning("données réelles : %s", e)
            notes.append(f"{type(e).__name__}: {e}")
        return facts, notes

    def hotel_list(self, place):
        from .destinations import city_from_text
        from .hotels import in_city
        city = city_from_text(place)
        if self.hotels is None or self.hotels.empty or not city:
            return None
        sub = in_city(self.hotels, city, limit=8)
        if not len(sub):
            return None
        names = "; ".join(f"{r['name']}" + (f" ({int(r['stars'])}★)" if r["stars"] == r["stars"] and r["stars"] else "")
                          for _, r in sub.iterrows())
        return f"Hôtels à {city} d'après OpenStreetMap (sans prix ni disponibilités) : {names}"

    # ------------------------------------------------------------ RAG
    def retrieve(self, intent, analysis, state):
        if self.retriever is None or intent not in RAG_INTENTS:
            return []
        q = analysis["query"]
        if analysis.get("language", {}).get("label") == "tn_ar":
            from .rag import normalize_tunisian
            q = normalize_tunisian(q)  # l'encodeur comprend mal le dialecte : mots tunisiens -> arabe standard
        dest = state.slots.get("destination")
        latin = self.pipeline.router.canonical(dest) if dest else None
        if dest and latin.casefold() not in q.casefold():
            q = f"{q} ({latin})"  # nom latin : relie « الحمامات » au guide « Hammamet »
        if intent == "visa_requirements" and dest:
            q = f"Visa requirement for Tunisian citizens travelling to {self.pipeline.router.canonical(dest)}. {q}"
        types = {"visa"} if intent == "visa_requirements" else (
            {"agence"} if intent in AGENCY_INTENTS else None)  # documents réels de l'agence d'abord
        title = self.guide_title(dest) if dest and intent not in AGENCY_INTENTS | {"visa_requirements"} else None
        if dest and title is None and intent not in AGENCY_INTENTS | {"visa_requirements", "travel_documents"}:
            return []  # aucun guide pour cette destination : on ne cite pas une autre ville, on dit qu'on ne sait pas
        hits = self.retriever.search(q, k=3, types=types, title=title)
        if not hits and types == {"agence"}:  # pas de document réel pertinent : exemple de démonstration
            hits = self.retriever.search(q, k=3, types={"agence_demo"})
        if not hits and types:
            hits = self.retriever.search(q, k=3, title=title)
        return hits

    def guide_title(self, dest):
        """« جربة », « Jerba », « Cairo », « Caire » -> titre du guide Wikivoyage correspondant (ou None)."""
        from .destinations import city_from_text
        from .text_utils import normalize_token
        names = {normalize_token(t): t for t in self.retriever.titles()}
        cands = [dest, self.pipeline.router.canonical(dest), city_from_text(dest) or "",
                 GUIDE_ALIASES.get(normalize_token(dest), "")]
        for cand in cands:
            if cand and normalize_token(cand) in names:
                return names[normalize_token(cand)]
        n = normalize_token(dest)
        if len(n) >= 4:  # correspondance partielle : « Caire » -> « Le Caire », « Bou Said » -> « Sidi Bou Saïd »
            hits = [t for k, t in names.items() if n in k or (len(k) >= 4 and k in n)]
            if len(hits) == 1:
                return hits[0]
        return None

    # ------------------------------------------------------------ prompt
    def build_messages(self, text, analysis, intent, state, facts, hits, ask, history):
        from .rag import context_block
        lang = analysis["language"]["label"]
        ctx = [f"Langue : {lang}", f"Intention : {intent} ({analysis['intent_source']}, confiance "
                                   f"{analysis['intent']['confidence']:.2f})",
               "Informations du voyage mémorisées : " + (state.summary() or "aucune")]
        if state.profile_note:
            ctx.append("Profil du client (visites précédentes ; à utiliser pour personnaliser, sans l'imposer) : "
                       + state.profile_note)
        if intent in NO_PRICE_INTENTS:
            ctx.append("Prix et disponibilités : AUCUNE donnée fournisseur disponible.")
        ctx.append("Données temps réel : " + (" | ".join(facts) if facts else "aucune (ne pas inventer de chiffres)"))
        rule = (f"Termine par cette question, reformulée naturellement dans la langue de l'utilisateur : « {ask} »"
                if ask else "Ne pose pas de question si rien d'indispensable ne manque.")
        system = SYSTEM_PROMPT.format(lang=LANG_INSTRUCTION.get(lang, "dans la langue de l'utilisateur"),
                                      question_rule=rule)
        if lang in LANG_STYLE:
            system += "\n\n" + LANG_STYLE[lang]
        system += "\n\nAnalyse du dernier message :\n- " + "\n- ".join(ctx)
        system += "\n\nExtraits documentaires :\n" + (context_block(hits) if hits else "aucun extrait pertinent")
        msgs = [{"role": "system", "content": system}]
        msgs += [{"role": m["role"], "content": m["content"]} for m in list(history)[-2 * self.max_history_turns:]]
        msgs.append({"role": "user", "content": text})
        return msgs

    def generate(self, messages, out):
        """Appel au LLM principal puis aux secours ; renvoie (texte ou None, erreurs)."""
        errors = []
        for i, client in enumerate([self.llm] + self.fallbacks):
            try:
                body = client.chat(messages)
                out["mode"] = client.label if i == 0 else f"{client.label} (secours)"
                return body, errors
            except LLMError as e:
                errors.append(f"{client.label} : {e}")
        return None, errors

    # ------------------------------------------------------------ hors-ligne
    def offline_answer(self, intent, lang, state, facts, hits, ask):
        T = {k: (v.get(lang) or v.get("fr")) if isinstance(v, dict) else v for k, v in TEXTS.items()}
        cat = category_name(INTENT_TO_CAT.get(intent, ""), lang)
        slots = state.summary(lang, REQUIRED.get(intent))
        parts = [T["understood"].format(cat=cat, slots=f" ({slots})" if slots else "")]
        parts += facts
        if hits:
            h = hits[0]
            demo = " — exemple d'agence de démonstration (fictif)" if h.get("type") == "agence_demo" else ""
            parts.append(f"> {h['text'][:450].strip()}…\n\n*Source : {h['title']} / {h['section']}{demo}*")
        elif intent in RAG_INTENTS and self.retriever is not None:
            parts.append(T["no_doc"])
        if intent in NO_PRICE_INTENTS:
            parts.append(T["no_price"])
        if ask:
            parts.append(ask)
        return "\n\n".join(parts)

    # ------------------------------------------------------------ point d'entrée
    def prepare(self, text, history=(), state=None):
        """Étape 1 : analyse, dialogue, données réelles, extraits. Renvoie un contexte ; ctx["messages"] est
        présent seulement si le LLM doit rédiger la réponse (sinon la réponse est déjà décidée)."""
        ctx = {"t0": time.perf_counter(), "text": text, "history": list(history),
               "state": state if state is not None else DialogueState()}
        state = ctx["state"]
        analysis = self.pipeline.analyze(text)
        out = ctx["out"] = {"analysis": analysis, "state": state, "live": None, "sources": [], "error": None,
                            "handoff": None, "question": None}
        if "language" not in analysis:
            out.update(text="…", mode="erreur", error=analysis.get("error"))
            ctx["done"] = True
            return ctx
        lang = ctx["lang"] = analysis["language"]["label"]
        intent = ctx["intent"] = self.resolve_intent(analysis, state)
        analysis["resolved_intent"] = intent
        state.turns += 1
        update_slots(state, text, analysis["entities"], intent)
        clarify = (analysis["intent_source"] == "modèle" and analysis["intent"]["confidence"] < CLARIFY_THRESHOLD
                   and intent not in ("greeting", "thanks_goodbye", "human_agent")
                   and needs_choice(analysis["intent"]["top3"]))
        if (analysis.get("travel", {}).get("atypical") and analysis["intent_source"] == "modèle"
                and intent not in ("greeting", "thanks_goodbye", "human_agent")):
            # Isolation Forest activé et en désaccord avec le classifieur : on demande au lieu de deviner
            clarify = True
            analysis["intent"]["top3"] = [(intent, analysis["intent"]["confidence"]), ("out_of_scope", 0.0)]
        if intent not in NON_TRAVEL and not clarify:
            state.last_intent = intent
        texts = TEXTS
        ctx["done"] = True
        # 1. réponses directes, sans LLM ni API
        if intent in ("greeting", "thanks_goodbye"):
            v = texts[intent].get(lang, texts[intent]["fr"])
            state.variant += 1
            out.update(text=v[state.variant % len(v)], mode="réponse directe")
        elif clarify:
            # modèle peu sûr : on propose ses 2 meilleures hypothèses au lieu de deviner (seuil choisi sur la validation)
            a, b = analysis["intent"]["top3"][0][0], analysis["intent"]["top3"][1][0]
            state.pending_choice = [a, b]
            out.update(text=CHOICE_TEXT.get(lang, CHOICE_TEXT["fr"]).format(a=intent_label(a, lang), b=intent_label(b, lang)),
                       mode="demande de précision (modèle peu sûr)", question="choix")
        elif intent == "out_of_scope":
            out.update(text=texts["decline"].get(lang, texts["decline"]["fr"]), mode="hors sujet : réponse générique")
        else:
            ctx["done"] = False
            low = ctx["low"] = analysis["intent"]["confidence"] < 0.35
            state.misunderstood = state.misunderstood + 1 if low else 0
            ask = None
            slot = missing_slot(state, intent)
            if slot:
                ask = question(slot, lang, state)
                state.asked.add(slot)
            ctx["ask"] = ask
            ctx["handoff"] = intent == "human_agent" or (intent in HANDOFF_INTENTS and not slot) or state.misunderstood >= 2
            facts, ctx["notes"] = self.live_facts(intent, analysis, state, lang)
            hits = self.retrieve(intent, analysis, state)
            ctx["facts"], ctx["hits"] = facts, hits
            out["live"], out["sources"] = " | ".join(facts) or None, hits
            if intent == "human_agent":
                ctx["body"], out["mode"] = texts["handoff"].get(lang, texts["handoff"]["fr"]), "transfert conseiller"
                if hits:  # en attendant le conseiller : ce que disent les documents de l'agence
                    h = hits[0]
                    demo = " — exemple d'agence de démonstration (fictif)" if h.get("type") == "agence_demo" else ""
                    ctx["body"] += f"\n\n> {h['text'][:400].strip()}…\n\n*{h['title']}{demo}*"
            elif state.misunderstood >= 2 and low:
                ctx["body"], out["mode"] = texts["unclear"].get(lang, texts["unclear"]["fr"]), \
                    "incompris : proposition de conseiller"
            elif self.llm.is_configured:
                ctx["messages"] = self.build_messages(text, analysis, intent, state, facts, hits, ask, ctx["history"])
            else:
                ctx["body"] = self.offline_answer(intent, lang, state, facts, hits, ask) + "\n\n" + OFFLINE_NOTE
                out["mode"] = "hors-ligne"
        return ctx

    def stream(self, ctx):
        """Étape 2 (variante en flux) : morceaux de texte du premier LLM qui répond. Le texte complet et les
        erreurs sont gardés dans ctx pour finalize()."""
        ctx["stream_errors"], ctx["stream_body"] = [], None
        for i, client in enumerate([self.llm] + self.fallbacks):
            parts = []
            try:
                for piece in client.chat_stream(ctx["messages"]):
                    parts.append(piece)
                    yield piece
                ctx["stream_body"] = "".join(parts)
                ctx["out"]["mode"] = client.label if i == 0 else f"{client.label} (secours)"
                return
            except LLMError as e:
                ctx["stream_errors"].append(f"{client.label} : {e}")
                if parts:  # coupure au milieu d'une réponse : on ne mélange pas deux réponses
                    return

    def finalize(self, ctx, body=None, errors=()):
        """Étape 3 : vérification des chiffres (réécriture si besoin), sources, transfert, journal."""
        out, state, text = ctx["out"], ctx["state"], ctx["text"]
        if not ctx["done"]:
            lang, intent, ask = ctx["lang"], ctx["intent"], ctx["ask"]
            facts, hits, texts = ctx["facts"], ctx["hits"], TEXTS
            errors = list(errors)
            if "messages" in ctx:
                sources = facts + [h["text"] for h in hits] + [text, state.summary()] + \
                    [m["content"] for m in ctx["history"] if m["role"] == "user"]
                bad = unsupported_numbers(body, sources) if body else []
                if bad:  # chiffre sans source : on demande une réécriture, une seule fois
                    log.warning("chiffres non sourcés dans la réponse du LLM : %s", bad)
                    messages = ctx["messages"] + [{"role": "assistant", "content": body}, {"role": "user", "content": (
                        "Ta réponse contient des chiffres absents des données fournies : " + ", ".join(bad)
                        + ". Réécris-la sans aucun de ces chiffres, sans en inventer d'autres, dans la même langue.")}]
                    body, more = self.generate(messages, out)
                    errors += more
                    bad = unsupported_numbers(body, sources) if body else []
                    out["numbers_rewritten"] = True
                if body is None or bad:
                    out["unsupported_numbers"] = bad
                    body = self.offline_answer(intent, lang, state, facts, hits, ask)
                    out["mode"] = "hors-ligne (erreur LLM)" if not bad else "hors-ligne (chiffres non sourcés)"
                out["error_detail"] = " | ".join(errors) or None  # texte brut : journal seulement
                if errors:
                    log.warning("LLM indisponible : %s", out["error_detail"][:800])
                out["error"] = " | ".join(f"{e.split(' : ', 1)[0]} : {friendly_error(e)}" for e in errors) or None
            else:
                body = ctx["body"]
            from .rag import sources_line
            if hits:
                body += "\n\n" + sources_line(hits)
            if ctx["handoff"]:
                out["handoff"] = save_handoff(state, lang, text)
                if intent != "human_agent":
                    body += "\n\n" + texts["handoff"].get(lang, texts["handoff"]["fr"])
                if state.summary(lang):
                    body += f"\n\n📋 {state.summary(lang)}"  # transfert : résumé complet pour le conseiller
                body += "\n\n" + texts["handoff_demo"].get(lang, texts["handoff_demo"]["fr"])
            if ctx.get("notes"):
                log.info("API : %s", " | ".join(ctx["notes"]))
            out["text"], out["question"] = body, ask
        out["latency_ms"] = (time.perf_counter() - ctx["t0"]) * 1000
        log.info("lang=%s intent=%s (%s) mode=%s %.0f ms", ctx.get("lang"), ctx.get("intent"),
                 out["analysis"].get("intent_source"), out.get("mode"), out["latency_ms"])
        return out

    def respond(self, text, history=(), state=None):
        """Réponse complète, sans flux : préparer -> générer -> finaliser."""
        ctx = self.prepare(text, history, state)
        if ctx.get("messages"):
            body, errors = self.generate(ctx["messages"], ctx["out"])
            return self.finalize(ctx, body, errors)
        return self.finalize(ctx)
