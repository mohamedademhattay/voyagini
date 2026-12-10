"""MODULE 7 — Voyagini : génération de réponses (IA générative).

Pour chaque message de l'utilisateur :
1. Analyse NLP complète (pipeline : langue, filtre, catégorie, entités).
2. Données réelles : si la requête concerne la météo ou le change, on appelle l'API (module 5) :
   météo OpenWeatherMap (avec clé) ou Open-Meteo (sans clé) ; change ExchangeRate-API (avec ou sans clé).
3. Génération :
   - requête hors voyage (verdict du filtre) : refus poli prédéfini, dans la langue de l'utilisateur,
     SANS appeler le LLM (cahier des charges : « si la requête est hors voyage : réponse générique ») ;
   - avec un LLM configuré : prompt = consignes (system) + analyse NLP + données réelles
     + historique récent de la conversation -> réponse rédigée dans la langue de l'utilisateur ;
   - sans LLM (ou si l'appel échoue) : réponse « hors-ligne » à partir de modèles prédéfinis,
     clairement signalée comme telle.

Garde-fous : le LLM a l'interdiction d'inventer prix, horaires, disponibilités, taux ou météo ;
il ne doit utiliser que les données réelles fournies. Les sujets hors voyage sont déclinés.
"""
import time

from .config import CATEGORY_NAMES_FR
from .llm import LLMClient, LLMError

# Catégories pour lesquelles la mémoire de conversation ne reprend pas de lieu
NO_LOCATION_CATEGORIES = {"currency"}

LANG_INSTRUCTION = {
    "fr": "en français",
    "en": "in English",
    "ar": "باللغة العربية الفصحى",
    "tn_ar": "بالدارجة التونسية مكتوبة بالحروف العربية",
    "tn_lat": "en dialecte tunisien écrit en lettres latines (arabizi, ex. « 3aslema, nheb n3awnek »)",
}

SYSTEM_PROMPT = """Tu es Voyagini, l'assistant conversationnel d'une agence de voyage tunisienne.
Règles :
1. Réponds {lang}, la langue de l'utilisateur.
2. Tu ne traites que le voyage : transport, hébergement, météo, change, activités touristiques,
   destinations, documents et visas, restaurants et gastronomie, location de voitures, planification.
   Si la demande est hors voyage, décline poliment en une ou deux phrases et propose ton aide pour un voyage.
3. N'invente JAMAIS de prix, d'horaires, de disponibilités, de taux de change ni de météo.
   Utilise uniquement les « Données temps réel » fournies. Sans données, donne des conseils généraux
   et indique où vérifier (site de la compagnie, de l'hôtel, de l'ambassade...).
4. Sois chaleureux, concret et concis (150 mots maximum). Utilise des listes courtes si c'est utile.
5. S'il manque une information importante (dates, budget, nombre de voyageurs), pose UNE question.
"""

CAT_NAMES = {
    "en": {"transport": "transport", "accommodation": "accommodation", "weather": "weather",
           "currency": "currency exchange", "activities": "tourist activities", "destination": "destinations",
           "documents": "documents & visas", "food": "restaurants & food", "car_rental": "car rental",
           "travel_planning": "trip planning"},
    "ar": {"transport": "النقل", "accommodation": "الإقامة", "weather": "الطقس", "currency": "صرف العملات",
           "activities": "الأنشطة السياحية", "destination": "الوجهات", "documents": "الوثائق والتأشيرات",
           "food": "المطاعم والأكل", "car_rental": "كراء السيارات", "travel_planning": "تخطيط الرحلة"},
}

OFFLINE = {
    "fr": {"decline": "Je suis Voyagini, spécialisé dans le voyage 🧳 Je ne peux pas répondre à cette question, "
                      "mais je peux vous aider pour un vol, un hôtel, la météo, le change ou une destination !",
           "understood": "J'ai bien compris votre demande : **{cat}**{loc}{date}.",
           "loc": " pour **{x}**", "date": " ({x})",
           "next": "Pouvez-vous préciser vos dates, votre budget et le nombre de voyageurs ?"},
    "en": {"decline": "I'm Voyagini, a travel assistant 🧳 I can't help with that, but I can help with flights, "
                      "hotels, weather, currency exchange or destinations!",
           "understood": "Got it — your request is about **{cat}**{loc}{date}.",
           "loc": " for **{x}**", "date": " ({x})",
           "next": "Could you tell me your dates, budget and number of travellers?"},
    "ar": {"decline": "أنا Voyagini، مساعد مختص في السفر 🧳 لا أستطيع الإجابة عن هذا السؤال، لكن يمكنني مساعدتك في "
                      "الطيران أو الفنادق أو الطقس أو صرف العملات أو الوجهات!",
           "understood": "فهمت طلبك: **{cat}**{loc}{date}.", "loc": " إلى **{x}**", "date": " ({x})",
           "next": "هل يمكنك تحديد التواريخ والميزانية وعدد المسافرين؟"},
    "tn_ar": {"decline": "أنا Voyagini، نعاون كان في السفر 🧳 ما نجمش نجاوب على السؤال هذا، أما نجم نعاونك في طيارة، "
                         "أوتيل، الطقس، الصرف ولا وجهة!",
              "understood": "فهمت طلبك: **{cat}**{loc}{date}.", "loc": " لـ **{x}**", "date": " ({x})",
              "next": "قللي التواريخ، الميزانية وقداش من واحد باش تسافروا؟"},
    "tn_lat": {"decline": "Ena Voyagini, n3awen ken fel safar 🧳 Ma najjamch njewbek 3al so2al hedha, ama najjem "
                          "n3awnek fi vol, hotel, météo, change wala destination!",
               "understood": "Fhemt talbek : **{cat}**{loc}{date}.", "loc": " l **{x}**", "date": " ({x})",
               "next": "9olli el dates, el budget w 9addech men wa7ed bech tsafrou?"},
}
OFFLINE_NOTE = ("ℹ️ *Mode hors-ligne : aucune IA générative n'est configurée, cette réponse vient d'un modèle "
                "prédéfini. Ajoutez une clé LLM (Groq est gratuit) dans la barre latérale.*")


def format_live_data(category, result):
    """Transforme la réponse d'une API (ConnectorResult) en texte court et factuel."""
    d = result.data
    if category == "weather":
        if "forecast" in d:
            items = "; ".join(f"{f['datetime']} : {f['temperature_c']:.0f} °C, {f['description']}" for f in d["forecast"][:8])
            return f"Prévisions ({d.get('source', 'météo')}) pour {d['city']} : {items}"
        return (f"Météo actuelle ({d.get('source', 'météo')}) à {d['city']} : {d['temperature_c']:.0f} °C, "
                f"{d['description']}, humidité {d['humidity']} %")
    if category == "currency":
        s = f"Taux ExchangeRate-API : 1 {d['base']} = {d['rate']} {d['target']}"
        return s + (f" ; conversion = {d['converted']} {d['target']}" if "converted" in d else "")
    return ""


class Voyagini:
    def __init__(self, pipeline, llm=None, max_history_turns=6, hotels=None, fallbacks=()):
        self.pipeline = pipeline
        self.hotels = hotels  # DataFrame OpenStreetMap (src/hotels.py) ou None
        self.llm = llm or LLMClient("none")
        # LLM de secours (ex. Groq si Gemini est surchargé), essayés dans l'ordre si le principal échoue
        self.fallbacks = [f for f in fallbacks if f.is_configured]
        self.max_history_turns = max_history_turns

    # ------------------------------------------------------------ données réelles (module 5)
    def live_data(self, analysis):
        if analysis.get("status") != "voyage":
            return None, None
        plan, cat = analysis["routing"], analysis["classification"]["category"]
        if cat == "accommodation":
            return self.hotel_data(analysis), None
        if cat not in ("weather", "currency") or not plan.get("connector"):
            return None, None
        if cat == "weather" and not plan["params"].get("city"):
            return None, None
        res = self.pipeline.router.execute(plan)
        if res is None or res.status != "ok":
            return None, (res.message if res is not None else None)
        return format_live_data(cat, res), None

    # ------------------------------------------------------------ mémoire de conversation
    def complete_from_history(self, analysis, history):
        """« Et un hôtel là-bas ? » : si une demande de voyage ne cite aucun lieu, on reprend le dernier
        lieu cité dans les messages précédents de l'utilisateur. Le lieu repris est rangé à part
        (analysis["context_entities"]) car il n'a pas de position dans la phrase actuelle ;
        le routage des API est recalculé avec lui (météo, hôtels)."""
        analysis["context_entities"] = []
        if analysis.get("status") != "voyage" or any(e["label"] == "LOC" for e in analysis["entities"]):
            return analysis
        if analysis["classification"]["category"] in NO_LOCATION_CATEGORIES:
            return analysis  # un taux de change ne dépend pas d'une ville : rien à reprendre
        for m in reversed(list(history)):
            if m["role"] != "user":
                continue
            locs = [e for e in self.pipeline.ner.predict(m["content"]) if e["label"] == "LOC"]
            if locs:
                ctx = {"text": locs[-1]["text"], "label": "LOC", "source": "conversation"}
                analysis["context_entities"] = [ctx]
                c = analysis["classification"]
                analysis["routing"] = self.pipeline.router.plan(c["category"], c["subcategory"],
                                                                analysis["entities"] + [ctx], analysis["query"])
                break
        return analysis

    def hotel_data(self, analysis):
        """Liste d'hôtels réels (OpenStreetMap) dans la ville demandée, si les données sont chargées."""
        from .destinations import city_from_text
        from .hotels import in_city
        if self.hotels is None or self.hotels.empty:
            return None
        for e in analysis["entities"] + analysis.get("context_entities", []):
            city = city_from_text(e["text"]) if e["label"] == "LOC" else None
            if city:
                sub = in_city(self.hotels, city, limit=8)
                if len(sub):
                    names = "; ".join(f"{r['name']}" + (f" ({int(r['stars'])}★)" if r["stars"] == r["stars"] and r["stars"] else "")
                                      for _, r in sub.iterrows())
                    return f"Hôtels à {city} d'après OpenStreetMap (sans prix ni disponibilités) : {names}"
        return None

    # ------------------------------------------------------------ prompt
    def build_messages(self, text, analysis, live, history):
        lang = analysis["language"]["label"]
        ctx = [f"Langue détectée : {lang}"]
        t = analysis["travel"]
        ctx.append(f"Filtre voyage : {'voyage' if t['is_travel'] else 'hors voyage'} "
                   f"(probabilité voyage {t['score']:.2f}, seuil {t['threshold']}) — indice imparfait, à confirmer avec ton jugement.")
        if "classification" in analysis:
            c = analysis["classification"]
            ctx.append(f"Catégorie : {c['category']} / {c['subcategory']}")
            ents = ", ".join(f"{e['text']} ({e['label']})" for e in analysis["entities"]) or "aucune"
            ctx.append(f"Entités : {ents}")
            if analysis.get("context_entities"):
                ctx.append("Lieu repris des messages précédents (non cité dans ce message) : "
                           + ", ".join(e["text"] for e in analysis["context_entities"]))
        ctx.append("Données temps réel : " + (live or "aucune (ne pas inventer de chiffres)"))
        msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(lang=LANG_INSTRUCTION.get(lang, "dans la langue de l'utilisateur"))
                 + "\nAnalyse NLP du dernier message :\n- " + "\n- ".join(ctx)}]
        for m in history[-2 * self.max_history_turns:]:
            msgs.append({"role": m["role"], "content": m["content"]})
        msgs.append({"role": "user", "content": text})
        return msgs

    # ------------------------------------------------------------ repli hors-ligne
    @staticmethod
    def offline_answer(analysis, live):
        lang = analysis["language"]["label"]
        T = OFFLINE.get(lang, OFFLINE["fr"])
        if analysis.get("status") != "voyage":
            return T["decline"]
        c = analysis["classification"]["category"]
        names = CAT_NAMES.get("ar" if lang in ("ar", "tn_ar") else ("en" if lang == "en" else ""), None)
        cat = names[c] if names else CATEGORY_NAMES_FR[c]
        locs = [e["text"] for e in analysis["entities"] + analysis.get("context_entities", []) if e["label"] == "LOC"]
        dates = [e["text"] for e in analysis["entities"] if e["label"] == "DATE"]
        parts = [T["understood"].format(cat=cat, loc=T["loc"].format(x=", ".join(locs)) if locs else "",
                                        date=T["date"].format(x=", ".join(dates)) if dates else "")]
        if live:
            parts.append(live)
        if c in ("transport", "accommodation", "car_rental", "travel_planning", "destination"):
            parts.append(T["next"])
        return "\n\n".join(parts)

    # ------------------------------------------------------------ point d'entrée
    def respond(self, text, history=()):
        t0 = time.perf_counter()
        analysis = self.pipeline.analyze(text)
        if "language" not in analysis:
            return {"text": "…", "analysis": analysis, "mode": "erreur", "live": None, "error": analysis.get("error")}
        self.complete_from_history(analysis, history)
        live, api_note = self.live_data(analysis)
        out = {"analysis": analysis, "live": live, "api_note": api_note, "error": None}
        if analysis.get("status") != "voyage":
            # Cahier des charges : « si la requête est hors voyage : réponse générique ».
            # Le LLM n'est PAS appelé : il ne peut donc pas répondre à une question hors sujet.
            out["text"] = self.offline_answer(analysis, live)
            out["mode"] = "filtre : hors voyage"
        elif self.llm.is_configured:
            messages = self.build_messages(text, analysis, live, list(history))
            errors = []
            for i, client in enumerate([self.llm] + self.fallbacks):
                try:
                    out["text"] = client.chat(messages)
                    out["mode"] = client.label if i == 0 else f"{client.label} (secours)"
                    break
                except LLMError as e:
                    errors.append(f"{client.label} : {e}")
            else:  # tous les LLM ont échoué -> réponse prédéfinie
                out["text"] = self.offline_answer(analysis, live)
                out["mode"] = "hors-ligne (erreur LLM)"
            if errors:
                out["error"] = " | ".join(errors)
        else:
            out["text"] = self.offline_answer(analysis, live) + "\n\n" + OFFLINE_NOTE
            out["mode"] = "hors-ligne"
        out["latency_ms"] = (time.perf_counter() - t0) * 1000
        return out
