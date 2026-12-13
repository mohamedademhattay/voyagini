"""MODULE 6 — Interface Streamlit de Voyagini.

Onglets : 💬 Chat (deux boutons : Analyser / Voyagini répond) · 🗺️ Carte des hôtels (OpenStreetMap)
          · 🌍 Destinations · 🧰 Outils (change, météo, check-list) · 📊 Modèles (benchmark)

Lancement (depuis la racine du projet) :  streamlit run app/streamlit_app.py
Prérequis : dataset + modèles v2  ->  python scripts/build_dataset.py ; python scripts/train_nlu.py ;
            base documentaire du RAG  ->  python scripts/build_kb.py
"""
import csv
from html import escape as escape_html
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import pandas as pd
import streamlit as st

import ui_style as style
from src import config
from src import hotels as H
from src.destinations import CITY_COORDS, DESTINATIONS, city_from_text
from src.integrations.currency import ExchangeRateConnector
from src.integrations.weather import OpenWeatherMapConnector
from src.llm import (PRESETS, LLMClient, LLMError, default_provider, fallback_clients, friendly_error, load_env,
                     model_for)
from src import profiles as P
from src.dialogue import DialogueState, save_quote, validate_quote
from src.hotel_assistant import ask as ask_hotels
from src.logging_setup import setup_logging
from src.pipeline import TravelAgentPipeline
from src.responder import Voyagini

load_env()
setup_logging()
st.set_page_config(page_title="Voyagini — agent de voyage", page_icon="✈️", layout="wide")
st.markdown(style.CSS, unsafe_allow_html=True)

SUGGESTIONS = [
    ("🇹🇷", "Je veux voyager en Turquie en août avec un budget de 1 500 €."),
    ("🌤️", "Kifech el meteo taw fi Sousse?"),
    ("💱", "Convertis 100 euros en dinars tunisiens."),
    ("🐪", "فما سيركوي في الصحراء من دوز؟"),
    ("🛂", "Do Tunisians need a visa for Canada?"),
    ("❌", "Je voudrais annuler ma réservation."),
]
MODES = {"ia": "✨ Voyagini répond", "analyse": "🔎 Analyser"}
MODE_HELP = {"ia": "Voyagini rédige une réponse dans votre langue.",
             "analyse": "Affiche ce que voient les modèles : langue, intention, entités, API prévue."}
WELCOME = ("**Marhba ! Bienvenue ! أهلا وسهلا !** Je suis **Voyagini**, votre agent de voyage.\n\n"
           "Demandez-moi un hôtel, la météo, un taux de change ou une idée de destination, "
           "en français, en anglais, en arabe ou en tounsi. Écrivez votre message tout en bas 👇")
SCROLL_TO_LAST_MESSAGE = """<script>
setTimeout(() => {
  const msgs = window.parent.document.querySelectorAll('[data-testid="stChatMessage"]');
  if (msgs.length) msgs[msgs.length - 1].scrollIntoView({behavior: "smooth", block: "start"});
}, 300);
</script>"""
LABEL_COLORS = {"LOC": "#0B6FA4", "DATE": "#14A3B8", "DURATION": "#7A5AF8", "BUDGET": "#C2410C",
                "TRAVELERS": "#15803D"}
STAR_COLORS = {5: [231, 0, 19], 4: [11, 79, 138], 3: [20, 163, 184]}


# ================================================================== utilitaires
@st.cache_resource
def load_pipeline():
    pipe = TravelAgentPipeline.load()
    try:  # préchauffage : charge le modèle binaire du filtre et initialise le GPU dès le démarrage,
        pipe.analyze("bonjour, un hôtel à Djerba")  # pour que le premier vrai message réponde vite
    except Exception:  # noqa: BLE001  le préchauffage ne doit jamais empêcher l'app de démarrer
        pass
    return pipe


@st.cache_resource
def load_retriever():
    """Base documentaire du RAG ; None si l'index n'a pas encore été construit."""
    from src.rag import INDEX, Retriever
    if not INDEX.exists():
        return None
    r = Retriever()
    try:
        r.search("visa Canada")  # préchauffage de l'encodeur du RAG
    except Exception:  # noqa: BLE001
        pass
    return r


def load_hotels():
    return H.load()


def highlight(text, entities):
    html, last = "", 0
    for e in sorted(entities, key=lambda x: x["start"]):
        c = LABEL_COLORS[e["label"]]
        html += text[last:e["start"]]
        html += (f'<span style="background:{c}1f;border:1px solid {c};border-radius:6px;padding:1px 5px">'
                 f'{text[e["start"]:e["end"]]} <b style="color:{c};font-size:0.72em">{e["label"]}</b></span>')
        last = e["end"]
    return f'<div style="font-size:1.08em;line-height:2.1" dir="auto">{html + text[last:]}</div>'


FEEDBACK_COLUMNS = ["timestamp", "query", "language", "status", "category", "subcategory", "entities",
                    "feedback", "response"]


def read_feedback():
    """Lignes de data/feedback/feedback.csv (liste de dict). Tolère les anciens fichiers sans colonne « response »."""
    path = config.FEEDBACK_DIR / "feedback.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_feedback(result, value, response=""):
    config.FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FEEDBACK_DIR / "feedback.csv"
    rows = read_feedback()
    if path.exists() and (not rows or "response" not in rows[0]):
        # ancien format (8 colonnes) : on réécrit le fichier avec l'en-tête complet avant d'ajouter
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FEEDBACK_COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows({**r, "response": r.get("response") or ""} for r in rows)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(FEEDBACK_COLUMNS)
        it = result.get("intent", {})
        w.writerow([datetime.now().isoformat(timespec="seconds"), result["query"], result["language"]["label"],
                    result["status"], it.get("category", ""), result.get("resolved_intent", it.get("intent", "")),
                    json.dumps([(e["text"], e["label"]) for e in result.get("entities", [])], ensure_ascii=False),
                    value, response])


def map_data(df):
    d = df.copy()
    d["stars"] = pd.to_numeric(d["stars"], errors="coerce").fillna(0).astype(int)
    d["stars_txt"] = d["stars"].map(lambda s: "★" * s if s else "non classé")
    d["color"] = d["stars"].map(lambda s: STAR_COLORS.get(s, [120, 120, 120]))
    coast = d["coast_km"] if "coast_km" in d else pd.Series(float("nan"), index=d.index)
    d["sea_txt"] = coast.map(lambda k: f"🌊 {k:.1f} km de la mer" if k == k else "")
    return d.fillna("")[["name", "lat", "lon", "stars_txt", "city", "color", "sea_txt"]]


def show_map(df, center=(34.2, 9.6), zoom=5.6, with_cities=True, highlight=()):
    """Carte pydeck (incluse avec Streamlit) : hôtels colorés par étoiles + destinations.
    highlight : osm_id des hôtels recommandés par l'assistant IA (anneau doré + nom affiché)."""
    import pydeck as pdk
    layers = []
    if with_cities:
        cities = pd.DataFrame([{"name": d[0], "lat": d[1], "lon": d[2], "stars_txt": d[5], "city": d[3]}
                               for d in DESTINATIONS])
        layers += [pdk.Layer("ScatterplotLayer", data=cities, get_position="[lon, lat]", get_radius=4000,
                             get_fill_color=[242, 234, 221, 160], get_line_color=[11, 79, 138], stroked=True,
                             line_width_min_pixels=2, pickable=True),
                   pdk.Layer("TextLayer", data=cities, get_position="[lon, lat]", get_text="name", get_size=13,
                             get_color=[11, 79, 138], get_pixel_offset=[0, -18])]
    if df is not None and len(df):
        layers.append(pdk.Layer("ScatterplotLayer", data=map_data(df), get_position="[lon, lat]",
                                get_fill_color="color", get_radius=300, radius_min_pixels=4, radius_max_pixels=10,
                                pickable=True, opacity=0.85))
        top = df[df["osm_id"].isin(list(highlight))] if len(highlight) else df.iloc[0:0]
        if len(top):
            top = map_data(top)
            layers += [pdk.Layer("ScatterplotLayer", data=top, get_position="[lon, lat]", get_radius=500,
                                 radius_min_pixels=9, radius_max_pixels=16, filled=False, stroked=True,
                                 get_line_color=[245, 166, 35], line_width_min_pixels=3, pickable=True),
                       pdk.Layer("TextLayer", data=top, get_position="[lon, lat]", get_text="name", get_size=12,
                                 get_color=[120, 72, 0], get_pixel_offset=[0, -20])]
    st.pydeck_chart(pdk.Deck(layers=layers, map_style=None,
                             initial_view_state=pdk.ViewState(latitude=center[0], longitude=center[1], zoom=zoom),
                             tooltip={"html": "<b>{name}</b><br/>{stars_txt}<br/>{city}<br/>{sea_txt}",
                                      "style": {"backgroundColor": "#0B4F8A", "color": "white"}}))


def city_hotels_block(analysis, hotels_df, destination=None):
    """Sous une réponse « hôtel » : mini-carte des hôtels OSM de la ville demandée (ou mémorisée)."""
    intent = analysis.get("resolved_intent", analysis.get("intent", {}).get("intent", ""))
    if not intent.startswith("hotel"):
        return
    places = [e["text"] for e in analysis["entities"] if e["label"] == "LOC"] + ([destination] if destination else [])
    for place in places:
        city = city_from_text(place)
        if city:
            sub = H.in_city(hotels_df, city)
            if len(sub):
                with st.expander(f"🗺️ {len(sub)} hôtels à {city} (OpenStreetMap)", expanded=True):
                    show_map(sub, center=CITY_COORDS[city], zoom=11, with_cities=False)
                    st.caption(" · ".join(sub["name"].head(6)) + " … — © contributeurs OpenStreetMap")
            return


def render_analysis(res):
    c1, c2, c3 = st.columns(3)
    c1.metric("Langue", res["language"]["label"], f'{res["language"]["confidence"]:.0%}', delta_color="off")
    c1.caption(res["language"]["name"])
    it = res["intent"]
    c2.metric("Intention", it["intent"], f'{it["confidence"]:.0%}', delta_color="off")
    c2.caption("Autres hypothèses : " + ", ".join(f"{n} {p:.0%}" for n, p in it["top3"][1:]))
    c3.metric("Catégorie", it["category_name"], "⛔ hors sujet" if res["status"] == "hors_voyage" else None,
              delta_color="off")
    tv = res.get("travel")
    if tv:  # module de filtrage voyage / hors voyage
        line = (f"**Filtre voyage / hors voyage** : {'✅ voyage' if tv['is_travel'] else '⛔ hors voyage'} "
                f"(score voyage {tv['score']:.2f}, décision : {tv['decision']})"
                + (f" · score du modèle seul {tv['score_model']:.2f}" if "score_model" in tv else "")
                + (f" · 🌲 anomalie Isolation Forest {tv['a_if']:.2f}" if "a_if" in tv else ""))
        if "isolation_forest" in tv:
            f = tv["isolation_forest"]
            line += (f" · 🌲 Isolation Forest : score {f['score']:.3f} (seuil {f['threshold']:.3f}) → "
                     + ("⚠️ message atypique" if f["atypical"] else "normal"))
        st.markdown(line)
    st.markdown(highlight(res["query"], res["entities"]), unsafe_allow_html=True)
    if res["entities"]:
        st.dataframe(pd.DataFrame([{"entité": e["text"], "type": e["label"], "début": e["start"], "fin": e["end"],
                                    "source": e["source"]} for e in res["entities"]]),
                     hide_index=True, width="stretch")
    with st.expander("Détails des modèles"):
        st.write(f'Classifieur d\'intentions : {it["model"]}')
        r = res["routing"]
        st.write(f'API prévue : **{r["connector"] or "—"}** · {r["status"]}')
        st.write("Temps (ms) :", {k: round(v, 1) for k, v in res["timings_ms"].items()})


def feedback_buttons(i, msg):
    if msg.get("feedback"):
        st.caption(f"Avis enregistré : {'👍' if msg['feedback'] == 'like' else '👎'}")
        return
    b1, b2, _ = st.columns([1, 1, 8])
    for col, label, value in ((b1, "👍", "like"), (b2, "👎", "dislike")):
        if col.button(label, key=f"fb_{value}_{i}"):
            save_feedback(msg["analysis"], value, msg.get("content", ""))
            msg["feedback"] = value
            st.rerun()


def send(q, mode, messages, pipe, bot):
    """mode = 'analyse' (🔎) ou 'ia' (✨)."""
    st.session_state["scroll_to_end"] = True
    if mode == "analyse":
        messages.append({"role": "user", "content": q, "mode": "analyse"})
        messages.append({"role": "assistant", "type": "analysis", "analysis": pipe.analyze(q)})
        return
    history = [{"role": m["role"], "content": m["content"]} for m in messages
               if (m["role"] == "user" and m.get("mode") == "ia") or m.get("type") == "ai"]
    messages.append({"role": "user", "content": q, "mode": "ia"})
    state = st.session_state.setdefault("dialogue", DialogueState())  # mémoire du voyage pour la conversation
    with st.spinner("Voyagini réfléchit…"):
        ctx = bot.prepare(q, history, state)
    if ctx.get("messages"):
        # réponse du LLM affichée au fil de l'écriture, puis vérifiée (chiffres, sources) par finalize()
        with st.chat_message("user", avatar="🧑"):
            st.markdown(style.USER_MARK + escape_html(q), unsafe_allow_html=True)
        with st.chat_message("assistant", avatar="✈️"):
            st.markdown(style.BOT_MARK, unsafe_allow_html=True)
            st.write_stream(bot.stream(ctx))
        r = bot.finalize(ctx, ctx.get("stream_body"), ctx.get("stream_errors", []))
    else:
        r = bot.finalize(ctx)
    messages.append({"role": "assistant", "type": "ai", "content": r["text"], "analysis": r["analysis"],
                     "mode": r["mode"], "latency_ms": r["latency_ms"], "live": r["live"], "error": r["error"],
                     "sources": [{k: h.get(k) for k in ("title", "section", "url", "type", "score")}
                                 for h in r.get("sources", [])],
                     "slots": dict(state.slots), "handoff": bool(r.get("handoff"))})
    profile = st.session_state.get("profile")
    if profile is not None:  # mémoire durable : historique des demandes + conversation en cours
        P.save(P.record(profile, r["analysis"], state, messages))


def quote_form(i, msg):
    """Après un transfert vers un conseiller : formulaire de demande de devis pré-rempli avec le voyage mémorisé."""
    if msg.get("quote_sent"):
        st.success("📨 Demande de devis enregistrée (démonstration : stockée localement, data/feedback/devis.jsonl).")
        return
    slots = msg.get("slots") or {}
    with st.expander("📝 Demander un devis à un conseiller", expanded=True):
        with st.form(f"quote_{i}"):
            q1, q2 = st.columns(2)
            name = q1.text_input("Nom", key=f"q_name_{i}")
            contact = q2.text_input("E-mail ou téléphone", key=f"q_contact_{i}")
            dest = q1.text_input("Destination", value=slots.get("destination", ""), key=f"q_dest_{i}")
            dates = q2.text_input("Dates", value=slots.get("date", ""), key=f"q_dates_{i}")
            trav = q1.text_input("Voyageurs", value=slots.get("travelers", ""), key=f"q_trav_{i}")
            budget = q2.text_input("Budget", value=slots.get("budget", ""), key=f"q_budget_{i}")
            note = st.text_area("Précisions", key=f"q_note_{i}")
            st.caption("Ne saisissez jamais de numéro de carte bancaire ni de passeport ici.")
            sent = st.form_submit_button("Envoyer la demande")
        if sent:
            form = {"name": name, "contact": contact, "destination": dest, "dates": dates, "travelers": trav,
                    "budget": budget, "note": note}
            errors = validate_quote(form)
            if errors:
                st.error("À compléter : " + ", ".join(errors))
            else:
                save_quote(form, st.session_state.get("dialogue", DialogueState()))
                msg["quote_sent"] = True
                st.rerun()


def available_models(provider, api_key):
    """Modèles proposés par l'API pour cette clé, gardés en mémoire pendant la session.
    Renvoie (liste, message d'erreur) ; liste vide si la clé manque ou si l'appel échoue."""
    client = LLMClient(provider, api_key=api_key)
    if not client.is_configured:
        return [], None
    cache = st.session_state.setdefault("models_cache", {})
    cache_key = (provider, hash(client.api_key))
    if cache_key not in cache:
        try:
            cache[cache_key] = (client.list_models(), None)
        except LLMError as e:
            return [], str(e)  # pas mis en cache : on réessaie au prochain affichage
    return cache[cache_key]


def export_text(messages):
    lines = []
    for m in messages:
        who = "Vous" if m["role"] == "user" else "Voyagini"
        body = m.get("content") or f"[analyse] langue={m['analysis']['language']['label']} statut={m['analysis']['status']}"
        lines.append(f"{who} : {body}")
    return "\n\n".join(lines)


# ================================================================== barre latérale
st.sidebar.markdown("## ✈️ Voyagini")
st.sidebar.caption("Agent de voyage multilingue · GLSI3")
with st.sidebar.expander("🤖 IA générative", expanded=True):
    providers = list(PRESETS)
    provider = st.selectbox("Fournisseur LLM", providers, index=providers.index(default_provider()),
                            format_func=lambda p: PRESETS[p]["label"])
    cfg = PRESETS[provider]
    model = api_key = None
    if provider != "none":
        if cfg["key_env"]:
            api_key = st.text_input(f"Clé API ({cfg['key_env']})", type="password",
                                    help="Gardée seulement pour cette session. Ou mettez-la dans le fichier .env")
        available, models_error = available_models(provider, api_key or None)
        preferred = model_for(provider)
        if available:
            model = st.selectbox("Modèle", available,
                                 index=available.index(preferred) if preferred in available else 0,
                                 help="Liste fournie par l'API pour votre clé.")
        else:
            model = st.text_input("Modèle", value=preferred)
            if models_error:
                st.caption(f"⚠️ Liste des modèles indisponible : {models_error[:120]}")
    backups = fallback_clients(provider, model or None) if provider != "none" else []
    use_backup = bool(backups) and st.toggle(
        "🔁 Secours automatique", value=True,
        help="Si le fournisseur principal échoue (quota, surcharge 503…), Voyagini essaie dans l'ordre : "
             + ", ".join(b.label for b in backups))
llm = LLMClient(provider, model=model or None, api_key=api_key or None)
fallbacks = backups if use_backup else []
st.sidebar.caption("État IA : " + ("✅ " + llm.label if llm.is_configured else "⚪ hors-ligne (réponses prédéfinies)")
                   + "".join(f" · 🔁 secours : {f.label}" for f in fallbacks))
with st.sidebar.expander("🔑 Clés des données (optionnel)"):
    st.caption("Sans clé, toutes les API de données fonctionnent sauf le statut des vols. Clé gardée pour cette "
               "session seulement ; pour la garder, l'écrire dans le fichier .env.")
    av_key = st.text_input("Clé Aviationstack (statut des vols, gratuit : 100 requêtes/mois)", type="password",
                           help="https://aviationstack.com")
    if av_key.strip():
        os.environ["AVIATIONSTACK_API_KEY"] = av_key.strip()
st.sidebar.caption("API : météo " + ("OpenWeatherMap" if os.environ.get("OPENWEATHER_API_KEY") else "Open-Meteo")
                   + " · change " + ("ExchangeRate-API" if os.environ.get("EXCHANGERATE_API_KEY") else "Frankfurter")
                   + " · Nominatim · Wikipedia · OSM · vols "
                   + ("✅ Aviationstack" if os.environ.get("AVIATIONSTACK_API_KEY") else "⚪ (clé Aviationstack absente)"))

FILTER_MODES = {"fusion_if": "Binaire + Isolation Forest (par défaut)",
                "fusion_intent": "Binaire + classifieur d'intentions",
                "binaire_ou_if": "Binaire OU Isolation Forest (plus strict)"}
with st.sidebar.expander("🌲 Filtre voyage / hors voyage"):
    filter_mode = st.selectbox("Décision du filtre", list(FILTER_MODES), format_func=FILTER_MODES.get, key="filter_mode",
                               help="Mesures de chaque mode : reports/v2/filter_if_options.md. Binaire OU Isolation "
                                    "Forest rejette plus de pièges mais refuse ~11 % des vrais voyages du test.")
    use_if = st.toggle("Second avis : Isolation Forest", value=False, key="use_if",
                       help="Activé, un désaccord (filtre : voyage, Isolation Forest : atypique) déclenche une "
                            "demande de précision au lieu d'une réponse.")
try:
    pipe = load_pipeline()
except FileNotFoundError:
    st.error("Modèles introuvables. Lancez d'abord :  python scripts/build_dataset.py  puis  python scripts/train_nlu.py")
    st.stop()
pipe.filter.use_isolation_forest = use_if
pipe.filter.mode = filter_mode
hotels_df, hotels_date = load_hotels()
retriever = load_retriever()
bot = Voyagini(pipe, llm, hotels=hotels_df, fallbacks=fallbacks, retriever=retriever)
st.sidebar.caption("Base documentaire (RAG) : " + (f"✅ {len(retriever.meta)} segments" if retriever
                                                   else "⚪ absente (python scripts/build_kb.py)"))
messages = st.session_state.setdefault("messages", [])

st.sidebar.divider()
langs = [m["analysis"]["language"]["label"] for m in messages if m.get("analysis")]
st.sidebar.markdown(f"**Conversation** : {sum(m['role'] == 'user' for m in messages)} message(s)"
                    + (f" · langues : {', '.join(sorted(set(langs)))}" if langs else ""))
st.sidebar.download_button("💾 Exporter la conversation", export_text(messages) or "(vide)",
                           file_name="conversation_voyagini.txt", width="stretch")
slots = st.session_state.get("dialogue", DialogueState()).summary()
if slots:
    st.sidebar.caption(f"🧳 Voyage mémorisé : {slots}")
if st.sidebar.button("🗑️ Nouvelle conversation", width="stretch"):
    st.session_state["messages"] = []
    st.session_state["dialogue"] = DialogueState(profile_note=st.session_state.get("dialogue", DialogueState()).profile_note)
    st.rerun()

with st.sidebar.expander("👤 Mon profil (mémoire entre les visites)"):
    st.caption("Démonstration locale : un simple pseudo, sans mot de passe. Vos demandes et votre dernière "
               "conversation sont gardées sur cet ordinateur pour personnaliser les réponses.")
    pseudo = st.text_input("Pseudo", key="pseudo", placeholder="ex. amira")
    if pseudo.strip():
        if st.session_state.get("profile", {}).get("pseudo") != pseudo.strip():
            st.session_state["profile"] = P.load(pseudo)
        profile = st.session_state["profile"]
        note = P.summary(profile)
        st.session_state.setdefault("dialogue", DialogueState()).profile_note = note
        st.caption(("🧠 " + note) if note else "Nouveau profil : rien d'enregistré pour l'instant.")
        c1, c2 = st.columns(2)
        if profile.get("messages") and not messages and c1.button("↩️ Reprendre", width="stretch",
                                                                   help="Reprendre la dernière conversation"):
            st.session_state["messages"] = [dict(m, analysis={"language": {"label": "?"}, "status": "?",
                                                              "intent": {}, "entities": []},
                                                 latency_ms=0, mode=m.get("mode", "reprise"), live=None, error=None)
                                            if m["role"] == "assistant" else m for m in profile["messages"]]
            st.session_state["dialogue"] = P.state_from_dict(profile.get("state"))
            st.session_state["dialogue"].profile_note = note
            st.rerun()
        if c2.button("🧹 Effacer mes données", width="stretch"):
            P.delete(pseudo)
            st.session_state.pop("profile", None)
            st.session_state["dialogue"] = DialogueState()
            st.rerun()
    else:
        st.session_state.pop("profile", None)

# ================================================================== en-tête + onglets
# Bannière complète sur l'écran d'accueil, compacte pendant la conversation (plus de place pour le chat).
st.markdown(style.hero(compact=bool(messages)), unsafe_allow_html=True)
def _report(name):
    path = config.REPORTS_DIR / "v2" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def rigor_section():
    """Rigueur de l'évaluation : significativité, stabilité, test aveugle du filtre, ablation, erreurs."""
    st.subheader("🔬 Rigueur de l'évaluation")
    stats, seeds, blind = _report("statistics.json"), _report("seed_stability.json"), _report("filter_blind_eval.json")
    if stats:
        c1, c2 = st.columns(2)
        for col, key, label in ((c1, "challenge_v2", "Challenge écrit à la main"), (c2, "test_gen", "Test indépendant")):
            s = stats[key]
            col.metric(f"{label} : accuracy après", f"{s['apres']['accuracy']:.1%}",
                       f"+{s['ecart_apres_moins_avant']['accuracy']:.1%} vs avant")
            lo, hi = s["apres"]["ic95_accuracy"]
            col.caption(f"IC 95 % [{lo:.1%} ; {hi:.1%}] · McNemar p = {s['mcnemar']['p_value']:.1e} "
                        f"({s['mcnemar']['seul_apres_juste']} phrases où seul le v2 a raison, "
                        f"{s['mcnemar']['seul_avant_juste']} où seul le v1 a raison)")
    if seeds and "resume" in seeds:
        r = seeds["resume"]
        st.markdown(f"**Stabilité sur {len(seeds['runs'])} graines aléatoires** : F1 test "
                    f"{r['test_f1_macro']['moyenne']:.3f} ± {r['test_f1_macro']['ecart_type']:.3f}, challenge "
                    f"{r['challenge_f1_macro']['moyenne']:.3f} ± {r['challenge_f1_macro']['ecart_type']:.3f} "
                    "(écart dû au hasard bien plus petit que le gain).")
    if blind:
        with st.expander("Test aveugle du filtre voyage / hors voyage (créé après les réglages, mesuré une fois)"):
            st.dataframe(pd.DataFrame([{"filtre": k, "voyages acceptés": f"{v['rappel_voyage']:.0%}",
                                        "hors voyage rejetés": f"{v['rappel_hors_voyage']:.0%}",
                                        "exactitude": f"{v['accuracy']:.0%}"} for k, v in blind["filtres"].items()]),
                         hide_index=True, width="stretch")
            st.caption("Limite assumée : le filtre en service refuse trop de voyages d'affaires, d'études ou de santé "
                       "sur ce jeu ; voir docs/RAPPORT_FINAL.md, section 5.3.")
    for name, title in (("filter_ablation.md", "Ablation du filtre"), ("error_analysis.md", "Analyse d'erreurs")):
        path = config.REPORTS_DIR / "v2" / name
        if path.exists():
            with st.expander(title):
                st.markdown(path.read_text(encoding="utf-8"))


tab_chat, tab_map, tab_dest, tab_tools, tab_docs, tab_models, tab_eval, tab_stats = st.tabs(
    ["💬 Chat", "🗺️ Carte des hôtels", "🌍 Destinations", "🧰 Outils", "📚 Documents", "📊 Modèles", "📝 Évaluation",
     "📈 Suivi"])

# ------------------------------------------------------------------ 💬 chat
with tab_chat:
    if not messages:
        with st.chat_message("assistant", avatar="✈️"):
            st.markdown(style.BOT_MARK + WELCOME, unsafe_allow_html=True)
        st.markdown('<div class="sugg-title">Essayez une de ces demandes :</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        for k, (emo, q) in enumerate(SUGGESTIONS):
            if cols[k % 2].button(f"{emo} {q}", key=f"sugg_{q}", width="stretch"):
                send(q, "ia", messages, pipe, bot)
                st.rerun()

    for i, msg in enumerate(messages):
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "✈️"):
            if msg["role"] == "user":
                # Le marqueur invisible permet au CSS d'afficher vos messages à droite, en bleu.
                st.markdown(style.USER_MARK + ("🔎 " if msg.get("mode") == "analyse" else "")
                            + escape_html(msg["content"]), unsafe_allow_html=True)
            elif msg["type"] == "analysis":
                st.markdown(style.BOT_MARK, unsafe_allow_html=True)
                render_analysis(msg["analysis"])
                city_hotels_block(msg["analysis"], hotels_df)
            else:
                st.markdown(style.BOT_MARK, unsafe_allow_html=True)
                st.markdown(msg["content"])
                meta = f"🤖 {msg['mode']} · {msg['latency_ms']:.0f} ms"
                if msg.get("live"):
                    meta += " · données réelles utilisées"
                if msg.get("handoff"):
                    meta += " · 👤 transmis à un conseiller"
                st.caption(meta)
                if msg.get("sources"):
                    with st.expander(f"📚 {len(msg['sources'])} extrait(s) de la base documentaire"):
                        for h in msg["sources"]:
                            demo = " — *agence de démonstration (fictif)*" if h["type"] == "agence_demo" else ""
                            st.markdown(f"- **{h['title']}** / {h['section']} (similarité {h['score']:.2f}){demo}"
                                        + (f" — [lien]({h['url']})" if h.get("url") else ""))
                if msg.get("error"):
                    if "(secours)" in (msg.get("mode") or ""):  # un secours a répondu : simple information
                        st.caption(f"ℹ️ Service principal indisponible ({msg['error']}) : réponse donnée par le secours.")
                    else:
                        st.warning(f"⚠️ Assistant IA indisponible ({msg['error']}) : réponse simplifiée, sans IA.")
                city_hotels_block(msg["analysis"], hotels_df, (msg.get("slots") or {}).get("destination"))
                if msg.get("handoff"):
                    quote_form(i, msg)
                feedback_buttons(i, msg)

    # Choix du mode pour le prochain message (juste au-dessus de la barre de saisie).
    c_mode, c_help = st.columns([2, 3], vertical_alignment="center")
    mode = c_mode.segmented_control("Mode de réponse", list(MODES), default="ia", key="chat_mode",
                                    format_func=MODES.get, label_visibility="collapsed") or "ia"
    c_help.caption(MODE_HELP[mode])

    # Saisie vocale : enregistrement -> transcription Whisper (Groq ou OpenAI) -> message envoyé
    voice = st.audio_input("🎤 Parler à Voyagini (français, anglais, arabe ; le tunisien est transcrit moins bien)",
                           key=f"voice_{st.session_state.get('voice_n', 0)}")
    if voice is not None:
        stt = next((c for c in [llm, *fallbacks, LLMClient("groq"), LLMClient("openai")] if c.can_transcribe), None)
        if stt is None:
            st.warning("La saisie vocale demande une clé Groq ou OpenAI (fichier .env ou barre latérale).")
        else:
            try:
                with st.spinner("Transcription…"):
                    spoken = stt.transcribe(voice.getvalue(), "voix.wav")
            except LLMError as e:
                st.error(f"Transcription impossible : {e}")
                spoken = ""
            st.session_state["voice_n"] = st.session_state.get("voice_n", 0) + 1  # nouvel enregistreur vide
            if spoken:
                send(spoken, mode, messages, pipe, bot)
                st.rerun()

# ------------------------------------------------------------------ barre de saisie du chat
# Placée hors des onglets : Streamlit l'épingle en bas de l'écran, elle reste donc toujours
# visible et on peut continuer la discussion sans faire défiler la page.
query = st.chat_input("Écrivez à Voyagini… (ex : Nheb nemchi l Djerba fi décembre.)")
if query and query.strip():
    send(query.strip(), mode, messages, pipe, bot)
    st.rerun()

# Après un nouveau message, on fait défiler la page jusqu'à la dernière réponse.
if st.session_state.pop("scroll_to_end", False):
    st.components.v1.html(SCROLL_TO_LAST_MESSAGE, height=0)

# ------------------------------------------------------------------ 🗺️ carte des hôtels
with tab_map:
    st.subheader("🗺️ Les hôtels de Tunisie")
    if hotels_df.empty:
        st.info("Les hôtels ne sont pas encore téléchargés. Cliquez ci-dessous : ils viennent d'OpenStreetMap "
                "(Internet requis, environ 10 à 60 secondes) puis sont gardés sur votre ordinateur.")
    c_btn, c_info = st.columns([1, 3])
    if c_btn.button("⬇️ Télécharger / mettre à jour", width="stretch"):
        with st.spinner("Téléchargement depuis OpenStreetMap…"):
            try:
                H.refresh()
                st.rerun()
            except Exception as e:  # réseau, quota Overpass...
                st.error(f"Téléchargement impossible : {type(e).__name__}: {e}")
    if hotels_date:
        c_info.caption(f"Données du {hotels_date} — © contributeurs OpenStreetMap (licence ODbL)")

    if not hotels_df.empty:
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(style.kpi(len(hotels_df), "hôtels"), unsafe_allow_html=True)
        k2.markdown(style.kpi(hotels_df["city"].nunique(), "zones"), unsafe_allow_html=True)
        k3.markdown(style.kpi(int(hotels_df["stars"].notna().sum()), "avec étoiles"), unsafe_allow_html=True)
        k4.markdown(style.kpi(int((hotels_df["stars"] >= 5).sum()), "5 étoiles"), unsafe_allow_html=True)
        # ---- assistant IA : une question -> filtres de la carte + hôtels recommandés (données réelles OSM)
        ai = st.session_state.get("hotel_ai")
        with st.container(border=True):
            st.markdown("**🤖 Demandez à Voyagini de vous aider à choisir** — il filtre la carte et recommande des "
                        "hôtels réels. *Sans prix ni disponibilités : OpenStreetMap n'en fournit pas.*")
            with st.form("hotel_ai_form", border=False):
                a1, a2 = st.columns([5, 1], vertical_alignment="bottom")
                hq = a1.text_input("Votre question sur les hôtels", label_visibility="collapsed",
                                   placeholder="Ex : un 4 étoiles à Djerba avec un site web · nheb hotel fi Sousse "
                                               "9rib mel centre · فندق فاخر في الحمامات")
                asked = a2.form_submit_button("✨ Demander", width="stretch")
            if asked and hq.strip():
                with st.spinner("Voyagini parcourt la carte…"):
                    res = ask_hotels(hq.strip(), hotels_df, lang=pipe.lang.predict_one(hq)["label"],
                                     llm=llm, fallbacks=fallbacks, previous=st.session_state.get("hotel_ai"))
                st.session_state["hotel_ai"] = {**res, "question": hq.strip()}
                # les filtres proposés sont appliqués aux contrôles de la carte (modifiables ensuite)
                st.session_state["map_cities"] = res["filters"]["cities"]
                st.session_state["map_stars"] = res["filters"]["min_stars"]
                st.session_state["map_website"] = res["filters"].get("website", False)
                st.session_state["map_sea"] = res["filters"].get("near_sea", False)
                st.session_state["map_search"] = ""
                st.rerun()
            if ai:
                st.markdown(f"🧑 *{escape_html(ai['question'])}*")
                st.markdown(style.BOT_MARK + ai["answer"], unsafe_allow_html=True)
                rec = hotels_df[hotels_df["osm_id"].isin(ai["recommended"])]
                if len(rec):
                    st.markdown("**Recommandés** (entourés en or sur la carte) : " + " · ".join(
                        f"{r.name}" + (f" {int(r.stars)}★" if r.stars == r.stars else "") for r in rec.itertuples()))
                f = ai["filters"]
                st.caption(f"🤖 {ai['mode']} · filtres appliqués : "
                           + (", ".join(f["cities"]) or "toutes les villes")
                           + (f" · {f['min_stars']}★ et plus" if f["min_stars"] else "")
                           + (" · avec site web" if f.get("website") else "")
                           + (" · à moins d'1 km de la mer" if f.get("near_sea") else "")
                           + (f" · noms ignorés (absents des données) : {', '.join(ai['rejected'])}"
                              if ai.get("rejected") else ""))
                if ai.get("error"):
                    st.caption(f"⚠️ IA indisponible ({friendly_error(ai['error'])}) : suggestion faite par règles.")
                if st.button("✖️ Effacer la suggestion et les filtres"):
                    for k in ("hotel_ai", "map_cities", "map_stars", "map_website", "map_search", "map_sea"):
                        st.session_state.pop(k, None)
                    st.rerun()

        f1, f2, f3, f4, f5 = st.columns([2, 1, 2, 1, 1], vertical_alignment="bottom")
        all_cities = sorted(hotels_df["city"].unique())
        st.session_state.setdefault("map_cities", [])
        st.session_state.setdefault("map_stars", 0)
        st.session_state.setdefault("map_search", "")
        st.session_state.setdefault("map_website", False)
        st.session_state.setdefault("map_sea", False)
        sel = f1.multiselect("Villes", all_cities, placeholder="Toutes les villes", key="map_cities")
        min_stars = f2.slider("Étoiles min.", 0, 5, key="map_stars")
        search = f3.text_input("Rechercher un hôtel", placeholder="Nom…", key="map_search")
        website = f4.checkbox("Avec site web", key="map_website")
        near_sea = f5.checkbox("Près de la mer", key="map_sea", help="À moins d'1 km du trait de côte (calculé)")
        view = hotels_df
        if sel:
            view = view[view["city"].isin(sel)]
        if min_stars:
            view = view[view["stars"].fillna(0) >= min_stars]
        if search:
            view = view[view["name"].str.contains(search, case=False, na=False)]
        if website:
            view = view[view["website"].fillna("").astype(str).str.len() > 0]
        if near_sea and "coast_km" in view:
            view = view[view["coast_km"] <= 1.0]
        highlight = ai["recommended"] if ai else []
        if sel and len(sel) == 1 and sel[0] in CITY_COORDS:
            show_map(view, center=CITY_COORDS[sel[0]], zoom=10.5, highlight=highlight)
        else:
            show_map(view, highlight=highlight)
        st.caption("Couleur : 🔴 5★ · 🔵 4★ · 🟢 3★ · ⚪ autres/non classés. Cercles beiges = destinations. "
                   "Anneau doré = recommandé par l'assistant.")
        table = view.assign(reco=view["osm_id"].isin(highlight)).sort_values("reco", ascending=False)
        st.dataframe(table[["reco", "name", "stars", "city", "coast_km", "address", "phone", "website"]]
                     .rename(columns={"reco": "⭐", "name": "Hôtel", "stars": "Étoiles", "city": "Zone",
                                      "coast_km": "Mer (km)",
                                      "address": "Adresse", "phone": "Téléphone", "website": "Site"}),
                     hide_index=True, width="stretch",
                     column_config={"Site": st.column_config.LinkColumn("Site"),
                                    "⭐": st.column_config.CheckboxColumn("⭐", help="Recommandé par l'assistant")})
        st.download_button("💾 Exporter la sélection (CSV)", view.to_csv(index=False).encode("utf-8"),
                           file_name="hotels_tunisie.csv")
    else:
        show_map(None)

# ------------------------------------------------------------------ 🌍 destinations
with tab_dest:
    st.subheader("🌍 Destinations en Tunisie")
    regions = ["Toutes"] + sorted({d[3] for d in DESTINATIONS})
    region = st.selectbox("Région", regions)
    dests = [d for d in DESTINATIONS if region == "Toutes" or d[3] == region]
    for row in range(0, len(dests), 3):
        cols = st.columns(3)
        for col, d in zip(cols, dests[row:row + 3]):
            with col:
                st.markdown(style.card(d[4], d[0], d[3], d[5], d[6]), unsafe_allow_html=True)
                n = int((hotels_df["city"] == d[0]).sum()) if not hotels_df.empty else 0
                if n:
                    st.caption(f"🏨 {n} hôtels sur la carte")
                if st.button("✨ Demander à Voyagini", key=f"ask_{d[0]}", width="stretch"):
                    send(f"Que faire à {d[0]} et quand y aller ?", "ia", messages, pipe, bot)
                    st.toast("Réponse ajoutée dans l'onglet 💬 Chat")
                    st.rerun()

# ------------------------------------------------------------------ 🧰 outils
with tab_tools:
    t1, t2, t3 = st.columns(3)
    with t1:
        st.subheader("💱 Convertisseur")
        amount = st.number_input("Montant", min_value=0.0, value=100.0, step=10.0)
        cur = ["EUR", "USD", "GBP", "TND", "CAD", "CHF", "SAR", "AED", "TRY", "MAD", "DZD"]
        base = st.selectbox("De", cur, index=0)
        target = st.selectbox("Vers", cur, index=3)
        if st.button("Convertir", width="stretch"):
            r = ExchangeRateConnector().call(base=base, target=target, amount=amount)
            if r.status == "ok":
                st.success(f"{amount:,.2f} {base} = **{r.data.get('converted', 0):,.2f} {target}**  \n"
                           f"1 {base} = {r.data['rate']:.4f} {target}  \n"
                           f"Source : {r.data['source']}"
                           + (f"  \nMis à jour : {r.data['updated']}" if r.data.get("updated") else ""))
            else:
                st.warning(r.message)
    with t2:
        st.subheader("🌤️ Météo")
        city = st.selectbox("Ville", [d[0] for d in DESTINATIONS], index=14)
        weather_mode = st.radio("Type", ["current", "forecast"], horizontal=True,
                                format_func=lambda m: "Maintenant" if m == "current" else "Prévisions 5 j")
        if st.button("Voir la météo", width="stretch"):
            r = OpenWeatherMapConnector().call(city=f"{city},TN", mode=weather_mode)
            if r.status != "ok":
                st.warning(r.message)
            elif weather_mode == "current":
                st.metric(r.data["city"], f"{r.data['temperature_c']:.0f} °C", r.data["description"], delta_color="off")
                st.caption(f"Humidité {r.data['humidity']} % · Source : {r.data['source']}")
            else:
                fc = pd.DataFrame(r.data["forecast"])
                st.line_chart(fc.set_index("datetime")["temperature_c"])
                if "temperature_min_c" in fc:  # Open-Meteo : une ligne par jour, min / max
                    st.dataframe(fc.rename(columns={"datetime": "Jour", "temperature_min_c": "Min °C",
                                                    "temperature_c": "Max °C", "description": "Temps"})
                                 [["Jour", "Temps", "Min °C", "Max °C"]], hide_index=True, width="stretch")
                st.caption(f"Source : {r.data['source']}")
    with t3:
        st.subheader("🧳 Check-list")
        for item in ["Passeport valide (6 mois après le retour)", "Visa si nécessaire", "Assurance voyage",
                     "Billets et réservations", "Carte bancaire + un peu d'espèces", "Chargeur et adaptateur",
                     "Médicaments", "Copie des documents (papier + téléphone)"]:
            st.checkbox(item, key=f"chk_{item}")

# ------------------------------------------------------------------ 📚 documents de l'agence (RAG)
with tab_docs:
    from src import kb_import as K
    st.subheader("📚 Base documentaire de Voyagini")
    st.caption("Voyagini répond à partir de ces documents et cite ses sources. Ajoutez les vrais documents de "
               "l'agence (offres, conditions, FAQ) : ils passent avant les documents fictifs de démonstration.")
    docs = pd.DataFrame(K.list_documents())
    if not docs.empty:
        counts = docs["type"].value_counts()
        names = {"wikivoyage": "guides Wikivoyage", "visa": "fiche visas", "agence": "documents de l'agence",
                 "agence_demo": "documents fictifs (démo)"}
        cols = st.columns(len(counts))
        for col, (t, n) in zip(cols, counts.items()):
            col.markdown(style.kpi(int(n), names.get(t, t)), unsafe_allow_html=True)
    ups = st.file_uploader("Ajouter des documents (.pdf, .docx, .md, .txt)", type=["pdf", "docx", "md", "txt"],
                           accept_multiple_files=True)
    if ups and st.button("📥 Importer et réindexer", width="stretch"):
        done, failed = [], []
        for f in ups:
            try:
                K.import_document(f.name, f.getvalue())
                done.append(f.name)
            except ValueError as e:
                failed.append(f"{f.name} : {e}")
        if done:
            with st.spinner("Réindexation de la base (environ 30 s)…"):
                n = K.rebuild()
            load_retriever.clear()
            st.success(f"{len(done)} document(s) importé(s) ; base réindexée ({n} segments).")
        for msg_ in failed:
            st.error(msg_)
    def _toggle_demo():
        """Appelé UNIQUEMENT quand l'utilisateur clique sur l'interrupteur (jamais lors d'un simple
        rafraîchissement : avant, une valeur périmée d'une autre session pouvait désactiver les documents)."""
        K.set_demo_enabled(st.session_state["demo_docs"])
        K.rebuild()
        load_retriever.clear()

    st.session_state["demo_docs"] = K.demo_enabled()  # toujours l'état réel du disque avant l'affichage
    st.toggle("Utiliser les documents fictifs de démonstration", key="demo_docs", on_change=_toggle_demo,
              help="À désactiver dès que les vrais documents de l'agence sont importés.")
    if not docs.empty:
        st.dataframe(docs[["title", "type", "source"]].rename(columns={"title": "Document", "type": "Type",
                                                                      "source": "Source"}),
                     hide_index=True, width="stretch")

# ------------------------------------------------------------------ 📊 modèles
with tab_models:
    st.subheader("📊 Comparaison des modèles (v2)")
    st.caption("Scores mesurés par scripts/train_nlu.py. Choix du modèle sur la validation ; test = généré par une "
               "autre famille de LLM (Gemini) que le train (gpt-oss) ; challenge = requêtes écrites à la main.")
    for name in ("comparison_before_after.md", "benchmark.md"):
        path = config.REPORTS_DIR / "v2" / name
        if path.exists():
            st.markdown(path.read_text(encoding="utf-8"))
    rigor_section()
    figs = sorted((config.REPORTS_DIR / "v2" / "figures").glob("*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, fig in zip(cols, figs[i:i + 2]):
            col.image(str(fig), caption=fig.stem, width="stretch")

# ------------------------------------------------------------------ 📝 évaluation humaine
with tab_eval:
    st.subheader("📝 Évaluation humaine (30 requêtes)")
    st.caption("Cahier des charges : évaluation humaine sur 30 requêtes (note de 1 à 5) + retours « j'aime ». "
               "Cibles : moyenne ≥ 3,5 et temps de réponse < 2 s. Les requêtes sont dans data/raw/human_eval_queries.tsv.")
    eval_q = pd.read_csv(config.DATA_RAW / "human_eval_queries.tsv", sep="	")
    runs = st.session_state.setdefault("eval_runs", [])
    if st.button(f"▶️ Générer les {len(eval_q)} réponses de Voyagini", width="stretch"):
        runs.clear()
        bar = st.progress(0.0, text="Voyagini répond aux requêtes de test…")
        for k, row in enumerate(eval_q.itertuples()):
            r = bot.respond(row.query)
            runs.append({"query": row.query, "language": row.language, "type": row.type, "response": r["text"],
                         "mode": r["mode"], "latency_ms": round(r["latency_ms"], 1)})
            bar.progress((k + 1) / len(eval_q))
        st.rerun()

    if runs:
        notes = [st.session_state.get(f"eval_note_{k}") for k in range(len(runs))]
        rated = [n for n in notes if n]
        lat = [r["latency_ms"] for r in runs]
        fb = [r.get("feedback") for r in read_feedback()]
        likes, dislikes = fb.count("like"), fb.count("dislike")
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(style.kpi(f"{len(rated)}/{len(runs)}", "réponses notées"), unsafe_allow_html=True)
        m2.markdown(style.kpi(f"{sum(rated) / len(rated):.2f}" if rated else "—", "note moyenne (cible ≥ 3,5)"),
                    unsafe_allow_html=True)
        m3.markdown(style.kpi(f"{sorted(lat)[len(lat) // 2] / 1000:.2f} s", "temps médian (cible < 2 s)"),
                    unsafe_allow_html=True)
        m4.markdown(style.kpi(f"👍 {likes} · 👎 {dislikes}", "retours du chat"), unsafe_allow_html=True)
        st.caption(f"Réponses en moins de 2 s : {sum(x < 2000 for x in lat)}/{len(lat)} · mode : {runs[0]['mode']}")

        for k, run in enumerate(runs):
            with st.container(border=True):
                st.markdown(f"**{k + 1}. {escape_html(run['query'])}**  ·  `{run['language']}`  ·  {run['type']}")
                st.markdown(run["response"])
                st.caption(f"🤖 {run['mode']} · {run['latency_ms']:.0f} ms")
                st.radio("Note de 1 (mauvaise) à 5 (excellente)", [1, 2, 3, 4, 5], index=None, horizontal=True,
                         key=f"eval_note_{k}")

        evaluator = st.text_input("Votre nom ou initiales (évaluateur)", key="evaluator",
                                  help="Idéalement deux personnes notent les mêmes réponses : le script "
                                       "evaluation/human_eval_report.py calcule alors leur accord.")
        if st.button("💾 Enregistrer l'évaluation", width="stretch", disabled=not rated or not evaluator.strip()):
            config.FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
            out = pd.DataFrame(runs).assign(note=notes, evaluator=evaluator.strip(),
                                            timestamp=datetime.now().isoformat(timespec="seconds"))
            path = config.FEEDBACK_DIR / "human_eval.csv"
            out.to_csv(path, mode="a", header=not path.exists(), index=False)
            st.success(f"Évaluation enregistrée dans {path.relative_to(config.ROOT)} "
                       f"({len(rated)} notes, moyenne {sum(rated) / len(rated):.2f}).")

# ------------------------------------------------------------------ 📈 suivi d'usage
with tab_stats:
    from src import monitoring as M
    st.subheader("📈 Suivi d'usage de Voyagini")
    st.caption("Lu dans logs/voyagini.log et data/feedback/ (local). Aucun texte de message n'est journalisé : "
               "seulement la langue, l'intention, le mode de réponse et la durée.")
    chats, apis, warns = M.read_logs()
    act = M.activity()
    k = M.summary(chats, apis, warns, act)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(style.kpi(k["messages"], "messages traités"), unsafe_allow_html=True)
    c2.markdown(style.kpi(f"{k.get('latency_median_ms', 0) / 1000:.2f} s", "temps médian (p90 "
                          f"{k.get('latency_p90_ms', 0) / 1000:.1f} s)"), unsafe_allow_html=True)
    c3.markdown(style.kpi(f"{k['handoffs']} · {k['quotes']}", "transferts · devis"), unsafe_allow_html=True)
    c4.markdown(style.kpi(f"👍 {k['likes']} · 👎 {k['dislikes']}", "avis"), unsafe_allow_html=True)
    if len(chats):
        st.caption(f"Demandes de précision : {k['clarification_rate']:.0%} · intention reprise du contexte : "
                   f"{k['context_rate']:.0%} · réponses dont des chiffres non sourcés ont été corrigés : "
                   f"{k['unsupported_number_warnings']}"
                   + (f" · appels d'API : {k['api_calls']} (cache {k['cache_hit_rate']:.0%})" if "api_calls" in k else ""))
        g1, g2 = st.columns(2)
        g1.markdown("**Intentions les plus demandées**")
        g1.bar_chart(chats["intent"].value_counts().head(12))
        g2.markdown("**Langues**")
        g2.bar_chart(chats["lang"].value_counts())
        g3, g4 = st.columns(2)
        g3.markdown("**Mode de réponse**")
        g3.bar_chart(chats["family"].value_counts())
        g4.markdown("**Temps de réponse par mode (médiane, ms)**")
        g4.bar_chart(chats.groupby("family")["ms"].median())
    else:
        st.info("Aucune conversation journalisée pour l'instant : posez quelques questions dans l'onglet 💬 Chat.")
