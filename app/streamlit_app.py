"""MODULE 6 — Interface Streamlit de Voyagini.

Onglets : 💬 Chat (deux boutons : Analyser / Voyagini répond) · 🗺️ Carte des hôtels (OpenStreetMap)
          · 🌍 Destinations · 🧰 Outils (change, météo, check-list) · 📊 Modèles (benchmark)

Lancement (depuis la racine du projet) :  streamlit run app/streamlit_app.py
Prérequis : modèles entraînés  ->  python scripts/train_all.py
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
from src.llm import PRESETS, LLMClient, LLMError, backup_providers, default_provider, load_env, model_for
from src.pipeline import TravelAgentPipeline
from src.responder import Voyagini

load_env()
st.set_page_config(page_title="Voyagini — agent de voyage", page_icon="✈️", layout="wide")
st.markdown(style.CSS, unsafe_allow_html=True)

SUGGESTIONS = [
    ("🏨", "Je cherche un hôtel à Djerba en juillet."),
    ("🌤️", "Kifech el meteo taw fi Sousse?"),
    ("💱", "Convertis 100 euros en dinars tunisiens."),
    ("🐪", "نحب نمشي لتوزر في ديسمبر."),
]
MODES = {"ia": "✨ Voyagini répond", "analyse": "🔎 Analyser"}
MODE_HELP = {"ia": "Voyagini rédige une réponse dans votre langue.",
             "analyse": "Affiche ce que voient les modèles : langue, filtre, catégorie, entités."}
WELCOME = ("**Marhba ! Bienvenue ! أهلا وسهلا !** Je suis **Voyagini**, votre agent de voyage.\n\n"
           "Demandez-moi un hôtel, la météo, un taux de change ou une idée de destination, "
           "en français, en anglais, en arabe ou en tounsi. Écrivez votre message tout en bas 👇")
SCROLL_TO_LAST_MESSAGE = """<script>
setTimeout(() => {
  const msgs = window.parent.document.querySelectorAll('[data-testid="stChatMessage"]');
  if (msgs.length) msgs[msgs.length - 1].scrollIntoView({behavior: "smooth", block: "start"});
}, 300);
</script>"""
LABEL_COLORS = {"LOC": "#0B6FA4", "DATE": "#14A3B8"}
STAR_COLORS = {5: [231, 0, 19], 4: [11, 79, 138], 3: [20, 163, 184]}


# ================================================================== utilitaires
@st.cache_resource
def load_pipeline(classifier):
    return TravelAgentPipeline.load(classifier=classifier)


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
        cls = result.get("classification", {})
        w.writerow([datetime.now().isoformat(timespec="seconds"), result["query"], result["language"]["label"],
                    result["status"], cls.get("category", ""), cls.get("subcategory", ""),
                    json.dumps([(e["text"], e["label"]) for e in result.get("entities", [])], ensure_ascii=False),
                    value, response])


def map_data(df):
    d = df.copy()
    d["stars"] = pd.to_numeric(d["stars"], errors="coerce").fillna(0).astype(int)
    d["stars_txt"] = d["stars"].map(lambda s: "★" * s if s else "non classé")
    d["color"] = d["stars"].map(lambda s: STAR_COLORS.get(s, [120, 120, 120]))
    return d.fillna("")[["name", "lat", "lon", "stars_txt", "city", "color"]]


def show_map(df, center=(34.2, 9.6), zoom=5.6, with_cities=True):
    """Carte pydeck (incluse avec Streamlit) : hôtels colorés par étoiles + destinations."""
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
    st.pydeck_chart(pdk.Deck(layers=layers, map_style=None,
                             initial_view_state=pdk.ViewState(latitude=center[0], longitude=center[1], zoom=zoom),
                             tooltip={"html": "<b>{name}</b><br/>{stars_txt}<br/>{city}",
                                      "style": {"backgroundColor": "#0B4F8A", "color": "white"}}))


def city_hotels_block(analysis, hotels_df):
    """Sous une réponse « hébergement » : mini-carte des hôtels OSM de la ville demandée."""
    if analysis.get("status") != "voyage" or analysis["classification"]["category"] != "accommodation":
        return
    for e in analysis["entities"] + analysis.get("context_entities", []):
        city = city_from_text(e["text"]) if e["label"] == "LOC" else None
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
    ok = res["status"] == "voyage"
    c2.metric("Filtre voyage", "✅ Voyage" if ok else "⛔ Hors voyage",
              f'probabilité {max(res["travel"]["score"], 0):.0%} (seuil {res["travel"]["threshold"]:.0%})',
              delta_color="off")
    if not ok:
        st.warning(res.get("message", "Hors voyage"))
        return
    cls = res["classification"]
    c3.metric("Catégorie", cls["category_name"], f'{cls["category_confidence"]:.0%}', delta_color="off")
    c3.caption(f'Sous-catégorie : **{cls["subcategory"]}** ({cls["subcategory_confidence"]:.0%})')
    st.markdown(highlight(res["query"], res["entities"]), unsafe_allow_html=True)
    if res["entities"]:
        st.dataframe(pd.DataFrame([{"entité": e["text"], "type": e["label"], "début": e["start"], "fin": e["end"],
                                    "source": e["source"]} for e in res["entities"]]),
                     hide_index=True, width="stretch")
    with st.expander("Détails des modèles"):
        alt = res.get("classification_alt")
        st.write(f'Classificateur principal : {cls["model"]}')
        if alt:
            st.write(f'Second avis ({alt["model"]}) : **{alt["category"]}** / {alt["subcategory"]}')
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
    with st.spinner("Voyagini réfléchit…"):
        r = bot.respond(q, history)
    messages.append({"role": "assistant", "type": "ai", "content": r["text"], "analysis": r["analysis"],
                     "mode": r["mode"], "latency_ms": r["latency_ms"], "live": r["live"], "error": r["error"]})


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
    backups = backup_providers(provider) if provider != "none" else []
    use_backup = bool(backups) and st.toggle(
        "🔁 Secours automatique", value=True,
        help="Si le fournisseur principal échoue (quota, surcharge 503…), Voyagini essaie : "
             + ", ".join(PRESETS[b]["label"] for b in backups))
llm = LLMClient(provider, model=model or None, api_key=api_key or None)
fallbacks = [LLMClient(b) for b in backups] if use_backup else []
st.sidebar.caption("État IA : " + ("✅ " + llm.label if llm.is_configured else "⚪ hors-ligne (réponses prédéfinies)")
                   + "".join(f" · 🔁 secours : {f.label}" for f in fallbacks))
with st.sidebar.expander("🧠 Modèles NLP"):
    clf_choice = st.radio("Classificateur", ["mlp", "logreg"],
                          format_func=lambda x: "MLP from scratch (NumPy)" if x == "mlp" else "LogReg hiérarchique")
st.sidebar.caption("API météo : " + ("✅ OpenWeatherMap" if os.environ.get("OPENWEATHER_API_KEY") else "✅ Open-Meteo")
                   + " · API change : " + ("✅ clé" if os.environ.get("EXCHANGERATE_API_KEY") else "✅ accès libre"))

try:
    pipe = load_pipeline(clf_choice)
except FileNotFoundError:
    st.error("Modèles introuvables. Lancez d'abord :  python scripts/train_all.py")
    st.stop()
hotels_df, hotels_date = load_hotels()
bot = Voyagini(pipe, llm, hotels=hotels_df, fallbacks=fallbacks)
messages = st.session_state.setdefault("messages", [])

st.sidebar.divider()
langs = [m["analysis"]["language"]["label"] for m in messages if m.get("analysis")]
st.sidebar.markdown(f"**Conversation** : {sum(m['role'] == 'user' for m in messages)} message(s)"
                    + (f" · langues : {', '.join(sorted(set(langs)))}" if langs else ""))
st.sidebar.download_button("💾 Exporter la conversation", export_text(messages) or "(vide)",
                           file_name="conversation_voyagini.txt", width="stretch")
if st.sidebar.button("🗑️ Nouvelle conversation", width="stretch"):
    st.session_state["messages"] = []
    st.rerun()

# ================================================================== en-tête + onglets
# Bannière complète sur l'écran d'accueil, compacte pendant la conversation (plus de place pour le chat).
st.markdown(style.hero(compact=bool(messages)), unsafe_allow_html=True)
tab_chat, tab_map, tab_dest, tab_tools, tab_models, tab_eval = st.tabs(
    ["💬 Chat", "🗺️ Carte des hôtels", "🌍 Destinations", "🧰 Outils", "📊 Modèles", "📝 Évaluation"])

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
                st.caption(meta)
                if msg.get("error"):
                    st.error(f"Le LLM n'a pas répondu ({msg['error']}). Réponse de secours affichée.")
                city_hotels_block(msg["analysis"], hotels_df)
                feedback_buttons(i, msg)

    # Choix du mode pour le prochain message (juste au-dessus de la barre de saisie).
    c_mode, c_help = st.columns([2, 3], vertical_alignment="center")
    mode = c_mode.segmented_control("Mode de réponse", list(MODES), default="ia", key="chat_mode",
                                    format_func=MODES.get, label_visibility="collapsed") or "ia"
    c_help.caption(MODE_HELP[mode])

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
        f1, f2, f3 = st.columns([2, 1, 2])
        all_cities = sorted(hotels_df["city"].unique())
        sel = f1.multiselect("Villes", all_cities, placeholder="Toutes les villes")
        min_stars = f2.slider("Étoiles min.", 0, 5, 0)
        search = f3.text_input("Rechercher un hôtel", placeholder="Nom…")
        view = hotels_df
        if sel:
            view = view[view["city"].isin(sel)]
        if min_stars:
            view = view[view["stars"].fillna(0) >= min_stars]
        if search:
            view = view[view["name"].str.contains(search, case=False, na=False)]
        if sel and len(sel) == 1 and sel[0] in CITY_COORDS:
            show_map(view, center=CITY_COORDS[sel[0]], zoom=10.5)
        else:
            show_map(view)
        st.caption("Couleur : 🔴 5★ · 🔵 4★ · 🟢 3★ · ⚪ autres/non classés. Cercles beiges = destinations.")
        st.dataframe(view[["name", "stars", "city", "address", "phone", "website"]]
                     .rename(columns={"name": "Hôtel", "stars": "Étoiles", "city": "Zone", "address": "Adresse",
                                      "phone": "Téléphone", "website": "Site"}),
                     hide_index=True, width="stretch",
                     column_config={"Site": st.column_config.LinkColumn("Site")})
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

# ------------------------------------------------------------------ 📊 modèles
with tab_models:
    st.subheader("📊 Benchmark des modèles")
    st.caption("Scores mesurés par scripts/train_all.py et evaluation/benchmark.py. "
               "test = CSV fourni (dédoublonné, sans fuite) ; challenge = requêtes écrites à la main, jamais vues.")
    bench = config.REPORTS_DIR / "benchmark_table.csv"
    if bench.exists():
        st.dataframe(pd.read_csv(bench), hide_index=True, width="stretch")
    else:
        st.info("Lancez  python evaluation/benchmark.py  pour générer le tableau.")
    figs = sorted(config.FIGURES_DIR.glob("*.png")) if config.FIGURES_DIR.exists() else []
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

        if st.button("💾 Enregistrer l'évaluation", width="stretch", disabled=not rated):
            config.FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
            out = pd.DataFrame(runs).assign(note=notes, timestamp=datetime.now().isoformat(timespec="seconds"))
            path = config.FEEDBACK_DIR / "human_eval.csv"
            out.to_csv(path, mode="a", header=not path.exists(), index=False)
            st.success(f"Évaluation enregistrée dans {path.relative_to(config.ROOT)} "
                       f"({len(rated)} notes, moyenne {sum(rated) / len(rated):.2f}).")
