"""Style visuel de Voyagini : couleurs de la Tunisie (bleu Méditerranée, turquoise, sable, rouge)."""

BLUE, TURQUOISE, SAND, RED, INK = "#0B4F8A", "#14A3B8", "#F2EADD", "#E70013", "#1E293B"

CSS = f"""
<style>
.block-container {{padding-top: 3.4rem; max-width: 1100px;}}
[data-testid="stHeader"] {{background: transparent;}}
[data-testid="stAppDeployButton"] {{display: none;}}  /* bouton « Deploy » inutile en local */
/* bannière */
.hero {{background: linear-gradient(120deg, {BLUE} 0%, #0B6FA4 45%, {TURQUOISE} 100%);
  color: white; border-radius: 20px; padding: 26px 30px; margin-bottom: 14px;
  box-shadow: 0 8px 24px rgba(11,79,138,.18); position: relative; overflow: hidden;}}
.hero:after {{content: ""; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px;
  border-radius: 50%; background: rgba(255,255,255,.08);}}
.hero h1 {{color: white; margin: 0; font-size: 2.2rem; letter-spacing: .5px;}}
.hero p {{margin: 6px 0 0 0; opacity: .92; font-size: 1.02rem;}}
.hero.compact {{padding: 12px 22px; border-radius: 16px;}}
.hero.compact h1 {{font-size: 1.35rem;}}
.hero.compact p {{font-size: .9rem;}}
.hero.compact:after {{width: 120px; height: 120px; right: -40px; top: -40px;}}
.badge {{display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
  color: white; border-radius: 999px; padding: 2px 10px; margin: 10px 6px 0 0; font-size: .82rem;}}
.flag {{display:inline-block; width:10px; height:10px; border-radius:50%; background:{RED}; margin-right:6px;}}
/* bulles de chat : Voyagini à gauche (blanc), vos messages à droite (bleu), comme une messagerie */
[data-testid="stChatMessage"] {{background: white; border: 1px solid #EDE4D6; border-radius: 18px;
  padding: 10px 14px; box-shadow: 0 2px 8px rgba(30,41,59,.05); margin-bottom: 10px;}}
[data-testid="stChatMessage"]:has(.msg-bot) {{max-width: 94%; border-top-left-radius: 6px;}}
[data-testid="stChatMessage"]:has(.msg-user) {{flex-direction: row-reverse; width: fit-content; max-width: 80%;
  margin-left: auto; background: #E6F1FA; border-color: #C5DCEF; border-top-right-radius: 6px;}}
[data-testid="stChatMessage"]:has(.msg-user) [data-testid="stChatMessageContent"] {{margin-right: 8px;}}
.msg-user, .msg-bot {{display: none;}}
.sugg-title {{color: #64748B; font-size: .9rem; margin: 6px 0 4px 2px;}}
/* barre de saisie épinglée en bas, alignée sur le contenu */
[data-testid="stBottomBlockContainer"] {{max-width: 1100px; padding-bottom: 1.2rem;}}
[data-testid="stChatInput"] {{border-radius: 18px; border: 1px solid #D9CBB5;
  box-shadow: 0 4px 18px rgba(30,41,59,.08);}}
[data-testid="stChatInput"]:focus-within {{border-color: {TURQUOISE}; box-shadow: 0 4px 18px rgba(20,163,184,.18);}}
/* boutons */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{border-radius: 999px;
  border: 1px solid #D9CBB5; transition: all .15s ease;}}
.stButton > button:hover, .stFormSubmitButton > button:hover {{border-color: {TURQUOISE}; color: {BLUE};
  transform: translateY(-1px);}}
/* cartes */
.card {{background: white; border: 1px solid #EDE4D6; border-radius: 16px; padding: 14px 16px; height: 100%;
  box-shadow: 0 2px 10px rgba(30,41,59,.05);}}
.card h4 {{margin: 0 0 4px 0; color: {BLUE};}}
.card .region {{color: {TURQUOISE}; font-size: .8rem; font-weight: 600; text-transform: uppercase; letter-spacing: .6px;}}
.card .season {{color: #64748B; font-size: .85rem; margin-top: 6px;}}
.kpi {{background: white; border: 1px solid #EDE4D6; border-radius: 14px; padding: 10px 14px; text-align: center;}}
.kpi b {{display: block; font-size: 1.5rem; color: {BLUE};}}
.kpi span {{color: #64748B; font-size: .82rem;}}
/* onglets */
.stTabs [data-baseweb="tab-list"] {{gap: 6px; flex-wrap: wrap;}}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{display: none;}}
.stTabs [aria-selected="true"] p {{color: white;}}
.stTabs [data-baseweb="tab"] {{background: white; border-radius: 999px; padding: 6px 16px; border: 1px solid #EDE4D6;}}
.stTabs [aria-selected="true"] {{background: {BLUE}; color: white !important;}}
/* barre latérale */
[data-testid="stSidebar"] {{background: linear-gradient(180deg, #F7F1E7 0%, {SAND} 100%);}}
.small-muted {{color: #64748B; font-size: .8rem;}}
</style>
"""


# Marqueurs invisibles placés dans chaque bulle : le CSS s'en sert pour distinguer vos messages de ceux de Voyagini.
USER_MARK = '<span class="msg-user"></span>'
BOT_MARK = '<span class="msg-bot"></span>'


def hero(compact=False):
    """Bannière. compact=True pendant la conversation : une seule ligne, plus de place pour le chat."""
    if compact:
        return ('<div class="hero compact"><h1>✈️ Voyagini</h1>'
                '<p><span class="flag"></span>Votre agent de voyage multilingue</p></div>')
    langs = ["Français", "English", "العربية", "تونسي", "Tounsi"]
    badges = "".join(f'<span class="badge">{l}</span>' for l in langs)
    return (f'<div class="hero"><h1>✈️ Voyagini</h1>'
            f'<p><span class="flag"></span>Votre agent de voyage intelligent pour la Tunisie et le monde — '
            f'vols, hôtels, météo, change, visas, bonnes adresses.</p>{badges}</div>')


def card(emoji, name, region, desc, season):
    return (f'<div class="card"><div class="region">{region}</div><h4>{emoji} {name}</h4>'
            f'<div>{desc}</div><div class="season">🗓️ Idéal : {season}</div></div>')


def kpi(value, label):
    return f'<div class="kpi"><b>{value}</b><span>{label}</span></div>'
