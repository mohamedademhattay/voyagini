"""Tableau de bord d'usage : lecture des journaux et des fichiers d'activité (onglet « 📈 Suivi »).

Sources (toutes locales) :
- logs/voyagini.log : une ligne par réponse (langue, intention, origine, mode, durée) et par appel d'API
  (requête réseau ou cache), avertissements « chiffres non sourcés » ;
- data/feedback/feedback.csv (👍/👎), handoff.jsonl (transferts à un conseiller), devis.jsonl (demandes de devis).
Aucun texte de message n'est journalisé : seulement des étiquettes et des durées.
"""
import csv
import json
import re
from pathlib import Path

import pandas as pd

from .config import FEEDBACK_DIR, ROOT

LOG_FILE = ROOT / "logs" / "voyagini.log"
CHAT_RE = re.compile(r"^(?P<time>\S+ \S+) INFO voyagini\.chat : lang=(?P<lang>\S+) intent=(?P<intent>\S+) "
                     r"\((?P<source>[^)]*)\) mode=(?P<mode>.*) (?P<ms>\d+) ms$")
API_RE = re.compile(r"^(?P<time>\S+ \S+) INFO voyagini\.api : (?P<api>.+?) (?P<kind>GET|cache) ")


def mode_family(mode):
    m = mode.lower()
    for key, fam in (("précision", "demande de précision"), ("transfert", "transfert conseiller"),
                     ("hors sujet", "hors sujet"), ("directe", "réponse directe"), ("chiffres", "hors-ligne (chiffres)"),
                     ("hors-ligne", "hors-ligne"), ("secours", "LLM (secours)"), ("incompris", "incompris")):
        if key in m:
            return fam
    return "LLM"


def read_logs(paths=None):
    paths = paths or sorted(LOG_FILE.parent.glob("voyagini.log*"))
    chats, apis, warnings = [], [], 0
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8", errors="replace").splitlines():
            m = CHAT_RE.match(line)
            if m:
                chats.append({**m.groupdict(), "ms": int(m["ms"]), "family": mode_family(m["mode"])})
                continue
            m = API_RE.match(line)
            if m:
                apis.append(m.groupdict())
            elif "chiffres non sourcés" in line:
                warnings += 1
    return pd.DataFrame(chats), pd.DataFrame(apis), warnings


def _jsonl(name, base=None):
    p = (base or FEEDBACK_DIR) / name
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def activity(base=None):
    fb = (base or FEEDBACK_DIR) / "feedback.csv"
    rows = list(csv.DictReader(open(fb, encoding="utf-8", newline=""))) if fb.exists() else []
    return {"likes": sum(r.get("feedback") == "like" for r in rows),
            "dislikes": sum(r.get("feedback") == "dislike" for r in rows),
            "handoffs": len(_jsonl("handoff.jsonl", base)), "quotes": len(_jsonl("devis.jsonl", base))}


def summary(chats, apis, warnings, act):
    """Indicateurs clés (dict) à partir des tables lues."""
    out = {"messages": int(len(chats)), "unsupported_number_warnings": int(warnings), **act}
    if len(chats):
        out.update(latency_median_ms=float(chats["ms"].median()), latency_p90_ms=float(chats["ms"].quantile(0.9)),
                   handoff_rate=round(act["handoffs"] / len(chats), 3),
                   clarification_rate=round(float((chats["family"] == "demande de précision").mean()), 3),
                   context_rate=round(float((chats["source"] != "modèle").mean()), 3))
    if len(apis):
        out["api_calls"] = int(len(apis))
        out["cache_hit_rate"] = round(float((apis["kind"] == "cache").mean()), 3)
    return out
