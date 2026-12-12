"""Mémoire durable : profil et dernière conversation d'un client, retrouvés à la visite suivante.

- Identification : un simple pseudo saisi dans l'interface (démonstration locale, SANS mot de passe : ne pas
  utiliser tel quel en production). Le fichier est nommé par l'empreinte SHA-256 du pseudo.
- Stockage : data/profiles/<empreinte>.json (ignoré par git), effaçable par le client (« Effacer mes données »).
- Contenu : la dernière conversation (messages + informations du voyage) et un historique court des demandes
  (intention, destination, budget, voyageurs) d'où l'on tire un profil : destinations déjà demandées, dernier
  budget, nombre de voyageurs habituel. Ce profil est transmis au LLM pour personnaliser les réponses.
"""
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime

from .config import ROOT
from .dialogue import DialogueState

PROFILES_DIR = ROOT / "data" / "profiles"
MAX_REQUESTS = 30
MAX_MESSAGES = 40


def _path(pseudo, base=None):
    key = hashlib.sha256(pseudo.strip().casefold().encode("utf-8")).hexdigest()[:24]
    return (base or PROFILES_DIR) / f"{key}.json"


def state_to_dict(state):
    d = asdict(state)
    d["asked"] = sorted(d["asked"])
    return d


def state_from_dict(d):
    d = dict(d or {})
    d["asked"] = set(d.get("asked", []))
    return DialogueState(**{k: v for k, v in d.items() if k in DialogueState.__dataclass_fields__})


def load(pseudo, base=None):
    p = _path(pseudo, base)
    if not p.exists():
        return {"pseudo": pseudo.strip(), "requests": [], "messages": [], "state": None, "updated": None}
    return json.loads(p.read_text(encoding="utf-8"))


def save(profile, base=None):
    p = _path(profile["pseudo"], base)
    p.parent.mkdir(parents=True, exist_ok=True)
    profile["updated"] = datetime.now().isoformat(timespec="seconds")
    p.write_text(json.dumps(profile, ensure_ascii=False, indent=1), encoding="utf-8")


def delete(pseudo, base=None):
    p = _path(pseudo, base)
    if p.exists():
        p.unlink()


def record(profile, analysis, state, messages):
    """Après une réponse : ajoute la demande à l'historique et garde la conversation en cours."""
    intent = analysis.get("resolved_intent") or analysis.get("intent", {}).get("intent")
    if intent and intent not in ("greeting", "thanks_goodbye", "out_of_scope"):
        profile["requests"] = (profile.get("requests", []) + [{
            "time": datetime.now().isoformat(timespec="seconds"), "intent": intent,
            **{k: state.slots[k] for k in ("destination", "budget", "travelers", "date") if state.slots.get(k)}}])[-MAX_REQUESTS:]
    profile["messages"] = [{k: m[k] for k in ("role", "content", "mode", "type") if k in m}
                           for m in messages if m.get("content")][-MAX_MESSAGES:]
    profile["state"] = state_to_dict(state)
    return profile


def summary(profile):
    """Profil en une phrase pour le LLM (vide si le client n'a pas d'historique)."""
    reqs = profile.get("requests", [])
    if not reqs:
        return ""
    dests = [d for d, _ in Counter(r["destination"] for r in reqs if r.get("destination")).most_common(4)]
    last = lambda k: next((r[k] for r in reversed(reqs) if r.get(k)), None)  # noqa: E731
    parts = [f"{len(reqs)} demande(s) lors de visites précédentes"]
    if dests:
        parts.append("destinations déjà demandées : " + ", ".join(dests))
    if last("budget"):
        parts.append(f"dernier budget indiqué : {last('budget')}")
    if last("travelers"):
        parts.append(f"voyageurs : {last('travelers')}")
    return " ; ".join(parts)
