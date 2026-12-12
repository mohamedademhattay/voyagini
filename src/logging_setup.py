"""Journalisation centralisée : logs/voyagini.log (rotation 1 Mo x 3) + console pour les avertissements.

Ce qui est journalisé : intention, langue, mode de réponse, latence, appels API (URL sans clé, durée,
cache). Jamais les clés API ; le texte des messages n'est pas écrit dans le journal.
Niveau réglable dans .env : LOG_LEVEL=INFO (ou DEBUG, WARNING).
"""
import logging
import os
from logging.handlers import RotatingFileHandler

from .config import ROOT

_DONE = False


def setup_logging():
    global _DONE
    if _DONE:
        return
    (ROOT / "logs").mkdir(exist_ok=True)
    root = logging.getLogger("voyagini")
    root.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
    fh = RotatingFileHandler(ROOT / "logs" / "voyagini.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s : %(message)s"))
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    root.addHandler(fh)
    root.addHandler(ch)
    _DONE = True
