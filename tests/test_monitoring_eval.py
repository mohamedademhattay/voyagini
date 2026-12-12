"""Tableau de bord (journaux) et rapport d'évaluation humaine. Sans réseau."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.human_eval_report import report, weighted_kappa  # noqa: E402
from src import monitoring as M  # noqa: E402

LOG = """2026-12-11 10:34:08,834 INFO voyagini.api : Wikipedia cache https://fr.wikipedia.org/w/api.php
2026-12-11 10:34:09,322 INFO voyagini.api : Wikipedia GET https://fr.wikipedia.org/w/api.php 470 ms
2026-12-11 10:34:11,122 INFO voyagini.chat : lang=fr intent=destination_recommendation (modèle) mode=Groq (gratuit, rapide) · openai/gpt-oss-120b 3328 ms
2026-12-11 10:35:00,000 INFO voyagini.chat : lang=tn_lat intent=hotel_search (contexte) mode=hors-ligne 24 ms
2026-12-11 10:36:00,000 INFO voyagini.chat : lang=fr intent=flight_booking (modèle) mode=demande de précision (modèle peu sûr) 30 ms
2026-12-11 10:36:01,000 WARNING voyagini.chat : chiffres non sourcés dans la réponse du LLM : ['350 €']
"""


def test_log_parsing_and_summary(tmp_path):
    p = tmp_path / "voyagini.log"
    p.write_text(LOG, encoding="utf-8")
    (tmp_path / "handoff.jsonl").write_text(json.dumps({"a": 1}) + "\n", encoding="utf-8")
    chats, apis, warns = M.read_logs([p])
    assert list(chats["family"]) == ["LLM", "hors-ligne", "demande de précision"] and warns == 1
    k = M.summary(chats, apis, warns, M.activity(tmp_path))
    assert k["messages"] == 3 and k["handoffs"] == 1 and k["cache_hit_rate"] == 0.5
    assert k["clarification_rate"] == round(1 / 3, 3) and k["context_rate"] == round(1 / 3, 3)


def test_human_eval_report_and_agreement():
    rows = []
    for i, (a, b) in enumerate([(5, 5), (4, 3), (2, 2), (1, 3), (4, 4)]):
        for ev, note in (("A", a), ("B", b)):
            rows.append({"query": f"q{i}", "language": "fr", "type": "voyage", "note": note, "evaluator": ev,
                         "timestamp": "2026-12-11T10:00:00"})
    r = report(pd.DataFrame(rows))
    assert r["n_notes"] == 10 and r["agreement"]["n_common"] == 5
    assert r["agreement"]["exact"] == 0.6 and r["agreement"]["within_1"] == 0.8
    assert weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0


def test_human_eval_sheets_are_imported(tmp_path, monkeypatch):
    """Fiches remplies dans un tableur (kit d'évaluation) : lues, notes vides ignorées, accord calculé."""
    import evaluation.human_eval_report as H
    head = "id;message;langue;type;reponse_voyagini;mode;note;commentaire\n"
    (tmp_path / "notes_amira.csv").write_text(head + "1;vol Rome;fr;vol;r;m;4;\n2;météo;fr;météo;r;m;5;\n3;x;fr;t;r;m;;\n",
                                             encoding="utf-8-sig")
    (tmp_path / "notes_sami.csv").write_text(head + "1;vol Rome;fr;vol;r;m;3;\n2;météo;fr;météo;r;m;5;ok\n",
                                            encoding="utf-8-sig")
    monkeypatch.setattr(H, "FICHES", tmp_path)
    d = H.load_sheets()
    assert len(d) == 4 and set(d.evaluator) == {"amira", "sami"}
    out = H.report(d)
    assert out["agreement"]["n_common"] == 2 and out["agreement"]["within_1"] == 1.0
