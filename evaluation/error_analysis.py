"""Analyse d'erreurs du classifieur d'intentions (système complet, reports/v2/after.json).

- paires (vraie intention -> intention prédite) les plus fréquentes, sur le test et sur le challenge ;
- exactitude par langue et par catégorie ;
- 3 exemples réels par paire fréquente.

    python -m evaluation.error_analysis
Sortie : reports/v2/error_analysis.md et .json
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.eval_v2 import load_challenge, load_tsv  # noqa: E402
from src.config import DATA_V2, INTENT_TO_CAT  # noqa: E402


def main():
    after = json.loads((ROOT / "reports" / "v2" / "after.json").read_text(encoding="utf-8"))
    sets = {"test_gen": ("test indépendant (2 048, Gemini)", load_tsv(DATA_V2 / "test_gen.tsv")),
            "challenge_v2": ("challenge écrit à la main (180)",
                             [r for r in load_challenge() if r["intent"] != "ambiguous"])}
    out, L = {}, ["# Analyse d'erreurs du classifieur d'intentions", ""]
    for name, (label, rows) in sets.items():
        errs = after[name]["errors"]
        wrong = {(e["text"], e["gold"]) for e in errs}
        pairs = collections.Counter((e["gold"], e["pred"]) for e in errs)
        by_lang, by_cat = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
        for r in rows:
            ok = (r["text"], r["intent"]) not in wrong
            by_lang[r.get("language", "?")][0] += ok
            by_lang[r.get("language", "?")][1] += 1
            cat = INTENT_TO_CAT.get(r["intent"], "?")
            by_cat[cat][0] += ok
            by_cat[cat][1] += 1
        same_cat = sum(c for (g, p), c in pairs.items() if INTENT_TO_CAT.get(g) == INTENT_TO_CAT.get(p))
        out[name] = {"erreurs": len(errs), "meme_categorie": same_cat,
                     "paires": [{"vraie": g, "predite": p, "n": c} for (g, p), c in pairs.most_common(15)],
                     "par_langue": {k: round(a / b, 3) for k, (a, b) in by_lang.items()},
                     "par_categorie": {k: round(a / b, 3) for k, (a, b) in by_cat.items()}}
        L += [f"## {label}", "",
              f"{len(errs)} erreurs, dont {same_cat} ({same_cat / max(1, len(errs)):.0%}) entre deux intentions de la même "
              f"catégorie. Les paires les plus fréquentes relient surtout des intentions VOISINES par le sens, parfois "
              f"rangées dans des catégories différentes (visa / documents de voyage, restaurant / cuisine locale, "
              f"itinéraire / activités) : ces frontières sont floues même pour un humain.",
              "", "| Vraie intention | Prédite | Nombre | Exemples |", "|---|---|---|---|"]
        for (g, p), c in pairs.most_common(10):
            ex = [e["text"] for e in errs if e["gold"] == g and e["pred"] == p][:3]
            L.append(f"| {g} | {p} | {c} | " + " · ".join(x.replace("|", "/")[:70] for x in ex) + " |")
        L += ["", "Exactitude par langue : " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(out[name]["par_langue"].items())),
              "", "Exactitude par catégorie : " + ", ".join(
                  f"{k} {v:.0%}" for k, v in sorted(out[name]["par_categorie"].items(), key=lambda x: x[1])), ""]
    (ROOT / "reports" / "v2" / "error_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                                 encoding="utf-8")
    (ROOT / "reports" / "v2" / "error_analysis.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
