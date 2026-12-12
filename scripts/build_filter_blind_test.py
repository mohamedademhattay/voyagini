"""Test AVEUGLE du filtre voyage / hors voyage (créé le 12/12, après tous les réglages du filtre).

Pourquoi : le test de pièges (style test_hardneg) a servi à choisir la fusion 50 / 50 ; il n'est plus aveugle.
Ce jeu-ci est généré une seule fois, mesuré une seule fois, et RIEN n'est réglé dessus.

- Générateur : Gemini (famille absente du train, comme le test des intentions), consigne DIFFÉRENTE de celle
  des pièges existants (scénarios de vie, pas de liste de sujets imposée).
- Deux côtés, 20 messages par langue et par côté (fr, en, ar, tn_ar, tn_lat) :
  * hors_voyage : vocabulaire proche du voyage (voiture, hôtel, billet, louer, ville...) mais but sans rapport ;
  * voyage : vraies demandes de voyage qui emploient les mêmes mots.
- Anti-fuite : tout message trop proche d'un exemple d'entraînement ou de validation (cosinus n-grammes de
  caractères >= 0,9) est retiré ; le nombre retiré est publié.

    python scripts/build_filter_blind_test.py              (test aveugle n° 1)
    python scripts/build_filter_blind_test.py --version 2  (n° 2, créé et figé AVANT la correction du 12/12 soir,
                                                           consigne qui contient la règle d'étiquetage)
Sorties : data/v2/filter_blind[2]/*.json (réponses brutes), data/v2/filter_blind_test[2].tsv
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_V2  # noqa: E402
from src.llm import LLMClient, LLMError, load_env  # noqa: E402
from src.text_utils import normalize_text  # noqa: E402

RAW = DATA_V2 / "filter_blind"
OUT = DATA_V2 / "filter_blind_test.tsv"
LANGS = {
    "fr": "français", "en": "anglais", "ar": "arabe standard moderne, en caractères arabes",
    "tn_ar": "dialecte tunisien (derja) en caractères arabes",
    "tn_lat": "dialecte tunisien en lettres latines (arabizi, avec les chiffres 3, 7, 9, 5)",
}
SIDES = {
    "hors_voyage": ("Imagine 20 personnes différentes vivant en Tunisie ou ailleurs, chacune avec un souci du quotidien "
                    "qui N'EST PAS un voyage ni des vacances (achat, vente, logement où l'on vit, travail, études, santé, "
                    "papiers administratifs, réparations, sport, commerce...). Chacune écrit par erreur à une agence de "
                    "voyage, avec des mots qui font penser au voyage (voiture, hôtel, billet, louer, réserver, aéroport, "
                    "un nom de ville)."),
    "voyage": ("Imagine 20 clients différents d'une agence de voyage tunisienne. Chacun a un vrai projet de voyage, de "
               "séjour ou de déplacement (vacances, week-end, voyage d'affaires, visite de famille...) et l'écrit avec "
               "des mots du quotidien qu'on pourrait aussi employer hors voyage (acheter, louer, voiture, appartement, "
               "maison, travail, billet, un nom de ville)."),
}
RULE = ("Règle : est un VOYAGE toute demande qu'une agence de voyage traite (billet de transport vers une autre ville "
        "ou un autre pays, hôtel ou location pour quelques nuits, séjour, circuit, visa), QUEL QUE SOIT LE MOTIF (travail, "
        "santé, études, famille, commerce). N'est PAS un voyage : acheter ou vendre (voiture, maison, terrain), un "
        "logement où l'on vit, un service sur place (médecin, garage, salle, administration), un emploi, des études "
        "sans déplacement.")
SIDES_V2 = {
    "hors_voyage": ("Imagine 20 personnes qui écrivent par erreur à une agence de voyage pour un besoin qui N'EST PAS un "
                    "voyage selon la règle ci-dessous, en employant des mots du voyage (voiture, hôtel, billet, louer, "
                    "réserver, une ville) ou du travail (emploi, stage, entretien) sans aucun déplacement."),
    "voyage": ("Imagine 20 clients avec un vrai VOYAGE selon la règle ci-dessous, dont la moitié au moins pour un motif "
               "non touristique (travail, entretien d'embauche, stage, études, santé, démarche, famille) et le reste "
               "pour des vacances, avec des mots du quotidien (acheter un billet, louer, voiture, appartement)."),
}
PROMPT = """{scenario}
Écris le message de chacun, en {lang}, comme sur un téléphone : longueurs variées, quelques fautes, pas de numérotation.
Le but (voyage ou non) doit être clair pour un humain.
Réponds UNIQUEMENT avec ce JSON : {{"items": ["message 1", "message 2", ...]}}"""


def main():
    global RAW, OUT, SIDES, PROMPT
    if "--version" in sys.argv and sys.argv[sys.argv.index("--version") + 1] == "2":
        RAW, OUT, SIDES = DATA_V2 / "filter_blind2", DATA_V2 / "filter_blind_test2.tsv", SIDES_V2
        PROMPT = PROMPT.replace("{scenario}", "{scenario}\n" + RULE)
    load_env()
    client = LLMClient("gemini", timeout=120)
    if not client.is_configured:
        sys.exit("Gemini non configuré (GEMINI_API_KEY absente de .env).")
    RAW.mkdir(parents=True, exist_ok=True)
    for side, scenario in SIDES.items():
        for lang, spec in LANGS.items():
            path = RAW / f"gemini__{side}__{lang}.json"
            if path.exists():
                continue
            prompt = PROMPT.format(scenario=scenario, lang=spec)
            for attempt in range(6):
                try:
                    text = client.chat([{"role": "user", "content": prompt}], temperature=1.0, max_tokens=4000,
                                       extra={"response_format": {"type": "json_object"}})
                    items = json.loads(text[text.find("{"):text.rfind("}") + 1])["items"]
                    break
                except (LLMError, ValueError, KeyError) as e:
                    print(f"  ! {path.stem} : {str(e)[:200]}", flush=True)
                    time.sleep(10 * (attempt + 1))
            else:
                sys.exit(f"échec : {path.stem}")
            path.write_text(json.dumps({"provider": "gemini", "model": client.model, "side": side, "language": lang,
                                        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                        "prompt": prompt, "items": items}, ensure_ascii=False, indent=1),
                            encoding="utf-8")
            print(f"{path.stem} : {len(items)} messages", flush=True)
            time.sleep(2)

    rows = []
    for f in sorted(RAW.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rows += [{"text": t.strip(), "language": d["language"], "label": d["side"], "generator": f"gemini:{d['model']}"}
                 for t in d["items"] if isinstance(t, str) and t.strip()]
    df = pd.DataFrame(rows).drop_duplicates("text")
    # anti-fuite contre train + validation
    data = pd.read_csv(DATA_V2 / "dataset_v2.csv", keep_default_na=False)
    seen = list(data[data.split.isin(["train", "validation"])].text)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), preprocessor=normalize_text, sublinear_tf=True)
    vec.fit(seen + list(df.text))
    S = vec.transform(list(df.text))
    sims = []
    for i in range(0, len(seen), 4000):
        sims.append((S @ vec.transform(seen[i:i + 4000]).T).max(axis=1).toarray().ravel())
    df["max_sim_train"] = pd.concat([pd.Series(s) for s in sims], axis=1).max(axis=1).values
    leak = df.max_sim_train >= 0.9
    print(f"retirés pour proximité avec le train/validation : {int(leak.sum())}")
    df = df[~leak]
    df.to_csv(OUT, sep="\t", index=False, encoding="utf-8")
    print(df.groupby(["label", "language"]).size().to_string())


if __name__ == "__main__":
    main()
