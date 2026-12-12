"""Vérification des étiquettes du test aveugle du filtre (data/v2/filter_blind_test.tsv).

Les étiquettes proposées par Gemini sont souvent fausses (ex. « hors voyage » pour un billet d'avion vers
Istanbul pour une opération, ou une chambre d'hôtel à Gabès pour un stage). Chaque message a donc été relu
UN PAR UN (par l'assistant Claude, PAS par un humain) avec une règle fixée AVANT toute mesure :

- voyage : toute demande qu'une agence de voyage traite : transport vers un autre lieu, hébergement temporaire
  (hôtel, location de vacances, séjour), séjour organisé, documents de voyage... QUEL QUE SOIT LE MOTIF
  (travail, santé, famille, commerce) ;
- hors voyage : aucun déplacement ni hébergement temporaire : achat / vente (voiture, maison, terrain),
  logement où l'on vit, service local (médecin, garage, salle, terrain de foot, administration), commerce...
- retiré (ambigu) : un humain hésiterait (ex. louer une voiture pour aller travailler pendant une panne,
  taxi local vers une pharmacie, faux numéro).
La langue est corrigée d'après l'alphabet et la langue réelle (ex. arabizi rangé par Gemini en « tn_ar »).
Une vérification humaine reste recommandée (docs/GUIDE_ANNOTATION.md).

    python scripts/verify_filter_blind_test.py              (test aveugle n° 1)
    python scripts/verify_filter_blind_test.py --version 2  (n° 2 ; même règle ; dialecte marocain -> « ar_ma »)
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_V2  # noqa: E402

PATH = DATA_V2 / "filter_blind_test.tsv"
# index de ligne (ordre de build_filter_blind_test.py) -> décision ; absent = étiquette de Gemini confirmée
RELABEL_VOYAGE = {1, 2, 20, 22, 32, 40, 41, 43, 46, 50, 54, 57, 59, 61, 63, 67, 79, 80, 82, 83, 85, 86, 87, 88, 89,
                  90, 92, 93, 94, 95, 96, 97, 98, 99}
RELABEL_HORS = {149, 156, 160, 164, 169, 171, 176}
DROP = {4, 25, 48, 49, 51, 52, 53, 58, 64, 65, 69, 72, 81, 84, 91, 131, 150, 192, 195}
FRENCH_IN_EN = {22, 24, 27, 29, 32, 36}  # messages en français rangés en « en »
V2 = {  # test aveugle n° 2 (même règle, relu le 12/12 avant tout réentraînement)
    "voyage": {7, 27, 37, 67, 71, 79, 82},
    "hors": {165, 168, 171, 172, 175, 177},
    "drop": {20, 23, 24, 25, 33, 39, 44, 47, 62, 65, 73, 77, 78, 80, 83, 99},
    "fr_in_en": set(),
}
MOROCCAN = r"بغيت|bghit|عafakom|3afakom|aafakom|ديال|dyal|كتقدموا|ف الكراج|ندير|ستاد|ذيك|tskr|tskhr"


def main():
    global PATH, RELABEL_VOYAGE, RELABEL_HORS, DROP, FRENCH_IN_EN
    v2 = "--version" in sys.argv and sys.argv[sys.argv.index("--version") + 1] == "2"
    if v2:
        PATH = DATA_V2 / "filter_blind_test2.tsv"
        RELABEL_VOYAGE, RELABEL_HORS, DROP, FRENCH_IN_EN = V2["voyage"], V2["hors"], V2["drop"], V2["fr_in_en"]
    df = pd.read_csv(PATH, sep="\t", keep_default_na=False)
    if "label_gemini" in df.columns:
        sys.exit("déjà vérifié")
    assert len(df) == 200, "l'ordre des lignes doit être celui de build_filter_blind_test.py"
    df["label_gemini"] = df.label
    df.loc[list(RELABEL_VOYAGE), "label"] = "voyage"
    df.loc[list(RELABEL_HORS), "label"] = "hors_voyage"
    df["language_gemini"] = df.language
    df.loc[list(FRENCH_IN_EN), "language"] = "fr"
    latin = df.text.map(lambda t: len(re.findall(r"[A-Za-z]", t)) > len(re.findall(r"[؀-ۿ]", t)))
    if v2:  # messages « ar » de Gemini écrits en dialecte marocain : rangés à part
        df.loc[(df.language == "ar") & df.text.str.contains(MOROCCAN, case=False), "language"] = "ar_ma"
    df.loc[latin & df.language.isin(["ar", "tn_ar"]), "language"] = "tn_lat"
    df["verifie_par"] = "assistant (Claude), règle du docstring de scripts/verify_filter_blind_test.py"
    df = df.drop(index=list(DROP))
    df.to_csv(PATH, sep="\t", index=False, encoding="utf-8")
    print(f"{len(df)} messages gardés, {len(DROP)} retirés ; étiquette changée : "
          f"{int((df.label != df.label_gemini).sum())}")
    print(df.groupby(["label", "language"]).size().to_string())


if __name__ == "__main__":
    main()
