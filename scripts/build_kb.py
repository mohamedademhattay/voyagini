"""Collecte de la base documentaire du RAG, puis construction de l'index vectoriel.

Sources (provenance écrite dans l'en-tête de chaque fichier) :
- Wikivoyage (fr) : un guide par destination — licence CC BY-SA, https://fr.wikivoyage.org ;
- Wikipedia (en) « Visa requirements for Tunisian citizens » : une fiche par pays — CC BY-SA ;
  à vérifier auprès de l'ambassade (règles changeantes) ;
- data/kb/agence_demo/ : documents de l'agence de démonstration (fictifs, écrits à la main, sans prix).

    python scripts/build_kb.py            # collecte + index
    python scripts/build_kb.py --index    # index seulement (documents déjà présents)
"""
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import KB_DIR, USER_AGENT  # noqa: E402

DESTINATIONS = [
    "Tunisie", "Tunis", "Djerba", "Sousse", "Hammamet", "Tozeur", "Douz", "Tabarka", "Kairouan", "Monastir",
    "Mahdia", "Sfax", "Bizerte", "Nabeul", "Tataouine", "Matmata", "Sidi Bou Saïd", "Carthage", "El Jem",
    "Kélibia", "Gabès", "Paris", "Istanbul", "Rome", "Barcelone", "Dubaï", "Le Caire", "Marrakech", "Londres",
    "Antalya", "Cappadoce", "Lisbonne", "Prague", "Athènes", "Malte", "Charm el-Cheikh", "Kuala Lumpur",
    "Bangkok", "Médine", "La Mecque", "Madrid", "Berlin", "Amsterdam", "Bruxelles", "Genève", "Montréal",
]
SKIP_SECTIONS = re.compile(r"^(Parler|Communiquer|Lexique|Aller plus loin|Bibliographie|Liens|Annexes)", re.I)
VISA_PAGE = "Visa_requirements_for_Tunisian_citizens"


def get_json(url, params, tries=4):
    """GET JSON en respectant la limite de débit de Wikimedia (en-tête Retry-After sur HTTP 429)."""
    req = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 (URL fixe)
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code != 429 or k == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After", "30")) + 2
            print(f"    limite de débit Wikimedia : pause {wait} s", flush=True)
            time.sleep(wait)


def header(**kw):
    return "---\n" + "\n".join(f"{k}: {v}" for k, v in kw.items()) + "\n---\n"


def wikivoyage(title):
    d = get_json("https://fr.wikivoyage.org/w/api.php", {
        "action": "query", "prop": "extracts|info", "explaintext": 1, "redirects": 1, "titles": title,
        "inprop": "url", "format": "json", "formatversion": 2, "exsectionformat": "wiki"})
    page = d["query"]["pages"][0]
    text = page.get("extract", "")
    if not text:
        return None
    # sections « == Titre == » -> « ## Titre » ; on retire les sections peu utiles (lexique...)
    parts, out = re.split(r"\n(=+) (.+?) =+\n", "\n" + text), []
    out.append(parts[0].strip())
    for i in range(1, len(parts) - 2, 3):
        level, title_s, body = len(parts[i]), parts[i + 1].strip(), parts[i + 2].strip()
        if SKIP_SECTIONS.match(title_s) or not body:
            continue
        out.append(f"{'#' * min(level, 3)} {title_s}\n\n{body}")
    md = "\n\n".join(out)
    words = md.split(" ")
    md = " ".join(words[:7000])  # les guides des grandes villes sont très longs
    return header(title=page["title"], source="Wikivoyage (fr)", url=page.get("fullurl", ""),
                  licence="CC BY-SA 4.0", type="wikivoyage", retrieved=date.today().isoformat()) + \
        f"# {page['title']}\n\n{md}\n"


def clean_wikitext(s):
    s = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", s, flags=re.S)
    s = re.sub(r"\{\{(?:yes|no|yes2|yes-no|partial|sort|nowrap|small)[^|}]*\|([^}]*)\}\}", r"\1", s)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"'''?|<[^>]+>", "", s)
    return re.sub(r"[ \t]+", " ", s).strip()


def visa_docs():
    d = get_json("https://en.wikipedia.org/w/api.php", {"action": "parse", "page": VISA_PAGE, "prop": "wikitext|revid",
                                                        "format": "json", "formatversion": 2})
    wt, revid = d["parse"]["wikitext"], d["parse"]["revid"]
    table = wt.split("==Visa requirements==", 1)[1].split("\n|}", 1)[0]
    lines = []
    for row in table.split("\n|-")[1:]:
        cells = [c.strip() for c in re.split(r"\n\|(?!\|)", "\n" + row.strip()) if c.strip()]
        m = re.search(r"\{\{flag\|([^}|]+)", cells[0]) if cells else None
        if not m or len(cells) < 2:
            continue
        country = m.group(1).strip()
        req = clean_wikitext(cells[1])
        stay = clean_wikitext(cells[2]) if len(cells) > 2 else ""
        notes = clean_wikitext(cells[3]) if len(cells) > 3 else ""
        notes = re.sub(r"\n\*\s*", " • ", "\n" + notes).strip(" •")[:600]
        lines.append(f"## {country}\n\nVisa requirement for Tunisian citizens (ordinary passport) travelling to "
                     f"{country}: {req}." + (f" Allowed stay: {stay}." if stay else "") +
                     (f" Notes: {notes}" if notes else ""))
    url = f"https://en.wikipedia.org/w/index.php?title={VISA_PAGE}&oldid={revid}"
    return header(title="Visa requirements for Tunisian citizens", source="Wikipedia (en), à vérifier auprès de "
                  "l'ambassade ou du consulat", url=url, licence="CC BY-SA 4.0", type="visa",
                  retrieved=date.today().isoformat()) + \
        "# Visa requirements for Tunisian citizens\n\n" + "\n\n".join(lines) + "\n", len(lines)


def main():
    if "--index" not in sys.argv:
        (KB_DIR / "wikivoyage").mkdir(parents=True, exist_ok=True)
        (KB_DIR / "visas").mkdir(parents=True, exist_ok=True)
        for t in DESTINATIONS:
            name = re.sub(r"\W+", "_", t).strip("_").lower()
            if (KB_DIR / "wikivoyage" / f"{name}.md").exists():
                continue
            try:
                md = wikivoyage(t)
            except Exception as e:  # réseau, page absente
                print(f"  ! {t} : {e}")
                continue
            if md:
                (KB_DIR / "wikivoyage" / f"{name}.md").write_text(md, encoding="utf-8")
                print(f"  wikivoyage {t} : {len(md.split())} mots")
            else:
                print(f"  ! {t} : page introuvable")
            time.sleep(3)
        visa_path = KB_DIR / "visas" / "visas_citoyens_tunisiens.md"
        if not visa_path.exists():
            md, n = visa_docs()
            visa_path.write_text(md, encoding="utf-8")
            print(f"  visas : {n} pays")
    from src.rag import build_index
    print("Index :", build_index(), "segments")


if __name__ == "__main__":
    main()
