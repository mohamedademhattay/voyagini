"""Import des documents RÉELS de l'agence dans la base documentaire du RAG.

Formats : .md, .txt, .docx (lu directement : un .docx est une archive zip contenant du XML), .pdf (pypdf).
Chaque document est converti en Markdown dans data/kb/agence/ avec un en-tête (type « agence »), puis l'index
est reconstruit. En recherche, les documents de l'agence passent AVANT les documents fictifs de démonstration
(data/kb/agence_demo/), que l'on peut aussi désactiver.
"""
import io
import re
import zipfile
from datetime import date
from xml.etree import ElementTree

from .config import KB_DIR

AGENCY_DIR = KB_DIR / "agence"
DEMO_DIR = KB_DIR / "agence_demo"
DISABLED_DIR = KB_DIR / "_desactive"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def docx_text(data):
    """Texte d'un .docx : un paragraphe par ligne ; les styles « Titre » deviennent des titres Markdown."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ElementTree.fromstring(z.read("word/document.xml"))
    lines = []
    for p in root.iter(W + "p"):
        text = "".join(t.text or "" for t in p.iter(W + "t")).strip()
        if not text:
            continue
        style = p.find(f"{W}pPr/{W}pStyle")
        level = re.match(r"(?:Heading|Titre|heading|titre)\s?(\d)", style.get(W + "val", "") if style is not None else "")
        lines.append(f"{'#' * min(3, int(level.group(1)) + 1)} {text}" if level else text)
    return "\n\n".join(lines)


def pdf_text(data):
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ValueError("lecture des PDF : installer pypdf (pip install pypdf)") from e
    pages = [p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages]
    text = "\n\n".join(p.strip() for p in pages if p.strip())
    if not text:
        raise ValueError("PDF sans texte extractible (document scanné ?)")
    return text


def to_markdown(name, data):
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext in ("md", "txt"):
        return data.decode("utf-8", "replace")
    if ext == "docx":
        return docx_text(data)
    if ext == "pdf":
        return pdf_text(data)
    raise ValueError(f"format non pris en charge : .{ext} (accepté : .md, .txt, .docx, .pdf)")


def import_document(name, data, base=None):
    """Enregistre le document converti ; renvoie le chemin créé. Ne reconstruit PAS l'index (voir rebuild())."""
    folder = (base or KB_DIR) / "agence"
    folder.mkdir(parents=True, exist_ok=True)
    body = to_markdown(name, data).strip()
    if len(body.split()) < 5:
        raise ValueError("document vide ou presque")
    title = re.sub(r"[_-]+", " ", name.rsplit(".", 1)[0]).strip()
    if not body.startswith("#"):
        body = f"# {title}\n\n{body}"
    slug = re.sub(r"\W+", "_", title.casefold()).strip("_")[:60] or "document"
    path = folder / f"{slug}.md"
    path.write_text(f"---\ntitle: {title}\nsource: Document de l'agence ({name})\ntype: agence\n"
                    f"retrieved: {date.today().isoformat()}\n---\n{body}\n", encoding="utf-8")
    return path


def set_demo_enabled(enabled):
    """Active ou désactive les documents fictifs de démonstration (déplacés hors de la base, pas supprimés)."""
    import logging
    logging.getLogger("voyagini.kb").warning("documents fictifs de démonstration %s", "activés" if enabled else "désactivés")
    src, dst = (DISABLED_DIR / "agence_demo", DEMO_DIR) if enabled else (DEMO_DIR, DISABLED_DIR / "agence_demo")
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)


def demo_enabled():
    return DEMO_DIR.exists()


def list_documents():
    from .rag import read_doc
    return [read_doc(p)[0] for p in sorted(KB_DIR.glob("*/*.md")) if not p.parent.name.startswith("_")]


def rebuild():
    from .rag import build_index
    return build_index()
