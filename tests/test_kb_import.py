"""Import des documents de l'agence (RAG) : .md, .docx, .pdf ; documents fictifs désactivables. Sans réseau."""
import io
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import kb_import as K  # noqa: E402

DOC_XML = ('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
           '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Politique d\'annulation</w:t></w:r></w:p>'
           '<w:p><w:r><w:t>Annulation gratuite jusqu\'à 30 jours avant le départ, </w:t></w:r>'
           '<w:r><w:t>sur demande écrite.</w:t></w:r></w:p></w:body></w:document>')


def make_docx():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", DOC_XML)
    return buf.getvalue()


def make_pdf(text):
    """PDF minimal d'une page contenant `text` (police standard Helvetica)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


def test_docx_headings_and_text():
    md = K.to_markdown("conditions.docx", make_docx())
    assert md.startswith("## Politique d'annulation") and "jusqu'à 30 jours avant le départ, sur demande" in md


def test_pdf_text():
    pytest.importorskip("pypdf")
    assert "Acompte de 30 pour cent" in K.to_markdown("offre.pdf", make_pdf("Acompte de 30 pour cent a la reservation"))


def test_import_writes_agency_document(tmp_path):
    path = K.import_document("Conditions_generales.docx", make_docx(), base=tmp_path)
    text = path.read_text(encoding="utf-8")
    assert path.parent.name == "agence" and "type: agence" in text and "title: Conditions generales" in text
    with pytest.raises(ValueError):
        K.import_document("image.png", b"...", base=tmp_path)


def test_demo_documents_can_be_disabled(tmp_path, monkeypatch):
    demo = tmp_path / "agence_demo"
    demo.mkdir()
    (demo / "a.md").write_text("---\ntitle: A\ntype: agence_demo\n---\n# A\n\ntexte", encoding="utf-8")
    monkeypatch.setattr(K, "DEMO_DIR", demo)
    monkeypatch.setattr(K, "DISABLED_DIR", tmp_path / "_desactive")
    K.set_demo_enabled(False)
    assert not K.demo_enabled() and (tmp_path / "_desactive" / "agence_demo" / "a.md").exists()
    K.set_demo_enabled(True)
    assert K.demo_enabled()
