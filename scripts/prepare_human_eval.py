"""Kit d'évaluation humaine : fiche à noter dans un tableur (Excel, LibreOffice, Google Sheets).

Le script fait répondre Voyagini (vrai pipeline, vraies API, LLM configuré dans .env) à 50 messages variés
(5 langues, toutes les catégories, pièges hors voyage, suites de conversation) et écrit une fiche :
evaluation/fiches/fiche_a_noter.csv  (colonnes : id, message, langue, type, reponse_voyagini, note, commentaire)

Chaque évaluateur (au moins DEUX personnes, qui ne se concertent pas) copie la fiche en
evaluation/fiches/notes_<prenom>.csv, met une note de 1 à 5 dans la colonne « note » (grille dans
docs/KIT_EVALUATION_HUMAINE.md), puis :  python -m evaluation.human_eval_report
Le script ne produit AUCUNE note : les notes viennent uniquement des personnes.

    python scripts/prepare_human_eval.py
"""
import copy
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.dialogue import DialogueState  # noqa: E402
from src.llm import LLMClient, fallback_clients, load_env  # noqa: E402
from src.pipeline import TravelAgentPipeline  # noqa: E402
from src.rag import Retriever  # noqa: E402
from src.responder import Voyagini  # noqa: E402

OUT = ROOT / "evaluation" / "fiches" / "fiche_a_noter.csv"
# (message, langue, type) ; les lignes « suite » continuent la conversation de la ligne précédente
MESSAGES = [
    ("Je voudrais réserver un vol Tunis Rome pour le 3 mars, nous sommes 2 adultes", "fr", "vol"),
    ("suite: et le retour le 10 mars", "fr", "suite de conversation"),
    ("Quel temps fait-il en ce moment à Djerba ?", "fr", "météo"),
    ("Combien font 250 euros en dinars tunisiens ?", "fr", "change"),
    ("Est-ce qu'un Tunisien a besoin d'un visa pour la Turquie ?", "fr", "visa"),
    ("Je cherche un hôtel 4 étoiles à Hammamet près de la mer", "fr", "hôtel"),
    ("Propose-moi une destination pas chère en avril pour une famille", "fr", "recommandation"),
    ("Je veux annuler ma réservation d'hôtel", "fr", "réservation / annulation"),
    ("Je veux acheter une voiture d'occasion à Sfax", "fr", "hors voyage (piège)"),
    ("Donne-moi la recette de la chakchouka", "fr", "hors voyage"),
    ("I need a hotel in Sousse for 3 nights next weekend", "en", "hôtel"),
    ("What's the weather forecast for Tozeur this week?", "en", "météo"),
    ("How much is 100 dollars in Tunisian dinars?", "en", "change"),
    ("Do I need a visa to visit Tunisia with a French passport?", "en", "visa"),
    ("Can you plan a 5-day itinerary in the south of Tunisia?", "en", "itinéraire"),
    ("I want to rent a car at Monastir airport", "en", "location de voiture"),
    ("I need a train ticket to Tunis for a job interview on Monday", "en", "voyage d'affaires"),
    ("I'm looking for a job at a hotel in Hammamet", "en", "hors voyage (piège)"),
    ("Can I talk to a human agent please?", "en", "conseiller"),
    ("Who won the football match yesterday?", "en", "hors voyage"),
    ("أريد حجز رحلة إلى إسطنبول في الصيف لشخصين", "ar", "vol"),
    ("ما هو الطقس في الحمامات اليوم؟", "ar", "météo"),
    ("كم يساوي 100 يورو بالدينار التونسي؟", "ar", "change"),
    ("هل يحتاج التونسي إلى تأشيرة لدخول كندا؟", "ar", "visa"),
    ("أبحث عن فندق في توزر قريب من الواحة", "ar", "hôtel"),
    ("ما هي أفضل الأنشطة السياحية في جربة؟", "ar", "activités"),
    ("أريد شراء شقة في سوسة", "ar", "hors voyage (piège)"),
    ("ما هي عاصمة اليابان؟", "ar", "hors voyage"),
    ("نحب نمشي لجربة في أوت مع العايلة", "tn_ar", "recommandation / séjour"),
    ("suite: عندنا 2000 دينار", "tn_ar", "suite de conversation"),
    ("شنوة الطقس في صفاقس توا؟", "tn_ar", "météo"),
    ("قداش يساوي اليورو بالدينار اليوم؟", "tn_ar", "change"),
    ("فما سيركوي في الصحراء من دوز؟", "tn_ar", "circuit"),
    ("نحب نكري كرهبة في المنستير جمعة", "tn_ar", "location de voiture"),
    ("نحب نشري كرهبة مستعملة", "tn_ar", "hors voyage (piège)"),
    ("نحب نحكي مع واحد من الوكالة", "tn_ar", "conseiller"),
    ("Nheb nemchi l Djerba fi décembre", "tn_lat", "séjour"),
    ("suite: 9adech el prix mta3 hotel 4 etoiles?", "tn_lat", "suite de conversation"),
    ("Kifech el meteo taw fi Sousse?", "tn_lat", "météo"),
    ("100 euro b9adech bel dinar?", "tn_lat", "change"),
    ("nheb nekri karhba fi sousse lel weekend", "tn_lat", "location de voiture"),
    ("nheb nechri karhba min souk bahdha sousse", "tn_lat", "hors voyage (piège)"),
    ("nheb nechri ghala min hotel fi sousse", "tn_lat", "hors voyage (piège)"),
    ("3andkom voyage organisé l Turquie?", "tn_lat", "voyage organisé"),
    ("n7eb nemchi l Paris l stage mte3i, chnowa el papiers?", "tn_lat", "documents / voyage d'études"),
    ("Salam, chkoun ynajem y3aweni?", "tn_lat", "salutation"),
    ("Merci barcha, bslama", "tn_lat", "remerciement"),
    ("Je veux un vol pour Paris pour le boulot lundi prochain", "fr", "voyage d'affaires"),
    ("Hôtel pas cher à Tunis près de l'hôpital Charles Nicolle pour 2 nuits, ma mère se fait opérer", "fr", "voyage santé"),
    ("Je cherche un stage dans une agence de voyage à Tunis", "fr", "hors voyage (piège)"),
]


def main():
    load_env()
    from src.hotels import load as load_hotels
    llm = LLMClient("groq")
    fallbacks = fallback_clients("groq", llm.model)  # comme l'interface : gpt-oss-120b, puis 20b, puis Gemini
    pipe = TravelAgentPipeline.load()
    try:
        retriever = Retriever()
    except Exception:  # noqa: BLE001  index absent : réponses sans RAG
        retriever = None
    try:
        hotels, _ = load_hotels()
    except Exception:  # noqa: BLE001
        hotels = None
    bot = Voyagini(pipe, llm, hotels=hotels, fallbacks=fallbacks, retriever=retriever)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    state, history, rows = DialogueState(), [], []
    for i, (msg, lang, typ) in enumerate(MESSAGES, 1):
        if msg.startswith("suite: "):
            msg = msg[len("suite: "):]
        else:
            state, history = DialogueState(), []
        before = copy.deepcopy(state)
        r = bot.respond(msg, history=history, state=state)
        for wait in (30, 65):  # quota par minute dépassé : on attend et on refait la même question
            if not r.get("error"):
                break
            time.sleep(wait)
            state = copy.deepcopy(before)
            r = bot.respond(msg, history=history, state=state)
        time.sleep(7)  # Groq gratuit : 10 requêtes par minute
        history += [{"role": "user", "content": msg}, {"role": "assistant", "content": r["text"]}]
        rows.append({"id": i, "message": msg, "langue": lang, "type": typ, "reponse_voyagini": r["text"],
                     "mode": r.get("mode", ""), "note": "", "commentaire": ""})
        print(f"{i:2} {lang:6} {r.get('mode', '')[:30]:30} {msg[:50]}", flush=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:  # BOM : Excel lit bien l'arabe
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    print(f"Fiche écrite : {OUT}")


if __name__ == "__main__":
    main()
