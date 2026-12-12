# Voyagini v2 — notes de version (texte à coller dans la release GitHub)

**Titre** : Voyagini v2 — chatbot multilingue d'agence de voyage (modèles entraînés inclus)
**Tag** : `v2.0`  ·  **Branche** : `main`

Chatbot d'agence de voyage tunisienne : français, anglais, arabe, tunisien (lettres arabes et arabizi).

| | Avant (v1) | v2 |
|---|---|---|
| Intention F1, challenge écrit à la main | 0,40 | **0,83** |
| Intention F1, test indépendant | 0,24 | **0,71** |
| Pièges hors voyage rejetés | 14 % | **85 %** |
| Entités F1, test | 0,55 | **0,80** |

**Fichier joint** : `voyagini_v2_avec_modeles.zip` (1,44 Go) — projet complet + les 3 modèles fine-tunés
(intentions, entités, filtre voyage / hors voyage) : l'application fonctionne sans réentraînement.

**Lancer** : dézipper, copier `.env.example` en `.env` et y mettre une clé Groq gratuite, puis
`lancer_projet.bat` (Windows) ou `pip install -r requirements.txt` puis `streamlit run app/streamlit_app.py`.

Limites et méthode : `docs/RAPPORT_FINAL.md`. Démo : `docs/DEMO.md`.

---
## Publier la release (≈ 10 min, sur github.com)
1. Ouvrir https://github.com/mohamedademhattay/voyagini/releases/new
2. « Choose a tag » : taper `v2.0`, puis « Create new tag » ; cible : `main`.
3. Titre et texte : copier la partie au-dessus de la ligne.
4. Glisser `voyagini_v2_avec_modeles.zip` (dossier du projet) dans « Attach binaries » (limite GitHub : 2 Go par fichier).
5. « Publish release ».
