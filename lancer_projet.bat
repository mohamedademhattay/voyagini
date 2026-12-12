@echo off
chcp 65001 >nul
title Agent voyage - GLSI3
cd /d "%~dp0"
echo === Agent voyage multilingue : lancement ===

set "PY=python"
where py >nul 2>nul && set "PY=py -3"
py -3.12 --version >nul 2>nul && set "PY=py -3.12"
echo Python utilise : %PY%
%PY% --version >nul 2>nul || goto nopython

if not exist ".venv\Scripts\python.exe" (
  echo [1/4] Creation de l'environnement virtuel .venv ...
  %PY% -m venv .venv || goto fail
)
echo [2/4] Installation des dependances (quelques minutes la premiere fois) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt -q || goto fail

if not exist "models\v2\selection.json" del ".trained_windows" >nul 2>nul
if not exist ".trained_windows" (
  echo [3/4] Base documentaire, entrainement et evaluation des modeles (~30-60 min, GPU conseille) ...
  ".venv\Scripts\python.exe" scripts\build_dataset.py || goto fail
  ".venv\Scripts\python.exe" scripts\train_nlu.py || goto fail
  if not exist "data\kb\index.npz" ".venv\Scripts\python.exe" scripts\build_kb.py --index || goto fail
  echo ok> ".trained_windows"
) else (
  echo [3/4] Modeles deja entraines - etape sautee (supprimer .trained_windows pour re-entrainer)
)

if not exist ".env" copy ".env.example" ".env" >nul
echo Pour activer l'IA generative : ouvrez le fichier .env et collez votre cle (ex. GROQ_API_KEY), ou collez-la dans la barre laterale.
echo [4/4] Lancement de l'interface : http://localhost:8501  (fermer cette fenetre pour arreter)
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py --server.headless true --browser.gatherUsageStats false
goto end

:nopython
echo.
echo ERREUR : Python n'est pas installe ou pas dans le PATH.
echo Installez Python 3.10-3.12 depuis https://www.python.org/downloads/ (cocher "Add python.exe to PATH"), puis relancez.
goto end

:fail
echo.
echo ERREUR pendant l'etape ci-dessus. Copiez le message et envoyez-le.

:end
pause
