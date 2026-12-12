"""Client LLM minimal (IA générative), sans dépendance supplémentaire (urllib).

Fournisseurs pris en charge :
- API « compatibles OpenAI » : Groq (gratuit), Google Gemini, OpenAI, Ollama (local, gratuit)
- API Anthropic (Claude)

Configuration : fichier .env à la racine du projet (voir .env.example) ou barre latérale de l'app.
    LLM_PROVIDER=groq
    GROQ_API_KEY=gsk_...
    LLM_MODEL=...      (optionnel ; sinon choisir dans la liste de la barre latérale)
"""
import json
import os
import re
import urllib.error
import urllib.request
import uuid

from .config import ROOT, USER_AGENT

PRESETS = {
    "groq": {"label": "Groq (gratuit, rapide)", "kind": "openai", "base_url": "https://api.groq.com/openai/v1",
             "model": "openai/gpt-oss-120b", "key_env": "GROQ_API_KEY"},
    "gemini": {"label": "Google Gemini", "kind": "openai",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "model": "gemini-3.5-flash-lite", "key_env": "GEMINI_API_KEY"},
    "openai": {"label": "OpenAI", "kind": "openai", "base_url": "https://api.openai.com/v1",
               "model": "gpt-4o-mini", "key_env": "OPENAI_API_KEY"},
    "anthropic": {"label": "Anthropic Claude", "kind": "anthropic", "base_url": "https://api.anthropic.com/v1",
                  "model": "claude-haiku-5-5", "key_env": "ANTHROPIC_API_KEY"},
    "ollama": {"label": "Ollama (local, gratuit)", "kind": "openai", "base_url": "http://localhost:11434/v1",
               "model": "llama3.2", "key_env": None},
    "none": {"label": "Aucun (mode hors-ligne)", "kind": None, "base_url": None, "model": None, "key_env": None},
}


# Modèles listés par /models qui ne sont pas des modèles de chat (audio, modération, embeddings…)
NOT_CHAT = ("whisper", "tts", "guard", "embed", "playai", "orpheus", "moderation", "transcribe",
            "dall-e", "image", "audio", "realtime", "aqa", "imagen", "veo")


class LLMError(Exception):
    pass


def load_env(path=ROOT / ".env"):
    """Charge un fichier .env simple (CLE=valeur) sans écraser les variables déjà définies."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = v.split(" #", 1)[0].split("\t#", 1)[0]  # commentaire en fin de ligne : "CLE=valeur   # note"
            v = v.strip().strip('"').strip("'")
            if v:  # une ligne "CLE=" vide ne doit pas définir une clé vide
                os.environ.setdefault(k.strip(), v)


def model_for(provider):
    """Modèle préféré d'un fournisseur : <FOURNISSEUR>_MODEL (ex. GEMINI_MODEL), sinon LLM_MODEL
    s'il vise ce fournisseur (LLM_PROVIDER absent ou égal), sinon le modèle par défaut du preset.
    Permet de configurer Groq ET Gemini en même temps, chacun avec son modèle."""
    specific = os.environ.get(f"{provider.upper()}_MODEL")
    if specific:
        return specific
    chosen = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if os.environ.get("LLM_MODEL") and chosen in ("", provider):
        return os.environ["LLM_MODEL"]
    return PRESETS[provider]["model"]


def backup_providers(primary):
    """Autres fournisseurs dont la clé est présente : utilisés en secours si le principal échoue
    (quota atteint, modèle surchargé HTTP 503, coupure réseau…)."""
    return [name for name, cfg in PRESETS.items()
            if name != primary and cfg["key_env"] and os.environ.get(cfg["key_env"])]


# Secours dans le MÊME fournisseur : chez Groq, chaque modèle a son propre quota quotidien gratuit ; quand
# gpt-oss-120b est épuisé, gpt-oss-20b répond encore (mieux que Gemini flash-lite en tunisien, mesuré le 12/12).
SAME_PROVIDER_BACKUP = {("groq", "openai/gpt-oss-120b"): "openai/gpt-oss-20b"}


def fallback_clients(primary, model=None):
    """Clients de secours, dans l'ordre : autre modèle du même fournisseur (quota séparé), puis les autres
    fournisseurs dont la clé est présente."""
    out = []
    backup_model = SAME_PROVIDER_BACKUP.get((primary, model or (PRESETS.get(primary) or {}).get("model")))
    if backup_model and os.environ.get(PRESETS[primary]["key_env"]):
        out.append(LLMClient(primary, model=backup_model))
    return out + [LLMClient(b) for b in backup_providers(primary)]


def friendly_error(raw):
    """Erreur d'un fournisseur (JSON, HTTP...) -> phrase courte pour l'interface, sans identifiant de compte.
    Le texte brut reste dans le journal (logs/voyagini.log)."""
    t = str(raw)
    wait = re.search(r"try again in ((?:\d+h)?(?:\d+m)?[\d.]+s)", t)
    when = ""
    if wait:
        w = wait.group(1)
        mins = sum(float(x) * {"h": 60, "m": 1, "s": 1 / 60}[u] for x, u in re.findall(r"([\d.]+)([hms])", w))
        when = f", à nouveau disponible dans {max(1, round(mins))} min" if mins < 120 else ""
    if "429" in t and ("per day" in t or "TPD" in t or "RPD" in t):
        return "quota gratuit du jour atteint" + when
    if "429" in t or "rate limit" in t.lower() or "RESOURCE_EXHAUSTED" in t:
        return "trop de demandes en ce moment" + when
    if "503" in t or "overloaded" in t.lower() or "UNAVAILABLE" in t or "high demand" in t:
        return "service surchargé, réessayer dans un instant"
    if "401" in t or "403" in t or "invalid api key" in t.lower() or "API key not valid" in t:
        return "clé API refusée (vérifier .env ou la barre latérale)"
    if "timed out" in t.lower() or "timeout" in t.lower():
        return "délai dépassé"
    if "connexion" in t.lower() or "connection" in t.lower() or "getaddrinfo" in t.lower():
        return "pas de connexion Internet"
    return "erreur du service"


def default_provider():
    """LLM_PROVIDER si défini, sinon le premier fournisseur dont la clé est présente, sinon 'none'."""
    p = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if p in PRESETS:
        return p
    for name, cfg in PRESETS.items():
        if cfg["key_env"] and os.environ.get(cfg["key_env"]):
            return name
    return "none"


class LLMClient:
    def __init__(self, provider="none", model=None, api_key=None, base_url=None, timeout=60):
        cfg = PRESETS[provider]
        self.provider, self.kind = provider, cfg["kind"]
        self.model = model or (model_for(provider) if cfg["kind"] else None)
        self.base_url = (base_url or cfg["base_url"] or "").rstrip("/")
        self.api_key = api_key or (os.environ.get(cfg["key_env"]) if cfg["key_env"] else None)
        self.timeout = timeout

    @property
    def is_configured(self):
        if self.kind is None:
            return False
        return self.provider == "ollama" or bool(self.api_key)

    @property
    def label(self):
        return f"{PRESETS[self.provider]['label']} · {self.model}" if self.kind else "hors-ligne"

    def _auth_headers(self):
        if self.kind == "anthropic":
            return {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def list_models(self):
        """Modèles de chat disponibles pour cette clé (GET /models), triés. Lève LLMError en cas d'échec.

        Les fournisseurs retirent régulièrement des modèles : demander la liste à l'API évite
        l'erreur HTTP 404 « model_not_found » d'un nom de modèle écrit en dur et devenu obsolète.
        """
        if not self.is_configured:
            raise LLMError("Aucun LLM configuré.")
        data = self._post(f"{self.base_url}/models", None, self._auth_headers())
        ids = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
        ids = [i.removeprefix("models/") for i in ids if i and not any(w in i.lower() for w in NOT_CHAT)]
        return sorted(set(ids))

    def _post(self, url, payload, headers):
        """POST si payload est fourni, GET sinon."""
        # User-Agent explicite, sinon Cloudflare (devant Groq) bloque : voir config.USER_AGENT.
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=body, method="POST" if body else "GET",
                                     headers={"Content-Type": "application/json", "User-Agent": USER_AGENT,
                                              **headers})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 (URL de config)
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:800]
            if e.code == 404 and "model" in detail:
                detail += " → choisissez un modèle disponible dans la liste de la barre latérale."
            raise LLMError(f"HTTP {e.code} : {detail}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LLMError(f"Connexion impossible à {self.base_url} : {e}") from e

    TRANSCRIBE_MODELS = {"groq": "whisper-large-v3-turbo", "openai": "whisper-1"}

    @property
    def can_transcribe(self):
        return self.is_configured and self.provider in self.TRANSCRIBE_MODELS

    def transcribe(self, audio, filename="voix.wav", language=None):
        """Voix -> texte (Whisper, API « audio/transcriptions » de Groq ou OpenAI). audio : octets du fichier."""
        if not self.can_transcribe:
            raise LLMError("Transcription disponible avec une clé Groq ou OpenAI.")
        boundary = "----voyagini" + uuid.uuid4().hex
        fields = {"model": self.TRANSCRIBE_MODELS[self.provider], "response_format": "json"}
        if language:
            fields["language"] = language
        body = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                        for k, v in fields.items())
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                 f"Content-Type: application/octet-stream\r\n\r\n").encode() + audio + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(f"{self.base_url}/audio/transcriptions", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                                              "User-Agent": USER_AGENT, **self._auth_headers()})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 (URL de config)
                return json.loads(r.read().decode("utf-8")).get("text", "").strip()
        except urllib.error.HTTPError as e:
            raise LLMError(f"HTTP {e.code} : {e.read().decode('utf-8', 'replace')[:300]}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LLMError(f"Connexion impossible à {self.base_url} : {e}") from e

    def chat_stream(self, messages, temperature=0.4, max_tokens=700):
        """Comme chat(), mais renvoie le texte morceau par morceau (flux SSE) : affichage au fil de l'écriture."""
        if not self.is_configured:
            raise LLMError("Aucun LLM configuré.")
        if self.kind == "anthropic":
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            url, payload = f"{self.base_url}/messages", {
                "model": self.model, "system": system, "messages": [m for m in messages if m["role"] != "system"],
                "max_tokens": max_tokens, "temperature": temperature, "stream": True}
        else:
            url, payload = f"{self.base_url}/chat/completions", {
                "model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                "stream": True}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": USER_AGENT,
                                              **self._auth_headers()})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 (URL de config)
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        ev = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if self.kind == "anthropic":
                        piece = ev.get("delta", {}).get("text", "") if ev.get("type") == "content_block_delta" else ""
                    else:
                        choices = ev.get("choices") or [{}]
                        piece = (choices[0].get("delta") or {}).get("content") or ""
                    if piece:
                        yield piece
        except urllib.error.HTTPError as e:
            raise LLMError(f"HTTP {e.code} : {e.read().decode('utf-8', 'replace')[:800]}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LLMError(f"Connexion impossible à {self.base_url} : {e}") from e

    def chat(self, messages, temperature=0.4, max_tokens=700, extra=None):
        """messages = [{"role": "system"|"user"|"assistant", "content": str}, ...] -> texte généré.
        extra : champs ajoutés tels quels à la requête (ex. {"response_format": {"type": "json_object"}})."""
        if not self.is_configured:
            raise LLMError("Aucun LLM configuré.")
        if self.kind == "anthropic":
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            msgs = [m for m in messages if m["role"] != "system"]
            data = self._post(f"{self.base_url}/messages",
                              {"model": self.model, "system": system, "messages": msgs,
                               "max_tokens": max_tokens, "temperature": temperature},
                              self._auth_headers())
            try:
                return "".join(b.get("text", "") for b in data["content"]).strip()
            except (KeyError, TypeError) as e:
                raise LLMError(f"Réponse inattendue : {str(data)[:300]}") from e
        data = self._post(f"{self.base_url}/chat/completions",
                          {"model": self.model, "messages": messages, "temperature": temperature,
                           "max_tokens": max_tokens, **(extra or {})}, self._auth_headers())
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError(f"Réponse inattendue : {str(data)[:300]}") from e
