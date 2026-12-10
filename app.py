"""Humanizer web app.

Rewrites AI-written drafts into natural prose with npario/humanizer (Gemma-4 12B
fine-tune, Apache-2.0) served locally by Ollama. The prompt and sampling settings
follow the model's USAGE.md exactly: raw completion, byte-for-byte prompt,
temperature 1.0 / top-p 0.95 with every other sampler off, stop on EOS only.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import zlib
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError, field_validator

import image_meta
import tells
from style import PROFILES, from_spec, to_lowercase

HERE = os.path.dirname(os.path.abspath(__file__))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("HUMANIZER_MODEL", "humanizer")

# From the model's prompt_format.json — must match byte for byte.
INSTR = (
    "Rewrite the text below so it reads like a person wrote it, not a language model.\n\n"
    "Reorganize it as you see fit. Vary sentence length on purpose. Cut hedging,\n"
    "throat-clearing, and any sentence that only announces what comes next.\n"
    "Prefer the concrete word over the abstract one. It is fine to sound uneven.\n\n"
    "Every fact, number, unit, date, name and quotation must survive unchanged."
)
SEP = "\n\n### Rewritten:\n\n"
OPTIONS = {
    "temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0, "repeat_penalty": 1.0,
    "num_ctx": 8192, "num_predict": 3072,
}
CHUNK_WORDS = 900  # keeps instruction + draft + rewrite well inside the 8192-token context

CJK = re.compile(r"[一-鿿]")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?")


def build_prompt(draft: str) -> str:
    return INSTR + "\n\n" + draft.strip() + SEP


def is_chinese(text: str) -> bool:
    total = len(re.sub(r"\s+", "", text))
    return bool(total) and len(CJK.findall(text)) / total > 0.05


def split_draft(text: str) -> list[str]:
    """Group paragraphs into chunks of at most ~CHUNK_WORDS words (never splits a paragraph)."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    chunks, current, count = [], [], 0
    for p in paragraphs:
        n = len(p.split()) if not is_chinese(p) else len(p) // 2
        if current and count + n > CHUNK_WORDS:
            chunks.append("\n\n".join(current))
            current, count = [], 0
        current.append(p)
        count += n
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def missing_numbers(src: str, out: str) -> list[str]:
    have = set(NUMBER.findall(out))
    return sorted({n for n in NUMBER.findall(src) if n not in have})


# Phrases that make prose read as machine-written. Used only to rank candidate rewrites.
AI_PHRASES = re.compile(
    r"\b(?:delve|tapestry|testament|landscape|paradigm|plethora|myriad|realm|multifaceted|"
    r"game[- ]changer|cutting[- ]edge|seamless(?:ly)?|robust|leverag\w*|unlock\w*|elevat\w*|"
    r"foster\w*|empower\w*|harness\w*|navigat\w*|transformative|revolutioniz\w*|pivotal|"
    r"crucial|imperative|essential|vital|comprehensive|holistic|synerg\w*|streamlin\w*|"
    r"moreover|furthermore|additionally|consequently|nevertheless|notably|importantly|ultimately|"
    r"in conclusion|in summary|it is important to|it's important to|it is worth noting|"
    r"it's worth noting|plays? a (?:crucial|vital|key|pivotal) role|in today'?s|fast[- ]paced|"
    r"ever[- ]evolving|rapidly evolving|dynamic era|digital age|not only\b.{1,60}\bbut also|"
    r"strike a (?:healthy )?balance|i hope this (?:email|message) finds you well)\b",
    re.IGNORECASE,
)


def ngrams(text: str, n: int = 4) -> set:
    w = re.findall(r"[\w']+", text.lower())
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def score(src: str, out: str) -> dict:
    """Lower is better. Combines AI-phrase density, verbatim copying, lost numbers and length drift."""
    words = max(len(out.split()), 1)
    ai = len(AI_PHRASES.findall(out))
    src_ng, out_ng = ngrams(src), ngrams(out)
    copy = len(src_ng & out_ng) / max(len(out_ng), 1)
    missing = missing_numbers(src, out)
    ratio = words / max(len(src.split()), 1)
    s = ai * 100 / words * 3 + copy * 10 + len(missing) * 5 + max(0, abs(ratio - 1) - 0.35) * 20
    if not is_chinese(src) and len(CJK.findall(out)) > 3:
        s += 100
    return {"score": round(s, 2), "ai_phrases": ai, "copy": round(copy, 2), "missing": missing}


def read_dotenv(path: str) -> dict:
    """Minimal .env reader (KEY=value lines). Values are used directly, never exported."""
    out = {}
    try:
        for line in open(path):
            key, sep, value = line.strip().partition("=")
            if sep and key and not key.startswith("#"):
                out[key.strip()] = value.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return out


# Optional cloud backend: the Modal deployment (see modal_app.py). When its URL is set
# in .env, the page offers "Modal cloud GPU" next to "This Mac" and rewrites sent there
# are relayed through this server, signed in with the hosted page's password.
_dotenv = read_dotenv(os.path.join(HERE, ".env"))
REMOTE_URL = (os.environ.get("HUMANIZER_REMOTE_URL") or _dotenv.get("HUMANIZER_REMOTE_URL", "")).rstrip("/")
REMOTE_PASSWORD = os.environ.get("HUMANIZER_REMOTE_PASSWORD") or _dotenv.get("HUMANIZER_PASSWORD", "")
# Relay-only (used on Vercel): no local model at all. Rewrites and saved voices/styles
# all live on the Modal deployment, so every front end shares one list.
RELAY_ONLY = os.environ.get("HUMANIZER_RELAY_ONLY") == "1"
if RELAY_ONLY and not (REMOTE_URL and REMOTE_PASSWORD):
    raise RuntimeError("HUMANIZER_RELAY_ONLY needs HUMANIZER_REMOTE_URL and HUMANIZER_REMOTE_PASSWORD")
BACKENDS = ({} if RELAY_ONLY else {"local": "This Mac"}) | ({"modal": "Modal cloud GPU"} if REMOTE_URL else {})


CUSTOM_ID = re.compile(r"^custom-[a-f0-9]{8}$")


def remote_json(method: str, path: str, body: dict | None = None):
    """Forward a small JSON request to the Modal deployment and pass its answer back."""
    if path.startswith("/api/styles/") and not CUSTOM_ID.match(path.rsplit("/", 1)[1]):
        raise HTTPException(404, "That voice or style no longer exists.")
    try:
        r = httpx.request(method, f"{REMOTE_URL}{path}", json=body, auth=("humanizer", REMOTE_PASSWORD),
                          timeout=httpx.Timeout(60, connect=30))
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Can't reach Modal: {e}")
    if r.status_code == 401:
        raise HTTPException(502, "Modal rejected the password. Check HUMANIZER_REMOTE_PASSWORD.")
    return JSONResponse(r.json(), status_code=r.status_code)


class CustomProfile(BaseModel):
    """A voice or style someone added in the app. Plain words only, never regexes."""
    id: str | None = Field(default=None, pattern=r"^custom-[a-f0-9]{8}$")
    label: str = Field(min_length=1, max_length=60)
    kind: Literal["voice", "style"]
    avoid: list[str] = Field(default=[], max_length=200)
    swaps: list[tuple[str, str]] = Field(default=[], max_length=200)
    max_adverbs: int | None = Field(default=None, ge=0, le=50)
    sentence_words: int | None = Field(default=None, ge=5, le=60)
    no_dash_pauses: bool = False
    no_emoji: bool = False
    british: bool = False
    indian_numbers: bool = False
    contractions: bool = False
    calm_punctuation: bool = False
    strip_hashtags: bool = False
    first_person: bool = False

    @field_validator("label", mode="before")
    @classmethod
    def _trim_label(cls, v):
        return v.strip() if isinstance(v, str) else v

    def model_post_init(self, _):
        self.avoid = list(dict.fromkeys(w.strip()[:80] for w in self.avoid if w.strip()))
        self.swaps = [(a.strip()[:80], b.strip()[:80]) for a, b in self.swaps if a.strip()]


# Custom voices and styles live in a JSON file: styles/private/ (git-ignored) locally,
# HUMANIZER_DATA_DIR on the Modal volume when hosted.
DATA_DIR = os.environ.get("HUMANIZER_DATA_DIR") or os.path.join(HERE, "styles", "private")
CUSTOM_FILE = os.path.join(DATA_DIR, "custom-profiles.json")
MAX_CUSTOM = 50
_custom_lock = threading.Lock()


def load_custom() -> dict[str, dict]:
    try:
        with open(CUSTOM_FILE) as f:
            raw = json.load(f)
    except FileNotFoundError:
        return {}
    out = {}
    for p in raw:
        try:
            p = CustomProfile(**p)
        except (ValidationError, TypeError):
            continue  # a hand-edited or damaged entry shouldn't break the app
        if p.id:
            out[p.id] = p.model_dump()
    return out


def save_custom(profiles: dict[str, dict]) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=DATA_DIR, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(list(profiles.values()), f, indent=2, ensure_ascii=False)
    os.replace(tmp, CUSTOM_FILE)
    if hook := getattr(app.state, "after_save", None):  # Modal: commit the volume
        hook()


class RewriteRequest(BaseModel):
    text: str = Field(min_length=1, max_length=60_000)
    backend: str = "local"     # "local" (Ollama here) or "modal" (relay to REMOTE_URL)
    versions: int = Field(default=3, ge=1, le=6)
    style: str | None = None   # rules profile, e.g. "my-writing-style"
    voice: str | None = None   # voice profile, e.g. "indian-tech-founder"
    fix_tells: bool = True     # blader/humanizer AI-tell rules (tells.py)
    lowercase: bool = False
    # Definitions of custom voice/style ids, sent along when relaying to Modal
    # (whose saved profiles are separate from this Mac's).
    custom: list[CustomProfile] = Field(default=[], max_length=2)


app = FastAPI(title="Humanizer")

# Optional password (used when hosted). People sign in on /login and get a session
# cookie; scripts (like the local app relaying to Modal) can use HTTP Basic auth instead.
PASSWORD = os.environ.get("HUMANIZER_PASSWORD", "")
SESSION_COOKIE = "humanizer_session"
SESSION_DAYS = 30
PUBLIC_PATHS = ("/login", "/api/login", "/static/fonts/")


def session_token() -> str:
    """Stateless session value derived from the password, so changing it signs everyone out."""
    return hmac.new(PASSWORD.encode(), b"humanizer-session-v1", hashlib.sha256).hexdigest()


def is_signed_in(request: Request) -> bool:
    cookie = request.cookies.get(SESSION_COOKIE, "")
    if cookie and secrets.compare_digest(cookie, session_token()):
        return True
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("basic "):
        try:
            _, _, given = base64.b64decode(auth[6:]).decode().partition(":")
            return secrets.compare_digest(given.encode(), PASSWORD.encode())
        except (ValueError, UnicodeDecodeError):
            return False
    return False


@app.middleware("http")
async def require_password(request: Request, call_next):
    path = request.url.path
    if PASSWORD and not path.startswith(PUBLIC_PATHS) and not is_signed_in(request):
        if request.method == "GET" and not path.startswith("/api/"):
            return RedirectResponse("/login", status_code=303)
        return JSONResponse({"detail": "Sign in to use Humanizer."}, status_code=401)
    return await call_next(request)


class LoginRequest(BaseModel):
    password: str = Field(max_length=500)


@app.get("/login")
def login_page(request: Request):
    if not PASSWORD or is_signed_in(request):
        return RedirectResponse("/", status_code=303)
    return FileResponse(os.path.join(HERE, "static", "login.html"))


@app.post("/api/login")
async def login(body: LoginRequest, request: Request):
    if not PASSWORD:
        return {"ok": True}
    if not secrets.compare_digest(body.password.encode(), PASSWORD.encode()):
        await asyncio.sleep(1.5)  # slows down password guessing
        raise HTTPException(401, "That password isn't right.")
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    resp = JSONResponse({"ok": True})
    resp.set_cookie(SESSION_COOKIE, session_token(), max_age=SESSION_DAYS * 86400,
                    httponly=True, secure=secure, samesite="lax")
    return resp


@app.post("/api/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE)
    return resp


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/backends")
def backends():
    return {"backends": BACKENDS, "signed_in": bool(PASSWORD)}


@app.get("/api/info")
async def info(backend: str = "local"):
    if backend == "modal" and "modal" in BACKENDS:
        # Not pinged on purpose: any request wakes (and bills) the cloud GPU.
        return {"model": MODEL, "backend": "modal", "backends": BACKENDS, "signed_in": bool(PASSWORD)}
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.post(f"{OLLAMA_URL}/api/show", json={"model": MODEL})
    except httpx.HTTPError:
        raise HTTPException(503, f"Ollama isn't reachable at {OLLAMA_URL}. Start it with: ollama serve")
    if r.status_code != 200:
        raise HTTPException(503, f"Model '{MODEL}' isn't installed in Ollama. See README to create it.")
    d = r.json().get("details", {})
    return {"model": MODEL, "params": d.get("parameter_size"), "quant": d.get("quantization_level"),
            "backend": "local", "backends": BACKENDS, "signed_in": bool(PASSWORD)}


async def relay_to_remote(req: "RewriteRequest"):
    """Stream a rewrite from the Modal deployment back to the browser, event by event."""
    saved = load_custom()
    inline = [saved[i] for i in (req.voice, req.style) if i in saved]
    payload = req.model_dump() | {"backend": "local", "custom": inline}

    def err(message: str) -> bytes:
        return (json.dumps({"type": "error", "message": message}) + "\n").encode()

    async def relay():
        yield (json.dumps({"type": "remote_wait"}) + "\n").encode()
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=30)) as client:
                async with client.stream("POST", f"{REMOTE_URL}/api/rewrite", json=payload,
                                         auth=("humanizer", REMOTE_PASSWORD)) as r:
                    if r.status_code == 401:
                        yield err("Modal rejected the password. Check HUMANIZER_PASSWORD in .env matches the deployed one.")
                        return
                    if r.status_code != 200:
                        yield err(f"Modal returned {r.status_code}: {(await r.aread()).decode(errors='replace')[:200]}")
                        return
                    async for chunk in r.aiter_bytes():
                        yield chunk
        except httpx.HTTPError as e:
            yield err(f"Can't reach Modal at {REMOTE_URL}: {e}")

    return StreamingResponse(relay(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache, no-transform"})


MAX_IMAGE_BYTES = 50 * 1024 * 1024


@app.post("/api/image/strip")
async def strip_image(request: Request):
    """Body: raw image bytes. Returns the image with all metadata removed (pixels untouched).

    The report goes in the X-Strip-Report header as JSON: format, removed, ai_markers.
    """
    data = await request.body()
    if not data:
        raise HTTPException(400, "No image received")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image is larger than 50 MB")
    try:
        r = image_meta.strip(data)
    except image_meta.UnsupportedImage as e:
        raise HTTPException(415, str(e))
    report = {k: r[k] for k in ("format", "removed", "ai_markers")}
    report.update(size_before=len(data), size_after=len(r["data"]))
    return Response(
        r["data"], media_type=f"image/{r['format']}",
        headers={"X-Strip-Report": json.dumps(report)},  # ASCII-only by default
    )


@app.get("/api/styles")
def styles():
    if RELAY_ONLY:
        return remote_json("GET", "/api/styles")
    built_in = [{"id": p.id, "label": p.label, "kind": p.kind} for p in PROFILES.values()]
    custom = [{"id": p["id"], "label": p["label"], "kind": p["kind"], "custom": True, "spec": p}
              for p in load_custom().values()]
    return {"styles": built_in + custom}


@app.post("/api/styles")
def add_style(body: CustomProfile):
    if RELAY_ONLY:
        return remote_json("POST", "/api/styles", body.model_dump())
    with _custom_lock:
        profiles = load_custom()
        if len(profiles) >= MAX_CUSTOM:
            raise HTTPException(400, f"You can keep up to {MAX_CUSTOM} of your own voices and styles. Delete one first.")
        body.id = "custom-" + secrets.token_hex(4)
        profiles[body.id] = body.model_dump()
        save_custom(profiles)
    return profiles[body.id]


@app.put("/api/styles/{style_id}")
def update_style(style_id: str, body: CustomProfile):
    if RELAY_ONLY:
        return remote_json("PUT", f"/api/styles/{style_id}", body.model_dump())
    with _custom_lock:
        profiles = load_custom()
        if style_id not in profiles:
            raise HTTPException(404, "That voice or style no longer exists.")
        body.id = style_id
        profiles[style_id] = body.model_dump()
        save_custom(profiles)
    return profiles[style_id]


@app.delete("/api/styles/{style_id}")
def delete_style(style_id: str):
    if RELAY_ONLY:
        return remote_json("DELETE", f"/api/styles/{style_id}")
    with _custom_lock:
        profiles = load_custom()
        if profiles.pop(style_id, None) is None:
            raise HTTPException(404, "That voice or style no longer exists.")
        save_custom(profiles)
    return {"ok": True}


@app.post("/api/rewrite")
async def rewrite(req: RewriteRequest, http_request: Request):
    """Streams NDJSON events: start, progress, delta (live preview of version 1), chunk_done, error, done.

    Each chunk is sampled `versions` times; candidates are ranked with score() and
    sent best-first, so version k of the document = k-th best of every chunk.
    """
    if req.backend not in BACKENDS:
        raise HTTPException(400, f"Unknown backend '{req.backend}'. Available: {', '.join(BACKENDS)}")
    if req.backend == "modal":
        return await relay_to_remote(req)
    chunks = split_draft(req.text)
    known = {**PROFILES}
    known.update({i: from_spec(p) for i, p in load_custom().items()})
    known.update({c.id: from_spec(c.model_dump()) for c in req.custom if c.id})
    profiles = []
    for wanted, kind in ((req.voice, "voice"), (req.style, "style")):
        if wanted:
            p = known.get(wanted)
            if not p or p.kind != kind:
                raise HTTPException(400, f"Unknown {kind} '{wanted}'")
            profiles.append(p)

    def transform(t: str) -> str:
        """Order: AI-tell fixes -> voice -> style rules -> lowercase."""
        if req.fix_tells:
            t = tells.fix(t)
        for p in profiles:
            t = p.polish(t)
        return to_lowercase(t) if req.lowercase else t

    def candidate(chunk: str, text: str) -> dict:
        # The original goes through the same transform so number/copy checks compare like with like.
        ref, text = transform(chunk), transform(text)
        c = {"text": text, **score(ref, text)}
        penalty, notes = 0.0, []
        if req.fix_tells:
            found = tells.find(text)
            penalty += found["penalty"]
            notes += found["notes"]
        for p in profiles:
            r = p.check(ref, text)
            penalty += r["style_penalty"]
            notes += r["style_notes"]
        c["score"] = round(c["score"] + penalty, 2)
        c["style_notes"] = list(dict.fromkeys(notes))
        return c

    def ev(**kw) -> str:
        return json.dumps(kw, ensure_ascii=False) + "\n"

    async def generate(client, chunk, live_chunk=None):
        """One sample. Yields ('delta', text) while streaming and finally ('final', text)."""
        payload = {"model": MODEL, "prompt": build_prompt(chunk), "raw": True, "stream": True, "options": OPTIONS}
        out = ""
        async with client.stream("POST", f"{OLLAMA_URL}/api/generate", json=payload) as r:
            if r.status_code != 200:
                raise RuntimeError(f"Ollama {r.status_code}: {(await r.aread()).decode(errors='replace')}")
            async for line in r.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise RuntimeError(data["error"])
                piece = data.get("response", "")
                out += piece
                if live_chunk is not None and piece:
                    yield ("delta", piece)
        yield ("final", out.strip())

    async def stream():
        yield ev(type="start", chunks=len(chunks), versions=req.versions)
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5)) as client:
                for i, chunk in enumerate(chunks):
                    candidates = []
                    for v in range(req.versions):
                        yield ev(type="progress", chunk=i, version=v)
                        async for kind, text in generate(client, chunk, live_chunk=i if v == 0 else None):
                            if kind == "delta":
                                yield ev(type="delta", chunk=i, text=text)
                            else:
                                candidates.append(candidate(chunk, text))
                    candidates.sort(key=lambda c: c["score"])
                    yield ev(type="chunk_done", chunk=i, candidates=candidates)
        except httpx.HTTPError as e:
            yield ev(type="error", message=f"Can't reach Ollama at {OLLAMA_URL}: {e}")
            return
        except RuntimeError as e:
            yield ev(type="error", message=str(e))
            return
        yield ev(type="done")

    headers = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}
    body = stream()
    # Modal's proxy zstd-compresses responses for browsers and holds the whole stream
    # until it ends. Sending gzip ourselves, flushed after every event, keeps it live.
    if "gzip" in http_request.headers.get("accept-encoding", ""):
        headers["Content-Encoding"] = "gzip"
        body = gzip_stream(body)
    return StreamingResponse(body, media_type="application/x-ndjson", headers=headers)


async def gzip_stream(events):
    z = zlib.compressobj(wbits=31)  # 31 = gzip container
    async for e in events:
        yield z.compress(e.encode()) + z.flush(zlib.Z_SYNC_FLUSH)
    yield z.flush()
