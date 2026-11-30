"""Humanizer web app.

Rewrites AI-written drafts into natural prose with npario/humanizer (Gemma-4 12B
fine-tune, Apache-2.0) served locally by Ollama. The prompt and sampling settings
follow the model's USAGE.md exactly: raw completion, byte-for-byte prompt,
temperature 1.0 / top-p 0.95 with every other sampler off, stop on EOS only.
"""

import json
import os
import re

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import tells
from style import PROFILES, to_lowercase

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


class RewriteRequest(BaseModel):
    text: str = Field(min_length=1, max_length=60_000)
    versions: int = Field(default=3, ge=1, le=6)
    style: str | None = None   # rules profile, e.g. "my-writing-style"
    voice: str | None = None   # voice profile, e.g. "indian-tech-founder"
    fix_tells: bool = True     # blader/humanizer AI-tell rules (tells.py)
    lowercase: bool = False


app = FastAPI(title="Humanizer")
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/info")
async def info():
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.post(f"{OLLAMA_URL}/api/show", json={"model": MODEL})
    except httpx.HTTPError:
        raise HTTPException(503, f"Ollama isn't reachable at {OLLAMA_URL}. Start it with: ollama serve")
    if r.status_code != 200:
        raise HTTPException(503, f"Model '{MODEL}' isn't installed in Ollama. See README to create it.")
    d = r.json().get("details", {})
    return {"model": MODEL, "params": d.get("parameter_size"), "quant": d.get("quantization_level")}


@app.get("/api/styles")
def styles():
    return {"styles": [{"id": p.id, "label": p.label, "kind": p.kind} for p in PROFILES.values()]}


@app.post("/api/rewrite")
async def rewrite(req: RewriteRequest):
    """Streams NDJSON events: start, progress, delta (live preview of version 1), chunk_done, error, done.

    Each chunk is sampled `versions` times; candidates are ranked with score() and
    sent best-first, so version k of the document = k-th best of every chunk.
    """
    chunks = split_draft(req.text)
    profiles = []
    for wanted, kind in ((req.voice, "voice"), (req.style, "style")):
        if wanted:
            p = PROFILES.get(wanted)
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

    return StreamingResponse(stream(), media_type="application/x-ndjson")
