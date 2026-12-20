"""
Cohere Transcribe 2 — local ASR server (CPU-friendly).

Serves a Cohere-compatible Audio Transcriptions endpoint so that the
dsh-cohere-transcribe plugin's Host half only needs baseUrl pointed here:

    POST /v2/audio/transcriptions   multipart: file, model, language, transcript_mode
                                    → {"text": "...", "elapsed": s, "backend": <hf id>, ...}
    POST /v1/audio/transcriptions   alias on the OpenAI-style path
    GET  /health                    → {"ok": true, "models": {...}, "device", "threads", ...}

Audio in any container ffmpeg can read is normalised to 16 kHz mono f32le
before inference — the plugin already sends 16 kHz WAV, and one code path
keeps wake clips, FLAC/MP3 uploads and raw WebM equally cheap. Inference runs
under one lock in a worker thread: the CPU is shared with other services, so a
long recording and a wake check never thrash each other.

Environment:
    COHERE_TRANSCRIBE_HOST / PORT        bind address (default 127.0.0.1:8815)
    COHERE_TRANSCRIBE_MODEL              HF id loaded at start (default: Nano)
    COHERE_TRANSCRIBE_MODEL_MAP          JSON {request model id → HF id}; ids not
                                         listed fall back to COHERE_TRANSCRIBE_MODEL
    COHERE_TRANSCRIBE_DTYPE              float32 (default, safest on CPU) | bfloat16 | float16
    COHERE_TRANSCRIBE_THREADS            torch intra-op threads (0 = torch default)
    COHERE_TRANSCRIBE_BEAMS              >1 switches from greedy to beam search (slower)
    COHERE_TRANSCRIBE_MAX_BYTES          upload cap (default 64 MiB)
    COHERE_TRANSCRIBE_SLICE_SECONDS      longer audio is transcribed in pieces of this
                                         length (quiet-point cuts); caps peak memory
"""
import asyncio
import json
import logging
import os
import subprocess
import time
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

log = logging.getLogger("cohere-transcribe")

MODEL = os.environ.get("COHERE_TRANSCRIBE_MODEL", "CohereLabs/cohere-transcribe-2.0-nano")
MODEL_MAP = json.loads(os.environ.get(
    "COHERE_TRANSCRIBE_MODEL_MAP",
    json.dumps({"cohere-transcribe-2.0": MODEL, "cohere-transcribe-2.0-nano": MODEL}),
))
DTYPE = {
    "float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16,
}[os.environ.get("COHERE_TRANSCRIBE_DTYPE", "float32").lower()]
BEAMS = max(1, int(os.environ.get("COHERE_TRANSCRIBE_BEAMS", "1")))
# 64 MiB: browser Opus forwarded untouched is ~15 MB per hour of speech.
MAX_BYTES = int(os.environ.get("COHERE_TRANSCRIBE_MAX_BYTES", str(64 * 1024 * 1024)))
# Recordings longer than this are transcribed piece by piece (quiet-point cuts);
# Measured on this box for a 10-min take: none 48 s / 6.4 GB peak, 300 s 50 s / 5.5 GB,
# 180 s 63 s / 4.7 GB, 120 s 66 s / 4.2 GB — each extra piece costs ~9 s.
SLICE_SECONDS = float(os.environ.get("COHERE_TRANSCRIBE_SLICE_SECONDS", "300"))
HOST = os.environ.get("COHERE_TRANSCRIBE_HOST", "127.0.0.1")
PORT = int(os.environ.get("COHERE_TRANSCRIBE_PORT", "8815"))

_THREADS = int(os.environ.get("COHERE_TRANSCRIBE_THREADS", "0"))
if _THREADS > 0:
    torch.set_num_threads(_THREADS)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LANGS = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}

_models: dict[str, tuple] = {}  # hf id → (processor, model)
_lock = asyncio.Lock()


def load(hf_id: str):
    """Load (once) and cache a processor + model pair."""
    if hf_id not in _models:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        started = time.time()
        processor = AutoProcessor.from_pretrained(hf_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(hf_id, dtype=DTYPE).to(DEVICE).eval()
        params = sum(p.numel() for p in model.parameters()) / 1e6
        log.info("loaded %s in %.1fs — %.0fM params, %s, %s", hf_id, time.time() - started, params, DTYPE, DEVICE)
        _models[hf_id] = (processor, model)
    return _models[hf_id]


def decode_audio(data: bytes) -> np.ndarray:
    """Any container ffmpeg knows → 16 kHz mono float32 samples."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-vn",
         "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        input=data, capture_output=True, timeout=900,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["unknown error"]
        raise ValueError(f"ffmpeg could not decode the audio: {detail[0][:200]}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("the audio contains no samples")
    return audio


def split_at_quiet(audio: np.ndarray, slice_s: float) -> list[np.ndarray]:
    """
    Cut audio longer than `slice_s` into pieces, each cut landing on the
    quietest 50 ms window within ±5 s of the nominal boundary so words stay
    whole. Keeps peak memory flat for long dictation: the processor batches
    the ≤35 s chunks of ONE piece at a time instead of the whole recording.
    """
    sr = 16000
    out, start, n = [], 0, audio.size
    while n - start > slice_s * sr:
        nominal = start + int(slice_s * sr)
        lo, hi = max(start + 1, nominal - 5 * sr), min(n - 1, nominal + 5 * sr)
        win = int(0.05 * sr)
        cumulative = np.concatenate([[0.0], np.cumsum(audio[lo:hi].astype(np.float64) ** 2)])
        energies = cumulative[win:] - cumulative[:-win]
        cut = lo + int(np.argmin(energies)) + win // 2
        out.append(audio[start:cut])
        start = cut
    out.append(audio[start:])
    return out


def transcribe_sync(audio: np.ndarray, hf_id: str, language, mode: str) -> tuple[str, float, float]:
    """Blocking inference. Returns (text, audio seconds, inference seconds)."""
    processor, model = load(hf_id)
    pieces = split_at_quiet(audio, SLICE_SECONDS) if audio.size > SLICE_SECONDS * 16000 else [audio]
    if len(pieces) > 1:
        log.info("long take: %.0f min → %d pieces of ≤%ds", audio.size / 16000 / 60, len(pieces), int(SLICE_SECONDS))
    texts, infer_s = [], 0.0
    for piece in pieces:
        inputs = processor.apply_transcription_request(piece, language=language, transcript_mode=mode)
        inputs = inputs.to(model.device, dtype=model.dtype)
        started = time.time()
        with torch.inference_mode():
            outputs = model.generate(**inputs, num_beams=BEAMS) if BEAMS > 1 else model.generate(**inputs)
        infer_s += time.time() - started
        texts.append(processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0])
    return " ".join(text.strip() for text in texts if text.strip()), audio.size / 16000.0, infer_s


def warm_up(hf_id: str) -> None:
    """
    Pay the lazy costs of a first real request at start: decoder generation
    kernels (silence stops at once, so force a few tokens) and thread-pool
    ramp-up. ~0.4 s on this CPU; the user's first word then runs at full speed.
    """
    processor, model = load(hf_id)
    noise = (np.random.default_rng(0).standard_normal(16000 * 2) * 0.02).astype(np.float32)
    inputs = processor.apply_transcription_request(noise, language="ko", transcript_mode="verbatim")
    inputs = inputs.to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        model.generate(**inputs, min_new_tokens=8, max_new_tokens=8)


@asynccontextmanager
async def lifespan(_: FastAPI):
    log.info("starting — device %s, torch threads %s, dtype %s, slice %ss", DEVICE, torch.get_num_threads(), DTYPE, SLICE_SECONDS)
    default = MODEL_MAP.get(MODEL, MODEL)
    await asyncio.to_thread(load, default)
    started = time.time()
    await asyncio.to_thread(warm_up, default)
    log.info("warm — first-inference cost paid in %.1fs", time.time() - started)
    yield


app = FastAPI(title="cohere-transcribe-local", lifespan=lifespan)


def _resolve_model(requested: str) -> str:
    return MODEL_MAP.get(requested, MODEL_MAP.get(MODEL, MODEL))


@app.post("/v2/audio/transcriptions")
@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form("cohere-transcribe-2.0"),
    language: str = Form("auto"),
    transcript_mode: str = Form("verbatim"),
):
    received = time.time()
    data = await file.read()
    if not data:
        return JSONResponse({"message": "empty upload"}, status_code=400)
    if len(data) > MAX_BYTES:
        return JSONResponse({"message": f"file is {len(data)} bytes; the cap is {MAX_BYTES}"}, status_code=413)
    lang = (language or "auto").strip().lower()
    lang = None if lang in ("", "auto") else lang[:2]
    if lang is not None and lang not in LANGS:
        return JSONResponse({"message": f"unsupported language {language!r}; one of {sorted(LANGS)} or auto"}, status_code=400)
    mode = "clean" if transcript_mode == "clean" else "verbatim"
    backend = _resolve_model(model)

    async with _lock:  # one inference at a time — CPU is shared with the rest of the box
        try:
            text, audio_s, infer_s = await asyncio.to_thread(_run, data, backend, lang, mode)
        except ValueError as error:
            return JSONResponse({"message": str(error)}, status_code=400)

    log.info("%s | %.1fs audio → %.2fs infer, %.2fs total | %s %s | %r",
             backend.rsplit("/", 1)[-1], audio_s, infer_s, time.time() - received, lang or "auto", mode, text[:80])
    return {
        "text": text,
        "model": model,
        "backend": backend,
        "language": language,
        "transcript_mode": mode,
        "duration": audio_s,
        "elapsed": infer_s,
    }


def _run(data: bytes, backend: str, lang, mode: str):
    return transcribe_sync(decode_audio(data), backend, lang, mode)


@app.get("/health")
async def health():
    return {
        "ok": True,
        "provider": "cohere-local",
        "device": DEVICE,
        "dtype": str(DTYPE).removeprefix("torch."),
        "threads": torch.get_num_threads(),
        "beams": BEAMS,
        "default": MODEL,
        "map": MODEL_MAP,
        "loaded": sorted(_models),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, log_level="warning", access_log=False)
