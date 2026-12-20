# cohere-transcribe-server

Local speech-to-text server bundled with the `dsh-voice-transcribe` DeepSeek Harness plugin (its default backend). It runs
Cohere's open **Transcribe 2** weights (`CohereLabs/cohere-transcribe-2.0-nano` by default,
Apache 2.0) with PyTorch on the CPU and exposes Cohere's Audio Transcriptions API shape on
`127.0.0.1:8815`, so the plugin's Host half only needs `baseUrl` pointed here — no cloud key,
no rate limit, audio never leaves the machine.

```
./install.sh                                    # uv venv + torch CPU + transformers ≥5.27 + weights + smoke test
systemctl --user enable --now cohere-transcribe
curl -s 127.0.0.1:8815/health
```

## API

| Route | Body | Response |
|---|---|---|
| `POST /v2/audio/transcriptions` (also `/v1/…`) | multipart `file`, `model`, `language` (`auto` or ISO-639-1), `transcript_mode` (`verbatim`\|`clean`) | `{"text", "model", "backend", "language", "transcript_mode", "duration", "elapsed"}` |
| `GET /health` | — | `{"ok", "device", "dtype", "threads", "beams", "default", "map", "loaded"}` |

Any audio container ffmpeg can read is accepted; it is normalised to 16 kHz mono float32 before
inference (the plugin already sends 16 kHz WAV, so this is a ~50 ms pass-through). Requests are
serialised under one lock in a worker thread so a long recording and a 2.8 s wake check never
thrash the shared CPU.

Example:

```bash
curl -s 127.0.0.1:8815/v2/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F language=ko -F file=@clip.wav
# {"text":"헤이 딥시크 오늘 날씨 알려줘.","model":"cohere-transcribe-2.0","backend":"CohereLabs/cohere-transcribe-2.0-nano",...,"elapsed":0.73}
```

## Environment (set in the systemd unit)

| Variable | Default | Meaning |
|---|---|---|
| `COHERE_TRANSCRIBE_HOST` / `PORT` | `127.0.0.1` / `8815` | bind address |
| `COHERE_TRANSCRIBE_MODEL` | `…/cohere-transcribe-2.0-nano` | HF id loaded at start |
| `COHERE_TRANSCRIBE_MODEL_MAP` | both API names → that model | JSON `{requested model → HF id}`; unknown names fall back to the default. Map `cohere-transcribe-2.0` to the 2B weights to use it for main transcriptions only |
| `COHERE_TRANSCRIBE_DTYPE` | `float32` | `bfloat16` halves RAM; speed is machine-dependent |
| `COHERE_TRANSCRIBE_THREADS` | torch default | intra-op threads — lower it when other services compete |
| `COHERE_TRANSCRIBE_BEAMS` | `1` (greedy) | `5` = beam search, more accurate and slower |
| `COHERE_TRANSCRIBE_MAX_BYTES` | 64 MiB | upload cap (browser Opus ≈ 15 MB per hour) |
| `COHERE_TRANSCRIBE_SLICE_SECONDS` | `300` | longer audio is cut at the quietest 50 ms window near each boundary and transcribed piece by piece — caps peak memory (10-min take: none 48 s / 6.4 GB, 300 s 50 s / 5.5 GB, 120 s 66 s / 4.2 GB) |

## Notes

- Python ≥ 3.11 is required by transformers 5.27; the venv uses 3.12.
- `transformers[audio]` extras (`torchcodec`) are deliberately not installed — decoding goes
  through ffmpeg, which the Host already depends on.
- Weights are cached under `~/.cache/huggingface`; after `install.sh` the server starts offline.
- Measured here (Ryzen 7 PRO 7840U, 8 torch threads, float32, Nano): 3.6 s speech → 0.7 s,
  16 s → 2.6 s, 2.8 s wake clip → 0.6 s, 4 min → 24.5 s, 10 min → 50 s, 30 min → 170 s (5.7 GB peak); silence → empty
  string (no hallucination).
- Startup runs a forced-generation warm-up, and the unit sets `MemorySwapMax=0` so the
  weights never sit in swap — the first request after an idle hour used to take 9.7 s.
