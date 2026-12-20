# Voice Transcribe for DeepSeek Harness

![License](https://img.shields.io/badge/license-MIT-green) ![DeepSeek Harness](https://img.shields.io/badge/dsh-%E2%89%A50.3.0--rc.3-blue) ![Backends](https://img.shields.io/badge/backends-5-0f766e) ![Model-agnostic](https://img.shields.io/badge/model-agnostic-0f766e)

**Voice input for the [DeepSeek Harness](https://github.com/deepseek-ai/) composer, with a pluggable speech backend.** Click the microphone, talk, and the transcript lands in your Session as a user message — even if you close the tab. Run Cohere's open Transcribe 2 weights on your own CPU (bundled, no key, no rate limit) or point the plugin at whatever already serves Whisper, Cohere, or any other model: vLLM, Ollama, whisper.cpp, faster-whisper, OpenAI, OpenRouter, or a custom HTTP endpoint whose shape you define.

```mermaid
flowchart LR
  subgraph browser[Browser — composer tool row]
    M[🎤 Mic button] 
    W[👂 Wake: \"hey deepseek\"]
    S[🔊 Speak replies]
  end
  subgraph host[DeepSeek Harness Host — this plugin]
    J[Job queue<br/>transcribe → auto-send]
    K[Wake verdict<br/>phrase matching]
    F[ffmpeg<br/>WebM → WAV / passthrough]
  end
  subgraph backends[Speech backend — your choice]
    L[Bundled local server<br/>Cohere Transcribe 2 · CPU]
    V[vLLM · Ollama · OpenAI<br/>whisper.cpp · faster-whisper]
    C[Custom HTTP endpoint]
  end
  S --> T[edge-tts bridge]
  M -->|upload, then 202| J --> F --> L
  F --> V
  F --> C
  W -->|2.8 s clip| K --> F
  J -->|session prompt| Session[(Session)]
```

## Why

- **Leave the page.** The recording is handed to the Host the moment it is uploaded; transcription and delivery happen server-side. Come back later — the message is in the Session.
- **Any model, any runtime.** Five backends cover the common shapes; `custom` covers everything else (path, field names, headers, body mode, response path). Model names are configuration, never code.
- **Local by default.** The bundled server runs Cohere Transcribe 2 Nano (Apache 2.0) on a CPU with PyTorch: 3.6 s of speech in 0.7 s, a 10-minute take in 50 s, silence yields `""` instead of hallucinations. Korean CER is on par with Whisper large-v3.
- **Hands-free.** Wake mode listens continuously, verifies "hey deepseek" from a 2.8 s clip (mishearings included, "deep learning" excluded), records until you stop, strips the wake phrase and Steers the running turn.
- **Long dictation.** Up to 60 minutes per take; the server slices long audio at quiet points so memory stays flat.

## Quick start

**1. Local server (default backend)** — needs Python ≥ 3.11, `uv`, `ffmpeg`:

```bash
git clone https://github.com/pinion05/dsh-voice-transcribe && cd dsh-voice-transcribe/local-server
./install.sh                                   # uv venv + CPU torch + transformers ≥ 5.27 + weights + smoke test
mkdir -p ~/.config/systemd/user && cp cohere-transcribe.service ~/.config/systemd/user/
sed -i "s|%h|$HOME|g" ~/.config/systemd/user/cohere-transcribe.service   # adjust the ExecStart path to this checkout
systemctl --user daemon-reload && systemctl --user enable --now cohere-transcribe
curl -s 127.0.0.1:8815/health
```

**2. Plugin** — DeepSeek Harness → **Plugins → Add plugin** → select the `dsh-voice-transcribe` directory.

**3. Talk.** Refresh the page; the composer tool row shows 🎤 (record), 👂 (wake), 🔊 (speak). Microphone needs HTTPS or localhost.

Already have a server? Skip step 1 and set `backend` / `baseUrl` / `model` in **Settings → Plugins → Voice Transcribe** — see [docs/BACKENDS.md](docs/BACKENDS.md).

## Backends

| `backend` | Use it for | Endpoint |
|---|---|---|
| `cohere` | the bundled local server, Cohere cloud | `POST /v2/audio/transcriptions` |
| `openai` | OpenAI, vLLM, Ollama, speaches, faster-whisper-server, LocalAI, NVIDIA NIM, OpenRouter | `POST /v1/audio/transcriptions` |
| `whisper-cpp` | the whisper.cpp server | `POST /inference` |
| `raw` | the Local Wispr / pi-voice-board gateway | `POST /api/transcribe?lang=` |
| `custom` | anything else — path, fields, headers, JSON+base64, response path from config | yours |

## How the mic button works

1. **Record** (Escape cancels). Stop, or let it end at 60 min.
2. **Upload** — the only moment the page is needed. The Host answers `202 {id}` as soon as the bytes are in.
3. The page shows *Transcribing on the Host — you may leave this page* and polls `GET /voice-transcribe/job?id=…` every 2 s. **✕ or Esc cancels** (`DELETE`) until the transcript has been sent.
4. The Host transcribes, then `sessionController.prompt()` puts `[음성전사] …` into the Session (`queue`: starts a turn when idle, otherwise queues; `steer`: interrupts). Failures keep the transcript readable via the job endpoint.

Set `autoSend: false` to get the classic behaviour instead: insert the transcript into the draft at the caret (page must stay open).

## Configuration

| Key | Default | Meaning |
|---|---|---|
| `backend` | `cohere` | `cohere` · `openai` · `whisper-cpp` · `raw` · `custom` |
| `baseUrl` | `http://127.0.0.1:8815` | backend origin; loopback needs no key |
| `apiKey` | `""` | Bearer token; falls back to `OPENAI_API_KEY` / `COHERE_API_KEY` |
| `model` / `wakeModel` | `cohere-transcribe-2.0` / `…-nano` | passed to backends that take a model |
| `language` / `wakeLanguage` | `ko` / `ko` | ISO-639-1 or `auto` (pin the wake clip — auto-detection is unreliable under 4 s) |
| `transcriptMode` | `verbatim` | Cohere only: `clean` drops fillers and repeats |
| `wakePhrases` | `hey deepseek,헤이 딥시크` | comma-separated; matched after normalization |
| `format` | `auto` | `passthrough` · `wav` · `flac` · `mp3` |
| `ffmpegPath` | `ffmpeg` | |
| `timeoutMs` / `wakeTimeoutMs` | `1800000` / `15000` | |
| `maxBodyBytes` | 64 MiB | |
| `duplicateWindowMs` | `20000` | identical transcripts inside the window are flagged `dup` |
| `autoSend` | `true` | Host-side job + auto-send (page may close) |
| `sendMode` | `queue` | `queue` or `steer` |
| `sendPrefix` | `[음성전사] ` | prefix for auto-sent transcripts |
| `ttsEndpoint` / `ttsVoice` / `ttsTimeoutMs` | `http://127.0.0.1:8814` / `ko-KR-SunHiNeural` / `20000` | edge-tts bridge for Speak |
| `path` `bodyMode` `fileField` `audioField` `modelField` `languageField` `extraFields` `headers` `responsePath` | — | `custom` backend only, see [docs/BACKENDS.md](docs/BACKENDS.md) |

## HTTP routes (for integrators)

| Route | Body | Response |
|---|---|---|
| `POST /voice-transcribe/transcribe` | audio bytes | `{ text, seconds, elapsed, dup }` |
| `POST /voice-transcribe/transcribe?send=1&session=<id>` | audio bytes | `202 { id, state }` — job runs server-side |
| `GET /voice-transcribe/job?id=` | — | `{ id, state, text?, error? }` |
| `DELETE /voice-transcribe/job?id=` | — | cancels an unsent job |
| `POST /voice-transcribe/wake` | 2.8 s WAV | `{ score, wake, elapsed, text }` |
| `POST /voice-transcribe/tts` · `/tts-lease` | `{text, voice?, rate?}` | `audio/mpeg` · lease verdict |
| `GET /voice-transcribe/health` | — | backend, endpoint, format, key source, ffmpeg |

## Measured (bundled server, Ryzen 7 PRO 7840U, 8 threads, float32, Nano)

| Take | Inference | Peak RSS |
|---|---|---|
| 3.6 s | 0.7 s | — |
| 20 s | 3.1 s | — |
| 10 min | 50 s | 5.5 GB |
| 30 min | 170 s | 5.7 GB |

## Troubleshooting

| Message | Fix |
|---|---|
| `cohere backend unreachable at http://127.0.0.1:8815 — start it with: systemctl --user start cohere-transcribe` | start the local server; check `journalctl --user -u cohere-transcribe -f` |
| `API key is not set` | cloud backends need `apiKey` (or the environment variable); loopback never does |
| `Transcription backend responded 401/429` | wrong key / rate limit (Cohere trial keys: 20 req/min) |
| `ffmpeg not found` | `apt install ffmpeg` or set `ffmpegPath` |
| `Transcription backend returned no transcript at "text"` | the response shape differs — use `custom` with the right `responsePath` |
| First request after hours is slow | fixed by the server's warm-up and `MemorySwapMax=0`; long takes wait ≈ 1/10 of their length |

## 한국어

컴포저용 음성 입력 플러그인. 기본은 **이 머신에서 Cohere Transcribe 2 오픈웨이트를 CPU로 돌리는 로컬 서버**(키·한도 없음). 마이크 버튼으로 녹음하면 업로드 직후 호스트가 `202`로 응답하고, 전사와 세션 자동 전송은 호스트에서 진행되므로 **페이지를 닫아도 완료**됩니다(전송 전까지 ✕/Esc 취소). 웨이크 모드("헤이 딥시크")는 상시 청취 → 2.8초 클립으로 문구 확인 → 자동 녹음·종료·스티어 전송. 최대 60분 받아쓰기(10분 ≈ 50초 처리). 백엔드는 `cohere`·`openai`(vLLM/Ollama/OpenAI)·`whisper-cpp`·`raw`(Local Wispr 게이트웨이)·`custom`(경로·필드·헤더·응답 경로 직접 지정)로 갈아끼웁니다. 설치: `local-server/install.sh` → 서비스 등록 → Plugins에서 이 디렉터리 추가 → 페이지 새로고침.

## License

MIT. Bundled server runs [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Apache 2.0). Forked from the author's Local Wispr plugin.
