# Backends — what runs your model, and how to point Voice Transcribe at it

Voice Transcribe never talks to a model directly. It talks to an **HTTP endpoint** that transcribes audio, chosen with `backend` + `baseUrl` (+ `model`, `apiKey`). Whatever serves that endpoint — a local server, vLLM, Ollama, whisper.cpp, a cloud API — is interchangeable; the host's job queue, wake-word verdict, duplicate guard, auto-send and TTS sit above the backend and do not change.

| `backend` | Request the plugin sends | Works with | `baseUrl` example | `model` example | Audio sent |
|---|---|---|---|---|---|
| `cohere` | `POST /v2/audio/transcriptions` multipart `model`, `language`, `transcript_mode`?, `file` | **Bundled local server** (this repo, CPU, open weights), Cohere cloud | `http://127.0.0.1:8815` · `https://api.cohere.com` | `cohere-transcribe-2.0` | local: browser bytes as-is · cloud: WAV |
| `openai` | `POST /v1/audio/transcriptions` multipart `model`, `language`?, `response_format=json`, `file` | OpenAI, **vLLM**, **Ollama**, speaches, faster-whisper-server, LocalAI, NVIDIA NIM, OpenRouter, anything OpenAI-compatible | `http://127.0.0.1:8000` · `http://127.0.0.1:11434` · `https://api.openai.com` | `whisper-large-v3` · `cohere-transcribe-2.0-nano` · `whisper-1` | WAV (universal; set `format: passthrough` for servers that decode WebM and for hour-long takes) |
| `whisper-cpp` | `POST /inference` multipart `response_format=json`, `language`, `temperature=0.0`, `file` | the **whisper.cpp** server (`whisper-server`) | `http://127.0.0.1:8080` | — (ignored) | WAV |
| `raw` | `POST /api/transcribe?lang=<language>` with the raw audio body | **Local Wispr / pi-voice-board** gateway (faster-whisper) | `http://127.0.0.1:8813` | — (ignored) | browser bytes as-is |
| `custom` | whatever you declare: `path`, `bodyMode` (`multipart` or `json-base64`), field names, `extraFields`, `headers`, `responsePath` | any other HTTP transcription endpoint | anything | your field | `format` (default WAV) |

All backends share: `apiKey` is sent as `Authorization: Bearer …` when set (never needed on loopback); `OPENAI_API_KEY` / `COHERE_API_KEY` environment variables are used when `apiKey` is empty; the response is read from the JSON path `text` (or `responsePath` for `custom`).

## Cohere Transcribe 2

| Runtime | How | Plugin config |
|---|---|---|
| **Bundled local server** (CPU, torch) | [`local-server/install.sh`](../local-server/README.md) then `systemctl --user enable --now cohere-transcribe` | `backend: cohere`, `baseUrl: http://127.0.0.1:8815` (the default) |
| **vLLM** (NVIDIA GPU) | serve [`CohereLabs/cohere-transcribe-2.0-nano-vllm`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano-vllm) — it exposes an OpenAI-compatible `/v1/audio/transcriptions` | `backend: openai`, `baseUrl: http://<gpu-host>:8000`, `model: cohere-transcribe-2.0-nano` |
| **Cohere cloud** | API key from [dashboard.cohere.com](https://dashboard.cohere.com/api-keys) (trial keys: 20 req/min, 1,000 req/month) | `backend: cohere`, `baseUrl: https://api.cohere.com`, `apiKey: …` |
| **OpenRouter** | hosted Cohere Transcribe behind an OpenAI-compatible API | `backend: openai`, `baseUrl: https://openrouter.ai/api`, `model: cohere/transcribe-2`, `apiKey: …` |
| **GGUF runtimes** (llama.cpp, transcribe.cpp, CrispASR, cohere-asr.c) | each ships its own server; wire it with `custom` | see the custom examples below |

## Whisper

| Runtime | How | Plugin config |
|---|---|---|
| **faster-whisper** via speaches / faster-whisper-server | OpenAI-compatible transcriptions endpoint | `backend: openai`, `baseUrl: http://127.0.0.1:9000`, `model: <served model>` |
| **faster-whisper** via the Local Wispr gateway (pi-voice-board) | the gateway this plugin was forked from — `POST /api/transcribe?lang=`, raw body | `backend: raw`, `baseUrl: http://127.0.0.1:8813` |
| **whisper.cpp** | `whisper-server -m models/ggml-large-v3-turbo.bin --port 8080` ([server README](https://github.com/ggml-org/whisper.cpp/blob/master/examples/server/README.md)) | `backend: whisper-cpp`, `baseUrl: http://127.0.0.1:8080` |
| **vLLM** | `vllm openai/whisper-large-v3` — [vLLM's Transcriptions API is OpenAI-compatible](https://docs.vllm.ai/en/latest/serving/online_serving/speech_to_text/) | `backend: openai`, `baseUrl: http://127.0.0.1:8000`, `model: whisper-large-v3` |
| **Ollama** | pull a speech-to-text model and use its [OpenAI-compatible `/v1/audio/transcriptions`](https://docs.ollama.com/capabilities/audio) (WAV in) | `backend: openai`, `baseUrl: http://127.0.0.1:11434`, `model: <pulled model>` |
| **OpenAI cloud** | `whisper-1` or `gpt-4o-transcribe` | `backend: openai`, `baseUrl: https://api.openai.com`, `apiKey: …` |

## Custom endpoint examples

A server that expects `POST /stt` with multipart field `upload`, a `lang` field, header `X-Api-Key`, and answers `{"result":{"text":"…"}}`:

```yaml
config:
  backend: custom
  baseUrl: http://127.0.0.1:9001
  path: /stt
  fileField: upload
  modelField: ""          # no model concept
  languageField: lang
  headers: '{"X-Api-Key":"…"}'
  responsePath: result.text
```

A server that expects JSON with base64 audio and answers `{"transcript":"…"}`:

```yaml
config:
  backend: custom
  baseUrl: http://127.0.0.1:9002
  path: /transcribe
  bodyMode: json-base64
  audioField: audio
  modelField: model
  languageField: language
  extraFields: '{"response_format":"json"}'
  responsePath: transcript
```

## Choosing audio format

`format: auto` (default) sends what each backend is known to take: browser WebM/Opus untouched for the local Cohere server and the raw gateway (an hour of speech is ~15 MB), WAV everywhere else (Ollama asks for WAV; whisper.cpp is happiest with it). Set `format: passthrough` when your OpenAI-compatible server decodes WebM itself and you want hour-long takes without a 69 MB WAV; set `flac`/`mp3` for smaller uploads to cloud APIs.
