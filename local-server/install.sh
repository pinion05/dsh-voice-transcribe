#!/usr/bin/env bash
# Cohere Transcribe 2 (local, CPU) — one-time environment setup.
#
#   ./install.sh            create .venv, install CPU torch + transformers, warm the HF cache
#
# Everything lands in this directory; nothing touches the system Python.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

PY="${COHERE_TRANSCRIBE_PYTHON:-3.12}"
MODEL="${COHERE_TRANSCRIBE_MODEL:-CohereLabs/cohere-transcribe-2.0-nano}"

echo "== uv venv ($PY)"
if [ ! -x .venv/bin/python ]; then
  uv venv .venv --python "$PY"
fi

echo "== torch (CPU wheel — no CUDA libs)"
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchaudio

echo "== transformers + web server"
uv pip install --python .venv/bin/python \
  "transformers>=5.27.0,<5.28" \
  "numpy" "soundfile" "librosa" \
  "fastapi" "uvicorn" "python-multipart"

echo "== versions"
.venv/bin/python - <<'EOF'
import torch, transformers, fastapi, uvicorn
print("torch", torch.__version__, "| threads", torch.get_num_threads(), "| cuda", torch.cuda.is_available())
print("transformers", transformers.__version__, "| fastapi", fastapi.__version__, "| uvicorn", uvicorn.__version__)
EOF

echo "== warm HF cache: $MODEL"
.venv/bin/python - "$MODEL" <<'EOF'
import sys, time, numpy as np, torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
model_id = sys.argv[1]
t0 = time.time()
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=torch.float32)
model.eval()
print(f"loaded in {time.time()-t0:.1f}s | params {sum(p.numel() for p in model.parameters())/1e6:.0f}M | dtype {next(model.parameters()).dtype}")
# Smoke test: 1 s of silence through the full request path.
audio = np.zeros(16000, dtype=np.float32)
inputs = processor.apply_transcription_request(audio, language="ko").to(model.device, dtype=model.dtype)
t1 = time.time()
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=16)
text = processor.decode(out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
print(f"silence → {text!r} in {time.time()-t1:.2f}s (no hallucination expected)")
EOF

echo "== done"
