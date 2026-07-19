# Deploying the VQA chat to Hugging Face Spaces (free)

The app is a FastAPI server that serves both the web UI (at `/`) and the API
(`/chat`, `/health`, ...). It runs as a **Docker Space**. Chat goes through
NVIDIA NIM, so the serving image needs **no GPU and no torch** — it builds fast
and runs on the free CPU tier.

## Prerequisites

1. A free **NVIDIA NIM API key** — https://build.nvidia.com → API keys (prefix `nvapi-`).
2. A free **Hugging Face account** — https://huggingface.co.

## Steps (web UI — no local tooling)

1. **Create the Space:** huggingface.co → *New Space* → **Docker** → *Blank* →
   name it (e.g. `vqa-chat`), choose visibility, create.
2. **Add the app files** to the Space repo (Files tab → *Add file* → upload, or
   `git clone` the Space repo and copy files in). Include:
   - `Dockerfile`, `requirements-serve.txt`
   - `api/`, `utils/`, `frontend/`
   - (optional) `data/`, `models/`, `training/` are **not** needed for chat.
3. **Set the Space `README.md`** to the front-matter version in
   [`deploy/hf-space/README.md`](hf-space/README.md) (Docker SDK + `app_port: 7860`).
4. **Add the secret:** Space *Settings → Variables and secrets → New secret*:
   `NVIDIA_API_KEY = nvapi-...`
5. The Space builds automatically. When it's running, open the Space URL — you'll
   see the chat UI. Upload an image and ask away.

## Steps (Hugging Face CLI — scriptable)

```bash
pip install -U huggingface_hub
huggingface-cli login                       # paste an HF write token
huggingface-cli repo create vqa-chat --type space --space_sdk docker

# From a checkout that has the app + the front-matter README:
cp deploy/hf-space/README.md README.hf.md   # keep your portfolio README separate
huggingface-cli upload <user>/vqa-chat . . --repo-type space \
  --exclude "data/*" "checkpoints/*" "logs/*" "docs/superpowers/*" ".git/*"
# then set NVIDIA_API_KEY as a secret in the Space settings (web UI).
```

## Notes

- The image installs `requirements-serve.txt` only (FastAPI, openai, Pillow) —
  the training stack (`requirements-train.txt`) is never pulled in.
- To swap the model under rate limits, set `VLM_MODEL_ID` as another Space
  variable (e.g. `meta/llama-3.2-11b-vision-instruct`).
- "Classic mode" (the from-scratch baseline side-by-side) is intentionally left
  out of this lean deploy; it needs torch + the trained checkpoint and can be
  added on a GPU Space later.
