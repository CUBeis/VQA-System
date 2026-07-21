# Deploying the VQA chat (free)

The app is one FastAPI server that serves the web UI (at `/`) and the API
(`/chat`, `/health`, `/docs`). The chat backend is **stateless** — the browser
holds the conversation — so it runs happily on serverless.

## Primary path: Vercel (free Hobby tier, no credit card)

Chat goes through NVIDIA NIM, so the serving bundle needs **no GPU and no
torch**. It deploys as a single Python (ASGI) function.

### Prerequisites

1. A free **NVIDIA NIM API key** — https://build.nvidia.com → API keys (prefix `nvapi-`).
2. A free **Vercel account** — https://vercel.com (sign in with GitHub; Hobby
   tier, no card).
3. The Vercel CLI: `npm i -g vercel`, then `vercel login`.

### Deploy

```bash
# from the repo root
python deploy/vercel/stage.py        # builds a lean bundle in build/vercel
cd build/vercel
vercel deploy --prod                 # first run: accept the project prompts
```

Then set the secret (either in the dashboard under *Project → Settings →
Environment Variables*, or via CLI):

```bash
vercel env add NVIDIA_API_KEY production   # paste your nvapi-... key
vercel deploy --prod                       # redeploy so the function picks it up
```

Open the deployment URL — the chat UI is at `/`, docs at `/docs`.

### Why the staging step?

Deploying the repo root directly would make Vercel install the root
`requirements.txt` (which pulls the torch **training** stack — far over the
250 MB function limit) and auto-build every `api/*.py` as its own function.
`deploy/vercel/stage.py` produces a bundle with only the serve deps
(`requirements-serve.txt`), the app packages, the static frontend, and an
explicit single-function `vercel.json`.

### Notes

- Function limits (Hobby + Fluid Compute): up to 300s duration — far beyond a
  VLM call. Request body cap is 4.5 MB; the frontend downscales images to
  ≤1024px JPEG (~100–400 KB) before sending.
- To swap models under rate limits, set `VLM_MODEL_ID`
  (e.g. `meta/llama-3.2-11b-vision-instruct`) as another env var.
- `/predict` (the from-scratch baseline) needs torch + a checkpoint and is not
  served by this lean deploy; it returns a graceful error there.

## Alternative: any Docker host

The repo's `Dockerfile` runs the same app in a container (port 7860), also
torch-free. It works on Render's free tier (card required for verification,
sleeps when idle), Hugging Face Spaces (Docker Spaces now require PRO), or any
container platform. Set `NVIDIA_API_KEY` in the host's secret settings.
