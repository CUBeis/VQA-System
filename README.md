<div align="center">

# ◎ VQA — Visual Question Answering

**Upload a photo. Ask anything about it — in English or Arabic. Get answers in seconds.**

[**🔴 Try the live demo → vqa-chat.vercel.app**](https://vqa-chat.vercel.app)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-baseline_trained_from_scratch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-stateless_API-009688?logo=fastapi&logoColor=white)
![NVIDIA NIM](https://img.shields.io/badge/NVIDIA_NIM-Llama_3.2_Vision-76B900?logo=nvidia&logoColor=white)
![Vercel](https://img.shields.io/badge/Vercel-serverless-000000?logo=vercel&logoColor=white)
![Bilingual](https://img.shields.io/badge/languages-English_·_العربية-FF7A59)

<img src="docs/assets/demo.jpg" alt="VQA chat answering questions about an uploaded photo — including identifying a can of Fanta a child is holding" width="900">

*A real conversation: it spots the exact soda brand in the child's hand, then describes the whole scene on request.*

</div>

---

## What this is

A conversational **vision-language system** with two honest layers:

- **💬 Conversational VQA** — upload an image and chat about it with multi-turn
  memory ("what about the one on the left?" works). Powered by Llama 3.2 Vision
  through NVIDIA NIM's OpenAI-compatible API.
- **🧠 From-scratch baseline** — a custom CNN (ResNet-style with SE + spatial
  attention), a hand-written Transformer text encoder, and cross-attention
  fusion, trained on VQA v2 with **honest, reproducible benchmarks**.
- **🌍 Bilingual** — full Arabic support: RTL interface toggle (ع), Arabic
  typography, and answers in whichever language you ask in.
- **📦 Stateless architecture** — the browser holds the conversation (downscaled
  image + history), so the backend has zero session state and deploys serverless
  for free.

## The story: inherited broken, shipped working

This began as a university course project that **reported 80% accuracy but
actually scored 0.06% — exactly random chance**. Rebuilding it honestly became
the project:

1. **Root-caused the silent failure.** VQA v2 questions index COCO **2014**
   image IDs, but the loader pointed at COCO **2017** images. Near-zero pairs
   resolved; the model trained on almost nothing, and a silent demo-data
   fallback masked it. → [Full debugging write-up](docs/DEBUGGING_STORY.md)
2. **Made failure loud.** A `DataIntegrityError` guard now aborts before wasting
   GPU time, an overfit test proves the architecture learns, and the silent
   fallback is gone.
3. **Retrained on aligned data** (free Kaggle GPU) — accuracy went from random
   to a genuinely learning model.
4. **Built the modern layer on top** and shipped it — free, hosted, bilingual.

## Honest results

Trained on aligned VQA v2 `val2014` (30k-sample subset, 80/20 split, 11 epochs,
Kaggle P100). Reproducible via [`notebooks/kaggle_train.py`](notebooks/kaggle_train.py)
([setup guide](notebooks/KAGGLE_SETUP.md)).

| Model | Val top-1 | Val top-5 |
| --- | ---: | ---: |
| Original (broken data pipeline) | 0.06% | 0.4% |
| Random chance (1000 classes) | 0.1% | 0.5% |
| **Fixed baseline** — 17M params, from scratch | **34.0%** | **72.0%** |

Validation accuracy climbed monotonically (27.7% → 34.0% top-1) with no
overfitting — the curve was still rising at the final epoch. This is a
deliberately honest **baseline**, not a pretrained VLM; open-ended answering
comes from the conversational layer above it.

## Architecture

```mermaid
flowchart LR
    B["Browser<br/>holds image + chat history<br/>(EN / AR, RTL-aware)"] -->|"JSON POST /chat"| A["FastAPI<br/>stateless chat service"]
    A -->|"OpenAI-compatible API"| N["NVIDIA NIM<br/>Llama 3.2 Vision"]
    A -.->|"/predict (baseline)"| T
    subgraph T ["Track A — built from scratch"]
        direction LR
        C["Custom ResNet<br/>SE + spatial attention"] --> F["Cross-attention<br/>fusion"]
        X["Custom Transformer<br/>text encoder"] --> F
        F --> H["Answer head<br/>top-1000 classes"]
    end
```

Design choices worth noting:

- **Client-held sessions.** Chat completions are stateless upstream anyway, so
  the browser re-sends the (trimmed) history + image each turn. Servers restart,
  cold-start, and scale without losing conversations.
- **Provider-agnostic VLM client.** One env var swaps models
  (`VLM_MODEL_ID`); any OpenAI-compatible endpoint works. Hidden SDK retries are
  disabled so failures surface in seconds, not silent minutes.
- **Fits free-tier limits by design.** Images are downscaled client-side
  (≤1024px, quality-stepped JPEG) to fit NIM's inline-image cap and Vercel's
  payload limit.

## Run it locally

```bash
git clone https://github.com/CUBeis/VQA-System.git && cd VQA-System
pip install -r requirements-serve.txt        # serving only — no torch needed
cp .env.example .env                          # add your free NVIDIA_API_KEY
uvicorn api.main:app --reload --port 8000    # UI at http://localhost:8000
```

Get a free NIM key at [build.nvidia.com](https://build.nvidia.com) (Developer
Program, no card). For training the baseline, use `requirements-train.txt` and
the [Kaggle guide](notebooks/KAGGLE_SETUP.md). To deploy your own copy, see
[`deploy/DEPLOY.md`](deploy/DEPLOY.md).

## Tests

```bash
python -m pytest -q        # 27 tests: config, data integrity, learnability,
                           # VLM client (mocked), chat service, API endpoints
```

The suite includes a **regression test for the original bug** (a mismatched
image/question split must fail loudly) and an **overfit harness** proving the
architecture can learn.

## Project structure

```
api/           FastAPI backend — stateless chat service, VLM client, baseline inference
frontend/      Chat UI — vanilla JS, EN/AR with RTL, client-side image downscaling
models/        From-scratch CNN, Transformer, cross-attention, full VQA model
data/          VQA v2 pipeline with data-integrity guard
training/      Training loop + evaluation
notebooks/     Kaggle training/benchmark script + setup guide
utils/         Env-driven config, tokenizer, metrics
tests/         27 unit tests
deploy/        Vercel serverless config + deployment guide (Docker alternative)
docs/          The debugging story + assets
```

## Roadmap

- [x] Honest reset — portable config, truthful docs
- [x] Root-cause + fix the 0%-accuracy data pipeline
- [x] Retrain & benchmark on Kaggle (34.0% / 72.0%)
- [x] Conversational VLM backend with multi-turn memory
- [x] Chat UI + live serverless deployment
- [x] Full Arabic support (RTL UI + Arabic answers)
- [ ] Evaluation harness: baseline vs VLM on a shared split (LLM-as-judge)
- [ ] Pretrained-backbone baseline variant for a higher honest ceiling

## License

Educational / portfolio use.
