# Visual Question Answering (VQA) — Baseline + Conversational VLM

Ask questions about any image. This project pairs a **from-scratch multimodal
baseline** (custom CNN + Transformer + cross-attention, trained on VQA v2) with a
**conversational Vision-Language layer** that answers open-ended, multi-turn
questions about an uploaded image.

> **🔴 Live demo: [vqa-chat.vercel.app](https://vqa-chat.vercel.app)** — upload an
> image and chat about it. Read the honest engineering story in
> [`docs/DEBUGGING_STORY.md`](docs/DEBUGGING_STORY.md).

---

## Why this project is interesting

It is a real "inherited a broken system and fixed it" story, not a greenfield toy:

1. **Diagnosed a silent failure.** The original model scored at random (~0%) while
   its docs claimed 80%. The cause was a COCO 2014-vs-2017 image/question split
   mismatch that starved the data loader — [full write-up](docs/DEBUGGING_STORY.md).
2. **Rebuilt it into two honest tracks** (below).
3. **Shipped it** as a free, hosted, conversational demo.

## Architecture: two tracks

**Track A — Baseline (built from scratch):** custom ResNet image encoder with
Squeeze-and-Excitation + spatial attention, a hand-written Transformer text
encoder, cross-attention fusion, and an answer head over the top-1000 answers.
This is the "I understand the fundamentals" track, reported with **honest** metrics.

**Track B — Conversational flagship:** a provider-agnostic Vision-Language client
(defaulting to **NVIDIA NIM**, free & OpenAI-compatible, model
`meta/llama-3.2-90b-vision-instruct`) that supports open-ended, multi-turn Q&A about
an image, with optional live side-by-side against the Track A baseline.

## Tech stack

PyTorch · FastAPI · NVIDIA NIM (OpenAI-compatible VLM API) · vanilla JS frontend ·
trained on Kaggle (free GPU) · deployed serverless on Vercel (free) with a
stateless chat API (the browser holds the conversation).

## Results

The from-scratch baseline was retrained on **aligned VQA v2 `val2014`** data (30k-sample
subset, 80/20 split) on a free Kaggle GPU. Reproducible via
[`notebooks/kaggle_train.py`](notebooks/kaggle_train.py) (see [`notebooks/KAGGLE_SETUP.md`](notebooks/KAGGLE_SETUP.md)).

| Model | Val top-1 | Val top-5 |
| --- | --- | --- |
| Original (broken data pipeline) | 0.06% | 0.4% |
| Random chance (1000 classes) | 0.1% | 0.5% |
| **Fixed baseline** — 17M params, from scratch, 11 epochs | **34.0%** | **72.0%** |

Validation accuracy climbed monotonically (27.7% → 34.0% top-1; 62.9% → 72.0% top-5)
with no overfitting — the curve was still rising at the final epoch, so there is
headroom. This is a deliberately honest **baseline**: a small model trained from
scratch on a subset, not a pretrained VLM. Fixing the silent data-alignment bug is
what moved it from random to genuinely learning — see
[`docs/DEBUGGING_STORY.md`](docs/DEBUGGING_STORY.md). Modern open-ended accuracy comes
from the conversational Track B layer.

## Running locally (dev)

```bash
python -m venv venv && venv\Scripts\activate   # Windows
pip install -r requirements-serve.txt          # serving only
cp .env.example .env                            # add your NVIDIA_API_KEY
uvicorn api.main:app --reload --port 8000
```

Get a free NVIDIA NIM key at https://build.nvidia.com (Developer Program).

## Configuration

All settings are environment-driven (see `.env.example` and `utils/config.py`).
Paths resolve from the repo root by default and are overridable (`VQA_PROJECT_ROOT`,
`VQA_COCO_IMAGES_DIR`, ...) so the same code runs on Kaggle, Colab, HF Spaces, and
locally with no edits.

## Project structure

```
models/       Custom CNN, Transformer, cross-attention, full VQA model
data/          Vocab building, preprocessing, VQA v2 dataset (+ integrity guard)
training/      Training loop + evaluation
api/           FastAPI backend (baseline inference + conversational VLM)
frontend/      Web UI
utils/         Config, tokenizer, metrics
notebooks/     Kaggle training/benchmark script + setup guide
tests/         Unit tests (config, data integrity, learnability)
docs/          Engineering notes & the debugging story
```

## Roadmap

- [x] Phase 0 — Foundation & honest reset (portable config, honest docs)
- [x] Phase 1 — Fix the baseline data pipeline (root-caused the 0% accuracy)
- [x] Phase 2 — Trained & benchmarked on Kaggle (34.0% top-1 / 72.0% top-5)
- [x] Phase 3 — Conversational VLM backend (NVIDIA NIM, multi-turn memory)
- [x] Phase 4a — Chat frontend (multi-turn UI)
- [x] Phase 4b — Live deployment ([vqa-chat.vercel.app](https://vqa-chat.vercel.app), serverless on Vercel)
- [ ] Phase 5 — Evaluation harness (baseline vs VLM) + polish

## Credits

Originally built as an Advanced CNN course project by Zeyad Mohamed, Youssef
Mahmoud, Maryam Aboelhasan, Mokhtar Mohamed, and Youssef Fahmy. Rebuilt and
extended into a conversational system thereafter.

## License

Educational / portfolio use.
