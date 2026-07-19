# Visual Question Answering (VQA) — Baseline + Conversational VLM

Ask questions about any image. This project pairs a **from-scratch multimodal
baseline** (custom CNN + Transformer + cross-attention, trained on VQA v2) with a
**conversational Vision-Language layer** that answers open-ended, multi-turn
questions about an uploaded image.

> **Status:** 🚧 Actively being rebuilt from an academic prototype into a
> production-style demo. See the roadmap below and the honest engineering story in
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
trained on Kaggle (free GPU) · deployed on Hugging Face Spaces (free).

## Results

Honest benchmarks are published after the baseline is retrained on aligned VQA v2
data (Phase 2). This section will link the public Kaggle training notebook and show
top-1/top-5 accuracy with a per-question-type breakdown. **No numbers are claimed
until they are reproducible.**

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
- [ ] Phase 1 — Fix the baseline data pipeline (root-cause the 0% accuracy)
- [ ] Phase 2 — Train & benchmark the baseline on Kaggle (honest numbers)
- [ ] Phase 3 — Conversational VLM backend (NVIDIA NIM, multi-turn memory)
- [ ] Phase 4 — Chat frontend + Hugging Face Spaces deployment
- [ ] Phase 5 — Evaluation harness (baseline vs VLM) + polish

## Credits

Originally built as an Advanced CNN course project by Zeyad Mohamed, Youssef
Mahmoud, Maryam Aboelhasan, Mokhtar Mohamed, and Youssef Fahmy. Rebuilt and
extended into a conversational system thereafter.

## License

Educational / portfolio use.
