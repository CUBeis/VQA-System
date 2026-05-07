# VQA Project Complete Walkthrough 📚

A comprehensive guide for studying and presenting the Visual Question Answering system.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [5-Day Study Plan](#5-day-study-plan)
3. [Models Folder Study Order](#models-folder-study-order)
4. [Team Division (5 Members)](#team-division-5-members)
5. [Key Concepts Per Component](#key-concepts-per-component)
6. [Data Flow Diagram](#data-flow-diagram)

---

## Project Overview

```
d:/cnn/
├── models/          ← Neural network components (6 files)
├── data/            ← Data processing pipeline (4 files)
├── training/        ← Training & evaluation (2 files)
├── utils/           ← Configuration & helpers (3 files)
├── api/             ← FastAPI inference server (2 files)
└── frontend/        ← Web interface (3 files)
```

**Total: ~20 Python files | ~17M parameters | 53% accuracy**

---

## 5-Day Study Plan

### Day 1: Foundation & Configuration

| Order | File | What You'll Learn |
|-------|------|-------------------|
| 1 | [config.py](file:///d:/cnn/utils/config.py) | All hyperparameters, paths, model settings |
| 2 | [tokenizer.py](file:///d:/cnn/utils/tokenizer.py) | How questions become token IDs |
| 3 | [metrics.py](file:///d:/cnn/utils/metrics.py) | Accuracy calculation, logging |

---

### Day 2: Data Pipeline

| Order | File | What You'll Learn |
|-------|------|-------------------|
| 1 | [build_vocab.py](file:///d:/cnn/data/build_vocab.py) | Answer vocabulary (top 1000 answers) |
| 2 | [preprocess.py](file:///d:/cnn/data/preprocess.py) | Image transforms, normalization |
| 3 | [dataset.py](file:///d:/cnn/data/dataset.py) | PyTorch Dataset, data loading |

---

### Day 3: Model Architecture (Core)

| Order | File | What You'll Learn |
|-------|------|-------------------|
| 1 | [attention_modules.py](file:///d:/cnn/models/attention_modules.py) | SE + Spatial attention |
| 2 | [cnn_backbone.py](file:///d:/cnn/models/cnn_backbone.py) | Custom CNN with attention |
| 3 | [text_encoder.py](file:///d:/cnn/models/text_encoder.py) | Transformer from scratch |

---

### Day 4: Model Integration & Training

| Order | File | What You'll Learn |
|-------|------|-------------------|
| 1 | [cross_attention.py](file:///d:/cnn/models/cross_attention.py) | Image-text attention |
| 2 | [fusion.py](file:///d:/cnn/models/fusion.py) | Feature combination |
| 3 | [vqa_model.py](file:///d:/cnn/models/vqa_model.py) | Complete model assembly |
| 4 | [train.py](file:///d:/cnn/training/train.py) | Training loop |

---

### Day 5: Inference & Deployment

| Order | File | What You'll Learn |
|-------|------|-------------------|
| 1 | [inference.py](file:///d:/cnn/api/inference.py) | Model loading, prediction |
| 2 | [main.py](file:///d:/cnn/api/main.py) | FastAPI endpoints |
| 3 | [frontend files](file:///d:/cnn/frontend/) | Web interface |

---

## Models Folder Study Order

```
attention_modules.py  ──┐
                        ├──► cnn_backbone.py ──┐
                        │                      │
text_encoder.py ────────┼──────────────────────┼──► cross_attention.py
                        │                      │           │
                        │                      │           ▼
                        │                      └────► fusion.py
                        │                               │
                        └───────────────────────────────┴──► vqa_model.py
```

| Order | File | Purpose |
|-------|------|---------|
| 1 | attention_modules.py | SE + Spatial attention blocks |
| 2 | cnn_backbone.py | Image feature extraction |
| 3 | text_encoder.py | Question encoding (Transformer) |
| 4 | cross_attention.py | Text attends to image |
| 5 | fusion.py | Multimodal combination |
| 6 | vqa_model.py | Everything assembled |

---

## Team Division (5 Members)

| Member | Role | Files |
|--------|------|-------|
| **1** | Image Processing | `attention_modules.py`, `cnn_backbone.py` |
| **2** | Text Processing | `text_encoder.py`, `tokenizer.py` |
| **3** | Fusion & VQA | `cross_attention.py`, `fusion.py`, `vqa_model.py` |
| **4** | Data Pipeline | `dataset.py`, `build_vocab.py`, `preprocess.py` |
| **5** | Training & API | `train.py`, `evaluate.py`, `main.py`, `inference.py`, `frontend/*` |

### Presentation Topics Per Member:

| Member | Key Concepts |
|--------|--------------|
| **1** | CNN layers, SE attention (channel), Spatial attention (location), residual connections |
| **2** | Positional encoding, multi-head self-attention, feed-forward, layer norm |
| **3** | Cross-attention Q/K/V, multimodal fusion, answer classification head |
| **4** | PyTorch Dataset, image transforms, vocabulary construction |
| **5** | AdamW optimizer, cosine LR, mixed precision, FastAPI, REST endpoints |

---

## Key Concepts Per Component

### CNN Backbone
- [ ] Conv2d → BatchNorm → ReLU pattern
- [ ] SE Attention: Global pool → FC → Sigmoid → Channel weighting
- [ ] Spatial Attention: Conv → Sigmoid → Spatial weighting
- [ ] Residual: output = input + transformation(input)

### Transformer Text Encoder
- [ ] Embedding: word → vector
- [ ] Positional: sin/cos encoding for position info
- [ ] Multi-head: split → parallel attention → concat
- [ ] FFN: Linear → ReLU → Linear

### Cross-Attention
- [ ] Query = text features
- [ ] Key, Value = image features
- [ ] Output = where text should look in image

### Fusion
- [ ] Concatenate/add image + text features
- [ ] Project to answer space (1000 classes)

---

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT                                    │
│    Image (224×224×3)              Question ("What color?")      │
└─────────┬───────────────────────────────────┬───────────────────┘
          │                                   │
          ▼                                   ▼
┌─────────────────────┐             ┌─────────────────────┐
│    CNN Backbone     │             │     Tokenizer       │
│   (cnn_backbone.py) │             │   (tokenizer.py)    │
└─────────┬───────────┘             └─────────┬───────────┘
          │                                   │
          ▼                                   ▼
   Image Features                      Token IDs
    (7×7×512)                        [1, 45, 892, 2]
          │                                   │
          │                                   ▼
          │                         ┌─────────────────────┐
          │                         │   Text Encoder      │
          │                         │  (text_encoder.py)  │
          │                         └─────────┬───────────┘
          │                                   │
          │                                   ▼
          │                            Text Features
          │                           (seq_len × 256)
          │                                   │
          ▼                                   ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Cross-Attention                             │
│                   (cross_attention.py)                           │
│           Text queries image: "Where is the color?"              │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                         Fusion                                   │
│                       (fusion.py)                                │
│              Combine image + text features                       │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Answer Head                                 │
│                    Linear(512 → 1000)                            │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
                    Answer: "red" (index 42)
```

---

## Model Statistics

| Component | Parameters |
|-----------|------------|
| CNN Backbone | 11.2M |
| Text Encoder | 3.9M |
| Fusion | 1.9M |
| Answer Head | 0.5M |
| **Total** | **17.5M** |

---

## Training Results

| Metric | Value |
|--------|-------|
| Accuracy (Top-1) | 53% |
| Accuracy (Top-5) | ~70% |
| Epochs | 30 |
| Time/Epoch | ~14 min (GPU) |

---

Good luck with your studies and presentation! 🎓
