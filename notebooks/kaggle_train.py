"""
Kaggle Training / Benchmark Script for the VQA Baseline
=======================================================
Run this top-to-bottom in a Kaggle notebook (GPU enabled) to train the
from-scratch baseline on aligned VQA v2 data and produce HONEST benchmarks.

It relies on the portable, env-driven config (utils/config.py) and the
DataIntegrityError guard (data/dataset.py), so a wrong path fails loudly with
a helpful message BEFORE wasting GPU time — never silently training on nothing.

Usage on Kaggle
---------------
1. Add this repo (or upload the code) and attach a VQA v2 dataset (see
   notebooks/KAGGLE_SETUP.md for exact dataset + path guidance).
2. Edit the four EDIT-ME paths below to match the attached dataset mount.
3. Run. Outputs land in /kaggle/working: best_model.pth, training_history.json,
   evaluation_report.txt  (download these as the notebook's output artifacts).
"""

import os
import sys
import json
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. Environment — MUST be set before importing utils.config (it reads env at
#    import time). Outputs go to the writable Kaggle working dir.
# ---------------------------------------------------------------------------
os.environ.setdefault("VQA_PROJECT_ROOT", "/kaggle/working")

# ===== Dataset paths ======================================================
# Leave these as-is to AUTO-DISCOVER the VQA v2 val2014 files anywhere under
# /kaggle/input, or hard-set them to skip discovery.
# Tip: run  `print(os.listdir("/kaggle/input"))`  to see attached datasets.
IMAGES_DIR = "<auto>"
QUESTIONS_FILE = "<auto>"
ANNOTATIONS_FILE = "<auto>"
# ==========================================================================

# Training scale (tune to fit the free-GPU session budget; env-overridable so a
# smoke run and the full run can share one code dataset).
TOTAL_SAMPLES = int(os.environ.get("VQA_TOTAL_SAMPLES", "30000"))
NUM_EPOCHS = int(os.environ.get("VQA_NUM_EPOCHS", "12"))
BATCH_SIZE = int(os.environ.get("VQA_BATCH_SIZE", "32"))

# Make the repo importable (adjust if you placed the code elsewhere).
REPO_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from data.dataset import create_train_val_loaders, DataIntegrityError  # noqa: E402
from models.vqa_model import create_vqa_model  # noqa: E402
from training.train import Trainer  # noqa: E402
from utils.config import PATHS, MODEL, TRAINING, get_device  # noqa: E402

PATHS.ensure_dirs()
device = get_device()
print(f"Device: {device}  (enable the Kaggle GPU accelerator if this says 'cpu')")


# ---------------------------------------------------------------------------
# 1. Pre-flight self-check — verify images resolve BEFORE training.
# ---------------------------------------------------------------------------
def _looks_unset(p: str) -> bool:
    return ("<" in p) or (not os.path.exists(p))


def autodiscover_vqa_paths():
    """Best-effort discovery of VQA v2 val2014 files anywhere under /kaggle/input."""
    import glob
    root = "/kaggle/input"

    def first(patterns):
        for pat in patterns:
            hits = sorted(glob.glob(os.path.join(root, pat), recursive=True))
            if hits:
                return hits[0]
        return None

    questions = first([
        "**/*OpenEnded*val2014*[Qq]uestions*.json",
        "**/*val2014*[Qq]uestions*.json",
    ])
    annotations = first([
        "**/*mscoco_val2014_annotations*.json",
        "**/*val2014*[Aa]nnotations*.json",
    ])
    images_dir = None
    for pat in ["**/COCO_val2014_*.jpg", "**/000000*.jpg"]:
        hits = glob.glob(os.path.join(root, pat), recursive=True)
        if hits:
            images_dir = os.path.dirname(hits[0])
            break
    return images_dir, questions, annotations


def preflight():
    global IMAGES_DIR, QUESTIONS_FILE, ANNOTATIONS_FILE
    print("\n[preflight] Checking data alignment ...")

    if _looks_unset(IMAGES_DIR) or _looks_unset(QUESTIONS_FILE) or _looks_unset(ANNOTATIONS_FILE):
        d_img, d_q, d_a = autodiscover_vqa_paths()
        if _looks_unset(IMAGES_DIR) and d_img:
            IMAGES_DIR = d_img
        if _looks_unset(QUESTIONS_FILE) and d_q:
            QUESTIONS_FILE = d_q
        if _looks_unset(ANNOTATIONS_FILE) and d_a:
            ANNOTATIONS_FILE = d_a
        print(f"[autodiscover] images      = {IMAGES_DIR}")
        print(f"[autodiscover] questions   = {QUESTIONS_FILE}")
        print(f"[autodiscover] annotations = {ANNOTATIONS_FILE}")

    if not os.path.isdir(IMAGES_DIR):
        raise SystemExit(
            f"[preflight] IMAGES_DIR does not exist: {IMAGES_DIR}\n"
            f"            Fix the EDIT-ME paths. Available inputs: "
            f"{os.listdir('/kaggle/input') if os.path.isdir('/kaggle/input') else 'N/A'}"
        )
    try:
        train_loader, val_loader, tokenizer, answer_vocab = create_train_val_loaders(
            images_dir=IMAGES_DIR,
            questions_file=QUESTIONS_FILE,
            annotations_file=ANNOTATIONS_FILE,
            total_samples=TOTAL_SAMPLES,
            train_split=TRAINING.train_split,
            train_batch_size=BATCH_SIZE,
            val_batch_size=TRAINING.val_batch_size,
            num_workers=2,
            seed=TRAINING.seed,
        )
    except DataIntegrityError as e:
        raise SystemExit(
            f"[preflight] DATA MISMATCH — training aborted before wasting GPU time.\n{e}"
        )
    print(f"[preflight] OK — train batches: {len(train_loader)}, "
          f"val batches: {len(val_loader)}, vocab: {tokenizer.vocab_size}")
    return train_loader, val_loader, tokenizer, answer_vocab


train_loader, val_loader, tokenizer, answer_vocab = preflight()

# Persist vocabularies for the serving side.
tokenizer.save(PATHS.question_vocab_file)
answer_vocab.save(PATHS.vocab_file)


# ---------------------------------------------------------------------------
# 2. Model + trainer.
# ---------------------------------------------------------------------------
model = create_vqa_model(
    vocab_size=tokenizer.vocab_size,
    num_answers=MODEL.num_answers,
    use_attention=True,
    embed_dim=MODEL.embed_dim,
)
for name, count in model.get_num_parameters().items():
    print(f"  params[{name}] = {count:,}")

trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    device=device,
    learning_rate=TRAINING.learning_rate,
    weight_decay=TRAINING.weight_decay,
    num_epochs=NUM_EPOCHS,
    use_amp=(device == "cuda"),
    checkpoint_dir=PATHS.checkpoint_dir,
)

# ---------------------------------------------------------------------------
# 3. Train (saves best_model.pth + checkpoints under PATHS.checkpoint_dir).
# ---------------------------------------------------------------------------
history = trainer.train(patience=TRAINING.patience)

history_path = Path(PATHS.checkpoint_dir) / "training_history.json"
with open(history_path, "w") as f:
    json.dump(history, f, indent=2)
print(f"Saved training history -> {history_path}")


# ---------------------------------------------------------------------------
# 4. Honest evaluation report (final validation metrics + best val accuracy).
# ---------------------------------------------------------------------------
final_val = trainer.validate()
report = (
    "VQA Baseline — Honest Evaluation\n"
    "================================\n"
    f"Samples used (train+val): {TOTAL_SAMPLES}\n"
    f"Epochs: {NUM_EPOCHS}\n"
    f"Best val accuracy (top-1): {trainer.best_val_accuracy:.4f}\n"
    f"Final val accuracy (top-1): {final_val['accuracy']:.4f}\n"
    f"Final val accuracy (top-5): {final_val.get('accuracy_top5', float('nan')):.4f}\n"
    f"Final val loss: {final_val['loss']:.4f}\n"
)
report_path = Path(PATHS.checkpoint_dir) / "evaluation_report.txt"
report_path.write_text(report, encoding="utf-8")
print("\n" + report)
print(f"Saved evaluation report -> {report_path}")
print("\nDownload best_model.pth, training_history.json, evaluation_report.txt "
      "and the two vocab JSONs from the notebook Output tab.")
