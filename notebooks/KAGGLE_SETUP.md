# Training the VQA Baseline on Kaggle (free GPU)

This produces the **honest** baseline benchmarks. Nothing is downloaded to your
machine — the dataset is attached directly to the Kaggle notebook.

## The one rule that fixes the original bug

VQA v2 questions are indexed to the **COCO 2014** image splits. The original
project paired them with **COCO 2017** images, so zero images resolved and the
model trained on nothing.

> ✅ Use **COCO `val2014`** images with the **`val2014`** questions/annotations.
> ❌ Do **not** use COCO `val2017` images.

The `preflight()` check in `kaggle_train.py` enforces this: if the images and
questions don't line up, it aborts with a clear message *before* using any GPU.

## Steps

1. **Create a Kaggle notebook** and enable the GPU accelerator
   (Settings → Accelerator → GPU).

2. **Attach the code** — either fork/clone this repo into the notebook, or add it
   as a Kaggle Dataset / GitHub source so `data/`, `models/`, `training/`,
   `utils/`, and `notebooks/` are importable.

3. **Attach a VQA v2 dataset** that contains, for the 2014 val split:
   - `v2_OpenEnded_mscoco_val2014_questions.json`
   - `v2_mscoco_val2014_annotations.json`
   - the matching **COCO val2014 images** (filenames like
     `COCO_val2014_000000XXXXXX.jpg`)

   Search Kaggle for "VQA v2" and pick a dataset that bundles these (e.g.
   datasets mirroring the official visualqa.org val split). If images and
   annotations are in separate datasets, attach both.

4. **Find the mount paths** — run in a cell:
   ```python
   import os; print(os.listdir("/kaggle/input"))
   ```
   Drill down until you find the images folder and the two JSON files.

5. **Edit the four EDIT-ME paths** at the top of `notebooks/kaggle_train.py`
   (`IMAGES_DIR`, `QUESTIONS_FILE`, `ANNOTATIONS_FILE`, and optionally the
   `TOTAL_SAMPLES` / `NUM_EPOCHS` / `BATCH_SIZE` scale knobs).

6. **Run it:**
   ```python
   %run notebooks/kaggle_train.py
   ```
   - If paths are wrong you get a loud `DATA MISMATCH` message immediately.
   - Otherwise it trains, then prints and saves an honest evaluation report.

7. **Download the outputs** from the notebook's Output tab (`/kaggle/working`):
   - `best_model.pth`
   - `training_history.json`
   - `evaluation_report.txt`
   - `answer_vocab.json`, `question_vocab.json`

8. **Report the numbers honestly** — paste the top-1/top-5 accuracy from
   `evaluation_report.txt` into the README "Results" section, and link the public
   notebook. Whatever the number is, it's real.

## Notes

- Free Kaggle GPU sessions run up to ~9–12h; `TOTAL_SAMPLES=30000` / `12` epochs
  fits comfortably. Scale up for a stronger number if you have session budget.
- If you later want a higher ceiling, the plan's optional step is to swap the
  from-scratch encoders for pretrained backbones while keeping the custom
  cross-attention fusion — a follow-up, not required to make the baseline learn.
