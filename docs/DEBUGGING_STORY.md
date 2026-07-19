# Root-Cause Debugging Story: "The Model That Learned Nothing"

## Symptom
The original course model reported **~0.08% training accuracy and 0% top-1 on
500 eval samples** (random chance on 1000 classes is 0.1%), while the README
claimed 53–80%. A checkpoint existed, but it had effectively learned nothing.

## Isolating the fault
An overfit test (`tests/test_overfit.py`) memorizes a tiny synthetic batch. If
the model can fit 4 examples, gradient flow and the architecture are fine and the
fault is in the data pipeline. (Outcome: it reaches 100% on the batch — the
architecture was never the problem.)

## Root cause
The data loader paired **VQA v2 questions indexed to COCO 2014 image IDs**
(`v2_OpenEnded_mscoco_val2014_questions.json`) with images from the **COCO 2017**
split (`coco_val2017/images`). Those image-ID sets barely overlap, so
`Dataset.__len__` collapsed to near-zero resolvable pairs — the model trained on
almost no real samples and converged to the class prior (i.e. noise).
A quick intersection probe of the two image-ID sets confirmed the near-zero
overlap that surfaced this.

## Fix
Use an aligned VQA v2 source (matching question split ↔ image split) and add a
load-time integrity assertion that fails loudly if resolvable pairs fall below a
threshold — so silent 0-sample training can never recur. (Implemented in Phase 1.)

## Lesson
A model at exactly chance accuracy is usually a **data** bug, not a model bug.
Prove learnability on a tiny batch first; assert dataset size before training.
