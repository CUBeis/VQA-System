"""Proves the architecture can learn: overfit a tiny fixed-target batch.
If this passes, gradient flow / architecture are fine and any real-data
failure is a data problem (see docs/DEBUGGING_STORY.md)."""
import torch
import torch.nn as nn

from models.vqa_model import create_vqa_model
from utils.config import get_device


def test_model_overfits_tiny_batch():
    torch.manual_seed(42)
    device = get_device()
    model = create_vqa_model(vocab_size=100, num_answers=10, embed_dim=32,
                             use_attention=True).to(device)
    images = torch.randn(4, 3, 224, 224, device=device)
    token_ids = torch.randint(0, 100, (4, 10), device=device)
    mask = torch.ones(4, 10, device=device)
    targets = torch.ones(4, dtype=torch.long, device=device)  # all class 1

    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    first_loss = None
    acc = 0.0
    for _ in range(40):
        opt.zero_grad()
        logits, _ = model(images, token_ids, mask)
        loss = crit(logits, targets)
        loss.backward(); opt.step()
        if first_loss is None:
            first_loss = loss.item()
        acc = (logits.argmax(-1) == targets).float().mean().item()

    assert acc == 1.0, f"Model failed to overfit (acc={acc}); architecture/grad-flow bug"
    assert loss.item() < first_loss, "Loss did not decrease"
