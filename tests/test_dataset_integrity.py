import json
from pathlib import Path

import pytest
from PIL import Image

from data.dataset import VQADataset, DataIntegrityError


def _write_image(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (120, 120, 120)).save(path)


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _questions(image_id=42, qid=1):
    return {"questions": [
        {"question_id": qid, "image_id": image_id, "question": "what color is it"}]}


def _annotations(image_id=42, qid=1, answer="blue"):
    return {"annotations": [{
        "question_id": qid, "image_id": image_id,
        "multiple_choice_answer": answer,
        "answers": [{"answer": answer, "answer_confidence": "yes", "answer_id": 1}],
    }]}


def test_aligned_2017_naming_builds_samples(tmp_path):
    imgs = tmp_path / "images"
    _write_image(imgs / "000000000042.jpg")
    q = tmp_path / "q.json"; _write_json(q, _questions())
    a = tmp_path / "a.json"; _write_json(a, _annotations())
    ds = VQADataset(str(imgs), str(q), str(a))
    assert len(ds) == 1
    assert ds.num_images_resolved == 1


def test_2014_prefixed_naming_is_resolved(tmp_path):
    imgs = tmp_path / "images"
    _write_image(imgs / "COCO_val2014_000000000042.jpg")
    q = tmp_path / "q.json"; _write_json(q, _questions())
    a = tmp_path / "a.json"; _write_json(a, _annotations())
    ds = VQADataset(str(imgs), str(q), str(a))
    assert len(ds) == 1


def test_split_mismatch_raises_loudly(tmp_path):
    imgs = tmp_path / "images"
    _write_image(imgs / "000000000999.jpg")  # different id than the question
    q = tmp_path / "q.json"; _write_json(q, _questions(image_id=42))
    a = tmp_path / "a.json"; _write_json(a, _annotations(image_id=42))
    with pytest.raises(DataIntegrityError) as exc:
        VQADataset(str(imgs), str(q), str(a))
    assert "0" in str(exc.value) or "mismatch" in str(exc.value).lower()
