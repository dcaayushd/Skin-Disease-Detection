"""Check separation of image scores, optional context and validation calibration."""

import numpy as np
import pytest

from src.models.fusion import (
    apply_head,
    combine,
    context,
    fit_blend,
    fit_context,
    normalize_blocks,
    read_context,
    select_blend,
)


def test_context_uses_only_inference_fields_and_preserves_order(tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text(
        "image_id,dx,dx_type,age,sex,localization\n"
        "a,mel,histo,65,male,back\n"
        "b,nv,follow_up,65,male,back\n"
        "c,df,other,,unknown,unknown\n"
    )
    a, b, c = read_context(path, ["b", "a", "c"])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(c, context(None, "unknown", "unknown"))
    with pytest.raises(ValueError):
        read_context(path, ["missing"])
    with pytest.raises(ValueError):
        read_context(path, ["a", "a"])
    with pytest.raises(ValueError):
        context(float("nan"), "male", "back")


def test_normalize_blocks_separately():
    x = np.array([[[3.0, 4.0], [0.0, 0.0]], [[0.0, 1.0], [10.0, 0.0]]])
    np.testing.assert_allclose(normalize_blocks(x), [[0.6, 0.8, 0, 0], [0, 1, 1, 0]])


def test_head_and_calibration():
    y = np.tile(np.arange(7), 5)
    x = np.eye(7)[y]
    head = fit_context(x, y)
    good = apply_head(x, head)
    scores = np.stack([good, -good], 1)
    blend = fit_blend(scores, y)
    assert blend["scales"][0] > blend["scales"][1] >= 0
    assert np.array_equal(combine(scores, blend).argmax(1), y)
    with pytest.raises(ValueError):
        fit_blend(scores * np.nan, y)


def test_selection_rejects_melanoma_regression():
    y = np.tile(np.arange(7), 10)
    original = np.eye(7)[y] * 10
    original[1::7, 2] = 12
    worse = np.eye(7)[y] * 10
    worse[0, 1] = 30
    assert select_blend(worse[:, None], y, original) is None
    assert select_blend(np.eye(7)[y][:, None], y, original) is not None


def test_probe_roundtrip_and_batch_consistency(tmp_path):
    import torch
    from src.models.fusion import fit_probes, probe_logits

    x = np.eye(7, dtype=np.float32)
    states = fit_probes(x, np.arange(7))
    path = tmp_path / "heads.pth"
    torch.save(states, path)
    loaded = torch.load(path, weights_only=True)
    assert len(loaded) == 4
    scores = probe_logits(x, loaded)
    assert scores.shape == (7, 7)
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(probe_logits(x[:1], states), scores[:1], atol=1e-5)


def test_fusion_report_uses_all_photos_and_distinct_lesions():
    from scripts.fusion import report

    y = np.repeat(np.arange(7), 2)
    logits = np.eye(7)[y] * 5
    baseline = logits.copy()
    logits[0, 1] = 6
    result = report(dict(y=y, groups=[f"g{i}" for i in y]), logits, baseline)
    assert result["correct"] == 13
    assert result["samples"] == 14
    assert result["lesions"]["samples"] == 7
    assert result["per_class"]["melanoma"]["recall"] == 0.5
    assert result["intervals"]["groups"] == 7
    assert result["intervals"]["paired_change"]["accuracy"][0] < 0
