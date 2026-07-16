"""Integration tests using a small real checkpoint, no dataset or downloads."""

import io
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.inference import api
from src.inference.predictor import BatchPredictor, SkinDiseasePredictor
from src.models.attribution import grad_cam
from src.models.runtime import build_model, load_checkpoint


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(42)
    model = build_model("lightweight", 2)
    path = tmp_path / "test.pth"
    torch.save(
        dict(
            model_state_dict=model.state_dict(),
            architecture="lightweight",
            class_names=["test_x", "test_y"],
            num_classes=2,
            image_size=[48, 32],
            mean=[0.0] * 3,
            std=[1.0] * 3,
            temperature=2.0,
            epoch=2,
        ),
        path,
    )
    return path


@pytest.fixture
def upload():
    content = io.BytesIO()
    Image.new("RGB", (64, 48), (255, 60, 30)).save(content, format="PNG")
    return ("test.png", content.getvalue(), "image/png")


@pytest.fixture
def client(checkpoint):
    with TestClient(api.create_app(checkpoint, device="cpu", sample_dir=False)) as test_client:
        yield test_client


def test_unavailable_model_and_assets(tmp_path, upload):
    with TestClient(api.create_app(tmp_path / "missing.pth")) as client:
        assert not client.get("/health").json()["model_loaded"]
        assert client.post("/predict", files={"file": upload}).status_code == 503
        assert "DermaLens" in client.get("/", headers={"Accept": "text/html"}).text
        assert client.get("/assets/app.js").is_success
        assert "/predict" in client.get("/").json()["endpoints"]


def test_checkpoint_metadata_and_calibrated_tensor_inference(checkpoint, upload):
    predictor = SkinDiseasePredictor(checkpoint, device="cpu")
    image = Image.open(io.BytesIO(upload[1]))
    tensor = predictor.preprocess(image)
    assert tuple(tensor.shape) == (3, 48, 32)
    assert tensor[0].min() == 1
    result = predictor.predict_from_tensor(tensor)
    expected = (predictor.model(tensor[None]) / 2).softmax(1)[0]
    assert list(result["probabilities"]) == ["test_x", "test_y"]
    assert list(result["probabilities"].values()) == pytest.approx(expected.tolist())
    batch = predictor.predict_from_tensor(torch.stack([tensor, tensor]))
    assert [row["confidence"] for row in batch] == pytest.approx([result["confidence"]] * 2)
    assert predictor.get_model_info()["epoch"] == 3


def test_reject_bad_label_mapping_and_temperature(checkpoint):
    state = torch.load(checkpoint, weights_only=True)
    torch.save({**state, "class_names": ["a", "a"]}, checkpoint)
    with pytest.raises(ValueError, match="class count"):
        load_checkpoint(checkpoint)
    torch.save({**state, "temperature": 0}, checkpoint)
    with pytest.raises(ValueError, match="temperature"):
        load_checkpoint(checkpoint)


def test_threshold_is_request_local(client, upload):
    def predict(t):
        result = client.post("/predict", files={"file": upload}, params={"threshold": t})
        return result.json()["result"]["threshold_met"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(predict, [1, 0, 1, 0])) == [False, True, False, True]
    assert client.app.state.predictor.threshold == 0.5
    assert client.post("/predict?threshold=2", files={"file": upload}).status_code == 422


def test_grad_cam_preserves_scores_and_cleans_up_hooks(client, upload):
    result = client.post("/predict?explain=true", files={"file": upload}).json()["result"]
    model = client.app.state.predictor.model
    assert "heatmap" in result
    scores = client.post("/predict", files={"file": upload}).json()["result"]
    assert scores["confidence"] == pytest.approx(result["confidence"])
    assert "heatmap" not in scores
    assert all(p.grad is None for p in model.parameters())
    assert not model.features._forward_hooks
    with pytest.raises(IndexError):
        grad_cam(model, torch.ones(1, 3, 48, 32), 5)
    assert not model.features._forward_hooks


def test_resnet_cam_has_spatial_extent():
    model = build_model("resnet18", 3).eval()
    logits, cam = grad_cam(model, torch.rand(1, 3, 96, 96))
    assert tuple(logits.shape) == (1, 3)
    assert tuple(cam.shape) == (3, 3)
    assert 0 <= cam.min() <= cam.max() <= 1


def test_batch_retains_order_and_runs_one_forward(client, upload):
    model = client.app.state.predictor.model
    files = [("files", upload), ("files", ("bad.png", b"oops", "image/png")), ("files", upload)]
    with patch.object(model, "forward", wraps=model.forward) as forward:
        response = client.post("/predict_batch", files=files)
    rows = response.json()["results"]
    assert [row["filename"] for row in rows] == ["test.png", "bad.png", "test.png"]
    assert "error" in rows[1]
    assert rows[0]["result"] == rows[2]["result"]
    assert forward.call_count == 1
    assert forward.call_args[0][0].shape[0] == 2


def test_upload_limits_and_top_k(client, upload, monkeypatch):
    assert (
        client.post("/predict", files={"file": ("a.jpg", b"fake", "image/jpeg")}).status_code == 415
    )
    assert client.post("/predict_url").status_code == 410
    assert client.post("/top_k?k=0", files={"file": upload}).status_code == 422
    ranked = client.post("/top_k?k=6", files={"file": upload}).json()["top_k"]
    assert len(ranked) == 2 and ranked[0]["confidence"] >= ranked[1]["confidence"]
    monkeypatch.setattr(api, "MAX_PIXELS", 64)
    assert client.post("/predict", files={"file": upload}).status_code == 413
    monkeypatch.setattr(api, "MAX_BYTES", 4)
    assert client.post("/predict", files={"file": upload}).status_code == 413


def test_directory_batch_preserves_failures(tmp_path, checkpoint, upload):
    predictor = SkinDiseasePredictor(checkpoint, device="cpu")
    for name in ("a.png", "b.PNG", "c.Png"):
        (tmp_path / name).write_bytes(upload[1])
    (tmp_path / "invalid.jpg").write_bytes(b"bad")
    with patch.object(predictor.model, "forward", wraps=predictor.model.forward) as forward:
        results = BatchPredictor(predictor, batch_size=2).predict_directory(tmp_path)
    assert len(results) == 4 and "error" in results["invalid.jpg"]
    assert forward.call_count == 2


def test_sample_allowlist_and_labels(tmp_path, checkpoint, upload):
    folder = tmp_path / "test_x"
    folder.mkdir()
    sample = f"ISIC_{api.SAMPLE_IDS[0]}.jpg"
    (folder / sample).write_bytes(upload[1])
    (folder / "private.jpg").write_bytes(upload[1])
    with TestClient(api.create_app(checkpoint, device="cpu", sample_dir=tmp_path)) as client:
        health = client.get("/health").json()
        assert health["samples"] == [sample]
        assert health["sample_labels"] == {sample: "test_x"}
        assert client.get("/samples/private.jpg").status_code == 404
        assert client.get("/samples/" + sample).status_code == 200


def test_four_view_batch_and_explanation_use_the_same_scores(checkpoint, upload):
    state = torch.load(checkpoint, weights_only=True)
    torch.save({**state, "tta": True, "initial_epoch": 10}, checkpoint)
    with TestClient(api.create_app(checkpoint, device="cpu", sample_dir=False)) as client:
        assert client.get("/model_info").json()["epoch"] == 13
        result = client.post("/predict?explain=true&threshold=1", files={"file": upload}).json()[
            "result"
        ]
        assert len(result["view_predictions"]) == 4
        assert "low_score" in result["review_reasons"]
        assert "heatmap" in result
        response = client.post("/predict_batch?threshold=1", files=[("files", upload)] * 2)
        for row in response.json()["results"]:
            batch = row["result"]
            assert batch["probabilities"] == pytest.approx(result["probabilities"])
            assert batch["view_predictions"] == result["view_predictions"]
            assert batch["review_reasons"] == result["review_reasons"]
