# Skin Disease Detection · DermaLens

DermaLens is a local research workspace for seven-class classification of dermoscopic images. It combines a PyTorch training pipeline with a FastAPI web interface. Inspect ranked scores, compare a sample with its dataset label, toggle a Grad-CAM overlay and download a JSON report. The model details page shows the performance of the loaded checkpoint.

**Research use only.** The classifier assigns scores even to unrelated images. A prediction cannot diagnose or exclude a condition. Check the [model card](docs/MODEL_CARD.md) for the measured error rates and limitations of the reference run.

[![DermaLens model details with the reference run’s test metrics and class breakdown](docs/model-details.png)](docs/MODEL_CARD.md)

## Start the workspace

Use Python 3.11 or newer. Install the dependencies from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If you already have a trained checkpoint, supply its path and open [localhost:7860](http://127.0.0.1:7860/).

```bash
python scripts/predict.py --demo --model models/checkpoints/calibrated.pth
```

The app binds to the local machine. If the seven example files are present in the prepared HAM10000 test directory, it loads a sample and runs the model. Use `--no-samples` to start with a blank viewer. The UI also works with `best_model.pth`, though that training checkpoint lacks the post-training calibration and test report. Without weights the app shows an offline state.

- Drop a JPEG, PNG or WebP onto the viewer or use **Upload image**.
- Select **Grad-CAM** to inspect contributions to the leading score. Zoom in and drag to pan. The overlay does not establish the lesion boundary.
- **History** holds up to 20 image results in the current tab. Clear it or reload to discard them.
- **Download report** saves class scores, model metadata and any available attribution grid. The report includes the filename. It omits the source image.

The UI serves its fonts, icons, JavaScript and styles locally. No frontend build is required. The legacy Gradio interface remains available via `--gradio`.

## Train from a fresh clone

Datasets, weights and generated evaluation files are excluded from Git. Obtain [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and place its metadata and image directories under `data/raw/skin-cancer-mnist-ham10000/`. The preparation and audit scripts use only the Python standard library.

```bash
DATA=data/raw/skin-cancer-mnist-ham10000
python scripts/prepare_data.py --source "$DATA" --format ham10000 --operation hardlink
python scripts/audit_data.py data/grouped --metadata "$DATA/HAM10000_metadata.csv" --require-groups
python scripts/train.py --config configs/default.yaml --workers 4
python scripts/evaluate.py --model models/checkpoints/best_model.pth \
  --calibrate-to models/checkpoints/calibrated.pth
python scripts/predict.py --demo --model models/checkpoints/calibrated.pth
```

Hard links save disk space. Treat linked images as read-only, or omit `--operation hardlink` to copy them. The first pretrained run may download ImageNet weights. Use `--workers 0` for in-process loading. The default device preference is CUDA, then Apple MPS, then CPU.

The default [configuration](configs/default.yaml) uses ResNet-18, a faster learning rate for the classifier head, inverse square-root class weights from the training split and validation macro F1 for checkpoint selection. The scheduler uses validation log loss. Training writes the best and latest states to `models/checkpoints/`, plus history and metrics to `models/logs/`.

Evaluation fits one temperature on validation logits only when `--calibrate-to` is provided. It evaluates on the test split and writes the full report, confusion matrix, ROC curves and precision–recall curves to `output/evaluation/`. Use `--no-plots` for a JSON-only report. Keep the test split out of hyperparameter selection.

## Run inference and export

```bash
MODEL=models/checkpoints/calibrated.pth
python scripts/predict.py --model "$MODEL" --image /path/to/image.jpg
python scripts/predict.py --model "$MODEL" --directory /path/to/images --batch_size 16
python scripts/export_model.py --model "$MODEL" --device cpu --output models/exports/model.ts
MODEL_PATH="$MODEL" python -m uvicorn src.inference.api:app --host 127.0.0.1 --port 8000
```

TorchScript returns logits. Use the class order, input size, normalization and temperature in `model.ts.json` to reproduce the Python scores. The HTTP service exposes the workspace at `/` in a browser and its API documentation at `/docs`.

## Verify

```bash
python -m pytest -q
```

Tests use generated images and local model instances. They require neither HAM10000 nor downloaded weights.

[Data preparation and audits](docs/DATASET.md) · [Architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) · [Reference evaluation](docs/MODEL_CARD.md)

## License

MIT. The bundled Inter font has its own [SIL Open Font License](src/inference/web/inter-LICENSE.txt). Dataset terms apply separately.
