# Skin Disease Detection · DermaLens

DermaLens is a local research workspace for seven-class classification of dermoscopic images. It combines a PyTorch training pipeline with a FastAPI web interface. Inspect ranked scores and Grad-CAM overlays, review batches of up to 50 images, and compare checkpoints on the same test lesions. The model details page shows the leading errors for each dataset label.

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
python scripts/predict.py --demo --model models/checkpoints/review.pth
```

The four-view example uses `review.pth`. Substitute `calibrated.pth` to run the original single-view checkpoint. The app binds to the local machine. If the seven example files are present in the prepared HAM10000 test directory, it loads a sample and runs the model. Use `--no-samples` to start with a blank viewer. The UI also works with `best_model.pth`, though that training checkpoint lacks the post-training calibration and test report. Without weights the app shows an offline state.

- Drop a JPEG, PNG or WebP onto the viewer or use **Upload image**.
- Select **Grad-CAM** to inspect contributions to the leading score. Zoom in and drag to pan. The overlay does not establish the lesion boundary.
- Open **Batch** or drop several images onto the viewer. Sort by confidence or review flag, filter failures, and select a row for Grad-CAM. **Export CSV** saves all rows in upload order, including filenames, class scores and errors. Clearing the batch releases its images. Opened analyses have a separate history.
- Expand the view agreement line to see the leading class for each flip. A top score below 50% or a change of leading class raises a review flag. The reference four-view run still made **114 unflagged errors**.
- In **Model details**, open the baseline comparison and select a dataset label to explore the confusion counts. Earlier checkpoints may lack these aggregates.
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

With `--calibrate-to`, evaluation fits a temperature on validation logits and saves a separate inference checkpoint. It scores the test split and writes the full report, confusion matrix, ROC curves and precision–recall curves to `output/evaluation/`. Use `--no-plots` for a JSON-only report. Keep the test split out of hyperparameter selection.

## Fine-tune and compare checkpoints

Use the same grouped split as the initial training run. The [second-stage configuration](configs/finetune.yaml) starts from `best_model.pth`, adds random crops and runs six epochs with cosine learning rate decay. It writes weights and logs under `output/finetune/`. Override the source with `--init-from` if needed.

```bash
python scripts/train.py --config configs/finetune.yaml --workers 4
CANDIDATE=output/finetune/checkpoints/best_model.pth
python scripts/evaluate.py --model models/checkpoints/best_model.pth --tta --validation-only
python scripts/evaluate.py --model "$CANDIDATE" --tta --validation-only
```

Compare validation macro F1 and calibrated log loss before selecting a configuration. The reference run selected the second-stage checkpoint with four views. The following command fits its own temperature and scores both checkpoints on the same test images.

```bash
python scripts/evaluate.py --model "$CANDIDATE" --tta \
  --compare-to models/checkpoints/calibrated.pth \
  --calibrate-to models/checkpoints/review.pth --output_dir output/finetune/comparison
python scripts/predict.py --demo --model models/checkpoints/review.pth
```

On this split, accuracy increased from 83.42% to 84.95%, but melanoma recall fell from 62.3% to 59.9%. The [model card](docs/MODEL_CARD.md) reports per-class changes and paired bootstrap intervals. Four-view scoring processes four times as many inputs. Reduce `--batch_size` if memory is limited.

## Run inference and export

```bash
MODEL=models/checkpoints/review.pth
python scripts/predict.py --model "$MODEL" --image /path/to/image.jpg
python scripts/predict.py --model "$MODEL" --directory /path/to/images --batch_size 16
python scripts/export_model.py --model "$MODEL" --device cpu --output models/exports/review.ts
MODEL_PATH="$MODEL" python -m uvicorn src.inference.api:app --host 127.0.0.1 --port 8000
```

TorchScript includes the checkpoint’s view aggregation and returns raw logits. Pass the original normalized tensor once, then divide logits by the temperature from `review.ts.json` before softmax. The sidecar also records class order and preprocessing. The HTTP service exposes the workspace at `/` in a browser and its API documentation at `/docs`.

## Verify

```bash
python -m pytest -q
```

Tests use generated images and local model instances. They require neither HAM10000 nor downloaded weights.

[Data preparation and audits](docs/DATASET.md) · [Architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) · [Reference evaluation](docs/MODEL_CARD.md)

## License

MIT. The bundled Inter font has its own [SIL Open Font License](src/inference/web/inter-LICENSE.txt). Dataset terms apply separately.
