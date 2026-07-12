# Skin Disease Detection

PyTorch image classification pipeline for dermatoscopic skin lesion datasets. The project includes dataset preparation, stratified loading, transfer learning models, training checkpoints, evaluation reports, batch prediction, a FastAPI service, and a Gradio demo.

> Clinical note: this repository is an ML engineering project, not a medical device. Do not use predictions for diagnosis without proper validation, calibration, clinical review, and regulatory approval.

## What Is Included

- Dataset preparation CLI for folder, CSV, and HAM10000-style sources
- Prepared `train/val/test/<class>` dataset layout with `manifest.csv`
- Custom CNN and transfer learning models: ResNet, EfficientNet, DenseNet, VGG, MobileNetV3
- Training loop with checkpointing, early stopping, LR scheduling, TensorBoard, CSV metrics
- Evaluation with classification, healthcare-specific metrics, plots, and JSON output
- Inference via Python CLI, FastAPI, and Gradio
- TorchScript export for deployment handoff

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Conda is also supported:

```bash
conda env create -f environment.yml
conda activate skin-disease-detection
```

## Data Preparation

Use `scripts/prepare_data.py` to normalize raw datasets into a reproducible `data/processed` layout.

For a folder dataset:

```bash
python scripts/prepare_data.py \
  --source /path/to/dataset \
  --output data/processed \
  --format folder
```

Expected folder input:

```text
/path/to/dataset/
  melanoma/
  melanocytic_nevus/
  basal_cell_carcinoma/
  actinic_keratosis/
  benign_keratosis/
  dermatofibroma/
  vascular_lesion/
```

For HAM10000:

```bash
python scripts/prepare_data.py \
  --source /path/to/HAM10000 \
  --format ham10000 \
  --metadata /path/to/HAM10000/HAM10000_metadata.csv \
  --output data/processed
```

Useful options:

```bash
python scripts/prepare_data.py --source /path/to/dataset --dry-run
python scripts/prepare_data.py --source /path/to/dataset --split train:0.8 val:0.1 test:0.1
python scripts/prepare_data.py --source /path/to/dataset --overwrite
```

The output is:

```text
data/processed/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
  test/<class_name>/*.jpg
  manifest.csv
  class_to_idx.json
```

## Train

```bash
python scripts/train.py --config configs/default.yaml
```

By default the config reads `data/processed`, uses `device: auto`, and saves checkpoints to:

```text
models/checkpoints/best_model.pth
```

Override paths or device when needed:

```bash
python scripts/train.py --data_dir data/processed --device cpu
```

## Evaluate

```bash
python scripts/evaluate.py \
  --model models/checkpoints/best_model.pth \
  --config configs/default.yaml \
  --output_dir output/evaluation
```

Evaluation writes metrics JSON and plots under `output/evaluation`.

## Predict

Single image:

```bash
python scripts/predict.py \
  --model models/checkpoints/best_model.pth \
  --image /path/to/image.jpg
```

Directory:

```bash
python scripts/predict.py \
  --model models/checkpoints/best_model.pth \
  --directory /path/to/images
```

Gradio demo:

```bash
python scripts/predict.py --model models/checkpoints/best_model.pth --demo
```

## API

```bash
MODEL_PATH=models/checkpoints/best_model.pth \
uvicorn src.inference.api:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health`
- `GET /classes`
- `POST /predict`
- `POST /predict_batch`
- `POST /top_k`

## Export

```bash
python scripts/export_model.py \
  --model models/checkpoints/best_model.pth \
  --output models/exports/model.ts
```

## Project Structure

```text
src/
  data/          Dataset, transforms, loaders
  models/        CNN, transfer learning, ensemble models
  training/      Trainer, optimizer, scheduler, callbacks
  evaluation/    Metrics, evaluator, visualizations
  inference/     Predictor and FastAPI app
scripts/
  prepare_data.py
  train.py
  evaluate.py
  predict.py
  export_model.py
configs/
  default.yaml
docs/
  API.md
  ARCHITECTURE.md
  DATASET.md
```

## Verification

```bash
python -m pytest
```

If you are using a fresh virtualenv, install dependencies first with `pip install -r requirements.txt`.

## License

MIT
