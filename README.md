# Skin Disease Detection · DermaLens

DermaLens is a local research workspace for seven-class classification of dermoscopic images. Train and compare PyTorch models on lesion-disjoint splits, inspect their errors and explore individual predictions in a FastAPI web interface.

**Research use only.** The classifier assigns scores even to unrelated images. A prediction cannot diagnose or exclude a condition. Check the [model card](docs/MODEL_CARD.md) for the measured error rates and limitations of the reference run.

The class-balanced web model identified **117 of 167 melanoma photos** on the internal test set, up from 96. Mean recall across seven classes rose from 71.0% to **76.9%**, and macro F1 rose from 0.730 to **0.753**. Overall accuracy fell from 86.09% to **85.49%** across 1,502 photos. The model missed more nevi, basal cell carcinomas and benign keratoses. It produced 82 false melanoma predictions, up from 44.

The review rules flagged 673 photos, catching 201 of 218 errors. Three melanoma misses went unflagged. See the [per-class comparison](docs/MODEL_CARD.md#class-balanced-image-model) and the [earlier image and context experiment](docs/FUSION.md).

[![DermaLens model details with the reference run’s test metrics and class breakdown](docs/model-details.png)](docs/MODEL_CARD.md)

## Start the workspace

Use Python 3.11 or newer. Install the dependencies from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Start the workspace and open [localhost:7860](http://127.0.0.1:7860/).

```bash
python scripts/predict.py --demo
```

**Without weights**, open **Model details** for a saved, interactive report of the HAM10000 reference run. Switch between per-image and per-lesion results, inspect errors in the confusion matrix and compare mean scores with observed accuracy. The app labels the reference report and leaves predictions offline.

**With weights**, pass `--model path/to/checkpoint.pth` or set `MODEL_PATH`. Otherwise the app looks under `models/checkpoints/` for `balanced.pth`, `study.pth`, `review.pth`, `calibrated.pth` and `best_model.pth` in that order. The app binds to loopback. It can load seven examples from the prepared test directory. Use `--no-samples` for a blank viewer.

- **Analysis** accepts JPEG, PNG and WebP files. It flags low resolution, low contrast and large aspect ratio changes. Uniform inputs are rejected. These checks cannot verify that an image belongs to a supported class.
- **Grad-CAM** shows each available class map. Pick a score, adjust opacity or drag the **Split** divider to inspect the original alongside the overlay. Zoom and pan together. Map colors are scaled separately and do not define a lesion boundary.
- **Review flags** mark a top score below 50%, disagreement among views or multiple candidates. Additional candidates use class-specific cutoffs learned on validation lesions. The leading class and ranking stay unchanged.
- **History** holds 20 results in the current tab. Select **Compare images** to inspect two originals, compare the same class map and measure score differences in percentage points. Swapping sides uses the stored results. Clear history or reload to discard them.
- **Batch** accepts up to 50 files. Filter by candidate class, flag or failure. Open a row to request maps or export all rows, including errors, as CSV in upload order. Clear the batch and History separately.
- **Download report** saves a JSON file with the filename, class scores, review reasons, model information and available attribution grids. The original photo is omitted. Handle filenames and results as sensitive data.

The UI serves its fonts, icons, JavaScript and styles locally. No frontend build is required. The legacy Gradio interface remains available via `--gradio`.

## Train from a fresh clone

Datasets, weights and per-image evaluation files stay outside Git. Only a report of aggregate results is bundled with the UI. Obtain [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and place its metadata and image directories under `data/raw/skin-cancer-mnist-ham10000/`. The preparation and audit scripts use only the Python standard library.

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

If interrupted, repeat the training command with `--resume`. It restores the last completed epoch, optimizer, schedule and logs. Keep the same configuration, data assignments and checkpoint directory. A new fine-tuning stage uses `--init-from`. See [the recovery notes](docs/ARCHITECTURE.md#recovery) for reproducibility limits.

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

## Compare training strategies

The [ResNet-50 configuration](configs/resnet50.yaml) uses ImageNet V2 weights, frozen early layers, a OneCycle schedule and square-image augmentations. The [lesion sampling experiment](configs/lesion.yaml) starts from the original ResNet-18 and rotates one photo per training lesion per epoch. Both write to separate directories under `output/`.

```bash
python scripts/train.py --config configs/resnet50.yaml --workers 4
python scripts/train.py --config configs/lesion.yaml --workers 4
R18=output/finetune/checkpoints/best_model.pth
R50=output/resnet50/checkpoints/best_model.pth
for MODEL in "$R18" "$R50" output/lesion/checkpoints/best_model.pth; do
  python scripts/evaluate.py --model "$MODEL" --validation-only --tta --batch_size 16
done
python scripts/evaluate.py --model "$R50" --blend-with "$R18" --validation-only \
  --tta --review-coverage 0.90 --batch_size 16
```

The blend averages the two models’ raw logits and fits one temperature. `--review-coverage 0.90` targets inclusion of each class on at least 90% of that class’s validation lesions, using the lowest true-class score across each lesion’s photos. It provides no guarantee on new data. The [model card](docs/MODEL_CARD.md) records the selection and its trade-offs.

The earlier two-model run selected the equal blend for its higher validation macro F1 and lower log loss. The full command below compares it with the previous four-view ResNet-18. You can omit `--compare-to` if you have no baseline checkpoint.

```bash
python scripts/evaluate.py --model "$R50" --blend-with "$R18" --tta \
  --review-coverage 0.90 --batch_size 16 --compare-to models/checkpoints/review.pth \
  --calibrate-to models/checkpoints/study.pth --output_dir output/study/evaluation \
  --reference-json output/study/reference.json
python scripts/predict.py --demo --model models/checkpoints/study.pth
```

`study.pth` contains both models, their input settings, the shared temperature, the candidate cutoffs and aggregate test results. It can run without either source checkpoint. This configuration processes four orientations through each of two networks, so it takes more memory and time than a single model. For a smaller deployment, retain the ResNet-18 checkpoint. Use `--reference-json` to generate a separate aggregate report. The bundled offline copy is at `src/inference/web/reference.json`. Keep the full per-image evaluation file outside the web directory.

## Reproduce the class-balanced web model

After creating `study.pth`, run the following from the repository root with the original grouped dataset. Fitting downloads generic transformer weights on the first run. The resulting web checkpoint is self-contained and needs timm installed. It uses images only.

```bash
python scripts/fusion.py fit
python scripts/balance.py
python scripts/evaluate.py --model output/accuracy/balanced-val.pth --reuse-calibration \
  --compare-to models/checkpoints/study.pth --data_dir data/grouped --batch_size 8 \
  --calibrate-to models/checkpoints/balanced.pth --output_dir output/balanced \
  --reference-json output/balanced/reference.json --no-plots
python scripts/predict.py --demo --model models/checkpoints/balanced.pth
```

The balance step fits class adjustments, temperature and review cutoffs on validation photos. The evaluation step keeps them fixed and attaches the test report. The app can also open the bundled report without weights.

## Run inference and export

The examples below use the smaller two-model checkpoint. For the class-balanced version set `MODEL=models/checkpoints/balanced.pth`.

```bash
MODEL=models/checkpoints/study.pth
python scripts/predict.py --model "$MODEL" --image /path/to/image.jpg
python scripts/predict.py --model "$MODEL" --directory /path/to/images --batch_size 16
python scripts/export_model.py --model "$MODEL" --device cpu --output models/exports/study.ts
MODEL_PATH="$MODEL" python -m uvicorn src.inference.api:app --host 127.0.0.1 --port 8000
```

TorchScript includes the checkpoint’s view aggregation and returns raw logits. Pass the original normalized tensor once, then divide logits by the temperature from `study.ts.json` before softmax. The sidecar also records class order, preprocessing, ensemble member information and any review cutoffs. The aggregate logits alone cannot reproduce per-view disagreement. The HTTP service exposes the workspace at `/` in a browser and its API documentation at `/docs`.

## Verify

```bash
python -m pytest -q
```

Python tests use generated images and local model instances. They need neither HAM10000 nor downloaded weights.

The optional browser suite exercises a running calibrated demo with all seven examples enabled. It requires Node.js, Playwright Core and a local Chromium-based browser. Set `BROWSER_PATH` to the executable. Screenshots are disabled unless `SCREENSHOTS` points to a directory.

```bash
DEPS=$(mktemp -d)
npm install --prefix "$DEPS" playwright-core
NODE_PATH="$DEPS/node_modules" BROWSER_PATH=/path/to/chromium node tests/browser/workspace.cjs
```

[Data preparation and audits](docs/DATASET.md) · [Architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) · [Reference evaluation](docs/MODEL_CARD.md)

## License

MIT. The bundled Inter font has its own [SIL Open Font License](src/inference/web/inter-LICENSE.txt). Dataset terms apply separately.
