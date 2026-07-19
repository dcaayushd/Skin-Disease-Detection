# Local inference API

Run the service from the repository root. It loads a checkpoint once at startup.

```bash
MODEL_PATH=models/checkpoints/study.pth DEVICE=auto \
  python -m uvicorn src.inference.api:app --host 127.0.0.1 --port 8000
```

Open [the workspace](http://127.0.0.1:8000/) or [the interactive API reference](http://127.0.0.1:8000/docs). Keep the service local. It has no authentication or production traffic controls.

## Routes

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/` | HTML for browsers requesting HTML, otherwise a JSON service description |
| GET | `/health` | Model availability, device, enabled example names and dataset labels |
| GET | `/classes` | Ordered label list and output count |
| GET | `/model_info` | Loaded model metadata and any saved evaluation aggregates |
| POST | `/predict` | One multipart `file`. Supports `threshold`, `explain`, `explain_all` and `check_input` |
| POST | `/predict_batch` | Up to 50 multipart `files` fields. Supports `threshold` and `check_input`. Results follow submission order |
| POST | `/top_k` | One `file` and a positive integer `k`, capped at the class count |
| POST | `/predict_url` | Retired. Returns 410 and never fetches a remote URL |

```bash
curl -F "file=@example.jpg" "http://127.0.0.1:8000/predict?explain_all=true&check_input=true"
curl -F "files=@first.jpg" -F "files=@second.jpg" "http://127.0.0.1:8000/predict_batch?check_input=true"
curl -F "file=@example.jpg" "http://127.0.0.1:8000/top_k?k=3"
```

A single response contains `filename` and `result`. A batch contains `total_images` and `results`. Each item has a filename and either a result or an error. Match rows by position because filenames can repeat.

## Reading a result

- `class` and `class_id` identify the highest scoring label. `confidence` and `probability` are aliases for its score. `probabilities` contains all scores in checkpoint order.
- `threshold` defaults to 0.5 and accepts values from 0 to 1. `threshold_met` compares only the top score to that threshold. It has no clinical validation.
- `view_predictions` lists the leading class for the original and, if enabled, horizontal, vertical and double reflections.
- `candidates` starts with the leading class. A model with a review policy appends other labels meeting their own validation cutoffs in descending score order. Changing `threshold` leaves this list and the class ranking intact.
- `review_reasons` can contain `low_score`, `view_disagreement` or `multiple_candidates`. Empty flags do not establish correctness.
- `explain=true` adds a row-major `heatmap` of Grad-CAM intensities from 0 to 255 for the leading class. `explain_all=true` also returns a `heatmaps` dictionary keyed by class. Each map is normalized independently. A null map means no positive contribution was available. Attribution describes a model score and does not establish a lesion boundary.

## Input handling

The server reads still JPEG, PNG and WebP images up to 10 MiB and 16 million pixels per image. It applies EXIF orientation and composites transparent pixels on the same pale background as the viewer. A request can fail with 413 for size, 415 for format or decoding, 422 for invalid parameters, or 503 for an unavailable model. A batch of more than 50 items returns 400. Per-image failures leave other batch items available.

The browser enables `check_input=true`. This rejects a solid image with 422 and adds `input_quality` to valid results. This object contains source width and height, maximum 5th–95th percentile channel spread measured at 96 × 96, and a list of technical warnings.

| Warning | Trigger |
| --- | --- |
| `upscaled` | Either original dimension falls below the corresponding model dimension |
| `aspect_ratio` | The aspect ratio changes by more than a factor of two on resizing |
| `low_contrast` | All three channel spreads are below 16 intensity levels |

These heuristics cannot identify unfamiliar content or determine clinical suitability. The browser includes warnings in its flagged filter. Model evaluation counts only model review reasons.

## Model metadata

`/model_info` reports the architecture, device, parameters, input dimensions, class order, temperature and `tta` flag. `epoch` includes preceding training stages. A two-model checkpoint reports each member's architecture and epoch under `members`. `review_policy` stores the validation target, cutoffs and number of validation lesions per class when enabled.

`evaluation` may include the image-level confusion matrix, class statistics, review workload, occupied confidence bins and `lesions` with one prediction per lesion. With `--compare-to`, `baseline` holds the comparison metrics and `intervals.paired_change` gives 95% intervals for current minus baseline on grouped data. Changes in accuracy and recall are fractions. Individual test predictions stay in the local evaluation directory.

For each class, `per_class[name].candidate_count` counts all images where the label appears in the candidate list, including leading predictions. `included` counts only those with the same dataset label. Divide `included` by `support` for class-specific list coverage. The difference between `candidate_count` and `included` is the number of suggestions on images with a different reference label.

Without a loaded checkpoint, model routes return 503. The interface can still render the bundled `/assets/reference.json` report. It never uses that report to answer prediction requests.

## Python

```python
from PIL import Image
from src.inference.predictor import BatchPredictor, SkinDiseasePredictor

predictor = SkinDiseasePredictor("models/checkpoints/study.pth")
with Image.open("example.jpg") as image:
    result = predictor.predict_from_pil(image, explain_all=True)
print(result["candidates"], result["review_reasons"])
directory = BatchPredictor(predictor, batch_size=16)
directory.save_predictions(directory.predict_directory("images"), "scores.json")
```

Use `predict_tensors(batch)` for already normalized NCHW tensors. It returns a list even for a batch of one.

## Configuration and privacy

An explicit `--model` takes precedence over `MODEL_PATH`. If neither is set, the launcher tries `study.pth`, `review.pth`, `calibrated.pth` and `best_model.pth` in that order under `models/checkpoints/`. Use a trusted checkpoint and specify it explicitly to reproduce a run. `DEVICE=auto` selects CUDA, MPS or CPU. `SAMPLE_DIR` opts the API into serving seven named examples when present. The local demo enables them on loopback unless started with `--no-samples`.

The browser submits a generic filename, and the server maintains no upload archive. A multipart parser may spool uploads to temporary storage during a request. Browser history, batch previews, downloaded reports and CSVs can contain filenames or sensitive results. Clear both workspaces and handle exports accordingly.
