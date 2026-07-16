# Local inference API

Start the server from the repository root. The checkpoint is loaded once at startup.

```bash
MODEL_PATH=models/checkpoints/review.pth DEVICE=auto \
  python -m uvicorn src.inference.api:app --host 127.0.0.1 --port 8000
```

Open [the workspace](http://127.0.0.1:8000/) or [the interactive API reference](http://127.0.0.1:8000/docs). Use this service locally. It has no authentication or production traffic controls.

## Routes

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/` | HTML for browsers requesting HTML, otherwise a JSON service description |
| GET | `/health` | Model availability, device and enabled example names and labels |
| GET | `/classes` | Ordered label list and output count |
| GET | `/model_info` | Architecture, device, model size, preprocessing dimensions, calibration and aggregate performance when saved |
| POST | `/predict` | Multipart field `file`. Optional `threshold` in [0, 1] and `explain=true` |
| POST | `/predict_batch` | Up to 50 repeated `files` fields. Returns results or per-file errors in submission order |
| POST | `/top_k` | One `file` and a positive integer `k`, capped at the number of classes |
| POST | `/predict_url` | Retired. Returns 410 and does not fetch remote resources |

The server accepts still JPEG, PNG and WebP images up to 10 MiB and 16 million pixels each. It checks the decoded format. Individual failures return 413 for excessive size, 415 for unreadable or unsupported images, 422 for invalid parameters or 503 for an unavailable model. Batch items have independent decode errors. The service does not maintain an upload archive.

```bash
curl -F "file=@example.jpg" "http://127.0.0.1:8000/predict?threshold=0.6&explain=true"
curl -F "files=@first.jpg" -F "files=@second.jpg" http://127.0.0.1:8000/predict_batch
curl -F "file=@example.jpg" "http://127.0.0.1:8000/top_k?k=3"
```

A single response contains `filename` and `result`. The latter has `class`, `class_id`, `confidence`, `probability`, `probabilities`, `threshold` and `threshold_met`. The two scalar score fields have the same value. The threshold only flags the leading score and never changes the ranking. The 0.5 default is a display convention with no clinical validation.

`view_predictions` lists the top class for the original input and, for a four-view checkpoint, the horizontal, vertical and double flips in that order. `review_reasons` contains zero or more of `low_score` and `view_disagreement`. A result can meet its score threshold and still have a disagreement. Batch results carry the same fields. The display flags do not override class rankings.

`/model_info` includes the `tta` boolean and the total training epoch across stages. New calibration artifacts include aggregate confusion counts and review errors. When saved with `--compare-to`, `evaluation.baseline` contains reference metrics. For grouped data, `evaluation.intervals.paired_change` gives 95% intervals for current minus baseline, expressed as fractions for accuracy and recall. Individual test predictions stay in the local evaluation directory.

With `explain=true`, the result also includes a row-major `heatmap` of integers from 0 to 255, or null if the top logit has no positive activation on the selected layer. For a four-view checkpoint, all maps target the same leading aggregate class. The server reverses the flips before averaging maps and normalizing the result.

## Python

```python
from src.inference.predictor import BatchPredictor, SkinDiseasePredictor

predictor = SkinDiseasePredictor("models/checkpoints/review.pth")
result = predictor.predict("example.jpg", threshold=0.6)
ranked = predictor.get_top_k_predictions("example.jpg", k=3)
directory = BatchPredictor(predictor, batch_size=16)
directory.save_predictions(directory.predict_directory("images"), "scores.json")
```

Use `predict_from_pil(image, explain=True)` for an explanation. Use `predict_tensors(batch)` for an already normalized NCHW tensor and a consistent list result, including a batch of one.

## Configuration

| Setting | Default | Effect |
| --- | --- | --- |
| `MODEL_PATH` | `models/checkpoints/best_model.pth` | Path to a trusted PyTorch checkpoint |
| `DEVICE` | `auto` | CUDA, MPS or CPU |
| `SAMPLE_DIR` | Unset | Opt in to serving up to seven known HAM10000 files under a prepared test folder |

The local `scripts/predict.py --demo` launcher enables the examples on loopback unless `--no-samples` is passed. It reads the model from `--model`. Run it with the post-calibration checkpoint to display per-class evaluation and confidence intervals.
