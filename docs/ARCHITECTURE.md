# System architecture

## Data and training

1. `scripts/prepare_data.py` builds split folders, `manifest.csv` and `class_to_idx.json`. `scripts/audit_data.py` checks identity and byte-level overlap independently of the ML stack.
2. `src/data/loader.py` verifies prepared manifests and creates seeded PyTorch loaders. Unsplit class folders support an image-level fallback. For correlated views use grouped preparation.
3. `src/models/runtime.py` builds registered transfer models or custom CNNs. A checkpoint supplies the authoritative architecture, label order, normalization, size and temperature. Loading never requests pretrained weights.
4. `scripts/train.py` computes loss weights from training labels without decoding the images. With the default AdamW setup, the backbone learning rate is 0.00015 and the replacement head starts at five times that rate.
5. `src/training/trainer.py` accumulates weighted loss by target weight mass. Validation uses ordinary per-image negative log likelihood and computes macro F1 from a full-fold confusion matrix. The best checkpoint follows macro F1 even when accuracy moves the other way. Early stopping monitors the same metric by default. Plateau scheduling monitors unweighted validation loss.
6. The trainer atomically replaces `last.pth` and `best_model.pth`. Checkpoints include optimizer and scheduler state, metrics, epoch, seed and preprocessing. Training logs go to CSV, JSON and an optional TensorBoard writer.

## Evaluation

`scripts/evaluate.py` accepts a trained model. When calibration is requested, `src/evaluation/calibration.py` minimizes validation negative log likelihood over a positive scalar temperature. A candidate is accepted only when it improves validation loss. The rank of logits is unchanged.

Test results include fixed-order confusion matrices, per-class counts, one-vs-rest scores, macro and weighted metrics, Brier score, negative log likelihood and 15-bin expected calibration error. AUC is unavailable when a class lacks positives or negatives. The report omits aggregate AUC where its full set of class scores is unavailable.

With complete group IDs, the evaluator also samples whole groups with replacement for 1,000 bootstrap replicates. It reports the 2.5th and 97.5th percentiles for image-level accuracy, macro F1 and class recall. These intervals describe test sampling for a fixed model. They do not include training variability or external dataset shift.

## Inference

`src/inference/predictor.py` provides one score calculation for files, PIL images and tensors. It divides logits by the saved temperature before softmax. Directory and multipart batch paths preprocess valid files, stack bounded batches and associate results with the original input order.

`src/models/attribution.py` calculates Grad-CAM for the top logit using a temporary spatial-layer hook and `torch.autograd.grad`. The predictor serializes forwards on the shared instance while hooks are active. The UI interpolates the returned grid to the image bounds. A zero map is shown as unavailable.

`src/inference/api.py` owns the model for each application lifespan. Synchronous routes run outside the async event loop. Thresholds are request-local. The service returns a generic inference error without exposing stack traces or local model paths.

The static client under `src/inference/web/` uses the same API, keeps session history in memory, cancels obsolete requests and revokes object URLs when entries are discarded. The local demo enables seven explicitly named HAM10000 examples when available. No image directory is mounted as a static asset.
