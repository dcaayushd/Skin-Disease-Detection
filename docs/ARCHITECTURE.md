# System architecture

## Data and training

1. `scripts/prepare_data.py` builds split folders, `manifest.csv` and `class_to_idx.json`. `scripts/audit_data.py` checks identity and byte-level overlap independently of the ML stack.
2. `src/data/loader.py` verifies prepared manifests and creates seeded PyTorch loaders. Unsplit class folders support an image-level fallback. For correlated views use grouped preparation.
3. `src/models/runtime.py` builds registered transfer models or custom CNNs. A checkpoint supplies the authoritative architecture, label order, normalization, size and temperature. Loading never requests pretrained weights.
4. `scripts/train.py` computes loss weights from training labels without decoding the images. With the default AdamW setup, the backbone learning rate is 0.00015 and the replacement head starts at five times that rate.
5. `src/training/trainer.py` accumulates weighted loss by target weight mass. Validation uses ordinary per-image negative log likelihood and computes macro F1 from a full-fold confusion matrix. The best checkpoint follows macro F1 even when accuracy moves the other way. Early stopping monitors the same metric by default. Plateau scheduling monitors unweighted validation loss.
6. The trainer atomically replaces `last.pth` and `best_model.pth`. Checkpoints include optimizer and scheduler state, metrics, epoch, seed and preprocessing. Training logs go to CSV, JSON and an optional TensorBoard writer.

For a second training stage, `--init-from` checks architecture, label order and normalization before loading weights. It resets optimizer, scheduler and calibration state and records completed epochs in `initial_epoch`. The output directory must differ from the source checkpoint directory. The original training and calibration artifacts remain usable.

### Sampling and optimization

`one_view_per_lesion` requires a complete manifest with consistent labels per lesion. The sampler shuffles each lesion’s photos once and rotates through them by epoch. Every lesion contributes one image per epoch. With this option, class weighting uses lesion counts. Otherwise it uses photo counts. `class_weights: {inverse_power: 0.55}` weights each class proportionally to its training count raised to −0.55, then normalizes weights to mean one.

ResNet can load named torchvision weights. `freeze_blocks` freezes the stem and then residual stages in order. The frozen modules remain in evaluation mode during training to protect BatchNorm statistics. OneCycleLR uses separate peak rates for the backbone and classifier head, and advances after each optimizer step. Quarter turns and reflections apply during training only.

### Recovery

`--resume` loads the current stage’s `last.pth`. New training checkpoints store the global step, optimizer and scheduler, model selection history, PyTorch random state, loader generator and available accelerator state. The trainer reconstructs the CSV and early stopping counter from completed epochs. It checks data settings, label order, preprocessing and an assignment signature over ordered relative paths, labels and group IDs for the training and validation folds. The signature cannot detect edited pixels. Run the separate data audit for byte-level overlap.

Older checkpoints support only checks for fields they contain. Recovery restarts the interrupted epoch. OneCycleLR requires the original total number of steps. The CPU test with in-process loading checks exact recovery with dropout and shuffled batches. Multi-worker augmentation and GPU operations can vary across restarts.

## Evaluation

`scripts/evaluate.py` accepts a trained model. When calibration is requested, `src/evaluation/calibration.py` minimizes validation negative log likelihood over a positive scalar temperature. A candidate is accepted only when it improves validation loss. The rank of logits is unchanged.

Use `--validation-only` to evaluate choices before touching the test loader. `--tta` groups four reflections in one forward pass, averages raw logits per example and refits temperature on validation. The checkpoint stores the selected mode. Old checkpoints default to a single view. TorchScript traces view aggregation inside the graph, with temperature applied by the consumer.

`--blend-with` uses a second model with matching class order, dimensions and normalization. It averages raw logits equally before fitting a new shared temperature. Prior member temperatures and cutoffs are discarded. The saved model includes both state dictionaries and the member architectures and epochs. It can load without the source files.

`--review-coverage` fits class-specific cutoffs on the sequential grouped validation loader. For each lesion, take the minimum calibrated score assigned to its reference class across all photographs. For a given class with N lesions and target q, the cutoff is the ceil(q × N)-th largest of these minima. Include ties. At prediction time, include the leading label and all other classes reaching their own cutoffs. Multiple candidates raise a review flag. This empirical rule changes the review workload without reordering the logits. Reuse of validation data for selection, temperature and cutoffs precludes a statistical coverage guarantee.

Test results include fixed-order confusion matrices, per-class counts, one-vs-rest scores, macro and weighted metrics, Brier score, negative log likelihood and 15-bin expected calibration error. AUC is unavailable when a class lacks positives or negatives. The report omits aggregate AUC where its full set of class scores is unavailable.

The reliability table stores counts, mean confidence and observed accuracy for each occupied bin. For complete sequential groups with a consistent label, a separate lesion report averages the calibrated class probabilities across all photos of each lesion and then takes the argmax. This gives each lesion one prediction. Candidate coverage per lesion uses a different rule. Every photograph of the lesion must include its label in the candidate list.

With complete group IDs, the evaluator also samples whole groups with replacement for 1,000 bootstrap replicates. It reports the 2.5th and 97.5th percentiles for image-level accuracy, macro F1 and class recall. These intervals describe test sampling for a fixed model. They do not include training variability or external dataset shift.

With `--compare-to`, both checkpoints score the same sequential test loader. Class order, input size and normalization must match. The bootstrap subtracts paired scores within each draw. Without group IDs, both sets of metrics are available but paired intervals are omitted.

## Inference

`src/inference/predictor.py` provides one score calculation for files, PIL images and tensors. It divides logits by the saved temperature before softmax. Directory and multipart batch paths preprocess valid files, stack bounded batches and associate results with the original input order.

`src/models/attribution.py` uses temporary spatial-layer hooks and `torch.autograd.grad`. The all-class option reuses one forward pass and differentiates each aggregate score. For a blend, it sums signed contributions from the two members before applying ReLU. Four-view scoring reverses each reflection on the corresponding activation grid before averaging. The predictor serializes forwards on the shared instance while hooks are active. The UI interpolates each independently normalized grid to the image bounds. A zero map is shown as unavailable.

`src/inference/api.py` owns the model for each application lifespan. Synchronous routes run outside the async event loop. Thresholds are request-local. The service returns a generic inference error without exposing stack traces or local model paths.

The static client under `src/inference/web/` uses the same API, keeps session history in memory, cancels obsolete requests and revokes object URLs when entries are discarded. The local demo enables seven explicitly named HAM10000 examples when available. No image directory is mounted as a static asset.

The Batch page sends at most eight images per request and maps responses by position, preserving duplicate filenames. It uses a generic multipart filename for each upload. Sorting and filters only change the display. CSV export preserves the original order, includes failures and escapes possible spreadsheet formulas. Clearing a batch aborts pending requests and releases its preview URLs.

The split viewer tracks pan, zoom and the divider in separate coordinate systems. Side-by-side comparison uses two session entries and can only display maps for classes shared by both. Changing the pair or swapping sides sends no images. When the model is unavailable, the client can render a static aggregate report from `--reference-json`. The report stays separate from the active predictor.
