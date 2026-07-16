# Model card · ResNet-18 on HAM10000

This run trained a seven-class classifier on dermoscopic images for research and software evaluation. The model always ranks its known labels. It cannot verify that an image is a dermoscopic photo or determine whether a condition is absent.

## Key limitation

The four-view model matched **100 of 167** melanoma labels on the test split. Of the 67 misses, 44 were called melanocytic nevus and 19 were called benign keratosis. **34 misses had no review flag.** The original single-view model matched 104 of 167. Neither checkpoint has clinical validation.

## Four-view experiment

The second stage loaded the original epoch 10 ResNet-18 and trained for six additional epochs on the same training lesions. It used random crops retaining at least 80% of the resized area, a fresh AdamW optimizer, initial backbone and head learning rates of 0.00003 and 0.00006, and a cosine schedule. See [the experiment configuration](../configs/finetune.yaml).

The four views are the original image, horizontal and vertical reflections, and both flips together. The model averages their raw logits, divides by a validation-fitted temperature, then applies softmax. It processes four inputs per image. All four views come from one photograph.

### Validation and selection

Each training stage selected its checkpoint by single-view validation macro F1. Comparison of the following four configurations used the same 1,502 validation images and fitted a temperature for each configuration. The chosen model had the highest validation macro F1 and lowest calibrated validation log loss. Reusing the validation set for selection and scaling can make validation estimates optimistic.

| Training epoch | Views | Macro F1 | Calibrated log loss |
| ---: | ---: | ---: | ---: |
| 10 | 1 | 0.683 | 0.5090 |
| 10 | 4 | 0.673 | 0.4818 |
| 16 | 1 | 0.667 | 0.4773 |
| 16 | 4 | 0.694 | 0.4520 |

### Paired test comparison

Both checkpoints scored the same 1,502 images from 1,119 lesions. The original test results were already known during development. Treat this as an internal comparison. A fresh external cohort is still needed.

| Metric | Original | Four views | Change | 95% interval for change |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 83.42% | 84.95% | +1.53 points | +0.06 to +2.95 |
| Macro F1 | 0.706 | 0.714 | +0.008 | −0.032 to +0.047 |
| Melanoma recall | 62.28% | 59.88% | −2.40 points | −7.69 to +2.34 |

We resampled complete lesion groups with replacement 1,000 times, using the same groups for both models in each draw and subtracting the original score from the four-view score. Changes in percentage metrics are in percentage points. The intervals for macro F1 and melanoma recall include zero. These estimates exclude retraining variability.

| Dataset class | Images | Original recall | Four-view recall | Four-view F1 | Unflagged errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Melanoma | 167 | 62.3% | 59.9% | 0.619 | 34 |
| Melanocytic nevus | 1,006 | 92.7% | 93.7% | 0.934 | 32 |
| Basal cell carcinoma | 77 | 77.9% | 79.2% | 0.739 | 4 |
| Actinic keratosis | 49 | 69.4% | 51.0% | 0.581 | 13 |
| Benign keratosis | 165 | 56.4% | 72.1% | 0.708 | 28 |
| Dermatofibroma | 17 | 52.9% | 41.2% | 0.500 | 3 |
| Vascular lesion | 21 | 95.2% | 100.0% | 0.913 | 0 |

The accuracy gain came with lower recall for three labels, especially actinic keratosis. For the four-view model, the fitted temperature was 2.153. Test log loss was 0.4178, multiclass Brier score was 0.2141 and 15-bin expected calibration error was 2.30%.

### Review flags

The UI flags a leading score below 50% or a change in the top class between orientations. The flags help sort examples for inspection. These rules have no clinical validation. Of 1,502 test images, 105 had low scores, 231 had disagreement and 237 met either criterion. Flags covered 112 of 226 errors. The remaining 114 errors included 34 of the 67 missed melanomas.

## Original single-view run

The run used Python 3.13, PyTorch 2.6, torchvision 0.21, Apple MPS, seed 42 and four training loader workers. It fine-tuned an ImageNet-initialized ResNet-18 for 10 epochs. The best validation macro F1 was 0.683 at epoch 10. The optimizer, augmentation and loss settings are in [the default configuration](../configs/default.yaml).

### Data audit

| Partition | Images | Distinct lesions | Lesions with multiple images |
| --- | ---: | ---: | ---: |
| Train | 7,011 | 5,235 | 1,368 |
| Validation | 1,502 | 1,116 | 293 |
| Test | 1,502 | 1,119 | 295 |

Across 10,015 images and 7,470 lesions, no lesion ID or byte-identical image appeared in more than one partition. Two duplicate copies were retained within their own groups. This audit checks lesion identity and exact copies. Patient-level independence and near-duplicate detection remain unverified.

An earlier image-level split shared 1,053 lesion IDs across partitions. An initial grouped run also concentrated multi-photo lesions in training. The final split distributes those groups proportionally. The final model was trained again from ImageNet weights. Its test images were held out for this run, though the dataset was explored during development. There has been no independent external evaluation.

### Test performance

These are image-level results. The most common class represents 67.0% of this test split. A constant prediction of that class would have the same accuracy as its prevalence.

| Metric | Estimate | 95% interval |
| --- | ---: | ---: |
| Accuracy | 83.42% | 81.1%–85.8% |
| Macro F1 | 0.706 | 0.652–0.747 |
| Melanoma recall | 62.3% | 52.9%–71.8% |

The intervals use 1,000 bootstrap draws of 1,119 lesion groups with replacement. Each sampled group contributes all its images. Intervals describe test sampling variation conditional on this model and split.

| Dataset class | Images | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Melanoma | 167 | 63.0% | 62.3% | 95.4% | 0.627 |
| Melanocytic nevus | 1,006 | 93.1% | 92.7% | 86.1% | 0.929 |
| Basal cell carcinoma | 77 | 65.9% | 77.9% | 97.8% | 0.714 |
| Actinic keratosis | 49 | 47.2% | 69.4% | 97.4% | 0.562 |
| Benign keratosis | 165 | 68.9% | 56.4% | 96.9% | 0.620 |
| Dermatofibroma | 17 | 64.3% | 52.9% | 99.7% | 0.581 |
| Vascular lesion | 21 | 87.0% | 95.2% | 99.8% | 0.909 |

The two smallest classes have only 17 and 21 test images. Subgroup performance by skin tone, age, capture device and location was not measured.

### Calibration

Temperature scaling on 1,502 validation images produced T = 1.781. Validation log loss changed from 0.5978 to 0.5090. The scaled scores retain the same ranking. On the test set, log loss was 0.4684, multiclass Brier score was 0.2420 and expected calibration error was 3.12% with 15 equal-width bins. These aggregate values do not guarantee reliable probabilities for a particular class or population.

See the [reproduction commands](../README.md#train-from-a-fresh-clone). Hardware and library versions can affect the outcome. Generated weights, test predictions and source images stay outside Git.
