# Model card · ResNet-18 on HAM10000

This run trained a seven-class classifier on dermoscopic images for research and software evaluation. The model always ranks its known labels. It cannot verify that an image is a dermoscopic photo or determine whether a condition is absent.

## Key limitation

The model assigned melanoma the highest score on **104 of 167** test images labeled melanoma. It missed **63**. Of these misses, 39 received melanocytic nevus as the leading class. Overall accuracy hides this failure mode. Do not use this checkpoint for clinical decisions.

## Reference run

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
