# Model card · DermaLens on HAM10000

DermaLens ranks seven dataset classes for dermoscopic images. It has no external clinical validation and cannot establish a diagnosis. A high score can also occur on unrelated inputs.

## Class-balanced image model

On the same 1,502 test photographs, the balanced model found 21 more melanomas, seven more actinic keratoses and six more dermatofibromas. It missed 20 additional nevi, seven additional basal cell carcinomas and 16 additional benign keratoses. Vascular lesion recall held at 21 of 21. Melanoma false positives rose from 44 to 82.

| Class | Previous correct | New correct | Recall | Misses | False positives | Precision | Unflagged misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Melanoma | 96 / 167 | 117 / 167 | 70.1% | 50 | 82 | 58.8% | 3 |
| Melanocytic nevus | 957 / 1006 | 937 / 1006 | 93.1% | 69 | 56 | 94.4% | 12 |
| Basal cell carcinoma | 64 / 77 | 57 / 77 | 74.0% | 20 | 13 | 81.4% | 0 |
| Actinic keratosis | 21 / 49 | 28 / 49 | 57.1% | 21 | 21 | 57.1% | 1 |
| Benign keratosis | 127 / 165 | 111 / 165 | 67.3% | 54 | 35 | 76.0% | 1 |
| Dermatofibroma | 7 / 17 | 13 / 17 | 76.5% | 4 | 11 | 54.2% | 0 |
| Vascular lesion | 21 / 21 | 21 / 21 | 100.0% | 0 | 0 | 100.0% | 0 |

Mean class recall rose from 70.96% to 76.87% and macro F1 rose from 0.730 to 0.753. Per-photo accuracy fell from 86.09% to 85.49% (1,284 correct). The paired 95% bootstrap interval for the accuracy change spans −2.11 to +0.99 percentage points. Melanoma recall rose by 12.6 points (paired interval +6.4 to +20.4). Per-lesion accuracy was 88.83%.

Review flags covered 673 photos and caught 201 of 218 errors. Of the remaining 829 photos, 17 were wrong, including three melanoma misses. The previous model flagged 570 photos and left 29 errors unflagged. These review statistics include a change in the validation coverage target from 90% to 95%. They cannot be attributed solely to the new classifier.

### Selection and limitations

The model combines four orientations of each image from ResNet-50, ResNet-18 and DINOv2 ViT-B/14. Four small classifiers learned the mapping from frozen transformer features on 7,011 training photos. It uses no patient metadata. The DINOv2 pretraining corpus has not been independently checked for overlap.

On 1,502 validation photos, the search varied the mix of the original ResNets and the three-encoder model. It adjusted class scores in quarter-point steps and favored mean recall, macro F1 and recall of the weakest class. A setting could lose at most one percentage point of validation accuracy relative to the original ResNet blend. It also had to match or exceed the old validation macro F1 and minimum recall. These constraints apply to aggregate metrics. Individual classes can lose recall or precision.

Validation accuracy was 85.82%, mean recall was 74.8% and macro F1 was 0.747. The same validation set was used for selection, temperature scaling and review cutoffs. The cutoffs target inclusion of the true label for all photos of 95% of validation lesions per class. A review flag does not correct a prediction.

The evaluation uses the same internal test split as earlier experiments. Settings were fixed before scoring this model, but earlier results were known. Rare-class estimates are uncertain. One error changes recall by 5.9 percentage points for dermatofibroma. The [aggregate report](../src/inference/web/reference.json) includes paired bootstrap intervals across lesions. See the [reproduction steps](../README.md#reproduce-the-class-balanced-web-model).

## Earlier two-ResNet model

**Previous limitation.** The blend ranked melanoma first on 96 of 167 melanoma images, four fewer than the previous ResNet-18. Of the 71 misses, 48 were classified as melanocytic nevus, 18 as benign keratosis, three as actinic keratosis and two as basal cell carcinoma. Ten misses raised no review flag.

## Selection on validation data

Every configuration used the same lesion-disjoint split. The [data audit](#data-audit) found 1,116 validation lesions. Each training stage selected its checkpoint by single-view validation macro F1. The comparison below uses four orientations of each of the 1,502 validation photos and fits one temperature per configuration.

| Candidate | Macro F1 | Mean recall | Melanoma recall | Calibrated log loss |
| --- | ---: | ---: | ---: | ---: |
| Previous ResNet-18, epoch 16 | 0.694 | 69.5% | 56.9% | 0.4520 |
| ResNet-18, rotating one photo per lesion | 0.673 | 68.8% | 59.9% | 0.4669 |
| ResNet-50, epoch 8 | 0.678 | 66.8% | 50.9% | 0.4967 |
| Equal blend of epochs 8 and 16 | **0.719** | 69.1% | 58.7% | **0.4283** |

The blend had the best validation macro F1 and log loss. Its mean recall was 0.4 percentage points below the previous model. The rotating sampler had the highest melanoma recall on validation. No new test measurement was used to select among these candidates. Earlier test results were already known during development, so the comparison is internal.

- The [ResNet-50 run](../configs/resnet50.yaml) used ImageNet V2 initialization with two frozen blocks, independent flips, quarter turns and random crops. AdamW and OneCycleLR used peak backbone and head rates of 0.00008 and 0.0008. Training lasted 10 epochs, resuming after epoch 7.
- The [rotating sampler](../configs/lesion.yaml) started from the original epoch 10 ResNet-18. It used 5,235 training lesions per epoch for eight more epochs. Its class weights were proportional to lesion counts raised to −0.75.
- The selected blend averages raw logits from the two networks and four reflected views per photo. A shared temperature of 1.952 reduced validation log loss from 0.5375 to 0.4283. A single orientation for the blend produced 0.702 macro F1 and 0.4429 calibrated log loss.

## Paired test results

The selected blend and the previous four-view ResNet-18 scored the same 1,502 photos from 1,119 lesions. The blend matched 1,293 labels, 17 more than the previous checkpoint. Accuracy, macro F1 and melanoma recall changes all have paired 95% intervals that include zero. The data remain compatible with a loss or gain on each of these metrics.

| Metric | Previous | Blend | Change | 95% interval for change |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 84.95% | 86.09% | +1.13 points | −0.002 to +2.210 |
| Macro F1 | 0.714 | 0.730 | +0.016 | −0.012 to +0.044 |
| Melanoma recall | 59.88% | 57.49% | −2.40 points | −8.33 to +3.19 |
| Actinic keratosis recall | 51.02% | 42.86% | −8.16 points | −21.22 to +5.26 |

The intervals resample whole lesions 1,000 times with the same groups for both models in each draw. Changes use unrounded scores. For this fixed blend, the 95% accuracy interval was 83.87%–88.23% and the macro F1 interval was 0.673–0.781. Retraining variability and shifts to new populations are outside these intervals.

| Dataset label | Images | Top matches | Previous recall | Blend recall | Blend F1 | In candidate list | Unflagged errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Melanoma | 167 | 96 | 59.9% | 57.5% | 0.625 | 151 | 10 |
| Melanocytic nevus | 1,006 | 957 | 93.7% | 95.1% | 0.939 | 957 | 16 |
| Basal cell carcinoma | 77 | 64 | 79.2% | 83.1% | 0.766 | 76 | 0 |
| Actinic keratosis | 49 | 21 | 51.0% | 42.9% | 0.545 | 46 | 2 |
| Benign keratosis | 165 | 127 | 72.1% | 77.0% | 0.738 | 155 | 1 |
| Dermatofibroma | 17 | 7 | 41.2% | 41.2% | 0.538 | 13 | 0 |
| Vascular lesion | 21 | 21 | 100.0% | 100.0% | 0.955 | 21 | 0 |

Mean recall across the seven classes changed from 71.02% to 70.96%. Test log loss decreased from 0.4178 to 0.3929, Brier score from 0.2141 to 0.2040 and 15-bin expected calibration error from 2.30% to 1.81%. The largest class contributes 1,006 of 1,502 images. Overall accuracy can hide failures on smaller classes.

### Review workload

The score and view rules flag a top score below 50% or a different leading class among the four views. The new rule also flags any image with multiple candidates. This changes what gets flagged while leaving the leading class unchanged.

| Configuration | Images flagged | Errors flagged | Errors unflagged | Melanoma misses unflagged |
| --- | ---: | ---: | ---: | ---: |
| Previous ResNet-18 with score and view rules | 237 | 112 / 226 | 114 | 34 |
| Blend with score and view rules | 178 | 84 / 209 | 125 | 52 |
| Blend including candidate lists | 570 | 180 / 209 | 29 | 10 |

With the model fixed, the extra rule added 392 photos to the review queue and flagged 96 more errors. Its lists averaged 1.60 labels and included the dataset class for 1,419 of 1,502 images (94.47%). All photos included the dataset class for 1,055 of 1,119 lesions (94.28%).

List coverage and top-class recall answer different questions. For example, melanoma appeared on 471 lists. Of those, 151 images had the melanoma reference label and 320 had another label. The model still made 71 top-class errors on melanoma images.

The cutoffs target 90% of validation lesions within each class. A lesion contributes its lowest true-class score across its photos. The same validation data were used for checkpoint selection, temperature scaling and cutoffs. Coverage can change on new data, especially for rare classes such as dermatofibroma with just ten validation lesions.

### One vote per lesion

The per-lesion report averages calibrated probabilities for photos sharing a lesion ID. The top class matched 999 of 1,119 lesion labels (89.28%) with a macro F1 of 0.756. Melanoma recall was 52 of 92 (56.52%). This evaluation counts a repeated lesion once and uses additional views when available. Its accuracy cannot be substituted for the performance on single uploads.

## Previous ResNet-18 baseline

The four-view model matched **100 of 167** melanoma labels on the test split. Of the 67 misses, 44 were called melanocytic nevus and 19 were called benign keratosis. **34 misses had no review flag.** The original single-view model matched 104 of 167. Neither checkpoint has clinical validation.

### Four-view training

The second stage loaded the original epoch 10 ResNet-18 and trained for six additional epochs on the same training lesions. It used random crops retaining at least 80% of the resized area, a fresh AdamW optimizer, initial backbone and head learning rates of 0.00003 and 0.00006, and a cosine schedule. See [the experiment configuration](../configs/finetune.yaml).

The four views are the original image, horizontal and vertical reflections, and both flips together. The model averages their raw logits, divides by a validation-fitted temperature, then applies softmax. It processes four inputs per image. All four views come from one photograph.

### Earlier validation and selection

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

The previous checkpoint flags a leading score below 50% or a change in the top class between orientations. The flags help sort examples for inspection. These rules have no clinical validation. Of 1,502 test images, 105 had low scores, 231 had disagreement and 237 met either criterion. Flags covered 112 of 226 errors. The remaining 114 errors included 34 of the 67 missed melanomas.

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
