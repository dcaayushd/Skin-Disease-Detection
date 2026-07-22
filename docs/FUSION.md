# Image and context experiment

This optional command-line classifier uses the same seven classes as the web demo. It needs a trained four-view study checkpoint, the original lesion-disjoint split and about 330 MB for a generic DINOv2 ViT-B/14 encoder. The first fit downloads pretrained weights through timm. Later predictions use local files. The [balanced web model](../README.md#reproduce-the-class-balanced-web-model) reuses the image heads with four orientations and separate validation calibration.

## Held-out HAM10000 results

| Model | Validation accuracy | Test photos correct | Test accuracy | Macro F1 | Melanoma recall | Lesion accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Previous web model | 84.95% | 1,293 / 1,502 | 86.09% | 0.730 | 96 / 167 (57.5%) | 89.28% |
| Fusion, image only | 86.48% | 1,308 / 1,502 | 87.08% | 0.770 | 96 / 167 (57.5%) | 90.17% |
| Fusion, image and context | 86.82% | 1,312 / 1,502 | 87.35% | 0.770 | 93 / 167 (55.7%) | 89.81% |

The image-only model classified 1,009 of 1,119 lesions correctly after averaging probabilities across available photographs of each lesion. The per-photo score includes every image individually. No images were excluded for low confidence. The 90% per-photo goal requires 1,352 correct answers.

The paired 95% bootstrap intervals for the per-photo accuracy gains span −0.21 to +2.18 percentage points for images alone and −0.13 to +2.64 points with context. Both include zero. The context model missed three additional melanoma photos despite its higher overall accuracy. Treat the results as exploratory.

The linear image classifier was replaced with four nonlinear heads after comparing validation results. Both final modes were fixed before scoring the internal test split. The earlier web model was already benchmarked on that split.

## Reproduce

Follow the [training instructions](../README.md#train-from-a-fresh-clone) through creation of `study.pth`. Keep the split fixed. Reusing a checkpoint that trained on any validation or test lesion invalidates the comparison.

```bash
python -m pip install timm==1.0.32
META=data/raw/skin-cancer-mnist-ham10000/HAM10000_metadata.csv
python scripts/fusion.py fit --metadata "$META"
python scripts/fusion.py evaluate --metadata "$META"
```

Omit both metadata arguments for the image-only experiment. By default, `output/accuracy/` holds the encoder, fitted coefficients in `fusion.pth`, and aggregate reports in `validation.json` and `test.json`. Choose a separate `--output` directory for each run. Evaluation verifies the training and validation assignments and both weight files. Freeze the model before evaluating. Do not use test scores to choose parameters.

## Predict

```bash
python scripts/fusion.py predict --photo image.jpg
python scripts/fusion.py predict --photo image.jpg --age 55 --sex female --site back
python scripts/fusion.py predict --photo view1.jpg view2.jpg
```

Supply multiple photographs only when they show the **same lesion**. Each photo gets its own class probabilities, then those probabilities are averaged. Supplying any context field selects the context model. Omitted fields are encoded as unknown. The context benchmark uses the original dataset fields, so its accuracy need not hold for incomplete or incorrectly entered details. Avoid identifiable data in command history.

## How it works

- Two supervised ResNets each average logits over four reflections. A third classifier uses a frozen transformer on one view resized from 224 to 280 pixels. Four independently seeded neural networks with a 256-unit hidden layer learn from separately normalized class tokens and mean patch features on the training images. Each trains for 20 epochs using AdamW and a one-cycle learning rate schedule. Their logits are averaged.
- An optional logistic regression estimates class evidence from age, sex and lesion site. It subtracts the training log class frequencies before fusion. Image identifiers join rows only. Diagnosis, diagnostic method and lesion identifiers are excluded from features.
- Validation fits nonnegative weights by cross-entropy and tests two levels of intercept regularization and five melanoma offsets. Each mode must match or exceed baseline validation accuracy, macro F1 and melanoma recall. A mode that fails is unavailable. Validation results reflect selection and may be optimistic.
- Test reports include every photo, a paired bootstrap over lesion IDs, and a separate result giving each lesion one vote. Lesion grouping does not guarantee patient independence. Demographics may encode collection biases. The external encoder's pretraining corpus has not been independently audited for overlap.

Research only. These scores have no established clinical validity.
