# Data preparation and audits

## HAM10000

The default training directory is `data/grouped`. Earlier image-level splits under `data/processed` can place multiple views of one lesion in different partitions. Keep those files separate and prepare a new dataset from the original metadata.

```bash
DATA=data/raw/skin-cancer-mnist-ham10000
python scripts/prepare_data.py --source "$DATA" --format ham10000 --dry-run
python scripts/prepare_data.py --source "$DATA" --format ham10000 --operation hardlink
python scripts/audit_data.py data/grouped --metadata "$DATA/HAM10000_metadata.csv" --require-groups
```

The metadata must include `image_id`, `dx` and `lesion_id`. The script indexes the JPEGs in the source tree by stem. Use `--metadata` or `--image-dir` for other layouts. Review any skipped files before training.

The splitter groups images by lesion ID within each label. It sorts by group size, randomizes equal-sized groups with a fixed seed, and places each group into the partition with the largest proportional shortfall. This distributes multi-view lesions across partitions while keeping a particular lesion together. The default ratios are 70%, 15% and 15%. They are targets because a group is indivisible.

The manifest records split, class, group ID, source and destination. The loader checks the class mapping, missing or extra images, repeated source paths and groups spanning partitions. It rejects older HAM10000 manifests that lack lesion IDs when the source path identifies HAM10000.

### Audit an older split

```bash
python scripts/audit_data.py data/processed --metadata "$DATA/HAM10000_metadata.csv"
```

The audit can recover the group from each original image ID. It checks byte-identical files by first comparing lengths, then hashing only those with matching lengths. It exits nonzero for cross-partition duplicate content, shared groups or missing IDs under `--require-groups`. Exact comparisons cannot detect recropped or recompressed copies. Lesion IDs do not establish patient independence.

## Other data sources

For a class-folder dataset, organize images under `source/<label>/`. Existing `train`, `val` and `test` partitions are preserved. For CSV input, provide columns `image_path,label` and optionally `group_id` or `lesion_id`. Each group must have a single label. Without grouping information, samples are split individually.

```bash
python scripts/prepare_data.py --source /path/to/folders --format folder --output data/grouped
python scripts/prepare_data.py --source /path/to/images --format csv \
  --metadata /path/to/metadata.csv --split train:0.8 val:0.1 test:0.1
```

Choose one command per dataset. Set `data.classes` and `data.num_classes` in your YAML file to match the output `class_to_idx.json`. Each configured class needs training data. Use `--dry-run` to inspect counts. The `--overwrite` option deletes the existing prepared output before writing. Keep the raw source separate.

## Image processing

Images are oriented from EXIF, converted to RGB, resized to the configured height and width and normalized by channel. The default is 224 × 224 with ImageNet statistics. Training alone enables random flips, rotation, color jitter and erasing. The checkpoint preserves the deterministic preprocessing parameters used by evaluation, inference and export.
