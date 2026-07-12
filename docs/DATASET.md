# Dataset Documentation

## Supported Datasets

### 1. HAM10000

The Human Against Machine with 10000 training images dataset.

**Details:**
- 10,015 dermatoscopic images
- 7 lesion types
- Image size: 600x450 pixels
- Source: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

**Class Distribution:**
| Class | Description | Count |
|-------|-------------|-------|
| melanoma (mel) | Malignant | 1113 |
| melanocytic_nevus (nv) | Benign | 6705 |
| basal_cell_carcinoma (bcc) | Malignant | 514 |
| actinic_keratosis (akiec) | Pre-cancerous | 327 |
| benign_keratosis (bkl) | Benign | 1099 |
| dermatofibroma (df) | Benign | 115 |
| vascular_lesion (vasc) | Benign | 142 |

### 2. ISIC Archive

International Skin Imaging Collaboration archive.

**Details:**
- Large-scale skin lesion dataset
- Variable image sizes
- Updated regularly
- Source: https://www.isic-archive.com/

### 3. Custom Dataset

Create your own dataset with folder structure:

```
data/
├── melanoma/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── melanocytic_nevus/
│   ├── image1.jpg
│   └── ...
└── ... (7 classes)
```

## Data Preparation

### Using HAM10000

```bash
python scripts/prepare_data.py \
    --source /path/to/ham10000 \
    --metadata /path/to/ham10000/HAM10000_metadata.csv \
    --output data/processed \
    --format ham10000
```

### Using Custom Dataset

```bash
python scripts/prepare_data.py \
    --source /path/to/images \
    --output data/processed \
    --format folder \
    --split train:0.7 val:0.15 test:0.15
```

The preparation command writes:

```
data/processed/
├── train/<class_name>/*.jpg
├── val/<class_name>/*.jpg
├── test/<class_name>/*.jpg
├── manifest.csv
└── class_to_idx.json
```

Use `--dry-run` to inspect planned split counts without writing files, and `--overwrite` when regenerating an existing prepared dataset.

## Data Augmentation

### Training Augmentations

| Transform | Default | Description |
|-----------|---------|-------------|
| RandomHorizontalFlip | 0.5 | Flip image horizontally |
| RandomVerticalFlip | 0.5 | Flip image vertically |
| RandomRotation | 15° | Rotate image randomly |
| ColorJitter | 0.2 | Random color adjustments |
| RandomErasing | 0.2 | Randomly mask regions |
| RandomAffine | optional | Translation/scale |

### Preprocessing

- Resize to 224x224 (or custom size)
- Normalize with ImageNet stats:
  - Mean: [0.485, 0.456, 0.406]
  - Std: [0.229, 0.224, 0.225]

## Class Imbalance Handling

The dataset often has class imbalance. Use these strategies:

1. **Class Weights**: Calculate inverse frequency weights
2. **Oversampling**: Oversample minority classes
3. **Data Augmentation**: Apply more augmentation to minority classes
4. **Focal Loss**: Use focal loss for hard examples

```python
# Using class weights in training
class_weights = get_class_weights(data_dir, num_classes=7)
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

## Data Loading

```python
from src.data.loader import create_data_loaders

train_loader, val_loader, test_loader = create_data_loaders(
    data_dir='data/processed',
    batch_size=32,
    image_size=(224, 224),
    num_workers=4,
    augmentation_config=config.get('augmentation'),
    class_names=config['data']['classes']
)
```
