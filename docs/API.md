# API Documentation

## Python API

### SkinDiseasePredictor

Main class for making predictions.

```python
from src.inference.predictor import SkinDiseasePredictor

# Initialize predictor
predictor = SkinDiseasePredictor(
    model_path='models/checkpoints/best_model.pth',
    device='auto',
    model_type='resnet50',
    num_classes=7,
    image_size=(224, 224)
)

# Single image prediction
result = predictor.predict('path/to/image.jpg')
print(result['class'], result['confidence'])

# From PIL Image
result = predictor.predict_from_pil(image)

# Top-k predictions
top_k = predictor.get_top_k_predictions('image.jpg', k=3)
```

**Response Format:**
```python
{
    'class': 'melanoma',
    'class_id': 0,
    'confidence': 0.87,
    'probability': 0.87,
    'probabilities': {
        'melanoma': 0.87,
        'melanocytic_nevus': 0.10,
        ...
    },
    'threshold_met': True
}
```

### BatchPredictor

Process multiple images efficiently.

```python
from src.inference.predictor import BatchPredictor

batch = BatchPredictor(predictor, batch_size=32)
results = batch.predict_directory('path/to/images/')
batch.save_predictions(results, 'predictions.json')
```

## REST API

Start the server:
```bash
MODEL_PATH=models/checkpoints/best_model.pth \
uvicorn src.inference.api:app --host 0.0.0.0 --port 8000
```

### Endpoints

#### GET /
API information.

**Response:**
```json
{
  "message": "Skin Disease Detection API",
  "version": "1.0.0",
  "endpoints": ["/health", "/predict", ...]
}
```

#### GET /health
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda",
  "model_path": "models/checkpoints/best_model.pth"
}
```

#### GET /classes
Get supported classes.

**Response:**
```json
{
  "classes": ["melanoma", "melanocytic_nevus", ...],
  "num_classes": 7
}
```

#### GET /model_info
Get model information.

**Response:**
```json
{
  "model_path": "models/checkpoints/best_model.pth",
  "num_classes": 7,
  "image_size": [224, 224],
  "classes": [...],
  "device": "cuda"
}
```

#### POST /predict
Predict on a single image.

**Parameters:**
- `file` (UploadFile): Image file
- `threshold` (float, optional): Confidence threshold (default: 0.5)

**Response:**
```json
{
  "filename": "image.jpg",
  "result": {
    "class": "melanoma",
    "confidence": 0.87,
    "probabilities": {...}
  }
}
```

#### POST /predict_batch
Predict on multiple images.

**Parameters:**
- `files` (List[UploadFile]): List of image files (max 50)
- `threshold` (float, optional): Confidence threshold

**Response:**
```json
{
  "total_images": 5,
  "results": [
    {"filename": "img1.jpg", "result": {...}},
    {"filename": "img2.jpg", "result": {...}}
  ]
}
```

#### POST /predict_url
Predict from image URL.

**Parameters:**
- `url` (str): Image URL
- `threshold` (float, optional): Confidence threshold

**Response:**
```json
{
  "url": "https://example.com/image.jpg",
  "result": {...}
}
```

#### POST /top_k
Get top-k predictions.

**Parameters:**
- `file` (UploadFile): Image file
- `k` (int): Number of top predictions (default: 3)

**Response:**
```json
{
  "filename": "image.jpg",
  "top_k": [
    {"class": "melanoma", "class_id": 0, "confidence": 0.87},
    {"class": "melanocytic_nevus", "class_id": 1, "confidence": 0.10}
  ]
}
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| MODEL_PATH | models/checkpoints/best_model.pth | Path to model checkpoint |
| DEVICE | auto | Device to use (auto/cuda/mps/cpu) |

## Example Usage

### cURL

```bash
# Health check
curl -X GET http://localhost:8000/health

# Predict single image
curl -X POST -F "file=@image.jpg" http://localhost:8000/predict

# Batch prediction
curl -X POST -F "files=@img1.jpg" -F "files=@img2.jpg" http://localhost:8000/predict_batch
```

### Python Requests

```python
import requests

# Single prediction
with open('image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/predict',
        files={'file': f}
    )
    print(response.json())
```

### JavaScript

```javascript
// Fetch from URL
const response = await fetch('http://localhost:8000/predict_url?url=https://example.com/image.jpg');
const result = await response.json();
```
