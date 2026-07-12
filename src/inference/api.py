"""FastAPI Inference Service for Skin Disease Detection"""

import os
import io
from pathlib import Path
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse
from PIL import Image

from .predictor import SkinDiseasePredictor


MODEL_PATH = os.environ.get('MODEL_PATH', 'models/checkpoints/best_model.pth')
DEVICE = os.environ.get('DEVICE', 'auto')

predictor: Optional[SkinDiseasePredictor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global predictor

    if Path(MODEL_PATH).exists():
        try:
            predictor = SkinDiseasePredictor(
                model_path=MODEL_PATH,
                device=DEVICE
            )
            print(f"Model loaded successfully on {DEVICE}")
        except Exception as e:
            print(f"Failed to load model: {e}")
            predictor = None
    else:
        print(f"Model file not found: {MODEL_PATH}")
        predictor = None

    yield

    predictor = None


app = FastAPI(
    title="Skin Disease Detection API",
    description="Deep Learning API for skin disease classification from dermatoscopic images",
    version="1.0.0",
    lifespan=lifespan
)


def get_predictor() -> SkinDiseasePredictor:
    """Dependency to get predictor instance."""
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please set MODEL_PATH environment variable."
        )
    return predictor


@app.get('/')
def root():
    """Root endpoint."""
    return {
        'message': 'Skin Disease Detection API',
        'version': '1.0.0',
        'endpoints': [
            '/health',
            '/predict',
            '/predict_batch',
            '/classes',
            '/model_info'
        ]
    }


@app.get('/health')
def health_check():
    """Health check endpoint."""
    return {
        'status': 'healthy' if predictor is not None else 'unhealthy',
        'model_loaded': predictor is not None,
        'device': predictor.device if predictor is not None else DEVICE,
        'model_path': MODEL_PATH
    }


@app.get('/classes')
def get_classes(predictor: SkinDiseasePredictor = Depends(get_predictor)):
    """Get list of supported classes."""
    return {
        'classes': predictor.class_names,
        'num_classes': predictor.num_classes
    }


@app.get('/model_info')
def get_model_info(predictor: SkinDiseasePredictor = Depends(get_predictor)):
    """Get model information."""
    return predictor.get_model_info()


@app.post('/predict')
async def predict(
    file: UploadFile = File(...),
    threshold: Optional[float] = 0.5,
    predictor: SkinDiseasePredictor = Depends(get_predictor)
):
    """Predict skin disease from uploaded image.

    Args:
        file: Image file (multipart/form-data)
        threshold: Confidence threshold
        predictor: Predictor instance

    Returns:
        Prediction results
    """
    if file.content_type and not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail="File must be an image"
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')

        if threshold is not None:
            predictor.set_threshold(threshold)

        result = predictor.predict_from_pil(image)

        return {
            'filename': file.filename,
            'result': result
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post('/predict_batch')
async def predict_batch(
    files: List[UploadFile] = File(...),
    threshold: Optional[float] = 0.5,
    predictor: SkinDiseasePredictor = Depends(get_predictor)
):
    """Predict on multiple images.

    Args:
        files: List of image files
        threshold: Confidence threshold
        predictor: Predictor instance

    Returns:
        Batch prediction results
    """
    if len(files) > 50:
        raise HTTPException(
            status_code=400,
            detail="Maximum 50 images per batch"
        )

    if threshold is not None:
        predictor.set_threshold(threshold)

    results = []

    for file in files:
        try:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert('RGB')

            result = predictor.predict_from_pil(image)
            results.append({
                'filename': file.filename,
                'result': result
            })

        except Exception as e:
            results.append({
                'filename': file.filename,
                'error': str(e)
            })

    return {
        'total_images': len(files),
        'results': results
    }


@app.post('/predict_url')
async def predict_url(
    url: str,
    threshold: Optional[float] = 0.5,
    predictor: SkinDiseasePredictor = Depends(get_predictor)
):
    """Predict from image URL.

    Args:
        url: Image URL
        threshold: Confidence threshold
        predictor: Predictor instance

    Returns:
        Prediction results
    """
    import requests

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        image = Image.open(io.BytesIO(response.content)).convert('RGB')

        if threshold is not None:
            predictor.set_threshold(threshold)

        result = predictor.predict_from_pil(image)

        return {
            'url': url,
            'result': result
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch or predict image: {str(e)}"
        )


@app.post('/top_k')
async def get_top_k(
    file: UploadFile = File(...),
    k: int = 3,
    predictor: SkinDiseasePredictor = Depends(get_predictor)
):
    """Get top-k predictions for an image.

    Args:
        file: Image file
        k: Number of top predictions
        predictor: Predictor instance

    Returns:
        Top-k predictions
    """
    if k < 1:
        raise HTTPException(
            status_code=400,
            detail="k must be at least 1"
        )

    if k > predictor.num_classes:
        k = predictor.num_classes

    if file.content_type and not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail="File must be an image"
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')

        predictions = predictor.get_top_k_predictions_from_pil(image, k=k)

        return {
            'filename': file.filename,
            'top_k': predictions
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    return JSONResponse(
        status_code=500,
        content={'detail': str(exc)}
    )


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(
        app,
        host='0.0.0.0',
        port=8000,
        log_level='info'
    )
