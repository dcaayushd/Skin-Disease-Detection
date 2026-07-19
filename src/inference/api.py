"""Local research UI and multipart inference service."""

import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from .. import __version__
from ..models.runtime import default_checkpoint
from ..models.views import DEFAULT_THRESHOLD
from .predictor import SkinDiseasePredictor
from .quality import flatten_alpha, inspect_input

WEB = Path(__file__).with_name("web")
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
SAMPLE_IDS = ("0024339", "0024337", "0024367", "0024345", "0024375", "0025594", "0024562")
logger = logging.getLogger(__name__)


def create_app(model_path=None, device=None, sample_dir=None, config=None):
    path = Path(model_path or default_checkpoint())
    device = device or os.getenv("DEVICE", "auto")
    if sample_dir is None:
        sample_dir = os.getenv("SAMPLE_DIR")

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = None
        if path.is_file():
            try:
                app.state.predictor = SkinDiseasePredictor(path, device=device, config=config)
            except Exception:
                logger.exception("Unable to load checkpoint")
        else:
            logger.warning("Checkpoint not found at %s", path)
        app.state.samples = {}
        if sample_dir:
            root = Path(sample_dir).resolve()
            # Serve only the seven known public dataset examples, never a directory tree.
            for identifier in SAMPLE_IDS:
                for sample in root.glob(f"*/ISIC_{identifier}.jpg"):
                    if sample.is_file() and sample.resolve().is_relative_to(root):
                        app.state.samples[sample.name] = sample
                        break
        yield
        app.state.predictor = None

    service = FastAPI(title="Skin Disease Detection API", version=__version__, lifespan=lifespan)
    service.mount("/assets", StaticFiles(directory=WEB), name="assets")
    service.include_router(router)

    @service.exception_handler(Exception)
    async def server_error(request, exc):
        logger.error("Inference error", exc_info=exc)
        return JSONResponse(
            status_code=500, content={"detail": "Inference failed. Check the server log."}
        )

    return service


router = APIRouter()


def get_predictor(request: Request) -> SkinDiseasePredictor:
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(503, "Model unavailable. Set MODEL_PATH and restart the service.")
    return predictor


def read_image(file: UploadFile):
    """Bound both compressed size and decompressed pixels before conversion."""
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "Each image must be 10 MiB or smaller.")
    contents = file.file.read(MAX_BYTES + 1)
    if len(contents) > MAX_BYTES:
        raise HTTPException(413, "Each image must be 10 MiB or smaller.")
    try:
        with Image.open(io.BytesIO(contents), formats=["JPEG", "PNG", "WEBP"]) as source:
            if source.width * source.height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds 16 megapixels.")
            if getattr(source, "is_animated", False):
                raise HTTPException(415, "Upload a single still image.")
            return flatten_alpha(ImageOps.exif_transpose(source))
    except Image.DecompressionBombError:
        raise HTTPException(413, "Image exceeds 16 megapixels.") from None
    except (ValueError, OSError, SyntaxError):
        raise HTTPException(415, "Choose a readable JPEG, PNG or WebP image.") from None


def prepare_upload(file, predictor, check_input):
    image = read_image(file)
    try:
        quality = inspect_input(image, predictor.image_size) if check_input else None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return image, quality


@router.get("/", include_in_schema=False)
def root(request: Request):
    if "text/html" in request.headers.get("accept", ""):
        return FileResponse(WEB / "index.html")
    return {
        "message": request.app.title,
        "version": request.app.version,
        "endpoints": ["/health", "/predict", "/predict_batch", "/top_k", "/classes", "/model_info"],
    }


@router.get("/health")
def health(request: Request):
    predictor = request.app.state.predictor
    return {
        "status": "healthy" if predictor else "unhealthy",
        "model_loaded": predictor is not None,
        "device": predictor.device if predictor else None,
        "samples": list(request.app.state.samples),
        "sample_labels": {
            name: path.parent.name
            for name, path in request.app.state.samples.items()
            if predictor and path.parent.name in predictor.class_names
        },
    }


@router.get("/samples/{filename}", include_in_schema=False)
def sample_image(filename: str, request: Request):
    sample = request.app.state.samples.get(filename)
    if sample is None:
        raise HTTPException(404, "Sample not found.")
    return FileResponse(sample, media_type="image/jpeg")


@router.get("/classes")
def get_classes(predictor=Depends(get_predictor)):
    return {"classes": predictor.class_names, "num_classes": predictor.num_classes}


@router.get("/model_info")
def get_model_info(predictor=Depends(get_predictor)):
    return predictor.get_model_info()


@router.post("/predict")
def predict(
    file: UploadFile = File(...),
    threshold: float = Query(DEFAULT_THRESHOLD, ge=0, le=1),
    explain: bool = False,
    explain_all: bool = False,
    check_input: bool = False,
    predictor=Depends(get_predictor),
):
    image, quality = prepare_upload(file, predictor, check_input)
    result = predictor.predict_from_pil(
        image, threshold=threshold, explain=explain, explain_all=explain_all
    )
    if quality:
        result["input_quality"] = quality
    return {"filename": file.filename, "result": result}


@router.post("/predict_batch")
def predict_batch(
    files: list[UploadFile] = File(...),
    threshold: float = Query(DEFAULT_THRESHOLD, ge=0, le=1),
    check_input: bool = False,
    predictor=Depends(get_predictor),
):
    if len(files) > 50:
        raise HTTPException(400, "Maximum 50 images per batch.")
    results = [{"filename": file.filename} for file in files]
    for start in range(0, len(files), 16):
        valid, tensors = [], []
        for i, file in enumerate(files[start : start + 16], start):
            try:
                image, quality = prepare_upload(file, predictor, check_input)
                tensors.append(predictor.preprocess(image))
                valid.append((i, quality))
            except HTTPException as exc:
                results[i]["error"] = exc.detail
        if valid:
            scores = predictor.predict_tensors(torch.stack(tensors), threshold=threshold)
            for (i, quality), result in zip(valid, scores, strict=True):
                if quality:
                    result["input_quality"] = quality
                results[i]["result"] = result
    return {"total_images": len(files), "results": results}


@router.post("/top_k")
def top_k(file: UploadFile = File(...), k: int = Query(3, ge=1), predictor=Depends(get_predictor)):
    scores = predictor.get_top_k_predictions_from_pil(read_image(file), k)
    return {"filename": file.filename, "top_k": scores}


@router.post("/predict_url", deprecated=True)
def predict_url():
    raise HTTPException(410, "URL fetching is disabled. Upload the image to /predict.")


app = create_app()
