"""Inference module for Skin Disease Detection"""

from .predictor import SkinDiseasePredictor
from .api import app

__all__ = ['SkinDiseasePredictor', 'app']