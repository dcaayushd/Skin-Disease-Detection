"""Technical checks for user uploads. These do not test clinical suitability."""

import numpy as np
from PIL import Image


def flatten_alpha(image):
    """Keep hidden RGB values out of the classifier and match the viewer's background."""
    if "A" not in image.getbands() and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    background = Image.new("RGB", image.size, (239, 242, 247))
    background.paste(rgba, mask=rgba.getchannel("A"))
    return background


def inspect_input(image, model_size):
    """Reject exactly flat inputs and describe potential loss of detail on resize."""
    if all(low == high for low, high in image.getextrema()):
        raise ValueError("The image has no visible variation. Choose a different image.")
    height, width = model_size
    warnings = []
    if image.width < width or image.height < height:
        warnings.append("upscaled")
    ratio = (image.width / image.height) / (width / height)
    if ratio < 0.5 or ratio > 2:
        warnings.append("aspect_ratio")
    # Measure spread per channel, so a dark or light mean alone causes no alert.
    pixels = np.asarray(image.resize((96, 96), Image.Resampling.BOX)).reshape(-1, 3)
    low, high = np.percentile(pixels, [5, 95], axis=0)
    spread = float((high - low).max())
    if spread < 16:
        warnings.append("low_contrast")
    return dict(width=image.width, height=image.height, channel_spread=spread, warnings=warnings)
