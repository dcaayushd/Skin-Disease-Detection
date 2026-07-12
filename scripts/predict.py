"""Prediction Script for Skin Disease Detection"""

import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.predictor import SkinDiseasePredictor, load_predictor_from_config


def predict_image(predictor, image):
    """Predict on a single image."""
    result = predictor.predict_from_pil(image)

    class_name = result['class']
    confidence = result['confidence']
    probs = result['probabilities']

    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)

    output = f"**Prediction:** {class_name}\n\n"
    output += f"**Confidence:** {confidence:.2%}\n\n"
    output += "**All Probabilities:**\n"

    for cls, prob in sorted_probs:
        bar = "█" * int(prob * 20)
        output += f"- {cls}: {prob:.2%} {bar}\n"

    return output


def create_demo(
    model_path: str,
    config_path: str = 'configs/default.yaml',
    device: str = 'auto'
):
    """Create Gradio demo interface."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Gradio is required for --demo. Install it with `pip install gradio`.") from exc

    print("Loading model...")
    predictor = load_predictor_from_config(config_path, model_path, device)

    print("Creating Gradio interface...")
    example_paths = [
        path for path in ["examples/melanoma.jpg", "examples/nevus.jpg"]
        if Path(path).exists()
    ]

    interface = gr.Interface(
        fn=lambda img: predict_image(predictor, img),
        inputs=gr.Image(type="pil", label="Upload Skin Image"),
        outputs=gr.Markdown(label="Prediction Result"),
        title="Skin Disease Detection",
        description="Upload a dermatoscopic image to detect skin diseases using deep learning.",
        examples=example_paths or None,
        theme=gr.themes.Soft()
    )

    return interface


def main(args):
    if args.demo:
        interface = create_demo(
            model_path=args.model,
            config_path=args.config,
            device=args.device
        )
        interface.launch(
            server_name=args.host,
            server_port=args.port,
            share=args.share
        )
    else:
        predictor = load_predictor_from_config(
            args.config, args.model, args.device
        )

        if args.image:
            result = predictor.predict(args.image)
            print(f"\nPrediction: {result['class']}")
            print(f"Confidence: {result['confidence']:.2%}")
            print("\nAll probabilities:")
            for cls, prob in sorted(result['probabilities'].items(), key=lambda x: x[1], reverse=True):
                print(f"  {cls}: {prob:.2%}")

        elif args.directory:
            from src.inference.predictor import BatchPredictor

            batch = BatchPredictor(predictor, batch_size=args.batch_size)
            results = batch.predict_directory(args.directory)

            print(f"\nProcessed {len(results)} images")
            for filename, result in results.items():
                if 'error' in result:
                    print(f"  {filename}: ERROR - {result['error']}")
                else:
                    print(f"  {filename}: {result['class']} ({result['confidence']:.2%})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Skin Disease Prediction')

    parser.add_argument('--model', type=str, default='models/checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to config file')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')

    parser.add_argument('--image', type=str, default=None,
                        help='Path to single image')
    parser.add_argument('--directory', type=str, default=None,
                        help='Path to directory of images')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for directory prediction')

    parser.add_argument('--demo', action='store_true',
                        help='Launch Gradio demo')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                        help='Demo host')
    parser.add_argument('--port', type=int, default=7860,
                        help='Demo port')
    parser.add_argument('--share', action='store_true',
                        help='Create public share link')

    args = parser.parse_args()
    main(args)
