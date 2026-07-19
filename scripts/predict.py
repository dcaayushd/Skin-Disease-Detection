"""Prediction Script for Skin Disease Detection"""

import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.predictor import load_predictor_from_config
from src.models.runtime import default_checkpoint


def predict_image(predictor, image):
    """Predict on a single image."""
    result = predictor.predict_from_pil(image)

    class_name = result['class']
    confidence = result['confidence']
    probs = result['probabilities']

    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)

    output = f"**Prediction:** {class_name}\n\n"
    output += f"**Confidence:** {confidence:.2%}\n\n"
    if result['review_reasons']:
        reasons = ", ".join(reason.replace("_", " ") for reason in result['review_reasons'])
        output += f"**Review flags:** {reasons}\n\n"
    if len(result["candidates"]) > 1:
        output += "**Additional candidates:** " + ", ".join(result["candidates"][1:]) + "\n\n"
    output += "**All Probabilities:**\n"

    for cls, prob in sorted_probs:
        bar = "█" * int(prob * 20)
        output += f"- {cls}: {prob:.2%} {bar}\n"

    return output


def create_demo(model_path: str, config_path: str = 'configs/default.yaml', device: str = 'auto'):
    """Create Gradio demo interface."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(
            "Gradio is required for --gradio. Install it with `pip install gradio`."
        ) from exc

    print("Loading model...")
    predictor = load_predictor_from_config(config_path, model_path, device)

    print("Creating Gradio interface...")
    example_paths = [
        path for path in ["examples/melanoma.jpg", "examples/nevus.jpg"] if Path(path).exists()
    ]

    interface = gr.Interface(
        fn=lambda img: predict_image(predictor, img),
        inputs=gr.Image(type="pil", label="Upload Skin Image"),
        outputs=gr.Markdown(label="Prediction Result"),
        title="Skin Disease Detection",
        description="Explore model scores on dermoscopic images. For research use only.",
        examples=example_paths or None,
        theme=gr.themes.Soft(),
    )

    return interface


def main(args):
    if args.demo and not args.share:
        import uvicorn
        import yaml
        from src.inference.api import create_app

        config = yaml.safe_load(Path(args.config).read_text())
        local = args.host in {"127.0.0.1", "localhost", "::1"}
        samples = (
            Path(config["paths"]["data_dir"]) / "test" if local and not args.no_samples else False
        )
        app = create_app(args.model, args.device, samples, config)
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.gradio or args.share:
        interface = create_demo(model_path=args.model, config_path=args.config, device=args.device)
        interface.launch(server_name=args.host, server_port=args.port, share=args.share)
    else:
        predictor = load_predictor_from_config(args.config, args.model, args.device)

        if args.image:
            result = predictor.predict(args.image)
            print(f"\nPrediction: {result['class']}")
            print(f"Confidence: {result['confidence']:.2%}")
            if result['review_reasons']:
                print("Review flags:", ", ".join(result['review_reasons']))
            if len(result["candidates"]) > 1:
                print("Additional candidates:", ", ".join(result["candidates"][1:]))
            print("\nAll probabilities:")
            for cls, prob in sorted(
                result['probabilities'].items(), key=lambda x: x[1], reverse=True
            ):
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
                    flags = ", ".join(result["review_reasons"])
                    suffix = f" [review: {flags}]" if flags else ""
                    print(f"  {filename}: {result['class']} ({result['confidence']:.2%}){suffix}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Skin Disease Prediction')

    parser.add_argument(
        '--model',
        type=str,
        default=default_checkpoint(),
        help='Path to a checkpoint (defaults to MODEL_PATH or a local trained model)',
    )
    parser.add_argument(
        '--config', type=str, default='configs/default.yaml', help='Path to config file'
    )
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')

    parser.add_argument('--image', type=str, default=None, help='Path to single image')
    parser.add_argument('--directory', type=str, default=None, help='Path to directory of images')
    parser.add_argument(
        '--batch_size', type=int, default=32, help='Batch size for directory prediction'
    )

    parser.add_argument('--gradio', action='store_true', help='Use the legacy Gradio demo')
    parser.add_argument('--no-samples', action='store_true', help='Disable local HAM10000 examples')
    parser.add_argument('--demo', action='store_true', help='Launch the local analysis workspace')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Demo host')
    parser.add_argument('--port', type=int, default=7860, help='Demo port')
    parser.add_argument('--share', action='store_true', help='Create a public Gradio share link')

    args = parser.parse_args()
    main(args)
