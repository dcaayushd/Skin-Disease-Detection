"""Evaluation Script for Skin Disease Detection"""

import os
import sys
import argparse
import yaml
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import create_data_loaders
from src.models.runtime import load_checkpoint, resolve_device
from src.models.base import atomic_save
from src.evaluation.calibration import calibrate
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.metrics import grouped_intervals


def main(args):
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    device = resolve_device(args.device if args.device else config.get('device', 'auto'))
    print(f"Using device: {device}")

    compare_to = getattr(args, "compare_to", None)
    if args.calibrate_to and any(
        Path(source).resolve() == Path(args.calibrate_to).resolve()
        for source in (args.model, compare_to)
        if source
    ):
        raise ValueError("Use a separate output path for the calibrated model.")
    model = load_checkpoint(args.model, device, config)
    validation_only = getattr(args, "validation_only", False)
    if validation_only and (args.calibrate_to or compare_to):
        raise ValueError("Use --validation-only without --calibrate-to or --compare-to.")
    if getattr(args, "tta", False) and not model.tta:
        if not args.calibrate_to and not validation_only:
            raise ValueError("Enabling --tta requires --calibrate-to to refit the temperature.")
        model.tta = True
    _, val_loader, test_loader = create_data_loaders(
        data_dir=args.data_dir or config['paths']['data_dir'],
        batch_size=args.batch_size,
        image_size=model.image_size,
        num_workers=args.workers if args.workers is not None else config.get('num_workers', 0),
        class_names=model.class_names,
        mean=model.mean,
        std=model.std,
        seed=model.seed,
    )
    if args.calibrate_to or validation_only:
        print("Validation calibration", calibrate(model, val_loader, device))
    if validation_only:
        return

    baseline = None
    if compare_to:
        reference = load_checkpoint(compare_to, device, config)
        for field in ("class_names", "image_size", "mean", "std"):
            if tuple(getattr(reference, field)) != tuple(getattr(model, field)):
                raise ValueError(f"Paired evaluation requires the same {field}.")
        print("Scoring the baseline on the same test loader...")
        baseline = ModelEvaluator(reference, device, model.class_names).evaluate(
            test_loader, return_predictions=True
        )
        baseline["architecture"] = reference.architecture
        baseline["tta"] = reference.tta
        baseline["epoch"] = (
            reference.initial_epoch + reference.epoch + 1 if reference.epoch is not None else None
        )
        del reference

    print(f"Test samples: {len(test_loader.dataset)}")
    evaluator = ModelEvaluator(model, device=device, class_names=model.class_names)
    results = evaluator.evaluate(test_loader, return_predictions=True)
    results['calibration'] = model.calibration
    results['architecture'] = model.architecture
    results['tta'] = model.tta
    if baseline is not None:
        if baseline["labels"] != results["labels"]:
            raise ValueError("Test labels changed between evaluations.")
        results["baseline"] = {
            key: baseline[key] for key in ("architecture", "tta", "epoch", "metrics", "per_class")
        }
    # This loader uses sequential order, so each label aligns with its group ID.
    if hasattr(test_loader.dataset, 'group_ids'):
        results['intervals'] = grouped_intervals(
            results['labels'],
            results['predictions'],
            test_loader.dataset.group_ids,
            model.class_names,
            seed=model.seed,
            baseline=baseline["predictions"] if baseline is not None else None,
        )
    if args.calibrate_to:
        output = Path(args.calibrate_to)
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            name: getattr(model, name)
            for name in (
                'architecture',
                'num_classes',
                'image_size',
                'class_names',
                'mean',
                'std',
                'seed',
                'epoch',
                'initial_epoch',
                'val_f1_macro',
                'temperature',
                'calibration',
                'tta',
            )
        }
        # Keep only aggregate test metrics in the deployment artifact.
        summary = dict(
            metrics=results['metrics'],
            per_class=results['per_class'],
            confusion_matrix=results['confusion_matrix'],
            review=results['review'],
            samples=len(results['labels']),
            intervals=results.get('intervals'),
            baseline=results.get('baseline'),
        )
        atomic_save(
            dict(model_state_dict=model.cpu().state_dict(), evaluation=summary, **metadata), output
        )
        print(f"Saved calibrated checkpoint to {output}")

    evaluator.print_results(results)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluator.save_results(results, output_dir / 'evaluation_results.json')

    if args.no_plots:
        return
    print("\nGenerating visualizations...")
    from src.evaluation.visualization import (
        plot_confusion_matrix,
        plot_roc_curves,
        plot_precision_recall,
    )

    cm = np.array(results['confusion_matrix'])
    plot_confusion_matrix(cm, model.class_names, save_path=str(output_dir / 'confusion_matrix.png'))

    y_true = np.array(results['labels'])
    y_proba = np.array(results['probabilities'])

    plot_roc_curves(
        y_true, y_proba, model.class_names, save_path=str(output_dir / 'roc_curves.png')
    )

    plot_precision_recall(
        y_true, y_proba, model.class_names, save_path=str(output_dir / 'precision_recall.png')
    )

    print(f"\nResults saved to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Skin Disease Detection Model')

    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--compare-to', help='Score a baseline checkpoint on the same test images')
    parser.add_argument(
        '--tta',
        action='store_true',
        help='Average logits over four orientations before calibration',
    )
    parser.add_argument(
        '--validation-only',
        action='store_true',
        help='Compare validation scores without evaluating test images or saving a checkpoint',
    )
    parser.add_argument(
        '--calibrate-to', help='Fit on validation and save a separate inference checkpoint'
    )
    parser.add_argument(
        '--no-plots', action='store_true', help='Write the report without rendering figures'
    )
    parser.add_argument('--data_dir', type=str, default=None, help='Data directory')
    parser.add_argument(
        '--config', type=str, default='configs/default.yaml', help='Path to config file'
    )
    parser.add_argument(
        '--output_dir', type=str, default='output/evaluation', help='Output directory'
    )
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Data loading workers, zero for in-process loading',
    )
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')

    args = parser.parse_args()
    main(args)
