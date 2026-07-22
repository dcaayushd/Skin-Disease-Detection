"""Evaluation Script for Skin Disease Detection"""

import json
import os
import sys
import argparse
import yaml
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import create_data_loaders
from src.models.runtime import (
    blend_checkpoints,
    check_compatible,
    load_checkpoint,
    model_summary,
    resolve_device,
)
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
    blend_with = getattr(args, "blend_with", None)
    reference_json = getattr(args, "reference_json", None)
    if reference_json and (not args.calibrate_to or Path(reference_json).suffix != ".json"):
        raise ValueError("--reference-json requires a .json output path and --calibrate-to.")
    if reference_json and any(
        Path(path).resolve() == Path(reference_json).resolve()
        for path in (
            args.model,
            args.calibrate_to,
            compare_to,
            blend_with,
            Path(args.output_dir) / "evaluation_results.json",
        )
        if path
    ):
        raise ValueError("Use a separate file for the aggregate reference report.")
    if args.calibrate_to and any(
        Path(source).resolve() == Path(args.calibrate_to).resolve()
        for source in (args.model, compare_to, blend_with)
        if source
    ):
        raise ValueError("Use a separate output path for the calibrated model.")
    model = load_checkpoint(args.model, device, config)
    validation_only = getattr(args, "validation_only", False)
    coverage = getattr(args, "review_coverage", None)
    if coverage is not None and not (args.calibrate_to or validation_only):
        raise ValueError("--review-coverage requires --calibrate-to or --validation-only.")
    if validation_only and (args.calibrate_to or compare_to):
        raise ValueError("Use --validation-only without --calibrate-to or --compare-to.")
    if blend_with:
        if not (validation_only or args.calibrate_to):
            raise ValueError("--blend-with requires --calibrate-to or --validation-only.")
        if Path(args.model).resolve() == Path(blend_with).resolve():
            raise ValueError("Choose two different checkpoints to blend.")
        model = blend_checkpoints(
            model, load_checkpoint(blend_with, device, config), tta=getattr(args, "tta", False)
        )
        print("Averaging raw logits from", model.members)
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
    reuse_calibration = getattr(args, "reuse_calibration", False)
    if reuse_calibration and (
        not args.calibrate_to or validation_only or not model.calibration or coverage is not None
        or blend_with or getattr(args, "tta", False)
    ):
        raise ValueError("Reuse requires an unchanged calibrated model and a new output path.")
    if (args.calibrate_to or validation_only) and not reuse_calibration:
        if coverage is None and model.review_policy:
            coverage = model.review_policy["target"]
        print(
            "Validation calibration", calibrate(model, val_loader, device, review_coverage=coverage)
        )
        if model.review_policy:
            print("Validation review cutoffs", model.review_policy)
    if validation_only:
        return

    baseline = None
    if compare_to:
        reference = load_checkpoint(compare_to, device, config)
        check_compatible(model, reference)
        print("Scoring the baseline on the same test loader...")
        baseline = ModelEvaluator(reference, device, model.class_names).evaluate(
            test_loader, return_predictions=True
        )
        baseline["architecture"] = reference.architecture
        baseline["members"] = getattr(reference, "members", None)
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
    results["members"] = getattr(model, "members", None)
    results['tta'] = model.tta
    results['review_policy'] = model.review_policy
    if baseline is not None:
        if baseline["labels"] != results["labels"]:
            raise ValueError("Test labels changed between evaluations.")
        results["baseline"] = {
            key: baseline[key]
            for key in ("architecture", "members", "tta", "epoch", "metrics", "per_class")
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
                'review_policy',
                'tta',
            )
        }
        if results["members"]:
            metadata["members"] = results["members"]
        # Keep only aggregate test metrics in the deployment artifact.
        summary = dict(
            metrics=results['metrics'],
            lesions=results['lesions'],
            reliability=results['reliability'],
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
        if reference_json:
            model.evaluation = summary
            path = Path(reference_json)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(model_summary(model), indent=2, allow_nan=False) + "\n")
            print(f"Saved aggregate reference report to {path}")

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

    parser.add_argument("--reuse-calibration", action="store_true",
                        help="Keep fitted temperature and review cutoffs when adding test results.")
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument(
        "--reference-json",
        help="Also save aggregate metrics for the offline model details page (requires --calibrate-to)",
    )
    parser.add_argument(
        '--review-coverage',
        type=float,
        help='Fit additional review labels on grouped validation images, e.g. 0.90',
    )
    parser.add_argument('--compare-to', help='Score a baseline checkpoint on the same test images')
    parser.add_argument(
        "--blend-with", help="Average raw logits with a second checkpoint before calibration"
    )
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
