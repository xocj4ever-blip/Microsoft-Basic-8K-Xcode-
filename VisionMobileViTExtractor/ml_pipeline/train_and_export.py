"""
Train the TensorFlow MobileViT document classifier and export it as a Core ML .mlmodel file.

Usage:
    # Train on built-in synthetic document dataset and export .mlmodel into Xcode project:
    python train_and_export.py --epochs 12 --samples-per-class 90

    # Train on your own labeled document image directory:
    python train_and_export.py --data-dir /path/to/documents --epochs 25 --variant xs
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import List

import coremltools as ct
import numpy as np
import tensorflow as tf

from dataset import generate_synthetic_dataset, load_directory_dataset
from mobilevit_tf import build_mobilevit


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    default_xcode_model = (
        project_root
        / "VisionMobileViTExtractor"
        / "Resources"
        / "Models"
        / "MobileViTDocumentClassifier.mlmodel"
    )
    parser = argparse.ArgumentParser(
        description="Train TensorFlow MobileViT and export to Core ML .mlmodel"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional directory of labeled document image subfolders. Uses built-in synthetic data if omitted.",
    )
    parser.add_argument(
        "--variant",
        choices=["xxs", "xs", "s"],
        default="xxs",
        help="MobileViT variant to build in TensorFlow (default: xxs).",
    )
    parser.add_argument("--image-size", type=int, default=256, help="Square input resolution (multiple of 32).")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=90,
        help="Synthetic samples generated per class when --data-dir is not specified.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Initial Adam learning rate.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
        help="Directory for TensorFlow SavedModel, training metrics, and exported .mlmodel.",
    )
    parser.add_argument(
        "--xcode-model-path",
        type=Path,
        default=default_xcode_model,
        help="Destination path inside the Xcode project bundle for the exported .mlmodel file.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def export_to_mlmodel(
    tf_model: tf.keras.Model,
    class_names: List[str],
    image_size: int,
    variant: str,
    mlmodel_path: Path,
) -> ct.models.MLModel:
    """
    Convert the trained TensorFlow MobileViT model to a single Core ML .mlmodel file.

    Uses convert_to="neuralnetwork" so coremltools produces a standalone .mlmodel
    protobuf file with built-in RGB image preprocessing (scale=1/255) and a
    Core ML ClassifierConfig for seamless VNCoreMLRequest integration in Apple Vision.
    """
    input_name = tf_model.inputs[0].name.split(":")[0]
    image_input = ct.ImageType(
        name=input_name,
        shape=(1, image_size, image_size, 3),
        scale=1.0 / 255.0,
        bias=[0.0, 0.0, 0.0],
        color_layout=ct.colorlayout.RGB,
    )
    classifier_config = ct.ClassifierConfig(
        class_labels=class_names,
        predicted_feature_name="classLabel",
    )

    print(f"\n[Core ML Export] Converting TensorFlow MobileViT ({variant}) -> {mlmodel_path} ...")
    mlmodel = ct.convert(
        tf_model,
        source="tensorflow",
        convert_to="neuralnetwork",
        inputs=[image_input],
        classifier_config=classifier_config,
        minimum_deployment_target=ct.target.iOS14,
    )

    spec = mlmodel.get_spec()
    prob_output_name = spec.description.predictedProbabilitiesName
    if prob_output_name and prob_output_name != "classLabelProbs":
        ct.utils.rename_feature(spec, prob_output_name, "classLabelProbs")
        mlmodel = ct.models.MLModel(spec)

    mlmodel.author = "VisionMobileViTExtractor Pipeline (TensorFlow + coremltools)"
    mlmodel.license = "MIT"
    mlmodel.version = "1.0.0"
    mlmodel.short_description = (
        f"MobileViT-{variant.upper()} document visual classifier trained in TensorFlow "
        f"for combined Apple Vision OCR + structured data extraction."
    )
    mlmodel.input_description[input_name] = (
        f"RGB document or PDF page image ({image_size}x{image_size})."
    )
    mlmodel.output_description["classLabel"] = "Top predicted document category."
    mlmodel.output_description["classLabelProbs"] = "Probability distribution across document categories."
    mlmodel.user_defined_metadata["architecture"] = f"MobileViT-{variant.upper()}"
    mlmodel.user_defined_metadata["framework"] = "TensorFlow"
    mlmodel.user_defined_metadata["classes"] = json.dumps(class_names)

    mlmodel_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(mlmodel_path))
    print(f"[Core ML Export] Saved .mlmodel ({mlmodel_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return mlmodel


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = args.output_dir / "sample_documents"

    if args.data_dir is not None:
        print(f"[Dataset] Loading images from {args.data_dir} ...")
        train_ds, val_ds, class_names = load_directory_dataset(
            args.data_dir,
            image_size=args.image_size,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        x_val = None
        y_val = None
    else:
        print(
            f"[Dataset] Generating synthetic document dataset "
            f"({args.samples_per_class} samples/class, size={args.image_size}) ..."
        )
        train_ds, val_ds, class_names, x_val, y_val = generate_synthetic_dataset(
            samples_per_class=args.samples_per_class,
            image_size=args.image_size,
            seed=args.seed,
            save_sample_dir=sample_dir,
        )

    print(f"[Dataset] Classes ({len(class_names)}): {class_names}")

    # Build MobileViT strictly in TensorFlow
    model = build_mobilevit(
        num_classes=len(class_names),
        input_shape=(args.image_size, args.image_size, 3),
        variant=args.variant,
    )
    model.summary(line_length=100)

    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=args.learning_rate,
        decay_steps=max(1, args.epochs * 20),
        alpha=0.05,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    best_weights_path = args.output_dir / "mobilevit_best.weights.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
    ]

    print(f"\n[Training] Starting TensorFlow MobileViT-{args.variant.upper()} training for {args.epochs} epochs ...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    if best_weights_path.exists():
        model.load_weights(str(best_weights_path))

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"\n[Evaluation] Best Validation Loss: {val_loss:.4f} | Validation Accuracy: {val_acc * 100:.2f}%")

    # Save TensorFlow SavedModel and metadata
    saved_model_dir = args.output_dir / "mobilevit_savedmodel"
    model.export(str(saved_model_dir)) if hasattr(model, "export") else model.save(str(saved_model_dir))

    metadata = {
        "architecture": f"MobileViT-{args.variant.upper()}",
        "framework": "TensorFlow",
        "tensorflow_version": tf.__version__,
        "coremltools_version": ct.__version__,
        "input_shape": [args.image_size, args.image_size, 3],
        "classes": class_names,
        "validation_loss": float(val_loss),
        "validation_accuracy": float(val_acc),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }
    (args.output_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Export to Core ML .mlmodel
    artifact_mlmodel_path = args.output_dir / "MobileViTDocumentClassifier.mlmodel"
    export_to_mlmodel(
        tf_model=model,
        class_names=class_names,
        image_size=args.image_size,
        variant=args.variant,
        mlmodel_path=artifact_mlmodel_path,
    )

    # Copy .mlmodel directly into the Xcode project resources
    args.xcode_model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(artifact_mlmodel_path, args.xcode_model_path)
    print(f"[Xcode Sync] Copied .mlmodel -> {args.xcode_model_path}")

    # Optional sanity check predictions on validation samples
    if x_val is not None and y_val is not None:
        preds = np.argmax(model.predict(x_val[:12], verbose=0), axis=-1)
        matches = int(np.sum(preds == y_val[:12]))
        print(f"[Sanity Check] Sample predictions matched: {matches}/12")


if __name__ == "__main__":
    main()
