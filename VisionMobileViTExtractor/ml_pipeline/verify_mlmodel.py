"""
Verify the exported Core ML .mlmodel protobuf specification, inputs, outputs,
layer topology, and metadata.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import coremltools as ct


def verify_mlmodel(model_path: Path) -> None:
    if not model_path.exists():
        raise FileNotFoundError(f".mlmodel file not found: {model_path}")

    mlmodel = ct.models.MLModel(str(model_path))
    spec = mlmodel.get_spec()

    print("=" * 72)
    print(f"Core ML Model Verification: {model_path.name}")
    print("=" * 72)
    print(f"File Path       : {model_path}")
    print(f"File Size       : {model_path.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"Spec Version    : {spec.specificationVersion}")
    print(f"Model Type      : {spec.WhichOneof('Type')}")
    print(f"Short Desc      : {spec.description.metadata.shortDescription}")
    print(f"Author          : {spec.description.metadata.author}")
    print(f"Version         : {spec.description.metadata.versionString}")
    print(f"User Metadata   : {dict(spec.description.metadata.userDefined)}")

    print("\nInputs:")
    for inp in spec.description.input:
        kind = inp.type.WhichOneof("Type")
        if kind == "imageType":
            img = inp.type.imageType
            print(f"  - {inp.name}: Image({img.width}x{img.height}, colorSpace={img.colorSpace})")
        else:
            print(f"  - {inp.name}: {kind}")

    print("\nOutputs:")
    for out in spec.description.output:
        print(f"  - {out.name}: {out.type.WhichOneof('Type')}")

    print(f"\nPredicted Feature Name       : {spec.description.predictedFeatureName}")
    print(f"Predicted Probabilities Name : {spec.description.predictedProbabilitiesName}")

    if spec.WhichOneof("Type") == "neuralNetworkClassifier":
        nn = spec.neuralNetworkClassifier
        print(f"NeuralNetworkClassifier Layers: {len(nn.layers)}")
        print(f"Class Labels ({len(nn.stringClassLabels.vector)}): {list(nn.stringClassLabels.vector)}")
        assert len(nn.layers) > 20, "Expected full MobileViT layer graph"
        assert len(nn.stringClassLabels.vector) >= 2, "Expected class labels"
    elif spec.WhichOneof("Type") == "neuralNetwork":
        nn = spec.neuralNetwork
        print(f"NeuralNetwork Layers          : {len(nn.layers)}")
    else:
        raise AssertionError(f"Unexpected Core ML spec type: {spec.WhichOneof('Type')}")

    print("\n[PASS] .mlmodel specification is valid and ready for Xcode / Apple Vision.")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    default_path = (
        project_root
        / "VisionMobileViTExtractor"
        / "Resources"
        / "Models"
        / "MobileViTDocumentClassifier.mlmodel"
    )
    parser = argparse.ArgumentParser(description="Verify exported .mlmodel file")
    parser.add_argument("model_path", nargs="?", type=Path, default=default_path)
    args = parser.parse_args()
    verify_mlmodel(args.model_path)


if __name__ == "__main__":
    main()
