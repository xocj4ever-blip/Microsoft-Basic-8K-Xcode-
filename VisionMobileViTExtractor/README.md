# VisionMobileViTExtractor

An Apple Xcode project combining **Apple Vision**, **Apple OCR** (`VNRecognizeTextRequest`), **PDFKit**, and a **MobileViT** model built & trained in **TensorFlow** and exported as a Core ML **`.mlmodel`** file (`MobileViTDocumentClassifier.mlmodel`).

---

## Architecture Overview

```text
Image / Multi-Page PDF
        │
        ├──► PDFKit (PDFRendererService) ──► High-DPI CGImage pages + embedded PDF text
        │
        ▼
VNImageRequestHandler (Single coordinated Apple Vision pass per page)
        ├──► VNRecognizeTextRequest (Apple OCR)
        │        └─► Reading-order text lines, bounding boxes, confidences
        ├──► VNDetectDocumentSegmentationRequest (Apple Vision)
        │        └─► Document page boundary detection
        └──► VNCoreMLRequest ──► MobileViTDocumentClassifier.mlmodel (TensorFlow → Core ML)
                 └─► Visual document category & probability distribution
                     (invoice, receipt, contract, form, id_document, report)
        │
        ▼
StructuredDataExtractor (Foundation NSDataDetector + Vision Geometry + MobileViT Context)
        ├──► Visual + OCR fused classification (75% MobileViT + 25% OCR cues)
        ├──► Dates, currency totals, emails, phone numbers, URLs, addresses
        ├──► Explicit Key: Value pairs & category-guided identifiers
        └──► Unified Codable JSON export
```

---

## Strict Tools & Frameworks Used

- **Xcode Project (Swift / SwiftUI / iOS 16+ / Mac Catalyst)**:
  - `Vision` (`VNImageRequestHandler`, `VNRecognizeTextRequest`, `VNDetectDocumentSegmentationRequest`, `VNCoreMLModel`, `VNCoreMLRequest`)
  - `CoreML` (`MLModel`, `MLModelConfiguration`, compiled `.mlmodel`)
  - `PDFKit` (`PDFDocument`, `PDFPage` rendering to `CGImage`)
  - `Foundation` (`NSDataDetector`, `JSONEncoder`, `NSRegularExpression`)
  - `SwiftUI`, `PhotosUI`, `UniformTypeIdentifiers`
- **Model Training & Export (`ml_pipeline/`)**:
  - **TensorFlow** (`tensorflow` / `tf.keras`) — full MobileViT (MV2 Inverted Residual blocks + MobileViT local-global Transformer blocks with Multi-Head Self-Attention)
  - **coremltools** — direct conversion from TensorFlow to a standalone **`.mlmodel`** file with embedded RGB image scaling (`1/255.0`) and `ClassifierConfig` (`classLabel` + `classLabelProbs`).

---

## Project Structure

```text
VisionMobileViTExtractor/
├── VisionMobileViTExtractor.xcodeproj/      # Ready-to-open Apple Xcode project (App + XCTest target)
├── VisionMobileViTExtractor/
│   ├── App/
│   │   └── VisionMobileViTExtractorApp.swift
│   ├── Models/
│   │   └── DocumentModels.swift             # Codable results, OCR blocks, MobileViT predictions, structured fields
│   ├── Services/
│   │   ├── PDFRendererService.swift         # PDFKit multi-page renderer
│   │   ├── VisionOCRService.swift           # Apple Vision OCR + document segmentation
│   │   ├── MobileViTClassifierService.swift # Core ML + VNCoreMLRequest wrapper
│   │   ├── StructuredDataExtractor.swift    # NSDataDetector + MobileViT-guided data extraction & fusion
│   │   └── DocumentAnalysisPipeline.swift   # Async coordinator + built-in sample image/PDF builders
│   ├── Views/
│   │   ├── ContentView.swift
│   │   ├── DocumentPreviewOverlayView.swift # Interactive OCR bounding box overlay
│   │   └── AnalysisDetailViews.swift        # Overview, OCR Text, Structured Data, JSON Export tabs
│   └── Resources/
│       ├── Info.plist
│       ├── Assets.xcassets/
│       └── Models/
│           └── MobileViTDocumentClassifier.mlmodel  # Trained & exported TensorFlow MobileViT model
├── VisionMobileViTExtractorTests/
│   └── DocumentPipelineTests.swift          # XCTest suite for extraction, PDFKit, Vision & MobileViT
└── ml_pipeline/
    ├── requirements.txt
    ├── mobilevit_tf.py                      # Pure TensorFlow MobileViT-XXS / XS / S implementation
    ├── dataset.py                           # Directory dataset loader + synthetic document generator
    ├── train_and_export.py                  # End-to-end TensorFlow training & Core ML .mlmodel export
    └── verify_mlmodel.py                    # Protobuf & metadata verification for the exported .mlmodel
```

---

## Opening & Running in Xcode (macOS)

1. Open `VisionMobileViTExtractor.xcodeproj` in Xcode 15+.
2. Select the `VisionMobileViTExtractor` scheme and choose an iOS Simulator (iOS 16+) or connected iPhone/iPad (or My Mac via Mac Catalyst).
3. Build & Run (`Cmd + R`).
   - Xcode automatically compiles `MobileViTDocumentClassifier.mlmodel` into `.mlmodelc` inside the app bundle during the Sources build phase.
4. Test immediately using:
   - **Sample Invoice** / **Sample 2-Page PDF** buttons (built-in test fixtures),
   - **Pick Image** (`PhotosPicker`), or
   - **Import PDF / File** (`fileImporter` supporting `.pdf` and images).
5. Run unit tests via `Cmd + U` (`VisionMobileViTExtractorTests`).

---

## Retraining MobileViT in TensorFlow & Re-exporting `.mlmodel`

From inside `ml_pipeline/`:

```bash
# Train on the built-in synthetic document layout dataset and overwrite the Xcode .mlmodel
python train_and_export.py --epochs 12 --samples-per-class 90 --variant xxs

# Or train on your own labeled document image dataset (subfolders = class names)
python train_and_export.py --data-dir /path/to/document_dataset --epochs 25 --variant xs

# Verify the exported .mlmodel specification
python verify_mlmodel.py
```

### Supported MobileViT Variants (`--variant`)
- `xxs` (default): Lightweight (~1.3M params), ideal for real-time on-device Apple Neural Engine inference.
- `xs`: Balanced accuracy/size (~2.3M params).
- `s`: Higher capacity (~5.6M params).
