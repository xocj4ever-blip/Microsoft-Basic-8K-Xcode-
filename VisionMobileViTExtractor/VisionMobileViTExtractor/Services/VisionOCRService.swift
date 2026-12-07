import CoreGraphics
import Foundation
import Vision

/// Performs OCR and document boundary detection strictly using Apple's Vision framework.
struct VisionOCRService {
    struct Configuration {
        var recognitionLevel: VNRequestTextRecognitionLevel = .accurate
        var usesLanguageCorrection: Bool = true
        var automaticallyDetectsLanguage: Bool = true
        var recognitionLanguages: [String] = ["en-US"]
        var minimumTextHeight: Float = 0.0
    }

    struct OCROutput {
        let blocks: [OCRTextBlock]
        let fullText: String
        let documentBoundaryDetected: Bool
    }

    /// Creates a configured Apple Vision `VNRecognizeTextRequest`.
    func makeTextRecognitionRequest(
        configuration: Configuration = Configuration(),
        completion: @escaping ([OCRTextBlock]) -> Void
    ) -> VNRecognizeTextRequest {
        let request = VNRecognizeTextRequest { request, _ in
            let observations = (request.results as? [VNRecognizedTextObservation]) ?? []
            let blocks = Self.parseObservations(observations)
            completion(blocks)
        }
        request.recognitionLevel = configuration.recognitionLevel
        request.usesLanguageCorrection = configuration.usesLanguageCorrection
        request.minimumTextHeight = configuration.minimumTextHeight
        if #available(iOS 16.0, *) {
            request.automaticallyDetectsLanguage = configuration.automaticallyDetectsLanguage
        }
        if !configuration.recognitionLanguages.isEmpty {
            request.recognitionLanguages = configuration.recognitionLanguages
        }
        return request
    }

    /// Creates an Apple Vision document segmentation request to verify page boundaries.
    func makeDocumentSegmentationRequest(
        completion: @escaping (Bool) -> Void
    ) -> VNDetectDocumentSegmentationRequest {
        return VNDetectDocumentSegmentationRequest { request, _ in
            let observations = (request.results as? [VNRectangleObservation]) ?? []
            completion(!observations.isEmpty)
        }
    }

    /// Standalone OCR helper when running Vision OCR independently.
    func recognizeText(
        in cgImage: CGImage,
        orientation: CGImagePropertyOrientation = .up,
        configuration: Configuration = Configuration()
    ) throws -> OCROutput {
        var extractedBlocks: [OCRTextBlock] = []
        var detectedDoc = false

        let textRequest = makeTextRecognitionRequest(configuration: configuration) { blocks in
            extractedBlocks = blocks
        }
        let docRequest = makeDocumentSegmentationRequest { detected in
            detectedDoc = detected
        }

        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: orientation, options: [:])
        try handler.perform([textRequest, docRequest])

        let fullText = Self.assembleReadingOrderText(from: extractedBlocks)
        return OCROutput(
            blocks: extractedBlocks,
            fullText: fullText,
            documentBoundaryDetected: detectedDoc
        )
    }

    /// Converts raw `VNRecognizedTextObservation` values into reading-order `OCRTextBlock` items.
    static func parseObservations(_ observations: [VNRecognizedTextObservation]) -> [OCRTextBlock] {
        let blocks: [OCRTextBlock] = observations.compactMap { observation in
            let candidates = observation.topCandidates(3)
            guard let best = candidates.first else { return nil }
            let cleaned = best.string.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cleaned.isEmpty else { return nil }

            return OCRTextBlock(
                text: cleaned,
                confidence: best.confidence,
                boundingBox: observation.boundingBox,
                topCandidates: candidates.map(\.string)
            )
        }

        // Vision uses bottom-left origin (y=1 at top, y=0 at bottom).
        // Sort top-to-bottom into horizontal lines, then left-to-right within each line.
        return blocks.sorted { lhs, rhs in
            let verticalTolerance = max(lhs.boundingBox.height, rhs.boundingBox.height) * 0.5
            if abs(lhs.boundingBox.y - rhs.boundingBox.y) > verticalTolerance {
                return lhs.boundingBox.y > rhs.boundingBox.y
            }
            return lhs.boundingBox.x < rhs.boundingBox.x
        }
    }

    /// Joins reading-order blocks into lines, preserving visual rows where possible.
    static func assembleReadingOrderText(from blocks: [OCRTextBlock]) -> String {
        guard !blocks.isEmpty else { return "" }

        var lines: [[OCRTextBlock]] = []
        for block in blocks {
            if var lastLine = lines.last, let anchor = lastLine.first {
                let tolerance = max(anchor.boundingBox.height, block.boundingBox.height) * 0.55
                if abs(anchor.boundingBox.y - block.boundingBox.y) <= tolerance {
                    lastLine.append(block)
                    lines[lines.count - 1] = lastLine.sorted { $0.boundingBox.x < $1.boundingBox.x }
                    continue
                }
            }
            lines.append([block])
        }

        return lines
            .map { line in line.map(\.text).joined(separator: "  ") }
            .joined(separator: "\n")
    }
}
