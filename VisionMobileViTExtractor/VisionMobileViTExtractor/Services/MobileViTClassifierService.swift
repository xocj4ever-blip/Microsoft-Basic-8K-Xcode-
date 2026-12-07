import CoreGraphics
import CoreML
import Foundation
import Vision

/// Wraps the TensorFlow-trained MobileViT `.mlmodel` using Apple's Core ML and Vision frameworks.
final class MobileViTClassifierService {
    enum ClassifierError: LocalizedError {
        case modelNotFound(String)
        case predictionUnavailable

        var errorDescription: String? {
            switch self {
            case .modelNotFound(let name):
                return "Could not locate \(name).mlmodelc or \(name).mlmodel in the app bundle."
            case .predictionUnavailable:
                return "MobileViT Core ML model did not return classification observations."
            }
        }
    }

    static let modelResourceName = "MobileViTDocumentClassifier"

    private let vnModel: VNCoreMLModel

    init(bundle: Bundle = .main, computeUnits: MLComputeUnits = .all) throws {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits

        let mlModel: MLModel
        if let compiledURL = bundle.url(forResource: Self.modelResourceName, withExtension: "mlmodelc") {
            mlModel = try MLModel(contentsOf: compiledURL, configuration: config)
        } else if let sourceURL = bundle.url(forResource: Self.modelResourceName, withExtension: "mlmodel") {
            let compiledURL = try MLModel.compileModel(at: sourceURL)
            mlModel = try MLModel(contentsOf: compiledURL, configuration: config)
        } else {
            throw ClassifierError.modelNotFound(Self.modelResourceName)
        }

        self.vnModel = try VNCoreMLModel(for: mlModel)
    }

    /// Creates a `VNCoreMLRequest` so MobileViT runs inside the same Apple Vision request handler as OCR.
    func makeClassificationRequest(
        completion: @escaping (Result<MobileViTPrediction, Error>) -> Void
    ) -> VNCoreMLRequest {
        let request = VNCoreMLRequest(model: vnModel) { request, error in
            if let error = error {
                completion(.failure(error))
                return
            }
            guard let observations = request.results as? [VNClassificationObservation],
                  !observations.isEmpty else {
                completion(.failure(ClassifierError.predictionUnavailable))
                return
            }

            let sorted = observations.sorted { $0.confidence > $1.confidence }
            let top = sorted[0]
            var probs: [String: Float] = [:]
            for obs in sorted {
                probs[obs.identifier] = obs.confidence
            }

            let prediction = MobileViTPrediction(
                topCategory: DocumentCategory(label: top.identifier),
                rawLabel: top.identifier,
                confidence: top.confidence,
                probabilities: probs
            )
            completion(.success(prediction))
        }
        // Matches TensorFlow training resize (256x256 RGB)
        request.imageCropAndScaleOption = .scaleFill
        return request
    }

    /// Standalone MobileViT classification helper.
    func classify(
        cgImage: CGImage,
        orientation: CGImagePropertyOrientation = .up
    ) throws -> MobileViTPrediction {
        var result: Result<MobileViTPrediction, Error> = .failure(ClassifierError.predictionUnavailable)
        let request = makeClassificationRequest { output in
            result = output
        }
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: orientation, options: [:])
        try handler.perform([request])
        return try result.get()
    }
}
