import CoreGraphics
import Foundation
import SwiftUI

/// Visual document classes trained in the TensorFlow MobileViT model.
enum DocumentCategory: String, CaseIterable, Codable, Identifiable {
    case invoice
    case receipt
    case contract
    case form
    case idDocument = "id_document"
    case report
    case unknown

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .invoice: return "Invoice"
        case .receipt: return "Receipt"
        case .contract: return "Contract"
        case .form: return "Form"
        case .idDocument: return "ID Document"
        case .report: return "Report"
        case .unknown: return "Unknown"
        }
    }

    var systemImage: String {
        switch self {
        case .invoice: return "doc.text.fill"
        case .receipt: return "receipt"
        case .contract: return "signature"
        case .form: return "list.bullet.clipboard.fill"
        case .idDocument: return "person.text.rectangle.fill"
        case .report: return "chart.bar.doc.horizontal.fill"
        case .unknown: return "questionmark.square.dashed"
        }
    }

    var accentColor: Color {
        switch self {
        case .invoice: return .blue
        case .receipt: return .green
        case .contract: return .purple
        case .form: return .orange
        case .idDocument: return .teal
        case .report: return .red
        case .unknown: return .gray
        }
    }

    init(label: String) {
        let normalized = label.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self = DocumentCategory(rawValue: normalized) ?? .unknown
    }
}

enum DocumentSourceType: String, Codable {
    case image
    case pdf
}

/// Normalized bounding box compatible with Codable JSON export.
/// Uses Apple Vision's normalized coordinate space (origin at bottom-left, [0, 1]).
struct NormalizedRect: Codable, Equatable {
    let x: Double
    let y: Double
    let width: Double
    let height: Double

    init(_ rect: CGRect) {
        self.x = Double(rect.origin.x)
        self.y = Double(rect.origin.y)
        self.width = Double(rect.size.width)
        self.height = Double(rect.size.height)
    }

    var cgRect: CGRect {
        CGRect(x: x, y: y, width: width, height: height)
    }
}

/// Single text observation recognized by Apple Vision (`VNRecognizeTextRequest`).
struct OCRTextBlock: Identifiable, Codable, Equatable {
    let id: UUID
    let text: String
    let confidence: Float
    let boundingBox: NormalizedRect
    let topCandidates: [String]

    init(
        id: UUID = UUID(),
        text: String,
        confidence: Float,
        boundingBox: CGRect,
        topCandidates: [String] = []
    ) {
        self.id = id
        self.text = text
        self.confidence = confidence
        self.boundingBox = NormalizedRect(boundingBox)
        self.topCandidates = topCandidates
    }
}

/// Structured field extracted from Apple Vision OCR + NSDataDetector + MobileViT context.
struct StructuredField: Identifiable, Codable, Equatable {
    enum Category: String, Codable, CaseIterable {
        case currency
        case date
        case email
        case phone
        case url
        case address
        case identifier
        case keyValue = "key_value"

        var displayName: String {
            switch self {
            case .currency: return "Amounts & Currency"
            case .date: return "Dates"
            case .email: return "Emails"
            case .phone: return "Phone Numbers"
            case .url: return "Links"
            case .address: return "Addresses"
            case .identifier: return "Identifiers"
            case .keyValue: return "Key-Value Fields"
            }
        }
    }

    let id: UUID
    let key: String
    let value: String
    let category: Category
    let confidence: Float

    init(
        id: UUID = UUID(),
        key: String,
        value: String,
        category: Category,
        confidence: Float = 0.9
    ) {
        self.id = id
        self.key = key
        self.value = value
        self.category = category
        self.confidence = confidence
    }
}

/// Output from the TensorFlow-trained MobileViT `.mlmodel` executed via Apple Vision / Core ML.
struct MobileViTPrediction: Codable, Equatable {
    let topCategory: DocumentCategory
    let rawLabel: String
    let confidence: Float
    let probabilities: [String: Float]

    var sortedProbabilities: [(label: String, probability: Float)] {
        probabilities
            .map { (label: $0.key, probability: $0.value) }
            .sorted { $0.probability > $1.probability }
    }
}

/// Combined Vision OCR + MobileViT analysis result for a single image or PDF page.
struct PageAnalysisResult: Identifiable, Codable {
    let id: UUID
    let pageIndex: Int
    let imageWidth: Double
    let imageHeight: Double
    let ocrBlocks: [OCRTextBlock]
    let fullText: String
    let pdfEmbeddedText: String?
    let mobileViTPrediction: MobileViTPrediction
    let fusedCategory: DocumentCategory
    let fusedConfidence: Float
    let structuredFields: [StructuredField]
    let documentBoundaryDetected: Bool
    let processingTimeMs: Double

    init(
        id: UUID = UUID(),
        pageIndex: Int,
        imageSize: CGSize,
        ocrBlocks: [OCRTextBlock],
        fullText: String,
        pdfEmbeddedText: String? = nil,
        mobileViTPrediction: MobileViTPrediction,
        fusedCategory: DocumentCategory,
        fusedConfidence: Float,
        structuredFields: [StructuredField],
        documentBoundaryDetected: Bool,
        processingTimeMs: Double
    ) {
        self.id = id
        self.pageIndex = pageIndex
        self.imageWidth = Double(imageSize.width)
        self.imageHeight = Double(imageSize.height)
        self.ocrBlocks = ocrBlocks
        self.fullText = fullText
        self.pdfEmbeddedText = pdfEmbeddedText
        self.mobileViTPrediction = mobileViTPrediction
        self.fusedCategory = fusedCategory
        self.fusedConfidence = fusedConfidence
        self.structuredFields = structuredFields
        self.documentBoundaryDetected = documentBoundaryDetected
        self.processingTimeMs = processingTimeMs
    }
}

/// Complete multi-page document or single-image analysis output.
struct DocumentAnalysisResult: Identifiable, Codable {
    let id: UUID
    let sourceName: String
    let sourceType: DocumentSourceType
    let analyzedAt: Date
    let pages: [PageAnalysisResult]

    init(
        id: UUID = UUID(),
        sourceName: String,
        sourceType: DocumentSourceType,
        analyzedAt: Date = Date(),
        pages: [PageAnalysisResult]
    ) {
        self.id = id
        self.sourceName = sourceName
        self.sourceType = sourceType
        self.analyzedAt = analyzedAt
        self.pages = pages
    }

    var primaryCategory: DocumentCategory {
        pages.first?.fusedCategory ?? .unknown
    }

    var combinedFullText: String {
        pages
            .enumerated()
            .map { idx, page in
                pages.count > 1 ? "--- Page \(idx + 1) ---\n\(page.fullText)" : page.fullText
            }
            .joined(separator: "\n\n")
    }

    var allStructuredFields: [StructuredField] {
        pages.flatMap(\.structuredFields)
    }

    func toPrettyJSON() -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(self),
              let json = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return json
    }
}
