import CoreGraphics
import Foundation
import PDFKit
import UIKit
import Vision

/// End-to-end coordinator combining Apple Vision OCR, Apple PDFKit rendering,
/// and the TensorFlow-trained MobileViT `.mlmodel` via `VNCoreMLRequest`.
@MainActor
final class DocumentAnalysisPipeline: ObservableObject {
    @Published var isProcessing: Bool = false
    @Published var progressMessage: String = ""
    @Published var errorMessage: String?
    @Published var currentResult: DocumentAnalysisResult?
    @Published var previewImages: [UIImage] = []

    private let ocrService = VisionOCRService()
    private let pdfRenderer = PDFRendererService()
    private let dataExtractor = StructuredDataExtractor()
    private var mobileViTService: MobileViTClassifierService?

    init() {
        do {
            self.mobileViTService = try MobileViTClassifierService()
        } catch {
            self.errorMessage = "Model load warning: \(error.localizedDescription)"
        }
    }

    /// Analyze a single UIImage using Apple Vision OCR + MobileViT `.mlmodel`.
    func analyzeImage(_ image: UIImage, sourceName: String = "Captured Image") async {
        guard let cgImage = image.cgImage else {
            errorMessage = "Could not extract CGImage from selected photo."
            return
        }

        isProcessing = true
        errorMessage = nil
        progressMessage = "Running Apple Vision OCR & MobileViT..."
        previewImages = [image]

        do {
            let classifier = try ensureClassifier()
            let orientation = CGImagePropertyOrientation(image.imageOrientation)
            let ocrService = self.ocrService
            let extractor = self.dataExtractor

            let pageResult = try await Task.detached(priority: .userInitiated) {
                try Self.analyzeSinglePage(
                    cgImage: cgImage,
                    orientation: orientation,
                    pageIndex: 0,
                    pdfEmbeddedText: nil,
                    ocrService: ocrService,
                    classifier: classifier,
                    extractor: extractor
                )
            }.value

            currentResult = DocumentAnalysisResult(
                sourceName: sourceName,
                sourceType: .image,
                pages: [pageResult]
            )
            progressMessage = ""
        } catch {
            errorMessage = error.localizedDescription
        }

        isProcessing = false
    }

    /// Render a PDF with Apple PDFKit and analyze every page with Vision OCR + MobileViT.
    func analyzePDF(at url: URL) async {
        isProcessing = true
        errorMessage = nil
        progressMessage = "Rendering PDF pages with PDFKit..."

        do {
            let classifier = try ensureClassifier()
            let renderer = self.pdfRenderer
            let ocrService = self.ocrService
            let extractor = self.dataExtractor

            let renderedPages = try await Task.detached(priority: .userInitiated) {
                try renderer.renderPages(from: url)
            }.value

            previewImages = renderedPages.map(\.image)
            var pageResults: [PageAnalysisResult] = []
            pageResults.reserveCapacity(renderedPages.count)

            for (idx, rendered) in renderedPages.enumerated() {
                progressMessage = "Analyzing PDF page \(idx + 1) of \(renderedPages.count)..."
                let result = try await Task.detached(priority: .userInitiated) {
                    try Self.analyzeSinglePage(
                        cgImage: rendered.cgImage,
                        orientation: .up,
                        pageIndex: rendered.pageIndex,
                        pdfEmbeddedText: rendered.embeddedText,
                        ocrService: ocrService,
                        classifier: classifier,
                        extractor: extractor
                    )
                }.value
                pageResults.append(result)
            }

            currentResult = DocumentAnalysisResult(
                sourceName: url.lastPathComponent,
                sourceType: .pdf,
                pages: pageResults
            )
            progressMessage = ""
        } catch {
            errorMessage = error.localizedDescription
        }

        isProcessing = false
    }

    /// Analyze an in-memory `PDFDocument` (used by built-in PDF sample test and unit tests).
    func analyzePDFDocument(_ document: PDFDocument, sourceName: String = "Sample Document.pdf") async {
        isProcessing = true
        errorMessage = nil
        progressMessage = "Rendering sample PDF with PDFKit..."

        do {
            let classifier = try ensureClassifier()
            let renderedPages = try pdfRenderer.renderPages(from: document)
            previewImages = renderedPages.map(\.image)

            var pageResults: [PageAnalysisResult] = []
            let ocrService = self.ocrService
            let extractor = self.dataExtractor

            for (idx, rendered) in renderedPages.enumerated() {
                progressMessage = "Analyzing page \(idx + 1) of \(renderedPages.count)..."
                let result = try await Task.detached(priority: .userInitiated) {
                    try Self.analyzeSinglePage(
                        cgImage: rendered.cgImage,
                        orientation: .up,
                        pageIndex: rendered.pageIndex,
                        pdfEmbeddedText: rendered.embeddedText,
                        ocrService: ocrService,
                        classifier: classifier,
                        extractor: extractor
                    )
                }.value
                pageResults.append(result)
            }

            currentResult = DocumentAnalysisResult(
                sourceName: sourceName,
                sourceType: .pdf,
                pages: pageResults
            )
            progressMessage = ""
        } catch {
            errorMessage = error.localizedDescription
        }

        isProcessing = false
    }

    /// Runs Apple Vision OCR, Document Segmentation, and MobileViT Core ML in a single Vision pipeline pass.
    nonisolated static func analyzeSinglePage(
        cgImage: CGImage,
        orientation: CGImagePropertyOrientation,
        pageIndex: Int,
        pdfEmbeddedText: String?,
        ocrService: VisionOCRService,
        classifier: MobileViTClassifierService,
        extractor: StructuredDataExtractor
    ) throws -> PageAnalysisResult {
        let startTime = CFAbsoluteTimeGetCurrent()

        var ocrBlocks: [OCRTextBlock] = []
        var docBoundaryDetected = false
        var mobileViTResult: Result<MobileViTPrediction, Error>?

        let textRequest = ocrService.makeTextRecognitionRequest { blocks in
            ocrBlocks = blocks
        }
        let docRequest = ocrService.makeDocumentSegmentationRequest { detected in
            docBoundaryDetected = detected
        }
        let mlRequest = classifier.makeClassificationRequest { result in
            mobileViTResult = result
        }

        // Execute all Apple Vision + Core ML requests on one shared VNImageRequestHandler
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: orientation, options: [:])
        try handler.perform([textRequest, docRequest, mlRequest])

        let prediction: MobileViTPrediction
        if let mlResult = mobileViTResult {
            prediction = try mlResult.get()
        } else {
            throw MobileViTClassifierService.ClassifierError.predictionUnavailable
        }

        let fullText = VisionOCRService.assembleReadingOrderText(from: ocrBlocks)
        let effectiveText = fullText.isEmpty ? (pdfEmbeddedText ?? "") : fullText

        let fused = extractor.fuseClassification(mobileViT: prediction, fullText: effectiveText)
        let structuredFields = extractor.extractFields(
            from: effectiveText,
            ocrBlocks: ocrBlocks,
            predictedCategory: fused.category
        )

        let elapsedMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0

        return PageAnalysisResult(
            pageIndex: pageIndex,
            imageSize: CGSize(width: cgImage.width, height: cgImage.height),
            ocrBlocks: ocrBlocks,
            fullText: effectiveText,
            pdfEmbeddedText: pdfEmbeddedText,
            mobileViTPrediction: prediction,
            fusedCategory: fused.category,
            fusedConfidence: fused.confidence,
            structuredFields: structuredFields,
            documentBoundaryDetected: docBoundaryDetected,
            processingTimeMs: elapsedMs
        )
    }

    private func ensureClassifier() throws -> MobileViTClassifierService {
        if let existing = mobileViTService {
            return existing
        }
        let created = try MobileViTClassifierService()
        mobileViTService = created
        return created
    }
}

// MARK: - Sample Document Builders (for immediate Xcode Simulator testing)

extension DocumentAnalysisPipeline {
    /// Generates a realistic invoice UIImage using native UIKit/CoreGraphics.
    static func makeSampleInvoiceImage() -> UIImage {
        let size = CGSize(width: 900, height: 1160)
        let renderer = UIGraphicsImageRenderer(size: size)
        return renderer.image { ctx in
            let cg = ctx.cgContext
            UIColor.white.setFill()
            cg.fill(CGRect(origin: .zero, size: size))

            // Brand header bar
            UIColor(red: 0.12, green: 0.34, blue: 0.68, alpha: 1.0).setFill()
            cg.fill(CGRect(x: 48, y: 48, width: 340, height: 84))

            let whiteTitle: [NSAttributedString.Key: Any] = [
                .font: UIFont.boldSystemFont(ofSize: 34),
                .foregroundColor: UIColor.white,
            ]
            NSString(string: "ACME STUDIO").draw(at: CGPoint(x: 72, y: 68), withAttributes: whiteTitle)

            let bodyAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 22),
                .foregroundColor: UIColor(white: 0.15, alpha: 1.0),
            ]
            let boldAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.boldSystemFont(ofSize: 24),
                .foregroundColor: UIColor(white: 0.1, alpha: 1.0),
            ]

            NSString(string: "INVOICE").draw(at: CGPoint(x: 620, y: 52), withAttributes: [
                .font: UIFont.boldSystemFont(ofSize: 36),
                .foregroundColor: UIColor(red: 0.12, green: 0.34, blue: 0.68, alpha: 1.0),
            ])
            NSString(string: "Invoice #: INV-2026-8412").draw(at: CGPoint(x: 540, y: 102), withAttributes: bodyAttrs)
            NSString(string: "Date: December 7, 2026").draw(at: CGPoint(x: 540, y: 132), withAttributes: bodyAttrs)
            NSString(string: "Due Date: January 6, 2027").draw(at: CGPoint(x: 540, y: 162), withAttributes: bodyAttrs)

            NSString(string: "Bill To: Northwind Labs Inc.").draw(at: CGPoint(x: 48, y: 196), withAttributes: boldAttrs)
            NSString(string: "Email: billing@northwindlabs.example").draw(at: CGPoint(x: 48, y: 230), withAttributes: bodyAttrs)
            NSString(string: "Phone: (415) 555-0194").draw(at: CGPoint(x: 48, y: 262), withAttributes: bodyAttrs)

            // Table header
            UIColor(red: 0.12, green: 0.34, blue: 0.68, alpha: 1.0).setFill()
            cg.fill(CGRect(x: 48, y: 340, width: 804, height: 52))
            let headerAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.boldSystemFont(ofSize: 22),
                .foregroundColor: UIColor.white,
            ]
            NSString(string: "Description").draw(at: CGPoint(x: 66, y: 353), withAttributes: headerAttrs)
            NSString(string: "Qty").draw(at: CGPoint(x: 540, y: 353), withAttributes: headerAttrs)
            NSString(string: "Amount").draw(at: CGPoint(x: 700, y: 353), withAttributes: headerAttrs)

            let rows = [
                ("Core ML Model Architecture & Training", "1", "$1,850.00"),
                ("Apple Vision OCR Integration", "1", "$1,200.00"),
                ("PDFKit Multi-Page Rendering Pipeline", "1", "$750.00"),
                ("On-Device Neural Engine Optimization", "1", "$400.00"),
            ]

            var y: CGFloat = 412
            for (idx, row) in rows.enumerated() {
                if idx % 2 == 1 {
                    UIColor(red: 0.94, green: 0.96, blue: 0.99, alpha: 1.0).setFill()
                    cg.fill(CGRect(x: 48, y: y - 10, width: 804, height: 54))
                }
                NSString(string: row.0).draw(at: CGPoint(x: 66, y: y), withAttributes: bodyAttrs)
                NSString(string: row.1).draw(at: CGPoint(x: 550, y: y), withAttributes: bodyAttrs)
                NSString(string: row.2).draw(at: CGPoint(x: 695, y: y), withAttributes: bodyAttrs)
                y += 62
            }

            // Totals box
            UIColor(red: 0.91, green: 0.94, blue: 0.99, alpha: 1.0).setFill()
            cg.fill(CGRect(x: 470, y: 740, width: 382, height: 180))
            NSString(string: "Subtotal: $4,200.00").draw(at: CGPoint(x: 494, y: 762), withAttributes: bodyAttrs)
            NSString(string: "Tax (8%): $336.00").draw(at: CGPoint(x: 494, y: 804), withAttributes: bodyAttrs)
            NSString(string: "Total: $4,536.00").draw(at: CGPoint(x: 494, y: 856), withAttributes: [
                .font: UIFont.boldSystemFont(ofSize: 28),
                .foregroundColor: UIColor(red: 0.12, green: 0.34, blue: 0.68, alpha: 1.0),
            ])
        }
    }

    /// Generates an in-memory 2-page `PDFDocument` for immediate PDFKit + Vision + MobileViT testing.
    static func makeSamplePDFDocument() -> PDFDocument {
        let pdfData = NSMutableData()
        let pageRect = CGRect(x: 0, y: 0, width: 612, height: 792)
        UIGraphicsBeginPDFContextToData(pdfData, pageRect, [
            kCGPDFContextTitle as String: "Sample VisionMobileViT Multi-Page Document"
        ])

        // Page 1: Invoice image drawn onto PDF page
        UIGraphicsBeginPDFPage()
        makeSampleInvoiceImage().draw(in: pageRect)

        // Page 2: Formal Contract page
        UIGraphicsBeginPDFPage()
        let titleAttrs: [NSAttributedString.Key: Any] = [
            .font: UIFont.boldSystemFont(ofSize: 22),
            .foregroundColor: UIColor.black,
        ]
        let bodyAttrs: [NSAttributedString.Key: Any] = [
            .font: UIFont.systemFont(ofSize: 13),
            .foregroundColor: UIColor(white: 0.15, alpha: 1.0),
        ]
        NSString(string: "SERVICE AGREEMENT").draw(at: CGPoint(x: 190, y: 56), withAttributes: titleAttrs)
        let clauses = """
        Contract Ref: AGR-2026-109
        Effective Date: December 7, 2026

        1. Scope of Services
        This Agreement is hereby entered into between Acme Studio and Northwind Labs Inc.
        All deliverables include on-device Apple Vision OCR and Core ML MobileViT models.

        2. Compensation & Payment Terms
        Total contract fee is $4,536.00 payable Net 30 upon delivery of the compiled .mlmodel.
        Contact legal@northwindlabs.example for inquiries.

        3. Governing Law
        This Agreement shall be governed by applicable laws and executed by authorized parties.
        """
        NSString(string: clauses).draw(in: CGRect(x: 56, y: 112, width: 500, height: 420), withAttributes: bodyAttrs)

        let linePath = UIBezierPath()
        linePath.move(to: CGPoint(x: 56, y: 660))
        linePath.addLine(to: CGPoint(x: 256, y: 660))
        linePath.move(to: CGPoint(x: 340, y: 660))
        linePath.addLine(to: CGPoint(x: 540, y: 660))
        UIColor.black.setStroke()
        linePath.lineWidth = 1.5
        linePath.stroke()

        NSString(string: "Authorized Signature (Provider)").draw(at: CGPoint(x: 56, y: 672), withAttributes: bodyAttrs)
        NSString(string: "Authorized Signature (Client)").draw(at: CGPoint(x: 340, y: 672), withAttributes: bodyAttrs)

        UIGraphicsEndPDFContext()
        return PDFDocument(data: pdfData as Data) ?? PDFDocument()
    }
}

private extension CGImagePropertyOrientation {
    init(_ uiOrientation: UIImage.Orientation) {
        switch uiOrientation {
        case .up: self = .up
        case .upMirrored: self = .upMirrored
        case .down: self = .down
        case .downMirrored: self = .downMirrored
        case .left: self = .left
        case .leftMirrored: self = .leftMirrored
        case .right: self = .right
        case .rightMirrored: self = .rightMirrored
        @unknown default: self = .up
        }
    }
}
