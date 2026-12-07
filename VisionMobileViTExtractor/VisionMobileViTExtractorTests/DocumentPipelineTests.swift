import XCTest
@testable import VisionMobileViTExtractor

final class DocumentPipelineTests: XCTestCase {
    func testStructuredDataExtractionAndFusion() {
        let extractor = StructuredDataExtractor()
        let sampleText = """
        INVOICE
        Invoice #: INV-2026-8412
        Date: December 7, 2026
        Bill To: Northwind Labs Inc.
        Email: billing@northwindlabs.example
        Phone: (415) 555-0194
        Subtotal: $4,200.00
        Tax: $336.00
        Total: $4,536.00
        """

        let blocks = sampleText
            .components(separatedBy: .newlines)
            .enumerated()
            .map { idx, line in
                OCRTextBlock(
                    text: line,
                    confidence: 0.98,
                    boundingBox: CGRect(x: 0.05, y: 0.9 - Double(idx) * 0.08, width: 0.8, height: 0.05)
                )
            }

        let mobileViT = MobileViTPrediction(
            topCategory: .invoice,
            rawLabel: "invoice",
            confidence: 0.94,
            probabilities: [
                "invoice": 0.94,
                "receipt": 0.03,
                "contract": 0.01,
                "form": 0.01,
                "id_document": 0.005,
                "report": 0.005,
            ]
        )

        let fused = extractor.fuseClassification(mobileViT: mobileViT, fullText: sampleText)
        XCTAssertEqual(fused.category, .invoice)
        XCTAssertGreaterThan(fused.confidence, 0.7)

        let fields = extractor.extractFields(
            from: sampleText,
            ocrBlocks: blocks,
            predictedCategory: fused.category
        )

        XCTAssertTrue(fields.contains { $0.category == .currency && $0.value.contains("4,536.00") })
        XCTAssertTrue(fields.contains { $0.category == .email && $0.value.contains("billing@northwindlabs.example") })
        XCTAssertTrue(fields.contains { $0.category == .identifier && $0.value == "INV-2026-8412" })
    }

    func testSamplePDFRenderingAndVisionPipeline() throws {
        let pdfDoc = DocumentAnalysisPipeline.makeSamplePDFDocument()
        let renderer = PDFRendererService()
        let renderedPages = try renderer.renderPages(from: pdfDoc)
        XCTAssertEqual(renderedPages.count, 2)

        let classifier = try MobileViTClassifierService()
        let ocr = VisionOCRService()
        let extractor = StructuredDataExtractor()

        let page0 = try DocumentAnalysisPipeline.analyzeSinglePage(
            cgImage: renderedPages[0].cgImage,
            orientation: .up,
            pageIndex: 0,
            pdfEmbeddedText: renderedPages[0].embeddedText,
            ocrService: ocr,
            classifier: classifier,
            extractor: extractor
        )

        XCTAssertFalse(page0.fullText.isEmpty)
        XCTAssertFalse(page0.mobileViTPrediction.probabilities.isEmpty)
        XCTAssertGreaterThan(page0.structuredFields.count, 0)
    }
}
