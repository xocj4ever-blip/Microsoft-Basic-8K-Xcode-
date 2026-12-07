import CoreGraphics
import Foundation
import PDFKit
import UIKit

/// Renders PDF documents into high-resolution CGImages using Apple's PDFKit
/// for Apple Vision OCR and Core ML MobileViT inference.
struct PDFRendererService {
    struct RenderedPage {
        let pageIndex: Int
        let image: UIImage
        let cgImage: CGImage
        let embeddedText: String?
    }

    enum PDFError: LocalizedError {
        case unreadableDocument
        case emptyDocument
        case pageRenderFailed(Int)

        var errorDescription: String? {
            switch self {
            case .unreadableDocument:
                return "Could not open the selected PDF document."
            case .emptyDocument:
                return "The selected PDF contains no pages."
            case .pageRenderFailed(let index):
                return "Failed to render PDF page \(index + 1) to an image."
            }
        }
    }

    /// Renders all pages (up to `maxPages`) of a PDF at `dpi` resolution (default 200 DPI).
    func renderPages(
        from pdfURL: URL,
        dpi: CGFloat = 200.0,
        maxDimension: CGFloat = 2400.0,
        maxPages: Int = 25
    ) throws -> [RenderedPage] {
        let accessed = pdfURL.startAccessingSecurityScopedResource()
        defer {
            if accessed {
                pdfURL.stopAccessingSecurityScopedResource()
            }
        }

        guard let document = PDFDocument(url: pdfURL) else {
            throw PDFError.unreadableDocument
        }
        return try renderPages(from: document, dpi: dpi, maxDimension: maxDimension, maxPages: maxPages)
    }

    /// Renders pages from an in-memory `PDFDocument`.
    func renderPages(
        from document: PDFDocument,
        dpi: CGFloat = 200.0,
        maxDimension: CGFloat = 2400.0,
        maxPages: Int = 25
    ) throws -> [RenderedPage] {
        let pageCount = min(document.pageCount, maxPages)
        guard pageCount > 0 else {
            throw PDFError.emptyDocument
        }

        var rendered: [RenderedPage] = []
        rendered.reserveCapacity(pageCount)

        for index in 0..<pageCount {
            guard let page = document.page(at: index) else {
                throw PDFError.pageRenderFailed(index)
            }
            let image = try render(page: page, dpi: dpi, maxDimension: maxDimension, pageIndex: index)
            guard let cgImage = image.cgImage else {
                throw PDFError.pageRenderFailed(index)
            }
            let embedded = page.string?.trimmingCharacters(in: .whitespacesAndNewlines)
            rendered.append(
                RenderedPage(
                    pageIndex: index,
                    image: image,
                    cgImage: cgImage,
                    embeddedText: (embedded?.isEmpty == false) ? embedded : nil
                )
            )
        }
        return rendered
    }

    private func render(
        page: PDFPage,
        dpi: CGFloat,
        maxDimension: CGFloat,
        pageIndex: Int
    ) throws -> UIImage {
        let pageBounds = page.bounds(for: .mediaBox)
        let baseScale = dpi / 72.0
        var targetWidth = pageBounds.width * baseScale
        var targetHeight = pageBounds.height * baseScale

        // Cap dimensions to keep memory bounded on mobile devices
        let largestSide = max(targetWidth, targetHeight)
        if largestSide > maxDimension {
            let ratio = maxDimension / largestSide
            targetWidth *= ratio
            targetHeight *= ratio
        }

        let targetSize = CGSize(width: max(1, floor(targetWidth)), height: max(1, floor(targetHeight)))
        let scaleX = targetSize.width / max(1, pageBounds.width)
        let scaleY = targetSize.height / max(1, pageBounds.height)

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true

        let renderer = UIGraphicsImageRenderer(size: targetSize, format: format)
        let uiImage = renderer.image { context in
            let cgContext = context.cgContext
            cgContext.setFillColor(UIColor.white.cgColor)
            cgContext.fill(CGRect(origin: .zero, size: targetSize))

            // Flip CoreGraphics coordinate system for PDF drawing
            cgContext.saveGState()
            cgContext.translateBy(x: 0, y: targetSize.height)
            cgContext.scaleBy(x: scaleX, y: -scaleY)
            cgContext.translateBy(x: -pageBounds.origin.x, y: -pageBounds.origin.y)
            page.draw(with: .mediaBox, to: cgContext)
            cgContext.restoreGState()
        }

        guard uiImage.cgImage != nil else {
            throw PDFError.pageRenderFailed(pageIndex)
        }
        return uiImage
    }
}
