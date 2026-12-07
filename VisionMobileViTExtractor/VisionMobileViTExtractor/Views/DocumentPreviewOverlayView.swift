import SwiftUI

/// Renders the analyzed image or PDF page with toggleable Apple Vision OCR bounding boxes.
struct DocumentPreviewOverlayView: View {
    let image: UIImage
    let ocrBlocks: [OCRTextBlock]
    let category: DocumentCategory
    let confidence: Float
    @Binding var showBoundingBoxes: Bool

    var body: some View {
        VStack(spacing: 8) {
            GeometryReader { geo in
                let fitted = fittedImageRect(imageSize: image.size, containerSize: geo.size)

                ZStack(alignment: .topLeading) {
                    Image(uiImage: image)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(width: geo.size.width, height: geo.size.height)

                    if showBoundingBoxes {
                        ForEach(ocrBlocks) { block in
                            let rect = visionRectToViewRect(block.boundingBox.cgRect, in: fitted)
                            Rectangle()
                                .stroke(category.accentColor.opacity(0.85), lineWidth: 1.5)
                                .background(category.accentColor.opacity(0.12))
                                .frame(width: rect.width, height: rect.height)
                                .position(x: rect.midX, y: rect.midY)
                        }
                    }
                }
            }
            .frame(height: 300)
            .background(Color(.secondarySystemBackground))
            .clipShape(RoundedRectangle(cornerRadius: 12))
            .overlay(alignment: .topTrailing) {
                HStack(spacing: 6) {
                    Image(systemName: category.systemImage)
                    Text("\(category.displayName) \(Int(confidence * 100))%")
                        .font(.caption.bold())
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(.ultraThinMaterial, in: Capsule())
                .padding(10)
            }

            Toggle("Show Apple Vision OCR Bounding Boxes (\(ocrBlocks.count))", isOn: $showBoundingBoxes)
                .font(.subheadline)
                .padding(.horizontal, 4)
        }
    }

    private func fittedImageRect(imageSize: CGSize, containerSize: CGSize) -> CGRect {
        guard imageSize.width > 0, imageSize.height > 0,
              containerSize.width > 0, containerSize.height > 0 else {
            return .zero
        }
        let scale = min(containerSize.width / imageSize.width, containerSize.height / imageSize.height)
        let width = imageSize.width * scale
        let height = imageSize.height * scale
        let originX = (containerSize.width - width) / 2.0
        let originY = (containerSize.height - height) / 2.0
        return CGRect(x: originX, y: originY, width: width, height: height)
    }

    /// Converts Apple Vision normalized coordinates (origin bottom-left) to SwiftUI top-left coordinates.
    private func visionRectToViewRect(_ normalized: CGRect, in imageFrame: CGRect) -> CGRect {
        let x = imageFrame.minX + normalized.origin.x * imageFrame.width
        let y = imageFrame.minY + (1.0 - normalized.origin.y - normalized.height) * imageFrame.height
        let width = normalized.width * imageFrame.width
        let height = normalized.height * imageFrame.height
        return CGRect(x: x, y: y, width: width, height: height)
    }
}
