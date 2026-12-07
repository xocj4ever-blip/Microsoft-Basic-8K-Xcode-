import SwiftUI
import UIKit

/// Overview tab showing TensorFlow MobileViT classification scores,
/// fused Vision + OCR classification, and performance metrics.
struct OverviewTabView: View {
    let page: PageAnalysisResult

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            // Fused Classification Summary Card
            VStack(alignment: .leading, spacing: 10) {
                Label("Combined Vision OCR + MobileViT Result", systemImage: "sparkles.rectangle.stack")
                    .font(.headline)

                HStack(spacing: 12) {
                    Image(systemName: page.fusedCategory.systemImage)
                        .font(.system(size: 32))
                        .foregroundStyle(page.fusedCategory.accentColor)
                        .frame(width: 52, height: 52)
                        .background(page.fusedCategory.accentColor.opacity(0.12), in: RoundedRectangle(cornerRadius: 12))

                    VStack(alignment: .leading, spacing: 4) {
                        Text(page.fusedCategory.displayName)
                            .font(.title3.bold())
                        Text("Fused Confidence: \(Int(page.fusedConfidence * 100))%  •  MobileViT Visual: \(Int(page.mobileViTPrediction.confidence * 100))%")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                }

                Divider()

                HStack {
                    MetricPill(title: "OCR Blocks", value: "\(page.ocrBlocks.count)")
                    MetricPill(title: "Fields", value: "\(page.structuredFields.count)")
                    MetricPill(title: "Doc Bounds", value: page.documentBoundaryDetected ? "Yes" : "No")
                    MetricPill(title: "Latency", value: String(format: "%.0f ms", page.processingTimeMs))
                }
            }
            .padding()
            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))

            // Raw MobileViT Core ML Probabilities
            VStack(alignment: .leading, spacing: 10) {
                Label("MobileViT (.mlmodel) Class Probabilities", systemImage: "cpu")
                    .font(.headline)

                ForEach(page.mobileViTPrediction.sortedProbabilities, id: \.label) { item in
                    let category = DocumentCategory(label: item.label)
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text(category.displayName)
                                .font(.subheadline)
                            Spacer()
                            Text(String(format: "%.1f%%", item.probability * 100))
                                .font(.subheadline.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                        ProgressView(value: Double(item.probability), total: 1.0)
                            .tint(category.accentColor)
                    }
                }
            }
            .padding()
            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
        }
    }
}

private struct MetricPill: View {
    let title: String
    let value: String

    var body: some View {
        VStack(spacing: 2) {
            Text(value)
                .font(.subheadline.bold().monospacedDigit())
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 6)
        .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 8))
    }
}

/// Displays Apple Vision OCR text output and individual text blocks with confidence scores.
struct ExtractedTextTabView: View {
    let page: PageAnalysisResult
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("Apple Vision OCR Text", systemImage: "text.viewfinder")
                    .font(.headline)
                Spacer()
                Button {
                    UIPasteboard.general.string = page.fullText
                    copied = true
                } label: {
                    Label(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc")
                        .font(.caption.bold())
                }
                .buttonStyle(.bordered)
            }

            if page.fullText.isEmpty {
                Text("No text detected on this page.")
                    .foregroundStyle(.secondary)
                    .padding()
            } else {
                Text(page.fullText)
                    .font(.system(.callout, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding()
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
            }

            if !page.ocrBlocks.isEmpty {
                Text("Detected Lines (\(page.ocrBlocks.count))")
                    .font(.subheadline.bold())
                    .padding(.top, 4)

                ForEach(page.ocrBlocks) { block in
                    HStack(alignment: .top) {
                        Text(block.text)
                            .font(.footnote)
                        Spacer()
                        Text("\(Int(block.confidence * 100))%")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 6)
                    .padding(.horizontal, 10)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 8))
                }
            }
        }
    }
}

/// Displays structured entities extracted via NSDataDetector + Vision OCR + MobileViT context.
struct StructuredDataTabView: View {
    let fields: [StructuredField]

    private var groupedFields: [(category: StructuredField.Category, items: [StructuredField])] {
        StructuredField.Category.allCases.compactMap { category in
            let matches = fields.filter { $0.category == category }
            return matches.isEmpty ? nil : (category, matches)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label("Extracted Structured Data", systemImage: "tablecells")
                .font(.headline)

            if fields.isEmpty {
                Text("No structured fields (dates, currency, contacts, or key-value pairs) were detected.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .padding()
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
            } else {
                ForEach(groupedFields, id: \.category) { group in
                    VStack(alignment: .leading, spacing: 8) {
                        Text(group.category.displayName)
                            .font(.subheadline.bold())
                            .foregroundStyle(.secondary)

                        ForEach(group.items) { field in
                            HStack(alignment: .top, spacing: 10) {
                                Text(field.key)
                                    .font(.caption.bold())
                                    .foregroundStyle(.secondary)
                                    .frame(width: 110, alignment: .leading)
                                Text(field.value)
                                    .font(.subheadline)
                                    .textSelection(.enabled)
                                Spacer()
                            }
                            .padding(10)
                            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))
                        }
                    }
                }
            }
        }
    }
}

/// Displays the full combined JSON payload for downstream workflows or sharing.
struct JSONExportTabView: View {
    let result: DocumentAnalysisResult
    @State private var copied = false

    private var jsonText: String {
        result.toPrettyJSON()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Combined JSON Output", systemImage: "curlybraces")
                    .font(.headline)
                Spacer()
                Button {
                    UIPasteboard.general.string = jsonText
                    copied = true
                } label: {
                    Label(copied ? "Copied" : "Copy JSON", systemImage: copied ? "checkmark" : "doc.on.doc")
                        .font(.caption.bold())
                }
                .buttonStyle(.bordered)

                ShareLink(item: jsonText, preview: SharePreview("\(result.sourceName).json")) {
                    Label("Share", systemImage: "square.and.arrow.up")
                        .font(.caption.bold())
                }
                .buttonStyle(.borderedProminent)
            }

            ScrollView(.horizontal, showsIndicators: true) {
                Text(jsonText)
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .padding()
            }
            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
        }
    }
}
