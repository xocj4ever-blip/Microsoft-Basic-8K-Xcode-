import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    private enum ResultTab: String, CaseIterable, Identifiable {
        case overview = "Overview"
        case text = "OCR Text"
        case data = "Data"
        case json = "JSON"

        var id: String { rawValue }
    }

    @StateObject private var pipeline = DocumentAnalysisPipeline()
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var showFileImporter = false
    @State private var selectedPageIndex = 0
    @State private var selectedTab: ResultTab = .overview
    @State private var showBoundingBoxes = true

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 18) {
                    inputControlsSection

                    if pipeline.isProcessing {
                        ProgressView(pipeline.progressMessage)
                            .frame(maxWidth: .infinity)
                            .padding()
                            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
                    }

                    if let errorMessage = pipeline.errorMessage {
                        Label(errorMessage, systemImage: "exclamationmark.triangle.fill")
                            .font(.footnote)
                            .foregroundStyle(.red)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding()
                            .background(Color.red.opacity(0.1), in: RoundedRectangle(cornerRadius: 12))
                    }

                    if let result = pipeline.currentResult, !result.pages.isEmpty {
                        let safeIndex = min(selectedPageIndex, result.pages.count - 1)
                        let currentPage = result.pages[safeIndex]

                        if result.pages.count > 1 {
                            pageSelector(totalPages: result.pages.count)
                        }

                        if safeIndex < pipeline.previewImages.count {
                            DocumentPreviewOverlayView(
                                image: pipeline.previewImages[safeIndex],
                                ocrBlocks: currentPage.ocrBlocks,
                                category: currentPage.fusedCategory,
                                confidence: currentPage.fusedConfidence,
                                showBoundingBoxes: $showBoundingBoxes
                            )
                        }

                        Picker("Result View", selection: $selectedTab) {
                            ForEach(ResultTab.allCases) { tab in
                                Text(tab.rawValue).tag(tab)
                            }
                        }
                        .pickerStyle(.segmented)

                        switch selectedTab {
                        case .overview:
                            OverviewTabView(page: currentPage)
                        case .text:
                            ExtractedTextTabView(page: currentPage)
                        case .data:
                            StructuredDataTabView(fields: currentPage.structuredFields)
                        case .json:
                            JSONExportTabView(result: result)
                        }
                    } else if !pipeline.isProcessing {
                        emptyStateView
                    }
                }
                .padding()
            }
            .navigationTitle("Vision + MobileViT")
            .fileImporter(
                isPresented: $showFileImporter,
                allowedContentTypes: [.pdf, .image],
                allowsMultipleSelection: false
            ) { fileResult in
                handleImportedFile(fileResult)
            }
            .onChange(of: selectedPhotoItem) { newItem in
                guard let newItem else { return }
                Task {
                    if let data = try? await newItem.loadTransferable(type: Data.self),
                       let image = UIImage(data: data) {
                        selectedPageIndex = 0
                        await pipeline.analyzeImage(image, sourceName: "Photo Library Image")
                    }
                }
            }
        }
    }

    private var inputControlsSection: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                    Label("Pick Image", systemImage: "photo.on.rectangle")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)

                Button {
                    showFileImporter = true
                } label: {
                    Label("Import PDF / File", systemImage: "doc.badge.plus")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
            }

            HStack(spacing: 10) {
                Button {
                    selectedPageIndex = 0
                    let sampleImage = DocumentAnalysisPipeline.makeSampleInvoiceImage()
                    Task {
                        await pipeline.analyzeImage(sampleImage, sourceName: "Sample Invoice.png")
                    }
                } label: {
                    Label("Sample Invoice", systemImage: "doc.text.magnifyingglass")
                        .font(.caption.bold())
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)

                Button {
                    selectedPageIndex = 0
                    let samplePDF = DocumentAnalysisPipeline.makeSamplePDFDocument()
                    Task {
                        await pipeline.analyzePDFDocument(samplePDF, sourceName: "Sample Multi-Page.pdf")
                    }
                } label: {
                    Label("Sample 2-Page PDF", systemImage: "doc.richtext")
                        .font(.caption.bold())
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
            }
        }
    }

    private func pageSelector(totalPages: Int) -> some View {
        HStack {
            Button {
                selectedPageIndex = max(0, selectedPageIndex - 1)
            } label: {
                Image(systemName: "chevron.left")
            }
            .disabled(selectedPageIndex <= 0)

            Spacer()
            Text("Page \(selectedPageIndex + 1) of \(totalPages)")
                .font(.subheadline.bold())
            Spacer()

            Button {
                selectedPageIndex = min(totalPages - 1, selectedPageIndex + 1)
            } label: {
                Image(systemName: "chevron.right")
            }
            .disabled(selectedPageIndex >= totalPages - 1)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))
    }

    private var emptyStateView: some View {
        VStack(spacing: 12) {
            Image(systemName: "doc.viewfinder.fill")
                .font(.system(size: 52))
                .foregroundStyle(.blue)
            Text("Apple Vision OCR + TensorFlow MobileViT")
                .font(.headline)
            Text("Import an image or multi-page PDF, or tap a built-in sample above to run Apple Vision OCR together with the exported MobileViT .mlmodel classifier.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .padding(.vertical, 36)
        .padding(.horizontal)
        .frame(maxWidth: .infinity)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 16))
    }

    private func handleImportedFile(_ result: Result<[URL], Error>) {
        switch result {
        case .success(let urls):
            guard let url = urls.first else { return }
            selectedPageIndex = 0
            if url.pathExtension.lowercased() == "pdf" {
                Task {
                    await pipeline.analyzePDF(at: url)
                }
            } else {
                let accessed = url.startAccessingSecurityScopedResource()
                defer {
                    if accessed { url.stopAccessingSecurityScopedResource() }
                }
                if let data = try? Data(contentsOf: url), let image = UIImage(data: data) {
                    Task {
                        await pipeline.analyzeImage(image, sourceName: url.lastPathComponent)
                    }
                }
            }
        case .failure(let error):
            pipeline.errorMessage = error.localizedDescription
        }
    }
}
