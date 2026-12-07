import Foundation

/// Combines Apple Vision OCR text/bounding boxes, Apple Foundation `NSDataDetector`,
/// and TensorFlow MobileViT visual classification to extract structured data and
/// compute fused document classification confidence.
struct StructuredDataExtractor {
    private static let categoryKeywords: [DocumentCategory: [String]] = [
        .invoice: ["invoice", "bill to", "due date", "subtotal", "invoice #", "amount due", "net 30", "tax"],
        .receipt: ["receipt", "cashier", "change due", "thank you", "visa", "mastercard", "subtotal", "total"],
        .contract: ["agreement", "hereby", "party", "witnesseth", "governing law", "signature", "effective date", "terms"],
        .form: ["applicant", "full name", "checkbox", "signature", "date of birth", "please print", "application"],
        .idDocument: ["passport", "driver license", "date of birth", "expires", "nationality", "sex", "id no", "dob"],
        .report: ["executive summary", "quarterly", "annual report", "findings", "overview", "metrics", "figure"],
    ]

    /// Fuses MobileViT visual probabilities (75% weight) with OCR lexical signals (25% weight).
    func fuseClassification(
        mobileViT: MobileViTPrediction,
        fullText: String
    ) -> (category: DocumentCategory, confidence: Float) {
        let lowered = fullText.lowercased()
        let categories: [DocumentCategory] = [.invoice, .receipt, .contract, .form, .idDocument, .report]

        // Compute normalized lexical cue score per document category
        var lexicalScores: [DocumentCategory: Float] = [:]
        var lexicalTotal: Float = 0.0
        for cat in categories {
            let keywords = Self.categoryKeywords[cat] ?? []
            let hits = keywords.reduce(0) { count, kw in
                count + (lowered.contains(kw) ? 1 : 0)
            }
            let score = Float(hits)
            lexicalScores[cat] = score
            lexicalTotal += score
        }

        // If OCR yielded no lexical cues, rely purely on MobileViT visual prediction
        guard lexicalTotal > 0 else {
            return (mobileViT.topCategory, mobileViT.confidence)
        }

        let visualWeight: Float = 0.75
        let ocrWeight: Float = 0.25

        var bestCategory: DocumentCategory = mobileViT.topCategory
        var bestScore: Float = -1.0

        for cat in categories {
            let visualProb = mobileViT.probabilities[cat.rawValue] ?? 0.0
            let lexicalProb = (lexicalScores[cat] ?? 0.0) / lexicalTotal
            let combined = visualWeight * visualProb + ocrWeight * lexicalProb
            if combined > bestScore {
                bestScore = combined
                bestCategory = cat
            }
        }

        return (bestCategory, min(1.0, max(0.0, bestScore)))
    }

    /// Extracts structured data entities and category-guided fields from Vision OCR output.
    func extractFields(
        from fullText: String,
        ocrBlocks: [OCRTextBlock],
        predictedCategory: DocumentCategory
    ) -> [StructuredField] {
        var fields: [StructuredField] = []
        var seenSignatures = Set<String>()

        func appendUnique(_ field: StructuredField) {
            let sig = "\(field.category.rawValue)|\(field.key.lowercased())|\(field.value.lowercased())"
            if seenSignatures.insert(sig).inserted {
                fields.append(field)
            }
        }

        // 1. Apple Foundation NSDataDetector (dates, links/emails, phone numbers, postal addresses)
        let detectorTypes: NSTextCheckingResult.CheckingType = [
            .date, .link, .phoneNumber, .address
        ]
        if let detector = try? NSDataDetector(types: detectorTypes.rawValue) {
            let nsRange = NSRange(fullText.startIndex..., in: fullText)
            let matches = detector.matches(in: fullText, options: [], range: nsRange)
            for match in matches {
                guard let swiftRange = Range(match.range, in: fullText) else { continue }
                let rawValue = String(fullText[swiftRange]).trimmingCharacters(in: .whitespacesAndNewlines)
                guard !rawValue.isEmpty else { continue }

                switch match.resultType {
                case .date:
                    appendUnique(StructuredField(key: "Date", value: rawValue, category: .date, confidence: 0.92))
                case .phoneNumber:
                    appendUnique(StructuredField(key: "Phone", value: rawValue, category: .phone, confidence: 0.92))
                case .address:
                    appendUnique(StructuredField(key: "Address", value: rawValue, category: .address, confidence: 0.88))
                case .link:
                    if let url = match.url, url.scheme?.lowercased() == "mailto" {
                        let email = rawValue.replacingOccurrences(of: "mailto:", with: "")
                        appendUnique(StructuredField(key: "Email", value: email, category: .email, confidence: 0.95))
                    } else {
                        appendUnique(StructuredField(key: "URL", value: rawValue, category: .url, confidence: 0.93))
                    }
                default:
                    break
                }
            }
        }

        // 2. Monetary amounts & totals
        let currencyPattern = #"(?:USD|EUR|GBP|CAD|AUD)?\s*[\$€£]\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?"#
        if let regex = try? NSRegularExpression(pattern: currencyPattern, options: [.caseInsensitive]) {
            for line in fullText.components(separatedBy: .newlines) {
                let nsRange = NSRange(line.startIndex..., in: line)
                let matches = regex.matches(in: line, options: [], range: nsRange)
                for match in matches {
                    guard let range = Range(match.range, in: line) else { continue }
                    let amount = String(line[range]).trimmingCharacters(in: .whitespacesAndNewlines)
                    let loweredLine = line.lowercased()
                    let label: String
                    if loweredLine.contains("total") && !loweredLine.contains("subtotal") {
                        label = "Total Amount"
                    } else if loweredLine.contains("subtotal") {
                        label = "Subtotal"
                    } else if loweredLine.contains("tax") || loweredLine.contains("vat") {
                        label = "Tax"
                    } else if loweredLine.contains("balance") || loweredLine.contains("amount due") {
                        label = "Amount Due"
                    } else {
                        label = "Amount"
                    }
                    appendUnique(StructuredField(key: label, value: amount, category: .currency, confidence: 0.90))
                }
            }
        }

        // 3. Explicit "Key: Value" pairs from OCR lines
        let kvPattern = #"^([A-Za-z][A-Za-z0-9\s#/\-]{1,28}):\s+(.{1,80})$"#
        if let kvRegex = try? NSRegularExpression(pattern: kvPattern, options: []) {
            for block in ocrBlocks {
                let text = block.text
                let nsRange = NSRange(text.startIndex..., in: text)
                if let match = kvRegex.firstMatch(in: text, options: [], range: nsRange),
                   let keyRange = Range(match.range(at: 1), in: text),
                   let valRange = Range(match.range(at: 2), in: text) {
                    let key = String(text[keyRange]).trimmingCharacters(in: .whitespacesAndNewlines)
                    let val = String(text[valRange]).trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !key.isEmpty, !val.isEmpty else { continue }
                    appendUnique(
                        StructuredField(
                            key: key,
                            value: val,
                            category: .keyValue,
                            confidence: block.confidence
                        )
                    )
                }
            }
        }

        // 4. Category-guided identifier extraction informed by MobileViT prediction
        extractCategorySpecificIdentifiers(
            fullText: fullText,
            category: predictedCategory,
            appendUnique: appendUnique
        )

        return fields
    }

    private func extractCategorySpecificIdentifiers(
        fullText: String,
        category: DocumentCategory,
        appendUnique: (StructuredField) -> Void
    ) {
        let patterns: [(label: String, regex: String)]
        switch category {
        case .invoice, .receipt:
            patterns = [
                ("Invoice / Order Number", #"(?:invoice|inv|order|receipt)\s*(?:#|no\.?|number)?\s*[:\-]?\s*([A-Z0-9\-]{4,20})"#),
                ("PO Number", #"(?:p\.?o\.?|purchase order)\s*(?:#|no\.?)?\s*[:\-]?\s*([A-Z0-9\-]{3,20})"#),
            ]
        case .idDocument:
            patterns = [
                ("Document ID", #"(?:id|license|passport|doc)\s*(?:#|no\.?|number)?\s*[:\-]?\s*([A-Z0-9\-]{5,20})"#),
            ]
        case .contract:
            patterns = [
                ("Reference Number", #"(?:contract|agreement|ref)\s*(?:#|no\.?)?\s*[:\-]?\s*([A-Z0-9\-]{4,20})"#),
            ]
        case .form, .report, .unknown:
            patterns = [
                ("Reference ID", #"(?:ref|form|case|report)\s*(?:#|no\.?|id)?\s*[:\-]?\s*([A-Z0-9\-]{4,20})"#),
            ]
        }

        for (label, pattern) in patterns {
            guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else {
                continue
            }
            let nsRange = NSRange(fullText.startIndex..., in: fullText)
            if let match = regex.firstMatch(in: fullText, options: [], range: nsRange),
               let valRange = Range(match.range(at: 1), in: fullText) {
                let value = String(fullText[valRange]).trimmingCharacters(in: .whitespacesAndNewlines)
                if !value.isEmpty {
                    appendUnique(StructuredField(key: label, value: value, category: .identifier, confidence: 0.88))
                }
            }
        }
    }
}
