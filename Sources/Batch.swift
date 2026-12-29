import Darwin
import Foundation
import ImageIO

struct Export: Sendable {
    let input: InputImage
    let url: URL
    let stamp: FileStamp
    let bytes: Int64
    let format: String
    let scoreNote: String
    let canCleanSource: Bool
}

struct SizeEstimate: Sendable {
    let low: Int64
    let expected: Int64
    let high: Int64
    let sampleCount: Int
    let predictedCount: Int
    let commonFormat: OutputFormat?
}

struct BatchItem: Sendable {
    let input: InputImage
    let outcome: Result<Export, ConversionError>
}

struct CleanupItem: Identifiable, Sendable {
    var id: URL { reference.url }
    let result: Export
    let reference: SourceReference
    let stamp: FileStamp
}

struct AnalysisProgress: Sendable {
    let format: OutputFormat
    let formatNumber: Int
    let formatCount: Int
    let checked: Int
    let inputCount: Int

    var fraction: Double {
        (Double(formatNumber - 1) + Double(checked) / Double(max(1, inputCount))) / Double(max(1, formatCount))
    }
}

enum Batch {
    private struct Candidate: Sendable {
        let url: URL
        let bytes: Int64
        let format: String
        let note: String
        let safeCleanup: Bool
    }

    private struct CommonChoice {
        let format: OutputFormat
        let cost: Double
        let folder: URL
        let candidates: [Candidate]
    }
    static func notices(for settings: Settings, images: [InputImage]) -> [String] {
        guard !settings.automatic else { return [] }
        var notes: [String] = []
        if images.contains(where: \.hdr) { notes.append("HDR будет преобразован в SDR.") }
        if images.contains(where: { $0.depth > settings.format.maximumDepth }) {
            notes.append("Разрядность части файлов снизится до \(settings.format.maximumDepth) бит.")
        }
        if settings.format == .jpeg && images.contains(where: \.hasAlpha) {
            notes.append("В JPEG прозрачные области будут залиты выбранным фоном.")
        }
        return notes
    }

    static func prepareDestination(_ url: URL) throws -> URL {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        let resolved = try Importer.resolve(url)
        guard try FileStamp(resolved).kind == mode_t(S_IFDIR) else {
            throw ConversionError("Назначение должно быть папкой.")
        }
        return resolved
    }

    static func run(
        _ images: [InputImage], settings: Settings, destination: URL,
        progress: @escaping @Sendable (Int, FileStamp.Identity, String) async -> Void,
        analysis: @escaping @Sendable (Int, AnalysisProgress) async -> Void = { _, _ in },
        preferredFormat: OutputFormat? = nil,
        batchStarted: @escaping @Sendable (Int, Int) async -> Void = { _, _ in },
        finished: @escaping @Sendable (Int, BatchItem) async -> Void
    ) async throws -> [Export] {
        let folder = try prepareDestination(destination)
        guard !images.isEmpty else { return [] }
        let count = min(max(1, settings.groupCount), Settings.maximumGroupCount, images.count)
        let baseSize = images.count / count
        let extra = images.count % count
        return try await withThrowingTaskGroup(of: (Int, [Export]).self) { tasks in
            for index in 0..<count {
                let start = index * baseSize + min(index, extra)
                let size = baseSize + (index < extra ? 1 : 0)
                let inputs = Array(images[start..<start + size])
                tasks.addTask {
                    try Task.checkCancellation()
                    let number = index + 1
                    await batchStarted(number, size)
                    do {
                        let exports = try await runGroup(
                            inputs, settings: settings, folder: folder, codecs: ImageCodecs(),
                            parallelAnalysis: count == 1,
                            progress: { await progress(number, $0, $1) },
                            analysis: { await analysis(number, $0) },
                            preferredFormat: preferredFormat,
                            finished: { await finished(number, $0) }
                        )
                        return (index, exports)
                    } catch is CancellationError {
                        throw CancellationError()
                    } catch {
                        guard count > 1 else { throw error }
                        let issue = ConversionError(error.localizedDescription)
                        for input in inputs {
                            try Task.checkCancellation()
                            await finished(number, BatchItem(input: input, outcome: .failure(issue)))
                        }
                        return (index, [])
                    }
                }
            }
            var exports = Array(repeating: [Export](), count: count)
            for try await (index, groupExports) in tasks {
                exports[index] = groupExports
            }
            return exports.flatMap { $0 }
        }
    }

    private static func runGroup(
        _ images: [InputImage], settings: Settings, folder: URL, codecs: ImageCodecs, parallelAnalysis: Bool,
        progress: @Sendable (FileStamp.Identity, String) async -> Void,
        analysis: @Sendable (AnalysisProgress) async -> Void, preferredFormat: OutputFormat?,
        finished: @Sendable (BatchItem) async -> Void
    ) async throws -> [Export] {
        let work = try makeWorkDirectory(in: folder)
        defer { try? FileManager.default.removeItem(at: work) }
        let common: CommonChoice?
        if settings.automatic && settings.commonFormat {
            common = try await chooseCommonFormat(images, settings: settings, work: work,
                                                  preferredFormat: preferredFormat, parallel: parallelAnalysis, report: analysis)
        } else {
            common = nil
        }
        var completed: [Export] = []
        for (index, input) in images.enumerated() {
            try Task.checkCancellation()
            await progress(input.id, common == nil ? (settings.automatic ? "Проверка кодеков" : "Кодирование") : "Сохранение")
            do {
                let result = try autoreleasepool {
                    if let common {
                        return try publish(common.candidates[index], from: input, to: folder)
                    }
                    let candidate = try makeCandidate(input, settings: settings, work: work, codecs: codecs)
                    defer { try? FileManager.default.removeItem(at: candidate.url) }
                    return try publish(candidate, from: input, to: folder)
                }
                completed.append(result)
                await finished(BatchItem(input: input, outcome: .success(result)))
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                await finished(BatchItem(input: input, outcome: .failure(ConversionError(error.localizedDescription))))
            }
        }
        return completed
    }

    private static func makeWorkDirectory(in folder: URL) throws -> URL {
        let work = folder.appendingPathComponent(".ffconvert-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: work, withIntermediateDirectories: false,
                                                attributes: [.posixPermissions: 0o700])
        return work
    }

    private static func manualRecipe(_ settings: Settings) -> Recipe {
        Recipe(format: settings.format, quality: settings.quality,
               lossless: settings.format.alwaysLossless || (settings.lossless && settings.format.supportsLossless))
    }

    private static func automaticRecipes(_ image: DecodedImage, input: InputImage, allowJPEGXL: Bool) -> [Recipe] {
        var recipes = [OutputFormat.png, .jxl, .tiff].map { Recipe(format: $0, quality: 100, lossless: true) }
        if image.depth <= 8 { recipes.append(Recipe(format: .webp, quality: 100, lossless: true)) }
        if image.depth <= 8 && !image.alpha {
            let first: OutputFormat = input.format == .jpeg ? .jpeg : .avif
            let formats = [first] + [OutputFormat.avif, .jxl, .jpeg, .webp, .heic].filter { $0 != first }
            for format in formats {
                recipes.append(Recipe(format: format, quality: 96, lossless: false))
                recipes.append(Recipe(format: format, quality: 100, lossless: false))
            }
        }
        return allowJPEGXL ? recipes : recipes.filter { $0.format != .jxl }
    }

    private static func makeCandidate(
        _ input: InputImage, settings: Settings, work: URL, codecs: ImageCodecs, only: OutputFormat? = nil
    ) throws -> Candidate {
        guard try FileStamp(input.url) == input.stamp else {
            throw ConversionError("Исходный файл изменился после импорта.")
        }
        let decoded = try codecs.decode(input, settings: settings)
        if settings.automatic && decoded.hdr {
            guard only == nil, !settings.convertToSRGB, input.partial == nil else {
                throw ConversionError("Для этого HDR-файла требуется явный выбор выходного формата.")
            }
            if settings.removeLocation && locationPresent(in: input) {
                throw ConversionError("HDR сохранён в исходнике. Для копирования HDR отключите удаление геоданных.")
            }
            let copy = work.appendingPathComponent("hdr-\(UUID().uuidString)").appendingPathExtension(input.url.pathExtension)
            try FileManager.default.copyItem(at: input.url, to: copy)
            return Candidate(url: copy, bytes: input.stamp.size, format: input.format.rawValue,
                             note: "HDR скопирован без перекодирования.", safeCleanup: false)
        }
        let preparedPNG = work.appendingPathComponent("encode.png")
        defer { try? FileManager.default.removeItem(at: preparedPNG) }
        let allowed = settings.automatic ? automaticRecipes(decoded, input: input, allowJPEGXL: settings.allowJPEGXL) : [manualRecipe(settings)]
        let recipes = only.map { format in allowed.filter { $0.format == format } } ?? allowed
        var best: Candidate?
        var failedFormats: Set<OutputFormat> = []
        var lastError: Error?
        for recipe in recipes {
            try Task.checkCancellation()
            if failedFormats.contains(recipe.format) { continue }
            let candidate = work.appendingPathComponent(UUID().uuidString).appendingPathExtension(recipe.format.suffix)
            var keep = false
            defer { if !keep { try? FileManager.default.removeItem(at: candidate) } }
            do {
                try codecs.encode(decoded, recipe: recipe, settings: settings, to: candidate, work: work)
                let bytes = try FileStamp(candidate).size
                if let best, bytes >= best.bytes { continue }
                let swapsAxes = (5...8).contains(decoded.orientation)
                let verification = try codecs.verify(candidate, format: recipe.format,
                                                      width: swapsAxes ? decoded.image.height : decoded.image.width,
                                                      height: swapsAxes ? decoded.image.width : decoded.image.height, work: work)
                let reducedDepth = decoded.depth > recipe.format.maximumDepth
                var isExact = false
                if recipe.lossless {
                    let reference = try codecs.exportSource(decoded, for: recipe, settings: settings)
                    isExact = try codecs.samePixels(reference, verification)
                    guard isExact else {
                        throw ConversionError("Кодек \(recipe.format.rawValue) изменил пиксели в режиме без потерь.")
                    }
                } else if settings.automatic {
                    guard try codecs.passesDetailCheck(decoded.image, verification, work: work) else { continue }
                }
                if settings.automatic {
                    guard !reducedDepth, !decoded.alpha || ImageCodecs.hasAlpha(verification) else { continue }
                }
                var note = recipe.lossless ? "Пиксели проверены после декодирования." :
                    settings.automatic ? "Детали прошли проверку в масштабе 1:1." : "Файл проверен после записи."
                if decoded.hdr { note += " HDR преобразован в SDR." }
                if reducedDepth { note += " Снижена разрядность." }
                if bytes >= input.stamp.size { note += " Уменьшения размера нет." }
                if let best { try FileManager.default.removeItem(at: best.url) }
                best = Candidate(url: candidate, bytes: bytes, format: recipe.format.rawValue, note: note,
                                 safeCleanup: input.partial == nil && !decoded.hdr && !reducedDepth &&
                                 !(decoded.alpha && recipe.format == .jpeg))
                keep = true
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                lastError = error
                failedFormats.insert(recipe.format)
            }
        }
        guard let best else {
            throw lastError ?? ConversionError("Подходящего варианта с заданным качеством нет.")
        }
        return best
    }

    private static func locationPresent(in input: InputImage) -> Bool {
        guard let source = CGImageSourceCreateWithURL(input.url as CFURL, nil) else { return true }
        let props = CGImageSourceCopyPropertiesAtIndex(source, input.index, nil) as? [CFString: Any]
        if props?[kCGImagePropertyGPSDictionary] != nil { return true }
        guard let meta = CGImageSourceCopyMetadataAtIndex(source, input.index, nil),
              let tags = CGImageMetadataCopyTags(meta) as? [CGImageMetadataTag]
        else { return false }
        return tags.contains { tag in
            let name = (CGImageMetadataTagCopyName(tag) as String? ?? "").lowercased()
            return name.contains("gps") || name.contains("location")
        }
    }

    private static func publish(_ candidate: Candidate, from input: InputImage, to destination: URL) throws -> Export {
        try Task.checkCancellation()
        guard try FileStamp(input.url) == input.stamp else {
            throw ConversionError("Исходный файл изменился во время конвертации.")
        }
        let stem = input.url.deletingPathExtension().lastPathComponent
        let target = try moveWithoutReplacing(candidate.url, into: destination, stem: stem, suffix: candidate.url.pathExtension)
        let stamp = try FileStamp(target)
        return Export(input: input, url: target, stamp: stamp, bytes: stamp.size, format: candidate.format,
                      scoreNote: candidate.note, canCleanSource: candidate.safeCleanup)
    }

    static func moveWithoutReplacing(_ url: URL, into folder: URL, stem: String, suffix: String) throws -> URL {
        for number in 1...100_000 {
            let name = number == 1 ? stem : "\(stem) (\(number))"
            var target = folder.appendingPathComponent(name)
            if !suffix.isEmpty { target.appendPathExtension(suffix) }
            let result = renamex_np(url.path, target.path, UInt32(RENAME_EXCL))
            if result == 0 { return target }
            let problem = errno
            if problem != EEXIST { throw ConversionError(String(cString: strerror(problem))) }
        }
        throw ConversionError("Не удалось подобрать свободное имя выходного файла.")
    }

    private static func chooseCommonFormat(
        _ images: [InputImage], settings: Settings, work: URL,
        weights: [FileStamp.Identity: Double] = [:], preferredFormat: OutputFormat? = nil,
        parallel: Bool = true, report: @Sendable (AnalysisProgress) async -> Void = { _ in }
    ) async throws -> CommonChoice {
        guard !images.isEmpty else { throw ConversionError("Нет изображений для анализа.") }
        let hasHighDepth = images.contains { $0.depth > 8 }
        let needsLossless = hasHighDepth || images.contains(where: \.hasAlpha)
        let formats: [OutputFormat] = [.png, .tiff, .jxl, .webp, .avif, .jpeg, .heic].filter { format in
            switch format {
            case .jxl: settings.allowJPEGXL
            case .webp: !hasHighDepth
            case .avif, .jpeg, .heic: !needsLossless
            default: true
            }
        }
        let ordered = preferredFormat.flatMap { preferred in
            formats.contains(preferred) ? [preferred] + formats.filter { $0 != preferred } : nil
        } ?? formats
        let pixelsPerWorker = ProcessInfo.processInfo.physicalMemory >= 16 * 1024 * 1024 * 1024 ? 32_000_000 : 12_000_000
        let width = parallel && images.allSatisfy {
            $0.width > 0 && $0.height > 0 && $0.width <= pixelsPerWorker / $0.height
        } ? min(2, max(1, ProcessInfo.processInfo.activeProcessorCount / 4)) : 1
        let workers = (0..<width).map { _ in ImageCodecs() }
        var winner: CommonChoice?
        var lastError: String?
        for (index, format) in ordered.enumerated() {
            try Task.checkCancellation()
            let stage = try makeWorkDirectory(in: work)
            var keepStage = false
            defer { if !keepStage { try? FileManager.default.removeItem(at: stage) } }
            var candidates: [Candidate] = []
            var cost = 0.0
            var checked = 0
            await report(AnalysisProgress(format: format, formatNumber: index + 1, formatCount: ordered.count,
                                          checked: checked, inputCount: images.count))
            for start in stride(from: 0, to: images.count, by: width) {
                try Task.checkCancellation()
                let end = min(start + width, images.count)
                let results = try await withThrowingTaskGroup(of: (Int, Result<Candidate, ConversionError>).self) { group in
                    for position in start..<end {
                        let input = images[position]
                        let codecs = workers[position - start]
                        group.addTask {
                            let scratch = try makeWorkDirectory(in: stage)
                            defer { try? FileManager.default.removeItem(at: scratch) }
                            do {
                                let candidate = try autoreleasepool {
                                    try makeCandidate(input, settings: settings, work: scratch, codecs: codecs, only: format)
                                }
                                let saved = stage.appendingPathComponent(candidate.url.lastPathComponent)
                                try FileManager.default.moveItem(at: candidate.url, to: saved)
                                return (position, .success(Candidate(url: saved, bytes: candidate.bytes,
                                                                    format: candidate.format, note: candidate.note,
                                                                    safeCleanup: candidate.safeCleanup)))
                            } catch is CancellationError {
                                throw CancellationError()
                            } catch {
                                return (position, .failure(ConversionError("\(input.url.lastPathComponent): \(error.localizedDescription)")))
                            }
                        }
                    }
                    var entries: [(Int, Result<Candidate, ConversionError>)] = []
                    for try await entry in group { entries.append(entry) }
                    return entries.sorted { $0.0 < $1.0 }
                }
                var failed = false
                for (position, result) in results {
                    switch result {
                    case .success(let candidate):
                        candidates.append(candidate)
                        cost += Double(candidate.bytes) * (weights[images[position].id] ?? 1)
                    case .failure(let error):
                        lastError = error.localizedDescription
                        failed = true
                    }
                }
                checked = end
                await report(AnalysisProgress(format: format, formatNumber: index + 1, formatCount: ordered.count,
                                              checked: checked, inputCount: images.count))
                if failed || winner.map({ cost > $0.cost }) == true { break }
            }
            guard candidates.count == images.count else { continue }
            if let winner {
                let winsTie = formats.firstIndex(of: format)! < formats.firstIndex(of: winner.format)!
                guard cost < winner.cost || (cost == winner.cost && winsTie) else { continue }
                try FileManager.default.removeItem(at: winner.folder)
            }
            winner = CommonChoice(format: format, cost: cost, folder: stage, candidates: candidates)
            keepStage = true
        }
        if let winner { return winner }
        let detail = lastError.map { "\n\($0)" } ?? ""
        throw ConversionError("Для всей партии не найден единый формат с заданным качеством. Выберите подбор для каждого снимка или измените состав очереди.\(detail)")
    }

    static func estimate(_ images: [InputImage], settings: Settings) async throws -> SizeEstimate {
        let folder = try makeWorkDirectory(in: FileManager.default.temporaryDirectory)
        defer { try? FileManager.default.removeItem(at: folder) }
        let codecs = ImageCodecs()
        let groups = Dictionary(grouping: images) { image in
            let sizeBand = image.stamp.size < 2_000_000 ? "S" : image.stamp.size < 20_000_000 ? "M" : "L"
            return "\(image.format.rawValue)|\(image.depth)|\(sizeBand)|\(image.hdr)|\(image.hasAlpha)"
        }
        let samples = groups.keys.sorted().compactMap { key -> (images: [InputImage], picks: [InputImage])? in
            guard let group = groups[key], !group.isEmpty else { return nil }
            let ordered = group.sorted { $0.stamp.size < $1.stamp.size }
            let indices = Set([0, ordered.count / 2, ordered.count - 1]).sorted()
            return (ordered, indices.map { ordered[$0] })
        }
        let common: CommonChoice?
        if settings.automatic && settings.commonFormat {
            var weights: [FileStamp.Identity: Double] = [:]
            for group in samples {
                let inputBytes = group.images.reduce(Int64(0)) { $0 + $1.stamp.size }
                let sampleBytes = group.picks.reduce(Int64(0)) { $0 + $1.stamp.size }
                for sample in group.picks { weights[sample.id] = Double(inputBytes) / Double(max(1, sampleBytes)) }
            }
            common = try await chooseCommonFormat(samples.flatMap(\.picks), settings: settings, work: folder, weights: weights)
        } else {
            common = nil
        }
        let commonSizes = common.map {
            Dictionary(uniqueKeysWithValues: zip(samples.flatMap(\.picks).map(\.id), $0.candidates.map(\.bytes)))
        }
        var low = 0.0
        var expected = 0.0
        var high = 0.0
        var sampleCount = 0
        var predictedCount = 0
        for group in samples {
            try Task.checkCancellation()
            var ratios: [Double] = []
            var sumSamples: Int64 = 0
            var sumResults: Int64 = 0
            for image in group.picks {
                try Task.checkCancellation()
                do {
                    let bytes: Int64
                    if let commonSize = commonSizes?[image.id] {
                        bytes = commonSize
                    } else {
                        let candidate = try autoreleasepool {
                            try makeCandidate(image, settings: settings, work: folder, codecs: codecs)
                        }
                        try FileManager.default.removeItem(at: candidate.url)
                        bytes = candidate.bytes
                    }
                    ratios.append(Double(bytes) / Double(max(1, image.stamp.size)))
                    sumSamples += image.stamp.size
                    sumResults += bytes
                    sampleCount += 1
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    continue
                }
            }
            guard let min = ratios.min(), let max = ratios.max() else { continue }
            let inputBytes = Double(group.images.reduce(Int64(0)) { $0 + $1.stamp.size })
            low += inputBytes * min
            high += inputBytes * max
            expected += inputBytes * Double(sumResults) / Double(Swift.max(1, sumSamples))
            predictedCount += group.images.count
        }
        guard sampleCount > 0 else { throw ConversionError("Не удалось закодировать ни одного пробного файла.") }
        return SizeEstimate(low: Int64(low), expected: Int64(expected.rounded()), high: Int64(high),
                            sampleCount: sampleCount, predictedCount: predictedCount, commonFormat: common?.format)
    }

    static func cleanupItems(_ exports: [Export]) -> [CleanupItem] {
        var seen: Set<URL> = []
        return exports.flatMap { result -> [CleanupItem] in
            guard result.canCleanSource else { return [] }
            return result.input.references.compactMap { reference in
                guard reference.cleanupAllowed, seen.insert(reference.url).inserted,
                      let stamp = result.input.referenceStamps[reference.url]
                else { return nil }
                return CleanupItem(result: result, reference: reference, stamp: stamp)
            }
        }.sorted { first, second in
            // Process links before moving any directly imported target.
            if first.reference.isLink != second.reference.isLink { return first.reference.isLink }
            return first.reference.url.path < second.reference.url.path
        }
    }

    static func cleanup(_ items: [CleanupItem], action: SourceAction) -> [ImportIssue] {
        guard action != .keep else { return [] }
        return items.compactMap { item in
            let url = item.reference.url
            do {
                guard try FileStamp(item.result.url) == item.result.stamp,
                      try FileStamp(url) == item.stamp,
                      try Importer.resolve(url) == item.result.input.url,
                      try FileStamp(item.result.input.url) == item.result.input.stamp
                else { throw ConversionError("Путь, исходный файл или результат изменился.") }
                switch action {
                case .keep: break
                case .rename:
                    let stem = url.deletingPathExtension().lastPathComponent
                    _ = try moveWithoutReplacing(url, into: url.deletingLastPathComponent(),
                                                 stem: stem + " — обработано", suffix: url.pathExtension)
                case .trash:
                    try FileManager.default.trashItem(at: url, resultingItemURL: nil)
                }
                return nil
            } catch {
                return ImportIssue(url: url, message: error.localizedDescription)
            }
        }
    }
}
