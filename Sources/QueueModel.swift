import AppKit
import SwiftUI

@MainActor
final class QueueModel: ObservableObject {
    enum Job: Equatable {
        case importing, estimating, converting, cleanup

        var title: String {
            switch self {
            case .importing: "Чтение исходников"
            case .estimating: "Пробное кодирование"
            case .converting: "Конвертация"
            case .cleanup: "Обработка исходников"
            }
        }
    }

    @Published var showPaths = false
    @Published var isDropTarget = false
    @Published var confirmConversion = false
    @Published var images: [InputImage] = []
    @Published var importIssues: [ImportIssue] = []
    @Published var cleanupIssues: [ImportIssue] = []
    @Published var settings = Settings()
    @Published var destinationPath = ""
    @Published var sourcePaths = ""
    @Published var recursive = false
    @Published var formats: Set<SourceFormat> = []
    @Published var sourceAction: SourceAction = .keep
    @Published var statuses: [FileStamp.Identity: String] = [:]
    @Published var exports: [FileStamp.Identity: Export] = [:]
    @Published var selection: FileStamp.Identity?
    @Published var estimate: SizeEstimate?
    @Published var job: Job?
    @Published var announcedError: String?
    @Published var batchPhase = ""
    @Published var completedItems = 0
    @Published var totalItems = 0
    @Published var cleanupItems: [CleanupItem] = []
    @Published var proposedAction: SourceAction?
    @Published var batchFinished = false
    @Published var cleanupCount: Int?
    private var task: Task<Void, Never>?

    var eligible: [InputImage] {
        formats.isEmpty ? images : images.filter { formats.contains($0.format) }
    }

    var selectedImage: InputImage? { images.first { $0.id == selection } }

    var bytesIn: Int64 { eligible.reduce(0) { $0 + $1.stamp.size } }
    var bytesOut: Int64 { exports.values.reduce(0) { $0 + $1.bytes } }

    var destination: URL? {
        destinationPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : Importer.path(destinationPath)
    }

    func chooseInputs() {
        let panel = NSOpenPanel()
        panel.title = "Добавить файлы или папки"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.resolvesAliases = false
        panel.prompt = "Добавить"
        guard panel.runModal() == .OK else { return }
        add(panel.urls)
    }

    func browseDestination() {
        let panel = NSOpenPanel()
        panel.title = "Выходная папка"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.directoryURL = destination
        panel.prompt = "Выбрать"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        destinationPath = url.path
    }

    func importPaths() {
        let urls = sourcePaths.split(whereSeparator: \.isNewline).map { Importer.path(String($0)) }
        add(urls)
    }

    func add(_ urls: [URL]) {
        guard job == nil, !urls.isEmpty else { return }
        let scanner = Importer(recursive: recursive, destination: destination)
        job = .importing
        invalidateEstimate()
        task = Task.detached { [weak self] in
            do {
                let result = try scanner.scan(urls)
                await self?.applyImport(result)
            } catch is CancellationError {
                await self?.finishJob()
            } catch {
                await self?.fail(error.localizedDescription)
            }
        }
    }

    private func applyImport(_ result: ScanResult) {
        var positions = Dictionary(uniqueKeysWithValues: images.enumerated().map { ($1.id, $0) })
        for image in result.images {
            if let position = positions[image.id] {
                if images[position].stamp != image.stamp {
                    images[position] = image
                    statuses[image.id] = nil
                } else {
                    for reference in image.references where !images[position].references.contains(reference) {
                        images[position].references.append(reference)
                    }
                    images[position].referenceStamps.merge(image.referenceStamps) { _, new in new }
                }
            } else {
                positions[image.id] = images.count
                images.append(image)
            }
        }
        importIssues.append(contentsOf: result.issues)
        finishJob()
    }

    func clear() {
        guard job == nil else { return }
        images = []
        importIssues = []
        cleanupIssues = []
        statuses = [:]
        exports = [:]
        selection = nil
        cleanupItems = []
        cleanupCount = nil
        batchFinished = false
        invalidateEstimate()
    }

    func removeSelected() {
        guard job == nil, let selection else { return }
        images.removeAll { $0.id == selection }
        self.selection = nil
        invalidateEstimate()
    }

    func invalidateEstimate() { estimate = nil }

    func estimateSize() {
        let inputs = eligible
        guard job == nil, !inputs.isEmpty else { return }
        let configuration = settings
        job = .estimating
        task = Task.detached { [weak self] in
            do {
                let forecast = try await Batch.estimate(inputs, settings: configuration)
                await self?.showEstimate(forecast)
            } catch is CancellationError {
                await self?.finishJob()
            } catch {
                await self?.fail(error.localizedDescription)
            }
        }
    }

    private func showEstimate(_ estimate: SizeEstimate) {
        self.estimate = estimate
        finishJob()
    }

    func convert() {
        guard job == nil, let destination else { return }
        let inputs = eligible
        guard !inputs.isEmpty else { return }
        let configuration = settings
        job = .converting
        batchPhase = configuration.automatic && configuration.commonFormat ? "Анализ партии" : ""
        batchFinished = false
        cleanupCount = nil
        completedItems = 0
        totalItems = inputs.count
        cleanupItems = []
        cleanupIssues = []
        exports = [:]
        statuses = Dictionary(uniqueKeysWithValues: inputs.map { ($0.id, "В очереди") })
        task = Task.detached { [weak self] in
            do {
                let results = try await Batch.run(
                    inputs, settings: configuration, destination: destination,
                    progress: { [weak self] id, message in await self?.setStatus(id, message) },
                    finished: { [weak self] item in await self?.record(item) }
                )
                try Task.checkCancellation()
                await self?.showResults(results)
            } catch is CancellationError {
                await self?.conversionCancelled()
            } catch {
                await self?.fail(error.localizedDescription)
            }
        }
    }

    private func setStatus(_ id: FileStamp.Identity, _ message: String) {
        statuses[id] = message
        batchPhase = message.hasPrefix("Анализ · ") ? message : ""
    }

    private func record(_ item: BatchItem) {
        completedItems += 1
        switch item.outcome {
        case .success(let result):
            exports[item.input.id] = result
            statuses[item.input.id] = "\(result.format) · \(byteText(result.bytes))"
        case .failure(let issue):
            statuses[item.input.id] = issue.localizedDescription
        }
    }

    private func showResults(_ results: [Export]) {
        cleanupItems = Batch.cleanupItems(results)
        batchFinished = true
        finishJob()
        if sourceAction != .keep && !cleanupItems.isEmpty { proposedAction = sourceAction }
    }

    private func conversionCancelled() {
        for (id, status) in statuses where exports[id] == nil {
            if ["В очереди", "Кодирование", "Проверка кодеков", "Сохранение"].contains(status)
                || status.hasPrefix("Анализ · ") {
                statuses[id] = "Отменено"
            }
        }
        finishJob()
    }

    func performCleanup(_ action: SourceAction) {
        guard job == nil, action != .keep, !cleanupItems.isEmpty else { return }
        let items = cleanupItems
        proposedAction = nil
        job = .cleanup
        task = Task.detached { [weak self] in
            let issues = Batch.cleanup(items, action: action)
            await self?.cleanupFinished(issues, items: items)
        }
    }

    private func cleanupFinished(_ issues: [ImportIssue], items: [CleanupItem]) {
        cleanupItems = []
        cleanupIssues = issues
        cleanupCount = items.count - issues.count
        finishJob()
    }

    func cancel() { if job != .cleanup { task?.cancel() } }

    private func fail(_ message: String) {
        if job == .converting && exports.isEmpty { statuses = [:] }
        announcedError = message
        finishJob()
    }

    private func finishJob() {
        job = nil
        task = nil
    }
}

func byteText(_ bytes: Int64) -> String {
    ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
}
