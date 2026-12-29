import AppKit
import SwiftUI

@main
struct Launch {
    @MainActor
    static func main() async {
        if CommandLine.arguments.contains("--self-test") {
            await SmokeTest.run()
        } else {
            FFConvertApp.main()
        }
    }
}

final class DockIconDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.applicationIconImage = NSImage(named: "DockArtwork")
    }
}

struct FFConvertApp: App {
    @NSApplicationDelegateAdaptor(DockIconDelegate.self) private var dockIconDelegate
    @StateObject private var model = QueueModel()

    var body: some Scene {
        WindowGroup {
            WorkspaceView(model: model)
                .frame(minWidth: 860, minHeight: 640)
                .onOpenURL { model.add([$0]) }
        }
        .defaultSize(width: 1120, height: 760)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(after: .newItem) {
                Button("Добавить исходники…") { model.chooseInputs() }
                    .keyboardShortcut("o")
                    .disabled(model.job != nil)
            }
        }
    }
}

struct WorkspaceView: View {
    @ObservedObject var model: QueueModel

    private var busy: Bool { model.job != nil }
    private let accent = Color(red: 0.24, green: 0.46, blue: 0.91)

    var body: some View {
        VStack(spacing: 10) {
            header
            HSplitView {
                queue
                    .frame(minWidth: 495, idealWidth: 750, maxWidth: .infinity, maxHeight: .infinity)
                inspector
                    .frame(minWidth: 330, idealWidth: 350, maxWidth: 390, maxHeight: .infinity)
            }
            if model.showProgressDetails && model.job == .converting {
                progressDetails
            }
            footer
        }
        .padding(12)
        .tint(accent)
        .background {
            Color(nsColor: .windowBackgroundColor)
                .overlay {
                    RadialGradient(colors: [accent.opacity(0.25), .clear], center: .topLeading,
                                   startRadius: 12, endRadius: 730)
                }
                .overlay {
                    RadialGradient(colors: [Color.teal.opacity(0.20), .clear], center: .bottomTrailing,
                                   startRadius: 10, endRadius: 600)
                }
                .ignoresSafeArea()
        }
        .onChange(of: model.settings) { model.invalidateEstimate() }
        .onChange(of: model.formats) { model.invalidateEstimate() }
        .sheet(isPresented: $model.showPaths) { pathsSheet }
        .sheet(item: $model.proposedAction) { action in cleanupSheet(action) }
        .alert(model.announcedError == nil ? "Проверьте настройки качества" : "FFConvert", isPresented: Binding(
            get: { model.confirmConversion || model.announcedError != nil },
            set: { presented in
                if !presented {
                    model.confirmConversion = false
                    model.announcedError = nil
                }
            }
        )) {
            if model.announcedError == nil {
                Button("Отмена", role: .cancel) {}
                Button("Конвертировать") { model.convert() }
            } else {
                Button("OK", role: .cancel) {}
            }
        } message: {
            Text(model.announcedError ?? Batch.notices(for: model.settings, images: model.eligible).joined(separator: "\n"))
        }
    }

    private var header: some View {
        HStack(spacing: 13) {
            Image(nsImage: NSApp.applicationIconImage)
                .resizable()
                .interpolation(.high)
                .frame(width: 50, height: 50)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text("FFConvert").font(.title2.weight(.semibold))
                Text("Пакетная конвертация изображений").font(.subheadline).foregroundStyle(.secondary)
            }
            Spacer()
            GlassEffectContainer(spacing: 7) {
                HStack(spacing: 10) {
                    Button { model.showPaths = true } label: { Label("Вставить пути", systemImage: "link") }
                        .buttonStyle(.glass)
                    Button { model.chooseInputs() } label: { Label("Добавить…", systemImage: "plus") }
                        .buttonStyle(.glassProminent)
                }
                .disabled(busy)
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 11)
        .glassEffect(.regular, in: RoundedRectangle(cornerRadius: 22))
    }

    private var queue: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Очередь").font(.headline)
                Text("\(model.eligible.count) из \(model.images.count) · \(byteText(model.bytesIn))")
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                Spacer()
                Menu {
                    Button("Все форматы") { model.formats = [] }
                    Divider()
                    ForEach(SourceFormat.allCases, id: \.self) { format in
                        Toggle(format.rawValue, isOn: Binding(
                            get: { model.formats.contains(format) },
                            set: { active in
                                if active { model.formats.insert(format) } else { model.formats.remove(format) }
                            }
                        ))
                    }
                } label: { Label("Входные форматы", systemImage: "line.3.horizontal.decrease") }
                .fixedSize()
                .padding(.horizontal, 5)
                .glassEffect(.regular.interactive(), in: Capsule())
                .disabled(busy)
                Button { model.removeSelected() } label: { Image(systemName: "minus.circle") }
                    .buttonStyle(.glass)
                    .help("Убрать выбранный файл из очереди")
                    .disabled(busy || model.selection == nil)
                Button { model.clear() } label: { Image(systemName: "xmark.circle") }
                    .buttonStyle(.glass)
                    .help("Очистить очередь")
                    .disabled(busy || (model.images.isEmpty && model.importIssues.isEmpty))
            }
            .padding(14)
            Divider()
            if model.images.isEmpty && model.importIssues.isEmpty {
                Spacer()
                VStack(spacing: 10) {
                    Image(systemName: "tray.and.arrow.down")
                        .font(.system(size: 34, weight: .light))
                        .foregroundStyle(accent)
                        .frame(width: 68, height: 68)
                        .glassEffect(.regular.tint(accent.opacity(0.20)), in: RoundedRectangle(cornerRadius: 23))
                    Text("Перетащите файлы или папки").font(.title3.weight(.semibold))
                    Text("Поддерживаются файлы из разных папок, символические ссылки и псевдонимы Finder.")
                        .frame(maxWidth: 305).multilineTextAlignment(.center)
                        .font(.callout).foregroundStyle(.secondary)
                    Button("Выбрать исходники…") { model.chooseInputs() }
                        .buttonStyle(.glassProminent)
                        .disabled(busy)
                        .padding(.top, 4)
                }
                Spacer()
            } else {
                List(selection: $model.selection) {
                    ForEach(model.eligible) { image in
                        row(image).tag(image.id)
                    }
                    if !model.importIssues.isEmpty {
                        Section("Проблемы импорта") {
                            ForEach(model.importIssues) { issue in issueRow(issue) }
                        }
                    }
                    if !model.cleanupIssues.isEmpty {
                        Section("Проблемы с исходниками") {
                            ForEach(model.cleanupIssues) { issue in issueRow(issue) }
                        }
                    }
                }
                .listStyle(.inset)
                .scrollContentBackground(.hidden)
            }
            if let image = model.selectedImage {
                Divider()
                details(image)
            }
        }
        .background(model.isDropTarget ? accent.opacity(0.14) : Color(nsColor: .textBackgroundColor).opacity(0.72),
                    in: RoundedRectangle(cornerRadius: 20))
        .overlay { RoundedRectangle(cornerRadius: 20).strokeBorder(accent.opacity(model.isDropTarget ? 0.85 : 0.13)) }
        .clipShape(RoundedRectangle(cornerRadius: 20))
        .dropDestination(for: URL.self) { urls, _ in
            guard !busy else { return false }
            let files = urls.filter(\.isFileURL)
            model.add(files)
            return !files.isEmpty
        } isTargeted: { model.isDropTarget = $0 && !busy }
    }

    private func row(_ image: InputImage) -> some View {
        HStack(spacing: 11) {
            Image(systemName: image.references.contains(where: \.isLink) ? "link" : "photo")
                .font(.system(size: 17))
                .foregroundStyle(accent)
                .frame(width: 30)
            VStack(alignment: .leading, spacing: 3) {
                Text(image.url.lastPathComponent).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                Text("\(image.format.rawValue) · \(image.width) × \(image.height) · \(image.depth) бит · \(byteText(image.stamp.size))")
                    .monospacedDigit().font(.caption).foregroundStyle(.secondary)
                if let partial = image.partial {
                    Label(partial, systemImage: "info.circle").font(.caption).foregroundStyle(.secondary)
                }
            }
            Spacer()
            if let status = model.statuses[image.id] {
                Text(status)
                    .font(.caption)
                    .foregroundStyle(model.exports[image.id] == nil ? Color.secondary : Color.green)
                    .lineLimit(2).multilineTextAlignment(.trailing)
                    .frame(maxWidth: 185, alignment: .trailing)
                    .help(status)
            }
        }
        .padding(.vertical, 5)
        .help(image.references.map { $0.url.path }.joined(separator: "\n") + "\n" + image.url.path)
    }

    private func issueRow(_ issue: ImportIssue) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Label(issue.url.lastPathComponent, systemImage: "exclamationmark.triangle")
                .font(.callout.weight(.medium)).foregroundStyle(.orange)
            Text(issue.message).font(.caption).foregroundStyle(.secondary)
        }
        .help(issue.url.path)
    }

    private func details(_ image: InputImage) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text("Исходник").font(.caption.weight(.semibold))
            Text(image.url.path).lineLimit(1).truncationMode(.middle).help(image.url.path)
            ForEach(Array(image.references.filter { $0.url.path != image.url.path }.prefix(3)), id: \.self) { reference in
                Label(reference.url.path, systemImage: "link").lineLimit(1).truncationMode(.middle).help(reference.url.path)
            }
            if let result = model.exports[image.id] {
                HStack {
                    Text(result.scoreNote)
                    Spacer()
                    Button("В Finder") { NSWorkspace.shared.activateFileViewerSelecting([result.url]) }
                        .buttonStyle(.link)
                }
            }
        }
        .font(.caption)
        .textSelection(.enabled)
        .foregroundStyle(.secondary)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
    }

    private var inspector: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                VStack(alignment: .leading, spacing: 10) {
                    Label("Конвертация", systemImage: "slider.horizontal.3").font(.headline)
                    Picker("Режим", selection: $model.settings.automatic) {
                        Text("Автоподбор").tag(true)
                        Text("Вручную").tag(false)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    if model.settings.automatic {
                        Picker("Подбор формата", selection: $model.settings.commonFormat) {
                            Text("Один формат на всю партию").tag(true)
                            Text("Для каждого снимка").tag(false)
                        }
                        Text(model.settings.commonFormat
                             ? "Выбирает формат с наименьшим общим объёмом среди тех, что прошли проверку качества на каждом снимке."
                             : "Подбирает формат отдельно для каждого снимка. Детали проверяются в исходном масштабе.")
                            .font(.callout).foregroundStyle(.secondary)
                        Toggle("Включить JPEG XL в автоподбор", isOn: $model.settings.allowJPEGXL)
                    } else {
                        Picker("Формат", selection: $model.settings.format) {
                            ForEach(OutputFormat.allCases) { Text($0.rawValue).tag($0) }
                        }
                        if !model.settings.format.alwaysLossless {
                            Toggle("Сжатие без потерь", isOn: $model.settings.lossless)
                                .disabled(!model.settings.format.supportsLossless)
                        }
                        if !model.settings.format.alwaysLossless &&
                           (!model.settings.lossless || !model.settings.format.supportsLossless) {
                            HStack {
                                Text("Качество")
                                Slider(value: Binding(
                                    get: { Double(model.settings.quality) },
                                    set: { model.settings.quality = Int($0) }
                                ), in: 1...100, step: 1)
                                Text("\(model.settings.quality)")
                                    .monospacedDigit().frame(width: 29, alignment: .trailing)
                            }
                        }
                        if model.settings.format == .jpeg {
                            ColorPicker("Фон для прозрачности", selection: Binding(
                                get: {
                                    let rgb = model.settings.background
                                    return Color(red: rgb.r, green: rgb.g, blue: rgb.b)
                                },
                                set: { color in
                                    if let rgb = NSColor(color).usingColorSpace(.sRGB) {
                                        model.settings.background = RGB(r: rgb.redComponent, g: rgb.greenComponent, b: rgb.blueComponent)
                                    }
                                }
                            ), supportsOpacity: false)
                        }
                    }
                    Toggle("Преобразовать цвета в sRGB", isOn: $model.settings.convertToSRGB)
                    Toggle("Удалить геоданные", isOn: $model.settings.removeLocation)
                }
                .modifier(GlassInset())
                VStack(alignment: .leading, spacing: 9) {
                    Label("Файлы", systemImage: "folder").font(.headline)
                    Toggle("Импортировать вложенные папки", isOn: $model.recursive)
                    HStack {
                        Label("Параллельные группы", systemImage: "square.stack.3d.up")
                        Spacer()
                        Stepper(value: $model.settings.groupCount, in: 1...Settings.maximumGroupCount) {
                            Text("\(model.settings.groupCount)")
                                .font(.callout.weight(.semibold).monospacedDigit())
                                .frame(minWidth: 24)
                        }
                        .accessibilityLabel("Число параллельных групп")
                        .accessibilityValue("\(model.settings.groupCount)")
                        .fixedSize()
                        .padding(.horizontal, 8).padding(.vertical, 5)
                        .glassEffect(.regular.interactive(), in: Capsule())
                    }
                    if model.settings.groupCount > 1 {
                        Text(model.settings.automatic && model.settings.commonFormat
                             ? "Файлы распределяются поровну. Каждая группа подбирает свой формат."
                             : "Файлы распределяются поровну между группами.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Text("Выходная папка").font(.callout.weight(.medium))
                    HStack {
                        TextField("/путь/к/результатам", text: $model.destinationPath)
                            .textFieldStyle(.roundedBorder)
                        Button { model.browseDestination() } label: { Image(systemName: "folder") }
                            .buttonStyle(.glass)
                            .help("Выбрать выходную папку в Finder")
                    }
                    Picker("После завершения", selection: $model.sourceAction) {
                        ForEach(SourceAction.allCases) { Text($0.rawValue).tag($0) }
                    }
                    Text("Для файлов, добавленных через ссылку, действие применяется к ссылке.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                .modifier(GlassInset())
                VStack(alignment: .leading, spacing: 9) {
                    HStack {
                        Label("Выходной объём", systemImage: "internaldrive").font(.headline)
                        Spacer()
                        Button("Оценить") { model.estimateSize() }
                            .buttonStyle(.glass)
                            .disabled(model.eligible.isEmpty)
                    }
                    if let estimate = model.estimate {
                        if model.settings.groupCount == 1, let format = estimate.commonFormat {
                            Text("По пробам: \(format.rawValue)").font(.callout.weight(.semibold))
                        }
                        Text("Около \(byteText(estimate.expected))").font(.title3.bold()).monospacedDigit()
                        if estimate.low != estimate.high {
                            Text("Диапазон \(byteText(estimate.low)) – \(byteText(estimate.high))")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        Text("Пробных файлов: \(estimate.sampleCount). Оценка для \(estimate.predictedCount) из \(model.eligible.count).")
                            .font(.caption).foregroundStyle(.secondary)
                    } else if !model.exports.isEmpty {
                        Text("Записано \(byteText(model.bytesOut))").font(.title3.bold()).monospacedDigit()
                    } else {
                        Text("Оценка по пробному кодированию полноразмерных снимков.")
                            .font(.callout).foregroundStyle(.secondary)
                    }
                }
                .modifier(GlassInset())
            }
            .padding(12)
            .disabled(busy)
        }
        .glassEffect(.regular, in: RoundedRectangle(cornerRadius: 20))
    }

    private var footer: some View {
        HStack(spacing: 14) {
            if let job = model.job {
                jobProgress(job)
            } else if let cleanup = model.cleanupCount {
                Text("Обработано исходников или ссылок: \(cleanup)").foregroundStyle(.secondary)
            } else if model.batchFinished {
                let formats = Set(model.exports.values.map(\.format))
                let formatNote = formats.count == 1 ? " · \(formats.first ?? "")" : ""
                Text("Записано \(model.exports.count) из \(model.totalItems) · \(byteText(model.bytesOut))\(formatNote)")
                    .foregroundStyle(.secondary)
            } else if !model.exports.isEmpty {
                Text("Сохранено \(model.exports.count) · \(byteText(model.bytesOut))").foregroundStyle(.secondary)
            }
            Spacer()
            if model.job == .converting {
                Button {
                    withAnimation(.smooth(duration: 0.22)) { model.showProgressDetails.toggle() }
                } label: {
                    Label("Подробности", systemImage: model.showProgressDetails ? "chevron.down" : "chart.bar.xaxis")
                }
                .buttonStyle(.glass)
                .accessibilityValue(model.showProgressDetails ? "Открыты" : "Закрыты")
            }
            if busy && model.job != .cleanup {
                Button("Отменить") { model.cancel() }
                    .buttonStyle(.glass)
                    .keyboardShortcut(.cancelAction)
            }
            if !busy && !model.cleanupItems.isEmpty {
                Menu("Действия с исходниками") {
                    Button(SourceAction.rename.rawValue) { model.proposedAction = .rename }
                    Button(SourceAction.trash.rawValue) { model.proposedAction = .trash }
                }
                .fixedSize()
            }
            Button { model.requestConversion() } label: {
                Label("Конвертировать", systemImage: "arrow.trianglehead.clockwise")
            }
            .keyboardShortcut(.defaultAction)
            .buttonStyle(.glassProminent)
            .disabled(!model.canRequestConversion)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 11)
        .glassEffect(.regular, in: RoundedRectangle(cornerRadius: 22))
    }

    private var progressDetails: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Label("Ход конвертации", systemImage: "waveform.path")
                    .font(.headline)
                Spacer()
                if let startedAt = model.startedAt {
                    Text(startedAt, style: .timer).monospacedDigit().foregroundStyle(.secondary)
                        .accessibilityLabel("Время с начала конвертации")
                }
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 18) { progressMetrics }
                VStack(alignment: .leading, spacing: 5) { progressMetrics }
            }
            ProgressView(value: Double(model.completedItems), total: Double(max(1, model.totalItems)))
                .accessibilityLabel("Общий прогресс очереди")
            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 205), spacing: 8)], spacing: 8) {
                    ForEach(model.groups.keys.sorted(), id: \.self) { number in
                        if let group = model.groups[number] {
                            groupCard(number, group: group)
                        }
                    }
                }
                .padding(.vertical, 2)
            }
            .frame(height: model.groupCount <= 3 ? 70 : 154)
            if let failure = model.lastFailure {
                Label(failure, systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(.orange).lineLimit(2)
            }
        }
        .padding(.horizontal, 16).padding(.vertical, 13)
        .glassEffect(.regular.tint(accent.opacity(0.10)), in: RoundedRectangle(cornerRadius: 22))
        .transition(.opacity.combined(with: .move(edge: .bottom)))
    }

    private func groupCard(_ number: Int, group: QueueModel.GroupProgress) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Группа \(number)").fontWeight(.semibold)
                Spacer()
                Text("\(group.completed)/\(group.total)").monospacedDigit()
            }
            ProgressView(value: group.analysis?.fraction ?? Double(group.completed) / Double(max(1, group.total)))
                .accessibilityLabel("Прогресс группы \(number)")
            Group {
                if let analysis = group.analysis {
                    Text("Анализ \(analysis.format.rawValue) · \(analysis.checked)/\(analysis.inputCount)")
                } else if let file = group.file {
                    Text(file).truncationMode(.middle)
                } else {
                    Text(group.completed == group.total ? "Завершена" : "Подготовка")
                }
            }
            .lineLimit(1)
            .foregroundStyle(.secondary)
        }
        .font(.caption)
        .padding(.horizontal, 10).padding(.vertical, 8)
        .background(accent.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(.primary.opacity(0.10)) }
    }

    @ViewBuilder
    private var progressMetrics: some View {
        Text("Групп \(model.groupCount)")
        Text("Очередь \(model.completedItems)/\(model.totalItems)")
        Text("Сохранено \(model.exports.count) · \(byteText(model.bytesOut))")
        Text("Ошибки \(model.completedItems - model.exports.count)")
    }

    @ViewBuilder
    private func jobProgress(_ job: QueueModel.Job) -> some View {
        if job == .converting {
            if model.groupCount == 1, let analysis = model.groups[1]?.analysis {
                ProgressView(value: analysis.fraction) {
                    Text("Анализ · \(analysis.format.rawValue) · формат \(analysis.formatNumber) из \(analysis.formatCount)")
                } currentValueLabel: {
                    Text("\(analysis.checked) из \(analysis.inputCount) файлов")
                        .monospacedDigit()
                }
                .frame(minWidth: 225, maxWidth: 320)
            } else {
                ProgressView(value: Double(model.completedItems), total: Double(max(1, model.totalItems))) {
                    Text(model.groupCount > 1 ? "Параллельная конвертация · \(model.groupCount) групп" : "Конвертация")
                } currentValueLabel: {
                    Text("\(model.completedItems) из \(model.totalItems) файлов").monospacedDigit()
                }
                .frame(minWidth: 225, maxWidth: 320)
            }
        } else {
            ProgressView().controlSize(.small)
            Text(model.conversionQueued ? "Запуск конвертации" : job.title).foregroundStyle(.secondary)
        }
    }

    private var pathsSheet: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Пути к исходникам").font(.title3.bold())
            Text("Введите путь к файлу, папке или ссылке на каждой строке.").foregroundStyle(.secondary)
            TextEditor(text: $model.sourcePaths)
                .font(.system(.body, design: .monospaced))
                .scrollContentBackground(.hidden)
                .padding(6)
                .background(.background.opacity(0.45), in: RoundedRectangle(cornerRadius: 14))
                .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(.primary.opacity(0.12)) }
                .frame(minHeight: 160)
            HStack {
                Spacer()
                Button("Отмена") { model.showPaths = false }.buttonStyle(.glass).keyboardShortcut(.cancelAction)
                Button("Добавить") {
                    model.showPaths = false
                    model.importPaths()
                }
                .buttonStyle(.glassProminent)
                .keyboardShortcut(.defaultAction)
                .disabled(model.sourcePaths.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }.padding(20).frame(width: 565).modifier(GlassDialog())
    }

    private func cleanupSheet(_ action: SourceAction) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(action.rawValue).font(.title3.bold())
            Text("Будет обработано объектов: \(model.cleanupItems.count).").foregroundStyle(.secondary)
            List(model.cleanupItems) { item in
                VStack(alignment: .leading, spacing: 4) {
                    Label(item.reference.url.path, systemImage: item.reference.isLink ? "link" : "doc")
                        .font(.callout)
                    if item.reference.isLink {
                        Text("Снимок: \(item.result.input.url.path)").font(.caption).foregroundStyle(.secondary)
                    }
                }
                .textSelection(.enabled)
            }
            .frame(minHeight: 220)
            HStack {
                Spacer()
                Button("Оставить") { model.proposedAction = nil }.buttonStyle(.glass).keyboardShortcut(.cancelAction)
                Button(action.rawValue, role: action == .trash ? .destructive : nil) {
                    model.performCleanup(action)
                }
                .buttonStyle(.glassProminent)
            }
        }.padding(20).frame(width: 675).modifier(GlassDialog())
    }
}

private struct GlassInset: ViewModifier {
    func body(content: Content) -> some View {
        content
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.primary.opacity(0.045), in: RoundedRectangle(cornerRadius: 14))
            .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(.primary.opacity(0.08)) }
    }
}

private struct GlassDialog: ViewModifier {
    func body(content: Content) -> some View {
        content
            .background {
                LinearGradient(colors: [.blue.opacity(0.16), .teal.opacity(0.08)],
                               startPoint: .topLeading, endPoint: .bottomTrailing)
            }
            .glassEffect(.regular, in: RoundedRectangle(cornerRadius: 22))
    }
}
