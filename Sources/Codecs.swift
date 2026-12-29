import CoreGraphics
import CoreImage
import Foundation
import ImageIO

enum OutputFormat: String, CaseIterable, Identifiable, Sendable {
    case jpeg = "JPEG", png = "PNG", webp = "WebP", heic = "HEIC"
    case avif = "AVIF", tiff = "TIFF", jxl = "JPEG XL"

    var id: String { rawValue }

    var suffix: String {
        switch self {
        case .jpeg: "jpg"
        case .jxl: "jxl"
        default: rawValue.lowercased()
        }
    }

    var identifier: String {
        switch self {
        case .webp: "org.webmproject.webp"
        case .jxl: "public.jpeg-xl"
        default: "public.\(rawValue.lowercased())"
        }
    }

    var alwaysLossless: Bool { self == .png || self == .tiff }
    var supportsLossless: Bool { self != .jpeg }
    var maximumDepth: Int {
        switch self {
        case .jpeg, .webp: 8
        case .avif, .heic: 12
        default: 16
        }
    }
}

enum SourceAction: String, CaseIterable, Identifiable, Sendable {
    case keep = "Оставить", rename = "Пометить обработанными", trash = "Переместить в Корзину"
    var id: String { rawValue }
}

struct RGB: Equatable, Sendable {
    var r: Double = 1
    var g: Double = 1
    var b: Double = 1
}

struct Settings: Equatable, Sendable {
    var automatic = true
    var commonFormat = true
    static let maximumGroupCount = 16
    var groupCount = 1
    var allowJPEGXL = false
    var format: OutputFormat = .avif
    var quality = 96
    var lossless = false
    var convertToSRGB = false
    var removeLocation = true
    var background = RGB()
}

struct Recipe: Sendable {
    let format: OutputFormat
    let quality: Int
    let lossless: Bool
}

struct DecodedImage {
    let image: CGImage
    let alpha: Bool
    let hdr: Bool
    let depth: Int
    let metadata: CGImageMetadata?
    var orientation: Int32 = 1
}

struct ToolRunner {
    var directory: URL {
        Bundle.main.resourceURL!.appendingPathComponent("Codecs", isDirectory: true)
    }

    @discardableResult
    func run(_ name: String, _ arguments: [String], in work: URL) throws -> String {
        try Task.checkCancellation()
        let process = Process()
        process.executableURL = directory.appendingPathComponent(name)
        process.arguments = arguments
        process.currentDirectoryURL = work
        var environment = ProcessInfo.processInfo.environment.filter { !$0.key.hasPrefix("DYLD_") }
        environment["LC_ALL"] = "C"
        environment["LIBHEIF_PLUGIN_PATH"] = directory.path
        process.environment = environment
        let log = work.appendingPathComponent("codec.log")
        try Data().write(to: log)
        let handle = try FileHandle(forWritingTo: log)
        defer { try? handle.close() }
        process.standardOutput = handle
        process.standardError = handle
        try process.run()
        while process.isRunning {
            if Task.isCancelled {
                process.terminate()
                process.waitUntilExit()
                throw CancellationError()
            }
            Thread.sleep(forTimeInterval: 0.025)
        }
        process.waitUntilExit()
        let report = (try? String(contentsOf: log, encoding: .utf8)) ?? ""
        guard process.terminationStatus == 0 else {
            throw ConversionError("\(name): \(report.trimmingCharacters(in: .whitespacesAndNewlines).suffix(750))")
        }
        return report
    }
}

final class ImageCodecs {
    let runner = ToolRunner()
    lazy var context = CIContext(options: [.cacheIntermediates: false, .useSoftwareRenderer: true])
    private let rgb = CGColorSpace(name: CGColorSpace.sRGB)!
    private var nativeHEIC: Bool?

    func decode(_ input: InputImage, settings: Settings) throws -> DecodedImage {
        guard let source = CGImageSourceCreateWithURL(input.url as CFURL, nil) else {
            throw ConversionError("Не удалось открыть исходное изображение.")
        }
        let properties = CGImageSourceCopyPropertiesAtIndex(source, input.index, nil) as? [CFString: Any]
        let orientation = properties?[kCGImagePropertyOrientation] as? Int32 ?? 1
        let image: CGImage
        let detectedHDR: Bool
        if input.format == .raw {
            guard let filter = CIRAWFilter(imageURL: input.url) else {
                throw ConversionError("Core Image не поддерживает RAW этой камеры.")
            }
            filter.scaleFactor = 1
            filter.isDraftModeEnabled = false
            guard let developed = filter.outputImage,
                  let rendered = context.createCGImage(
                    developed, from: developed.extent,
                    format: .RGBA16, colorSpace: CGColorSpace(name: CGColorSpace.displayP3)!
                  )
            else { throw ConversionError("Не удалось проявить полноразмерный RAW.") }
            image = rendered
            detectedHDR = developed.contentHeadroom > 1.01
        } else {
            let options = [kCGImageSourceShouldCache: false, kCGImageSourceDecodeRequest: kCGImageSourceDecodeToHDR] as CFDictionary
            guard let decoded = CGImageSourceCreateImageAtIndex(source, input.index, options) else {
                throw ConversionError("Не удалось декодировать изображение.")
            }
            image = decoded
            detectedHDR = input.hdr || image.contentHeadroom > 1.01
        }
        let hasAlpha = input.format != .raw && Self.hasAlpha(image)
        let depth = max(input.depth, image.bitsPerComponent)
        let imageSpace = image.colorSpace ?? rgb
        let targetSpace = settings.convertToSRGB || imageSpace.model == .cmyk ? rgb : imageSpace
        let orientationValue = input.format == .raw ? 1 : orientation
        let normalized: CGImage
        if detectedHDR || (orientationValue == 1 && targetSpace == imageSpace) {
            normalized = image
        } else {
            normalized = try normalize(
                image, orientation: orientationValue, depth: depth > 8 ? 16 : 8,
                alpha: hasAlpha, space: targetSpace.model == .rgb ? targetSpace : rgb
            )
        }
        let metadata = CGImageSourceCopyMetadataAtIndex(source, input.index, nil).flatMap {
            sanitizedMetadata($0, removeLocation: settings.removeLocation)
        }
        return DecodedImage(image: normalized, alpha: hasAlpha, hdr: detectedHDR, depth: depth,
                            metadata: metadata, orientation: detectedHDR ? orientationValue : 1)
    }

    private func normalize(
        _ image: CGImage, orientation: Int32, depth: Int, alpha: Bool, space: CGColorSpace
    ) throws -> CGImage {
        let w = CGFloat(image.width)
        let h = CGFloat(image.height)
        let transform: CGAffineTransform
        switch orientation {
        case 2: transform = CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: w, ty: 0)
        case 3: transform = CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: w, ty: h)
        case 4: transform = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: h)
        case 5: transform = CGAffineTransform(a: 0, b: -1, c: -1, d: 0, tx: h, ty: w)
        case 6: transform = CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: w)
        case 7: transform = CGAffineTransform(a: 0, b: 1, c: 1, d: 0, tx: 0, ty: 0)
        case 8: transform = CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: h, ty: 0)
        default: transform = .identity
        }
        let swapped = (5...8).contains(orientation)
        let alphaInfo: CGImageAlphaInfo = alpha ? .premultipliedLast : .noneSkipLast
        let order = depth == 16 ? CGBitmapInfo.byteOrder16Little.rawValue : 0
        guard let canvas = CGContext(data: nil, width: swapped ? image.height : image.width,
                                     height: swapped ? image.width : image.height, bitsPerComponent: depth,
                                     bytesPerRow: 0, space: space, bitmapInfo: alphaInfo.rawValue | order)
        else { throw ConversionError("Не удалось выделить буфер для применения ориентации.") }
        canvas.setBlendMode(.copy)
        canvas.interpolationQuality = .none
        canvas.concatenate(transform)
        canvas.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let output = canvas.makeImage() else { throw ConversionError("Не удалось применить ориентацию.") }
        return output
    }

    private func sanitizedMetadata(_ metadata: CGImageMetadata, removeLocation: Bool) -> CGImageMetadata? {
        guard let sanitized = CGImageMetadataCreateMutableCopy(metadata) else { return nil }
        CGImageMetadataRemoveTagWithPath(sanitized, nil, "tiff:Orientation" as CFString)
        if removeLocation {
            let tags = CGImageMetadataCopyTags(sanitized) as? [CGImageMetadataTag] ?? []
            for tag in tags {
                guard let prefix = CGImageMetadataTagCopyPrefix(tag) as String?,
                      let name = CGImageMetadataTagCopyName(tag) as String?
                else { continue }
                if name.lowercased().contains("gps") || name.lowercased().contains("location") {
                    CGImageMetadataRemoveTagWithPath(sanitized, nil, "\(prefix):\(name)" as CFString)
                }
            }
        }
        return sanitized
    }

    static func hasAlpha(_ image: CGImage) -> Bool {
        switch image.alphaInfo {
        case .first, .last, .premultipliedFirst, .premultipliedLast, .alphaOnly: true
        default: false
        }
    }

    func exportSource(_ source: DecodedImage, for recipe: Recipe, settings: Settings) throws -> CGImage {
        if source.hdr {
            let input = CIImage(cgImage: source.image)
            let filter = CIFilter(name: "CIToneMapHeadroom", parameters: [
                kCIInputImageKey: input,
                "inputSourceHeadroom": max(1.1, input.contentHeadroom),
                "inputTargetHeadroom": 1.0
            ])
            guard let mapped = filter?.outputImage,
                  let rendered = context.createCGImage(mapped, from: mapped.extent, format: .RGBA16,
                                                       colorSpace: source.image.colorSpace?.model == .rgb
                                                       ? source.image.colorSpace! : rgb)
            else { throw ConversionError("Не удалось преобразовать HDR в SDR.") }
            let colorSpace = settings.convertToSRGB ? rgb : rendered.colorSpace ?? rgb
            let upright = try normalize(rendered, orientation: source.orientation, depth: 16,
                                        alpha: source.alpha, space: colorSpace)
            return try exportSource(
                DecodedImage(image: upright, alpha: source.alpha, hdr: false, depth: 16, metadata: source.metadata),
                for: recipe, settings: settings
            )
        }
        let image = source.image
        let flatten = source.alpha && recipe.format == .jpeg
        let targetDepth = recipe.format.maximumDepth >= 16 && source.depth > 8 ? 16 :
            recipe.format.maximumDepth > 8 && source.depth > 8 ? 16 : 8
        let stripGeneratedAlpha = !source.alpha && Self.hasAlpha(image)
        if !flatten && !stripGeneratedAlpha && image.bitsPerComponent == targetDepth { return image }
        let colorSpace = image.colorSpace?.model == .rgb ? image.colorSpace! : rgb
        let alpha = source.alpha && !flatten ? CGImageAlphaInfo.premultipliedLast : .noneSkipLast
        let order = targetDepth == 16 ? CGBitmapInfo.byteOrder16Little.rawValue : 0
        guard let canvas = CGContext(data: nil, width: image.width, height: image.height, bitsPerComponent: targetDepth,
                                     bytesPerRow: 0, space: colorSpace, bitmapInfo: alpha.rawValue | order)
        else { throw ConversionError("Не удалось выделить буфер для изображения.") }
        let rect = CGRect(x: 0, y: 0, width: image.width, height: image.height)
        if flatten {
            canvas.setFillColor(red: settings.background.r, green: settings.background.g, blue: settings.background.b, alpha: 1)
            canvas.fill(rect)
        } else {
            canvas.setBlendMode(.copy)
        }
        canvas.draw(image, in: rect)
        guard let output = canvas.makeImage() else { throw ConversionError("Не удалось подготовить пиксели.") }
        return output
    }

    func encode(
        _ source: DecodedImage, recipe: Recipe, settings: Settings, to target: URL, work: URL
    ) throws {
        try Task.checkCancellation()
        let image = try exportSource(source, for: recipe, settings: settings)
        switch recipe.format {
        case .png, .tiff:
            try write(image, format: recipe.format, to: target, metadata: source.metadata)
        case .heic:
            if !recipe.lossless && !source.alpha && source.depth <= 8 && canEncodeHEIC(work: work) {
                do {
                    try write(image, format: .heic, to: target, quality: recipe.quality, metadata: source.metadata)
                    if CGImageSourceCreateWithURL(target as CFURL, nil).flatMap({ CGImageSourceCreateImageAtIndex($0, 0, nil) }) != nil {
                        return
                    }
                } catch {
                    try Task.checkCancellation()
                }
                try? FileManager.default.removeItem(at: target)
            }
            try encodeWithTool(image, metadata: source.metadata, recipe: recipe, to: target, work: work)
        default:
            try encodeWithTool(image, metadata: source.metadata, recipe: recipe, to: target, work: work)
        }
    }

    private func encodeWithTool(
        _ image: CGImage, metadata: CGImageMetadata?, recipe: Recipe, to target: URL, work: URL
    ) throws {
        let input = work.appendingPathComponent("encode.png")
        if !FileManager.default.fileExists(atPath: input.path) {
            do {
                try write(image, format: .png, to: input, metadata: metadata)
            } catch {
                try? FileManager.default.removeItem(at: input)
                throw error
            }
        }
        let quality = String(recipe.quality)
        switch recipe.format {
        case .jpeg:
            try runner.run("cjpeg", [
                "-quality", quality, "-sample", "1x1", "-dct", "int", "-progressive",
                "-optimize", "-outfile", target.path, input.path
            ], in: work)
        case .webp:
            var arguments = ["-quiet", "-m", "6", "-metadata", "icc,exif,xmp"]
            arguments += recipe.lossless ? ["-lossless", "-exact", "-z", "9"] : ["-q", quality, "-sharp_yuv", "-alpha_q", "100"]
            try runner.run("cwebp", arguments + [input.path, "-o", target.path], in: work)
        case .jxl:
            let distance = max(0.1, Double(100 - recipe.quality) * 0.1)
            try runner.run("cjxl", [
                input.path, target.path, "-e", "7", "-d", recipe.lossless ? "0" : String(distance), "--num_threads=4", "--quiet"
            ], in: work)
        case .avif, .heic:
            let isAVIF = recipe.format == .avif
            var arguments = isAVIF ? ["-A", "-e", "aom", "-p", "speed=5", "-p", "threads=4"] :
                ["--hevc", "-e", "x265", "-p", "preset=slow", "-p", "x265:pools=4"]
            arguments += ["-p", "chroma=444"]
            if recipe.lossless { arguments += ["-L"] } else { arguments += ["-q", quality] }
            if image.bitsPerComponent > 8 { arguments += ["-b", "12"] }
            try runner.run("heif-enc", arguments + ["-o", target.path, input.path], in: work)
        default:
            throw ConversionError("Внутренняя ошибка выбора кодека.")
        }
    }

    func write(
        _ image: CGImage, format: OutputFormat, to url: URL, quality: Int? = nil,
        metadata: CGImageMetadata? = nil
    ) throws {
        guard let destination = CGImageDestinationCreateWithURL(url as CFURL, format.identifier as CFString, 1, nil) else {
            throw ConversionError("Кодек \(format.rawValue) недоступен.")
        }
        var options: [CFString: Any] = [kCGImagePropertyOrientation: 1]
        if let quality { options[kCGImageDestinationLossyCompressionQuality] = Double(quality) / 100 }
        if format == .tiff { options[kCGImagePropertyTIFFDictionary] = [kCGImagePropertyTIFFCompression: 5] }
        if let metadata {
            CGImageDestinationAddImageAndMetadata(destination, image, metadata, options as CFDictionary)
        } else {
            CGImageDestinationAddImage(destination, image, options as CFDictionary)
        }
        guard CGImageDestinationFinalize(destination) else {
            throw ConversionError("Не удалось записать \(format.rawValue).")
        }
    }

    private func canEncodeHEIC(work: URL) -> Bool {
        if let nativeHEIC { return nativeHEIC }
        let probe = work.appendingPathComponent("probe.heic")
        let canvas = CGContext(data: nil, width: 128, height: 128, bitsPerComponent: 8, bytesPerRow: 0,
                               space: rgb, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        if let image = canvas?.makeImage(), (try? write(image, format: .heic, to: probe, quality: 96)) != nil,
           let source = CGImageSourceCreateWithURL(probe as CFURL, nil),
           CGImageSourceCreateImageAtIndex(source, 0, nil) != nil {
            nativeHEIC = true
        } else {
            nativeHEIC = false
        }
        return nativeHEIC == true
    }

    func verify(_ url: URL, format: OutputFormat, width: Int, height: Int, work: URL) throws -> CGImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              CGImageSourceGetType(source) as String? == format.identifier
        else { throw ConversionError("Записанный файл не распознаётся как \(format.rawValue).") }
        let options = [kCGImageSourceShouldCacheImmediately: true] as CFDictionary
        let decoded: CGImage?
        if format == .jxl {
            let temporary = work.appendingPathComponent("verify.png")
            try? FileManager.default.removeItem(at: temporary)
            try runner.run("djxl", [url.path, temporary.path, "--num_threads=4", "--quiet"], in: work)
            let decodedSource = CGImageSourceCreateWithURL(temporary as CFURL, nil)
            decoded = decodedSource.flatMap { CGImageSourceCreateImageAtIndex($0, 0, options) }
        } else {
            decoded = CGImageSourceCreateImageAtIndex(source, 0, options)
        }
        guard let decoded, decoded.width == width, decoded.height == height else {
            throw ConversionError("Записанный \(format.rawValue) не открылся в исходном разрешении.")
        }
        return decoded
    }

    func samePixels(_ first: CGImage, _ second: CGImage) throws -> Bool {
        guard first.width == second.width, first.height == second.height else { return false }
        let width = first.width
        let space = first.colorSpace?.model == .rgb ? first.colorSpace! : rgb
        let stride = (width * 8 + 63) & ~63
        let band = max(1, min(512, 8_388_608 / stride))
        let bitmap = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue
        var firstBytes = Data(count: stride * band)
        var secondBytes = firstBytes
        func render(_ image: CGImage, into buffer: inout Data, row: Int, height: Int) throws {
            try buffer.withUnsafeMutableBytes { bytes in
                guard let canvas = CGContext(data: bytes.baseAddress, width: width, height: height,
                                             bitsPerComponent: 16, bytesPerRow: stride, space: space, bitmapInfo: bitmap)
                else { throw ConversionError("Не удалось выделить буфер проверки без потерь.") }
                canvas.setBlendMode(.copy)
                canvas.interpolationQuality = .none
                canvas.draw(image, in: CGRect(x: 0, y: -row, width: width, height: first.height))
            }
        }
        for row in Swift.stride(from: 0, to: first.height, by: band) {
            try Task.checkCancellation()
            let height = min(band, first.height - row)
            try render(first, into: &firstBytes, row: row, height: height)
            try render(second, into: &secondBytes, row: row, height: height)
            if firstBytes.prefix(stride * height) != secondBytes.prefix(stride * height) { return false }
        }
        return true
    }

    func passesDetailCheck(_ original: CGImage, _ encoded: CGImage, work: URL) throws -> Bool {
        let width = min(512, original.width)
        let height = min(512, original.height)
        guard width >= 16, height >= 16 else { return false }
        let columns = min(5, max(1, (original.width + width - 1) / width))
        let rows = min(5, max(1, (original.height + height - 1) / height))
        var regions: [(rect: CGRect, detail: Double, onGrid: Bool)] = []
        for y in 0..<rows {
            for x in 0..<columns {
                let rect = CGRect(x: x * (original.width - width) / max(1, columns - 1),
                                  y: y * (original.height - height) / max(1, rows - 1), width: width, height: height)
                guard let patch = original.cropping(to: rect) else { return false }
                regions.append((rect, edgeScore(patch), x.isMultiple(of: 2) && y.isMultiple(of: 2)))
            }
        }
        let strongest = regions.sorted { $0.detail > $1.detail }.prefix(4)
        var checks = regions.filter(\.onGrid).map(\.rect)
        for region in strongest where !checks.contains(region.rect) { checks.append(region.rect) }
        let reference = work.appendingPathComponent("reference.png")
        let candidate = work.appendingPathComponent("patch.png")
        for rect in checks {
            try Task.checkCancellation()
            guard let a = original.cropping(to: rect), let b = encoded.cropping(to: rect) else { return false }
            try write(a, format: .png, to: reference)
            try write(b, format: .png, to: candidate)
            let scoreText = try runner.run("ssimulacra2", [reference.path, candidate.path], in: work)
            guard let score = scoreText.split(whereSeparator: \.isWhitespace).last.flatMap({ Double($0) }),
                  score.isFinite, score >= 95
            else { return false }
        }
        return true
    }

    private func edgeScore(_ image: CGImage) -> Double {
        let side = 48
        var gray = [UInt8](repeating: 0, count: side * side)
        return gray.withUnsafeMutableBytes { pixels in
            guard let canvas = CGContext(data: pixels.baseAddress, width: side, height: side, bitsPerComponent: 8,
                                         bytesPerRow: side, space: CGColorSpaceCreateDeviceGray(),
                                         bitmapInfo: CGImageAlphaInfo.none.rawValue)
            else { return 0 }
            canvas.interpolationQuality = .low
            canvas.draw(image, in: CGRect(x: 0, y: 0, width: side, height: side))
            let bytes = pixels.bindMemory(to: UInt8.self)
            var contrast = 0
            for y in 1..<side {
                for x in 1..<side {
                    let i = y * side + x
                    contrast += abs(Int(bytes[i]) - Int(bytes[i - 1])) + abs(Int(bytes[i]) - Int(bytes[i - side]))
                }
            }
            return Double(contrast)
        }
    }
}
