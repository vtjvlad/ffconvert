import Darwin
import Foundation
import ImageIO
import UniformTypeIdentifiers

struct ConversionError: LocalizedError {
    let errorDescription: String?

    init(_ message: String) {
        errorDescription = message
    }
}

struct FileStamp: Equatable, Sendable {
    struct Identity: Hashable, Sendable {
        let device: Int32
        let inode: UInt64
    }

    let identity: Identity
    let size: Int64
    let modifiedSeconds: Int
    let modifiedNanoseconds: Int
    let changedSeconds: Int
    let changedNanoseconds: Int
    let kind: mode_t

    init(_ url: URL) throws {
        var info = stat()
        guard lstat(url.path, &info) == 0 else {
            throw ConversionError(String(cString: strerror(errno)))
        }
        identity = Identity(device: info.st_dev, inode: info.st_ino)
        size = info.st_size
        modifiedSeconds = info.st_mtimespec.tv_sec
        modifiedNanoseconds = info.st_mtimespec.tv_nsec
        changedSeconds = info.st_ctimespec.tv_sec
        changedNanoseconds = info.st_ctimespec.tv_nsec
        kind = info.st_mode & mode_t(S_IFMT)
    }
}

enum SourceFormat: String, CaseIterable, Sendable {
    case jpeg = "JPEG", png = "PNG", webp = "WebP", avif = "AVIF", tiff = "TIFF"
    case heic = "HEIC / HEIF", raw = "RAW / ProRAW", gif = "GIF", jp2 = "JPEG 2000"
    case icns = "ICNS", jxl = "JPEG XL", bmp = "BMP"

    init?(identifier: String) {
        switch identifier {
        case "public.jpeg": self = .jpeg
        case "public.png": self = .png
        case "org.webmproject.webp": self = .webp
        case "public.avif", "public.avis": self = .avif
        case "public.tiff": self = .tiff
        case "public.heic", "public.heics", "public.heif", "public.heifs": self = .heic
        case "com.compuserve.gif": self = .gif
        case "public.jpeg-2000": self = .jp2
        case "com.apple.icns": self = .icns
        case "public.jpeg-xl": self = .jxl
        case "com.microsoft.bmp": self = .bmp
        default:
            guard UTType(identifier)?.conforms(to: .rawImage) == true else { return nil }
            self = .raw
        }
    }
}

struct SourceReference: Hashable, Sendable {
    let url: URL
    let isLink: Bool

    // Only the leaf can be a cleanup target. A link to a folder grants read access through it.
    let cleanupAllowed: Bool
}

struct InputImage: Identifiable, Sendable {
    let id: FileStamp.Identity
    let url: URL
    let stamp: FileStamp
    let format: SourceFormat
    let index: Int
    let width: Int
    let height: Int
    let depth: Int
    let hasAlpha: Bool
    let hdr: Bool
    let partial: String?
    var references: [SourceReference]
    var referenceStamps: [URL: FileStamp]
}

struct ImportIssue: Identifiable, Sendable {
    let id = UUID()
    let url: URL
    let message: String
}

struct ScanResult: Sendable {
    var images: [InputImage] = []
    var issues: [ImportIssue] = []
}

struct Importer {
    let recursive: Bool
    let destination: URL?

    static func path(_ value: String) -> URL {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        if let url = URL(string: trimmed), url.isFileURL { return url }
        return URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath)
    }

    func scan(_ urls: [URL]) throws -> ScanResult {
        var result = ScanResult()
        var positions: [FileStamp.Identity: Int] = [:]
        let excluded = destination?.resolvingSymlinksInPath().standardizedFileURL.path
        for url in urls {
            try visit(url, explicit: true, linkedAncestor: false, excluded: excluded, result: &result, positions: &positions)
        }
        return result
    }

    private func visit(
        _ url: URL, explicit: Bool, linkedAncestor: Bool, excluded: String?,
        result: inout ScanResult, positions: inout [FileStamp.Identity: Int]
    ) throws {
        try Task.checkCancellation()
        let entry = url.standardizedFileURL
        guard !entry.lastPathComponent.hasPrefix(".ffconvert-") else { return }
        do {
            let stamp = try FileStamp(entry)
            let target = try Self.resolve(entry)
            let linked = target.path != entry.path && Self.isLink(entry, stamp: stamp)
            let targetStamp = try FileStamp(target)
            if targetStamp.kind == mode_t(S_IFDIR) {
                if !explicit && (!recursive || linked) { return }
                if !explicit && target.path == excluded { return }
                let children = try FileManager.default.contentsOfDirectory(
                    at: target, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles, .skipsPackageDescendants]
                ).sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
                let throughLink = linkedAncestor || linked || target.path != entry.path
                for child in children {
                    try visit(
                        child, explicit: false, linkedAncestor: throughLink, excluded: excluded,
                        result: &result, positions: &positions
                    )
                }
                return
            }
            guard targetStamp.kind == mode_t(S_IFREG) else {
                if explicit || linked { throw ConversionError("Элемент не является обычным файлом.") }
                return
            }
            let reference = SourceReference(
                url: entry, isLink: linked,
                cleanupAllowed: !linkedAncestor && (linked || target.path == entry.path)
            )
            if let position = positions[targetStamp.identity] {
                if !result.images[position].references.contains(reference) {
                    result.images[position].references.append(reference)
                    result.images[position].referenceStamps[entry] = stamp
                }
                return
            }
            guard let image = try inspect(target, stamp: targetStamp, reference: reference, referenceStamp: stamp) else {
                let knownType = UTType(filenameExtension: target.pathExtension)?.conforms(to: .image) == true
                if explicit || linked || knownType {
                    throw ConversionError("Изображение повреждено или формат не поддерживается.")
                }
                return
            }
            positions[image.id] = result.images.count
            result.images.append(image)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            result.issues.append(ImportIssue(url: entry, message: error.localizedDescription))
        }
    }

    static func isLink(_ url: URL, stamp: FileStamp) -> Bool {
        if stamp.kind == mode_t(S_IFLNK) { return true }
        return (try? url.resourceValues(forKeys: [.isAliasFileKey]).isAliasFile) == true
    }

    static func resolve(_ url: URL) throws -> URL {
        var current = url.standardizedFileURL
        var seen: Set<String> = []
        for _ in 0..<64 {
            guard seen.insert(current.path).inserted else { break }
            let stamp = try FileStamp(current)
            if stamp.kind == mode_t(S_IFLNK) {
                let destination = try FileManager.default.destinationOfSymbolicLink(atPath: current.path)
                if destination.hasPrefix("/") {
                    current = URL(fileURLWithPath: destination).standardizedFileURL
                } else {
                    current = current.deletingLastPathComponent().appendingPathComponent(destination).standardizedFileURL
                }
            } else if isLink(current, stamp: stamp) {
                current = try URL(resolvingAliasFileAt: current, options: [.withoutUI, .withoutMounting]).standardizedFileURL
            } else {
                return current.resolvingSymlinksInPath().standardizedFileURL
            }
        }
        throw ConversionError("Циклическая цепочка ссылок.")
    }

    private func inspect(
        _ url: URL, stamp: FileStamp, reference: SourceReference, referenceStamp: FileStamp
    ) throws -> InputImage? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary),
              let identifier = CGImageSourceGetType(source) as String?,
              let format = SourceFormat(identifier: identifier), CGImageSourceGetCount(source) > 0
        else { return nil }
        let index: Int
        if format == .icns {
            index = (0..<CGImageSourceGetCount(source)).max {
                let first = properties(source, $0)
                let second = properties(source, $1)
                return (first[kCGImagePropertyPixelWidth] as? Int ?? 0) < (second[kCGImagePropertyPixelWidth] as? Int ?? 0)
            } ?? 0
        } else if format == .heic {
            index = CGImageSourceGetPrimaryImageIndex(source)
        } else {
            index = 0
        }
        let props = properties(source, index)
        let count = CGImageSourceGetCount(source)
        let livePhoto = [SourceFormat.heic, .jpeg].contains(format) && ["mov", "MOV"].contains { extensionName in
            FileManager.default.fileExists(atPath: url.deletingPathExtension().appendingPathExtension(extensionName).path)
        }
        let partial: String?
        if livePhoto {
            partial = "Найден парный MOV. Будет обработан только снимок."
        } else if count > 1 {
            switch format {
            case .tiff: partial = "Будет обработана первая страница из \(count)."
            case .icns: partial = "Будет обработан самый большой вариант значка."
            case .heic: partial = "Будет обработан основной снимок из \(count)."
            default: partial = "Будет обработан первый кадр из \(count)."
            }
        } else {
            partial = nil
        }
        let profile = (props[kCGImagePropertyProfileName] as? String ?? "").lowercased()
        let hdr = CGImageSourceCopyAuxiliaryDataInfoAtIndex(source, index, kCGImageAuxiliaryDataTypeHDRGainMap) != nil
            || CGImageSourceCopyAuxiliaryDataInfoAtIndex(source, index, kCGImageAuxiliaryDataTypeISOGainMap) != nil
            || profile.contains("pq") || profile.contains("hlg")
        return InputImage(
            id: stamp.identity, url: url, stamp: stamp, format: format, index: index,
            width: props[kCGImagePropertyPixelWidth] as? Int ?? 0,
            height: props[kCGImagePropertyPixelHeight] as? Int ?? 0,
            depth: format == .raw ? 16 : props[kCGImagePropertyDepth] as? Int ?? 8,
            hasAlpha: props[kCGImagePropertyHasAlpha] as? Bool ?? false, hdr: hdr, partial: partial,
            references: [reference], referenceStamps: [reference.url: referenceStamp]
        )
    }

    private func properties(_ source: CGImageSource, _ index: Int) -> [CFString: Any] {
        CGImageSourceCopyPropertiesAtIndex(source, index, nil) as? [CFString: Any] ?? [:]
    }
}
