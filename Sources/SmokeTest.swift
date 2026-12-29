import Foundation
import CoreGraphics
import ImageIO

enum SmokeTest {
    static func run() async {
        do {
            try await verify()
            print("FFConvert integration checks passed.")
        } catch {
            FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }

    private static func require(_ condition: @autoclosure () -> Bool, _ message: String) throws {
        if !condition() { throw ConversionError(message) }
    }

    private static func verify() async throws {
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appendingPathComponent("FFConvert-test-\(UUID())")
        try fm.createDirectory(at: base, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: base) }
        let originals = base.appendingPathComponent("Originals")
        let links = base.appendingPathComponent("Links")
        let output = base.appendingPathComponent("Output")
        for folder in [originals, links, output] { try fm.createDirectory(at: folder, withIntermediateDirectories: false) }
        let codecs = ImageCodecs()
        let space = CGColorSpace(name: CGColorSpace.displayP3)!
        let image = makeFixture(depth: 8, space: space, alpha: false)
        let original = originals.appendingPathComponent("test.png")
        try codecs.write(image, format: .png, to: original)
        let sourceWithGPS = originals.appendingPathComponent("gps.jpg")
        let gpsDestination = CGImageDestinationCreateWithURL(sourceWithGPS as CFURL, OutputFormat.jpeg.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(gpsDestination, image, [
            kCGImagePropertyGPSDictionary: [kCGImagePropertyGPSLatitude: 1.5, kCGImagePropertyGPSLongitude: 2.5,
                                           kCGImagePropertyGPSLatitudeRef: "N", kCGImagePropertyGPSLongitudeRef: "E"],
            kCGImagePropertyOrientation: 6
        ] as CFDictionary)
        try require(CGImageDestinationFinalize(gpsDestination), "Failed to create a JPEG GPS and orientation fixture")
        let link = links.appendingPathComponent("relative.png")
        let broken = links.appendingPathComponent("bad.png")
        let loop = links.appendingPathComponent("loop.png")
        let alias = links.appendingPathComponent("Finder alias")
        try fm.createSymbolicLink(atPath: link.path, withDestinationPath: "../Originals/test.png")
        try fm.createSymbolicLink(atPath: broken.path, withDestinationPath: "../missing.png")
        try fm.createSymbolicLink(atPath: loop.path, withDestinationPath: "loop.png")
        let bookmark = try original.bookmarkData(options: [.suitableForBookmarkFile])
        try URL.writeBookmarkData(bookmark, to: alias)
        let importer = Importer(recursive: true, destination: output)
        let scan = try importer.scan([links])
        try require(scan.images.count == 1, "Alias/symlink import failed: \(scan.issues.map(\.message))")
        try require(scan.images[0].references.count == 2, "Aliases were not deduplicated: \(scan.issues.map(\.message))")
        try require(scan.issues.count == 2, "Broken and looping links must be reported")

        let sameDetails = try codecs.passesDetailCheck(image, image, work: base)
        let differentDetails = try codecs.passesDetailCheck(image, makeFixture(depth: 8, space: space, alpha: true), work: base)
        try require(sameDetails && !differentDetails, "Detail metric did not accept equality and reject a modified image")
        let nested = originals.appendingPathComponent("Nested")
        try fm.createDirectory(at: nested, withIntermediateDirectories: false)
        try fm.copyItem(at: original, to: nested.appendingPathComponent("nested.png"))
        let internalOutput = originals.appendingPathComponent("Results")
        try fm.createDirectory(at: internalOutput, withIntermediateDirectories: false)
        try fm.copyItem(at: original, to: internalOutput.appendingPathComponent("previous.png"))
        let scoped = try Importer(recursive: true, destination: internalOutput).scan([originals])
        try require(scoped.images.count == 3 && !scoped.images.contains { $0.url.lastPathComponent == "previous.png" },
                    "Nested import did not exclude the output folder")

        for format in OutputFormat.allCases {
            var settings = Settings()
            settings.automatic = false
            settings.format = format
            let results = try await successfulBatch(scan.images, settings, output)
            try require(results.count == 1 && results[0].format == format.rawValue, "Failed round-trip for \(format.rawValue)")
            let source = CGImageSourceCreateWithURL(results[0].url as CFURL, nil)!
            let resultImage = CGImageSourceCreateImageAtIndex(source, 0, nil)!
            try require(resultImage.colorSpace?.isWideGamutRGB == true, "Wide-gamut profile missing from \(format.rawValue)")
            print("\(format.rawValue): \(results[0].bytes) bytes, wide gamut")
        }
        var settings = Settings()
        settings.automatic = false
        settings.format = .png
        let gpsScan = try importer.scan([sourceWithGPS])
        let gpsExport = try await successfulBatch(gpsScan.images, settings, output)
        let exported = CGImageSourceCreateWithURL(gpsExport[0].url as CFURL, nil)!
        let props = CGImageSourceCopyPropertiesAtIndex(exported, 0, nil) as? [CFString: Any]
        try require(props?[kCGImagePropertyGPSDictionary] == nil, "Location metadata remained in output")
        try require(props?[kCGImagePropertyPixelWidth] as? Int == image.height, "EXIF orientation was not applied")

        let losslessFile = originals.appendingPathComponent("precision16.png")
        try codecs.write(makeFixture(depth: 16, space: space, alpha: true), format: .png, to: losslessFile)
        let precision = try importer.scan([losslessFile]).images
        for format in [OutputFormat.png, .tiff, .jxl] {
            settings.format = format
            settings.lossless = true
            let results = try await successfulBatch(precision, settings, output)
            try require(results[0].scoreNote.contains("Пиксели"), "\(format.rawValue) lossless verification missing")
            print("\(format.rawValue): 16-bit alpha round-trip")
        }
        settings.format = .png
        let collision = try await successfulBatch(scan.images, settings, output)
        try require(collision[0].url.lastPathComponent == "test (2).png", "Existing output was not protected")
        let forecast = try await Batch.estimate(scan.images, settings: settings)
        try require(forecast.expected == collision[0].bytes, "Single-file forecast should match actual size")
        let cleanup = Batch.cleanupItems(collision)
        try require(cleanup.count == 2 && cleanup.allSatisfy { $0.reference.isLink }, "Cleanup must be limited to the aliases")
        let issues = Batch.cleanup(cleanup, action: .rename)
        try require(issues.isEmpty, "Safe rename failed: \(issues.map(\.message))")
        try require(fm.fileExists(atPath: original.path) && !fm.fileExists(atPath: link.path), "Rename changed the target")

        settings.automatic = true
        let direct = try importer.scan([original])
        let auto = try await successfulBatch(direct.images, settings, output)
        try require(auto.count == 1, "Automatic format selection failed")
        print("Automatic: \(auto[0].format), \(auto[0].bytes) bytes, \(auto[0].scoreNote)")
        try require(auto[0].format != OutputFormat.jxl.rawValue, "JPEG XL must be opt-in for auto selection")
        settings.allowJPEGXL = true
        let archival = try await successfulBatch(precision, settings, output)
        try require(archival.count == 1 && archival[0].scoreNote.contains("Пиксели"), "Opt-in failed for 16-bit source")

        let interruptedOutput = base.appendingPathComponent("Cancelled")
        let interrupted = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            _ = try await Batch.run(direct.images, settings: settings, destination: interruptedOutput,
                                    progress: { _, _, _ in }, finished: { _, _ in })
        }
        do {
            try await interrupted.value
            throw ConversionError("A cancelled job returned success")
        } catch is CancellationError {}
        let interruptedContents = try fm.contentsOfDirectory(atPath: interruptedOutput.path)
        try require(interruptedContents.isEmpty, "A cancelled job published a result")

        let commonFolder = base.appendingPathComponent("Common batch")
        try fm.createDirectory(at: commonFolder, withIntermediateDirectories: false)
        let eightURLs = try (1...8).map { index in
            let path = commonFolder.appendingPathComponent("Photo \(index).png")
            try fm.copyItem(at: index.isMultiple(of: 2) ? original : losslessFile, to: path)
            return path
        }
        let eight = try importer.scan(eightURLs).images
        settings.allowJPEGXL = false
        try await verifyConversionEntryPoints(eight, base: base)
        let commonForecast = try await Batch.estimate(eight, settings: settings)
        let common = try await successfulBatch(eight, settings, output)
        let actualFormats = Set(common.map(\.format))
        try require(common.count == 8 && actualFormats.count == 1, "Common mode must use one format for all eight files")
        try require(actualFormats.first == commonForecast.commonFormat?.rawValue, "Common sample and full analysis diverged")
        try require(actualFormats.first == "PNG" || actualFormats.first == "TIFF",
                    "Common mode must preserve precision and leave JPEG XL out by default")
        print("Common batch: \(actualFormats.first!), \(common.count) images")
        let sixteenFolder = base.appendingPathComponent("Sixteen groups")
        try fm.createDirectory(at: sixteenFolder, withIntermediateDirectories: false)
        let groupInputs = try (1...17).map { index in
            let url = sixteenFolder.appendingPathComponent("source-\(index).png")
            try fm.copyItem(at: original, to: url)
            return url
        }
        let seventeen = try importer.scan(groupInputs).images
        try await verifyMaximumGroups(seventeen, base: base)
        let mutatedReference = Batch.cleanupItems(auto)
        try Data([1, 2, 3]).write(to: original)
        let changed = Batch.cleanup(mutatedReference, action: .rename)
        try require(changed.count == 1 && fm.fileExists(atPath: original.path), "Cleanup should reject a changed source")
    }

    @MainActor
    private static func verifyConversionEntryPoints(_ images: [InputImage], base: URL) async throws {
        let model = QueueModel()
        model.images = images
        model.settings.automatic = false
        model.settings.format = .png
        model.settings.groupCount = 3
        for estimating in [false, true] {
            model.destinationPath = base.appendingPathComponent(estimating ? "After estimate" : "Without estimate").path
            if estimating { model.estimateSize() }
            try require(model.canRequestConversion, "The conversion button must be usable without a finished estimate")
            model.requestConversion()
            let deadline = ContinuousClock.now.advanced(by: .seconds(30))
            while model.job != nil && ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(20))
            }
            try require(model.batchFinished && model.exports.count == images.count,
                        "The queue did not export all files through the conversion action")
            try require(model.completedItems == model.totalItems, "The progress count did not reach the total")
            try require(model.groups.values.map(\.total).sorted() == [2, 3, 3] && model.groups.values.allSatisfy { $0.completed == $0.total }, "Batch progress must include the final partial group")
        }
    }

    @MainActor
    private static func verifyMaximumGroups(_ images: [InputImage], base: URL) async throws {
        let model = QueueModel()
        model.images = images
        model.settings.automatic = false
        model.settings.format = .png
        model.settings.groupCount = Settings.maximumGroupCount
        model.destinationPath = base.appendingPathComponent("Sixteen results").path
        model.requestConversion()
        let deadline = ContinuousClock.now.advanced(by: .seconds(30))
        while model.job != nil && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        try require(model.batchFinished && model.exports.count == 17, "The 16-group job must export all 17 files")
        try require(model.groups.count == 16 && model.groups.values.filter { $0.total == 2 }.count == 1,
                    "17 files must be split into 16 groups with one group of two")
    }

    private static func successfulBatch(_ inputs: [InputImage], _ settings: Settings, _ output: URL) async throws -> [Export] {
        let results = try await Batch.run(inputs, settings: settings, destination: output, progress: { _, _, _ in }) { _, item in
            if case .failure(let error) = item.outcome {
                FileHandle.standardError.write(Data("\(settings.format.rawValue): \(error.localizedDescription)\n".utf8))
            }
        }
        try require(results.count == inputs.count, "Batch did not return every result for \(settings.format.rawValue)")
        return results
    }

    private static func makeFixture(depth: Int, space: CGColorSpace, alpha: Bool) -> CGImage {
        let alphaInfo: CGImageAlphaInfo = alpha ? .premultipliedLast : .noneSkipLast
        let info = alphaInfo.rawValue | (depth == 16 ? CGBitmapInfo.byteOrder16Little.rawValue : 0)
        let canvas = CGContext(data: nil, width: 256, height: 192, bitsPerComponent: depth,
                               bytesPerRow: 0, space: space, bitmapInfo: info)!
        for y in 0..<192 {
            for x in Swift.stride(from: 0, to: 256, by: 4) {
                let r = CGFloat(x) / 255
                let g = CGFloat(y) / 191
                let b = CGFloat((x * 7 + y * 19) % 61) / 60
                let a = alpha ? CGFloat((x + 2 * y) % 93 + 30) / 122 : 1
                canvas.setFillColor(red: r, green: g, blue: b, alpha: a)
                canvas.fill(CGRect(x: x, y: y, width: 4, height: 1))
            }
        }
        return canvas.makeImage()!
    }
}
