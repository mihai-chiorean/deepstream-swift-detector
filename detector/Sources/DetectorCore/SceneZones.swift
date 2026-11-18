// SceneZones.swift
// The ZoneSpec schema, its validation, and zone geometry. All polygons are in
// source-frame pixel coordinates.

import Crypto
import Foundation
import Synchronization

// MARK: - Zone

/// Exhaustive: adding a zone is a schema change.
public enum Zone: String, Sendable, Codable, CaseIterable {
    case motorcycle = "motorcycle_zone"
    case motorcycleBuffer = "motorcycle_buffer_zone"
    case sidewalk = "sidewalk_zone"
    case streetIgnore = "street_ignore_zone"
    case driveway = "driveway_zone"
    case garageThreshold = "garage_threshold_zone"
    case binStorage = "bin_storage_zone"
    case curbBin = "curb_bin_zone"
    case packageDrop = "package_drop_zone"
}

// MARK: - PixelPoint

/// A point in source-frame pixels.
public struct PixelPoint: Sendable, Equatable, Hashable {
    public let x: Double
    public let y: Double
    public init(x: Double, y: Double) { self.x = x; self.y = y }

    /// Bottom-center of a bbox. A tall object is assigned to the zone it
    /// stands in, not every zone its box overlaps.
    public static func footpoint(x: Float, y: Float, width: Float, height: Float) -> PixelPoint {
        PixelPoint(x: Double(x) + Double(width) / 2.0, y: Double(y) + Double(height))
    }
}

// MARK: - ZoneSpec (the on-disk schema)

/// The on-disk JSON schema, one per camera.
public struct ZoneSpec: Sendable, Codable, Equatable {
    public static let supportedSchema = "swift-edge-vision.zone-spec/v1"

    /// Changes only on a breaking schema change; `revision` changes per edit.
    public let schema: String
    public let revision: Int
    public let version: Int
    public let cameraId: String
    /// `[width, height]` of the source frame.
    public let frameSize: [Int]
    public let calibration: Calibration
    public let calibrationLandmarks: [Landmark]
    /// Keyed by `Zone.rawValue`. Validated on load; unknown keys reject.
    public let zones: [String: PolygonSpec]
    public let author: String?
    public let created: String?

    public struct Calibration: Sendable, Codable, Equatable {
        public let referenceCapturedAt: String
        public let referenceImageSha256: String
        public let tapSize: [Int]
        public let minConfidentLandmarks: Int
        public let smallTranslationMaxPx: Double
        public let largeTranslationPx: Double
        public let sustainSamples: Int
        public let maxRotationDegrees: Double
        public let maxScaleDelta: Double
        /// When absent, camera movement fails closed until manual recalibration.
        public let automaticRecovery: AutomaticRecovery?

        public struct AutomaticRecovery: Sendable, Codable, Equatable {
            public let enabled: Bool
            public let minConfidentLandmarks: Int
            public let sustainSamples: Int
            /// Largest displacement of any frame corner under the fitted
            /// similarity, which accounts for rotation and scale.
            public let maxDisplacementPx: Double
            public let maxRotationDegrees: Double
            public let maxScaleDelta: Double
            /// Applies to recovery only; small registration keeps a tighter limit.
            public let maxResidualPx: Double

            enum CodingKeys: String, CodingKey {
                case enabled
                case minConfidentLandmarks = "min_confident_landmarks"
                case sustainSamples = "sustain_samples"
                case maxDisplacementPx = "max_displacement_px"
                case maxRotationDegrees = "max_rotation_degrees"
                case maxScaleDelta = "max_scale_delta"
                case maxResidualPx = "max_residual_px"
            }
        }

        enum CodingKeys: String, CodingKey {
            case referenceCapturedAt = "reference_captured_at"
            case referenceImageSha256 = "reference_image_sha256"
            case tapSize = "tap_size"
            case minConfidentLandmarks = "min_confident_landmarks"
            case smallTranslationMaxPx = "small_translation_max_px"
            case largeTranslationPx = "large_translation_px"
            case sustainSamples = "sustain_samples"
            case maxRotationDegrees = "max_rotation_degrees"
            case maxScaleDelta = "max_scale_delta"
            case automaticRecovery = "automatic_recovery"
        }
    }

    public struct Landmark: Sendable, Codable, Equatable {
        public struct TemplateVariant: Sendable, Codable, Equatable {
            public let id: String
            public let templateSize: [Int]
            public let templateAnchor: [Double]
            public let templateGrayBase64: String
            public let templateSha256: String
            public let nccMin: Double

            public init(
                id: String,
                templateSize: [Int],
                templateAnchor: [Double],
                templateGrayBase64: String,
                templateSha256: String,
                nccMin: Double
            ) {
                self.id = id
                self.templateSize = templateSize
                self.templateAnchor = templateAnchor
                self.templateGrayBase64 = templateGrayBase64
                self.templateSha256 = templateSha256
                self.nccMin = nccMin
            }

            enum CodingKeys: String, CodingKey {
                case id
                case templateSize = "template_size"
                case templateAnchor = "template_anchor"
                case templateGrayBase64 = "template_gray_b64"
                case templateSha256 = "template_sha256"
                case nccMin = "ncc_min"
            }
        }

        public let name: String
        public let px: [Int]
        public let templateSize: [Int]
        public let templateAnchor: [Double]
        public let templateGrayBase64: String
        public let templateSha256: String
        public let nccMin: Double
        public let searchRadiusPx: Double
        /// Alternative appearances (e.g. daylight and IR). A landmark still
        /// contributes at most one match.
        public let templateVariants: [TemplateVariant]?

        public init(
            name: String,
            px: [Int],
            templateSize: [Int],
            templateAnchor: [Double],
            templateGrayBase64: String,
            templateSha256: String,
            nccMin: Double,
            searchRadiusPx: Double,
            templateVariants: [TemplateVariant]? = nil
        ) {
            self.name = name
            self.px = px
            self.templateSize = templateSize
            self.templateAnchor = templateAnchor
            self.templateGrayBase64 = templateGrayBase64
            self.templateSha256 = templateSha256
            self.nccMin = nccMin
            self.searchRadiusPx = searchRadiusPx
            self.templateVariants = templateVariants
        }

        enum CodingKeys: String, CodingKey {
            case name, px
            case templateSize = "template_size"
            case templateAnchor = "template_anchor"
            case templateGrayBase64 = "template_gray_b64"
            case templateSha256 = "template_sha256"
            case nccMin = "ncc_min"
            case searchRadiusPx = "search_radius_px"
            case templateVariants = "template_variants"
        }
    }

    public struct PolygonSpec: Sendable, Codable, Equatable {
        /// `[[x, y], ...]`; the closing edge is implicit.
        public let polygon: [[Double]]
    }

    enum CodingKeys: String, CodingKey {
        case schema, revision, version, calibration, zones, author, created
        case cameraId = "camera_id"
        case frameSize = "frame_size"
        case calibrationLandmarks = "calibration_landmarks"
    }
}

// MARK: - SceneZones (the runtime view)

/// A validated, immutable view of a `ZoneSpec`. All validation happens in init.
public struct SceneZones: Sendable {
    static let minimumPolygonArea = 1.0
    static let maximumTapSearchRadius = 32.0
    static let maximumCalibrationLandmarks = 16
    static let maximumTemplateVariantsPerLandmark = 3
    static let maximumLandmarkMatchWork = 8_000_000

    public let spec: ZoneSpec
    /// SHA256 of the source bytes when loaded from data, otherwise of the
    /// canonical (sorted-key) encoding of `spec`.
    public let calibrationHash: String

    private let polygons: [Zone: [PixelPoint]]

    public init(spec: ZoneSpec) throws {
        try self.init(spec: spec, contentHash: Self.computeCanonicalHash(spec: spec))
    }

    private init(spec: ZoneSpec, contentHash: String) throws {
        guard spec.schema == ZoneSpec.supportedSchema else {
            throw LoadError.unsupportedSchema(spec.schema)
        }
        guard spec.version == 1, spec.revision > 0 else {
            throw LoadError.invalidRevision(schemaVersion: spec.version, revision: spec.revision)
        }
        try Self.validateFrameSize(spec.frameSize)
        try Self.validateCalibration(spec)
        var indexed: [Zone: [PixelPoint]] = [:]
        for (key, polygon) in spec.zones {
            guard let zone = Zone(rawValue: key) else {
                throw LoadError.unknownZone(key)
            }
            let points = try Self.parsePolygon(polygon.polygon, zone: zone, frameSize: spec.frameSize)
            indexed[zone] = points
        }
        self.spec = spec
        self.polygons = indexed
        self.calibrationHash = contentHash
    }

    // MARK: Loading

    /// `SCENE_ZONES_PATH` wins over inline `SCENE_ZONES_JSON`.
    public static func loadFromEnv(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> SceneZones {
        if let path = environment["SCENE_ZONES_PATH"], !path.isEmpty {
            return try load(fromFile: path)
        }
        if let inline = environment["SCENE_ZONES_JSON"], !inline.isEmpty {
            return try load(fromJSON: inline)
        }
        throw LoadError.missingEnv("SCENE_ZONES_PATH or SCENE_ZONES_JSON must be set")
    }

    public static func load(fromFile path: String) throws -> SceneZones {
        let url = URL(fileURLWithPath: path)
        let data: Data
        do { data = try Data(contentsOf: url) } catch {
            throw LoadError.fileRead(path, underlying: String(describing: error))
        }
        return try load(fromData: data)
    }

    public static func load(fromJSON jsonString: String) throws -> SceneZones {
        guard let data = jsonString.data(using: .utf8) else {
            throw LoadError.decode("inline JSON is not UTF-8")
        }
        return try load(fromData: data)
    }

    public static func load(fromData data: Data) throws -> SceneZones {
        let decoder = JSONDecoder()
        let spec: ZoneSpec
        do { spec = try decoder.decode(ZoneSpec.self, from: data) } catch {
            throw LoadError.decode(String(describing: error))
        }
        return try SceneZones(spec: spec, contentHash: Self.computeContentHash(data: data))
    }

    // MARK: Public API

    /// Zones are allowed to overlap, so a point can be in several.
    public func zoneMembership(forFootpoint pt: PixelPoint) -> Set<Zone> {
        var result: Set<Zone> = []
        for (zone, polygon) in polygons {
            if Self.pointInPolygon(pt, polygon: polygon) {
                result.insert(zone)
            }
        }
        return result
    }

    public func zoneMembership(forBbox x: Float, y: Float, width: Float, height: Float) -> Set<Zone> {
        zoneMembership(forFootpoint: PixelPoint.footpoint(x: x, y: y, width: width, height: height))
    }

    /// Nil when this spec does not author the zone.
    public func polygon(for zone: Zone) -> [PixelPoint]? { polygons[zone] }

    public var presentZones: Set<Zone> { Set(polygons.keys) }

    // MARK: Errors

    public enum LoadError: Error, Equatable {
        case unknownZone(String)
        case invalidPolygon(Zone, reason: String)
        case invalidFrameSize([Int])
        case unsupportedSchema(String)
        case invalidRevision(schemaVersion: Int, revision: Int)
        case invalidCalibration(String)
        case invalidLandmark(String, reason: String)
        case landmarkTemplateHashMismatch(String, expected: String, actual: String)
        case missingEnv(String)
        case fileRead(String, underlying: String)
        case decode(String)
    }

    // MARK: - Internals (also test-visible)

    static func validateFrameSize(_ size: [Int]) throws {
        guard size.count == 2, size[0] > 0, size[1] > 0 else {
            throw LoadError.invalidFrameSize(size)
        }
    }

    static func validateCalibration(_ spec: ZoneSpec) throws {
        let c = spec.calibration
        guard c.tapSize.count == 2, c.tapSize[0] > 0, c.tapSize[1] > 0 else {
            throw LoadError.invalidCalibration("tap_size must be [width,height]")
        }
        guard c.tapSize[0] <= spec.frameSize[0], c.tapSize[1] <= spec.frameSize[1] else {
            throw LoadError.invalidCalibration("tap_size must fit within frame_size")
        }
        let frameAspect = Double(spec.frameSize[0]) / Double(spec.frameSize[1])
        let tapAspect = Double(c.tapSize[0]) / Double(c.tapSize[1])
        let aspectTolerance = max(frameAspect, tapAspect) * 1e-9
        guard frameAspect.isFinite, tapAspect.isFinite,
              abs(frameAspect - tapAspect) <= aspectTolerance else {
            throw LoadError.invalidCalibration("tap_size aspect ratio must match frame_size")
        }
        guard !c.referenceCapturedAt.isEmpty else {
            throw LoadError.invalidCalibration("reference_captured_at is required")
        }
        guard c.referenceImageSha256.count == 64,
              c.referenceImageSha256.allSatisfy({ $0.isHexDigit }) else {
            throw LoadError.invalidCalibration("reference_image_sha256 must be 64 hex characters")
        }
        guard c.minConfidentLandmarks >= 3,
              c.minConfidentLandmarks <= spec.calibrationLandmarks.count else {
            throw LoadError.invalidCalibration("min_confident_landmarks must be between 3 and landmark count")
        }
        guard spec.calibrationLandmarks.count <= Self.maximumCalibrationLandmarks else {
            throw LoadError.invalidCalibration(
                "calibration_landmarks exceeds maximum count \(Self.maximumCalibrationLandmarks)"
            )
        }
        let frameDiagonal = hypot(Double(spec.frameSize[0]), Double(spec.frameSize[1]))
        guard c.smallTranslationMaxPx.isFinite,
              c.largeTranslationPx.isFinite,
              c.maxRotationDegrees.isFinite,
              c.maxScaleDelta.isFinite,
              c.smallTranslationMaxPx > 0,
              c.largeTranslationPx > c.smallTranslationMaxPx,
              c.largeTranslationPx <= frameDiagonal,
              c.sustainSamples > 0,
              c.maxRotationDegrees > 0,
              c.maxRotationDegrees <= 45,
              c.maxScaleDelta > 0,
              c.maxScaleDelta <= 0.5 else {
            throw LoadError.invalidCalibration("invalid displacement thresholds")
        }
        if let recovery = c.automaticRecovery {
            guard recovery.minConfidentLandmarks >= c.minConfidentLandmarks,
                  recovery.minConfidentLandmarks <= spec.calibrationLandmarks.count,
                  recovery.sustainSamples >= 2,
                  recovery.maxDisplacementPx.isFinite,
                  recovery.maxDisplacementPx > c.smallTranslationMaxPx,
                  recovery.maxDisplacementPx <= frameDiagonal,
                  recovery.maxRotationDegrees.isFinite,
                  recovery.maxRotationDegrees >= c.maxRotationDegrees,
                  recovery.maxRotationDegrees <= 15,
                  recovery.maxScaleDelta.isFinite,
                  recovery.maxScaleDelta >= c.maxScaleDelta,
                  recovery.maxScaleDelta <= 0.2,
                  recovery.maxResidualPx.isFinite,
                  recovery.maxResidualPx >= c.smallTranslationMaxPx / 2,
                  recovery.maxResidualPx <= c.smallTranslationMaxPx else {
                throw LoadError.invalidCalibration("invalid automatic_recovery policy")
            }
        }

        let frameWidth = spec.frameSize[0]
        let frameHeight = spec.frameSize[1]
        var names = Set<String>()
        var aggregateMatchWork = 0
        for landmark in spec.calibrationLandmarks {
            guard !landmark.name.isEmpty, names.insert(landmark.name).inserted else {
                throw LoadError.invalidLandmark(landmark.name, reason: "name must be non-empty and unique")
            }
            guard landmark.px.count == 2,
                  landmark.px[0] >= 0, landmark.px[0] <= frameWidth,
                  landmark.px[1] >= 0, landmark.px[1] <= frameHeight else {
                throw LoadError.invalidLandmark(landmark.name, reason: "px is outside frame_size")
            }
            guard landmark.searchRadiusPx.isFinite,
                  landmark.searchRadiusPx >= c.smallTranslationMaxPx else {
                throw LoadError.invalidLandmark(landmark.name, reason: "invalid template metadata")
            }
            if let recovery = c.automaticRecovery, recovery.enabled,
               landmark.searchRadiusPx < recovery.maxDisplacementPx {
                throw LoadError.invalidLandmark(
                    landmark.name,
                    reason: "search_radius_px must cover automatic_recovery.max_displacement_px"
                )
            }
            let scaledRadiusX = landmark.searchRadiusPx * Double(c.tapSize[0]) / Double(frameWidth)
            let scaledRadiusY = landmark.searchRadiusPx * Double(c.tapSize[1]) / Double(frameHeight)
            guard scaledRadiusX.isFinite, scaledRadiusY.isFinite,
                  scaledRadiusX <= Self.maximumTapSearchRadius,
                  scaledRadiusY <= Self.maximumTapSearchRadius else {
                throw LoadError.invalidLandmark(
                    landmark.name,
                    reason: "search_radius_px exceeds bounded tap search work"
                )
            }
            // Bound the whole NCC pass, not just each landmark: at most
            // (2rX+1)*(2rY+1) windows per template pixel.
            let candidateWidth = Int(ceil(scaledRadiusX)) * 2 + 1
            let candidateHeight = Int(ceil(scaledRadiusY)) * 2 + 1
            let candidates = candidateWidth.multipliedReportingOverflow(by: candidateHeight)
            guard !candidates.overflow else {
                throw LoadError.invalidLandmark(landmark.name, reason: "template search work overflow")
            }

            func validateTemplate(
                id: String,
                size: [Int],
                anchor: [Double],
                grayBase64: String,
                sha256: String,
                nccMin: Double
            ) throws {
                let label = id == "primary" ? landmark.name : "\(landmark.name)[\(id)]"
                guard size.count == 2,
                      size[0] > 2, size[1] > 2,
                      size[0] <= c.tapSize[0], size[1] <= c.tapSize[1],
                      anchor.count == 2,
                      anchor[0].isFinite, anchor[1].isFinite,
                      anchor[0] >= 0, anchor[0] < Double(size[0]),
                      anchor[1] >= 0, anchor[1] < Double(size[1]),
                      nccMin.isFinite, nccMin > 0, nccMin <= 1 else {
                    throw LoadError.invalidLandmark(label, reason: "invalid template metadata")
                }
                let expectedBytes = size[0].multipliedReportingOverflow(by: size[1])
                guard !expectedBytes.overflow else {
                    throw LoadError.invalidLandmark(label, reason: "template_size is too large")
                }
                guard let bytes = Data(base64Encoded: grayBase64),
                      bytes.count == expectedBytes.partialValue else {
                    throw LoadError.invalidLandmark(label, reason: "template bytes do not match template_size")
                }
                let mean = bytes.reduce(0.0) { $0 + Double($1) } / Double(bytes.count)
                let centeredEnergy = bytes.reduce(0.0) {
                    let centered = Double($1) - mean
                    return $0 + centered * centered
                }
                guard centeredEnergy > 1 else {
                    throw LoadError.invalidLandmark(label, reason: "template must have non-zero intensity variance")
                }
                let actual = Self.computeContentHash(data: bytes)
                guard actual == sha256.lowercased() else {
                    throw LoadError.landmarkTemplateHashMismatch(label, expected: sha256, actual: actual)
                }
                let templateWork = candidates.partialValue.multipliedReportingOverflow(
                    by: expectedBytes.partialValue
                )
                let nextAggregate = aggregateMatchWork.addingReportingOverflow(templateWork.partialValue)
                guard !templateWork.overflow, !nextAggregate.overflow,
                      nextAggregate.partialValue <= Self.maximumLandmarkMatchWork else {
                    throw LoadError.invalidLandmark(
                        label,
                        reason: "aggregate landmark match work exceeds \(Self.maximumLandmarkMatchWork)"
                    )
                }
                aggregateMatchWork = nextAggregate.partialValue
            }

            try validateTemplate(
                id: "primary",
                size: landmark.templateSize,
                anchor: landmark.templateAnchor,
                grayBase64: landmark.templateGrayBase64,
                sha256: landmark.templateSha256,
                nccMin: landmark.nccMin
            )

            let variants = landmark.templateVariants ?? []
            guard variants.count <= Self.maximumTemplateVariantsPerLandmark else {
                throw LoadError.invalidLandmark(
                    landmark.name,
                    reason: "template_variants exceeds \(Self.maximumTemplateVariantsPerLandmark)"
                )
            }
            var variantIDs = Set<String>()
            for variant in variants {
                guard !variant.id.isEmpty,
                      variant.id != "primary",
                      variantIDs.insert(variant.id).inserted else {
                    throw LoadError.invalidLandmark(
                        landmark.name,
                        reason: "template variant id must be non-empty, unique, and not primary"
                    )
                }
                try validateTemplate(
                    id: variant.id,
                    size: variant.templateSize,
                    anchor: variant.templateAnchor,
                    grayBase64: variant.templateGrayBase64,
                    sha256: variant.templateSha256,
                    nccMin: variant.nccMin
                )
            }
        }
    }

    static func parsePolygon(_ raw: [[Double]], zone: Zone, frameSize: [Int]) throws -> [PixelPoint] {
        guard raw.count >= 3 else {
            throw LoadError.invalidPolygon(zone, reason: "polygon needs >= 3 vertices, got \(raw.count)")
        }
        var points: [PixelPoint] = []
        points.reserveCapacity(raw.count)
        for (i, pair) in raw.enumerated() {
            guard pair.count == 2 else {
                throw LoadError.invalidPolygon(zone, reason: "vertex \(i) must be [x,y], got \(pair.count) elements")
            }
            guard pair[0].isFinite, pair[1].isFinite else {
                throw LoadError.invalidPolygon(zone, reason: "vertex \(i) coordinates must be finite")
            }
            guard pair[0] >= 0, pair[0] <= Double(frameSize[0]),
                  pair[1] >= 0, pair[1] <= Double(frameSize[1]) else {
                throw LoadError.invalidPolygon(zone, reason: "vertex \(i) is outside frame_size")
            }
            points.append(PixelPoint(x: pair[0], y: pair[1]))
        }
        guard Set(points).count == points.count else {
            throw LoadError.invalidPolygon(zone, reason: "polygon vertices must be distinct")
        }
        let area = abs(zip(points, points.dropFirst() + [points[0]]).reduce(0.0) {
            $0 + $1.0.x * $1.1.y - $1.1.x * $1.0.y
        }) / 2
        guard area.isFinite, area >= Self.minimumPolygonArea else {
            throw LoadError.invalidPolygon(zone, reason: "polygon area must be at least one square pixel")
        }
        guard !Self.polygonSelfIntersects(points) else {
            throw LoadError.invalidPolygon(zone, reason: "polygon must not self-intersect")
        }
        return points
    }

    private static func polygonSelfIntersects(_ polygon: [PixelPoint]) -> Bool {
        for i in polygon.indices {
            let iNext = (i + 1) % polygon.count
            for j in polygon.indices where j > i {
                let jNext = (j + 1) % polygon.count
                if iNext == j || jNext == i { continue }
                if lineSegmentsIntersect(polygon[i], polygon[iNext], polygon[j], polygon[jNext]) {
                    return true
                }
            }
        }
        return false
    }

    private static func lineSegmentsIntersect(
        _ a: PixelPoint, _ b: PixelPoint, _ c: PixelPoint, _ d: PixelPoint
    ) -> Bool {
        func orientation(_ p: PixelPoint, _ q: PixelPoint, _ r: PixelPoint) -> Double {
            (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)
        }
        func onSegment(_ p: PixelPoint, _ q: PixelPoint, _ r: PixelPoint) -> Bool {
            q.x >= min(p.x, r.x) && q.x <= max(p.x, r.x) &&
                q.y >= min(p.y, r.y) && q.y <= max(p.y, r.y)
        }
        let epsilon = 1e-9
        let o1 = orientation(a, b, c)
        let o2 = orientation(a, b, d)
        let o3 = orientation(c, d, a)
        let o4 = orientation(c, d, b)
        if ((o1 > epsilon && o2 < -epsilon) || (o1 < -epsilon && o2 > epsilon)) &&
            ((o3 > epsilon && o4 < -epsilon) || (o3 < -epsilon && o4 > epsilon)) {
            return true
        }
        return (abs(o1) <= epsilon && onSegment(a, c, b)) ||
            (abs(o2) <= epsilon && onSegment(a, d, b)) ||
            (abs(o3) <= epsilon && onSegment(c, a, d)) ||
            (abs(o4) <= epsilon && onSegment(c, b, d))
    }

    /// Even-odd ray cast. Horizontal edges never count as crossings.
    static func pointInPolygon(_ pt: PixelPoint, polygon poly: [PixelPoint]) -> Bool {
        guard poly.count >= 3 else { return false }
        var inside = false
        var j = poly.count - 1
        for i in 0..<poly.count {
            let pi = poly[i]
            let pj = poly[j]
            let crossesY = (pi.y > pt.y) != (pj.y > pt.y)
            if crossesY {
                let denom = pj.y - pi.y
                let xIntersect = (pj.x - pi.x) * (pt.y - pi.y) / denom + pi.x
                if pt.x < xIntersect {
                    inside.toggle()
                }
            }
            j = i
        }
        return inside
    }

    // MARK: - Polygon-rectangle intersection

    /// Shoelace formula; the sign depends on vertex order.
    public static func polygonSignedArea(_ poly: [PixelPoint]) -> Double {
        guard poly.count >= 3 else { return 0 }
        var s = 0.0
        var j = poly.count - 1
        for i in 0..<poly.count {
            s += (poly[j].x + poly[i].x) * (poly[j].y - poly[i].y)
            j = i
        }
        return s / 2
    }

    public static func polygonArea(_ poly: [PixelPoint]) -> Double {
        abs(polygonSignedArea(poly))
    }

    /// Sutherland-Hodgman with the bbox as the (convex) clipper; the zone
    /// polygon may be concave.
    public static func bboxPolygonIntersectionArea(
        bboxX x: Float, y: Float, width w: Float, height h: Float,
        polygon poly: [PixelPoint]
    ) -> Double {
        guard poly.count >= 3, w > 0, h > 0 else { return 0 }
        let x0 = Double(x), y0 = Double(y)
        let x1 = x0 + Double(w), y1 = y0 + Double(h)
        // One (inside, intersection) pair per bbox edge: left, right, top, bottom.
        let edges: [(predicate: (PixelPoint) -> Bool,
                     intersect: (PixelPoint, PixelPoint) -> PixelPoint)] = [
            ({ $0.x >= x0 }, { a, b in
                let t = (x0 - a.x) / (b.x - a.x)
                return PixelPoint(x: x0, y: a.y + t * (b.y - a.y))
            }),
            ({ $0.x <= x1 }, { a, b in
                let t = (x1 - a.x) / (b.x - a.x)
                return PixelPoint(x: x1, y: a.y + t * (b.y - a.y))
            }),
            ({ $0.y >= y0 }, { a, b in
                let t = (y0 - a.y) / (b.y - a.y)
                return PixelPoint(x: a.x + t * (b.x - a.x), y: y0)
            }),
            ({ $0.y <= y1 }, { a, b in
                let t = (y1 - a.y) / (b.y - a.y)
                return PixelPoint(x: a.x + t * (b.x - a.x), y: y1)
            }),
        ]
        var output: [PixelPoint] = poly
        for (inside, intersectionAt) in edges {
            if output.isEmpty { return 0 }
            let input = output
            output.removeAll(keepingCapacity: true)
            var prev = input.last!
            let prevIn = inside(prev)
            var sIn = prevIn
            for cur in input {
                let curIn = inside(cur)
                if curIn {
                    if !sIn { output.append(intersectionAt(prev, cur)) }
                    output.append(cur)
                } else if sIn {
                    output.append(intersectionAt(prev, cur))
                }
                prev = cur
                sIn = curIn
            }
        }
        return polygonArea(output)
    }

    /// `area(bbox ∩ zone) / area(zone)`; 0 for an unknown or empty zone.
    public func ioZ(forBbox x: Float, y: Float, width w: Float, height h: Float, zone: Zone) -> Double {
        guard let poly = polygons[zone] else { return 0 }
        let zoneArea = Self.polygonArea(poly)
        guard zoneArea > 0 else { return 0 }
        let inter = Self.bboxPolygonIntersectionArea(bboxX: x, y: y, width: w, height: h, polygon: poly)
        return inter / zoneArea
    }

    /// Independent of source key order.
    static func computeCanonicalHash(spec: ZoneSpec) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(spec) else {
            // An all-zero hash matches no persisted hash, so a restore that
            // depends on it is rejected.
            return String(repeating: "0", count: 64)
        }
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    static func computeContentHash(data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

// MARK: - Hot-reload store + runtime acknowledgement

public struct ZoneSpecAcknowledgement: Sendable, Codable, Equatable {
    public let schema: String
    public let revision: Int
    public let contentSha256: String
    public let cameraId: String

    public init(_ zones: SceneZones) {
        schema = zones.spec.schema
        revision = zones.spec.revision
        contentSha256 = zones.calibrationHash
        cameraId = zones.spec.cameraId
    }

    enum CodingKeys: String, CodingKey {
        case schema, revision
        case contentSha256 = "content_sha256"
        case cameraId = "camera_id"
    }
}

/// The process-wide ZoneSpec. Changed bytes are accepted only with a newer
/// revision, so geometry cannot silently roll back; a rollback is saved as a
/// new revision.
public final class SceneZonesStore: Sendable {
    public enum ReloadError: Error, Equatable {
        case nonMonotonicRevision(current: Int, proposed: Int)
    }

    public let path: String
    private let state: Mutex<SceneZones>

    public init(path: String) throws {
        self.path = path
        self.state = Mutex(try SceneZones.load(fromFile: path))
    }

    public func snapshot() -> SceneZones {
        state.withLock { $0 }
    }

    public func acknowledgement() -> ZoneSpecAcknowledgement {
        ZoneSpecAcknowledgement(snapshot())
    }

    @discardableResult
    public func reload() throws -> ZoneSpecAcknowledgement {
        let proposed = try SceneZones.load(fromFile: path)
        return try state.withLock { current in
            if proposed.calibrationHash == current.calibrationHash {
                return ZoneSpecAcknowledgement(current)
            }
            guard proposed.spec.revision > current.spec.revision else {
                throw ReloadError.nonMonotonicRevision(
                    current: current.spec.revision,
                    proposed: proposed.spec.revision
                )
            }
            current = proposed
            return ZoneSpecAcknowledgement(proposed)
        }
    }
}
