// SceneZonesTests.swift
// Tests for SceneZones — schema parsing, footpoint zone membership, calibration
// hash stability, env-var loading precedence, and validation error paths.
//
// ZoneSpec is the versioned JSON schema decoded by DetectorCore.SceneZones.

import Testing
@testable import DetectorCore

import Foundation

// MARK: - Fixtures

private let validContractFields = """
  "schema": "swift-edge-vision.zone-spec/v1",
  "revision": 1,
  "calibration": {
    "reference_captured_at": "2026-05-08T00:00:00Z",
    "reference_image_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "tap_size": [320, 180],
    "min_confident_landmarks": 3,
    "small_translation_max_px": 6,
    "large_translation_px": 25,
    "sustain_samples": 3,
    "max_rotation_degrees": 0.35,
    "max_scale_delta": 0.005
  },
  "calibration_landmarks": [
    {"name":"landmark_a","px":[400, 300],"template_size":[3,3],"template_anchor":[1,1],"template_gray_b64":"AAECAwQFBgcI","template_sha256":"f8348e0b1df00833cbbbd08f07abdecc10c0efb78829d7828c62a7f36d0cc549","ncc_min":0.55,"search_radius_px":10},
    {"name":"landmark_b","px":[1500, 300],"template_size":[3,3],"template_anchor":[1,1],"template_gray_b64":"AAECAwQFBgcI","template_sha256":"f8348e0b1df00833cbbbd08f07abdecc10c0efb78829d7828c62a7f36d0cc549","ncc_min":0.55,"search_radius_px":10},
    {"name":"landmark_c","px":[960, 700],"template_size":[3,3],"template_anchor":[1,1],"template_gray_b64":"AAECAwQFBgcI","template_sha256":"f8348e0b1df00833cbbbd08f07abdecc10c0efb78829d7828c62a7f36d0cc549","ncc_min":0.55,"search_radius_px":10}
  ]
"""

private let validJSON = """
{
  \(validContractFields),
  "version": 1,
  "camera_id": "example-camera",
  "frame_size": [1920, 1080],
  "zones": {
    "motorcycle_zone":        {"polygon": [[100,800],[300,800],[300,1000],[100,1000]]},
    "motorcycle_buffer_zone": {"polygon": [[60,760],[340,760],[340,1040],[60,1040]]},
    "sidewalk_zone":          {"polygon": [[0,1000],[1920,1000],[1920,1080],[0,1080]]},
    "street_ignore_zone":     {"polygon": [[0,500],[1920,500],[1920,800],[0,800]]},
    "driveway_zone":          {"polygon": [[600,400],[1300,400],[1300,900],[600,900]]},
    "garage_threshold_zone":  {"polygon": [[800,300],[1100,300],[1100,500],[800,500]]},
    "bin_storage_zone":       {"polygon": [[1500,500],[1700,500],[1700,700],[1500,700]]},
    "curb_bin_zone":          {"polygon": [[400,950],[700,950],[700,1050],[400,1050]]},
    "package_drop_zone":      {"polygon": [[850,650],[1050,650],[1050,800],[850,800]]}
  },
  "author": "example",
  "created": "2026-05-08T00:00:00Z"
}
"""

private func loadValidFixture() throws -> SceneZones {
    try SceneZones.load(fromJSON: validJSON)
}

private func validSpec(replacing landmarks: [ZoneSpec.Landmark]) throws -> ZoneSpec {
    let base = try JSONDecoder().decode(ZoneSpec.self, from: Data(validJSON.utf8))
    return ZoneSpec(
        schema: base.schema,
        revision: base.revision,
        version: base.version,
        cameraId: base.cameraId,
        frameSize: base.frameSize,
        calibration: base.calibration,
        calibrationLandmarks: landmarks,
        zones: base.zones,
        author: base.author,
        created: base.created
    )
}

// MARK: - Construction & schema parsing

@Test("Loads a valid 9-zone fixture and indexes all zones")
func loadsValidFixture() throws {
    let zones = try loadValidFixture()
    #expect(zones.spec.version == 1)
    #expect(zones.spec.cameraId == "example-camera")
    #expect(zones.spec.frameSize == [1920, 1080])
    #expect(zones.spec.calibrationLandmarks.count == 3)
    #expect(zones.presentZones == Set(Zone.allCases))
}

@Test("Validates bounded alternative landmark appearances")
func validatesAlternativeLandmarkAppearances() throws {
    let base = try JSONDecoder().decode(ZoneSpec.self, from: Data(validJSON.utf8))
    let primary = try #require(base.calibrationLandmarks.first)
    let pixels = Data([8, 7, 6, 5, 4, 3, 2, 1, 0])
    let night = ZoneSpec.Landmark.TemplateVariant(
        id: "night",
        templateSize: [3, 3],
        templateAnchor: [1, 1],
        templateGrayBase64: pixels.base64EncodedString(),
        templateSha256: SceneZones.computeContentHash(data: pixels),
        nccMin: 0.55
    )
    let landmark = ZoneSpec.Landmark(
        name: primary.name,
        px: primary.px,
        templateSize: primary.templateSize,
        templateAnchor: primary.templateAnchor,
        templateGrayBase64: primary.templateGrayBase64,
        templateSha256: primary.templateSha256,
        nccMin: primary.nccMin,
        searchRadiusPx: primary.searchRadiusPx,
        templateVariants: [night]
    )
    var landmarks = base.calibrationLandmarks
    landmarks[0] = landmark
    let zones = try SceneZones(spec: validSpec(replacing: landmarks))
    #expect(zones.spec.calibrationLandmarks[0].templateVariants?.map(\.id) == ["night"])

    let duplicate = ZoneSpec.Landmark(
        name: primary.name,
        px: primary.px,
        templateSize: primary.templateSize,
        templateAnchor: primary.templateAnchor,
        templateGrayBase64: primary.templateGrayBase64,
        templateSha256: primary.templateSha256,
        nccMin: primary.nccMin,
        searchRadiusPx: primary.searchRadiusPx,
        templateVariants: [night, night]
    )
    landmarks[0] = duplicate
    #expect(throws: SceneZones.LoadError.self) {
        _ = try SceneZones(spec: validSpec(replacing: landmarks))
    }
}

@Test("Automatic recovery is explicit and search bounds must cover it")
func automaticRecoveryContractValidation() throws {
    let policy = """
    "max_scale_delta": 0.005,
    "automatic_recovery": {
      "enabled": true,
      "min_confident_landmarks": 3,
      "sustain_samples": 3,
      "max_displacement_px": 40,
      "max_rotation_degrees": 4,
      "max_scale_delta": 0.08,
      "max_residual_px": 6
    }
    """
    let enabled = validJSON
        .replacingOccurrences(of: "\"max_scale_delta\": 0.005", with: policy)
        .replacingOccurrences(of: "\"search_radius_px\":10", with: "\"search_radius_px\":50")
    let zones = try SceneZones.load(fromJSON: enabled)
    #expect(zones.spec.calibration.automaticRecovery?.enabled == true)

    let undersizedSearch = enabled.replacingOccurrences(
        of: "\"search_radius_px\":50",
        with: "\"search_radius_px\":20"
    )
    do {
        _ = try SceneZones.load(fromJSON: undersizedSearch)
        Issue.record("expected automatic-recovery search bound rejection")
    } catch let SceneZones.LoadError.invalidLandmark(_, reason) {
        #expect(reason.contains("automatic_recovery.max_displacement_px"))
    } catch {
        Issue.record("unexpected error: \(error)")
    }
}

@Test("Rejects unknown zone names with LoadError.unknownZone")
func rejectsUnknownZoneName() {
    let bad = """
    {\(validContractFields),"version":1,"camera_id":"x","frame_size":[1920,1080],
     "zones":{"backyard_zone":{"polygon":[[0,0],[10,0],[10,10]]}}}
    """
    do {
        _ = try SceneZones.load(fromJSON: bad)
        Issue.record("expected LoadError.unknownZone")
    } catch let SceneZones.LoadError.unknownZone(name) {
        #expect(name == "backyard_zone")
    } catch {
        Issue.record("unexpected error: \(error)")
    }
}

@Test("Rejects polygon with fewer than 3 vertices")
func rejectsTooFewVertices() {
    let bad = """
    {\(validContractFields),"version":1,"camera_id":"x","frame_size":[1920,1080],
     "zones":{"motorcycle_zone":{"polygon":[[0,0],[10,0]]}}}
    """
    do {
        _ = try SceneZones.load(fromJSON: bad)
        Issue.record("expected LoadError.invalidPolygon")
    } catch let SceneZones.LoadError.invalidPolygon(zone, _) {
        #expect(zone == .motorcycle)
    } catch {
        Issue.record("unexpected error: \(error)")
    }
}

@Test("Rejects vertex with wrong coordinate count")
func rejectsMalformedVertex() {
    let bad = """
    {\(validContractFields),"version":1,"camera_id":"x","frame_size":[1920,1080],
     "zones":{"sidewalk_zone":{"polygon":[[0,0,0],[10,0],[10,10]]}}}
    """
    do {
        _ = try SceneZones.load(fromJSON: bad)
        Issue.record("expected LoadError.invalidPolygon")
    } catch let SceneZones.LoadError.invalidPolygon(zone, reason) {
        #expect(zone == .sidewalk)
        #expect(reason.contains("vertex"))
    } catch {
        Issue.record("unexpected error: \(error)")
    }
}

@Test("Rejects nonnumeric, repeated, zero-area, and self-intersecting polygons")
func rejectsInvalidPolygonGeometry() {
    let polygons = [
        "[[\"0\",0],[10,0],[10,10]]",
        "[[0,0],[10,0],[0,0],[0,10]]",
        "[[0,0],[10,10],[20,20]]",
        "[[0,0],[20,20],[0,20],[20,0]]",
    ]
    for polygon in polygons {
        let bad = """
        {\(validContractFields),"version":1,"camera_id":"x","frame_size":[1920,1080],
         "zones":{"motorcycle_zone":{"polygon":\(polygon)}}}
        """
        #expect(throws: (any Error).self) {
            _ = try SceneZones.load(fromJSON: bad)
        }
    }
}

@Test("Rejects extreme finite landmark search work")
func rejectsExtremeLandmarkSearchRadius() {
    let bad = validJSON.replacingOccurrences(of: "\"search_radius_px\":10", with: "\"search_radius_px\":1e308")
    do {
        _ = try SceneZones.load(fromJSON: bad)
        Issue.record("expected invalid landmark search radius")
    } catch let SceneZones.LoadError.invalidLandmark(_, reason) {
        #expect(reason.contains("search_radius_px"))
    } catch {
        Issue.record("unexpected error: \(error)")
    }
}

@Test("Rejects too many calibration landmarks")
func rejectsTooManyCalibrationLandmarks() throws {
    let base = try JSONDecoder().decode(ZoneSpec.self, from: Data(validJSON.utf8))
    let template = try #require(base.calibrationLandmarks.first)
    let landmarks = (0...SceneZones.maximumCalibrationLandmarks).map { index in
        ZoneSpec.Landmark(
            name: "anchor_\(index)", px: template.px,
            templateSize: template.templateSize, templateAnchor: template.templateAnchor,
            templateGrayBase64: template.templateGrayBase64, templateSha256: template.templateSha256,
            nccMin: template.nccMin, searchRadiusPx: template.searchRadiusPx
        )
    }
    #expect(throws: SceneZones.LoadError.self) {
        _ = try SceneZones(spec: validSpec(replacing: landmarks))
    }
}

@Test("Rejects aggregate landmark matching work above the global budget")
func rejectsAggregateLandmarkMatchWork() throws {
    let base = try JSONDecoder().decode(ZoneSpec.self, from: Data(validJSON.utf8))
    let bytes = Data((0..<(64 * 64)).map { UInt8($0 % 251) })
    let expensive = ZoneSpec.Landmark(
        name: "expensive_anchor", px: [960, 540], templateSize: [64, 64],
        templateAnchor: [31, 31], templateGrayBase64: bytes.base64EncodedString(),
        templateSha256: SceneZones.computeContentHash(data: bytes), nccMin: 0.55,
        searchRadiusPx: 192
    )
    var landmarks = base.calibrationLandmarks
    landmarks[0] = expensive
    do {
        _ = try SceneZones(spec: validSpec(replacing: landmarks))
        Issue.record("expected aggregate landmark match work rejection")
    } catch let SceneZones.LoadError.invalidLandmark(_, reason) {
        #expect(reason.contains("aggregate landmark match work"))
    }
}

@Test("Rejects zero-energy landmark templates")
func rejectsZeroEnergyLandmarkTemplate() throws {
    let base = try JSONDecoder().decode(ZoneSpec.self, from: Data(validJSON.utf8))
    let bytes = Data(repeating: 0, count: 9)
    let flat = ZoneSpec.Landmark(
        name: "flat_anchor", px: [960, 540], templateSize: [3, 3],
        templateAnchor: [1, 1], templateGrayBase64: bytes.base64EncodedString(),
        templateSha256: SceneZones.computeContentHash(data: bytes), nccMin: 0.55,
        searchRadiusPx: 10
    )
    var landmarks = base.calibrationLandmarks
    landmarks[0] = flat
    do {
        _ = try SceneZones(spec: validSpec(replacing: landmarks))
        Issue.record("expected zero-energy landmark rejection")
    } catch let SceneZones.LoadError.invalidLandmark(_, reason) {
        #expect(reason.contains("non-zero intensity variance"))
    }
}

@Test("Rejects malformed frame_size")
func rejectsMalformedFrameSize() {
    let bad = """
    {\(validContractFields),"version":1,"camera_id":"x","frame_size":[1920],
     "zones":{}}
    """
    do {
        _ = try SceneZones.load(fromJSON: bad)
        Issue.record("expected LoadError.invalidFrameSize")
    } catch let SceneZones.LoadError.invalidFrameSize(size) {
        #expect(size == [1920])
    } catch {
        Issue.record("unexpected error: \(error)")
    }
}

@Test("Rejects a calibration tap with a different aspect ratio")
func rejectsNonProportionalCalibrationTap() {
    let bad = validJSON.replacingOccurrences(
        of: "\"tap_size\": [320, 180]",
        with: "\"tap_size\": [320, 200]"
    )
    do {
        _ = try SceneZones.load(fromJSON: bad)
        Issue.record("expected mismatched calibration aspect ratio rejection")
    } catch let SceneZones.LoadError.invalidCalibration(reason) {
        #expect(reason.contains("aspect ratio"))
    } catch {
        Issue.record("unexpected error: \(error)")
    }
}

@Test("Rejects non-UTF8 inline JSON")
func rejectsNonUTF8() {
    // A string with a single invalid surrogate is impossible in Swift String,
    // so simulate by passing intentionally malformed JSON content instead.
    let bad = "{\"this is not valid JSON"
    do {
        _ = try SceneZones.load(fromJSON: bad)
        Issue.record("expected LoadError.decode")
    } catch SceneZones.LoadError.decode {
        // expected
    } catch {
        Issue.record("unexpected error: \(error)")
    }
}

@Test("File loader propagates fileRead error for missing path")
func fileLoaderMissingPath() {
    do {
        _ = try SceneZones.load(fromFile: "/tmp/does-not-exist-zones-\(UUID().uuidString).json")
        Issue.record("expected LoadError.fileRead")
    } catch let SceneZones.LoadError.fileRead(path, _) {
        #expect(path.contains("does-not-exist-zones"))
    } catch {
        Issue.record("unexpected error: \(error)")
    }
}

@Test("File loader successfully reads a written-out fixture")
func fileLoaderReadsRoundtrip() throws {
    let dir = FileManager.default.temporaryDirectory
    let url = dir.appendingPathComponent("scene-zones-\(UUID().uuidString).json")
    try validJSON.write(to: url, atomically: true, encoding: .utf8)
    defer { try? FileManager.default.removeItem(at: url) }
    let zones = try SceneZones.load(fromFile: url.path)
    #expect(zones.presentZones.contains(.driveway))
}

// MARK: - Footpoint membership

@Test("Footpoint inside motorcycle_zone resolves to that zone alone")
func footpointInsideMotorcycleZone() throws {
    let zones = try loadValidFixture()
    // Motorcycle zone is [100,800]-[300,1000]; pick a point well inside.
    let pt = PixelPoint(x: 200, y: 900)
    let result = zones.zoneMembership(forFootpoint: pt)
    #expect(result == [.motorcycle, .motorcycleBuffer])  // buffer encloses motorcycle in fixture
}

@Test("Footpoint outside all polygons returns empty set")
func footpointOutsideAllZones() throws {
    let zones = try loadValidFixture()
    // Top-left corner is outside every authored polygon in our fixture.
    let pt = PixelPoint(x: 5, y: 5)
    #expect(zones.zoneMembership(forFootpoint: pt).isEmpty)
}

@Test("Footpoint in driveway resolves to all overlapping authored zones")
func footpointDrivewayNotGarage() throws {
    let zones = try loadValidFixture()
    // Driveway: [600,400]-[1300,900]; pick a point in driveway but outside
    // garage_threshold ([800,300]-[1100,500]).
    let pt = PixelPoint(x: 1200, y: 700)
    let result = zones.zoneMembership(forFootpoint: pt)
    #expect(result == [.driveway, .streetIgnore])
}

@Test("Footpoint in garage_threshold also lands in driveway (overlap is allowed)")
func footpointDrivewayAndGarage() throws {
    let zones = try loadValidFixture()
    // [900,450] is in driveway AND in garage_threshold (which extends 300-500 in y).
    let pt = PixelPoint(x: 900, y: 450)
    let result = zones.zoneMembership(forFootpoint: pt)
    #expect(result == [.driveway, .garageThreshold])
}

@Test("Footpoint helper computes bottom-center from a Detection-shaped bbox")
func footpointFromBbox() {
    // bbox: x=100, y=200, w=40, h=80 -> footpoint = (120, 280)
    let pt = PixelPoint.footpoint(x: 100, y: 200, width: 40, height: 80)
    #expect(pt.x == 120)
    #expect(pt.y == 280)
}

@Test("Convenience overload for bbox routes through footpoint")
func zoneMembershipFromBbox() throws {
    let zones = try loadValidFixture()
    // Person bbox in the curb_bin_zone: x=500 y=900 w=100 h=100 -> footpoint (550, 1000).
    // curb_bin_zone is [400,950]-[700,1050] so 1000 sits inside.
    let result = zones.zoneMembership(forBbox: 500, y: 900, width: 100, height: 100)
    #expect(result.contains(.curbBin))
}

@Test("Polygon accessor returns vertices for a present zone, nil for absent")
func polygonAccessor() throws {
    let zones = try loadValidFixture()
    let polygon = zones.polygon(for: .driveway)
    #expect(polygon?.count == 4)
    // Build a partial spec that omits curb_bin_zone to verify nil.
    let partialJSON = """
    {\(validContractFields),"version":1,"camera_id":"x","frame_size":[1920,1080],
     "zones":{"sidewalk_zone":{"polygon":[[0,0],[10,0],[10,10]]}}}
    """
    let partial = try SceneZones.load(fromJSON: partialJSON)
    #expect(partial.polygon(for: .curbBin) == nil)
}

// MARK: - Point-in-polygon edge cases

@Test("Concave polygon classifies inside/outside correctly")
func pointInConcavePolygon() {
    // L-shaped polygon: outer boundary plus a notch.
    let l: [PixelPoint] = [
        PixelPoint(x: 0, y: 0),
        PixelPoint(x: 100, y: 0),
        PixelPoint(x: 100, y: 50),
        PixelPoint(x: 50, y: 50),
        PixelPoint(x: 50, y: 100),
        PixelPoint(x: 0, y: 100),
    ]
    // (25, 75) lies inside the L's vertical leg.
    #expect(SceneZones.pointInPolygon(PixelPoint(x: 25, y: 75), polygon: l))
    // (75, 75) lies in the notch — outside.
    #expect(!SceneZones.pointInPolygon(PixelPoint(x: 75, y: 75), polygon: l))
}

@Test("Degenerate polygon with <3 vertices returns false")
func pointInDegeneratePolygon() {
    let line: [PixelPoint] = [PixelPoint(x: 0, y: 0), PixelPoint(x: 10, y: 10)]
    #expect(!SceneZones.pointInPolygon(PixelPoint(x: 5, y: 5), polygon: line))
}

// MARK: - Calibration hash

@Test("Content hash is stable for the same exact bytes")
func contentHashStable() throws {
    let zones1 = try loadValidFixture()
    let zones2 = try loadValidFixture()
    #expect(zones1.calibrationHash == zones2.calibrationHash)
    #expect(zones1.calibrationHash.count == 64) // SHA256 hex
}

@Test("Content hash changes when semantically equivalent bytes change")
func contentHashTracksExactBytes() throws {
    let zones1 = try loadValidFixture()
    let zones2 = try SceneZones.load(fromJSON: validJSON + "\n")
    #expect(zones1.calibrationHash != zones2.calibrationHash)
}

@Test("Calibration hash differs when a polygon vertex moves")
func calibrationHashChangesOnMutation() throws {
    let zones1 = try loadValidFixture()
    let mutated = validJSON.replacingOccurrences(
        of: "[100,800]",
        with: "[101,800]"
    )
    let zones2 = try SceneZones.load(fromJSON: mutated)
    #expect(zones1.calibrationHash != zones2.calibrationHash)
}

@Test("Calibration hash differs when calibration_landmarks change")
func calibrationHashChangesOnLandmarkMove() throws {
    let zones1 = try loadValidFixture()
    let mutated = validJSON.replacingOccurrences(of: "[400, 300]", with: "[401, 300]")
    let zones2 = try SceneZones.load(fromJSON: mutated)
    #expect(zones1.calibrationHash != zones2.calibrationHash)
}

@Test("Store hot reload requires a newer revision when bytes change")
func storeRequiresMonotonicRevision() throws {
    let dir = FileManager.default.temporaryDirectory
    let url = dir.appendingPathComponent("scene-zones-store-\(UUID().uuidString).json")
    try validJSON.write(to: url, atomically: true, encoding: .utf8)
    defer { try? FileManager.default.removeItem(at: url) }

    let store = try SceneZonesStore(path: url.path)
    let original = store.acknowledgement()
    #expect(original.revision == 1)

    try (validJSON + "\n").write(to: url, atomically: true, encoding: .utf8)
    do {
        _ = try store.reload()
        Issue.record("expected non-monotonic revision rejection")
    } catch let SceneZonesStore.ReloadError.nonMonotonicRevision(current, proposed) {
        #expect(current == 1)
        #expect(proposed == 1)
    } catch {
        Issue.record("unexpected error: \(error)")
    }
    #expect(store.acknowledgement() == original)

    let revision2 = validJSON.replacingOccurrences(of: "\"revision\": 1", with: "\"revision\": 2")
    try revision2.write(to: url, atomically: true, encoding: .utf8)
    let updated = try store.reload()
    #expect(updated.revision == 2)
    #expect(updated.contentSha256 != original.contentSha256)
}

@Test("Checked-in example ZoneSpec validates")
func exampleZoneSpecValidates() throws {
    let testFile = URL(fileURLWithPath: #filePath)
    let packageRoot = testFile
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    let example = try SceneZones.load(
        fromFile: packageRoot.appendingPathComponent("scene-zones/example.json").path
    )
    #expect(example.spec.revision == 1)
    #expect(example.spec.frameSize == [1920, 1080])
    #expect(example.spec.calibrationLandmarks.count == 4)
    #expect(example.spec.calibrationLandmarks.allSatisfy { $0.templateSize == [16, 16] })
}

// MARK: - Env-var loading precedence

@Test("loadFromEnv prefers SCENE_ZONES_PATH when both set")
func envPathBeatsInline() throws {
    let dir = FileManager.default.temporaryDirectory
    let url = dir.appendingPathComponent("envpath-\(UUID().uuidString).json")
    try validJSON.write(to: url, atomically: true, encoding: .utf8)
    defer { try? FileManager.default.removeItem(at: url) }

    // Inline JSON with a different camera_id so we can detect which path won.
    let inlineJSON = validJSON.replacingOccurrences(
        of: "example-camera",
        with: "INLINE-FALLBACK"
    )

    let env = [
        "SCENE_ZONES_PATH": url.path,
        "SCENE_ZONES_JSON": inlineJSON,
    ]
    let zones = try SceneZones.loadFromEnv(environment: env)
    #expect(zones.spec.cameraId == "example-camera")
}

@Test("loadFromEnv falls back to SCENE_ZONES_JSON when path is unset")
func envInlineFallback() throws {
    let env = ["SCENE_ZONES_JSON": validJSON]
    let zones = try SceneZones.loadFromEnv(environment: env)
    #expect(zones.spec.cameraId == "example-camera")
}

@Test("loadFromEnv ignores empty path and uses inline fallback")
func envEmptyPathFallback() throws {
    let env = [
        "SCENE_ZONES_PATH": "",
        "SCENE_ZONES_JSON": validJSON,
    ]
    let zones = try SceneZones.loadFromEnv(environment: env)
    #expect(zones.presentZones == Set(Zone.allCases))
}

@Test("loadFromEnv throws when neither variable is set")
func envMissingBoth() {
    do {
        _ = try SceneZones.loadFromEnv(environment: [:])
        Issue.record("expected LoadError.missingEnv")
    } catch SceneZones.LoadError.missingEnv {
        // expected
    } catch {
        Issue.record("unexpected error: \(error)")
    }
}

// MARK: - Zone enum

@Test("Zone covers exactly the 9 schema zones")
func zoneCoverage() {
    let expected: Set<String> = [
        "motorcycle_zone", "motorcycle_buffer_zone", "sidewalk_zone",
        "street_ignore_zone", "driveway_zone", "garage_threshold_zone",
        "bin_storage_zone", "curb_bin_zone", "package_drop_zone",
    ]
    let actual = Set(Zone.allCases.map(\.rawValue))
    #expect(actual == expected)
}
