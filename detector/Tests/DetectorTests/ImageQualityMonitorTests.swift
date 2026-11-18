import Foundation
import Testing
@testable import DetectorCore

private func qualityZones(revision: Int = 1) throws -> SceneZones {
    let template = Data([0, 20, 40, 60, 100, 140, 180, 220, 255])
    let templateBase64 = template.base64EncodedString()
    let templateSHA = SceneZones.computeContentHash(data: template)
    let landmarks = (0..<3).map { index in
        """
        {"name":"anchor_\(index)","px":[\(6 + index * 12),6],"template_size":[3,3],"template_anchor":[1,1],"template_gray_b64":"\(templateBase64)","template_sha256":"\(templateSHA)","ncc_min":0.8,"search_radius_px":3}
        """
    }.joined(separator: ",")
    let json = """
    {
      "schema":"swift-edge-vision.zone-spec/v1","revision":\(revision),"version":1,
      "camera_id":"quality-test","frame_size":[40,30],
      "calibration":{"reference_captured_at":"2026-09-04T00:00:00Z","reference_image_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","tap_size":[40,30],"min_confident_landmarks":3,"small_translation_max_px":2,"large_translation_px":5,"sustain_samples":3,"max_rotation_degrees":0.5,"max_scale_delta":0.01},
      "calibration_landmarks":[\(landmarks)],
      "zones":{
        "motorcycle_buffer_zone":{"polygon":[[4,4],[36,4],[36,28],[4,28]]},
        "motorcycle_zone":{"polygon":[[13,8],[27,8],[27,27],[13,27]]}
      }
    }
    """
    return try SceneZones.load(fromJSON: json)
}

private func productionSizedQualityZones() throws -> SceneZones {
    let template = Data([0, 20, 40, 60, 100, 140, 180, 220, 255])
    let templateBase64 = template.base64EncodedString()
    let templateSHA = SceneZones.computeContentHash(data: template)
    let landmarks = (0..<3).map { index in
        """
        {"name":"anchor_\(index)","px":[\(20 + index * 80),20],"template_size":[3,3],"template_anchor":[1,1],"template_gray_b64":"\(templateBase64)","template_sha256":"\(templateSHA)","ncc_min":0.8,"search_radius_px":3}
        """
    }.joined(separator: ",")
    let json = """
    {
      "schema":"swift-edge-vision.zone-spec/v1","revision":1,"version":1,
      "camera_id":"quality-production-footprint-test","frame_size":[320,180],
      "calibration":{"reference_captured_at":"2026-09-04T00:00:00Z","reference_image_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","tap_size":[320,180],"min_confident_landmarks":3,"small_translation_max_px":2,"large_translation_px":5,"sustain_samples":3,"max_rotation_degrees":0.5,"max_scale_delta":0.01},
      "calibration_landmarks":[\(landmarks)],
      "zones":{
        "motorcycle_buffer_zone":{"polygon":[[120,70],[161,70],[161,110],[120,110]]},
        "motorcycle_zone":{"polygon":[[126,74],[155,74],[155,108],[126,108]]}
      }
    }
    """
    return try SceneZones.load(fromJSON: json)
}

private func productionSizedQualityFrame(
    foregroundRect: (x: Range<Int>, y: Range<Int>)? = nil
) -> SceneLumaFrame {
    let width = 320
    let height = 180
    let pixels = (0..<(width * height)).map { index -> UInt8 in
        let x = index % width
        let y = index / width
        let signedPattern = ((x * 17 + y * 13) % 61) - 30
        return UInt8(clamping: 120 + signedPattern)
    }
    var mask = [UInt8](repeating: 0, count: width * height)
    if let foregroundRect {
        for y in foregroundRect.y {
            for x in foregroundRect.x {
                mask[y * width + x] = 1
            }
        }
    }
    return SceneLumaFrame(
        width: width,
        height: height,
        pixels: pixels,
        monotonicSeconds: 1,
        foregroundFraction: Double(mask.count(where: { $0 == 1 })) / Double(mask.count),
        foregroundMask: mask
    )
}

private func qualityFrame(
    base: Int,
    amplitude: Int,
    foregroundFraction: Double = 0,
    foregroundMask: [UInt8]? = nil,
    monotonic: Double = 1
) -> SceneLumaFrame {
    let pixels = (0..<(40 * 30)).map { index -> UInt8 in
        let x = index % 40
        let y = index / 40
        let signedPattern = ((x * 17 + y * 13) % 61) - 30
        return UInt8(clamping: base + signedPattern * amplitude / 30)
    }
    let defaultForegroundCount = Int((foregroundFraction * Double(40 * 30)).rounded())
    let mask = foregroundMask ?? (0..<(40 * 30)).map {
        $0 < defaultForegroundCount ? UInt8(1) : UInt8(0)
    }
    return SceneLumaFrame(
        width: 40,
        height: 30,
        pixels: pixels,
        monotonicSeconds: monotonic,
        foregroundFraction: foregroundFraction,
        foregroundMask: mask
    )
}

private func flattened(_ frame: SceneLumaFrame, factor: Double, monotonic: Double) -> SceneLumaFrame {
    let median = 120.0
    return SceneLumaFrame(
        width: frame.width,
        height: frame.height,
        pixels: frame.pixels.map {
            UInt8(clamping: Int((median + (Double($0) - median) * factor).rounded()))
        },
        monotonicSeconds: monotonic,
        foregroundFraction: frame.foregroundFraction,
        foregroundMask: frame.foregroundMask
    )
}

private func reflection(_ frame: SceneLumaFrame, monotonic: Double) -> SceneLumaFrame {
    var pixels = frame.pixels
    for y in 4..<28 {
        for x in 4..<14 {
            pixels[y * 40 + x] = 245
        }
    }
    return SceneLumaFrame(
        width: frame.width,
        height: frame.height,
        pixels: pixels,
        monotonicSeconds: monotonic,
        foregroundFraction: frame.foregroundFraction,
        foregroundMask: frame.foregroundMask
    )
}

private func qualityProfiles(zones: SceneZones) throws -> ImageQualityProfileSet {
    let dayFrame = qualityFrame(base: 120, amplitude: 30)
    let nightFrame = qualityFrame(base: 65, amplitude: 18)
    let day = try #require(ImageQualityMonitor.referenceProfile(from: dayFrame, zones: zones))
    let night = try #require(ImageQualityMonitor.referenceProfile(from: nightFrame, zones: zones))
    return ImageQualityProfileSet(
        cameraID: zones.spec.cameraId,
        zoneSpecSHA256: zones.calibrationHash,
        tapWidth: 40,
        tapHeight: 30,
        day: day,
        night: night
    )
}

@Test("clear day and night use clean profiles without a brightness-only false alarm")
func qualityClearDayAndNight() async throws {
    let zones = try qualityZones()
    let monitor = ImageQualityMonitor(zones: zones, profiles: try qualityProfiles(zones: zones))

    let day = await monitor.evaluate(
        qualityFrame(base: 120, amplitude: 30),
        globalChange: false,
        sampledAtUnixSeconds: 1
    )
    #expect(day.level == .good)
    #expect(day.reason == .clear)
    #expect(day.profile == "day")

    let night = await monitor.evaluate(
        qualityFrame(base: 65, amplitude: 18, monotonic: 2),
        globalChange: false,
        sampledAtUnixSeconds: 2
    )
    #expect(night.level == .good)
    #expect(night.profile == "night")
}

@Test("fog-like detail collapse enters unusable only after hysteresis")
func qualityFogHysteresis() async throws {
    let zones = try qualityZones()
    let clear = qualityFrame(base: 120, amplitude: 30)
    let monitor = ImageQualityMonitor(zones: zones, profiles: try qualityProfiles(zones: zones))
    _ = await monitor.evaluate(clear, globalChange: false, sampledAtUnixSeconds: 1)

    for sample in 1...3 {
        let snapshot = await monitor.evaluate(
            flattened(clear, factor: 0.20, monotonic: Double(sample + 1)),
            globalChange: false,
            sampledAtUnixSeconds: Double(sample + 1)
        )
        #expect(snapshot.level != .unusable)
    }
    let unusable = await monitor.evaluate(
        flattened(clear, factor: 0.20, monotonic: 5),
        globalChange: false,
        sampledAtUnixSeconds: 5
    )
    #expect(unusable.level == .unusable)
    #expect(unusable.reason == .possibleFogOrCondensation)
}

@Test("severe darkness uses the shorter two-sample entry threshold")
func qualityDarkHysteresis() async throws {
    let zones = try qualityZones()
    let monitor = ImageQualityMonitor(zones: zones, profiles: try qualityProfiles(zones: zones))
    let dark = SceneLumaFrame(
        width: 40,
        height: 30,
        pixels: [UInt8](repeating: 16, count: 40 * 30),
        monotonicSeconds: 1,
        foregroundMask: [UInt8](repeating: 0, count: 40 * 30)
    )
    let first = await monitor.evaluate(dark, globalChange: false, sampledAtUnixSeconds: 1)
    #expect(first.level != .unusable)
    let second = await monitor.evaluate(dark, globalChange: false, sampledAtUnixSeconds: 2)
    #expect(second.level == .unusable)
    #expect(second.reason == .tooDarkToVerify)
}

@Test("bright reflection remains warning-only and uses an honest possible-cause label")
func qualityReflectionIsDegraded() async throws {
    let zones = try qualityZones()
    let clear = qualityFrame(base: 120, amplitude: 30)
    let monitor = ImageQualityMonitor(zones: zones, profiles: try qualityProfiles(zones: zones))
    var snapshot = await monitor.evaluate(clear, globalChange: false, sampledAtUnixSeconds: 1)
    for sample in 2...4 {
        snapshot = await monitor.evaluate(
            reflection(clear, monotonic: Double(sample)),
            globalChange: false,
            sampledAtUnixSeconds: Double(sample)
        )
    }
    #expect(snapshot.level == .degraded)
    #expect(snapshot.reason == .possibleReflectionOrGlare)
}

@Test("global change and large foreground inhibit decisions and reset candidate streaks")
func qualityInhibitions() async throws {
    let zones = try qualityZones()
    let clear = qualityFrame(base: 120, amplitude: 30)
    let fog = flattened(clear, factor: 0.20, monotonic: 2)
    let monitor = ImageQualityMonitor(zones: zones, profiles: try qualityProfiles(zones: zones))
    _ = await monitor.evaluate(fog, globalChange: false, sampledAtUnixSeconds: 1)
    _ = await monitor.evaluate(fog, globalChange: false, sampledAtUnixSeconds: 2)

    let global = await monitor.evaluate(fog, globalChange: true, sampledAtUnixSeconds: 3)
    #expect(global.level == .good)
    #expect(global.reason == .sampleInhibitedGlobalChange)

    let foreground = await monitor.evaluate(
        qualityFrame(base: 120, amplitude: 30, foregroundFraction: 0.50, monotonic: 4),
        globalChange: false,
        sampledAtUnixSeconds: 4
    )
    #expect(foreground.level == .good)
    #expect(foreground.reason == .sampleInhibitedForeground)

    for sample in 5...7 {
        let pending = await monitor.evaluate(
            flattened(clear, factor: 0.20, monotonic: Double(sample)),
            globalChange: false,
            sampledAtUnixSeconds: Double(sample)
        )
        #expect(pending.level != .unusable)
    }
}

@Test("critical-region foreground inhibits at small whole-frame occupancy; equivalent outside motion does not")
func qualityUsesCriticalRegionForeground() async throws {
    let zones = try productionSizedQualityZones()
    let referenceFrame = productionSizedQualityFrame()
    let reference = try #require(ImageQualityMonitor.referenceProfile(
        from: referenceFrame,
        zones: zones
    ))
    let profiles = ImageQualityProfileSet(
        cameraID: zones.spec.cameraId,
        zoneSpecSHA256: zones.calibrationHash,
        tapWidth: 320,
        tapHeight: 180,
        day: reference,
        night: reference
    )

    let inside = productionSizedQualityFrame(
        foregroundRect: (x: 120..<161, y: 70..<110)
    )
    let insideMonitor = ImageQualityMonitor(zones: zones, profiles: profiles)
    let inhibited = await insideMonitor.evaluate(
        inside,
        globalChange: false,
        sampledAtUnixSeconds: 1
    )
    #expect(abs(inside.foregroundFraction - (1_640.0 / 57_600.0)) < 1e-12)
    #expect(inhibited.reason == .sampleInhibitedForeground)
    #expect(inhibited.wholeFrameForegroundFraction == inside.foregroundFraction)
    #expect(inhibited.criticalRegionForegroundFraction == 1)

    let outside = productionSizedQualityFrame(
        foregroundRect: (x: 0..<41, y: 0..<40)
    )
    let outsideMonitor = ImageQualityMonitor(zones: zones, profiles: profiles)
    let accepted = await outsideMonitor.evaluate(
        outside,
        globalChange: false,
        sampledAtUnixSeconds: 1
    )
    #expect(outside.foregroundFraction == inside.foregroundFraction)
    #expect(accepted.reason == .clear)
    #expect(accepted.criticalRegionForegroundFraction == 0)
}

@Test("critical foreground threshold is inclusive at 0.350")
func qualityCriticalForegroundBoundary() async throws {
    let zones = try qualityZones()
    let profiles = try qualityProfiles(zones: zones)
    let frame = qualityFrame(base: 120, amplitude: 30)
    let belowMonitor = ImageQualityMonitor(zones: zones, profiles: profiles)
    let below = await belowMonitor.evaluateQualified(
        frame,
        globalChange: false,
        criticalRegionForegroundFraction: 0.349,
        sampledAtUnixSeconds: 1
    )
    #expect(below.reason == .clear)

    let boundaryMonitor = ImageQualityMonitor(zones: zones, profiles: profiles)
    let boundary = await boundaryMonitor.evaluateQualified(
        frame,
        globalChange: false,
        criticalRegionForegroundFraction: 0.350,
        sampledAtUnixSeconds: 1
    )
    #expect(boundary.reason == .sampleInhibitedForeground)
    #expect(boundary.criticalRegionForegroundFraction == 0.350)
}

@Test("missing and malformed foreground masks fail closed")
func qualityForegroundEvidenceFailsClosed() async throws {
    let zones = try qualityZones()
    let profiles = try qualityProfiles(zones: zones)
    let clear = qualityFrame(base: 120, amplitude: 30)
    let missing = SceneLumaFrame(
        width: clear.width,
        height: clear.height,
        pixels: clear.pixels,
        monotonicSeconds: 1,
        foregroundFraction: 0
    )
    let short = SceneLumaFrame(
        width: clear.width,
        height: clear.height,
        pixels: clear.pixels,
        monotonicSeconds: 2,
        foregroundFraction: 0,
        foregroundMask: [UInt8](repeating: 0, count: clear.pixels.count - 1)
    )
    var nonbinaryMask = [UInt8](repeating: 0, count: clear.pixels.count)
    nonbinaryMask[0] = 2
    let nonbinary = SceneLumaFrame(
        width: clear.width,
        height: clear.height,
        pixels: clear.pixels,
        monotonicSeconds: 3,
        foregroundFraction: 0,
        foregroundMask: nonbinaryMask
    )

    for frame in [missing, short, nonbinary] {
        let monitor = ImageQualityMonitor(zones: zones, profiles: profiles)
        let snapshot = await monitor.evaluate(
            frame,
            globalChange: false,
            sampledAtUnixSeconds: frame.monotonicSeconds
        )
        #expect(snapshot.level == .degraded)
        #expect(snapshot.reason == .sampleInhibitedForegroundEvidenceUnavailable)
        #expect(snapshot.criticalRegionForegroundFraction == nil)
    }
}

@Test("missing foreground evidence cannot downgrade an unusable observer")
func qualityForegroundEvidencePreservesUnusable() async throws {
    let zones = try qualityZones()
    let clear = qualityFrame(base: 120, amplitude: 30)
    let monitor = ImageQualityMonitor(zones: zones, profiles: try qualityProfiles(zones: zones))
    for sample in 1...4 {
        _ = await monitor.evaluate(
            flattened(clear, factor: 0.20, monotonic: Double(sample)),
            globalChange: false,
            sampledAtUnixSeconds: Double(sample)
        )
    }
    #expect(await monitor.snapshot().level == .unusable)

    let missing = SceneLumaFrame(
        width: clear.width,
        height: clear.height,
        pixels: clear.pixels,
        monotonicSeconds: 5,
        foregroundFraction: 0
    )
    let snapshot = await monitor.evaluate(
        missing,
        globalChange: false,
        sampledAtUnixSeconds: 5
    )
    #expect(snapshot.level == .unusable)
    #expect(snapshot.reason == .sampleInhibitedForegroundEvidenceUnavailable)
}

@Test("critical foreground inhibition resets pending image-quality hysteresis")
func qualityCriticalForegroundResetsHysteresis() async throws {
    let zones = try qualityZones()
    let clear = qualityFrame(base: 120, amplitude: 30)
    let fog = flattened(clear, factor: 0.20, monotonic: 1)
    let monitor = ImageQualityMonitor(zones: zones, profiles: try qualityProfiles(zones: zones))
    for sample in 1...3 {
        _ = await monitor.evaluate(
            flattened(fog, factor: 1, monotonic: Double(sample)),
            globalChange: false,
            sampledAtUnixSeconds: Double(sample)
        )
    }
    let foreground = qualityFrame(
        base: 120,
        amplitude: 30,
        foregroundFraction: 0.50,
        monotonic: 4
    )
    #expect(await monitor.evaluate(
        foreground,
        globalChange: false,
        sampledAtUnixSeconds: 4
    ).reason == .sampleInhibitedForeground)
    for sample in 5...7 {
        let pending = await monitor.evaluate(
            flattened(fog, factor: 1, monotonic: Double(sample)),
            globalChange: false,
            sampledAtUnixSeconds: Double(sample)
        )
        #expect(pending.level != .unusable)
    }
}

@Test("four clear samples recover an unusable observer")
func qualityRecoveryHysteresis() async throws {
    let zones = try qualityZones()
    let clear = qualityFrame(base: 120, amplitude: 30)
    let monitor = ImageQualityMonitor(zones: zones, profiles: try qualityProfiles(zones: zones))
    for sample in 1...4 {
        _ = await monitor.evaluate(
            flattened(clear, factor: 0.20, monotonic: Double(sample)),
            globalChange: false,
            sampledAtUnixSeconds: Double(sample)
        )
    }
    #expect(await monitor.snapshot().level == .unusable)
    for sample in 5...7 {
        let pending = await monitor.evaluate(
            clear,
            globalChange: false,
            sampledAtUnixSeconds: Double(sample)
        )
        #expect(pending.level == .unusable)
    }
    let recovered = await monitor.evaluate(
        clear,
        globalChange: false,
        sampledAtUnixSeconds: 8
    )
    #expect(recovered.level == .good)
    #expect(recovered.reason == .clear)
}

@Test("four degraded samples step an unusable observer down to degraded")
func qualityPartialRecoveryHysteresis() async throws {
    let zones = try qualityZones()
    let clear = qualityFrame(base: 120, amplitude: 30)
    let monitor = ImageQualityMonitor(zones: zones, profiles: try qualityProfiles(zones: zones))
    for sample in 1...4 {
        _ = await monitor.evaluate(
            flattened(clear, factor: 0.20, monotonic: Double(sample)),
            globalChange: false,
            sampledAtUnixSeconds: Double(sample)
        )
    }
    #expect(await monitor.snapshot().level == .unusable)
    for sample in 5...7 {
        let pending = await monitor.evaluate(
            reflection(clear, monotonic: Double(sample)),
            globalChange: false,
            sampledAtUnixSeconds: Double(sample)
        )
        #expect(pending.level == .unusable)
    }
    let recovered = await monitor.evaluate(
        reflection(clear, monotonic: 8),
        globalChange: false,
        sampledAtUnixSeconds: 8
    )
    #expect(recovered.level == .degraded)
    #expect(recovered.reason == .possibleReflectionOrGlare)
}

@Test("invalid exact-hash baseline inhibits classification")
func qualityInvalidBaseline() async throws {
    let zones = try qualityZones()
    let valid = try qualityProfiles(zones: zones)
    let invalid = ImageQualityProfileSet(
        cameraID: valid.cameraID,
        zoneSpecSHA256: String(repeating: "f", count: 64),
        tapWidth: valid.tapWidth,
        tapHeight: valid.tapHeight,
        day: valid.day,
        night: valid.night
    )
    let monitor = ImageQualityMonitor(zones: zones, profiles: invalid)
    let initial = await monitor.snapshot()
    #expect(initial.level == .degraded)
    #expect(initial.reason == .baselineMismatch)
    let evaluated = await monitor.evaluate(
        qualityFrame(base: 120, amplitude: 30),
        globalChange: false,
        sampledAtUnixSeconds: 1
    )
    #expect(evaluated.reason == .baselineMismatch)
}

@Test("wrong tap shape fails to degraded without changing geometry authority")
func qualityTapShapeMismatch() async throws {
    let zones = try qualityZones()
    let monitor = ImageQualityMonitor(zones: zones, profiles: try qualityProfiles(zones: zones))
    _ = await monitor.evaluate(
        qualityFrame(base: 120, amplitude: 30),
        globalChange: false,
        sampledAtUnixSeconds: 1
    )
    let malformed = SceneLumaFrame(
        width: 20,
        height: 20,
        pixels: [UInt8](repeating: 120, count: 400),
        monotonicSeconds: 2,
        foregroundMask: [UInt8](repeating: 0, count: 400)
    )
    let snapshot = await monitor.evaluate(
        malformed,
        globalChange: false,
        sampledAtUnixSeconds: 2
    )
    #expect(snapshot.level == .degraded)
    #expect(snapshot.reason == .tapShapeMismatch)
}

@Test("landmark consensus and image quality remain independent additive states")
func qualityDoesNotInferFromLandmarkConsensus() async throws {
    let zones = try qualityZones()
    let monitor = ImageQualityMonitor(zones: zones, profiles: try qualityProfiles(zones: zones))
    let quality = await monitor.evaluate(
        qualityFrame(base: 120, amplitude: 30),
        globalChange: false,
        sampledAtUnixSeconds: 1
    )
    let scene = SceneValiditySnapshot(
        level: .suspect,
        reason: "landmark_consensus_failed",
        zoneSpec: ZoneSpecAcknowledgement(zones),
        confidentLandmarks: 2,
        totalLandmarks: 3
    )
    let timing = FrameTiming(
        decodeMs: 0,
        streammuxMs: 0,
        inferenceMs: 0,
        preprocessMs: 0,
        postprocessMs: 0,
        ptsNs: 0,
        rtpTimestamp90k: 0,
        frameNum: 1
    )
    let json = DetectionFramePayloadEncoder.encode(
        DetectionFrame(detections: [], frameLatencyNs: 0, timing: timing),
        sceneValidity: scene,
        imageQuality: quality,
        timestampMs: 1
    )
    #expect(quality.level == .good)
    #expect(json.contains(#""scene_validity":{"#))
    #expect(json.contains(#""reason":"landmark_consensus_failed""#))
    #expect(json.contains(#""image_quality":{"#))
    #expect(json.contains(#""level":"good""#))
    #expect(!json.contains("fog"))
    #expect(!json.contains("moved"))
}

@Test("qualification reference aggregation uses component medians")
func qualityReferenceAggregation() throws {
    let zones = try qualityZones()
    let low = qualityFrame(base: 110, amplitude: 24)
    let middle = qualityFrame(base: 120, amplitude: 30)
    let high = qualityFrame(base: 130, amplitude: 36)
    let aggregate = try #require(ImageQualityMonitor.referenceProfile(
        from: [high, low, middle],
        zones: zones
    ))
    let middleReference = try #require(ImageQualityMonitor.referenceProfile(
        from: middle,
        zones: zones
    ))

    #expect(aggregate.medianLuma == middleReference.medianLuma)
    #expect(aggregate.tiles.map(\.id) == middleReference.tiles.map(\.id))
    #expect(aggregate.tiles.map(\.contrast) == middleReference.tiles.map(\.contrast))
    #expect(aggregate.tiles.map(\.gradient) == middleReference.tiles.map(\.gradient))
}

@Test("stateless qualification assessment shares production feature path")
func qualityAssessmentMatchesProductionCandidateFeatures() async throws {
    let zones = try qualityZones()
    let profiles = try qualityProfiles(zones: zones)
    let bad = flattened(qualityFrame(base: 120, amplitude: 30), factor: 0.20, monotonic: 2)
    let assessment = try #require(ImageQualityMonitor.assess(
        bad,
        zones: zones,
        profiles: profiles,
        criticalRegionForegroundFraction: 0
    ))
    let monitor = ImageQualityMonitor(zones: zones, profiles: profiles)
    let firstOperational = await monitor.evaluate(
        bad,
        globalChange: false,
        sampledAtUnixSeconds: 2
    )

    #expect(assessment.level == .unusable)
    #expect(assessment.reason == .possibleFogOrCondensation)
    #expect(firstOperational.level == .good)
    #expect(firstOperational.features == assessment.features)
}
