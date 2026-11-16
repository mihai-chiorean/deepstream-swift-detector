import Foundation
import Synchronization
import Testing
@testable import DetectorCore

private let validityTemplate: [UInt8] = [
    0, 31, 62, 93, 124, 155, 186,
    17, 55, 93, 131, 169, 207, 245,
    34, 79, 124, 169, 214, 8, 53,
    51, 103, 155, 207, 8, 60, 112,
    68, 127, 186, 245, 53, 112, 171,
    85, 151, 217, 32, 98, 164, 230,
    102, 175, 248, 70, 143, 216, 38,
]

private let validityAnchors: [(Double, Double)] = [
    (12, 10), (48, 10), (30, 24), (50, 38), (10, 35),
]

private func validityTemplateForAnchor(_ index: Int) -> [UInt8] {
    let mask = UInt8(index * 37)
    return validityTemplate.map { $0 ^ mask }
}

private func alternateValidityTemplateForAnchor(_ index: Int) -> [UInt8] {
    validityTemplateForAnchor(index).map { $0 ^ 0xff }
}

private final class RecheckRecorder: Sendable {
    private let countStorage = Mutex(0)

    var count: Int { countStorage.withLock { $0 } }

    func record() {
        countStorage.withLock { $0 += 1 }
    }
}

private func waitForCount(_ expected: Int, recorder: RecheckRecorder) async -> Bool {
    for _ in 0..<100 {
        if recorder.count == expected { return true }
        await Task.yield()
    }
    return recorder.count == expected
}

private func validityZones(
    revision: Int = 1,
    automaticRecovery: Bool = false,
    smallTranslationMaxPx: Int = 3,
    recoveryResidualPx: Int = 3,
    alternateAppearances: Bool = false
) throws -> SceneZones {
    let landmarks = validityAnchors.enumerated().map { index, point in
        let template = validityTemplateForAnchor(index)
        let data = Data(template)
        let base64 = data.base64EncodedString()
        let sha256 = SceneZones.computeContentHash(data: data)
        let variants: String
        if alternateAppearances {
            let alternate = Data(alternateValidityTemplateForAnchor(index))
            variants = """
            ,"template_variants":[{"id":"night","template_size":[7,7],"template_anchor":[3,3],"template_gray_b64":"\(alternate.base64EncodedString())","template_sha256":"\(SceneZones.computeContentHash(data: alternate))","ncc_min":0.9}]
            """
        } else {
            variants = ""
        }
        return """
        {"name":"anchor_\(index)","px":[\(Int(point.0)),\(Int(point.1))],"template_size":[7,7],"template_anchor":[3,3],"template_gray_b64":"\(base64)","template_sha256":"\(sha256)","ncc_min":0.9,"search_radius_px":15\(variants)}
        """
    }.joined(separator: ",")
    let json = """
    {
      "schema":"swift-edge-vision.zone-spec/v1","revision":\(revision),"version":1,
      "camera_id":"synthetic","frame_size":[64,48],
      "calibration":{"reference_captured_at":"2026-07-31T00:00:00Z","reference_image_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","tap_size":[64,48],"min_confident_landmarks":3,"small_translation_max_px":\(smallTranslationMaxPx),"large_translation_px":10,"sustain_samples":3,"max_rotation_degrees":0.5,"max_scale_delta":0.01\(automaticRecovery ? ",\"automatic_recovery\":{\"enabled\":true,\"min_confident_landmarks\":4,\"sustain_samples\":3,\"max_displacement_px\":15,\"max_rotation_degrees\":5,\"max_scale_delta\":0.1,\"max_residual_px\":\(recoveryResidualPx)}" : "")},
      "calibration_landmarks":[\(landmarks)],
      "zones":{"motorcycle_zone":{"polygon":[[1,1],[10,1],[10,10],[1,10]]}}
    }
    """
    return try SceneZones.load(fromJSON: json)
}

private func syntheticFrame(
    transform: (Double, Double) -> (Double, Double) = { ($0, $1) },
    offsets: [Int: (Double, Double)] = [:],
    omitting omittedAnchors: Set<Int> = [],
    brightness: Int = 0,
    alternateAppearance: Bool = false,
    monotonic: Double = 1
) -> SceneLumaFrame {
    var pixels = [UInt8](repeating: UInt8(clamping: brightness), count: 64 * 48)
    for (index, source) in validityAnchors.enumerated() {
        if omittedAnchors.contains(index) { continue }
        let template = alternateAppearance
            ? alternateValidityTemplateForAnchor(index)
            : validityTemplateForAnchor(index)
        let transformed = transform(source.0, source.1)
        let offset = offsets[index] ?? (0, 0)
        let target = (transformed.0 + offset.0, transformed.1 + offset.1)
        let left = Int(target.0.rounded()) - 3
        let top = Int(target.1.rounded()) - 3
        for y in 0..<7 {
            for x in 0..<7 {
                let value = Int(template[y * 7 + x]) + brightness
                pixels[(top + y) * 64 + left + x] = UInt8(clamping: value)
            }
        }
    }
    return SceneLumaFrame(width: 64, height: 48, pixels: pixels, monotonicSeconds: monotonic)
}

@Test("Alternative appearances match each physical landmark only once")
func registrationUsesOneAlternativeAppearancePerLandmark() async throws {
    let checker = SceneValidityChecker(zones: try validityZones(alternateAppearances: true))
    let daylight = await checker.evaluate(syntheticFrame())
    #expect(daylight.level == .valid)
    let daylightReport = await checker.registrationReport()
    #expect(daylightReport.landmarks.allSatisfy { $0.templateVariantID == "primary" })

    let night = await checker.evaluate(syntheticFrame(
        alternateAppearance: true,
        monotonic: 2
    ))
    #expect(night.level == .valid)
    #expect(night.confidentLandmarks == validityAnchors.count)
    #expect(night.totalLandmarks == validityAnchors.count)

    let report = await checker.registrationReport()
    #expect(report.landmarks.count == validityAnchors.count)
    #expect(report.landmarks.allSatisfy { $0.templateVariantID == "night" })

    let onePhysicalPoint = await checker.evaluate(syntheticFrame(
        omitting: Set(1..<validityAnchors.count),
        alternateAppearance: true,
        monotonic: 3
    ))
    #expect(onePhysicalPoint.level == .suspect)
    #expect(onePhysicalPoint.confidentLandmarks < 3)
    #expect(onePhysicalPoint.totalLandmarks == validityAnchors.count)
}

@Test("Registration tolerates exposure changes and auto-applies a small translation")
func registrationBrightnessAndSmallTranslation() async throws {
    let checker = SceneValidityChecker(zones: try validityZones())
    let reference = await checker.evaluate(syntheticFrame(brightness: 20))
    #expect(reference.level == .valid)

    let translated = await checker.evaluate(
        syntheticFrame(transform: { ($0 + 2, $1 + 1) }, brightness: 10, monotonic: 2)
    )
    #expect(translated.level == .valid)
    #expect(translated.reason == "small_translation_auto_applied")
    #expect(abs(translated.translationX - 2) < 0.5)
    #expect(abs(translated.translationY - 1) < 0.5)
}

@Test("Translation threshold uses bounded uncertainty hysteresis")
func translationThresholdUncertaintyHysteresis() {
    // Exact production soak evidence: the first sample is clearly below the
    // 6 px boundary, while the second sample's residual spans both sides.
    #expect(SceneValidityChecker.translationEvidence(
        magnitude: hypot(-0.50, -3.70), residual: 1.49, threshold: 6
    ) == .belowThreshold)
    #expect(SceneValidityChecker.translationEvidence(
        magnitude: hypot(-1.82, -6.58), residual: 2.27, threshold: 6
    ) == .boundaryAboveThreshold)

    // A clean physical move still crosses immediately; uncertainty does not
    // turn the configured boundary into a blanket threshold increase.
    #expect(SceneValidityChecker.translationEvidence(
        magnitude: 7, residual: 0.2, threshold: 6
    ) == .aboveThreshold)
}

@Test("Repeated boundary evidence fails closed while live jitter recovers")
func repeatedBoundaryEvidenceAdvancesSustainStreak() {
    let noisyLiveEvidence = SceneValidityChecker.translationEvidence(
        magnitude: hypot(-1.82, -6.58), residual: 2.27, threshold: 6
    )
    var progress = SceneValidityChecker.translationProgress(
        evidence: noisyLiveEvidence,
        currentLevel: .valid,
        currentStreak: 0,
        sustainSamples: 3
    )
    #expect(progress.level == .valid)
    #expect(progress.reason == "translation_boundary_hysteresis")
    #expect(progress.streak == 1)

    // The next live soak sample was clearly below the boundary, so the one
    // noisy result recovers immediately and clears its evidence streak.
    let recoveredLiveEvidence = SceneValidityChecker.translationEvidence(
        magnitude: hypot(-0.98, -4.55), residual: 1.95, threshold: 6
    )
    #expect(recoveredLiveEvidence == .boundaryBelowThreshold)
    progress = SceneValidityChecker.translationProgress(
        evidence: recoveredLiveEvidence,
        currentLevel: progress.level,
        currentStreak: progress.streak,
        sustainSamples: 3
    )
    #expect(progress.level == .valid)
    #expect(progress.reason == nil)
    #expect(progress.streak == 0)

    // A systematic 8.9 px estimate with the maximum usable 3 px residual
    // straddles the threshold. It may use hysteresis once, but not forever.
    let systematicBoundary = SceneValidityChecker.translationEvidence(
        magnitude: 8.9, residual: 3, threshold: 6
    )
    #expect(systematicBoundary == .boundaryAboveThreshold)
    progress = SceneValidityChecker.translationProgress(
        evidence: systematicBoundary,
        currentLevel: .valid,
        currentStreak: 0,
        sustainSamples: 3
    )
    #expect(progress.level == .valid)
    #expect(progress.streak == 1)
    progress = SceneValidityChecker.translationProgress(
        evidence: systematicBoundary,
        currentLevel: progress.level,
        currentStreak: progress.streak,
        sustainSamples: 3
    )
    #expect(progress.level == .suspect)
    #expect(progress.reason == "translation_boundary_requires_confirmation")
    #expect(progress.streak == 2)
    progress = SceneValidityChecker.translationProgress(
        evidence: systematicBoundary,
        currentLevel: progress.level,
        currentStreak: progress.streak,
        sustainSamples: 3
    )
    #expect(progress.level == .invalid)
    #expect(progress.reason == "sustained_translation_boundary_detected")
    #expect(progress.latchesInvalid)
}

@Test("Medium translation requires sustained evidence then latches invalid")
func sustainedTranslationLatches() async throws {
    let checker = SceneValidityChecker(zones: try validityZones())
    for sample in 1...2 {
        let snapshot = await checker.evaluate(
            syntheticFrame(transform: { ($0 + 5, $1) }, monotonic: Double(sample))
        )
        #expect(snapshot.level == .suspect)
        #expect(snapshot.displacementStreak == sample)
    }
    let invalid = await checker.evaluate(
        syntheticFrame(transform: { ($0 + 5, $1) }, monotonic: 3)
    )
    #expect(invalid.level == .invalid)
    #expect(invalid.reason == "sustained_translation_detected")

    let latched = await checker.evaluate(syntheticFrame(monotonic: 4))
    #expect(latched.level == .invalid)
    #expect(latched.reason == "manual_recalibration_required")
}

@Test("Large translation and scale changes invalidate immediately")
func largeOrNonTranslationInvalidates() async throws {
    let moved = SceneValidityChecker(zones: try validityZones())
    let large = await moved.evaluate(
        syntheticFrame(transform: { ($0 + 12, $1) })
    )
    #expect(large.level == .invalid)
    #expect(large.reason == "large_translation_detected")

    let scaled = SceneValidityChecker(zones: try validityZones())
    let scale = await scaled.evaluate(
        syntheticFrame(transform: { ($0 * 1.04, $1 * 1.04) })
    )
    #expect(scale.level == .invalid)
    #expect(scale.reason == "rotation_or_scale_detected")
}

@Test("Bounded automatic recovery accepts only a stable similarity transform")
func boundedAutomaticRecovery() async throws {
    let checker = SceneValidityChecker(zones: try validityZones(automaticRecovery: true))
    let radians = 2.0 * Double.pi / 180
    let scale = 1.04
    let transform: (Double, Double) -> (Double, Double) = { x, y in
        (
            scale * cos(radians) * x - scale * sin(radians) * y + 5,
            scale * sin(radians) * x + scale * cos(radians) * y + 2
        )
    }

    for sample in 1...2 {
        let pending = await checker.evaluate(
            syntheticFrame(transform: transform, monotonic: Double(sample))
        )
        #expect(pending.level == .suspect)
        #expect(pending.reason == "automatic_registration_requires_confirmation")
        #expect(pending.recoveryStreak == sample)
    }

    let accepted = await checker.evaluate(syntheticFrame(transform: transform, monotonic: 3))
    #expect(accepted.level == .valid)
    #expect(accepted.reason == "automatic_registration_applied")
    #expect(accepted.recoveryStreak == 3)
    #expect(abs(accepted.rotationDegrees - 2) < 0.6)
    #expect(abs(accepted.scale - scale) < 0.02)

    let observed = transform(20, 20)
    let reference = accepted.referencePoint(forObserved: PixelPoint(x: observed.0, y: observed.1))
    #expect(reference != nil)
    #expect(abs((reference?.x ?? 0) - 20) < 0.75)
    #expect(abs((reference?.y ?? 0) - 20) < 0.75)

    let report = await checker.registrationReport()
    #expect(report.automaticRecoveryEnabled)
    #expect(report.landmarks.count == validityAnchors.count)
    let allConfident = report.landmarks.allSatisfy { $0.confident }
    let allInliers = report.landmarks.allSatisfy { $0.inlier }
    #expect(allConfident)
    #expect(allInliers)
}

@Test("Recovery tolerates live-shaped residual while excluding a confident outlier")
func boundedRecoveryWithResidualAndOutlier() async throws {
    let checker = SceneValidityChecker(zones: try validityZones(
        automaticRecovery: true,
        smallTranslationMaxPx: 6,
        recoveryResidualPx: 5
    ))
    let transform: (Double, Double) -> (Double, Double) = { x, y in
        (x * 1.04 + 4, y * 1.04 + 1)
    }
    let offsets: [Int: (Double, Double)] = [
        // Four matches describe one bounded move with realistic localization
        // error. The fifth is still a high-NCC match, but its position is not
        // compatible with that motion and must not distort the accepted fit.
        2: (0, 5),
        4: (11, 0),
    ]

    var accepted: SceneValiditySnapshot?
    for sample in 1...3 {
        accepted = await checker.evaluate(syntheticFrame(
            transform: transform,
            offsets: offsets,
            monotonic: Double(sample)
        ))
    }
    #expect(accepted?.level == .valid)
    #expect(accepted?.reason == "automatic_registration_applied")
    #expect(accepted?.confidentLandmarks == 4)
    #expect((accepted?.residualPx ?? 0) > 3)
    #expect((accepted?.residualPx ?? .infinity) <= 5)

    let report = await checker.registrationReport()
    let outliers = report.landmarks.filter { $0.confident && !$0.inlier }
    #expect(outliers.count == 1)
}

@Test("Recovery admits stable excess residual when the transform itself is ordinary")
func boundedRecoveryWithOrdinaryTransformAndExcessResidual() async throws {
    let checker = SceneValidityChecker(zones: try validityZones(
        automaticRecovery: true,
        smallTranslationMaxPx: 6,
        recoveryResidualPx: 5
    ))
    let offsets: [Int: (Double, Double)] = [
        // Four coherent landmarks remain within the explicit 5 px recovery
        // residual, while the fifth confident match is a positional outlier.
        // The resulting transform is otherwise inside the ordinary
        // translation/rotation/scale limits.
        0: (1, -2),
        1: (4, -1),
        2: (2, 3),
        3: (0, -4),
        4: (11, 0),
    ]

    for sample in 1...2 {
        let pending = await checker.evaluate(syntheticFrame(
            offsets: offsets,
            monotonic: Double(sample)
        ))
        #expect(pending.level == .suspect)
        #expect(pending.reason == "automatic_registration_requires_confirmation")
        #expect(pending.recoveryStreak == sample)
        #expect(abs(pending.translationX) < 3)
        #expect(abs(pending.translationY) < 3)
        #expect(abs(pending.rotationDegrees) <= 0.5)
        #expect(abs(pending.scale - 1) <= 0.01)
        #expect(pending.residualPx > 3)
        #expect(pending.residualPx <= 5)
    }

    let accepted = await checker.evaluate(syntheticFrame(offsets: offsets, monotonic: 3))
    #expect(accepted.level == .valid)
    #expect(accepted.reason == "automatic_registration_applied")
    #expect(accepted.recoveryStreak == 3)
}

@Test("Residual-only recovery stays fail closed below its inlier minimum")
func residualRecoveryBelowInlierMinimumStaysSuspect() async throws {
    let checker = SceneValidityChecker(zones: try validityZones(
        automaticRecovery: true,
        smallTranslationMaxPx: 6,
        recoveryResidualPx: 5
    ))
    let snapshot = await checker.evaluate(syntheticFrame(
        offsets: [
            // Three matches support an otherwise ordinary transform with
            // residual above the ordinary ceiling. Recovery requires four
            // inliers, but the other two landmarks are unavailable.
            0: (3, 4),
            1: (4, 1),
            2: (-2, 1),
        ],
        omitting: [3, 4],
        monotonic: 1
    ))

    #expect(snapshot.confidentLandmarks == 3)
    #expect(snapshot.level == .suspect)
    #expect(snapshot.reason == "registration_residual_too_high")
    #expect(snapshot.recoveryStreak == 0)
    #expect(snapshot.residualPx > 3)
    #expect(snapshot.residualPx <= 5)
}

@Test("A changed recovery candidate restarts the sustain streak")
func changedRecoveryCandidateRestartsStreak() async throws {
    let checker = SceneValidityChecker(zones: try validityZones(automaticRecovery: true))
    let first = await checker.evaluate(syntheticFrame(transform: { ($0 + 5, $1) }, monotonic: 1))
    #expect(first.recoveryStreak == 1)

    let changed = await checker.evaluate(syntheticFrame(transform: { ($0 + 10, $1) }, monotonic: 2))
    #expect(changed.level == .suspect)
    #expect(changed.recoveryStreak == 1)
    let second = await checker.evaluate(syntheticFrame(transform: { ($0 + 10, $1) }, monotonic: 3))
    #expect(second.recoveryStreak == 2)
    let accepted = await checker.evaluate(syntheticFrame(transform: { ($0 + 10, $1) }, monotonic: 4))
    #expect(accepted.level == .valid)
    #expect(accepted.recoveryStreak == 3)
}

@Test("Automatic recovery remains fail closed outside configured bounds")
func automaticRecoveryRejectsOutOfBoundsMove() async throws {
    let checker = SceneValidityChecker(zones: try validityZones(automaticRecovery: true))
    let invalid = await checker.evaluate(
        syntheticFrame(transform: { ($0 * 1.12, $1 * 1.12) })
    )
    #expect(invalid.level == .invalid)
    #expect(invalid.reason == "rotation_or_scale_detected")
}

@Test("An ordinary valid pose clears an older automatic-recovery invalid latch")
func ordinaryPoseClearsAutomaticRecoveryInvalidLatch() async throws {
    let checker = SceneValidityChecker(zones: try validityZones(automaticRecovery: true))
    let invalid = await checker.evaluate(
        syntheticFrame(transform: { ($0 * 1.12, $1 * 1.12) })
    )
    #expect(invalid.level == .invalid)

    let restored = await checker.evaluate(syntheticFrame(monotonic: 2))
    #expect(restored.level == .valid)

    let weak = await checker.evaluate(SceneLumaFrame(
        width: 64,
        height: 48,
        pixels: [UInt8](repeating: 0, count: 64 * 48),
        monotonicSeconds: 3
    ))
    #expect(weak.level == .suspect)
    #expect(weak.reason == "landmark_evidence_unavailable")
}

@Test("Weak landmark evidence remains suspect and never claims displacement")
func weakEvidenceNeverInvalidates() async throws {
    let checker = SceneValidityChecker(zones: try validityZones())
    let flat = SceneLumaFrame(
        width: 64,
        height: 48,
        pixels: [UInt8](repeating: 128, count: 64 * 48),
        monotonicSeconds: 1
    )
    for _ in 0..<5 {
        let snapshot = await checker.evaluate(flat)
        #expect(snapshot.level == .suspect)
        #expect(snapshot.reason == "landmark_evidence_unavailable")
    }
}

@Test("Hot reload immediately re-evaluates the last owned luma sample")
func hotReloadReevaluatesLastFrame() async throws {
    let checker = SceneValidityChecker(zones: try validityZones())
    let beforeReload = await checker.evaluate(syntheticFrame())
    #expect(beforeReload.level == .valid)
    await checker.updateZoneSpec(try validityZones(revision: 2))
    let afterReload = await checker.snapshot()
    #expect(afterReload.level == .valid)
    #expect(afterReload.zoneSpec.revision == 2)
}

@Test("Accepted reload resets exhausted rapid-confirmation episode")
func reloadResetsRapidRecheckBudget() async throws {
    let recorder = RecheckRecorder()
    let checker = SceneValidityChecker(zones: try validityZones())
    await checker.configureRapidRechecks(
        delay: .zero,
        maximumAttempts: 2,
        sleeper: { _ in await Task.yield() },
        requestSample: { recorder.record() }
    )
    let unavailable = SceneLumaFrame(
        width: 64,
        height: 48,
        pixels: [UInt8](repeating: 128, count: 64 * 48),
        monotonicSeconds: 1
    )

    _ = await checker.evaluate(unavailable)
    #expect(await waitForCount(1, recorder: recorder))
    _ = await checker.evaluate(unavailable)
    #expect(await waitForCount(2, recorder: recorder))
    _ = await checker.evaluate(unavailable)
    for _ in 0..<20 { await Task.yield() }
    #expect(recorder.count == 2)

    let reloaded = await checker.updateZoneSpec(try validityZones(revision: 2))
    #expect(reloaded.zoneSpec.revision == 2)
    #expect(reloaded.level == .suspect)
    #expect(await waitForCount(3, recorder: recorder))
    await checker.cancelRapidRechecks()
}

@Test("Rapid confirmation resets on stable evidence and cancels on shutdown")
func rapidRecheckStableResetAndCancellation() async throws {
    let recorder = RecheckRecorder()
    let checker = SceneValidityChecker(zones: try validityZones())
    await checker.configureRapidRechecks(
        delay: .zero,
        maximumAttempts: 1,
        sleeper: { _ in await Task.yield() },
        requestSample: { recorder.record() }
    )
    let ack = ZoneSpecAcknowledgement(try validityZones())
    await checker.observeRapidRecheck(SceneValiditySnapshot(
        level: .valid,
        reason: "translation_boundary_hysteresis",
        zoneSpec: ack,
        confidentLandmarks: 3,
        totalLandmarks: 3
    ))
    #expect(await waitForCount(1, recorder: recorder))
    await checker.observeRapidRecheck(SceneValiditySnapshot(
        level: .valid,
        reason: "registered",
        zoneSpec: ack,
        confidentLandmarks: 3,
        totalLandmarks: 3
    ))
    await checker.observeRapidRecheck(SceneValiditySnapshot(
        level: .suspect,
        reason: "translation_requires_confirmation",
        zoneSpec: ack,
        confidentLandmarks: 3,
        totalLandmarks: 3
    ))
    #expect(await waitForCount(2, recorder: recorder))

    let delayed = SceneValidityChecker(zones: try validityZones())
    await delayed.configureRapidRechecks(
        delay: .seconds(60),
        maximumAttempts: 1,
        sleeper: { try await Task.sleep(for: $0) },
        requestSample: { recorder.record() }
    )
    await delayed.observeRapidRecheck(SceneValiditySnapshot(
        level: .suspect,
        reason: "translation_requires_confirmation",
        zoneSpec: ack,
        confidentLandmarks: 3,
        totalLandmarks: 3
    ))
    await delayed.cancelRapidRechecks()
    for _ in 0..<20 { await Task.yield() }
    #expect(recorder.count == 2)
}
