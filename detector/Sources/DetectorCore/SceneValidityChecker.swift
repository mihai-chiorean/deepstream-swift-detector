import Foundation

/// Owned luma from the detector's existing 320x180 motion tap. The C callback
/// copies only the periodic samples used for registration, never every frame.
public struct SceneLumaFrame: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let pixels: [UInt8]
    public let monotonicSeconds: Double
    /// Fraction of the tap's pixels marked foreground by the existing EWMA
    /// motion pass for this same frame. Image-quality observation uses it only
    /// for whole-frame global-change classification and bounded diagnostics.
    public let foregroundFraction: Double
    /// Owned binary EWMA foreground mask for the sparse image-quality sample.
    /// Scene registration and offline luma-only callers leave this nil. The
    /// mask is never serialized or published.
    public let foregroundMask: [UInt8]?

    public init(
        width: Int,
        height: Int,
        pixels: [UInt8],
        monotonicSeconds: Double,
        foregroundFraction: Double = 0,
        foregroundMask: [UInt8]? = nil
    ) {
        self.width = width
        self.height = height
        self.pixels = pixels
        self.monotonicSeconds = monotonicSeconds
        self.foregroundFraction = foregroundFraction
        self.foregroundMask = foregroundMask
    }
}

public enum SceneValidityLevel: String, Sendable, Codable, Equatable {
    case valid
    case suspect
    case invalid
}

/// Detector-owned scene registration state carried on every detection frame.
/// The similarity transform is in source-frame coordinates and may be applied
/// only while `level == .valid`.
public struct SceneValiditySnapshot: Sendable, Codable, Equatable {
    public let level: SceneValidityLevel
    public let reason: String
    public let zoneSpec: ZoneSpecAcknowledgement
    public let confidentLandmarks: Int
    public let totalLandmarks: Int
    public let translationX: Double
    public let translationY: Double
    public let rotationDegrees: Double
    public let scale: Double
    public let residualPx: Double
    public let displacementStreak: Int
    public let recoveryStreak: Int
    public let sampledAtMonotonicSeconds: Double?

    public init(
        level: SceneValidityLevel,
        reason: String,
        zoneSpec: ZoneSpecAcknowledgement,
        confidentLandmarks: Int,
        totalLandmarks: Int,
        translationX: Double = 0,
        translationY: Double = 0,
        rotationDegrees: Double = 0,
        scale: Double = 1,
        residualPx: Double = 0,
        displacementStreak: Int = 0,
        recoveryStreak: Int = 0,
        sampledAtMonotonicSeconds: Double? = nil
    ) {
        self.level = level
        self.reason = reason
        self.zoneSpec = zoneSpec
        self.confidentLandmarks = confidentLandmarks
        self.totalLandmarks = totalLandmarks
        self.translationX = translationX
        self.translationY = translationY
        self.rotationDegrees = rotationDegrees
        self.scale = scale
        self.residualPx = residualPx
        self.displacementStreak = displacementStreak
        self.recoveryStreak = recoveryStreak
        self.sampledAtMonotonicSeconds = sampledAtMonotonicSeconds
    }

    enum CodingKeys: String, CodingKey {
        case level, reason, scale
        case zoneSpec = "zone_spec"
        case confidentLandmarks = "confident_landmarks"
        case totalLandmarks = "total_landmarks"
        case translationX = "translation_x_px"
        case translationY = "translation_y_px"
        case rotationDegrees = "rotation_degrees"
        case residualPx = "residual_px"
        case displacementStreak = "displacement_streak"
        case recoveryStreak = "recovery_streak"
        case sampledAtMonotonicSeconds = "sampled_at_monotonic_seconds"
    }

    /// Map an observed source-frame point back into the immutable ZoneSpec
    /// reference coordinate system using the inverse fitted similarity.
    public func referencePoint(forObserved point: PixelPoint) -> PixelPoint? {
        guard level == .valid,
              translationX.isFinite, translationY.isFinite,
              rotationDegrees.isFinite, scale.isFinite,
              scale > 1e-9 else {
            return nil
        }
        let radians = rotationDegrees * .pi / 180
        let a = scale * cos(radians)
        let b = scale * sin(radians)
        let denominator = a * a + b * b
        guard denominator > 1e-12 else { return nil }
        let x = point.x - translationX
        let y = point.y - translationY
        return PixelPoint(
            x: (a * x + b * y) / denominator,
            y: (-b * x + a * y) / denominator
        )
    }
}

/// Named matcher evidence is intentionally available only from the registration
/// endpoint, not repeated on every 20 FPS detection SSE frame.
public struct SceneLandmarkDiagnostic: Sendable, Codable, Equatable {
    public let name: String
    public let templateVariantID: String?
    public let score: Double?
    public let nccMinimum: Double
    public let referenceX: Double
    public let referenceY: Double
    public let matchedX: Double?
    public let matchedY: Double?
    public let offsetX: Double?
    public let offsetY: Double?
    public let confident: Bool
    public let inlier: Bool

    enum CodingKeys: String, CodingKey {
        case name, score, confident, inlier
        case templateVariantID = "template_variant_id"
        case nccMinimum = "ncc_minimum"
        case referenceX = "reference_x_px"
        case referenceY = "reference_y_px"
        case matchedX = "matched_x_px"
        case matchedY = "matched_y_px"
        case offsetX = "offset_x_px"
        case offsetY = "offset_y_px"
    }
}

public struct SceneRegistrationReport: Sendable, Codable, Equatable {
    public let sceneValidity: SceneValiditySnapshot
    public let landmarks: [SceneLandmarkDiagnostic]
    public let automaticRecoveryEnabled: Bool

    enum CodingKeys: String, CodingKey {
        case sceneValidity = "scene_validity"
        case landmarks
        case automaticRecoveryEnabled = "automatic_recovery_enabled"
    }
}

/// Periodic landmark registration using zero-normalized cross correlation.
/// It deliberately fits only a coherent similarity transform. Small motion is
/// applied immediately; an explicitly enabled bounded-recovery policy may also
/// accept a larger stable transform after multiple high-confidence samples.
/// Poor evidence (night/IR, occlusion, exposure transition) is `.suspect`,
/// never mislabeled as a physical camera move.
public actor SceneValidityChecker {
    enum TranslationEvidence: Equatable {
        case belowThreshold
        case boundaryBelowThreshold
        case boundaryAboveThreshold
        case aboveThreshold
    }

    struct TranslationProgress: Equatable {
        let level: SceneValidityLevel
        let reason: String?
        let streak: Int
        let latchesInvalid: Bool
    }

    typealias RecheckSleeper = @Sendable (Duration) async throws -> Void

    static let defaultRecheckDelay: Duration = .seconds(15)
    static let defaultMaximumRecheckAttempts = 2

    private struct Template: Sendable {
        let name: String
        let variantID: String
        let sourceX: Double
        let sourceY: Double
        let width: Int
        let height: Int
        let anchorX: Double
        let anchorY: Double
        let pixels: [UInt8]
        let mean: Double
        let centeredEnergy: Double
        let nccMin: Double
        let searchRadiusPx: Double
    }

    private struct Match: Sendable {
        let name: String
        let sourceX: Double
        let sourceY: Double
        let matchedX: Double
        let matchedY: Double
        let score: Double
    }

    private var zones: SceneZones
    private var templates: [Template]
    private var landmarkCount: Int { zones.spec.calibrationLandmarks.count }
    private var current: SceneValiditySnapshot
    private var displacementStreak = 0
    private var invalidRevision: Int?
    private var recoveryCandidate: Similarity?
    private var recoveryStreak = 0
    private var acceptedRecovery: Similarity?
    private var latestLandmarkDiagnostics: [SceneLandmarkDiagnostic] = []
    private var lastFrame: SceneLumaFrame?
    private var recheckDelay = SceneValidityChecker.defaultRecheckDelay
    private var maximumRecheckAttempts = SceneValidityChecker.defaultMaximumRecheckAttempts
    private var recheckSleeper: RecheckSleeper = { try await Task.sleep(for: $0) }
    private var requestSample: (@Sendable () -> Void)?
    private var recheckAttempts = 0
    private var nextRecheckToken = 0
    private var pendingRecheckToken: Int?
    private var pendingRecheckTask: Task<Void, Never>?

    public init(zones: SceneZones) {
        self.zones = zones
        self.templates = Self.makeTemplates(zones.spec)
        self.current = SceneValiditySnapshot(
            level: .suspect,
            reason: "awaiting_landmark_sample",
            zoneSpec: ZoneSpecAcknowledgement(zones),
            confidentLandmarks: 0,
            totalLandmarks: zones.spec.calibrationLandmarks.count
        )
    }

    public func snapshot() -> SceneValiditySnapshot { current }

    public func registrationReport() -> SceneRegistrationReport {
        SceneRegistrationReport(
            sceneValidity: current,
            landmarks: latestLandmarkDiagnostics,
            automaticRecoveryEnabled: zones.spec.calibration.automaticRecovery?.enabled == true
        )
    }

    /// Request a detector-native luma observation without exposing the pipeline
    /// reader to the HTTP layer. The caller polls registrationReport until the
    /// monotonic sample timestamp advances.
    @discardableResult
    public func requestImmediateSample() -> Bool {
        guard let requestSample else { return false }
        requestSample()
        return true
    }

    /// Attach the motion-tap request callback after its pipeline reader exists.
    /// Retry state lives in this actor so sample evaluation and ZoneSpec reload
    /// cannot race scheduler observation or episode resets.
    public func configureRapidRechecks(
        requestSample: @escaping @Sendable () -> Void
    ) {
        configureRapidRechecks(
            delay: Self.defaultRecheckDelay,
            maximumAttempts: Self.defaultMaximumRecheckAttempts,
            sleeper: { try await Task.sleep(for: $0) },
            requestSample: requestSample
        )
    }

    func configureRapidRechecks(
        delay: Duration,
        maximumAttempts: Int,
        sleeper: @escaping RecheckSleeper,
        requestSample: @escaping @Sendable () -> Void
    ) {
        resetRapidRecheckEpisode()
        recheckDelay = delay
        maximumRecheckAttempts = max(0, maximumAttempts)
        recheckSleeper = sleeper
        self.requestSample = requestSample
        if current.sampledAtMonotonicSeconds != nil {
            observeRapidRecheck(current)
        }
    }

    /// Stop delayed requests before pipeline teardown. The luma consumer is
    /// cancelled and awaited before this is called, so no later evaluation can
    /// start a new episode during shutdown.
    public func cancelRapidRechecks() {
        resetRapidRecheckEpisode()
        requestSample = nil
    }

    /// A new accepted revision is the manual recovery boundary. It replaces
    /// templates and clears any invalid latch; the new scene remains suspect
    /// until its first high-confidence sample validates the calibration.
    @discardableResult
    public func updateZoneSpec(_ updated: SceneZones) -> SceneValiditySnapshot {
        // A revision is a hard recovery boundary for both displacement and
        // rapid-confirmation state. Cancel the old delayed request before the
        // cached frame is evaluated against the new templates.
        resetRapidRecheckEpisode()
        zones = updated
        templates = Self.makeTemplates(updated.spec)
        displacementStreak = 0
        recoveryCandidate = nil
        recoveryStreak = 0
        acceptedRecovery = nil
        latestLandmarkDiagnostics = []
        invalidRevision = nil
        current = SceneValiditySnapshot(
            level: .suspect,
            reason: "awaiting_landmark_sample",
            zoneSpec: ZoneSpecAcknowledgement(updated),
            confidentLandmarks: 0,
            totalLandmarks: landmarkCount
        )
        // Hot reload must not pause alerts until the next five-minute periodic
        // sample. Re-evaluate the most recent owned luma sample immediately
        // against the newly pinned landmarks/templates.
        if let lastFrame {
            _ = evaluateFrame(lastFrame)
        }
        // Cached-frame reload results follow the exact same observation path
        // as periodic/on-demand frames, but with a fresh attempt budget.
        observeRapidRecheck(current)
        return current
    }

    @discardableResult
    public func evaluate(_ frame: SceneLumaFrame) -> SceneValiditySnapshot {
        let snapshot = evaluateFrame(frame)
        observeRapidRecheck(snapshot)
        return snapshot
    }

    private func evaluateFrame(_ frame: SceneLumaFrame) -> SceneValiditySnapshot {
        lastFrame = frame
        let c = zones.spec.calibration
        let expectedPixels = frame.width.multipliedReportingOverflow(by: frame.height)
        guard frame.width == c.tapSize[0], frame.height == c.tapSize[1],
              !expectedPixels.overflow,
              frame.pixels.count == expectedPixels.partialValue else {
            recoveryCandidate = nil
            recoveryStreak = 0
            return setSuspect(
                reason: "tap_shape_mismatch",
                confident: 0,
                sampledAt: frame.monotonicSeconds
            )
        }

        let xScale = Double(frame.width) / Double(zones.spec.frameSize[0])
        let yScale = Double(frame.height) / Double(zones.spec.frameSize[1])
        let variantMatches = templates.compactMap {
            Self.match(template: $0, in: frame, xScale: xScale, yScale: yScale)
        }
        let rawMatches = zones.spec.calibrationLandmarks.compactMap { landmark in
            Self.bestAppearanceMatch(variantMatches.filter { $0.match.name == landmark.name })
        }
        let confident = rawMatches
            .filter { $0.match.score >= $0.template.nccMin }
            .map(\.match)
        let confidentNames = Set(confident.map(\.name))
        updateLandmarkDiagnostics(
            rawMatches: rawMatches,
            confidentNames: confidentNames,
            inlierNames: [],
            xScale: xScale,
            yScale: yScale
        )

        guard confident.count >= c.minConfidentLandmarks else {
            // Low NCC is deliberately an observability failure, not evidence of
            // displacement. Lighting/IR and occlusion therefore cannot latch an
            // invalid-camera diagnosis.
            displacementStreak = 0
            recoveryCandidate = nil
            recoveryStreak = 0
            return setSuspect(
                reason: "landmark_evidence_unavailable",
                confident: confident.count,
                sampledAt: frame.monotonicSeconds
            )
        }

        let ordinaryResidualLimit = c.smallTranslationMaxPx / 2
        let admittedResidualLimit = c.automaticRecovery.flatMap { recovery in
            recovery.enabled ? recovery.maxResidualPx : nil
        } ?? ordinaryResidualLimit
        let finalResidualLimitTap = max(0.75, admittedResidualLimit * min(xScale, yScale))
        let hypothesisResidualLimitTap = max(1.5, finalResidualLimitTap * 1.5)
        guard let robust = Self.fitRobustSimilarity(
            confident,
            hypothesisResidualLimit: hypothesisResidualLimitTap,
            finalResidualLimit: finalResidualLimitTap
        ) else {
            displacementStreak = 0
            recoveryCandidate = nil
            recoveryStreak = 0
            return setSuspect(
                reason: "landmark_consensus_failed",
                confident: 0,
                sampledAt: frame.monotonicSeconds
            )
        }
        let inliers = robust.matches
        let inlierNames = Set(inliers.map(\.name))
        updateLandmarkDiagnostics(
            rawMatches: rawMatches,
            confidentNames: confidentNames,
            inlierNames: inlierNames,
            xScale: xScale,
            yScale: yScale
        )
        guard inliers.count >= c.minConfidentLandmarks else {
            displacementStreak = 0
            recoveryCandidate = nil
            recoveryStreak = 0
            return setSuspect(
                reason: "landmark_consensus_failed",
                confident: inliers.count,
                sampledAt: frame.monotonicSeconds
            )
        }
        let transform = robust.transform

        let tx = transform.tx / xScale
        let ty = transform.ty / yScale
        let residual = transform.maxResidual / min(xScale, yScale)
        let magnitude = hypot(tx, ty)
        let rotation = transform.rotationDegrees
        let scale = transform.scale
        let ack = ZoneSpecAcknowledgement(zones)

        if invalidRevision == zones.spec.revision,
           c.automaticRecovery?.enabled != true {
            current = SceneValiditySnapshot(
                level: .invalid,
                reason: "manual_recalibration_required",
                zoneSpec: ack,
                confidentLandmarks: inliers.count,
                totalLandmarks: landmarkCount,
                translationX: tx,
                translationY: ty,
                rotationDegrees: rotation,
                scale: scale,
                residualPx: residual,
                displacementStreak: displacementStreak,
                sampledAtMonotonicSeconds: frame.monotonicSeconds
            )
            return current
        }

        // Residual is the maximum landmark error after the fitted transform.
        // Treat [magnitude-residual, magnitude+residual] as a conservative
        // evidence interval. A straddling point estimate below the boundary
        // clears a prior wobble; a point estimate at/above it gets one valid
        // hysteresis sample, then advances the normal sustain streak. This
        // prevents both a one-sample gate flap and indefinite valid masking.
        let translationEvidence = Self.translationEvidence(
            magnitude: magnitude,
            residual: residual,
            threshold: c.smallTranslationMaxPx
        )
        let confirmedMagnitude = max(0, magnitude - residual)
        let rotationOrScale = abs(rotation) > c.maxRotationDegrees || abs(scale - 1) > c.maxScaleDelta
        let sourceTransform = Similarity(
            tx: tx,
            ty: ty,
            rotationDegrees: rotation,
            scale: scale,
            maxResidual: residual
        )
        // Recovery is also the explicit admission path for a coherent fit whose
        // transform is geometrically small but whose residual exceeds the
        // ordinary half-band ceiling. Without this term, harmless scale jitter
        // around maxScaleDelta can reset a recovery streak even though the same
        // landmarks and transform remain inside every recovery bound.
        let outsideSmallRegistration = rotationOrScale
            || confirmedMagnitude >= c.smallTranslationMaxPx
            || residual > ordinaryResidualLimit
        let recoveryAdmitsResidual = c.automaticRecovery?.enabled == true
            && outsideSmallRegistration
            && residual <= admittedResidualLimit

        // Ordinary small registration keeps the historical half-safe-band
        // residual ceiling. Bounded recovery has a separate explicit ceiling
        // because a larger camera move naturally amplifies landmark error, but
        // it still stays fail-closed above that configured bound.
        if residual > ordinaryResidualLimit && !recoveryAdmitsResidual {
            displacementStreak = 0
            recoveryCandidate = nil
            recoveryStreak = 0
            current = SceneValiditySnapshot(
                level: .suspect,
                reason: "registration_residual_too_high",
                zoneSpec: ack,
                confidentLandmarks: inliers.count,
                totalLandmarks: landmarkCount,
                translationX: tx,
                translationY: ty,
                rotationDegrees: rotation,
                scale: scale,
                residualPx: residual,
                displacementStreak: 0,
                sampledAtMonotonicSeconds: frame.monotonicSeconds
            )
            return current
        }

        if let recovery = c.automaticRecovery, recovery.enabled, outsideSmallRegistration {
            let frameSize = zones.spec.frameSize
            let displacement = Self.maximumCornerDisplacement(sourceTransform, frameSize: frameSize)
            let withinRecoveryBounds = inliers.count >= recovery.minConfidentLandmarks
                && displacement <= recovery.maxDisplacementPx
                && abs(rotation) <= recovery.maxRotationDegrees
                && abs(scale - 1) <= recovery.maxScaleDelta

            if withinRecoveryBounds {
                if let acceptedRecovery,
                   Self.maximumTransformDifference(
                       acceptedRecovery,
                       sourceTransform,
                       frameSize: frameSize
                   ) <= c.smallTranslationMaxPx {
                    recoveryCandidate = nil
                    recoveryStreak = 0
                    displacementStreak = 0
                    invalidRevision = nil
                    current = SceneValiditySnapshot(
                        level: .valid,
                        reason: "automatic_registration_applied",
                        zoneSpec: ack,
                        confidentLandmarks: inliers.count,
                        totalLandmarks: landmarkCount,
                        translationX: tx,
                        translationY: ty,
                        rotationDegrees: rotation,
                        scale: scale,
                        residualPx: residual,
                        displacementStreak: 0,
                        recoveryStreak: recovery.sustainSamples,
                        sampledAtMonotonicSeconds: frame.monotonicSeconds
                    )
                    return current
                }

                if let recoveryCandidate,
                   Self.maximumTransformDifference(
                       recoveryCandidate,
                       sourceTransform,
                       frameSize: frameSize
                   ) <= c.smallTranslationMaxPx {
                    recoveryStreak += 1
                } else {
                    recoveryCandidate = sourceTransform
                    recoveryStreak = 1
                }
                displacementStreak = 0
                if recoveryStreak >= recovery.sustainSamples {
                    acceptedRecovery = sourceTransform
                    invalidRevision = nil
                    current = SceneValiditySnapshot(
                        level: .valid,
                        reason: "automatic_registration_applied",
                        zoneSpec: ack,
                        confidentLandmarks: inliers.count,
                        totalLandmarks: landmarkCount,
                        translationX: tx,
                        translationY: ty,
                        rotationDegrees: rotation,
                        scale: scale,
                        residualPx: residual,
                        displacementStreak: 0,
                        recoveryStreak: recoveryStreak,
                        sampledAtMonotonicSeconds: frame.monotonicSeconds
                    )
                    return current
                }
                current = SceneValiditySnapshot(
                    level: .suspect,
                    reason: "automatic_registration_requires_confirmation",
                    zoneSpec: ack,
                    confidentLandmarks: inliers.count,
                    totalLandmarks: landmarkCount,
                    translationX: tx,
                    translationY: ty,
                    rotationDegrees: rotation,
                    scale: scale,
                    residualPx: residual,
                    displacementStreak: 0,
                    recoveryStreak: recoveryStreak,
                    sampledAtMonotonicSeconds: frame.monotonicSeconds
                )
                return current
            }
            recoveryCandidate = nil
            recoveryStreak = 0
        } else if !outsideSmallRegistration {
            recoveryCandidate = nil
            recoveryStreak = 0
            acceptedRecovery = nil
            // Returning to any admitted ordinary registration is a complete
            // recovery boundary. Do not let an older out-of-bounds observation
            // turn later weak evidence into manual_recalibration_required.
            invalidRevision = nil
        }

        // A residual-only candidate is not ordinary valid evidence. If it
        // failed the stricter recovery policy (for example, only three inliers
        // when recovery requires four), keep the spatial gate closed instead
        // of falling through to the ordinary translation state machine. More
        // severe translation/rotation/scale violations retain their dedicated
        // invalid or sustained-confirmation paths below.
        if residual > ordinaryResidualLimit,
           !rotationOrScale,
           confirmedMagnitude < c.smallTranslationMaxPx {
            displacementStreak = 0
            current = SceneValiditySnapshot(
                level: .suspect,
                reason: "registration_residual_too_high",
                zoneSpec: ack,
                confidentLandmarks: inliers.count,
                totalLandmarks: landmarkCount,
                translationX: tx,
                translationY: ty,
                rotationDegrees: rotation,
                scale: scale,
                residualPx: residual,
                displacementStreak: 0,
                recoveryStreak: 0,
                sampledAtMonotonicSeconds: frame.monotonicSeconds
            )
            return current
        }

        if rotationOrScale || confirmedMagnitude > c.largeTranslationPx {
            invalidRevision = zones.spec.revision
            displacementStreak = max(displacementStreak, c.sustainSamples)
            current = SceneValiditySnapshot(
                level: .invalid,
                reason: rotationOrScale ? "rotation_or_scale_detected" : "large_translation_detected",
                zoneSpec: ack,
                confidentLandmarks: inliers.count,
                totalLandmarks: landmarkCount,
                translationX: tx,
                translationY: ty,
                rotationDegrees: rotation,
                scale: scale,
                residualPx: residual,
                displacementStreak: displacementStreak,
                sampledAtMonotonicSeconds: frame.monotonicSeconds
            )
            return current
        }

        let progress = Self.translationProgress(
            evidence: translationEvidence,
            currentLevel: current.level,
            currentStreak: displacementStreak,
            sustainSamples: c.sustainSamples
        )
        displacementStreak = progress.streak
        if progress.latchesInvalid {
            invalidRevision = zones.spec.revision
            current = SceneValiditySnapshot(
                level: .invalid,
                reason: progress.reason ?? "sustained_translation_detected",
                zoneSpec: ack,
                confidentLandmarks: inliers.count,
                totalLandmarks: landmarkCount,
                translationX: tx,
                translationY: ty,
                rotationDegrees: rotation,
                scale: scale,
                residualPx: residual,
                displacementStreak: displacementStreak,
                sampledAtMonotonicSeconds: frame.monotonicSeconds
            )
            return current
        }

        if let reason = progress.reason {
            current = SceneValiditySnapshot(
                level: progress.level,
                reason: reason,
                zoneSpec: ack,
                confidentLandmarks: inliers.count,
                totalLandmarks: landmarkCount,
                translationX: tx,
                translationY: ty,
                rotationDegrees: rotation,
                scale: scale,
                residualPx: residual,
                displacementStreak: displacementStreak,
                sampledAtMonotonicSeconds: frame.monotonicSeconds
            )
            return current
        }

        current = SceneValiditySnapshot(
            level: .valid,
            reason: magnitude > 0.5 ? "small_translation_auto_applied" : "registered",
            zoneSpec: ack,
            confidentLandmarks: inliers.count,
            totalLandmarks: landmarkCount,
            translationX: tx,
            translationY: ty,
            rotationDegrees: rotation,
            scale: scale,
            residualPx: residual,
            displacementStreak: 0,
            sampledAtMonotonicSeconds: frame.monotonicSeconds
        )
        return current
    }

    static func translationEvidence(
        magnitude: Double,
        residual: Double,
        threshold: Double
    ) -> TranslationEvidence {
        let lowerBound = max(0, magnitude - residual)
        let upperBound = magnitude + residual
        if upperBound < threshold {
            return .belowThreshold
        }
        if lowerBound >= threshold {
            return .aboveThreshold
        }
        return magnitude < threshold
            ? .boundaryBelowThreshold
            : .boundaryAboveThreshold
    }

    static func translationProgress(
        evidence: TranslationEvidence,
        currentLevel: SceneValidityLevel,
        currentStreak: Int,
        sustainSamples: Int
    ) -> TranslationProgress {
        switch evidence {
        case .belowThreshold, .boundaryBelowThreshold:
            return TranslationProgress(
                level: .valid,
                reason: nil,
                streak: 0,
                latchesInvalid: false
            )
        case .aboveThreshold:
            let streak = currentStreak + 1
            if streak >= sustainSamples {
                return TranslationProgress(
                    level: .invalid,
                    reason: "sustained_translation_detected",
                    streak: streak,
                    latchesInvalid: true
                )
            }
            return TranslationProgress(
                level: .suspect,
                reason: "translation_requires_confirmation",
                streak: streak,
                latchesInvalid: false
            )
        case .boundaryAboveThreshold:
            let streak = currentStreak + 1
            if streak >= sustainSamples {
                return TranslationProgress(
                    level: .invalid,
                    reason: "sustained_translation_boundary_detected",
                    streak: streak,
                    latchesInvalid: true
                )
            }
            if currentLevel == .valid && currentStreak == 0 {
                return TranslationProgress(
                    level: .valid,
                    reason: "translation_boundary_hysteresis",
                    streak: streak,
                    latchesInvalid: false
                )
            }
            return TranslationProgress(
                level: .suspect,
                reason: currentStreak == 0
                    ? "translation_boundary_uncertain"
                    : "translation_boundary_requires_confirmation",
                streak: streak,
                latchesInvalid: false
            )
        }
    }

    /// Single observation path for periodic frames, on-demand frames, and a
    /// cached frame re-evaluated during ZoneSpec reload. Actor isolation makes
    /// the result transition and attempt-budget mutation one transaction.
    func observeRapidRecheck(_ snapshot: SceneValiditySnapshot) {
        let needsConfirmation = snapshot.level == .suspect
            || snapshot.reason == "translation_boundary_hysteresis"
        guard needsConfirmation else {
            resetRapidRecheckEpisode()
            return
        }
        guard requestSample != nil,
              recheckAttempts < maximumRecheckAttempts,
              pendingRecheckTask == nil else {
            return
        }

        recheckAttempts += 1
        nextRecheckToken += 1
        let token = nextRecheckToken
        pendingRecheckToken = token
        let delay = recheckDelay
        let sleeper = recheckSleeper
        // A stored task is required for a cancellable debounce. It holds only
        // the delay and a weak actor reference; the actor owns and cancels the
        // sole pending task at stable state, reload, and shutdown boundaries.
        pendingRecheckTask = Task { [weak self] in
            do {
                try await sleeper(delay)
            } catch {
                await self?.discardRapidRecheck(token: token)
                return
            }
            guard !Task.isCancelled else {
                await self?.discardRapidRecheck(token: token)
                return
            }
            await self?.fireRapidRecheck(token: token)
        }
    }

    private func fireRapidRecheck(token: Int) {
        guard pendingRecheckToken == token else { return }
        pendingRecheckTask = nil
        pendingRecheckToken = nil
        requestSample?()
    }

    private func discardRapidRecheck(token: Int) {
        guard pendingRecheckToken == token else { return }
        pendingRecheckTask = nil
        pendingRecheckToken = nil
    }

    private func resetRapidRecheckEpisode() {
        pendingRecheckTask?.cancel()
        pendingRecheckTask = nil
        pendingRecheckToken = nil
        recheckAttempts = 0
    }

    private func setSuspect(reason: String, confident: Int, sampledAt: Double) -> SceneValiditySnapshot {
        if invalidRevision == zones.spec.revision {
            current = SceneValiditySnapshot(
                level: .invalid,
                reason: "manual_recalibration_required",
                zoneSpec: ZoneSpecAcknowledgement(zones),
                confidentLandmarks: confident,
                totalLandmarks: landmarkCount,
                displacementStreak: displacementStreak,
                sampledAtMonotonicSeconds: sampledAt
            )
            return current
        }
        current = SceneValiditySnapshot(
            level: .suspect,
            reason: reason,
            zoneSpec: ZoneSpecAcknowledgement(zones),
            confidentLandmarks: confident,
            totalLandmarks: landmarkCount,
            displacementStreak: displacementStreak,
            sampledAtMonotonicSeconds: sampledAt
        )
        return current
    }

    private func updateLandmarkDiagnostics(
        rawMatches: [(match: Match, template: Template)],
        confidentNames: Set<String>,
        inlierNames: Set<String>,
        xScale: Double,
        yScale: Double
    ) {
        let matchesByName = Dictionary(uniqueKeysWithValues: rawMatches.map { ($0.match.name, $0) })
        latestLandmarkDiagnostics = zones.spec.calibrationLandmarks.map { landmark in
            let raw = matchesByName[landmark.name]
            let template = raw?.template
            let match = raw?.match
            let referenceX = Double(landmark.px[0])
            let referenceY = Double(landmark.px[1])
            let matchedX = match.map { $0.matchedX / xScale }
            let matchedY = match.map { $0.matchedY / yScale }
            return SceneLandmarkDiagnostic(
                name: landmark.name,
                templateVariantID: template?.variantID,
                score: match?.score,
                nccMinimum: template?.nccMin ?? landmark.nccMin,
                referenceX: referenceX,
                referenceY: referenceY,
                matchedX: matchedX,
                matchedY: matchedY,
                offsetX: matchedX.map { $0 - referenceX },
                offsetY: matchedY.map { $0 - referenceY },
                confident: confidentNames.contains(landmark.name),
                inlier: inlierNames.contains(landmark.name)
            )
        }
    }

    private static func makeTemplates(_ spec: ZoneSpec) -> [Template] {
        func makeTemplate(
            landmark: ZoneSpec.Landmark,
            variantID: String,
            size: [Int],
            anchor: [Double],
            grayBase64: String,
            nccMin: Double
        ) -> Template? {
            guard let data = Data(base64Encoded: grayBase64) else { return nil }
            let bytes = [UInt8](data)
            let mean = bytes.reduce(0.0) { $0 + Double($1) } / Double(bytes.count)
            let energy = bytes.reduce(0.0) {
                let d = Double($1) - mean
                return $0 + d * d
            }
            guard energy > 1 else { return nil }
            return Template(
                name: landmark.name,
                variantID: variantID,
                sourceX: Double(landmark.px[0]) * Double(spec.calibration.tapSize[0]) / Double(spec.frameSize[0]),
                sourceY: Double(landmark.px[1]) * Double(spec.calibration.tapSize[1]) / Double(spec.frameSize[1]),
                width: size[0],
                height: size[1],
                anchorX: anchor[0],
                anchorY: anchor[1],
                pixels: bytes,
                mean: mean,
                centeredEnergy: energy,
                nccMin: nccMin,
                searchRadiusPx: landmark.searchRadiusPx
            )
        }

        return spec.calibrationLandmarks.flatMap { landmark in
            var appearances: [Template] = []
            if let primary = makeTemplate(
                landmark: landmark,
                variantID: "primary",
                size: landmark.templateSize,
                anchor: landmark.templateAnchor,
                grayBase64: landmark.templateGrayBase64,
                nccMin: landmark.nccMin
            ) {
                appearances.append(primary)
            }
            for variant in landmark.templateVariants ?? [] {
                if let template = makeTemplate(
                    landmark: landmark,
                    variantID: variant.id,
                    size: variant.templateSize,
                    anchor: variant.templateAnchor,
                    grayBase64: variant.templateGrayBase64,
                    nccMin: variant.nccMin
                ) {
                    appearances.append(template)
                }
            }
            return appearances
        }
    }

    /// Choose one appearance per physical landmark. A passing variant always
    /// beats a non-passing variant; otherwise the higher NCC score wins. The
    /// variant id breaks exact ties so selection is deterministic.
    private static func bestAppearanceMatch(
        _ candidates: [(match: Match, template: Template)]
    ) -> (match: Match, template: Template)? {
        candidates.reduce(nil) { best, candidate in
            guard let best else { return candidate }
            let candidatePasses = candidate.match.score >= candidate.template.nccMin
            let bestPasses = best.match.score >= best.template.nccMin
            if candidatePasses != bestPasses {
                return candidatePasses ? candidate : best
            }
            if candidate.match.score != best.match.score {
                return candidate.match.score > best.match.score ? candidate : best
            }
            return candidate.template.variantID < best.template.variantID ? candidate : best
        }
    }

    private static func match(
        template: Template,
        in frame: SceneLumaFrame,
        xScale: Double,
        yScale: Double
    ) -> (match: Match, template: Template)? {
        let referenceLeft = template.sourceX - template.anchorX
        let referenceTop = template.sourceY - template.anchorY
        guard let radiusX = checkedSearchRadius(template.searchRadiusPx * xScale),
              let radiusY = checkedSearchRadius(template.searchRadiusPx * yScale) else {
            return nil
        }
        let minX = max(0, Int(floor(referenceLeft)) - radiusX)
        let maxX = min(frame.width - template.width, Int(ceil(referenceLeft)) + radiusX)
        let minY = max(0, Int(floor(referenceTop)) - radiusY)
        let maxY = min(frame.height - template.height, Int(ceil(referenceTop)) + radiusY)
        guard minX <= maxX, minY <= maxY else { return nil }

        var bestScore = -2.0
        var bestX = minX
        var bestY = minY
        for y in minY...maxY {
            for x in minX...maxX {
                let score = ncc(template: template, frame: frame, left: x, top: y)
                if score > bestScore {
                    bestScore = score
                    bestX = x
                    bestY = y
                }
            }
        }

        var subX = 0.0
        var subY = 0.0
        if bestX > minX, bestX < maxX {
            subX = parabolicOffset(
                left: ncc(template: template, frame: frame, left: bestX - 1, top: bestY),
                center: bestScore,
                right: ncc(template: template, frame: frame, left: bestX + 1, top: bestY)
            )
        }
        if bestY > minY, bestY < maxY {
            subY = parabolicOffset(
                left: ncc(template: template, frame: frame, left: bestX, top: bestY - 1),
                center: bestScore,
                right: ncc(template: template, frame: frame, left: bestX, top: bestY + 1)
            )
        }
        return (
            Match(
                name: template.name,
                sourceX: template.sourceX,
                sourceY: template.sourceY,
                matchedX: Double(bestX) + template.anchorX + subX,
                matchedY: Double(bestY) + template.anchorY + subY,
                score: bestScore
            ),
            template
        )
    }

    private static func checkedSearchRadius(_ value: Double) -> Int? {
        guard value.isFinite, value >= 0, value <= SceneZones.maximumTapSearchRadius else {
            return nil
        }
        return Int(value.rounded(.up))
    }

    private static func ncc(template: Template, frame: SceneLumaFrame, left: Int, top: Int) -> Double {
        let count = template.width * template.height
        var windowSum = 0.0
        for y in 0..<template.height {
            let row = (top + y) * frame.width + left
            for x in 0..<template.width {
                windowSum += Double(frame.pixels[row + x])
            }
        }
        let windowMean = windowSum / Double(count)
        var numerator = 0.0
        var windowEnergy = 0.0
        for y in 0..<template.height {
            let row = (top + y) * frame.width + left
            let templateRow = y * template.width
            for x in 0..<template.width {
                let a = Double(template.pixels[templateRow + x]) - template.mean
                let b = Double(frame.pixels[row + x]) - windowMean
                numerator += a * b
                windowEnergy += b * b
            }
        }
        let denominator = sqrt(template.centeredEnergy * windowEnergy)
        return denominator > 1e-9 ? numerator / denominator : -1
    }

    private static func parabolicOffset(left: Double, center: Double, right: Double) -> Double {
        let denominator = left - 2 * center + right
        guard abs(denominator) > 1e-9 else { return 0 }
        return min(1, max(-1, 0.5 * (left - right) / denominator))
    }

    private struct Similarity {
        let tx: Double
        let ty: Double
        let rotationDegrees: Double
        let scale: Double
        let maxResidual: Double
    }

    private struct RobustSimilarity {
        let matches: [Match]
        let transform: Similarity
    }

    private static func transformed(
        _ point: (Double, Double),
        by transform: Similarity
    ) -> (Double, Double) {
        let radians = transform.rotationDegrees * .pi / 180
        let a = transform.scale * cos(radians)
        let b = transform.scale * sin(radians)
        return (
            a * point.0 - b * point.1 + transform.tx,
            b * point.0 + a * point.1 + transform.ty
        )
    }

    private static func frameControlPoints(_ frameSize: [Int]) -> [(Double, Double)] {
        let width = Double(frameSize[0])
        let height = Double(frameSize[1])
        return [(0, 0), (width, 0), (0, height), (width, height), (width / 2, height / 2)]
    }

    private static func maximumCornerDisplacement(
        _ transform: Similarity,
        frameSize: [Int]
    ) -> Double {
        frameControlPoints(frameSize).map { point in
            let mapped = transformed(point, by: transform)
            return hypot(mapped.0 - point.0, mapped.1 - point.1)
        }.max() ?? .infinity
    }

    private static func maximumTransformDifference(
        _ lhs: Similarity,
        _ rhs: Similarity,
        frameSize: [Int]
    ) -> Double {
        frameControlPoints(frameSize).map { point in
            let left = transformed(point, by: lhs)
            let right = transformed(point, by: rhs)
            return hypot(left.0 - right.0, left.1 - right.1)
        }.max() ?? .infinity
    }

    /// Tiny RANSAC for the bounded landmark set. Pair hypotheses let a coherent
    /// rotation/scale win even when per-landmark translations differ, while a
    /// repeated-texture false match is excluded before the final fit.
    private static func fitRobustSimilarity(
        _ matches: [Match],
        hypothesisResidualLimit: Double,
        finalResidualLimit: Double
    ) -> RobustSimilarity? {
        guard matches.count >= 2 else { return nil }
        var best: RobustSimilarity?
        for first in 0..<(matches.count - 1) {
            for second in (first + 1)..<matches.count {
                guard let hypothesis = fitSimilarity([matches[first], matches[second]]) else { continue }
                let a = hypothesis.scale * cos(hypothesis.rotationDegrees * .pi / 180)
                let b = hypothesis.scale * sin(hypothesis.rotationDegrees * .pi / 180)
                let inliers = matches.filter { match in
                    let px = a * match.sourceX - b * match.sourceY + hypothesis.tx
                    let py = b * match.sourceX + a * match.sourceY + hypothesis.ty
                    return hypot(px - match.matchedX, py - match.matchedY) <= hypothesisResidualLimit
                }
                guard let candidate = trimmedRobustSimilarity(
                    inliers,
                    residualLimit: finalResidualLimit
                ) else { continue }
                let replacesBest: Bool
                if let best {
                    replacesBest = candidate.matches.count > best.matches.count ||
                        (candidate.matches.count == best.matches.count &&
                         candidate.transform.maxResidual < best.transform.maxResidual)
                } else {
                    replacesBest = true
                }
                if replacesBest {
                    best = candidate
                }
            }
        }
        return best
    }

    private static func trimmedRobustSimilarity(
        _ matches: [Match],
        residualLimit: Double
    ) -> RobustSimilarity? {
        var retained = matches
        while retained.count >= 2 {
            guard let transform = fitSimilarity(retained) else { return nil }
            if transform.maxResidual <= residualLimit {
                return RobustSimilarity(matches: retained, transform: transform)
            }
            guard let worstIndex = retained.indices.max(by: {
                residual(of: retained[$0], under: transform) <
                    residual(of: retained[$1], under: transform)
            }) else { return nil }
            retained.remove(at: worstIndex)
        }
        return nil
    }

    private static func residual(of match: Match, under transform: Similarity) -> Double {
        let predicted = transformed((match.sourceX, match.sourceY), by: transform)
        return hypot(predicted.0 - match.matchedX, predicted.1 - match.matchedY)
    }

    private static func fitSimilarity(_ matches: [Match]) -> Similarity? {
        guard matches.count >= 2 else { return nil }
        let n = Double(matches.count)
        let sx = matches.reduce(0.0) { $0 + $1.sourceX } / n
        let sy = matches.reduce(0.0) { $0 + $1.sourceY } / n
        let dx = matches.reduce(0.0) { $0 + $1.matchedX } / n
        let dy = matches.reduce(0.0) { $0 + $1.matchedY } / n
        var real = 0.0
        var imag = 0.0
        var denominator = 0.0
        for m in matches {
            let ux = m.sourceX - sx
            let uy = m.sourceY - sy
            let vx = m.matchedX - dx
            let vy = m.matchedY - dy
            real += ux * vx + uy * vy
            imag += ux * vy - uy * vx
            denominator += ux * ux + uy * uy
        }
        guard denominator > 1e-9 else { return nil }
        let a = real / denominator
        let b = imag / denominator
        let tx = dx - a * sx + b * sy
        let ty = dy - b * sx - a * sy
        let scale = hypot(a, b)
        let rotation = atan2(b, a) * 180 / .pi
        let maxResidual = matches.map { m -> Double in
            let px = a * m.sourceX - b * m.sourceY + tx
            let py = b * m.sourceX + a * m.sourceY + ty
            return hypot(px - m.matchedX, py - m.matchedY)
        }.max() ?? 0
        return Similarity(
            tx: tx,
            ty: ty,
            rotationDegrees: rotation,
            scale: scale,
            maxResidual: maxResidual
        )
    }
}
