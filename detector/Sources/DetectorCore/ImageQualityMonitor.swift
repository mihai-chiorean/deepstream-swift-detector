import Foundation

public enum ImageQualityLevel: String, Sendable, Codable, Equatable, CaseIterable {
    case good
    case degraded
    case unusable
}

public enum ImageQualityReason: String, Sendable, Codable, Equatable, CaseIterable {
    case awaitingSample = "awaiting_sample"
    case baselineUnavailable = "baseline_unavailable"
    case baselineMismatch = "baseline_mismatch"
    case tapShapeMismatch = "tap_shape_mismatch"
    case sampleInhibitedGlobalChange = "sample_inhibited_global_change"
    case sampleInhibitedForeground = "sample_inhibited_large_foreground"
    case sampleInhibitedForegroundEvidenceUnavailable = "sample_inhibited_foreground_evidence_unavailable"
    case clear
    case possibleFogOrCondensation = "possible_fog_or_condensation"
    case possibleReflectionOrGlare = "possible_reflection_or_glare"
    case lowDetailOrContrast = "low_detail_or_contrast"
    case tooDarkToVerify = "too_dark_to_verify"
}

public struct ImageQualityFeatures: Sendable, Codable, Equatable {
    public let lumaP10: Double
    public let lumaP50: Double
    public let lumaP90: Double
    public let darkClippedFraction: Double
    public let brightClippedFraction: Double
    public let contrastRatio: Double
    public let gradientRatio: Double
    public let affectedTileFraction: Double
    /// Whole 320x180 tap occupancy. This is diagnostic; GlobalChangeGuard is
    /// the only component that gives it behavioral meaning.
    public let foregroundFraction: Double
    /// EWMA foreground occupancy over the exact 4x3 scored tile footprint.
    public let criticalRegionForegroundFraction: Double

    public init(
        lumaP10: Double,
        lumaP50: Double,
        lumaP90: Double,
        darkClippedFraction: Double,
        brightClippedFraction: Double,
        contrastRatio: Double,
        gradientRatio: Double,
        affectedTileFraction: Double,
        foregroundFraction: Double,
        criticalRegionForegroundFraction: Double
    ) {
        self.lumaP10 = lumaP10
        self.lumaP50 = lumaP50
        self.lumaP90 = lumaP90
        self.darkClippedFraction = darkClippedFraction
        self.brightClippedFraction = brightClippedFraction
        self.contrastRatio = contrastRatio
        self.gradientRatio = gradientRatio
        self.affectedTileFraction = affectedTileFraction
        self.foregroundFraction = foregroundFraction
        self.criticalRegionForegroundFraction = criticalRegionForegroundFraction
    }

    enum CodingKeys: String, CodingKey {
        case lumaP10 = "luma_p10"
        case lumaP50 = "luma_p50"
        case lumaP90 = "luma_p90"
        case darkClippedFraction = "dark_clipped_fraction"
        case brightClippedFraction = "bright_clipped_fraction"
        case contrastRatio = "contrast_ratio"
        case gradientRatio = "gradient_ratio"
        case affectedTileFraction = "affected_tile_fraction"
        case foregroundFraction = "foreground_fraction"
        case criticalRegionForegroundFraction = "critical_region_foreground_fraction"
    }
}

public struct ImageQualitySnapshot: Sendable, Codable, Equatable {
    public let level: ImageQualityLevel
    public let reason: ImageQualityReason
    public let profile: String?
    public let features: ImageQualityFeatures?
    public let wholeFrameForegroundFraction: Double?
    public let criticalRegionForegroundFraction: Double?
    public let transitionStreak: Int
    public let recoveryStreak: Int
    public let sampledAtMonotonicSeconds: Double?
    public let sampledAtUnixSeconds: Double?

    public init(
        level: ImageQualityLevel,
        reason: ImageQualityReason,
        profile: String? = nil,
        features: ImageQualityFeatures? = nil,
        wholeFrameForegroundFraction: Double? = nil,
        criticalRegionForegroundFraction: Double? = nil,
        transitionStreak: Int = 0,
        recoveryStreak: Int = 0,
        sampledAtMonotonicSeconds: Double? = nil,
        sampledAtUnixSeconds: Double? = nil
    ) {
        self.level = level
        self.reason = reason
        self.profile = profile
        self.features = features
        self.wholeFrameForegroundFraction = wholeFrameForegroundFraction
        self.criticalRegionForegroundFraction = criticalRegionForegroundFraction
        self.transitionStreak = transitionStreak
        self.recoveryStreak = recoveryStreak
        self.sampledAtMonotonicSeconds = sampledAtMonotonicSeconds
        self.sampledAtUnixSeconds = sampledAtUnixSeconds
    }

    enum CodingKeys: String, CodingKey {
        case level, reason, profile, features
        case wholeFrameForegroundFraction = "whole_frame_foreground_fraction"
        case criticalRegionForegroundFraction = "critical_region_foreground_fraction"
        case transitionStreak = "transition_streak"
        case recoveryStreak = "recovery_streak"
        case sampledAtMonotonicSeconds = "sampled_at_monotonic_seconds"
        case sampledAtUnixSeconds = "sampled_at_unix_seconds"
    }
}

/// Immutable, corpus-produced clean references. The observer deliberately does
/// not learn or drift these references online; an offline corpus qualification step produces them.
public struct ImageQualityProfileSet: Sendable, Codable, Equatable {
    public static let supportedSchema = "swift-edge-vision.image-quality-profile/v1"

    public let schema: String
    public let cameraID: String
    public let zoneSpecSHA256: String
    public let tapWidth: Int
    public let tapHeight: Int
    public let day: ImageQualityReferenceProfile
    public let night: ImageQualityReferenceProfile

    public init(
        schema: String = ImageQualityProfileSet.supportedSchema,
        cameraID: String,
        zoneSpecSHA256: String,
        tapWidth: Int,
        tapHeight: Int,
        day: ImageQualityReferenceProfile,
        night: ImageQualityReferenceProfile
    ) {
        self.schema = schema
        self.cameraID = cameraID
        self.zoneSpecSHA256 = zoneSpecSHA256
        self.tapWidth = tapWidth
        self.tapHeight = tapHeight
        self.day = day
        self.night = night
    }

    enum CodingKeys: String, CodingKey {
        case schema, day, night
        case cameraID = "camera_id"
        case zoneSpecSHA256 = "zone_spec_sha256"
        case tapWidth = "tap_width"
        case tapHeight = "tap_height"
    }
}

public struct ImageQualityReferenceProfile: Sendable, Codable, Equatable {
    public let medianLuma: Double
    public let darkClippedFraction: Double
    public let brightClippedFraction: Double
    public let tiles: [ImageQualityTileReference]

    public init(
        medianLuma: Double,
        darkClippedFraction: Double,
        brightClippedFraction: Double,
        tiles: [ImageQualityTileReference]
    ) {
        self.medianLuma = medianLuma
        self.darkClippedFraction = darkClippedFraction
        self.brightClippedFraction = brightClippedFraction
        self.tiles = tiles
    }

    enum CodingKeys: String, CodingKey {
        case tiles
        case medianLuma = "median_luma"
        case darkClippedFraction = "dark_clipped_fraction"
        case brightClippedFraction = "bright_clipped_fraction"
    }
}

public struct ImageQualityTileReference: Sendable, Codable, Equatable {
    public let id: String
    public let contrast: Double
    public let gradient: Double

    public init(id: String, contrast: Double, gradient: Double) {
        self.id = id
        self.contrast = contrast
        self.gradient = gradient
    }
}

/// One-frame, pre-hysteresis result produced by the same feature and seed-rule
/// path as the live observer. Qualification tooling uses this to separate a
/// rule miss from expected entry/recovery latency.
public struct ImageQualitySampleAssessment: Sendable, Codable, Equatable {
    public let level: ImageQualityLevel
    public let reason: ImageQualityReason
    public let profile: String
    public let features: ImageQualityFeatures

    public init(
        level: ImageQualityLevel,
        reason: ImageQualityReason,
        profile: String,
        features: ImageQualityFeatures
    ) {
        self.level = level
        self.reason = reason
        self.profile = profile
        self.features = features
    }
}

/// Sparse image-observability observer. It has no alert/FSM/ZoneSpec authority.
/// All work is bounded to at most 12 tiles in the motorcycle critical region.
public actor ImageQualityMonitor {
    public struct Configuration: Sendable, Equatable {
        public let degradedRatio: Double
        public let unusableRatio: Double
        public let degradedAffectedTileFraction: Double
        public let unusableAffectedTileFraction: Double
        public let largeForegroundFraction: Double
        public let degradedEntrySamples: Int
        public let unusableEntrySamples: Int
        public let severeDarkEntrySamples: Int
        public let recoverySamples: Int

        public init(
            degradedRatio: Double = 0.65,
            unusableRatio: Double = 0.45,
            degradedAffectedTileFraction: Double = 0.50,
            unusableAffectedTileFraction: Double = 0.75,
            largeForegroundFraction: Double = 0.35,
            degradedEntrySamples: Int = 3,
            unusableEntrySamples: Int = 4,
            severeDarkEntrySamples: Int = 2,
            recoverySamples: Int = 4
        ) {
            self.degradedRatio = degradedRatio
            self.unusableRatio = unusableRatio
            self.degradedAffectedTileFraction = degradedAffectedTileFraction
            self.unusableAffectedTileFraction = unusableAffectedTileFraction
            self.largeForegroundFraction = largeForegroundFraction
            self.degradedEntrySamples = max(1, degradedEntrySamples)
            self.unusableEntrySamples = max(1, unusableEntrySamples)
            self.severeDarkEntrySamples = max(1, severeDarkEntrySamples)
            self.recoverySamples = max(1, recoverySamples)
        }
    }

    private struct Tile: Sendable, Equatable {
        let id: String
        let left: Int
        let top: Int
        let right: Int
        let bottom: Int
    }

    private struct TileFeatures: Sendable {
        let id: String
        let contrast: Double
        let gradient: Double
    }

    private struct ForegroundEvidence: Sendable, Equatable {
        let wholeFrameFraction: Double
        let criticalRegionFraction: Double
    }

    private enum Candidate {
        case good
        case degraded(ImageQualityReason)
        case unusable(ImageQualityReason, severeDark: Bool)
    }

    private struct Analysis {
        let candidate: Candidate
        let profile: String
        let features: ImageQualityFeatures

        var assessment: ImageQualitySampleAssessment {
            let verdict: (ImageQualityLevel, ImageQualityReason) = switch candidate {
            case .good:
                (.good, .clear)
            case .degraded(let reason):
                (.degraded, reason)
            case .unusable(let reason, _):
                (.unusable, reason)
            }
            return ImageQualitySampleAssessment(
                level: verdict.0,
                reason: verdict.1,
                profile: profile,
                features: features
            )
        }
    }

    private let configuration: Configuration
    private var zones: SceneZones
    private var profiles: ImageQualityProfileSet?
    private var baselineReason: ImageQualityReason
    private var tiles: [Tile]
    private var current: ImageQualitySnapshot
    private var degradedStreak = 0
    private var unusableStreak = 0
    private var severeDarkStreak = 0
    private var recoveryStreak = 0

    public init(
        zones: SceneZones,
        profiles: ImageQualityProfileSet?,
        configuration: Configuration = Configuration()
    ) {
        self.zones = zones
        self.configuration = configuration
        self.tiles = Self.makeTiles(zones: zones)
        if Self.profilesAreValid(profiles, zones: zones, tiles: tiles) {
            self.profiles = profiles
            self.baselineReason = .clear
            self.current = ImageQualitySnapshot(level: .good, reason: .awaitingSample)
        } else {
            let reason: ImageQualityReason = profiles == nil
                ? .baselineUnavailable : .baselineMismatch
            self.profiles = nil
            self.baselineReason = reason
            self.current = ImageQualitySnapshot(
                level: .degraded,
                reason: reason
            )
        }
    }

    public func snapshot() -> ImageQualitySnapshot { current }

    /// Zone revisions invalidate reference geometry. This never edits the
    /// ZoneSpec or learns a replacement profile; a corpus-produced exact-hash
    /// profile must be supplied before decisions resume.
    public func updateZoneSpec(_ updated: SceneZones, profiles: ImageQualityProfileSet? = nil) {
        zones = updated
        tiles = Self.makeTiles(zones: updated)
        resetStreaks()
        if Self.profilesAreValid(profiles, zones: updated, tiles: tiles) {
            self.profiles = profiles
            baselineReason = .clear
            current = ImageQualitySnapshot(level: .good, reason: .awaitingSample)
        } else {
            self.profiles = nil
            baselineReason = profiles == nil ? .baselineUnavailable : .baselineMismatch
            current = ImageQualitySnapshot(
                level: .degraded,
                reason: baselineReason
            )
        }
    }

    @discardableResult
    public func evaluate(
        _ frame: SceneLumaFrame,
        globalChange: Bool,
        sampledAtUnixSeconds: Double = Date().timeIntervalSince1970
    ) -> ImageQualitySnapshot {
        guard frame.width == zones.spec.calibration.tapSize[0],
              frame.height == zones.spec.calibration.tapSize[1],
              frame.pixels.count == frame.width * frame.height else {
            return inhibited(
                reason: .tapShapeMismatch,
                frame: frame,
                sampledAtUnixSeconds: sampledAtUnixSeconds
            )
        }
        guard let foreground = Self.foregroundEvidence(frame: frame, tiles: tiles) else {
            return inhibited(
                reason: .sampleInhibitedForegroundEvidenceUnavailable,
                frame: frame,
                sampledAtUnixSeconds: sampledAtUnixSeconds,
                wholeFrameForegroundFraction: Self.boundedFraction(frame.foregroundFraction)
            )
        }
        return evaluate(
            frame,
            globalChange: globalChange,
            foreground: foreground,
            sampledAtUnixSeconds: sampledAtUnixSeconds
        )
    }

    /// Offline qualification supplies the independently recorded critical
    /// scalar from its v2 manifest. Live code must use the mask-backed public
    /// entry point above and cannot fall back to this path.
    @discardableResult
    func evaluateQualified(
        _ frame: SceneLumaFrame,
        globalChange: Bool,
        criticalRegionForegroundFraction: Double,
        sampledAtUnixSeconds: Double
    ) -> ImageQualitySnapshot {
        guard frame.width == zones.spec.calibration.tapSize[0],
              frame.height == zones.spec.calibration.tapSize[1],
              frame.pixels.count == frame.width * frame.height,
              let wholeFrameFraction = Self.boundedFraction(frame.foregroundFraction),
              let criticalRegionFraction = Self.boundedFraction(
                  criticalRegionForegroundFraction
              ) else {
            return inhibited(
                reason: .sampleInhibitedForegroundEvidenceUnavailable,
                frame: frame,
                sampledAtUnixSeconds: sampledAtUnixSeconds,
                wholeFrameForegroundFraction: Self.boundedFraction(frame.foregroundFraction)
            )
        }
        return evaluate(
            frame,
            globalChange: globalChange,
            foreground: ForegroundEvidence(
                wholeFrameFraction: wholeFrameFraction,
                criticalRegionFraction: criticalRegionFraction
            ),
            sampledAtUnixSeconds: sampledAtUnixSeconds
        )
    }

    private func evaluate(
        _ frame: SceneLumaFrame,
        globalChange: Bool,
        foreground: ForegroundEvidence,
        sampledAtUnixSeconds: Double
    ) -> ImageQualitySnapshot {
        guard let profiles else {
            return inhibited(
                reason: baselineReason,
                frame: frame,
                sampledAtUnixSeconds: sampledAtUnixSeconds,
                foreground: foreground
            )
        }
        guard globalChange == false else {
            return inhibited(
                reason: .sampleInhibitedGlobalChange,
                frame: frame,
                sampledAtUnixSeconds: sampledAtUnixSeconds,
                foreground: foreground
            )
        }
        guard foreground.criticalRegionFraction < configuration.largeForegroundFraction else {
            return inhibited(
                reason: .sampleInhibitedForeground,
                frame: frame,
                sampledAtUnixSeconds: sampledAtUnixSeconds,
                foreground: foreground
            )
        }

        guard let analysis = Self.analyze(
            frame,
            zones: zones,
            profiles: profiles,
            configuration: configuration,
            tiles: tiles,
            foreground: foreground
        ) else {
            return inhibited(
                reason: .baselineMismatch,
                frame: frame,
                sampledAtUnixSeconds: sampledAtUnixSeconds,
                foreground: foreground
            )
        }
        apply(
            analysis.candidate,
            profile: analysis.profile,
            features: analysis.features,
            frame: frame,
            sampledAtUnixSeconds: sampledAtUnixSeconds
        )
        return current
    }

    /// Corpus/scorer helper: produce immutable reference features from one
    /// explicitly labelled-clean frame. Production never calls this online.
    public static func referenceProfile(
        from frame: SceneLumaFrame,
        zones: SceneZones
    ) -> ImageQualityReferenceProfile? {
        let tiles = makeTiles(zones: zones)
        guard frame.width == zones.spec.calibration.tapSize[0],
              frame.height == zones.spec.calibration.tapSize[1],
              frame.pixels.count == frame.width * frame.height,
              !tiles.isEmpty else { return nil }
        let allPixels = tiles.flatMap { pixels(for: $0, frame: frame) }
        let percentiles = percentiles(allPixels)
        return ImageQualityReferenceProfile(
            medianLuma: percentiles.p50,
            darkClippedFraction: fraction(allPixels) { $0 <= 24 },
            brightClippedFraction: fraction(allPixels) { $0 >= 235 },
            tiles: tiles.map { tile in
                let measured = features(for: tile, frame: frame)
                return ImageQualityTileReference(
                    id: measured.id,
                    contrast: measured.contrast,
                    gradient: measured.gradient
                )
            }
        )
    }

    /// Build a robust immutable reference by taking the component-wise median
    /// of explicitly labelled-clean detector-native frames. The same tile
    /// extraction above is used for every source frame.
    public static func referenceProfile(
        from frames: [SceneLumaFrame],
        zones: SceneZones
    ) -> ImageQualityReferenceProfile? {
        guard !frames.isEmpty else { return nil }
        let references = frames.compactMap { referenceProfile(from: $0, zones: zones) }
        guard references.count == frames.count,
              let first = references.first else { return nil }
        let expectedIDs = first.tiles.map(\.id)
        guard references.allSatisfy({ $0.tiles.map(\.id) == expectedIDs }) else { return nil }
        return ImageQualityReferenceProfile(
            medianLuma: median(references.map(\.medianLuma)),
            darkClippedFraction: median(references.map(\.darkClippedFraction)),
            brightClippedFraction: median(references.map(\.brightClippedFraction)),
            tiles: expectedIDs.map { id in
                ImageQualityTileReference(
                    id: id,
                    contrast: median(references.compactMap {
                        $0.tiles.first(where: { $0.id == id })?.contrast
                    }),
                    gradient: median(references.compactMap {
                        $0.tiles.first(where: { $0.id == id })?.gradient
                    })
                )
            }
        )
    }

    /// Score one frame before entry/recovery hysteresis. Returns nil for a
    /// malformed frame or mismatched profile. Production `evaluate` delegates
    /// to this exact analysis path after its inhibition gates.
    public static func assess(
        _ frame: SceneLumaFrame,
        zones: SceneZones,
        profiles: ImageQualityProfileSet,
        configuration: Configuration = Configuration(),
        criticalRegionForegroundFraction: Double
    ) -> ImageQualitySampleAssessment? {
        let tiles = makeTiles(zones: zones)
        guard profilesAreValid(profiles, zones: zones, tiles: tiles),
              let wholeFrameFraction = boundedFraction(frame.foregroundFraction),
              let criticalRegionFraction = boundedFraction(
                  criticalRegionForegroundFraction
              ) else { return nil }
        return analyze(
            frame,
            zones: zones,
            profiles: profiles,
            configuration: configuration,
            tiles: tiles,
            foreground: ForegroundEvidence(
                wholeFrameFraction: wholeFrameFraction,
                criticalRegionFraction: criticalRegionFraction
            )
        )?.assessment
    }

    private static func analyze(
        _ frame: SceneLumaFrame,
        zones: SceneZones,
        profiles: ImageQualityProfileSet,
        configuration: Configuration,
        tiles: [Tile],
        foreground: ForegroundEvidence
    ) -> Analysis? {
        guard frame.width == zones.spec.calibration.tapSize[0],
              frame.height == zones.spec.calibration.tapSize[1],
              frame.pixels.count == frame.width * frame.height,
              !tiles.isEmpty else { return nil }
        let observedTiles = tiles.map { features(for: $0, frame: frame) }
        let allPixels = tiles.flatMap { pixels(for: $0, frame: frame) }
        guard !allPixels.isEmpty else { return nil }
        let percentiles = percentiles(allPixels)
        let darkFraction = fraction(allPixels) { $0 <= 24 }
        let brightFraction = fraction(allPixels) { $0 >= 235 }
        let selected: (name: String, value: ImageQualityReferenceProfile)
        let dayDistance = abs(percentiles.p50 - profiles.day.medianLuma)
        let nightDistance = abs(percentiles.p50 - profiles.night.medianLuma)
        if dayDistance <= nightDistance {
            selected = ("day", profiles.day)
        } else {
            selected = ("night", profiles.night)
        }
        let referenceByID = Dictionary(uniqueKeysWithValues: selected.value.tiles.map { ($0.id, $0) })
        let ratios = observedTiles.compactMap { observed -> (Double, Double)? in
            guard let reference = referenceByID[observed.id],
                  reference.contrast > 0, reference.gradient > 0 else { return nil }
            return (
                observed.contrast / reference.contrast,
                observed.gradient / reference.gradient
            )
        }
        guard ratios.count == tiles.count else { return nil }
        let contrastRatio = median(ratios.map(\.0))
        let gradientRatio = median(ratios.map(\.1))
        let affected = Double(ratios.count { pair in
            min(pair.0, pair.1) < configuration.degradedRatio
        }) / Double(ratios.count)
        let measured = ImageQualityFeatures(
            lumaP10: percentiles.p10,
            lumaP50: percentiles.p50,
            lumaP90: percentiles.p90,
            darkClippedFraction: darkFraction,
            brightClippedFraction: brightFraction,
            contrastRatio: contrastRatio,
            gradientRatio: gradientRatio,
            affectedTileFraction: affected,
            foregroundFraction: foreground.wholeFrameFraction,
            criticalRegionForegroundFraction: foreground.criticalRegionFraction
        )
        return Analysis(
            candidate: classify(
                features: measured,
                reference: selected.value,
                configuration: configuration
            ),
            profile: selected.name,
            features: measured
        )
    }

    private static func classify(
        features: ImageQualityFeatures,
        reference: ImageQualityReferenceProfile,
        configuration: Configuration
    ) -> Candidate {
        let lumaRatio = features.lumaP50 / max(reference.medianLuma, 1)
        let severeDark = (lumaRatio < 0.35 && features.darkClippedFraction >= 0.70)
            || features.lumaP90 <= 32
        if severeDark {
            return .unusable(.tooDarkToVerify, severeDark: true)
        }
        if features.contrastRatio < configuration.unusableRatio,
           features.gradientRatio < configuration.unusableRatio,
           features.affectedTileFraction >= configuration.unusableAffectedTileFraction {
            return .unusable(.possibleFogOrCondensation, severeDark: false)
        }
        let reflectionDelta = features.brightClippedFraction - reference.brightClippedFraction
        if features.brightClippedFraction >= 0.15, reflectionDelta >= 0.10 {
            return .degraded(.possibleReflectionOrGlare)
        }
        if features.contrastRatio < configuration.degradedRatio,
           features.gradientRatio < configuration.degradedRatio,
           features.affectedTileFraction >= configuration.degradedAffectedTileFraction {
            return .degraded(.possibleFogOrCondensation)
        }
        if min(features.contrastRatio, features.gradientRatio) < configuration.degradedRatio,
           features.affectedTileFraction >= configuration.degradedAffectedTileFraction {
            return .degraded(.lowDetailOrContrast)
        }
        return .good
    }

    private func apply(
        _ candidate: Candidate,
        profile: String,
        features: ImageQualityFeatures,
        frame: SceneLumaFrame,
        sampledAtUnixSeconds: Double
    ) {
        switch candidate {
        case .good:
            degradedStreak = 0
            unusableStreak = 0
            severeDarkStreak = 0
            recoveryStreak += 1
            if current.level == .good || recoveryStreak >= configuration.recoverySamples {
                current = snapshot(
                    level: .good,
                    reason: .clear,
                    profile: profile,
                    features: features,
                    transitionStreak: 0,
                    recoveryStreak: recoveryStreak,
                    frame: frame,
                    sampledAtUnixSeconds: sampledAtUnixSeconds
                )
            } else {
                current = snapshot(
                    level: current.level,
                    reason: current.reason,
                    profile: profile,
                    features: features,
                    transitionStreak: 0,
                    recoveryStreak: recoveryStreak,
                    frame: frame,
                    sampledAtUnixSeconds: sampledAtUnixSeconds
                )
            }

        case .degraded(let reason):
            unusableStreak = 0
            severeDarkStreak = 0
            degradedStreak += 1
            if current.level == .unusable {
                recoveryStreak += 1
                if recoveryStreak >= configuration.recoverySamples {
                    current = snapshot(
                        level: .degraded,
                        reason: reason,
                        profile: profile,
                        features: features,
                        transitionStreak: degradedStreak,
                        recoveryStreak: recoveryStreak,
                        frame: frame,
                        sampledAtUnixSeconds: sampledAtUnixSeconds
                    )
                } else {
                    current = snapshot(
                        level: .unusable,
                        reason: current.reason,
                        profile: profile,
                        features: features,
                        transitionStreak: degradedStreak,
                        recoveryStreak: recoveryStreak,
                        frame: frame,
                        sampledAtUnixSeconds: sampledAtUnixSeconds
                    )
                }
            } else if current.level == .degraded
                || degradedStreak >= configuration.degradedEntrySamples {
                recoveryStreak = 0
                current = snapshot(
                    level: .degraded,
                    reason: reason,
                    profile: profile,
                    features: features,
                    transitionStreak: degradedStreak,
                    recoveryStreak: 0,
                    frame: frame,
                    sampledAtUnixSeconds: sampledAtUnixSeconds
                )
            } else {
                recoveryStreak = 0
                current = snapshot(
                    level: current.level,
                    reason: current.reason,
                    profile: profile,
                    features: features,
                    transitionStreak: degradedStreak,
                    recoveryStreak: 0,
                    frame: frame,
                    sampledAtUnixSeconds: sampledAtUnixSeconds
                )
            }

        case .unusable(let reason, let severeDark):
            recoveryStreak = 0
            degradedStreak += 1
            unusableStreak += 1
            severeDarkStreak = severeDark ? severeDarkStreak + 1 : 0
            let entrySamples = severeDark
                ? configuration.severeDarkEntrySamples
                : configuration.unusableEntrySamples
            if current.level == .unusable || (severeDark ? severeDarkStreak : unusableStreak) >= entrySamples {
                current = snapshot(
                    level: .unusable,
                    reason: reason,
                    profile: profile,
                    features: features,
                    transitionStreak: severeDark ? severeDarkStreak : unusableStreak,
                    recoveryStreak: 0,
                    frame: frame,
                    sampledAtUnixSeconds: sampledAtUnixSeconds
                )
            } else if current.level == .degraded
                || degradedStreak >= configuration.degradedEntrySamples {
                current = snapshot(
                    level: .degraded,
                    reason: reason,
                    profile: profile,
                    features: features,
                    transitionStreak: severeDark ? severeDarkStreak : unusableStreak,
                    recoveryStreak: 0,
                    frame: frame,
                    sampledAtUnixSeconds: sampledAtUnixSeconds
                )
            } else {
                current = snapshot(
                    level: current.level,
                    reason: current.reason,
                    profile: profile,
                    features: features,
                    transitionStreak: severeDark ? severeDarkStreak : unusableStreak,
                    recoveryStreak: 0,
                    frame: frame,
                    sampledAtUnixSeconds: sampledAtUnixSeconds
                )
            }
        }
    }

    private func inhibited(
        reason: ImageQualityReason,
        frame: SceneLumaFrame,
        sampledAtUnixSeconds: Double,
        foreground: ForegroundEvidence? = nil,
        wholeFrameForegroundFraction: Double? = nil
    ) -> ImageQualitySnapshot {
        resetStreaks()
        let inhibitedLevel: ImageQualityLevel = switch reason {
        case .baselineUnavailable, .baselineMismatch, .tapShapeMismatch:
            .degraded
        case .sampleInhibitedForegroundEvidenceUnavailable:
            current.level == .unusable ? .unusable : .degraded
        default:
            current.level
        }
        current = ImageQualitySnapshot(
            level: inhibitedLevel,
            reason: reason,
            profile: current.profile,
            features: current.features,
            wholeFrameForegroundFraction: foreground?.wholeFrameFraction
                ?? wholeFrameForegroundFraction,
            criticalRegionForegroundFraction: foreground?.criticalRegionFraction,
            sampledAtMonotonicSeconds: frame.monotonicSeconds,
            sampledAtUnixSeconds: sampledAtUnixSeconds
        )
        return current
    }

    private func snapshot(
        level: ImageQualityLevel,
        reason: ImageQualityReason,
        profile: String,
        features: ImageQualityFeatures,
        transitionStreak: Int,
        recoveryStreak: Int,
        frame: SceneLumaFrame,
        sampledAtUnixSeconds: Double
    ) -> ImageQualitySnapshot {
        ImageQualitySnapshot(
            level: level,
            reason: reason,
            profile: profile,
            features: features,
            wholeFrameForegroundFraction: features.foregroundFraction,
            criticalRegionForegroundFraction: features.criticalRegionForegroundFraction,
            transitionStreak: transitionStreak,
            recoveryStreak: recoveryStreak,
            sampledAtMonotonicSeconds: frame.monotonicSeconds,
            sampledAtUnixSeconds: sampledAtUnixSeconds
        )
    }

    private func resetStreaks() {
        degradedStreak = 0
        unusableStreak = 0
        severeDarkStreak = 0
        recoveryStreak = 0
    }

    private static func profilesAreValid(
        _ profiles: ImageQualityProfileSet?,
        zones: SceneZones,
        tiles: [Tile]
    ) -> Bool {
        guard let profiles,
              profiles.schema == ImageQualityProfileSet.supportedSchema,
              profiles.cameraID == zones.spec.cameraId,
              profiles.zoneSpecSHA256 == zones.calibrationHash,
              profiles.tapWidth == zones.spec.calibration.tapSize[0],
              profiles.tapHeight == zones.spec.calibration.tapSize[1],
              !tiles.isEmpty else { return false }
        let expected = Set(tiles.map(\.id))
        for profile in [profiles.day, profiles.night] {
            guard profile.medianLuma.isFinite,
                  (1...255).contains(profile.medianLuma),
                  profile.darkClippedFraction.isFinite,
                  (0...1).contains(profile.darkClippedFraction),
                  profile.brightClippedFraction.isFinite,
                  (0...1).contains(profile.brightClippedFraction),
                  Set(profile.tiles.map(\.id)) == expected,
                  profile.tiles.count == expected.count,
                  profile.tiles.allSatisfy({
                      $0.contrast.isFinite && (0...255).contains($0.contrast)
                          && $0.gradient.isFinite && (0...255).contains($0.gradient)
                  }) else { return false }
        }
        return true
    }

    private static func makeTiles(zones: SceneZones) -> [Tile] {
        let targetZones: [Zone] = [.motorcycleBuffer, .motorcycle]
        let polygons = targetZones.compactMap { zones.polygon(for: $0) }
        guard !polygons.isEmpty else { return [] }
        let points = polygons.flatMap { $0 }
        let sourceWidth = Double(zones.spec.frameSize[0])
        let sourceHeight = Double(zones.spec.frameSize[1])
        let tapWidth = zones.spec.calibration.tapSize[0]
        let tapHeight = zones.spec.calibration.tapSize[1]
        guard sourceWidth > 0, sourceHeight > 0, tapWidth > 0, tapHeight > 0 else { return [] }

        // Multiply first so identity scaling stays exact (for example,
        // 110 * 180 / 180 == 110). Dividing first can round just above an
        // integral endpoint and make ceil() grow the ROI by one pixel.
        let left = max(0, Int(floor(
            (points.map(\.x).min() ?? 0) * Double(tapWidth) / sourceWidth
        )))
        let right = min(tapWidth, Int(ceil(
            (points.map(\.x).max() ?? sourceWidth) * Double(tapWidth) / sourceWidth
        )))
        let top = max(0, Int(floor(
            (points.map(\.y).min() ?? 0) * Double(tapHeight) / sourceHeight
        )))
        let bottom = min(tapHeight, Int(ceil(
            (points.map(\.y).max() ?? sourceHeight) * Double(tapHeight) / sourceHeight
        )))
        guard right - left >= 4, bottom - top >= 3 else { return [] }

        let columns = 4
        let rows = 3
        return (0..<rows).flatMap { row in
            (0..<columns).compactMap { column -> Tile? in
                let tileLeft = left + (right - left) * column / columns
                let tileRight = left + (right - left) * (column + 1) / columns
                let tileTop = top + (bottom - top) * row / rows
                let tileBottom = top + (bottom - top) * (row + 1) / rows
                guard tileRight > tileLeft, tileBottom > tileTop else { return nil }
                return Tile(
                    id: "r\(row)c\(column)",
                    left: tileLeft,
                    top: tileTop,
                    right: tileRight,
                    bottom: tileBottom
                )
            }
        }
    }

    private static func boundedFraction(_ value: Double) -> Double? {
        value.isFinite && (0...1).contains(value) ? value : nil
    }

    private static func foregroundEvidence(
        frame: SceneLumaFrame,
        tiles: [Tile]
    ) -> ForegroundEvidence? {
        guard let wholeFrameFraction = boundedFraction(frame.foregroundFraction),
              let mask = frame.foregroundMask,
              mask.count == frame.width * frame.height,
              mask.allSatisfy({ $0 == 0 || $0 == 1 }),
              !tiles.isEmpty else { return nil }

        var criticalForegroundPixels = 0
        var criticalPixels = 0
        for tile in tiles {
            for y in tile.top..<tile.bottom {
                let offset = y * frame.width
                for x in tile.left..<tile.right {
                    criticalForegroundPixels += Int(mask[offset + x])
                    criticalPixels += 1
                }
            }
        }
        guard criticalPixels > 0 else { return nil }
        return ForegroundEvidence(
            wholeFrameFraction: wholeFrameFraction,
            criticalRegionFraction: Double(criticalForegroundPixels) / Double(criticalPixels)
        )
    }

    private static func pixels(for tile: Tile, frame: SceneLumaFrame) -> [UInt8] {
        var result: [UInt8] = []
        result.reserveCapacity((tile.right - tile.left) * (tile.bottom - tile.top))
        for y in tile.top..<tile.bottom {
            let offset = y * frame.width
            result.append(contentsOf: frame.pixels[(offset + tile.left)..<(offset + tile.right)])
        }
        return result
    }

    private static func features(for tile: Tile, frame: SceneLumaFrame) -> TileFeatures {
        let values = pixels(for: tile, frame: frame)
        let p = percentiles(values)
        var gradientTotal = 0.0
        var gradientCount = 0
        for y in tile.top..<tile.bottom {
            for x in tile.left..<tile.right {
                let index = y * frame.width + x
                if x + 1 < tile.right {
                    gradientTotal += abs(Double(frame.pixels[index]) - Double(frame.pixels[index + 1]))
                    gradientCount += 1
                }
                if y + 1 < tile.bottom {
                    gradientTotal += abs(Double(frame.pixels[index]) - Double(frame.pixels[index + frame.width]))
                    gradientCount += 1
                }
            }
        }
        return TileFeatures(
            id: tile.id,
            contrast: p.p90 - p.p10,
            gradient: gradientCount > 0 ? gradientTotal / Double(gradientCount) : 0
        )
    }

    private static func percentiles(_ values: [UInt8]) -> (p10: Double, p50: Double, p90: Double) {
        guard !values.isEmpty else { return (0, 0, 0) }
        let sorted = values.sorted()
        func value(_ fraction: Double) -> Double {
            Double(sorted[Int((Double(sorted.count - 1) * fraction).rounded(.down))])
        }
        return (value(0.10), value(0.50), value(0.90))
    }

    private static func fraction(_ values: [UInt8], matching predicate: (UInt8) -> Bool) -> Double {
        guard !values.isEmpty else { return 0 }
        return Double(values.count(where: predicate)) / Double(values.count)
    }

    private static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        if sorted.count.isMultiple(of: 2) {
            return (sorted[middle - 1] + sorted[middle]) / 2
        }
        return sorted[middle]
    }
}
