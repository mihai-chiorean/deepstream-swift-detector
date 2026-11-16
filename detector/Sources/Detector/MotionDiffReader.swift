// MotionDiffReader.swift
// T-merge: this file previously owned the independent motion-diff pipeline
// (rtspsrc → nvv4l2decoder → tee → [motion_sink, shm_sink]).
//
// After T-merge all pipeline logic lives in GStreamerFrameReader.swift under
// UnifiedPipelineReader. The public surface previously exposed by
// MotionDiffReaderWrapper is now on GStreamerReader.
//
// This file is intentionally minimal. It exists only to keep the
// MOTION_DIFF_ENABLED opt-in gate visible near its historical home and to
// provide the MotionDiffReaderWrapper type alias used during the transition.
// T-clip and T-audit2 may delete it entirely.

import CGStreamer
import DetectorCore
import Logging

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

// MARK: - MotionDiffReaderWrapper (delegation shim)

/// Thin shim retained for Detector.swift call-site compatibility.
///
/// Previously this type owned an independent GStreamer pipeline. After T-merge
/// it delegates to the unified GStreamerReader which already owns the shared
/// pipeline and the motion-diff branch within it.
///
/// Callers should transition to using GStreamerReader directly.
struct MotionDiffReaderWrapper: Sendable {
    private let reader: GStreamerReader

    /// Returns nil when MOTION_DIFF_ENABLED is not set to "1".
    static func makeIfEnabled(stream: StreamConfig, reader: GStreamerReader) -> MotionDiffReaderWrapper? {
        guard let ptr = getenv("MOTION_DIFF_ENABLED"),
              String(cString: ptr) == "1" else { return nil }
        return MotionDiffReaderWrapper(reader: reader)
    }

    private init(reader: GStreamerReader) {
        self.reader = reader
    }

    /// Build the SHM capture callbacks suitable for injecting into TriggerEngine.
    func makeShmCallbacks() async -> (
        start: (@Sendable (String, UInt64) -> Bool)?,
        finalize: (@Sendable () -> String?)?
    ) {
        await reader.makeShmCallbacks()
    }
}
