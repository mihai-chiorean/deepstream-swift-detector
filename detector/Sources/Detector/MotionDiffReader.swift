// MotionDiffReader.swift
// Gates the SHM capture callbacks on MOTION_DIFF_ENABLED.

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

// MARK: - MotionDiffReaderWrapper

/// Exposes `GStreamerReader`'s SHM callbacks only when MOTION_DIFF_ENABLED=1.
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

    func makeShmCallbacks() async -> (
        start: (@Sendable (String, UInt64) -> Bool)?,
        finalize: (@Sendable () -> String?)?
    ) {
        await reader.makeShmCallbacks()
    }
}
