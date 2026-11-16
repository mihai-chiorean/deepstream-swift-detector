// Owns one SEVShmWriter (an opaque C struct, imported as OpaquePointer) per
// stream. TriggerEngine drives startCapture/finalizeCapture through injected
// callbacks. Every sev_shm_writer_* call takes the writer's internal mutex,
// which is what the @unchecked Sendable relies on.

import CGStreamer
import Logging

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

final class ShmRingWriter: @unchecked Sendable {

    private let writer: OpaquePointer

    private let logger: Logger

    /// - Parameters:
    ///   - ramFrames: Preroll ring capacity in frames.
    ///   - sampleFPS: Approximate write rate during a live capture.
    init?(
        width: UInt32 = 1920,
        height: UInt32 = 1080,
        ramFrames: UInt32 = 75,
        outputDir: String = "/dev/sev-shm",
        sampleFPS: UInt32 = 5
    ) {
        self.logger = Logger(label: "ShmRingWriter")

        guard let raw: OpaquePointer = outputDir.withCString({ dir in
            sev_shm_writer_new(width, height, ramFrames, dir, sampleFPS)
        }) else {
            logger.error("ShmRingWriter: sev_shm_writer_new failed")
            return nil
        }
        self.writer = raw
        logger.info("ShmRingWriter: created",
                    metadata: [
                        "width": "\(width)",
                        "height": "\(height)",
                        "ramFrames": "\(ramFrames)",
                        "outputDir": "\(outputDir)",
                        "sampleFPS": "\(sampleFPS)",
                    ])
    }

    deinit {
        sev_shm_writer_destroy(writer)
    }

    /// For sev_shm_sink_install_callback. Valid for the lifetime of `self`.
    var rawWriter: OpaquePointer { writer }

    /// Ring frames with timestamps at or after `startNs` become preroll.
    @discardableResult
    func startCapture(triggerUUID: String, startNs: UInt64) -> Bool {
        let result = triggerUUID.withCString { uuidCStr in
            sev_shm_writer_start_capture(writer, uuidCStr, startNs)
        }
        if result != 0 {
            logger.error("ShmRingWriter: startCapture failed", metadata: [
                "uuid": "\(triggerUUID)",
                "startNs": "\(startNs)",
            ])
            return false
        }
        logger.debug("ShmRingWriter: capture started", metadata: [
            "uuid": "\(triggerUUID)",
        ])
        return true
    }

    /// Absolute path of the finished file, or nil on error.
    func finalizeCapture() -> String? {
        guard let rawPath = sev_shm_writer_finalize_capture(writer) else {
            logger.error("ShmRingWriter: finalizeCapture returned nil")
            return nil
        }
        let path = String(cString: rawPath)
        free(rawPath)  // malloc'd by the C writer
        logger.info("ShmRingWriter: capture finalized", metadata: ["path": "\(path)"])
        return path
    }
}
