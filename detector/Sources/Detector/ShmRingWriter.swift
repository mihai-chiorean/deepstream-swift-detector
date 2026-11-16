// ShmRingWriter.swift
// Swift wrapper around the SEVShmWriter C shim.
//
// Lifecycle:
//   Create one ShmRingWriter per camera stream when SHM_RING_ENABLED=1.
//   startCapture / finalizeCapture are called from TriggerEngine.fire()
//   via the shmCaptureStart / shmCaptureFinalize callbacks injected into
//   TriggerEngine.init().
//
// Thread safety:
//   All methods forward to sev_shm_writer_* which is mutex-protected
//   internally.  Swift callers can hold any isolation domain.
//
// SEVShmWriter is an incomplete/opaque C struct (typedef struct SEVShmWriter
// SEVShmWriter;).  Swift imports C functions taking SEVShmWriter* as taking
// OpaquePointer.  We store the pointer as OpaquePointer throughout.
//
// For sev_shm_sink_install_callback(appsink, writer) — which takes
// SEVShmWriter* as its second argument — Swift also sees it as OpaquePointer.

import CGStreamer
import Logging

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

final class ShmRingWriter: @unchecked Sendable {

    // MARK: C writer pointer (opaque)

    /// OpaquePointer wrapping SEVShmWriter*.  Never nil after successful init.
    private let writer: OpaquePointer

    private let logger: Logger

    // MARK: Init

    /// - Parameters:
    ///   - width:     Frame width (typically 1920).
    ///   - height:    Frame height (typically 1080).
    ///   - ramFrames: RAM ringbuf capacity (default 75 = 3 s @ 25 fps).
    ///   - outputDir: Where to write per-trigger .bin files.
    ///   - sampleFPS: Approximate write rate during live capture.
    init?(
        width: UInt32 = 1920,
        height: UInt32 = 1080,
        ramFrames: UInt32 = 75,
        outputDir: String = "/dev/sev-shm",
        sampleFPS: UInt32 = 5
    ) {
        self.logger = Logger(label: "ShmRingWriter")

        // sev_shm_writer_new returns SEVShmWriter*.
        // Swift sees incomplete C structs as OpaquePointer in function signatures.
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

    // MARK: Pipeline wiring

    /// The raw OpaquePointer for passing to sev_shm_sink_install_callback.
    var rawWriter: OpaquePointer { writer }

    // MARK: Capture control

    /// Called from TriggerEngine.fire() after debounce passes.
    ///
    /// - Parameters:
    ///   - triggerUUID: The trigger's UUID string (36 chars canonical).
    ///   - startNs:     Preroll cutoff: ring frames with timestamp >= startNs are
    ///                  included as preroll.
    /// - Returns: True on success.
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

    /// Called from TriggerEngine.fire() after the motion-quiet bail.
    ///
    /// - Returns: Absolute path of the finalized file, or nil on error.
    func finalizeCapture() -> String? {
        guard let rawPath = sev_shm_writer_finalize_capture(writer) else {
            logger.error("ShmRingWriter: finalizeCapture returned nil")
            return nil
        }
        let path = String(cString: rawPath)
        free(rawPath)   // sev_shm_writer_finalize_capture returns a malloc'd string
        logger.info("ShmRingWriter: capture finalized", metadata: ["path": "\(path)"])
        return path
    }
}
