// TriggerAuditLog.swift
// Append-only JSONL writer for trigger events (Epic 3.5).
//
// One line per Trigger, flushed immediately after each write.
// File path is configurable via TRIGGER_AUDIT_PATH; default /data/log/detector/triggers.jsonl.
// logrotate handles rotation — this actor does not rotate.
//
// Concurrency: actor-isolated; writes are serialised.  Not a hot path
// (< a few triggers per minute), so flush-per-write is acceptable.
//
// Schema note (debounce gate):
//   Suppressed triggers carry `"gated":"debounce"` in the JSON row.
//   When "gated" is absent (nil), the trigger passed the debounce gate.
//   Design choice: gated is a parameter to append/encodeLine rather than a field
//   on Trigger itself.  Trigger is a public value type shared with downstream
//   consumers that have no concept of "was this gated". Keeping it separate
//   avoids polluting the hot-path Trigger struct.
//
// Schema note:
//   When the SHM ring writer finalizes a per-trigger file, the absolute path is
//   recorded in "shm_clip_path".  This field is absent on triggers where
//   SHM_RING_ENABLED is not set or the capture failed.
//
// Schema note:
//   `AuditLogExtras` carries optional v2 fields (zones array, future FSM event
//   metadata).  Fields are emitted only when set so the JSONL stays compact when
//   no extras are present.  Caller (TriggerEngine) populates `zones` from
//   SceneZones when SCENE_ZONES_PATH or SCENE_ZONES_JSON is configured; the
//   field is absent — distinct from `[]` — when no ZoneSpec is loaded.

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

import Logging

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

public actor TriggerAuditLog {

    private let path: String
    private var fd: Int32 = -1
    private let logger: Logger
    /// Optional callback invoked once per write failure (after reopen attempt).
    /// Caller wires this to a Prometheus counter; nil = no-op.
    private let onWriteFailure: (@Sendable () -> Void)?
    /// Task running the 60-second heartbeat loop.
    private var heartbeatTask: Task<Void, Never>?

    public init(onWriteFailure: (@Sendable () -> Void)? = nil) {
        if let ptr = getenv("TRIGGER_AUDIT_PATH") {
            path = String(cString: ptr)
        } else {
            path = "/data/log/detector/triggers.jsonl"
        }
        logger = Logger(label: "TriggerAuditLog")
        self.onWriteFailure = onWriteFailure
    }

    /// For tests: initialise with an explicit path.
    public init(path: String, onWriteFailure: (@Sendable () -> Void)? = nil) {
        self.path = path
        self.logger = Logger(label: "TriggerAuditLog")
        self.onWriteFailure = onWriteFailure
    }

    /// Open or create the audit log file.  Must be called before `append`.
    public func open() {
        // Best-effort recursive parent directory creation.  Single-level mkdir
        // fails when intermediate ancestors are missing — and the default
        // /data/log/detector path on Jetson always starts from a fresh empty
        // /data persist mount, so /data/log itself doesn't exist either.
        let dir = parentDir(of: path)
        if !dir.isEmpty {
            mkdirRecursive(dir, mode: 0o755)
        }

        let opened = Glibc.open(path, O_WRONLY | O_CREAT | O_APPEND, mode_t(0o644))
        if opened < 0 {
            logger.error("TriggerAuditLog: failed to open \(path)")
        } else {
            fd = opened
            logger.info("TriggerAuditLog: opened \(path)")
        }
    }

    /// Start a periodic heartbeat that appends a sentinel row every 60 s.
    /// The heartbeat's file-mtime movement is the canary: if the file stops
    /// updating but the process is alive, the fd is wedged again.
    /// Must be called after `open()`.  Safe to call multiple times (cancels
    /// any existing heartbeat first).
    public func startHeartbeat() {
        heartbeatTask?.cancel()
        heartbeatTask = Task { [weak self = self] in
            // Yield once so the caller's await startHeartbeat() returns before
            // the first sleep — keeps the startup path clean.
            await Task.yield()
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 60_000_000_000)
                guard !Task.isCancelled else { break }
                await self?.appendHeartbeat()
            }
        }
    }

    /// Cancel the heartbeat task.  Should be called from the shutdown path
    /// before `close()` so the heartbeat does not race with fd teardown.
    public func stopHeartbeat() {
        heartbeatTask?.cancel()
        heartbeatTask = nil
    }

    /// Best-effort `mkdir -p` over a path. EEXIST is fine; any other error is
    /// silently absorbed because the eventual `open()` will report a clearer
    /// failure if the path is genuinely unwritable.
    private func mkdirRecursive(_ path: String, mode: mode_t) {
        let parts = path.split(separator: "/", omittingEmptySubsequences: true)
        var built = path.hasPrefix("/") ? "" : "."
        for p in parts {
            built += "/\(p)"
            _ = mkdir(built, mode)
        }
    }

    /// Close the file descriptor.
    public func close() {
        stopHeartbeat()
        guard fd >= 0 else { return }
        _ = Glibc.close(fd)
        fd = -1
    }

    /// Serialise and append one trigger to the log.  Atomic line write + flush.
    ///
    /// - Parameters:
    ///   - trigger:     The trigger to record.
    ///   - gated:       Suppression reason string, or nil if the trigger passed debounce.
    ///   - shmClipPath: Absolute path of the per-trigger SHM ring file produced by
    ///                  SEVShmWriter, or nil when SHM ring is disabled or failed.
    ///   - extras:      Optional v2 extension fields (zones, future FSM metadata).
    public func append(
        _ trigger: Trigger,
        gated: String? = nil,
        shmClipPath: String? = nil,
        extras: AuditLogExtras? = nil
    ) {
        let line = Self.encodeLine(trigger, gated: gated, shmClipPath: shmClipPath, extras: extras)
        writeLine(line)
    }

    // MARK: - Test support

    /// Close the underlying OS fd without updating `self.fd`, simulating the
    /// wedge scenario (fd still looks valid but all writes return EBADF).
    /// For use with `@testable import DetectorCore` only.
    func _invalidateFdForTesting() {
        guard fd >= 0 else { return }
        _ = Glibc.close(fd)
        // Intentionally leave self.fd pointing at the now-closed fd number.
    }

    // MARK: - Internal write helpers

    /// Appends a heartbeat sentinel row (no `id` field — verifier skips it).
    private func appendHeartbeat() {
        var ts: timespec = timespec()
        clock_gettime(CLOCK_REALTIME, &ts)
        let tsNs = UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
        let line = "{\"schema_version\":1,\"source\":\"trigger_engine\",\"kind\":{\"type\":\"heartbeat\"},\"ts_ns\":\(tsNs)}\n"
        writeLine(line)
    }

    /// Core write path: check fd, attempt write, reopen on failure, check fsync.
    private func writeLine(_ line: String) {
        guard fd >= 0 else {
            logger.warning("TriggerAuditLog: not open, dropping row")
            return
        }
        let written = line.withCString { ptr -> Int in
            write(fd, ptr, strlen(ptr))
        }
        if written < 0 {
            let e = errno
            logger.error(
                "TriggerAuditLog write failed",
                metadata: ["errno": "\(e)", "strerror": "\(String(cString: strerror(e)))", "path": "\(path)"]
            )
            onWriteFailure?()
            // Best-effort recovery: close the bad fd and reopen.
            _ = Glibc.close(fd)
            fd = -1
            let reopened = Glibc.open(path, O_WRONLY | O_CREAT | O_APPEND, mode_t(0o644))
            if reopened >= 0 {
                fd = reopened
                logger.info("TriggerAuditLog: reopened \(path) after write error")
                // Retry the write once on the fresh fd; ignore error on retry.
                _ = line.withCString { ptr in write(fd, ptr, strlen(ptr)) }
                _ = fsync(fd)
            } else {
                let re = errno
                logger.error(
                    "TriggerAuditLog reopen failed — rows will be dropped until next open()",
                    metadata: ["errno": "\(re)", "strerror": "\(String(cString: strerror(re)))", "path": "\(path)"]
                )
            }
            return
        }
        if fsync(fd) < 0 {
            let e = errno
            logger.error(
                "TriggerAuditLog fsync failed",
                metadata: ["errno": "\(e)", "strerror": "\(String(cString: strerror(e)))"]
            )
        }
    }

    // MARK: - JSON encoding (hand-rolled to avoid per-trigger JSONEncoder overhead)

    /// Encode a trigger to a JSONL row.
    ///
    /// - Parameters:
    ///   - t:           The trigger to encode.
    ///   - gated:       Suppression reason, or nil if not gated.
    ///   - shmClipPath: Path of the SHM ring file produced by SEVShmWriter, or nil.
    ///   - extras:      Optional v2 extension fields (zones, future FSM metadata).
    public static func encodeLine(
        _ t: Trigger,
        gated: String? = nil,
        shmClipPath: String? = nil,
        extras: AuditLogExtras? = nil
    ) -> String {
        var s = "{"
        s += "\"schema_version\":1,"
        s += "\"source\":\"trigger_engine\","
        s += "\"id\":\"\(t.id.uuidString)\","
        s += "\"ts_ns\":\(t.timestampNs),"
        s += "\"kind\":\(encodeKind(t.kind)),"

        if let g = gated {
            s += "\"gated\":\"\(g)\","
        }

        if let blob = t.motionBlob {
            s += "\"motion_blob\":{"
            s += "\"x\":\(blob.blobBbox.x),"
            s += "\"y\":\(blob.blobBbox.y),"
            s += "\"w\":\(blob.blobBbox.w),"
            s += "\"h\":\(blob.blobBbox.h),"
            s += "\"area\":\(blob.areaPx),"
            s += "\"peak\":\(blob.peakIntensity)"
            s += "},"
        } else {
            s += "\"motion_blob\":null,"
        }

        s += "\"yolo_boxes\":["
        for (i, d) in t.yoloBoxes.enumerated() {
            if i > 0 { s += "," }
            s += "{"
            s += "\"class_id\":\(d.classId),"
            s += "\"confidence\":\(roundedFloat4(d.confidence)),"
            s += "\"x\":\(Int(d.x)),"
            s += "\"y\":\(Int(d.y)),"
            s += "\"w\":\(Int(d.width)),"
            s += "\"h\":\(Int(d.height)),"
            s += "\"track_id\":\(d.trackId ?? -1)"
            s += "}"
        }
        s += "],"

        // Widen: person/vehicle detections from the yoloRing window
        // (~±1s around the trigger). Consumed by vlm-verifier to avoid
        // false-rejecting valid VLM person_* observations on triggers where
        // YOLO saw the subject just before/after the trigger frame.
        s += "\"yolo_boxes_window\":["
        for (i, d) in t.recentYoloBoxes.enumerated() {
            if i > 0 { s += "," }
            s += "{"
            s += "\"class_id\":\(d.classId),"
            s += "\"confidence\":\(roundedFloat4(d.confidence)),"
            s += "\"x\":\(Int(d.x)),"
            s += "\"y\":\(Int(d.y)),"
            s += "\"w\":\(Int(d.width)),"
            s += "\"h\":\(Int(d.height)),"
            s += "\"track_id\":\(d.trackId ?? -1)"
            s += "}"
        }
        s += "],"

        if let dwell = t.dwellMs {
            s += "\"dwell_ms\":\(dwell),"
        } else {
            s += "\"dwell_ms\":null,"
        }

        if let clip = t.clipPathHint {
            s += "\"clip_path_hint\":\"\(clip)\","
        } else {
            s += "\"clip_path_hint\":null,"
        }

        // shm_clip_path (absent when SHM ring is not configured).
        if let shmPath = shmClipPath {
            s += "\"shm_clip_path\":\"\(shmPath)\""
        } else {
            s += "\"shm_clip_path\":null"
        }

        // v2 zones extension. Field is absent (not "[]") when
        // no AuditLogExtras was provided, so operators can distinguish
        // "ZoneSpec not loaded" from "boxes matched no zone."
        if let zones = extras?.zones {
            s += ","
            s += "\"zones\":["
            for (i, zone) in zones.enumerated() {
                if i > 0 { s += "," }
                s += "\"\(zone)\""
            }
            s += "]"
        }

        s += "}\n"
        return s
    }

    private static func encodeKind(_ kind: TriggerKind) -> String {
        switch kind {
        case .correlated(let cls):
            return "{\"type\":\"correlated\",\"class\":\"\(cls)\"}"
        case .unexplainedMotion:
            return "{\"type\":\"unexplained_motion\"}"
        case .lostTrack(let id):
            return "{\"type\":\"lost_track\",\"track_id\":\(id)}"
        }
    }

    // MARK: Path helper (avoids NSString dependency)

    private func parentDir(of path: String) -> String {
        guard let lastSlash = path.lastIndex(of: "/") else { return "" }
        let dir = String(path[path.startIndex ..< lastSlash])
        return dir.isEmpty ? "/" : dir
    }
}

// MARK: - AuditLogExtras

/// Optional extension fields for trigger audit rows. Carries v2-era metadata
/// that does not belong on the `Trigger` value type (which is shared with the
/// VLM verifier and clip producer downstream consumers).
///
/// Fields are individually optional — encoder emits each one only when set —
/// so adding a new field doesn't change the schema for callers that don't use it.
public struct AuditLogExtras: Sendable, Equatable {
    /// Names of `Zone`s the trigger's detections fell into, by footpoint.
    /// `nil` = SceneZones not loaded; `[]` = loaded but no zones matched.
    public let zones: [String]?

    public init(zones: [String]? = nil) {
        self.zones = zones
    }
}

// MARK: - Float formatting helper (avoids String(format:) Foundation dependency)

/// Format a Float to 4 decimal places without String(format:) or Foundation.
private func roundedFloat4(_ v: Float) -> String {
    let scaled = Int((v * 10000).rounded())
    let whole = scaled / 10000
    let frac = abs(scaled % 10000)
    // Zero-pad frac to 4 digits manually.
    var fracStr = String(frac)
    while fracStr.count < 4 { fracStr = "0" + fracStr }
    return "\(whole).\(fracStr)"
}
