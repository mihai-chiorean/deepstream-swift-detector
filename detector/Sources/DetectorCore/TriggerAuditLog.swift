// TriggerAuditLog.swift
// Append-only JSONL log of triggers at TRIGGER_AUDIT_PATH (default
// /data/log/detector/triggers.jsonl), fsynced per row; rotation is external.
//
// Row fields beyond the trigger itself:
//   gated          "debounce" on suppressed triggers, absent otherwise
//   shm_clip_path  finalized SHM capture path, or null
//   zones          absent when no ZoneSpec is loaded, [] when none matched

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
    /// Called once per failed write, before the reopen attempt.
    private let onWriteFailure: (@Sendable () -> Void)?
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

    public init(path: String, onWriteFailure: (@Sendable () -> Void)? = nil) {
        self.path = path
        self.logger = Logger(label: "TriggerAuditLog")
        self.onWriteFailure = onWriteFailure
    }

    /// Must be called before `append`.
    public func open() {
        // The data volume may start empty, so create every missing ancestor.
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

    /// Appends a heartbeat row every 60 s, so a file whose mtime stops moving
    /// while the process runs means a wedged descriptor. Replaces any running
    /// heartbeat.
    public func startHeartbeat() {
        heartbeatTask?.cancel()
        heartbeatTask = Task { [weak self = self] in
            await Task.yield()
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 60_000_000_000)
                guard !Task.isCancelled else { break }
                await self?.appendHeartbeat()
            }
        }
    }

    public func stopHeartbeat() {
        heartbeatTask?.cancel()
        heartbeatTask = nil
    }

    /// Best-effort `mkdir -p`: errors are ignored and surface from `open()`.
    private func mkdirRecursive(_ path: String, mode: mode_t) {
        let parts = path.split(separator: "/", omittingEmptySubsequences: true)
        var built = path.hasPrefix("/") ? "" : "."
        for p in parts {
            built += "/\(p)"
            _ = mkdir(built, mode)
        }
    }

    public func close() {
        stopHeartbeat()
        guard fd >= 0 else { return }
        _ = Glibc.close(fd)
        fd = -1
    }

    /// `gated` is nil when the trigger passed debounce.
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

    /// Closes the OS fd but keeps `self.fd`, so writes fail with EBADF.
    func _invalidateFdForTesting() {
        guard fd >= 0 else { return }
        _ = Glibc.close(fd)
    }

    // MARK: - Internal write helpers

    /// Heartbeat rows have no `id`, so consumers can skip them.
    private func appendHeartbeat() {
        var ts: timespec = timespec()
        clock_gettime(CLOCK_REALTIME, &ts)
        let tsNs = UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
        let line = "{\"schema_version\":1,\"source\":\"trigger_engine\",\"kind\":{\"type\":\"heartbeat\"},\"ts_ns\":\(tsNs)}\n"
        writeLine(line)
    }

    /// On a write error: count it, reopen, and retry the row once.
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
            _ = Glibc.close(fd)
            fd = -1
            let reopened = Glibc.open(path, O_WRONLY | O_CREAT | O_APPEND, mode_t(0o644))
            if reopened >= 0 {
                fd = reopened
                logger.info("TriggerAuditLog: reopened \(path) after write error")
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

    // MARK: - JSON encoding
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

        // Person/vehicle boxes from the surrounding ±1 s, for consumers that
        // verify a clip rather than the single trigger frame.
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

        if let shmPath = shmClipPath {
            s += "\"shm_clip_path\":\"\(shmPath)\""
        } else {
            s += "\"shm_clip_path\":null"
        }

        // Absent, not [], when no ZoneSpec is loaded.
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

    private func parentDir(of path: String) -> String {
        guard let lastSlash = path.lastIndex(of: "/") else { return "" }
        let dir = String(path[path.startIndex ..< lastSlash])
        return dir.isEmpty ? "/" : dir
    }
}

// MARK: - AuditLogExtras

/// Audit-only row fields kept off the public `Trigger` value type.
public struct AuditLogExtras: Sendable, Equatable {
    /// Zones containing the detections' footpoints; nil when none are loaded.
    public let zones: [String]?

    public init(zones: [String]? = nil) {
        self.zones = zones
    }
}

/// Four decimal places without `String(format:)`.
private func roundedFloat4(_ v: Float) -> String {
    let scaled = Int((v * 10000).rounded())
    let whole = scaled / 10000
    let frac = abs(scaled % 10000)
    var fracStr = String(frac)
    while fracStr.count < 4 { fracStr = "0" + fracStr }
    return "\(whole).\(fracStr)"
}
