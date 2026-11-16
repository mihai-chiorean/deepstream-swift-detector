/// Selects the decoded RTSP source at the front of the unified DeepStream
/// pipeline. The default preserves the production rtspsrc/depay/parser/NVDEC
/// chain; nvurisrcbin is an explicitly enabled reconnect experiment.
package struct RTSPSourceConfiguration: Equatable, Sendable {
    package enum Mode: String, Equatable, Sendable {
        case legacy
        case nvurisrcbin
    }

    package static let defaultReconnectIntervalSeconds = 5
    package static let maximumReconnectIntervalSeconds = Int(UInt32.max)

    package let mode: Mode
    package let reconnectIntervalSeconds: Int
    package let warnings: [String]

    package init(environment: [String: String]) {
        let requestedMode = environment["RTSP_SOURCE_BIN"]?.lowercased()
        var warnings: [String] = []

        switch requestedMode {
        case nil, "", Mode.legacy.rawValue:
            self.mode = .legacy
            self.reconnectIntervalSeconds = Self.defaultReconnectIntervalSeconds

        case Mode.nvurisrcbin.rawValue:
            self.mode = .nvurisrcbin
            if let rawInterval = environment["NVURI_RECONNECT_INTERVAL_SECONDS"] {
                if let interval = Int(rawInterval),
                    interval > 0,
                    interval <= Self.maximumReconnectIntervalSeconds
                {
                    self.reconnectIntervalSeconds = interval
                } else {
                    self.reconnectIntervalSeconds = Self.defaultReconnectIntervalSeconds
                    warnings.append(
                        "Invalid NVURI_RECONNECT_INTERVAL_SECONDS='\(rawInterval)'; "
                            + "using \(Self.defaultReconnectIntervalSeconds)"
                    )
                }
            } else {
                self.reconnectIntervalSeconds = Self.defaultReconnectIntervalSeconds
            }

        case .some(let unknown):
            self.mode = .legacy
            self.reconnectIntervalSeconds = Self.defaultReconnectIntervalSeconds
            warnings.append("Unknown RTSP_SOURCE_BIN='\(unknown)'; using legacy")
        }

        self.warnings = warnings
    }

    /// Returns only the source/decode prefix through `tee name=t`. Everything
    /// downstream of the tee is shared by both source modes, which is the
    /// behavior the nvurisrcbin experiment is intended to prove.
    package func pipelinePrefix(url: String) -> String {
        switch mode {
        case .legacy:
            return [
                "rtspsrc name=raw_rtp_source location=\(url) latency=100 protocols=tcp drop-on-latency=true",
                "! rtph264depay name=raw_rtp_depay ! h264parse name=au_parser",
                "! video/x-h264,stream-format=byte-stream,alignment=au",
                "! nvv4l2decoder name=dec num-extra-surfaces=4",
                "! tee name=t",
            ].joined(separator: " ")

        case .nvurisrcbin:
            return [
                "nvurisrcbin name=uri_source uri=\(url) type=rtsp",
                "disable-audio=true latency=100 select-rtp-protocol=4",
                "drop-on-latency=true num-extra-surfaces=4",
                "rtsp-reconnect-interval=\(reconnectIntervalSeconds)",
                "rtsp-reconnect-attempts=-1 ! tee name=t",
            ].joined(separator: " ")
        }
    }
}
