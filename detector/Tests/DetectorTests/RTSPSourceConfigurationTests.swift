import Testing

@testable import DetectorCore

@Suite("RTSP source configuration")
struct RTSPSourceConfigurationTests {
    private let url = "rtsp://go2rtc:8554/camera"

    @Test("default preserves the legacy source and decoder prefix")
    func defaultIsLegacy() {
        let configuration = RTSPSourceConfiguration(environment: [:])

        #expect(configuration.mode == .legacy)
        #expect(configuration.warnings.isEmpty)
        let expected = [
            "rtspsrc name=raw_rtp_source location=\(url) latency=100 protocols=tcp drop-on-latency=true",
            "! rtph264depay name=raw_rtp_depay ! h264parse name=au_parser",
            "! video/x-h264,stream-format=byte-stream,alignment=au",
            "! nvv4l2decoder name=dec num-extra-surfaces=4",
            "! tee name=t",
        ].joined(separator: " ")
        #expect(
            configuration.pipelinePrefix(url: url) == expected
        )
    }

    @Test("unknown source mode logs intent and falls back to legacy")
    func unknownModeFallsBack() {
        let configuration = RTSPSourceConfiguration(environment: [
            "RTSP_SOURCE_BIN": "something-else"
        ])

        #expect(configuration.mode == .legacy)
        #expect(configuration.warnings == [
            "Unknown RTSP_SOURCE_BIN='something-else'; using legacy"
        ])
    }

    @Test("nvurisrcbin owns depay, decode, and bounded reconnect configuration")
    func nvuriPrefix() {
        let configuration = RTSPSourceConfiguration(environment: [
            "RTSP_SOURCE_BIN": "nvurisrcbin",
            "NVURI_RECONNECT_INTERVAL_SECONDS": "7",
        ])
        let prefix = configuration.pipelinePrefix(url: url)

        #expect(configuration.mode == .nvurisrcbin)
        #expect(configuration.reconnectIntervalSeconds == 7)
        #expect(configuration.warnings.isEmpty)
        #expect(prefix.hasPrefix("nvurisrcbin name=uri_source uri=\(url)"))
        #expect(prefix.contains("type=rtsp"))
        #expect(prefix.contains("select-rtp-protocol=4"))
        #expect(prefix.contains("rtsp-reconnect-interval=7"))
        #expect(prefix.contains("rtsp-reconnect-attempts=-1"))
        #expect(prefix.contains("num-extra-surfaces=4"))
        #expect(prefix.hasSuffix("! tee name=t"))
        #expect(!prefix.contains("rtph264depay"))
        #expect(!prefix.contains("h264parse"))
        #expect(!prefix.contains("nvv4l2decoder"))
    }

    @Test(
        "invalid nvurisrcbin reconnect intervals use the bounded positive default",
        arguments: ["", "0", "-1", "4294967296", "not-a-number"]
    )
    func invalidReconnectInterval(rawValue: String) {
        let configuration = RTSPSourceConfiguration(environment: [
            "RTSP_SOURCE_BIN": "nvurisrcbin",
            "NVURI_RECONNECT_INTERVAL_SECONDS": rawValue,
        ])

        #expect(
            configuration.reconnectIntervalSeconds ==
                RTSPSourceConfiguration.defaultReconnectIntervalSeconds
        )
        #expect(configuration.warnings.count == 1)
    }

    @Test("the DeepStream guint reconnect interval boundary is accepted")
    func maximumReconnectInterval() {
        let rawValue = String(RTSPSourceConfiguration.maximumReconnectIntervalSeconds)
        let configuration = RTSPSourceConfiguration(environment: [
            "RTSP_SOURCE_BIN": "nvurisrcbin",
            "NVURI_RECONNECT_INTERVAL_SECONDS": rawValue,
        ])

        #expect(
            configuration.reconnectIntervalSeconds ==
                RTSPSourceConfiguration.maximumReconnectIntervalSeconds
        )
        #expect(configuration.warnings.isEmpty)
    }
}
