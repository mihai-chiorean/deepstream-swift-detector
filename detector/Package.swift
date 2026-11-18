// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "DeepStreamDetectorSwift",
    platforms: [.macOS(.v15)],
    dependencies: [
        .package(url: "https://github.com/hummingbird-project/hummingbird", from: "2.6.0"),
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.5.0"),
        .package(url: "https://github.com/apple/swift-log", from: "1.6.0"),
        .package(url: "https://github.com/swift-server/async-http-client", from: "1.23.0"),
        .package(url: "https://github.com/apple/swift-crypto.git", from: "3.0.0"),
        // MQTT detections publish. Pinned exact: validated on Jetson against
        // this version, and 3.x is an API-breaking rewrite in alpha.
        .package(url: "https://github.com/swift-server-community/mqtt-nio", exact: "2.9.0"),
    ],
    targets: [
        // CGStreamer — compiled C target (not a systemLibrary) so that
        // nvds_shim.c can include DeepStream headers and produce object code
        // linked into the Detector executable. The GStreamer, GLib and
        // DeepStream include paths are passed with -Xcc -I at build time
        // (see Dockerfile.jp721).
        .target(
            name: "CGStreamer",
            publicHeadersPath: ".",
            linkerSettings: [
                .linkedLibrary("gstreamer-1.0"),
                .linkedLibrary("gstapp-1.0"),
                .linkedLibrary("gstrtp-1.0"),
                .linkedLibrary("gstsdp-1.0"),
                .linkedLibrary("gobject-2.0"),
                .linkedLibrary("glib-2.0"),
                .linkedLibrary("nvdsgst_meta"),
                .linkedLibrary("nvds_meta"),
                // lld: tolerate DeepStream libs that are only resolvable at
                // runtime. Harmless when they are present at link time.
                .unsafeFlags(["-Xlinker", "--allow-shlib-undefined"]),
            ]
        ),

        // DetectorCore — pure Swift library: scene checks, watchdogs, the
        // reconnect gate and shared Detection/MotionEvent types.  No GStreamer
        // dependency.
        // Depended on by both the Detector executable and DetectorTests.
        .target(
            name: "DetectorCore",
            dependencies: [
                .product(name: "Logging", package: "swift-log"),
                .product(name: "Crypto", package: "swift-crypto"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v6),
            ]
        ),

        .executableTarget(
            name: "Detector",
            dependencies: [
                .product(name: "Hummingbird", package: "hummingbird"),
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
                .product(name: "Logging", package: "swift-log"),
                .product(name: "AsyncHTTPClient", package: "async-http-client"),
                .product(name: "MQTTNIO", package: "mqtt-nio"),
                "CGStreamer",
                "DetectorCore",
            ],
            swiftSettings: [
                .swiftLanguageMode(.v6),
            ]
        ),

        // Lossless, file-backed production-chain replay. This is
        // intentionally a separate executable: it links the same CGStreamer
        // DeepStream metadata shim as Detector, but none of Detector's HTTP,
        // SSE, MQTT, reconnect, watchdog, motion, or clip surfaces.
        .executableTarget(
            name: "DetectorReplay",
            dependencies: [
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
                "CGStreamer",
                "DetectorCore",
            ],
            swiftSettings: [
                .swiftLanguageMode(.v6),
            ]
        ),

        .testTarget(
            name: "DetectorTests",
            dependencies: [
                "DetectorCore",
                .product(name: "Logging", package: "swift-log"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v6),
            ]
        ),
    ]
)
