import Synchronization

// MARK: - MetricKey

/// Identifies a unique time series by metric name and a sorted set of label pairs.
struct MetricKey: Hashable, Sendable {
    let name: String
    /// Label pairs stored as sorted (key, value) tuples for stable rendering.
    let labels: [(key: String, value: String)]

    init(name: String, labels: [String: String]) {
        self.name = name
        self.labels = labels.sorted { $0.key < $1.key }
    }

    // Manual Hashable so the tuple array hashes correctly.
    func hash(into hasher: inout Hasher) {
        hasher.combine(name)
        for pair in labels {
            hasher.combine(pair.key)
            hasher.combine(pair.value)
        }
    }

    static func == (lhs: MetricKey, rhs: MetricKey) -> Bool {
        guard lhs.name == rhs.name, lhs.labels.count == rhs.labels.count else { return false }
        for (l, r) in zip(lhs.labels, rhs.labels) {
            if l.key != r.key || l.value != r.value { return false }
        }
        return true
    }

    /// Renders `{key="value",...}` or empty string when there are no labels.
    func labelString() -> String {
        guard !labels.isEmpty else { return "" }
        let pairs = labels.map { "\($0.key)=\"\($0.value)\"" }.joined(separator: ",")
        return "{\(pairs)}"
    }
}

// MARK: - Storage types

private struct GaugeStorage: Sendable {
    var value: Double = 0.0
}

private struct CounterStorage: Sendable {
    var value: Double = 0.0
}

private struct HistogramStorage: Sendable {
    /// Upper bounds for each bucket, NOT including +Inf (added at render time).
    let bounds: [Double]
    /// counts[i] is the number of observations <= bounds[i]. Length == bounds.count.
    var counts: [UInt64]
    var sum: Double = 0.0
    var count: UInt64 = 0

    init(bounds: [Double]) {
        self.bounds = bounds.sorted()
        self.counts = [UInt64](repeating: 0, count: bounds.count)
    }

    mutating func observe(_ value: Double) {
        sum += value
        count += 1
        // Increment only the first (smallest) bucket the value fits into.
        // render() accumulates these into cumulative Prometheus buckets.
        for (i, bound) in bounds.enumerated() {
            if value <= bound {
                counts[i] += 1
                break
            }
        }
    }
}

// MARK: - Metric descriptors (registered once, used for # HELP / # TYPE output)

private struct MetricDescriptor: Sendable {
    enum Kind: String, Sendable {
        case gauge
        case counter
        case histogram
    }

    let name: String
    let help: String
    let kind: Kind
    /// Bucket bounds for histograms; empty for gauges/counters.
    let buckets: [Double]
}

// MARK: - Public metric handles

/// A thread-safe handle to a single gauge time series.
struct GaugeMetric: Sendable {
    fileprivate let key: MetricKey
    fileprivate let registry: MetricsRegistry

    func set(_ value: Double) {
        registry.setGauge(key: key, value: value)
    }

    func get() -> Double {
        registry.getGauge(key: key)
    }
}

/// A thread-safe handle to a single counter time series.
struct CounterMetric: Sendable {
    fileprivate let key: MetricKey
    fileprivate let registry: MetricsRegistry

    func inc(by amount: Double = 1.0) {
        registry.incCounter(key: key, by: amount)
    }

    func value() -> Double {
        registry.getCounter(key: key)
    }
}

/// A thread-safe handle to a single histogram time series.
struct HistogramMetric: Sendable {
    fileprivate let key: MetricKey
    fileprivate let registry: MetricsRegistry

    func observe(_ value: Double) {
        registry.observeHistogram(key: key, value: value)
    }
}

// MARK: - Registry state (all mutable state behind a Mutex)

private struct RegistryState: Sendable {
    /// Ordered list of descriptors so render output is deterministic.
    var descriptorOrder: [String] = []
    var descriptors: [String: MetricDescriptor] = [:]

    var gauges: [MetricKey: GaugeStorage] = [:]
    var counters: [MetricKey: CounterStorage] = [:]
    var histograms: [MetricKey: HistogramStorage] = [:]
}

// MARK: - MetricsRegistry

/// A self-contained, Prometheus-compatible metrics registry.
///
/// All metric handles returned by this registry are safe to use from any
/// concurrency domain. The registry uses a `Mutex` so that reads and writes
/// are atomic without requiring actor hops.
final class MetricsRegistry: Sendable {
    private let state: Mutex<RegistryState>

    init() {
        state = Mutex(RegistryState())
    }

    // MARK: Registration helpers

    private func registerDescriptor(
        name: String,
        help: String,
        kind: MetricDescriptor.Kind,
        buckets: [Double] = []
    ) {
        state.withLock { s in
            guard s.descriptors[name] == nil else { return }
            s.descriptors[name] = MetricDescriptor(
                name: name, help: help, kind: kind, buckets: buckets
            )
            s.descriptorOrder.append(name)
        }
    }

    // MARK: Public factory methods

    /// Returns a `GaugeMetric` for the given name and labels.
    /// Registering the same name + labels combination twice returns the same logical series.
    func gauge(
        _ name: String,
        help: String = "",
        labels: [String: String] = [:]
    ) -> GaugeMetric {
        let key = MetricKey(name: name, labels: labels)
        registerDescriptor(name: name, help: help, kind: .gauge)
        state.withLock { s in
            if s.gauges[key] == nil {
                s.gauges[key] = GaugeStorage()
            }
        }
        return GaugeMetric(key: key, registry: self)
    }

    /// Returns a `CounterMetric` for the given name and labels.
    func counter(
        _ name: String,
        help: String = "",
        labels: [String: String] = [:]
    ) -> CounterMetric {
        let key = MetricKey(name: name, labels: labels)
        registerDescriptor(name: name, help: help, kind: .counter)
        state.withLock { s in
            if s.counters[key] == nil {
                s.counters[key] = CounterStorage()
            }
        }
        return CounterMetric(key: key, registry: self)
    }

    /// Returns a `HistogramMetric` for the given name and labels.
    /// - Parameter buckets: Upper bounds (exclusive of +Inf, which is always added).
    func histogram(
        _ name: String,
        help: String = "",
        labels: [String: String] = [:],
        buckets: [Double]
    ) -> HistogramMetric {
        let key = MetricKey(name: name, labels: labels)
        registerDescriptor(name: name, help: help, kind: .histogram, buckets: buckets)
        state.withLock { s in
            if s.histograms[key] == nil {
                s.histograms[key] = HistogramStorage(bounds: buckets)
            }
        }
        return HistogramMetric(key: key, registry: self)
    }

    // MARK: Internal mutation (called by metric handles)

    fileprivate func setGauge(key: MetricKey, value: Double) {
        state.withLock { s in
            s.gauges[key, default: GaugeStorage()].value = value
        }
    }

    fileprivate func getGauge(key: MetricKey) -> Double {
        state.withLock { s in s.gauges[key]?.value ?? 0.0 }
    }

    fileprivate func incCounter(key: MetricKey, by amount: Double) {
        state.withLock { s in
            s.counters[key, default: CounterStorage()].value += amount
        }
    }

    fileprivate func getCounter(key: MetricKey) -> Double {
        state.withLock { s in s.counters[key]?.value ?? 0.0 }
    }

    fileprivate func observeHistogram(key: MetricKey, value: Double) {
        state.withLock { s in
            s.histograms[key]?.observe(value)
        }
    }

    // MARK: Prometheus text exposition

    /// Renders the full Prometheus text format.
    /// Designed to be cheap: one lock acquisition to snapshot state, then
    /// string building outside the lock.
    func render() -> String {
        // Snapshot everything under a single lock.
        let (order, descriptors, gauges, counters, histograms): (
            [String],
            [String: MetricDescriptor],
            [MetricKey: GaugeStorage],
            [MetricKey: CounterStorage],
            [MetricKey: HistogramStorage]
        ) = state.withLock { s in
            (s.descriptorOrder, s.descriptors, s.gauges, s.counters, s.histograms)
        }

        var output = ""
        // Reserve a reasonable capacity to avoid repeated reallocations.
        output.reserveCapacity(4096)

        for name in order {
            guard let desc = descriptors[name] else { continue }

            if !desc.help.isEmpty {
                output += "# HELP \(desc.name) \(desc.help)\n"
            }
            output += "# TYPE \(desc.name) \(desc.kind.rawValue)\n"

            switch desc.kind {
            case .gauge:
                let matching = gauges.filter { $0.key.name == name }
                    .sorted { $0.key.labelString() < $1.key.labelString() }
                for (key, storage) in matching {
                    output += "\(name)\(key.labelString()) \(formatDouble(storage.value))\n"
                }

            case .counter:
                let matching = counters.filter { $0.key.name == name }
                    .sorted { $0.key.labelString() < $1.key.labelString() }
                for (key, storage) in matching {
                    output += "\(name)\(key.labelString()) \(formatDouble(storage.value))\n"
                }

            case .histogram:
                let matching = histograms.filter { $0.key.name == name }
                    .sorted { $0.key.labelString() < $1.key.labelString() }
                for (key, storage) in matching {
                    let baseLabelStr = key.labelString()
                    // Compute cumulative bucket counts.
                    var cumulative: UInt64 = 0
                    for (i, bound) in storage.bounds.enumerated() {
                        cumulative += storage.counts[i]
                        let boundLabel = appendLabel(baseLabelStr, key: "le", value: formatBound(bound))
                        output += "\(name)_bucket\(boundLabel) \(cumulative)\n"
                    }
                    // +Inf bucket equals total count.
                    let infLabel = appendLabel(baseLabelStr, key: "le", value: "+Inf")
                    output += "\(name)_bucket\(infLabel) \(storage.count)\n"
                    output += "\(name)_sum\(baseLabelStr) \(formatDouble(storage.sum))\n"
                    output += "\(name)_count\(baseLabelStr) \(storage.count)\n"
                }
            }
        }

        return output
    }

    // MARK: Formatting helpers

    /// Formats a Double for Prometheus output, using integer notation when the
    /// value is a whole number to keep output clean.
    ///
    /// Prometheus text format requires: NaN → "NaN", +Inf → "+Inf", -Inf → "-Inf".
    private func formatDouble(_ value: Double) -> String {
        if value.isNaN { return "NaN" }
        if value.isInfinite { return value > 0 ? "+Inf" : "-Inf" }
        if value == value.rounded() {
            return String(Int64(value))
        }
        return String(value)
    }

    /// Formats a histogram bucket bound. Integer bounds render without decimals.
    private func formatBound(_ bound: Double) -> String {
        if bound == bound.rounded() && !bound.isInfinite {
            return String(Int64(bound))
        }
        return String(bound)
    }

    /// Inserts an extra label into an existing label string.
    /// `{a="1"}` + le="5"  -> `{a="1",le="5"}`
    /// `""`       + le="5"  -> `{le="5"}`
    private func appendLabel(_ existing: String, key: String, value: String) -> String {
        if existing.isEmpty {
            return "{\(key)=\"\(value)\"}"
        }
        // existing ends with '}', insert before the closing brace.
        return String(existing.dropLast()) + ",\(key)=\"\(value)\"}"
    }
}

// MARK: - Pre-defined detector metrics

/// Shared registry for the DeepStream detector process.
let metrics = MetricsRegistry()

// MARK: Latency histogram bucket definition

// End-to-end pipeline latency on a live RTSP source can span a wide range
// (RTP timestamps may predate the pipeline's base_time by seconds). Wide
// bucket set so the histogram captures both realistic per-frame jitter and
// clock-skew-inflated absolute figures.
private let latencyBuckets: [Double] = [10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000]

// MARK: Gauge metrics

/// Frames per second, per stream.
func fpsGauge(stream: String) -> GaugeMetric {
    metrics.gauge(
        "deepstream_fps",
        help: "Frames per second",
        labels: ["stream": stream]
    )
}

/// Number of confirmed active tracks, per stream.
func activeTracksGauge(stream: String) -> GaugeMetric {
    metrics.gauge(
        "deepstream_active_tracks",
        help: "Number of confirmed active tracks",
        labels: ["stream": stream]
    )
}

/// Number of confirmed active person tracks, per stream.
func activePersonTracksGauge(stream: String) -> GaugeMetric {
    metrics.gauge(
        "deepstream_active_person_tracks",
        help: "Number of confirmed active person tracks",
        labels: ["stream": stream]
    )
}

/// Number of records in DS7.1 shadow-list meta for one raw tracker state.
/// `state` is one of the four fixed TRACKER_STATE names; track IDs are never
/// metric labels.
func trackerShadowTracksGauge(stream: String, state: String) -> GaugeMetric {
    metrics.gauge(
        "deepstream_tracker_shadow_tracks",
        help: "Shadow-list records in the current frame by raw DeepStream tracker state",
        labels: ["stream": stream, "state": state]
    )
}

/// GPU memory usage in megabytes (no stream label).
let gpuMemoryMB: GaugeMetric = metrics.gauge(
    "deepstream_gpu_memory_mb",
    help: "GPU memory usage in megabytes"
)

/// Whether the MQTT dual-publish session is currently connected.
/// 0 while disabled, disconnected, or between reconnect attempts.
let mqttConnectedGauge: GaugeMetric = metrics.gauge(
    "detector_mqtt_connected",
    help: "Whether the MQTT detections dual-publish session is connected (1) or not (0)"
)

func imageQualityStateGauge(level: String) -> GaugeMetric {
    metrics.gauge(
        "detector_image_quality_state",
        help: "Current image-quality observer state as a one-hot gauge",
        labels: ["level": level]
    )
}

let imageQualityLumaMedianGauge = metrics.gauge(
    "detector_image_quality_luma_p50",
    help: "Median limited-range luma in the critical region"
)
let imageQualityContrastRatioGauge = metrics.gauge(
    "detector_image_quality_contrast_ratio",
    help: "Median critical-tile contrast ratio against the selected clean profile"
)
let imageQualityGradientRatioGauge = metrics.gauge(
    "detector_image_quality_gradient_ratio",
    help: "Median critical-tile gradient ratio against the selected clean profile"
)
let imageQualityAffectedTilesGauge = metrics.gauge(
    "detector_image_quality_affected_tile_fraction",
    help: "Fraction of critical tiles below the degraded detail threshold"
)
let imageQualityDarkFractionGauge = metrics.gauge(
    "detector_image_quality_dark_clipped_fraction",
    help: "Fraction of critical-region pixels at or below luma 24"
)
let imageQualityBrightFractionGauge = metrics.gauge(
    "detector_image_quality_bright_clipped_fraction",
    help: "Fraction of critical-region pixels at or above luma 235"
)
let imageQualityWholeFrameForegroundGauge = metrics.gauge(
    "detector_image_quality_whole_frame_foreground_fraction",
    help: "EWMA foreground fraction over the whole 320x180 tap; NaN when unavailable"
)
let imageQualityCriticalRegionForegroundGauge = metrics.gauge(
    "detector_image_quality_critical_region_foreground_fraction",
    help: "EWMA foreground fraction over the image-quality critical region; NaN when unavailable"
)
let imageQualityLastSampleUnixGauge = metrics.gauge(
    "detector_image_quality_last_sample_unixtime_seconds",
    help: "Unix timestamp of the latest image-quality sample"
)
let imageQualityObservationDurationGauge = metrics.gauge(
    "detector_image_quality_observation_duration_seconds",
    help: "Wall duration of the most recent bounded image-quality evaluation"
)

func imageQualityObservationsCounter(level: String, reason: String) -> CounterMetric {
    metrics.counter(
        "detector_image_quality_observations_total",
        help: "Image-quality samples by bounded resulting level and reason",
        labels: ["level": level, "reason": reason]
    )
}

let imageQualityEpisodesCounter = metrics.counter(
    "detector_image_quality_episodes_total",
    help: "Image-quality transitions into degraded or unusable"
)

// MARK: Counter metrics

/// Total detection events, per stream and object class.
func detectionsTotalCounter(stream: String, class_: String) -> CounterMetric {
    metrics.counter(
        "deepstream_detections_total",
        help: "Total detections by class",
        labels: ["stream": stream, "class_": class_]
    )
}

/// Total frames processed, per stream.
func framesProcessedCounter(stream: String) -> CounterMetric {
    metrics.counter(
        "deepstream_frames_processed_total",
        help: "Total frames processed",
        labels: ["stream": stream]
    )
}

/// Total pipeline reconnect cycles, per stream.
///
/// Incremented each time the detector recovers from an upstream EOS or
/// pipeline error. Monotonically increasing; use Prometheus rate() to
/// detect active reconnect storms.
func reconnectsTotalCounter(stream: String) -> CounterMetric {
    metrics.counter(
        "deepstream_reconnects_total",
        help: "Total pipeline reconnect cycles triggered by upstream EOS or error",
        labels: ["stream": stream]
    )
}

/// Frames by authoritative shadow-list metadata availability. The finite
/// availability label set is available|missing|malformed|truncated.
func trackerShadowMetaFramesCounter(stream: String, availability: String) -> CounterMetric {
    metrics.counter(
        "deepstream_tracker_shadow_meta_frames_total",
        help: "Frames by tracker shadow-list metadata availability",
        labels: ["stream": stream, "availability": availability]
    )
}

/// Dark raw-RTP correlation observer results. The finite reason set is intentionally a
/// label; RTP timestamp and SSRC never become metric labels.
func rawRTPCorrelationFramesCounter(
    stream: String,
    status: String,
    reason: String
) -> CounterMetric {
    metrics.counter(
        "deepstream_raw_rtp_correlation_frames_total",
        help: "Decoded frames by raw RTP access-unit correlation result",
        labels: ["stream": stream, "status": status, "reason": reason]
    )
}

/// Total audit-log write failures (write(2) returning -1).
///
/// Any non-zero value means the fd was bad at some point; the first increment
/// captures the errno in the log. Use this as the primary alert signal for
/// the silent-wedge bug (investigation 2026-04-29).
let auditWritesFailedCounter: CounterMetric = metrics.counter(
    "detector_audit_writes_failed_total",
    help: "Total TriggerAuditLog write(2) failures; non-zero means the log wedged"
)

/// Frames published to the MQTT detections topic (MQTT dual-publish).
/// Compare against deepstream_frames_processed_total for the dual-stream
/// frameNum-set comparison named in Phase 1.
let mqttPublishedCounter: CounterMetric = metrics.counter(
    "detector_mqtt_published_total",
    help: "Detection frames published to the MQTT detections topic"
)

/// Frames shed by the MQTT leg: buffer overflow while the publisher was
/// behind (bufferingNewest(4)), or a publish that failed mid-session. The SSE
/// path is unaffected either way.
let mqttDroppedCounter: CounterMetric = metrics.counter(
    "detector_mqtt_dropped_total",
    help: "Detection frames dropped by the MQTT publisher (buffer overflow or failed publish)"
)

/// MQTT sessions re-established after the first successful connect.
/// Monotonically increasing; use rate() to spot broker flapping.
let mqttReconnectsCounter: CounterMetric = metrics.counter(
    "detector_mqtt_reconnects_total",
    help: "MQTT publisher sessions re-established after the first connect"
)

// MARK: Histogram metrics

/// nvstreammux latency in milliseconds (buffer batching), per stream.
func streammuxLatencyHistogram(stream: String) -> HistogramMetric {
    metrics.histogram(
        "deepstream_streammux_latency_ms",
        help: "nvstreammux latency in milliseconds (buffer batching + pad sync)",
        labels: ["stream": stream],
        buckets: latencyBuckets
    )
}

/// nvinfer latency in milliseconds (letterbox + DNN forward pass), per stream.
func inferenceLatencyHistogram(stream: String) -> HistogramMetric {
    metrics.histogram(
        "deepstream_inference_latency_ms",
        help: "nvinfer latency in milliseconds (letterbox resize + YOLO26n forward pass)",
        labels: ["stream": stream],
        buckets: latencyBuckets
    )
}

/// Frame decode latency in milliseconds, per stream.
func decodeLatencyHistogram(stream: String) -> HistogramMetric {
    metrics.histogram(
        "deepstream_decode_latency_ms",
        help: "Frame decode latency in milliseconds",
        labels: ["stream": stream],
        buckets: latencyBuckets
    )
}

/// Pre-processing latency in milliseconds, per stream.
func preprocessLatencyHistogram(stream: String) -> HistogramMetric {
    metrics.histogram(
        "deepstream_preprocess_latency_ms",
        help: "Pre-processing latency in milliseconds",
        labels: ["stream": stream],
        buckets: latencyBuckets
    )
}

/// Post-processing latency in milliseconds, per stream.
func postprocessLatencyHistogram(stream: String) -> HistogramMetric {
    metrics.histogram(
        "deepstream_postprocess_latency_ms",
        help: "Post-processing latency in milliseconds",
        labels: ["stream": stream],
        buckets: latencyBuckets
    )
}

/// Inter-frame interval in milliseconds, per stream.
/// NOTE: this measures the wall-clock gap between consecutive probe callbacks,
/// NOT glass-to-glass latency; use a physical clock for real end-to-end measurement.
func interFrameIntervalHistogram(stream: String) -> HistogramMetric {
    metrics.histogram(
        "deepstream_inter_frame_interval_ms",
        help: "Inter-frame interval in milliseconds (probe-to-probe wall-clock gap; not glass-to-glass latency)",
        labels: ["stream": stream],
        buckets: latencyBuckets
    )
}
