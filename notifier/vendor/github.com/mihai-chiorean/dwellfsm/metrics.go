package dwellfsm

import "time"

// DropReason identifies why a sample was silently discarded.
type DropReason string

const (
	// DropReasonNaNInf indicates the indicator was NaN or ±Inf.
	DropReasonNaNInf DropReason = "nan_inf"
	// DropReasonOutOfOrder indicates the sample timestamp was before the
	// previously accepted sample's timestamp.
	DropReasonOutOfOrder DropReason = "out_of_order"
	// DropReasonBackpressure indicates the sample was discarded because
	// the Runtime's shard queue was full and the BackpressurePolicy chose
	// to drop rather than block.
	DropReasonBackpressure DropReason = "backpressure"
	// DropReasonResidentLimit indicates the sample would have created a new
	// Machine on a shard already at its WithMaxResidentMachinesPerShard cap.
	// The sample was accepted into the queue before the cap was checked, so
	// the producer's Submit already returned nil.
	DropReasonResidentLimit DropReason = "resident_limit"
)

// SuppressReason identifies why an event was not emitted.
type SuppressReason string

const (
	// SuppressReasonRateLimit indicates the EventKind's rate-limit window
	// had not elapsed since the last emission.
	SuppressReasonRateLimit SuppressReason = "rate_limit"
	// SuppressReasonGoneSent indicates EventGone was already sent for the
	// current absence period (goneSent flag).
	SuppressReasonGoneSent SuppressReason = "gone_already_sent"
	// SuppressReasonPreRoll indicates the pre-roll requirement was not yet met.
	SuppressReasonPreRoll SuppressReason = "pre_roll"
)

// MetricsCollector is the observability interface for dwellfsm.
//
// The core package does not import prometheus/client_golang or OTel; those
// become mandatory transitive deps for every user. Bring your own Prometheus
// or OTel implementation and wire it via WithMetrics; use NoopMetrics (the
// default) to opt out.
//
// Methods may be called concurrently by different shard workers and by Submit
// callers whose samples are rejected for backpressure. Implementations must be
// concurrency-safe and must not block.
type MetricsCollector interface {
	// SampleReceived is called once per sample handed to a Machine,
	// unconditionally — including samples the Machine silently rejects
	// (NaN/±Inf indicator, out-of-order timestamp). Subtract the Machine
	// drop counters (NaNInfSampleCount, OutOfOrderSampleCount) to derive
	// an accepted-sample rate.
	SampleReceived(streamID StreamID)

	// SampleDropped is called when the Runtime discards a sample before it
	// reaches a Machine. Emitted reasons are DropReasonBackpressure
	// (shard-queue overflow) and, when WithMaxResidentMachinesPerShard is
	// configured, DropReasonResidentLimit. Samples the Machine
	// itself rejects (NaN/±Inf, out-of-order) do NOT fire this hook — they
	// are visible only via the Machine drop counters (NaNInfSampleCount,
	// OutOfOrderSampleCount).
	SampleDropped(streamID StreamID, reason DropReason)

	// EventEmitted is called each time an event is emitted to the Sink.
	EventEmitted(streamID StreamID, kind EventKind)

	// EventSuppressed is reserved: not currently emitted — the Runtime has
	// no call sites for it yet. Intended for events that would have fired
	// but were held back (rate-limit, goneSent, pre-roll). Do not build
	// dashboards or alerting on it until it is wired.
	EventSuppressed(streamID StreamID, reason SuppressReason)

	// StreamStateChanged is reserved: not currently emitted — the Runtime
	// has no call sites for it yet. Intended to fire on each FSM state
	// change (ABSENT → PRESENT or PRESENT → ABSENT) to drive a "state
	// timeline" gauge in Grafana (StateAbsent=0, StatePresent=1). Do not
	// build dashboards or alerting on it until it is wired.
	StreamStateChanged(streamID StreamID, state State)

	// ProcessingLatency is reserved: not currently emitted — the Runtime
	// has no call sites for it yet. Intended to fire after each Sink.Emit
	// call with the elapsed time from Sample.At to the Emit call. Do not
	// build dashboards or alerting on it until it is wired.
	ProcessingLatency(streamID StreamID, d time.Duration)

	// ActiveStreams is called by the Runtime each time its total count of active
	// stream machines changes (create or evict). The value is Runtime-wide,
	// not local to the shard making the callback.
	ActiveStreams(n int)

	// SnapshotEnqueued is called after each successful handoff to the per-shard
	// async snapshot worker. Healthy-worker handoffs occur on
	// state-transition events, Forget, TTL eviction, and once per active stream
	// during Drain. A terminal worker rejects the handoff, records a persistence
	// failure, and does not invoke this hook. Because the healthy snapshot
	// pipeline is coalesce-by-StreamID (latest wins), enqueue count is strictly
	// greater than or equal to the number of store.Save calls actually
	// performed — the delta tells you how much coalescing the worker is
	// achieving under load.
	SnapshotEnqueued(streamID StreamID)
}

// NoopMetrics is a MetricsCollector that discards all observations.
// It is the default; no Prometheus or OTel dependency is pulled in.
//
// All methods are empty and will be inlined by the compiler, producing
// zero overhead on the hot path.
type NoopMetrics struct{}

var _ MetricsCollector = NoopMetrics{}

func (NoopMetrics) SampleReceived(StreamID)                   {}
func (NoopMetrics) SampleDropped(StreamID, DropReason)        {}
func (NoopMetrics) EventEmitted(StreamID, EventKind)          {}
func (NoopMetrics) EventSuppressed(StreamID, SuppressReason)  {}
func (NoopMetrics) StreamStateChanged(StreamID, State)        {}
func (NoopMetrics) ProcessingLatency(StreamID, time.Duration) {}
func (NoopMetrics) ActiveStreams(int)                         {}
func (NoopMetrics) SnapshotEnqueued(StreamID)                 {}
