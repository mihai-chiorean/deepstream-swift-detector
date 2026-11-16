package dwellfsm

import (
	"context"
	"errors"
	"math"
	"time"
)

// State represents the FSM's coarse presence state.
type State int

const (
	// StateAbsent means no object is detected above the enter threshold.
	StateAbsent State = iota
	// StatePresent means the object has crossed the enter threshold and has
	// not yet dropped below the exit threshold.
	StatePresent
)

// String returns a human-readable state name.
func (s State) String() string {
	switch s {
	case StateAbsent:
		return "ABSENT"
	case StatePresent:
		return "PRESENT"
	default:
		return "UNKNOWN"
	}
}

// EventKind is the type of a state-transition event emitted to a MachineSink
// or Sink.
type EventKind int

const (
	// EventPresent fires when the FSM enters StatePresent (rising edge after
	// hysteresis).
	EventPresent EventKind = iota
	// EventAbsent fires when the FSM exits StatePresent (falling edge after
	// hysteresis) and enters StateAbsent.
	EventAbsent
	// EventGone fires after the FSM has remained in StateAbsent continuously
	// for at least Config.DwellBeforeGone, subject to the rate-limit.
	EventGone
)

// String returns a human-readable event name.
func (k EventKind) String() string {
	switch k {
	case EventPresent:
		return "PRESENT"
	case EventAbsent:
		return "ABSENT"
	case EventGone:
		return "GONE"
	default:
		return "UNKNOWN"
	}
}

// Event is the struct delivered to a Sink on each FSM state transition.
//
// Breaking change in v1: four fields were added (StreamID, Sequence,
// ConfigRev, EventID). Callers that used positional struct literals must
// switch to named-field literals.
//
// v1 additive change: Metadata map[string]string was added. It is nil by
// default and has no effect on existing consumers. Sinks that augment events
// (e.g. VLMSink) may populate this map; consumers must treat a nil map and
// an empty map identically.
//
// Field order is optimised for struct alignment (304 → 112 pointer bytes).
// Use named-field literals; positional literals will break.
type Event struct {
	// At is the accepted sample's event-time timestamp. A zero sample timestamp
	// falls back to the Machine's TimeSource.
	At time.Time
	// StreamID identifies which stream produced this event. Zero value in
	// anonymous single-machine (v0) mode. Set when the Machine was configured
	// with WithStreamID, or by the Runtime in multi-stream mode.
	StreamID StreamID
	// Metadata carries arbitrary string key/value annotations added by sinks
	// in the delivery chain (e.g. a VLM scene description). The FSM itself
	// never populates this field; it is always nil on events the Machine emits.
	// Sinks that augment events must copy the Event and set Metadata on the copy
	// rather than mutating the original.
	Metadata map[string]string
	// ConfigRev is the config revision that produced this event: the rev
	// loaded at the start of the sample whose evaluation triggered the
	// transition. Under a concurrent ReloadConfig that races with this
	// sample's Machine.Update, the newer rev may already be installed by
	// emit time — by design ConfigRev still reports the rev used to evaluate
	// the sample, so the FSM's input and the event attribution always agree.
	// Enables "which config produced this event?" queries after a hot reload.
	// Empty when the Machine is used without a RuntimeConfig.
	ConfigRev string
	// EventID is a deterministic identifier derived from StreamID, Sequence,
	// At, and Kind, encoded as 32 lowercase hex characters (128 bits). Use it
	// as an idempotency key for sink retry and dedup.
	// Empty in anonymous single-machine mode; set when the Machine was
	// configured with WithStreamID, or by the Runtime.
	//
	// Ownership contract: IDs stamped by either a Machine configured with
	// WithStreamID or a Runtime are ordinary immutable Go strings with stable
	// backing storage. Callers and sinks may retain EventID across later events
	// and goroutine handoffs without strings.Clone.
	EventID string
	// Kind is the transition type.
	Kind EventKind
	// EMAValue is the threshold-domain presence value at the moment of the
	// transition. The name is historical: with IdentityEstimator (the default)
	// it equals the smoothed indicator; with a custom estimator it is the
	// estimator's calibrated output. Machine.EMAValue returns the smoother's
	// value before estimation.
	EMAValue float64
	// RawValue is the raw indicator value that triggered the transition.
	RawValue float64
	// Sequence is a monotonically increasing counter per stream, starting at 1
	// on the first emitted event. Downstream consumers can detect missed events
	// by checking for gaps. Zero in anonymous single-machine mode; set when the
	// Machine was configured with WithStreamID, or by the Runtime.
	Sequence uint64
}

// MachineSink receives state-transition events from one Machine.
// Machine.Update calls OnEvent synchronously on its caller goroutine and has
// no error-return path. Keep implementations fast and non-blocking. Use a
// Runtime with Sink when delivery needs cancellation, error handling, retry,
// dead-letter routing, or asynchronous backpressure.
type MachineSink interface {
	OnEvent(e Event)
}

// MachineSinkFunc is a function adapter for MachineSink.
type MachineSinkFunc func(e Event)

// OnEvent implements MachineSink.
func (f MachineSinkFunc) OnEvent(e Event) { f(e) }

// EventSink is the former name of MachineSink.
//
// Deprecated: use MachineSink. EventSink remains an alias, so existing
// implementations and constructor calls remain source compatible.
type EventSink = MachineSink

// EventSinkFunc is the former name of MachineSinkFunc.
//
// Deprecated: use MachineSinkFunc.
type EventSinkFunc = MachineSinkFunc

// TimeSource returns the current time. Swap for a fake in tests to avoid
// real sleeps.
type TimeSource func() time.Time

// Machine is a single instance of the dwell FSM.
//
// Sequential use (call Update from one goroutine) is fully safe.
// For concurrent input, create one Machine per goroutine or add external
// locking — the FSM itself is intentionally lock-free.
//
// Construct with New; do not copy after first use (EMA has pointer-like
// semantics via the seeded flag).
//
// Field order is optimised for struct alignment.
type Machine struct {
	lastFiredAt            [3]time.Time // indexed by EventKind for rate-limiting
	lastSampleAt           time.Time    // wall-clock time of the most recently accepted sample
	evidenceAt             time.Time    // logical time advanced only across intervals that begin with known evidence
	lastKnownEvidenceAt    time.Time    // evidence time of the most recent measurement pipeline update
	absentSince            time.Time    // evidence time when the active known-absence candidate began
	unknownSince           time.Time    // wall time when the current UNKNOWN interval began
	sink                   MachineSink
	smoother               Smoother          // non-nil when set via WithSmoother; overrides ema
	estimator              PresenceEstimator // converts smoothed value to calibrated presence score; default IdentityEstimator
	thresholdAdapter       ThresholdAdapter  // non-nil when set via WithThresholdAdapter; overrides static thresholds
	now                    TimeSource
	streamID               StreamID // set via WithStreamID; zero value means anonymous v0 mode (no identity stamping)
	ema                    EMA
	cfg                    Config
	seq                    uint64 // per-Machine event counter; only advanced when streamID is set (matches Runtime's per-stream sequence)
	droppedNaNInf          uint64 // samples dropped because indicator was NaN or ±Inf
	droppedOutOrder        uint64 // samples dropped because their timestamp went backwards
	componentFaults        uint64 // invalid values returned by custom hot-path components
	unknownCount           uint64 // accepted unknown observations
	knownRecoveryCount     uint64 // UNKNOWN→KNOWN transitions
	invalidValidityCount   uint64 // rejected observation validity enums
	outOfOrderUnknownCount uint64 // rejected unknown observations older than the watermark
	state                  State
	evidenceStatus         EvidenceStatus
	absencePolicy          AbsencePolicy
	preRollCount           int  // consecutive calibrated-presence samples at/above EnterThreshold
	stampIdentity          bool // cached !streamID.IsZero(); avoids re-checking six fields per event
	absentSinceSet         bool // true while in StateAbsent after a PRESENT→ABSENT edge
	goneSent               bool // true once EventGone fired for current absence period
	hasLastSample          bool // true once at least one sample has been accepted
	hasKnownEvidence       bool // true once the measurement pipeline has accepted Known evidence
}

// MachineOption is a functional option for New.
type MachineOption func(*Machine)

// WithSmoother replaces the default EMA with a custom Smoother implementation.
// The provided Smoother is used in place of the internal EMA for all
// subsequent Update calls. Reset() and initial seeding follow the Smoother's
// own contract.
//
// If s is nil, the option is silently ignored and the default EMA is used.
func WithSmoother(s Smoother) MachineOption {
	return func(m *Machine) {
		if s != nil {
			m.smoother = s
		}
	}
}

// WithEstimator sets a custom PresenceEstimator that transforms the smoothed
// indicator into a calibrated presence score before the hysteresis check.
// The estimator is called once per accepted sample, between the Smoother and
// the enter/exit threshold comparison.
//
// If e is nil, the option is silently ignored and the default IdentityEstimator
// is used (v0 behavior preserved).
func WithEstimator(e PresenceEstimator) MachineOption {
	return func(m *Machine) {
		if e != nil {
			m.estimator = e
		}
	}
}

// WithStreamID gives a Machine a stream identity. A Machine configured with a
// non-zero StreamID stamps that StreamID onto every emitted Event and assigns
// each event a deterministic EventID — derived from the StreamID's canonical
// fields, a per-Machine monotonically increasing Sequence (starting at 1), the
// event's At timestamp, and its Kind — so events carry a stable idempotency key
// for sink dedup and retry. The Sequence field is likewise populated.
//
// When id.IsZero() (or this option is not used at all), behavior is unchanged:
// events carry a zero StreamID, Sequence 0, and an empty EventID — the
// anonymous v0 single-machine mode. The option is therefore safe to apply
// unconditionally with a possibly-zero StreamID.
//
// Use this when a single Machine drives one known stream and you want library-
// stamped identity without standing up the multi-stream Runtime. Do not also
// route a Machine configured this way through Runtime: the Runtime owns
// identity stamping for the Machines it manages and never sets a per-Machine
// StreamID, so the two paths never both stamp the same event.
//
// EventID ownership is identical to Runtime output: the returned string may be
// retained freely and is never overwritten by a later event.
func WithStreamID(id StreamID) MachineOption {
	return func(m *Machine) {
		m.streamID = id
		m.stampIdentity = !id.IsZero()
	}
}

// New creates and returns a Machine ready to receive samples.
// cfg must pass Validate(); sink must be non-nil; now may be nil (defaults
// to time.Now).
func New(cfg Config, sink MachineSink, now TimeSource, opts ...MachineOption) (*Machine, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if sink == nil {
		return nil, errNilSink
	}
	if now == nil {
		now = time.Now
	}
	m := &Machine{
		cfg:       cfg,
		now:       now,
		sink:      sink,
		ema:       newEMA(cfg.EMAAlpha, cfg.EMATimeConstant),
		estimator: IdentityEstimator{},
	}
	for _, opt := range opts {
		opt(m)
	}
	if m.absencePolicy != AbsencePause && m.absencePolicy != AbsenceReset {
		return nil, ErrInvalidAbsencePolicy
	}
	if err := m.streamID.Validate(); err != nil {
		return nil, err
	}
	return m, nil
}

// errNilSink is returned by New when called with a nil MachineSink. Constructed
// via errors.New for parity with the rest of the package's sentinel errors
// (e.g. ErrNotFound, ErrEventNotFound).
var errNilSink = errors.New("dwellfsm: sink must not be nil")

// State returns the machine's current coarse state.
func (m *Machine) State() State { return m.state }

// EMAValue returns the current smoothed indicator value.
func (m *Machine) EMAValue() float64 {
	if m.smoother != nil {
		return m.smoother.Value()
	}
	return m.ema.Value()
}

// Update feeds one timestamped indicator sample to the FSM.
// indicator must be in [0, 1]; values outside that range are clamped.
// t is the wall-clock time of the sample; if zero, the TimeSource is used.
//
// Update delivers each transition synchronously to the registered MachineSink.
// Callers that want to avoid the MachineSink dispatch (and the implicit Event
// escape that the interface call forces) should use UpdateInto, which writes
// events into caller-owned storage and returns a count.
//
// Robustness contract:
//   - If indicator is NaN or ±Inf, the sample is silently dropped (EMA and
//     state are unchanged) and DroppedSampleCount() / NaNInfSampleCount() are
//     incremented. The calling site is a hot path, so no per-sample logging
//     occurs; consumers should poll the counter to detect a misbehaving sensor.
//   - Timestamps must be monotonically non-decreasing across calls. A sample
//     whose t is strictly less than the previous accepted sample's t is
//     silently dropped (EMA and state unchanged) and DroppedSampleCount() /
//     OutOfOrderSampleCount() are incremented. Equal timestamps are accepted
//     (multiple events in the same nanosecond — degenerate but valid).
func (m *Machine) Update(indicator float64, t time.Time) {
	_ = m.update(indicator, t)
}

// update is Update with an internal acceptance result. Runtime uses the result
// to keep wall-clock activity/freshness orthogonal to samples preStep rejects;
// the exported API intentionally remains source-compatible.
func (m *Machine) update(indicator float64, t time.Time) bool {
	raw, presence, enter, exit, wallAt, evidenceAt, ok := m.preStep(indicator, t)
	if !ok {
		return false
	}
	// Pass dispatchSink=true so transition calls m.sink.OnEvent interleaved
	// with the state mutations — preserving the v0/v1 ordering invariant
	// (synchronous sinks see m.goneSent at the moment ABSENT is delivered,
	// not after the dwell→GONE branch has already mutated it).
	var buf [2]Event
	_ = m.transition(raw, presence, enter, exit, wallAt, evidenceAt, &buf, true)
	return true
}

// UpdateInto feeds one timestamped indicator sample to the FSM and writes any
// resulting transition events into the caller-owned out array, returning the
// number of events written (0, 1, or 2).
//
// UpdateInto is the alloc-free counterpart to Update: it does NOT invoke the
// MachineSink and the Machine does NOT retain a pointer to out after the call
// returns. The caller is responsible for dispatching the events (or
// discarding them). The natural caller pattern is:
//
//	var out [2]dwellfsm.Event
//	n := m.UpdateInto(sample, &out)
//	for i := 0; i < n; i++ {
//	    handle(out[i])
//	}
//
// n is always in 0..2 so the loop is safe with a *[2]Event.
//
// "Alloc-free" applies to the core FSM step: the built-in EMA smoother and
// the default IdentityEstimator both run on the stack, and the gates in
// TestAllocs_MachineUpdateInto_* hold at 0 allocs/op for this configuration.
// Plugged-in components are out of scope: a custom Smoother,
// PresenceEstimator, or ThresholdAdapter may allocate inside UpdateAt,
// Estimate, Observe, or Thresholds. The built-in PercentileAdapter owns a
// reusable scratch window and is allocation-free after construction.
//
// Return values:
//   - 0: no transition fired (steady state, sample dropped per the Update
//     contract, or hysteresis band).
//   - 1: a single transition fired (PRESENT, ABSENT, or GONE alone). This is
//     the common case.
//   - 2: the zero-dwell ABSENT+GONE pair — when Config.DwellBeforeGone == 0
//     and the indicator drops below ExitThreshold while the machine is
//     PRESENT, ABSENT is emitted first, followed immediately by GONE. See
//     fsm_test.go TestZeroDwellGoneImmediately ("Zero-dwell GONE fires
//     immediately"). The events are written to out[0] and out[1] in the
//     order they fire (ABSENT, then GONE).
//
// Sample acceptance and the underlying state machine behavior are identical
// to Update — only the event delivery mechanism differs. All other contracts
// (NaN/±Inf drop, out-of-order drop, threshold semantics, dwell, rate-limit,
// pre-roll) are preserved.
//
// Dynamic thresholds are accepted only when they satisfy the same finite
// 0 <= exit < enter <= 1 invariant as Config. An invalid adapter result falls
// back to the Machine's validated static thresholds for that sample. This
// keeps Update and UpdateInto behavior identical and prevents contradictory
// PRESENT→ABSENT bursts from a collapsed adaptive band.
//
// Lifetime: events in out are valid until the next call to UpdateInto or
// Update on this Machine that re-uses the same backing storage. The Event
// struct itself is value-typed and self-contained — the Metadata map is
// always nil on FSM-emitted events, and EMAValue/RawValue/At/Kind are scalars.
// If the Machine was configured with WithStreamID, UpdateInto also stamps
// StreamID/Sequence/EventID; the EventID is an independently allocated string,
// so it remains valid past the next call. Without WithStreamID (the
// Runtime-managed path included, since the Runtime never sets a per-Machine
// StreamID), those identity fields stay zero/empty and the Runtime stamps its
// own EventID downstream.
//
// Concurrency: same as Update — sequential use is safe; concurrent callers
// must hold external locks.
func (m *Machine) UpdateInto(s Sample, out *[2]Event) int {
	raw, presence, enter, exit, wallAt, evidenceAt, ok := m.preStep(s.Indicator, s.At)
	if !ok {
		return 0
	}

	// dispatchSink=false: transition only records events into buf. The
	// caller's *[2]Event receives 0/1/2 events copied below.
	var buf [2]Event
	n := m.transition(raw, presence, enter, exit, wallAt, evidenceAt, &buf, false)

	switch n {
	case 0:
		return 0
	case 1:
		out[0] = buf[0]
		return 1
	default: // n == 2: zero-dwell ABSENT+GONE
		out[0] = buf[0]
		out[1] = buf[1]
		return 2
	}
}

// transition is the single, shared hysteresis + dwell + emit core called by
// both Update (dispatchSink=true) and UpdateInto (dispatchSink=false). It
// writes each fired event into out at the next free slot, advances
// m.lastFiredAt for rate-limit accounting, and (when dispatchSink) calls
// m.sink.OnEvent INTERLEAVED with the state mutations — that interleaving is
// load-bearing for synchronous sinks (Runtime.makeStreamSink captures
// m.goneSent into a snapshot, and must see goneSent=false at the moment
// ABSENT is delivered, not after the GONE branch ran).
//
// Returns the number of events written to out (0..2). A validated hysteresis
// band makes PRESENT and ABSENT mutually exclusive for one sample; the only
// two-event path is zero-dwell ABSENT+GONE.
//
// The dispatchSink bool is a constant at each call site, so the compiler can
// specialize the two branches and the dead-store of the buffer in the
// dispatchSink=true path is optimized away.
func (m *Machine) transition(raw, presence, enter, exit float64, wallAt, evidenceAt time.Time, out *[2]Event, dispatchSink bool) int {
	n := 0

	// emit builds the transition event directly into the next free out slot
	// from its scalar fields, rather than taking a fully-constructed Event by
	// value. This matters on the anonymous hot path: Event is 192 B (half of
	// which is the zero StreamID), so passing it by value into a closure and
	// then copying it into out[n] doubled the per-transition copy cost. Writing
	// the fields straight into out[n] does the struct store exactly once; the
	// only remaining copy is the mandatory by-value pass into Sink.OnEvent,
	// whose signature we cannot change.
	emit := func(kind EventKind, presence, raw float64) {
		m.lastFiredAt[kind] = wallAt
		ev := &out[n]
		*ev = Event{Kind: kind, At: wallAt, EMAValue: presence, RawValue: raw}
		// Stamp library-level identity when a StreamID is configured (see
		// WithStreamID). The zero-StreamID anonymous path skips this entirely,
		// leaving StreamID/Sequence/EventID at their zero values — v0 behavior.
		if m.stampIdentity {
			m.seq++
			ev.StreamID = m.streamID
			ev.Sequence = m.seq
			ev.EventID = eventID(m.streamID, m.seq, ev.At.UnixNano(), kind)
		}
		n++
		if dispatchSink {
			// out[n-1] is the event we just wrote; OnEvent takes Event by
			// value (interface contract), so this copy is unavoidable.
			m.sink.OnEvent(*ev)
		}
	}

	if m.state == StateAbsent && presence >= enter {
		if m.cfg.PreRollRequired == 0 || m.preRollCount >= m.cfg.PreRollRequired {
			m.state = StatePresent
			m.absentSince = time.Time{}
			m.absentSinceSet = false
			m.goneSent = false
			m.preRollCount = 0
			emit(EventPresent, presence, raw)
		}
	}

	if m.state == StatePresent && presence <= exit {
		m.state = StateAbsent
		m.absentSince = evidenceAt
		m.absentSinceSet = true
		emit(EventAbsent, presence, raw)
	}

	if m.state == StateAbsent && m.absentSinceSet && !m.goneSent {
		if evidenceAt.Sub(m.absentSince) >= m.cfg.DwellBeforeGone {
			if m.tryRateLimit(EventGone, wallAt) {
				m.goneSent = true
				emit(EventGone, presence, raw)
			}
		}
	}

	return n
}

// preStep performs the sample-acceptance and pre-FSM computation shared by
// Update and UpdateInto: NaN/±Inf drop, out-of-order drop, clamp, smoothing,
// presence estimation, threshold resolution (with adapter Observe), and
// pre-roll counter maintenance.
//
// Returns (raw, presence, enter, exit, t, ok). When ok is false the sample
// was dropped and no transition logic should run.
//
// The hysteresis + dwell + emit logic deliberately stays in the per-entry
// methods so that Update can dispatch synchronously to the sink (preserving
// the v0/v1 ordering invariant — snapshots captured inside the sink's
// OnEvent see m.goneSent at the moment of the event) while UpdateInto
// buffers into caller-owned storage.
func (m *Machine) preStep(indicator float64, t time.Time) (raw, presence, enter, exit float64, wallAt, evidenceAt time.Time, ok bool) {
	// Drop NaN / ±Inf before any state mutation — these poison the EMA
	// forever because NaN propagates through every subsequent multiply/add.
	if math.IsNaN(indicator) || math.IsInf(indicator, 0) {
		m.droppedNaNInf++
		return 0, 0, 0, 0, t, m.evidenceAt, false
	}
	if t.IsZero() {
		t = m.now()
	}
	// Drop out-of-order samples — a backwards t would let time.Sub return a
	// negative duration, which means the dwell-to-GONE check would never
	// fire (and could leave absentSince pointing to a future timestamp).
	if m.hasLastSample && t.Before(m.lastSampleAt) {
		m.droppedOutOrder++
		return 0, 0, 0, 0, t, m.evidenceAt, false
	}
	wasUnknown := m.evidenceStatus == EvidenceUnknown
	m.advanceEvidenceClock(t)
	m.lastSampleAt = t
	m.hasLastSample = true
	if wasUnknown {
		incrementSaturating(&m.knownRecoveryCount)
	}
	m.evidenceStatus = EvidenceKnown
	m.unknownSince = time.Time{}
	// Clamp input.
	if indicator < 0 {
		indicator = 0
	}
	if indicator > 1 {
		indicator = 1
	}
	raw = indicator

	var smoothed float64
	if m.smoother != nil {
		smoothed = m.smoother.UpdateAt(indicator, m.evidenceAt)
	} else {
		smoothed = m.ema.Update(indicator, m.evidenceAt)
	}

	// Apply presence estimator: converts smoothed indicator into a calibrated
	// presence score. IdentityEstimator (default) is a no-op and the compiler
	// inlines it away. Custom estimators (e.g. TemperatureScalingEstimator)
	// run here, between the smoother and the hysteresis check.
	var fault bool
	smoothed, fault = boundedPresence(smoothed, raw)
	if fault {
		m.componentFaults++
	}
	presence, fault = boundedPresence(m.estimator.Estimate(smoothed), smoothed)
	if fault {
		m.componentFaults++
	}

	// Resolve current thresholds before observing this sample so an observation
	// never moves the boundary used to classify itself. Adapters operate in the
	// same calibrated-presence domain as hysteresis, not on the raw input.
	enter, exit = m.cfg.EnterThreshold, m.cfg.ExitThreshold
	if m.thresholdAdapter != nil {
		adaptiveEnter, adaptiveExit := m.thresholdAdapter.Thresholds()
		if validThresholdPair(adaptiveEnter, adaptiveExit) {
			enter, exit = adaptiveEnter, adaptiveExit
		} else {
			m.componentFaults++
		}
		m.thresholdAdapter.Observe(presence, m.evidenceAt)
	}

	// Pre-roll gate: require N consecutive above-threshold presence samples
	// before the hysteresis crossing counts as a PRESENT edge.
	if m.cfg.PreRollRequired > 0 && m.state == StateAbsent {
		if presence >= enter {
			m.preRollCount++
		} else {
			m.preRollCount = 0
		}
	}
	m.lastKnownEvidenceAt = m.evidenceAt
	m.hasKnownEvidence = true

	return raw, presence, enter, exit, t, m.evidenceAt, true
}

// advanceEvidenceClock applies the accepted two-clock contract. The interval
// ending at wallAt contributes only when the preceding observation was Known.
// This intentionally assumes frame-cadence sampling: the Known→Unknown gap is
// credited as evidence and is therefore bounded by one observation interval.
func (m *Machine) advanceEvidenceClock(wallAt time.Time) {
	if !m.hasLastSample {
		m.evidenceAt = wallAt
		return
	}
	if m.evidenceStatus == EvidenceKnown {
		m.evidenceAt = m.evidenceAt.Add(wallAt.Sub(m.lastSampleAt))
	}
}

func (m *Machine) observeUnknown(t time.Time) bool {
	if t.IsZero() {
		t = m.now()
	}
	if m.hasLastSample && t.Before(m.lastSampleAt) {
		m.droppedOutOrder++
		incrementSaturating(&m.outOfOrderUnknownCount)
		return false
	}

	enteringUnknown := m.evidenceStatus != EvidenceUnknown
	m.advanceEvidenceClock(t)
	if enteringUnknown && m.absencePolicy == AbsenceReset && m.absentSinceSet && !m.goneSent {
		// Rebase instead of clearing the candidate: recovery remains StateAbsent
		// and does not invent a duplicate ABSENT edge, while accumulated known
		// absence restarts from zero evidence duration.
		m.absentSince = m.evidenceAt
	}
	m.lastSampleAt = t
	m.hasLastSample = true
	if enteringUnknown {
		m.unknownSince = t
	}
	m.evidenceStatus = EvidenceUnknown
	incrementSaturating(&m.unknownCount)
	return true
}

// boundedPresence enforces the [0,1], finite contract at a custom-component
// boundary without allocating. Non-finite output falls back to the preceding
// valid stage; finite overshoot is clamped. The bool reports a contract fault.
func boundedPresence(value, fallback float64) (float64, bool) {
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return fallback, true
	}
	if value < 0 {
		return 0, true
	}
	if value > 1 {
		return 1, true
	}
	return value, false
}

// validThresholdPair applies Config's hysteresis invariant to dynamic adapter
// output without allocating. The positive/ordered comparisons also reject NaN;
// the explicit infinity checks keep the intent clear for custom adapters.
func validThresholdPair(enter, exit float64) bool {
	return !math.IsInf(enter, 0) && !math.IsInf(exit, 0) &&
		exit >= 0 && enter <= 1 && exit < enter
}

// Run pumps samples from ch into the FSM until ctx is done or ch is closed.
// Each Sample carries an indicator value and a timestamp.
// This is the recommended concurrent entry-point: the caller owns ch and
// closes it on shutdown; Run returns when it drains.
func (m *Machine) Run(ctx context.Context, ch <-chan Sample) {
	for {
		select {
		case <-ctx.Done():
			return
		case s, ok := <-ch:
			if !ok {
				return
			}
			m.Update(s.Indicator, s.At)
		}
	}
}

// Sample is a single timestamped indicator observation for use with Run.
// Field order is optimised for struct alignment (time.Time first).
type Sample struct {
	// At is the wall-clock time of the observation.
	// If zero, the Machine's TimeSource is used inside Update.
	At time.Time
	// Indicator is the raw presence signal in [0, 1].
	Indicator float64
}

// Reset returns the machine to its initial zero state (StateAbsent, EMA
// cleared, no pending timers, drop counters cleared). The Config and
// TimeSource are preserved.
func (m *Machine) Reset() {
	m.ema.Reset()
	if m.smoother != nil {
		m.smoother.Reset()
	}
	if m.thresholdAdapter != nil {
		m.thresholdAdapter.Reset()
	}
	m.state = StateAbsent
	m.absentSince = time.Time{}
	m.absentSinceSet = false
	m.goneSent = false
	m.preRollCount = 0
	m.lastFiredAt = [3]time.Time{}
	m.lastSampleAt = time.Time{}
	m.evidenceAt = time.Time{}
	m.lastKnownEvidenceAt = time.Time{}
	m.unknownSince = time.Time{}
	m.hasLastSample = false
	m.hasKnownEvidence = false
	m.evidenceStatus = EvidenceUnseen
	m.droppedNaNInf = 0
	m.droppedOutOrder = 0
	m.componentFaults = 0
	m.unknownCount = 0
	m.knownRecoveryCount = 0
	m.invalidValidityCount = 0
	m.outOfOrderUnknownCount = 0
}

// DroppedSampleCount returns the total number of samples that have been
// silently dropped because they violated the Update contract (NaN, ±Inf, or
// out-of-order timestamp). Reset() clears this counter.
func (m *Machine) DroppedSampleCount() uint64 {
	return m.droppedNaNInf + m.droppedOutOrder
}

// ComponentFaultCount returns the number of invalid values produced by a
// custom Smoother, PresenceEstimator, or ThresholdAdapter. The Machine keeps
// processing with a bounded fallback so one bad plugin result cannot poison
// its state. Reset clears this counter.
func (m *Machine) ComponentFaultCount() uint64 { return m.componentFaults }

// NaNInfSampleCount returns the number of samples dropped specifically because
// indicator was NaN or ±Inf. Reset() clears this counter.
func (m *Machine) NaNInfSampleCount() uint64 {
	return m.droppedNaNInf
}

// OutOfOrderSampleCount returns the number of samples dropped specifically
// because their timestamp went backwards relative to the previous accepted
// sample. Equal timestamps are accepted, not counted here. Reset() clears
// this counter.
func (m *Machine) OutOfOrderSampleCount() uint64 {
	return m.droppedOutOrder
}

// tryRateLimit returns true if the rate-limit window has elapsed for kind
// since the last emission. It does NOT update lastFiredAt — that is done in
// step when the event is recorded.
func (m *Machine) tryRateLimit(kind EventKind, t time.Time) bool {
	if m.cfg.RateLimit == 0 {
		return true
	}
	last := m.lastFiredAt[kind]
	return last.IsZero() || t.Sub(last) >= m.cfg.RateLimit
}
