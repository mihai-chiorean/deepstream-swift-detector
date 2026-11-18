package dwellfsm

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"
)

// Sink is the context-aware, error-returning event delivery interface used by
// Runtime and the composable delivery helpers in this file. Machine instead
// uses MachineSink because Machine.Update is a synchronous, allocation-gated
// callback with no context or error-return path.
//
// The context and error return enable:
//   - Deadline/cancellation propagation to HTTP/gRPC delivery backends.
//   - Error return for DLQ routing and retry composition.
//   - Backpressure signaling (Async sink returns an error on drop rather
//     than silently discarding).
//
// Implementations must document their blocking behavior. The Runtime
// wraps Sink calls with panic recovery so a panicking Sink does not crash
// the process.
type Sink interface {
	Emit(ctx context.Context, e Event) error
}

// SinkFunc is a function adapter for Sink.
type SinkFunc func(ctx context.Context, e Event) error

// Emit implements Sink.
func (f SinkFunc) Emit(ctx context.Context, e Event) error { return f(ctx, e) }

// AdaptMachineSink wraps a MachineSink to satisfy Sink. It ignores the caller
// context and always returns nil because MachineSink.OnEvent has neither
// cancellation nor an error return. Prefer a native Sink for I/O delivery.
func AdaptMachineSink(s MachineSink) Sink {
	return SinkFunc(func(_ context.Context, e Event) error {
		s.OnEvent(e)
		return nil
	})
}

// LegacySinkAdapter is the former name of AdaptMachineSink.
//
// Deprecated: use AdaptMachineSink.
func LegacySinkAdapter(s EventSink) Sink { return AdaptMachineSink(s) }

// BackpressurePolicy controls what happens when an Async sink's buffer is full.
type BackpressurePolicy int

const (
	// BlockProducer blocks the Emit call until the worker has capacity.
	// Correct for finite-rate producers that must not drop events.
	BlockProducer BackpressurePolicy = iota

	// DropOldest drops the oldest buffered item to make room for the new one.
	// Maintains chronological ordering of kept items.
	DropOldest

	// DropNewest drops the incoming item if the buffer is full.
	// Protects items already in the buffer from being evicted.
	DropNewest

	// SampleLatest drops ALL buffered items and replaces with the newest.
	// This can be useful for sample-like work where only the newest value
	// matters. Events are state transitions, so it is not a generally safe
	// event-sink default: start from DefaultAsyncPolicy (BlockProducer for every
	// EventKind) and opt individual non-GONE kinds into dropping deliberately.
	//
	// Runtime sample-queue backpressure uses the same enum and defaults to
	// SampleLatest; the sidecar overrides sample admission to BlockProducer.
	SampleLatest
)

// BackoffPolicy returns the wait duration for a given retry attempt number
// (1-indexed: attempt=1 is the first retry after the first failure).
type BackoffPolicy func(attempt int) time.Duration

// ConstantBackoff returns a BackoffPolicy that always waits d.
func ConstantBackoff(d time.Duration) BackoffPolicy {
	return func(_ int) time.Duration { return d }
}

// ExponentialBackoff returns a BackoffPolicy that doubles the wait on each
// attempt, starting at base and capped at max.
func ExponentialBackoff(base, max time.Duration) BackoffPolicy {
	return func(attempt int) time.Duration {
		d := base
		for i := 1; i < attempt; i++ {
			d *= 2
			if d > max {
				return max
			}
		}
		return d
	}
}

// --- Composable sink primitives ---

// FanOut returns a Sink that delivers each event to all provided sinks.
// It calls each sink in order and collects errors. If multiple sinks fail,
// all errors are joined via errors.Join so callers can use errors.Is/errors.As
// to inspect individual failures.
// FanOut calls all sinks even if an earlier one returns an error.
func FanOut(sinks ...Sink) Sink {
	return SinkFunc(func(ctx context.Context, e Event) error {
		var errs []error
		for _, s := range sinks {
			if err := s.Emit(ctx, e); err != nil {
				errs = append(errs, fmt.Errorf("dwellfsm/fanout: %w", err))
			}
		}
		return errors.Join(errs...)
	})
}

// Filter returns a Sink that only calls inner when predicate(event) is true.
// When the predicate returns false, Emit returns nil (not an error).
func Filter(predicate func(Event) bool, inner Sink) Sink {
	return SinkFunc(func(ctx context.Context, e Event) error {
		if !predicate(e) {
			return nil
		}
		return inner.Emit(ctx, e)
	})
}

// DeadLetter returns a Sink that routes events to dlq when inner.Emit fails.
// If dlq.Emit also fails, the error is returned but the event is not
// re-routed (prevents infinite loops). The dlq must never be nil.
func DeadLetter(inner Sink, dlq Sink) Sink {
	return SinkFunc(func(ctx context.Context, e Event) error {
		if err := inner.Emit(ctx, e); err != nil {
			// Route once; joining both failures exposes a broken safety path
			// without recursively sending the event through the DLQ again.
			if dlqErr := dlq.Emit(ctx, e); dlqErr != nil {
				return errors.Join(err, dlqErr)
			}
			return err
		}
		return nil
	})
}

// Retry returns a Sink that retries inner.Emit up to maxAttempts times on
// error, waiting backoff(attempt) between retries. If all attempts fail,
// the last error is returned. If maxAttempts <= 0, it is treated as 1
// (no retry). Context cancellation aborts retries immediately.
func Retry(inner Sink, maxAttempts int, backoff BackoffPolicy) Sink {
	if maxAttempts <= 0 {
		maxAttempts = 1
	}
	return SinkFunc(func(ctx context.Context, e Event) error {
		var lastErr error
		for attempt := 1; attempt <= maxAttempts; attempt++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			lastErr = inner.Emit(ctx, e)
			if lastErr == nil {
				return nil
			}
			if attempt < maxAttempts {
				wait := backoff(attempt)
				if wait > 0 {
					select {
					case <-ctx.Done():
						return ctx.Err()
					case <-time.After(wait):
					}
				}
			}
		}
		return lastErr
	})
}

// defaultAsyncBufSize is the buffer applied when NewAsyncWithPolicy /
// Async are called with bufSize <= 0. Kept as a named constant so the
// magic number is documented and tunable in one place.
const defaultAsyncBufSize = 64

// ErrAsyncDropped is the umbrella sentinel for "this event did not reach
// the worker queue". Every non-delivery outcome from AsyncSink.Emit
// satisfies errors.Is(err, ErrAsyncDropped):
//
//   - DropNewest: the incoming event was discarded because the channel was
//     full. Returned as the pre-baked errDropNewest sentinel
//     (drop-path zero allocation).
//   - DropOldest: an older buffered event was evicted to make room. The
//     incoming event was enqueued; ErrAsyncDropped reports the eviction
//     via the pre-baked errDropOldestEvicted sentinel.
//   - SampleLatest: one or more older buffered events were drained so
//     only the newest survives; pre-baked errSampleLatestDrained sentinel.
//   - BlockProducer with ctx cancellation: producer aborted while waiting
//     for queue space. When ctx.Err() is context.Canceled or
//     context.DeadlineExceeded (the two stdlib values, which is what
//     stdlib's WithCancel / WithDeadline / WithCancelCause all surface
//     via Err()), Emit returns the pre-baked errBlockProducerCancelled /
//     errBlockProducerDeadline sentinel — zero allocation. Both satisfy
//     errors.Is for the umbrella ErrAsyncDropped, the producer-cancel
//     sub-class ErrAsyncCancelled, AND the corresponding stdlib context
//     sentinel. A non-stdlib ctx.Err() (only possible with a custom
//     context.Context implementation whose Err() returns something other
//     than context.Canceled / context.DeadlineExceeded) falls back to
//     fmt.Errorf and pays one allocation. Callers who attached a cause
//     via context.WithCancelCause should call context.Cause(ctx)
//     separately — Emit reports the chain via ctx.Err() only.
//
// Successful enqueue (BlockProducer that got space; DropNewest that fit;
// DropOldest/SampleLatest with capacity to spare) returns nil. Callers that
// only care about delivery can keep treating nil as "queued"; callers that
// want metrics route through errors.Is(err, ErrAsyncDropped); callers that
// specifically need to distinguish a producer-side cancel use
// errors.Is(err, ErrAsyncCancelled) or errors.Is(err, context.Canceled).
//
// Allocation contract: all four hot-path drop sentinels and both
// BlockProducer-cancel sentinels are pre-baked at package init, so
// AsyncSink.Emit returns them with zero allocations under the stdlib
// ctx.Err() values. The fmt.Errorf fallback for non-standard ctx.Err()
// values is the only allocating exit and is a cold edge.
var ErrAsyncDropped = errors.New("dwellfsm: async sink dropped event")

// ErrAsyncDelivery identifies an event that reached an AsyncSink worker but
// whose inner Sink returned an error. Queue admission and downstream delivery
// are separate guarantees; inspect AsyncSink.DeliveryError or WaitErr at
// health and shutdown boundaries. Use errors.Is rather than matching text.
var ErrAsyncDelivery = errors.New("dwellfsm: async event delivery failed")

// ErrAsyncCancelled is reported alongside ErrAsyncDropped when the
// BlockProducer policy aborts because ctx fired before queue space opened.
// It is a distinct sentinel so callers can separate "policy drop" from
// "producer cancel" while still treating both as non-delivery via
// errors.Is(err, ErrAsyncDropped). The underlying context sentinel
// (context.Canceled or context.DeadlineExceeded) is composed into the
// returned error via errors.Join in a package-level var, so
// errors.Is(err, context.Canceled) / errors.Is(err, context.DeadlineExceeded)
// keep working without per-call allocation.
var ErrAsyncCancelled = errors.New("dwellfsm: async sink producer cancelled")

// Pre-baked drop and cancel sentinels. Constructing these once at package
// init keeps the hot path zero-alloc: AsyncSink.Emit returns them
// directly instead of paying for a fmt.Errorf each call.
//
// All six satisfy errors.Is(err, ErrAsyncDropped). The two cancel
// variants additionally satisfy errors.Is(err, ErrAsyncCancelled) and
// the corresponding stdlib ctx sentinel.
//
// For a non-stdlib ctx.Err() value (only possible with a custom
// context.Context implementation whose Err() returns something other
// than context.Canceled / context.DeadlineExceeded), AsyncSink.Emit
// falls back to fmt.Errorf in blockProducerCancelErr — that path
// allocates once per cancel, which is acceptable because cancel is
// cold (one event per producer shutdown). Stdlib WithCancelCause does
// NOT trigger the fallback: its ctx.Err() still returns context.Canceled
// and the cause is retrieved separately via context.Cause(ctx).
var (
	errDropNewest          = fmt.Errorf("%w: drop-newest", ErrAsyncDropped)
	errDropOldestEvicted   = fmt.Errorf("%w: drop-oldest evicted", ErrAsyncDropped)
	errSampleLatestDrained = fmt.Errorf("%w: sample-latest drained", ErrAsyncDropped)
	// errBlockProducerCancelled / errBlockProducerDeadline join all three
	// sentinels callers may errors.Is-test for: ErrAsyncDropped (drop class),
	// ErrAsyncCancelled (producer-cancel sub-class), and the stdlib
	// context.Canceled / context.DeadlineExceeded. They are package-level
	// vars so the BlockProducer-cancel path returns one of them directly
	// with zero allocation, covering the two ctx.Err() values stdlib emits.
	errBlockProducerCancelled = errors.Join(ErrAsyncDropped, ErrAsyncCancelled, context.Canceled)
	errBlockProducerDeadline  = errors.Join(ErrAsyncDropped, ErrAsyncCancelled, context.DeadlineExceeded)
)

// blockProducerCancelErr maps ctx.Err() to the appropriate pre-baked
// sentinel so the BlockProducer-cancel path is zero-allocation for the
// two values stdlib produces. A non-stdlib ctx.Err() value (only
// possible with a custom context.Context implementation; stdlib's
// WithCancel / WithDeadline / WithCancelCause all surface
// context.Canceled or context.DeadlineExceeded via Err()) falls back
// to fmt.Errorf so the chain still satisfies errors.Is on the umbrella
// sentinels.
func blockProducerCancelErr(err error) error {
	switch err {
	case context.Canceled:
		return errBlockProducerCancelled
	case context.DeadlineExceeded:
		return errBlockProducerDeadline
	default:
		return fmt.Errorf("%w: %w: %w", ErrAsyncDropped, ErrAsyncCancelled, err)
	}
}

// AsyncPolicy configures backpressure behaviour for an AsyncSink.
//
// Default is applied when no per-kind override is present.
// PerEventKind maps specific EventKind values to their own policy, overriding
// Default for those kinds.
//
// Recommended construction via DefaultAsyncPolicy; tune PerEventKind from
// there rather than building from scratch.
// Field order is optimised for struct alignment (16 → 8 pointer bytes).
type AsyncPolicy struct {
	// PerEventKind overrides Default for specific event kinds. A nil map means
	// all events use Default.
	PerEventKind map[EventKind]BackpressurePolicy
	// Default is used when no PerEventKind entry exists for the incoming event.
	Default BackpressurePolicy
}

// policyFor returns the effective BackpressurePolicy for the given EventKind.
func (p AsyncPolicy) policyFor(k EventKind) BackpressurePolicy {
	if override, ok := p.PerEventKind[k]; ok {
		if override >= BlockProducer && override <= SampleLatest {
			return override
		}
		return BlockProducer
	}
	pol := p.Default
	if pol < BlockProducer || pol > SampleLatest {
		// Constructors cannot return an error without breaking the API. Treat an
		// invalid enum as the lossless policy instead of falling through Emit and
		// returning nil without enqueueing anything.
		return BlockProducer
	}
	return pol
}

// DefaultAsyncPolicy returns a safe policy that never drops any event kind.
// All three event kinds (EventPresent, EventAbsent, EventGone) default to
// BlockProducer so that state-transition events — particularly EventGone —
// are never silently discarded under load.
//
// Callers who want drop behaviour for low-priority events can override
// specific kinds via PerEventKind:
//
//	p := DefaultAsyncPolicy()
//	p.PerEventKind[EventPresent] = SampleLatest
func DefaultAsyncPolicy() AsyncPolicy {
	return AsyncPolicy{
		Default: BlockProducer,
		PerEventKind: map[EventKind]BackpressurePolicy{
			EventPresent: BlockProducer,
			EventAbsent:  BlockProducer,
			EventGone:    BlockProducer, // GONE must never be silently dropped
		},
	}
}

// Async wraps inner with an async delivery queue using a single flat policy
// applied to all event kinds. This constructor is retained for backward
// compatibility with existing callers.
//
// For per-kind control — in particular, to ensure EventGone is never dropped
// while allowing EventPresent to be sampled — use NewAsyncWithPolicy instead.
//
// Policy semantics and the corresponding Emit return value are documented
// on AsyncSink.Emit and ErrAsyncDropped. In summary, when the channel is
// full:
//   - SampleLatest: drains the channel and replaces with the newest event;
//     Emit returns errSampleLatestDrained (errors.Is(err, ErrAsyncDropped))
//     when any event was drained.
//   - DropNewest: drops the incoming event; Emit returns errDropNewest.
//   - DropOldest: removes the oldest buffered item to make room; Emit
//     returns errDropOldestEvicted on eviction.
//   - BlockProducer: blocks until there is room or ctx fires; on cancel
//     Emit returns a value satisfying errors.Is(err, ErrAsyncDropped) AND
//     errors.Is(err, ErrAsyncCancelled), wrapped with the underlying
//     ctx.Err() so errors.Is(err, context.Canceled) keeps working.
//
// Every drop and cancel surfaces via errors.Is(err, ErrAsyncDropped) so
// metrics/DLQ composition can count drops without string-matching.
func Async(ctx context.Context, inner Sink, bufSize int, policy BackpressurePolicy) *AsyncSink {
	return NewAsyncWithPolicy(ctx, inner, bufSize, AsyncPolicy{Default: policy})
}

// NewAsyncWithPolicy wraps inner with an async delivery queue using a
// per-event-kind backpressure policy. The background goroutine runs until ctx
// is cancelled. Callers must cancel ctx to stop the worker and avoid a
// goroutine leak; Wait does not stop the worker — it only blocks until the
// worker has exited, so call Wait after cancelling ctx to join the final
// buffer drain.
//
// Use DefaultAsyncPolicy() as the starting point and tune PerEventKind to
// allow drop for high-frequency low-priority events while keeping EventGone
// at BlockProducer.
func NewAsyncWithPolicy(ctx context.Context, inner Sink, bufSize int, p AsyncPolicy) *AsyncSink {
	if ctx == nil {
		panic("dwellfsm: NewAsyncWithPolicy: context must not be nil")
	}
	if inner == nil {
		panic("dwellfsm: NewAsyncWithPolicy: inner Sink must not be nil")
	}
	if bufSize <= 0 {
		bufSize = defaultAsyncBufSize
	}
	// Detach caller-owned policy storage. Emit may run concurrently with the
	// caller after construction; retaining the map would turn an innocent policy
	// edit into a data race and could change delivery semantics mid-flight.
	if p.PerEventKind != nil {
		perKind := make(map[EventKind]BackpressurePolicy, len(p.PerEventKind))
		for kind, policy := range p.PerEventKind {
			perKind[kind] = policy
		}
		p.PerEventKind = perKind
	}
	s := &AsyncSink{
		inner:     inner,
		ch:        make(chan Event, bufSize),
		policy:    p,
		done:      make(chan struct{}),
		workerCtx: ctx,
	}
	// Worker goroutine: drain ch into inner.Emit until ctx is cancelled,
	// then flush whatever is still buffered before exiting. Spawned inline
	// so the constructor is the only call site — there is no half-
	// initialised window where AsyncSink exists without a running worker.
	go func() {
		defer close(s.done)
		shutdown := func() {
			// Take the writer lock to wait out every producer that passed the
			// stopped check, then publish stopped before draining. No Emit can
			// enqueue after this point, so the empty-channel observation below is
			// final rather than a race.
			s.mu.Lock()
			s.stopped = true
			s.mu.Unlock()
			for {
				select {
				case e := <-s.ch:
					if err := s.inner.Emit(context.Background(), e); err != nil {
						s.recordDeliveryError(err)
					}
				default:
					return
				}
			}
		}
		for {
			if ctx.Err() != nil {
				shutdown()
				return
			}
			select {
			case <-ctx.Done():
				shutdown()
				return
			case e := <-s.ch:
				if err := s.inner.Emit(ctx, e); err != nil {
					s.recordDeliveryError(err)
				}
			}
		}
	}()
	return s
}

// AsyncSink is returned by Async / NewAsyncWithPolicy. It implements Sink and
// can be closed via context cancellation followed by Wait.
type AsyncSink struct {
	inner          Sink
	workerCtx      context.Context //nolint:containedctx // worker lifetime is constructor-context scoped
	ch             chan Event
	done           chan struct{}
	policy         AsyncPolicy
	mu             sync.RWMutex
	deliveryErrMu  sync.RWMutex
	deliveryErr    error
	deliveryErrors atomic.Uint64
	stopped        bool
}

// Compile-time interface assertion.
var _ Sink = (*AsyncSink)(nil)

// Emit implements Sink. The behavior when the channel is full depends on the
// AsyncPolicy set at construction. If a PerEventKind override exists for
// e.Kind it takes precedence over Default.
//
// Return value (see ErrAsyncDropped for the discrimination model):
//
//   - nil: the event was successfully enqueued. The BlockProducer path
//     always returns nil on success; drop policies return nil when the
//     event fit without displacing anything.
//   - errors.Is(err, ErrAsyncDropped): one or more events did not reach the
//     worker. The wrapper distinguishes which policy fired (drop-newest,
//     drop-oldest evicted, sample-latest drained N).
//   - errors.Is(err, ErrAsyncCancelled) AND errors.Is(err, ErrAsyncDropped):
//     BlockProducer aborted because ctx fired before space opened. The
//     underlying ctx.Err() is also joined so context.Canceled and
//     context.DeadlineExceeded remain matchable.
//
// Allocation contract: Emit stores the Event value directly. EventID is an
// owned immutable string, so enqueue and drop decisions do not clone it.
func (s *AsyncSink) Emit(ctx context.Context, e Event) error {
	if ctx == nil {
		panic("dwellfsm: AsyncSink.Emit: context must not be nil")
	}
	// RLock spans the enqueue decision. Shutdown takes the writer lock, which
	// waits for all admitted sends, marks stopped, and only then drains. This is
	// the synchronization that prevents a post-drain enqueue from being reported
	// as successful after the worker exits.
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.stopped {
		err := s.workerCtx.Err()
		if err == nil {
			err = context.Canceled
		}
		return blockProducerCancelErr(err)
	}
	if err := s.workerCtx.Err(); err != nil {
		return blockProducerCancelErr(err)
	}

	switch s.policy.policyFor(e.Kind) {
	case BlockProducer:
		// Cold pre-check: ctx already cancelled, drop without Cloning.
		if err := ctx.Err(); err != nil {
			return blockProducerCancelErr(err)
		}
		// Hot path: probe for room before the potentially blocking send.
		// The probe and the committing send race against the worker,
		// but the worker is the only consumer so capacity only grows
		// while we're between the probe and the committing send —
		// either send arm is safe.
		if len(s.ch) < cap(s.ch) {
			select {
			case s.ch <- e:
				return nil
			default:
				// Lost the race; fall through to blocking send.
			}
		}
		select {
		case s.ch <- e:
		case <-ctx.Done():
			return blockProducerCancelErr(ctx.Err())
		case <-s.workerCtx.Done():
			return blockProducerCancelErr(s.workerCtx.Err())
		}
	case DropNewest:
		// Capacity-first: if the buffer is saturated, return the
		// pre-baked sentinel without paying for Clone. Zero allocs
		// in the steady-state drop case.
		if len(s.ch) >= cap(s.ch) {
			return errDropNewest
		}
		// Racing producers can fill the slot between probe and send.
		select {
		case s.ch <- e:
			return nil
		default:
			return errDropNewest
		}
	case DropOldest:
		// Capacity-first non-blocking probe.
		if len(s.ch) < cap(s.ch) {
			select {
			case s.ch <- e:
				return nil
			default:
				// Lost the race; fall through to the evict path.
			}
		}
		// Channel full: drain one old item to make room, then send.
		// The post-drain send is non-blocking
		// because a concurrent producer could race into the freed slot.
		evicted := false
		select {
		case <-s.ch:
			evicted = true
		default:
		}
		select {
		case s.ch <- e:
			if evicted {
				return errDropOldestEvicted
			}
			return nil
		default:
			return errDropOldestEvicted
		}
	case SampleLatest:
		// Drain all buffered items; only the newest matters.
		drained := 0
		for {
			select {
			case <-s.ch:
				drained++
				continue
			default:
			}
			break
		}
		// Post-drain the channel has at least one free slot unless
		// a concurrent producer raced in. Try a non-blocking send.
		select {
		case s.ch <- e:
			if drained > 0 {
				return errSampleLatestDrained
			}
			return nil
		default:
			// Race lost; report the drain (or empty-drain) as the drop.
			return errSampleLatestDrained
		}
	}
	return nil
}

func (s *AsyncSink) recordDeliveryError(err error) {
	s.deliveryErrors.Add(1)
	s.deliveryErrMu.Lock()
	s.deliveryErr = errors.Join(ErrAsyncDelivery, err)
	s.deliveryErrMu.Unlock()
}

// DeliveryErrorCount returns the number of worker-side inner Sink failures.
// It is safe to poll concurrently with Emit and delivery.
func (s *AsyncSink) DeliveryErrorCount() uint64 { return s.deliveryErrors.Load() }

// DeliveryError returns the most recent worker-side delivery failure, wrapped
// with ErrAsyncDelivery, or nil if every attempted delivery has succeeded.
func (s *AsyncSink) DeliveryError() error {
	s.deliveryErrMu.RLock()
	err := s.deliveryErr
	s.deliveryErrMu.RUnlock()
	return err
}

// Wait blocks until the background goroutine exits (context cancelled and
// all remaining buffered events attempted). It does not report downstream
// failures; use WaitErr when confirmed delivery matters.
func (s *AsyncSink) Wait() {
	<-s.done
}

// WaitErr waits for worker shutdown and returns the most recent delivery
// failure. The constructor context must be cancelled first, as with Wait.
func (s *AsyncSink) WaitErr() error {
	<-s.done
	return s.DeliveryError()
}

// --- DLQ implementations ---

// MemoryRingDLQ returns a Sink that stores failed events in an in-memory
// ring buffer of the given capacity. When the buffer is full, the oldest
// event is overwritten. Safe for dev/test; not durable across restarts.
func MemoryRingDLQ(capacity int) *MemoryRingDLQSink {
	if capacity <= 0 {
		capacity = 256
	}
	return &MemoryRingDLQSink{
		buf: make([]Event, capacity),
		cap: capacity,
	}
}

// MemoryRingDLQSink is a non-durable in-memory ring DLQ.
type MemoryRingDLQSink struct {
	buf   []Event
	cap   int
	head  int // next write position
	count int
	mu    sync.RWMutex
}

// Emit implements Sink. Appends the event to the ring buffer, overwriting
// the oldest entry when full.
func (r *MemoryRingDLQSink) Emit(_ context.Context, e Event) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.buf[r.head] = e
	r.head = (r.head + 1) % r.cap
	if r.count < r.cap {
		r.count++
	}
	return nil
}

// Events returns a copy of all events currently in the DLQ, oldest first.
func (r *MemoryRingDLQSink) Events() []Event {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.count == 0 {
		return nil
	}
	out := make([]Event, r.count)
	if r.count < r.cap {
		copy(out, r.buf[:r.count])
	} else {
		// Full ring: read from head (oldest) around to head-1 (newest).
		n := copy(out, r.buf[r.head:])
		copy(out[n:], r.buf[:r.head])
	}
	return out
}

// Len returns the number of events currently in the ring.
func (r *MemoryRingDLQSink) Len() int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.count
}
