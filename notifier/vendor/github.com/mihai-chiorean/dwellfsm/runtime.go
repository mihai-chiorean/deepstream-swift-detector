package dwellfsm

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"runtime"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

// ErrNotFound is returned by Forget when the given StreamID has no live Machine.
var ErrNotFound = errors.New("dwellfsm: stream not found")

// ErrSnapshotPersistence identifies a snapshot that could not be built or
// saved. Forget can return it when a terminal snapshot cannot be built; Drain
// returns it when any stream still has an unresolved snapshot failure after
// all workers exit. Use errors.Is rather than matching error text.
var ErrSnapshotPersistence = errors.New("dwellfsm: snapshot persistence failed")

// StatefulAdapter is an optional extension of ThresholdAdapter. Adapters that
// carry learned state across restarts implement this interface. The Runtime
// calls MarshalState on every snapshot save and UnmarshalState when restoring
// a Machine from the StateStore.
type StatefulAdapter interface {
	ThresholdAdapter
	// MarshalState serialises adapter-internal state to opaque bytes.
	// Returning nil is valid (treated as "no state to persist").
	MarshalState() []byte
	// UnmarshalState restores state from bytes previously returned by
	// MarshalState. An empty/nil slice must be handled gracefully (treated as
	// "start fresh").
	UnmarshalState([]byte) error
}

// defaultShardCount is runtime.NumCPU() evaluated at startup.
var defaultShardCount = runtime.NumCPU()

const (
	defaultShardQueueDepth = 64
	defaultIdleTTL         = 10 * time.Minute
	// defaultMachineTTL bounds how long a Machine stays resident with no
	// samples. It is non-zero because releasing a registered route does not
	// reclaim resident state and neither does closing its RegistrationSet: a
	// registered-path caller that never calls Forget by StreamID would
	// otherwise retain every identity it ever saw for the Runtime's lifetime.
	// This matches the `dwellfsm serve` sidecar's long-standing 10m default.
	// WithMachineTTL(0) restores the old unbounded-residency behaviour.
	defaultMachineTTL = 10 * time.Minute
)

// shardWorkKind distinguishes the type of work sent to a shard worker.
type shardWorkKind uint8

const (
	shardWorkSample               shardWorkKind = iota // normal sample submission
	shardWorkForget                                    // explicit Forget(streamID) request
	shardWorkEvict                                     // maintenance sweep: staleness then TTL eviction (sweepNow set)
	shardWorkBatch                                     // SubmitBatch per-shard group (batch set)
	shardWorkHandleSample                              // direct registered-handle submission
	shardWorkRegisteredBatch                           // compact registered-plan group
	shardWorkForgetHandle                              // direct ForgetHandle control request
	shardWorkReleaseRegistrations                      // owner-scoped route release group
	shardWorkStatus                                    // cold resident-status query
	shardWorkKindCount
)

// shardWorkBranch is a mechanically linked white-box observation of the
// concrete ownership branch executed by each work switch. Production callers
// ignore it; exhaustive tests require every valid tag to reach its distinct
// branch in settlement and in the worker loop.
type shardWorkBranch uint8

const (
	shardWorkBranchSample shardWorkBranch = iota
	shardWorkBranchForget
	shardWorkBranchEvict
	shardWorkBranchBatch
	shardWorkBranchHandleSample
	shardWorkBranchRegisteredBatch
	shardWorkBranchForgetHandle
	shardWorkBranchReleaseRegistrations
	shardWorkBranchStatus
	shardWorkBranchUnknown
)

// shardWork is one unit of work queued to a shard worker.
// Field order is alignment-optimised. Batch and registered variants share one
// tagged payload word so optional handle support does not grow every queue item.
type shardWork struct {
	// sweepNow is the instant a shardWorkEvict sweep was scheduled. The handler
	// derives both the eviction cutoff (machineTTL) and the staleness cutoff
	// (staleAfter) from it. Carrying the instant rather than a precomputed
	// cutoff keeps shardWork at its tuned size with two deadlines instead of
	// one, and keeps each "is this feature enabled" test next to the code that
	// acts on it.
	sweepNow   time.Time
	forgetResp chan<- error // for shardWorkForget: send result back to caller
	// payload is a kind-tagged pointer: *sampleBatch for shardWorkBatch,
	// *registeredSampleBatch for shardWorkRegisteredBatch, and
	// *streamRegistration for registered control/sample kinds. These variants
	// are mutually exclusive. One unsafe.Pointer keeps shardWork at its legacy
	// 176-byte size instead of taxing every Submit/SubmitBatch queue copy with
	// a second pointer. The channel/worker owns the pointed-to value's lifetime.
	payload  unsafe.Pointer
	streamID StreamID
	sample   Sample
	kind     shardWorkKind
	validity ObservationValidity
}

func (work shardWork) batchPayload() *sampleBatch {
	return (*sampleBatch)(work.payload)
}

func (work shardWork) registrationPayload() *streamRegistration {
	return (*streamRegistration)(work.payload)
}

func (work shardWork) registeredBatchPayload() *registeredSampleBatch {
	return (*registeredSampleBatch)(work.payload)
}

func (work shardWork) releaseGroupPayload() *registrationReleaseGroup {
	return (*registrationReleaseGroup)(work.payload)
}

// streamState is the per-stream runtime bookkeeping owned by one shard.
// All fields are accessed exclusively from the shard's worker goroutine.
//
// currentRC is set on every sample by handleWork before invoking
// Machine.Update so the synchronous sink closure (makeStreamSink) can read
// the already-loaded *RuntimeConfig without doing a second atomic load.
// It is shard-private and only safe to read while the shard goroutine is
// in the middle of handling that sample.
type streamState struct {
	lastActive time.Time
	// freshness is the ADR 0002 second axis. Only the shard worker writes it:
	// the staleness sweep sets Stale, the sample path sets Fresh. Nothing that
	// runs during source silence may write State, so a stale stream keeps the
	// last truth actually observed.
	freshness     Freshness
	machine       *Machine
	currentRC     *RuntimeConfig
	id            StreamID
	lastEventID   string
	seq           uint64
	lastConfigRev uint64 // config rev at last getOrCreate or refreshConfig call
}

type runtimeStatusRequest struct {
	response chan<- runtimeStatusResult
	reg      *streamRegistration
	id       StreamID
}

type runtimeStatusResult struct {
	status StreamStatus
	err    error
}

// pendingSnapshot couples a durable snapshot with its in-process attempt
// epoch. Sequence cannot order all snapshots (terminal snapshots can share the
// last event sequence), so the shard-owned epoch prevents an older async Save
// success from clearing a newer build/save failure for the same stream. The
// epoch belongs to the shard rather than streamState so eviction/recreation
// cannot reset it.
type pendingSnapshot struct {
	snapshot StreamSnapshot
	epoch    uint64
}

// shard owns one shard-worker goroutine plus one snapshot-worker goroutine.
// The shard-worker owns the `streams` map and the `queue` channel; the
// snapshot-worker owns the `snapPending` map (guarded by `snapMu`) and the
// `snapCond` condition variable.
//
// Snapshot semantics (PA-5): the shard-worker calls `enqueueSnapshot` from
// makeStreamSink / evictStream / persistShardState rather than calling
// `r.store.Save` inline. The snapshot-worker drains snapPending and performs
// the (potentially slow) store.Save off the per-event hot path.
//
// Coalesce-by-StreamID: snapPending holds at most one snapshot per StreamID.
// A second enqueue for the same StreamID overwrites the first — "latest
// wins" — so a healthy worker needs no queue-depth policy. A terminal worker
// rejects later handoffs and records them as persistence failures.
type shard struct {
	queue chan shardWork
	// workerDone closes on both normal Drain exit and unexpected worker
	// termination. workerCause is non-nil only for the latter. Registration
	// controls select this signal so a dead shard can never strand a waiter.
	workerDone  chan struct{}
	workerCause atomic.Pointer[runtimeWorkerCause]
	terminal    atomic.Bool
	// inFlight counts samples that have been enqueued onto `queue` but
	// have not yet completed processing on the shard worker. Used by
	// (*Runtime).WaitForIdle to detect the gap between "removed from
	// queue" and "snapshot enqueued / sink emit complete". Incremented
	// by Submit before the channel send; decremented by handleWork after
	// the work item finishes.
	inFlight atomic.Int64
	// streams is keyed by StreamID (comparable struct) rather than StreamID.Key()
	// (a heap-allocated string) to avoid one allocation per sample on the
	// steady-state fast path.
	streams map[StreamID]*streamState
	// streamsHigh is the largest len(streams) this shard has held. Go never
	// shrinks a map's bucket array on delete, so without this the shard keeps
	// peak-occupancy backing forever after a Forget wave.
	streamsHigh int
	// snapshotEpoch orders every snapshot build/save attempt owned by this
	// shard. Only the shard worker reads or writes it. Keeping the clock on the
	// shard makes ordering survive Machine eviction/recreation without a global
	// atomic or an unbounded per-stream generation ledger.
	snapshotEpoch uint64

	// batchFree recycles SubmitBatch group buffers (see runtime_batch.go).
	// Producers take from it when grouping; the shard worker (or a
	// backpressure drop path) puts back after consumption. Buffered channel
	// rather than sync.Pool so the alloc gates stay GC-independent.
	batchFree chan *sampleBatch

	// rebalanceMu serializes queue-full reconstruction. Ordinary successful
	// sends stay lock-free; only SampleLatest/DropOldest slow paths take it.
	// All metrics, logging, control wakeups, and buffer cleanup happen after
	// this mutex is released. Nonblocking producer callbacks may reenter without
	// deadlocking on rebalanceMu; callbacks must still obey their own no-blocking
	// contracts and must not wait for Runtime quiescence from a producer path.
	rebalanceMu     sync.Mutex
	rebalancePoolMu sync.Mutex
	rebalanceFree   *rebalanceBuffer
	rebalanceIdle   uint32

	// snapPending holds the latest snapshot waiting to be persisted, keyed
	// by StreamID. Coalesce-by-StreamID: a later enqueue overwrites an
	// earlier pending snapshot for the same stream.
	snapPending map[StreamID]pendingSnapshot
	snapMu      sync.Mutex
	snapCond    *sync.Cond
	// idleCond is signalled when the shard transitions to fully idle (queue
	// drained, inFlight zero, snapshot worker quiescent). It shares snapMu so
	// the idle predicate (idleLocked) reads all of queue/inFlight/snapBusy/
	// snapPending under one lock. It is SEPARATE from snapCond so that
	// enqueueSnapshot's Signal (which targets only the snapshot worker) can
	// never be consumed by a WaitForIdle waiter, which would otherwise lose
	// the wakeup and leave the snapshot unprocessed. Only WaitForIdle waits
	// on idleCond; only the shard/snapshot workers broadcast it.
	idleCond *sync.Cond
	// snapClosed signals the snapshot-worker that no further enqueues will
	// happen and it should drain and exit. Set under snapMu by the shard
	// worker after persistShardState during Drain.
	snapClosed bool
	// snapBusy is true while the snapshot worker is iterating a swapped-out
	// batch (i.e., between the unlock that swapped snapPending and the
	// completion of the corresponding store.Save loop). Used by WaitForIdle
	// to distinguish "no pending work" from "work in flight".
	snapBusy bool
	// snapTerminal is set under snapMu when the snapshot worker exits
	// abnormally. Pending work is accounted as failed and cleared at that
	// transition. Later enqueues fail closed instead of accumulating work that
	// no goroutine can consume.
	snapTerminal bool
	// snapTerminalQuiescent becomes true only after every active/pending
	// attempt abandoned at worker exit has been recorded in the failure
	// registry. WaitForIdle must not return in the gap between rejecting new
	// enqueues and completing that bookkeeping.
	snapTerminalQuiescent bool
	// snapRejectedInFlight counts terminal-worker handoffs that have reserved a
	// rejection token under snapMu but have not yet committed their per-stream
	// failure record. Terminal idle requires zero so WaitForIdle cannot return
	// between observing snapTerminal and recording the rejected attempt.
	snapRejectedInFlight int

	// name is pre-formatted ("shard-N") to avoid fmt.Sprintf on every
	// handleWork call (the defer passes it to recoverPanic).
	name  string
	index int

	// registrationCloseCount and registrationCloseNext are cold-path bucket
	// metadata used only while registrationMu and handleMu are both held.
	// Keeping the counters on the already-bounded shard set lets a grouped
	// RegistrationSet.Close place its one-pointer-per-claim scratch directly
	// in (shard, registration ordinal) order without a second scratch slice or
	// an O(N log N) sort.
	registrationCloseCount uint32
	registrationCloseNext  uint32
}

// tryEnqueueSnapshot upserts snap into the shard's pending map and wakes the
// snapshot worker. Coalesce-by-StreamID: a prior pending snapshot for the
// same StreamID is overwritten — the latest snapshot always wins.
//
// A false return reserves one snapRejectedInFlight token. The caller MUST
// commit the rejected attempt to Runtime failure bookkeeping and then call
// finishRejectedSnapshot. Production callers must therefore use
// Runtime.enqueueSnapshot rather than calling this helper directly.
func (sh *shard) tryEnqueueSnapshot(snap pendingSnapshot) bool {
	sh.snapMu.Lock()
	if sh.snapTerminal {
		sh.snapRejectedInFlight++
		sh.snapMu.Unlock()
		return false
	}
	sh.snapPending[snap.snapshot.StreamID] = snap
	sh.snapMu.Unlock()
	sh.snapCond.Signal()
	return true
}

// enqueueSnapshot hands one built attempt to the shard's snapshot worker. A
// terminal worker rejects the handoff; record that attempt immediately so
// Drain cannot report false durability and do not retain it in snapPending.
func (r *Runtime) enqueueSnapshot(sh *shard, snap pendingSnapshot) error {
	if sh.tryEnqueueSnapshot(snap) {
		return nil
	}
	defer sh.finishRejectedSnapshot()
	err := fmt.Errorf("%w on shard %d", errSnapshotWorkerUnavailable, sh.index)
	r.recordSnapshotFailure(snap.snapshot.StreamID, snap.epoch, err)
	return err
}

// finishRejectedSnapshot releases the token reserved by tryEnqueueSnapshot's
// terminal path after the failure record is committed. Broadcast under the
// same lock used by idleLocked so a terminal waiter cannot miss the transition.
func (sh *shard) finishRejectedSnapshot() {
	sh.snapMu.Lock()
	sh.snapRejectedInFlight--
	sh.idleCond.Broadcast()
	sh.snapMu.Unlock()
}

// idleLocked reports whether the shard is fully quiescent. Caller MUST hold
// sh.snapMu: the snapshot-state reads (snapBusy, snapPending) require it, and
// holding it across the queue/inFlight reads is what closes the lost-wakeup
// window against signalIfIdle (which broadcasts under the same lock).
//
// Healthy-worker idle means, simultaneously:
//   - the work channel has zero buffered items,
//   - inFlight (samples dequeued but not yet finished) is zero,
//   - snapPending is empty,
//   - snapBusy is false (the snapshot worker is not mid-Save-batch).
//
// Terminal-worker idle instead requires queue/inFlight zero plus
// snapTerminalQuiescent and zero rejected handoffs in flight. Together they
// prove every abandoned active/pending attempt and concurrent rejection has
// entered failure bookkeeping.
func (sh *shard) idleLocked() bool {
	if sh.snapTerminal {
		return sh.snapTerminalQuiescent &&
			sh.snapRejectedInFlight == 0 &&
			len(sh.queue) == 0 && sh.inFlight.Load() == 0
	}
	return len(sh.queue) == 0 &&
		sh.inFlight.Load() == 0 &&
		!sh.snapBusy &&
		len(sh.snapPending) == 0
}

// signalIfIdle wakes any goroutine parked in WaitForIdle iff the shard has
// just transitioned to fully idle. Called by the shard worker after every
// completed work item (sample, Forget, or Evict).
//
// Hot-path discipline: the common case (backlog present, or work still in
// flight) is a single buffered-channel length read plus an atomic load — no
// mutex. The snapMu lock + Broadcast is taken ONLY on the rare drain-to-idle
// transition, never on steady-state throughput. The pre-check is racy by
// design: a false negative is harmless (the next completion re-checks), and a
// false positive merely takes the lock and re-confirms under idleLocked before
// broadcasting, so no spurious wakeup escapes the lock.
//
// Broadcasting idleCond under snapMu (the same lock WaitForIdle holds while it
// reads inFlight/queue via idleLocked) is what makes the wakeup durable and
// lost-wakeup-free: the decrement-then-broadcast on this side is serialised
// against the locked predicate check on the waiter side.
func (sh *shard) signalIfIdle() {
	// Racy fast-path reject: if there is still buffered work or work in
	// flight, the shard cannot be idle. Avoids the lock on the hot path.
	if len(sh.queue) != 0 || sh.inFlight.Load() != 0 {
		return
	}
	sh.snapMu.Lock()
	if sh.idleLocked() {
		// Broadcast under the lock so no waiter about to call idleCond.Wait()
		// can miss the transition (the waiter checks idleLocked under snapMu).
		sh.idleCond.Broadcast()
	}
	sh.snapMu.Unlock()
}

// closeSnapshots marks the snapshot worker for shutdown after it drains any
// remaining pending snapshots. Called once per shard during Drain, after the
// shard worker has flushed all final per-stream snapshots.
func (sh *shard) closeSnapshots() {
	sh.snapMu.Lock()
	sh.snapClosed = true
	sh.snapMu.Unlock()
	sh.snapCond.Broadcast()
}

// Runtime is the multi-stream coordinator. It maintains N sharded worker
// goroutines (N = runtime.NumCPU() by default). Each StreamID is
// deterministically routed to one shard via fnv32(StreamID.Key()) % N,
// preserving per-stream ordering without cross-shard coordination.
//
// Construct with NewRuntime; do not copy after construction.
type Runtime struct {
	store StateStore
	// restore is the RejectStream restore-policy state (ADR 0011): nil
	// under the legacy StartFresh binding, non-nil only when an explicit
	// StateStoreRestoreRejectStream binding was configured.
	restore    *restoreBinding
	metrics    MetricsCollector
	sink       Sink
	components ComponentFactory
	cfg        ConfigHolder
	logger     *slog.Logger
	stopCh     chan struct{}
	// admissions combines the draining flag (high bit) with the number of
	// producer calls that passed the shutdown gate (low bits). A single atomic
	// add admits Submit/SubmitBatch/Forget without a mutex on the hot path.
	// Drain sets the high bit, closes stopCh to release blocked producers, and
	// shard workers wait for admissionsDone before their final queue drain. This
	// closes the old check-then-send race where a producer could enqueue after a
	// shard had observed stopCh and exited.
	admissions      atomic.Uint64
	admissionsDone  chan struct{}
	admissionsClose sync.Once
	// snapshotFailures contains only the newest unresolved failure per stream.
	// Snapshot workers clear an entry only when a save at the same or a newer
	// epoch succeeds. It is cold-path state: the steady sample path never
	// takes this mutex.
	snapshotErrMu            sync.Mutex
	snapshotFailures         map[StreamID]snapshotFailure
	snapshotTerminalFailures map[snapshotTerminalKey]error
	// activeStreams is the Runtime-wide machine count. Shard workers mutate it
	// only on cold create/evict paths; using an atomic keeps the gauge correct
	// across concurrently active shards without touching steady-state samples.
	activeStreams atomic.Int64
	// emitCtx is the context handed to r.sink.Emit on every per-event
	// dispatch. It is cancelled by emitCancel at the start of Drain so a
	// wedged HTTP/RPC sink can observe shutdown and abort in-flight
	// requests instead of blocking the shard goroutine until drainTimeout
	// at the caller. Storage in a struct field is justified because
	// makeStreamSink returns a long-lived closure that must read the
	// current ctx; the alternative (a per-emit param threaded through
	// MachineSinkFunc) would change the synchronous MachineSink contract.
	emitCtx    context.Context //nolint:containedctx // see field godoc
	emitCancel context.CancelFunc
	shards     []*shard
	// stagingFree recycles SubmitBatch grouping scratch (see runtime_batch.go).
	stagingFree chan *batchStaging
	wg          sync.WaitGroup
	idleTTL     time.Duration
	machineTTL  time.Duration // 0 = disabled (background eviction)
	// maxResidentPerShard caps live Machines per shard; 0 disables the cap.
	// Read only by the shard workers on the cold create path.
	maxResidentPerShard int
	staleAfter          time.Duration
	stalenessSink       StalenessSink
	evictionInterval    time.Duration
	policy              BackpressurePolicy
	absencePolicy       AbsencePolicy
	trackActivity       bool
	// Registered-handle control-plane state is appended after the legacy hot
	// Runtime fields so the optional feature does not perturb their offsets.
	// handleRoot is a stable, lazily populated direct page table read by
	// SubmitHandle without locks; handleMu serializes registry mutation.
	// registrationClosePlanMu serializes non-empty RegistrationSet.Close plans
	// before their first shard control is published. Without this Runtime-wide
	// gate, two multi-shard plans can each park one shard at its ready barrier
	// while the other plan's control is queued behind it on the opposite shard.
	// The cold-path lock order is RegistrationSet.mu -> this mutex ->
	// registrationMu -> handleMu. Empty-set Close never takes this mutex.
	registrationClosePlanMu sync.Mutex
	registrationMu          sync.Mutex
	handleMu                sync.Mutex
	handleRoot              atomic.Pointer[streamHandleRoot]
	// Exactly three Runtime-global registration indexes: canonical identity
	// routes plus the two owner-qualified claim indexes. RegistrationSet holds
	// only an intrusive list and counters, never an ordinary map.
	handleByIdentity                map[string]*streamRegistration
	claimByOwnerIdentity            registrationClaimIndex
	claimByOwnerHandle              registrationClaimIndex
	registrationClaims              *registrationClaimRoot
	registrationPoison              error // registrationMu + handleMu
	handleFree                      registrationFreeSet
	handleSlotsCreated              uint32
	handleSlotsRetired              uint32
	registrationCapacity            uint32
	claimsLive                      uint32
	claimSlotsCreated               uint32
	claimSlotsRetired               uint32
	claimFree                       registrationFreeSet
	handleScope                     atomic.Uint32
	handleScopes                    *runtimeHandleScopeAllocator
	staleHandleSamples              atomic.Uint64
	stateCreationErrors             atomic.Uint64
	registrationInvariantFailures   atomic.Uint64
	registeredIdentities            atomic.Uint64
	registrationResidency           atomic.Uint64 // packed 24-bit attached + detached counts
	registrationClaimResidency      atomic.Uint64 // packed 24-bit active-owned + tombstone witness
	setOwnedRegisteredIdentities    atomic.Uint64
	tombstoneRegistrationClaims     atomic.Uint64
	terminalRetainedClaims          atomic.Uint64
	terminalRetainedIdentityCharges atomic.Uint64
	terminalRetainedClaimCharges    atomic.Uint64
	routeCapacityExhaustions        atomic.Uint64
	claimCapacityExhaustions        atomic.Uint64
	registrationCloseScratch        atomic.Uint64
	terminalDiscardedSamples        atomic.Uint64
	// registered-batch resources and registered-batch dispatch remain private until
	// a public ship/delete decision. Runtime construction stores only the
	// checked immutable bounds plus the nil arena pointer and inline 72-byte
	// first-use gate. No permit slice, group pool, ordinary scratch, fair scratch,
	// or backing array is allocated until registered batching is exercised.
	registeredBatchConcurrency uint8
	registeredBatchGroupLimit  uint64
	registeredBatchArena       atomic.Pointer[registeredBatchArena]
	registeredBatchGate        registeredBatchInitGate
	// rebalanceTestHook is nil in production and exists only for deterministic
	// white-box fault injection inside the locked ownership phase.
	rebalanceTestHook                  func(rebalanceTestStage)
	registeredBatchTestHook            func(registeredBatchTestStage)
	registeredBatchDispatchTestHook    func(registeredBatchDispatchTestStage, int)
	registeredBatchDispositionTestHook func(int, registeredBatchDisposition)
	registeredBatchTerminalTestHook    func(registeredBatchTerminalTestStage, error)
	registeredBatchTerminalTestObs     atomic.Pointer[registeredBatchTerminalTestObserver]

	stopOnce          sync.Once
	drainCalled       atomic.Bool
	terminalOnce      sync.Once
	terminalRequested atomic.Bool
	terminalCh        chan struct{}
	// terminalSettledCh closes only after every shard worker has entered the
	// no-callback terminal path and completed bounded ingress salvage. It is
	// distinct from terminalCh, which wakes blocked producers immediately.
	terminalSettledCh chan struct{}
	terminalMu        sync.Mutex
	terminalErr       error
}

type runtimeWorkerCause struct{ err error }

type rebalanceBuffer struct {
	items []shardWork
	next  *rebalanceBuffer
}

type snapshotFailure struct {
	err   error
	epoch uint64
}

type snapshotWorkerKind uint8

const (
	snapshotShardWorker snapshotWorkerKind = iota
	snapshotSaveWorker
	snapshotEpochClock
)

func (kind snapshotWorkerKind) String() string {
	switch kind {
	case snapshotShardWorker:
		return "shard worker"
	case snapshotSaveWorker:
		return "snapshot worker"
	case snapshotEpochClock:
		return "snapshot epoch clock"
	default:
		return "unknown worker"
	}
}

type snapshotTerminalKey struct {
	shard int
	kind  snapshotWorkerKind
}

var (
	errSnapshotEpochExhausted    = errors.New("dwellfsm: snapshot attempt epoch exhausted")
	errSnapshotWorkerUnavailable = errors.New("dwellfsm: snapshot worker unavailable")
)

const maxSnapshotEpoch = ^uint64(0)

// nextSnapshotEpoch allocates the ordering token for one build attempt. It is
// called only by the shard worker. Exhaustion fails closed: the counter stays
// at MaxUint64 and no attempt is allowed to wrap to zero and appear older than
// unresolved history.
func (sh *shard) nextSnapshotEpoch() (uint64, error) {
	if sh.snapshotEpoch == maxSnapshotEpoch {
		return 0, fmt.Errorf("%w on shard %d", errSnapshotEpochExhausted, sh.index)
	}
	sh.snapshotEpoch++
	return sh.snapshotEpoch, nil
}

const runtimeDrainingBit = uint64(1) << 63

// RuntimeOption is a functional option for NewRuntime.
type RuntimeOption func(*runtimeOptions)

type runtimeOptions struct {
	store                      StateStore
	metrics                    MetricsCollector
	sink                       Sink
	logger                     *slog.Logger
	idleTTL                    time.Duration
	machineTTL                 time.Duration
	maxResidentPerShard        int
	staleAfter                 time.Duration
	stalenessSink              StalenessSink
	evictionInterval           time.Duration
	policy                     BackpressurePolicy
	absencePolicy              AbsencePolicy
	components                 ComponentFactory
	shardCount                 int
	queueDepth                 int
	registrationCapacity       uint32
	registrationCapacitySet    bool
	registeredBatchConcurrency int
	// Explicit store binding (ADR 0011). legacyStoreSet records a
	// one-argument WithStateStore call so NewRuntime can reject a mixture
	// of legacy and explicit store-binding options.
	binding          StateStoreBinding
	bindingSet       bool
	legacyStoreSet   bool
	failureLimits    StateRestoreFailureLimits
	failureLimitsSet bool
	retryPolicy      StateRestoreRetryPolicy
	retryPolicySet   bool
}

// MachineComponents contains the optional hot-path components for one
// Runtime-managed stream. Nil fields select Machine defaults.
//
// Stateful implementations participate in Runtime snapshots through their
// StatefulAdapter, StatefulSmoother, or StatefulEstimator interfaces.
type MachineComponents struct {
	Smoother         Smoother
	Estimator        PresenceEstimator
	ThresholdAdapter ThresholdAdapter
}

// ComponentFactory creates components for a newly admitted stream. It runs on
// that stream's shard worker only on cold creation/restore, never on the
// steady-state sample path. Every call must return independently owned mutable
// components; sharing an adapter or smoother between streams is a data race.
type ComponentFactory func(StreamID) MachineComponents

// WithStateStore sets the persistence backend. Default: NoopStore{}.
//
// This legacy one-argument helper remains source- and behavior-compatible
// and explicitly binds StateStoreRestoreStartFresh: a Load error, invalid
// snapshot, or component restore failure logs a warning and starts the
// stream fresh. Use WithStateStoreBinding to select restore policy
// explicitly; BinaryStore requires the RejectStream binding. Mixing this
// helper with WithStateStoreBinding fails NewRuntime.
func WithStateStore(s StateStore) RuntimeOption {
	return func(o *runtimeOptions) {
		o.store = s
		o.legacyStoreSet = true
	}
}

// WithMetrics sets the metrics collector. Default: NoopMetrics{}.
func WithMetrics(m MetricsCollector) RuntimeOption {
	return func(o *runtimeOptions) { o.metrics = m }
}

// WithSink sets the event sink. Default: a silent no-op.
func WithSink(s Sink) RuntimeOption {
	return func(o *runtimeOptions) { o.sink = s }
}

// WithComponentFactory installs a per-stream component factory. A nil factory
// selects the built-in EMA, identity estimator, and static thresholds.
func WithComponentFactory(factory ComponentFactory) RuntimeOption {
	return func(o *runtimeOptions) { o.components = factory }
}

// WithRuntimeAbsencePolicy selects the immutable UNKNOWN absence policy for
// every Machine owned by the Runtime. Unsupported values make NewRuntime fail
// with ErrInvalidAbsencePolicy.
func WithRuntimeAbsencePolicy(p AbsencePolicy) RuntimeOption {
	return func(o *runtimeOptions) { o.absencePolicy = p }
}

// WithLogger sets the structured logger. Default: slog.Default().
func WithLogger(l *slog.Logger) RuntimeOption {
	return func(o *runtimeOptions) { o.logger = l }
}

// WithIdleTTL sets the idle eviction TTL for streams. Streams not seen for
// this long are snapshotted and evicted from memory. Default: 10 minutes.
func WithIdleTTL(d time.Duration) RuntimeOption {
	return func(o *runtimeOptions) { o.idleTTL = d }
}

// WithBackpressure sets the backpressure policy when a shard queue is full.
// Default: SampleLatest (newest sample wins; stale queued items are dropped).
func WithBackpressure(p BackpressurePolicy) RuntimeOption {
	return func(o *runtimeOptions) { o.policy = p }
}

// WithShardCount overrides the number of shard workers. Default: runtime.NumCPU().
// Values < 1 are ignored.
func WithShardCount(n int) RuntimeOption {
	return func(o *runtimeOptions) {
		if n >= 1 {
			o.shardCount = n
		}
	}
}

// WithShardQueueDepth overrides the per-shard channel buffer size. Default: 64.
// Values < 1 are ignored.
func WithShardQueueDepth(n int) RuntimeOption {
	return func(o *runtimeOptions) {
		if n >= 1 {
			o.queueDepth = n
		}
	}
}

// WithStreamRegistrationCapacity sets the immutable maximum number of route
// slots materialized by one Runtime and, independently, the maximum number of
// live-plus-tombstone RegistrationSet claims. Valid values are 1..1<<24-1.
// ReloadConfig cannot change this structural bound.
func WithStreamRegistrationCapacity(max uint32) RuntimeOption {
	return func(o *runtimeOptions) {
		o.registrationCapacity = max
		o.registrationCapacitySet = true
	}
}

// WithMachineTTL enables background TTL eviction. Machines whose last-active
// time is older than ttl are evicted by a background goroutine that runs on
// WithEvictionInterval (default 1 minute). Their state is persisted to
// StateStore before deletion so a subsequent Submit for the same StreamID can
// restore from the store.
//
// Default: 0 (disabled). When disabled, the eviction goroutine is not started.
// WithMachineTTL bounds resident Machine lifetime. A Machine that receives no
// samples for ttl is evicted by the background sweep (see WithEvictionInterval).
// Defaults to defaultMachineTTL; pass 0 to disable eviction entirely and keep
// every Machine resident until an explicit Forget.
func WithMachineTTL(ttl time.Duration) RuntimeOption {
	return func(o *runtimeOptions) { o.machineTTL = ttl }
}

// WithMaxResidentMachinesPerShard caps how many Machines may be live on a
// single shard. Once a shard is at its cap, a sample for a stream with no
// resident Machine is dropped instead of creating one: no Machine, no state
// restore, no event. Existing Machines are never evicted to make room, so a
// churn storm of unique identities cannot destroy real dwell state.
//
// The limit is per shard, so the Runtime-wide maximum is max*WithShardCount.
// Per-shard keeps the check on the worker's own map with no cross-shard
// counter on the creation path. Hash distribution is not perfectly even, so
// one shard can reach its cap while others still have headroom.
//
// The rejection is asynchronous and cannot be reported to the producer:
// Submit and the batch APIs return after queue admission, before the worker
// creates state, so the sample was already accepted. Rejections are visible
// only through MetricsCollector.SampleDropped with DropReasonResidentLimit.
//
// This bounds Machine *count*, not bytes. Go map buckets, component graphs,
// StateStore and Sink memory, queued samples, and process RSS are outside it.
//
// Default: 0 (disabled), like WithMachineTTL(0). It complements the TTL
// rather than replacing it: the TTL bounds how long an idle Machine lives,
// this bounds how many can exist at once.
// WithStaleAfter marks a stream STALE once it has produced no sample for d,
// and FRESH again on its next sample. Pass 0 to disable, matching
// WithMachineTTL(0). Disabled is the default.
//
// This is the ADR 0002 safety property: silence is reported as loss of
// evidence, never as absence. The sweep that runs during silence writes
// Freshness and nothing else — it cannot change State, emit an Event, or
// advance the FSM — so "the camera froze" can never become "the object left".
// What a consumer gets is the honest pair: the last observed State, plus the
// fact that it is no longer being confirmed.
//
// Notifications require WithStalenessSink. Without one the freshness axis is
// still tracked and still costs nothing extra to sweep; it simply has nowhere
// to be reported, which is useful only if you later add a sink.
//
// d must be less than WithMachineTTL when both are enabled; NewRuntime rejects
// a configuration where it is not. A stream evicted before it is ever marked
// stale tells the consumer nothing, which is the failure this option exists to
// prevent — see TestMachineTTLEvictionAndTheFallingEdge.
//
// Detection lags d by up to WithEvictionInterval, because staleness rides the
// existing maintenance sweep rather than arming a timer per stream.
func WithStaleAfter(d time.Duration) RuntimeOption {
	return func(o *runtimeOptions) {
		if d > 0 {
			o.staleAfter = d
		}
	}
}

// WithStalenessSink sets the destination for freshness changes. It has no
// effect unless WithStaleAfter is also configured.
//
// The sink is called synchronously from the shard worker, so it carries the
// same latency obligation as Sink. See StalenessSink for the full contract.
func WithStalenessSink(s StalenessSink) RuntimeOption {
	return func(o *runtimeOptions) { o.stalenessSink = s }
}

func WithMaxResidentMachinesPerShard(max int) RuntimeOption {
	return func(o *runtimeOptions) {
		if max >= 0 {
			o.maxResidentPerShard = max
		}
	}
}

// WithEvictionInterval sets how often the background eviction worker scans all
// shards for stale Machines. Only relevant when WithMachineTTL > 0.
// Default: 1 minute. Values < 1ms are ignored.
func WithEvictionInterval(interval time.Duration) RuntimeOption {
	return func(o *runtimeOptions) {
		if interval >= time.Millisecond {
			o.evictionInterval = interval
		}
	}
}

// NewRuntime constructs a Runtime pre-loaded with rc and starts N shard
// workers immediately. Call Drain(ctx) to shut down gracefully.
func NewRuntime(rc *RuntimeConfig, opts ...RuntimeOption) (*Runtime, error) {
	return newRuntimeWithHandleScopes(rc, &processRuntimeHandleScopes, opts...)
}

// newRuntimeWithHandleScopes exists so the no-wrap scope-exhaustion contract
// can be tested without consuming the process-global namespace.
func newRuntimeWithHandleScopes(rc *RuntimeConfig, scopes *runtimeHandleScopeAllocator, opts ...RuntimeOption) (*Runtime, error) {
	if rc == nil {
		return nil, fmt.Errorf("dwellfsm: NewRuntime: RuntimeConfig must not be nil")
	}
	frozenRC := detachRuntimeConfig(rc)
	if err := validateRuntimeConfig(frozenRC); err != nil {
		return nil, fmt.Errorf("dwellfsm: NewRuntime: invalid config: %w", err)
	}
	frozenRC.Rev = configRevision(frozenRC)
	o := &runtimeOptions{
		store:                      NoopStore{},
		metrics:                    NoopMetrics{},
		sink:                       SinkFunc(func(_ context.Context, _ Event) error { return nil }),
		logger:                     slog.Default(),
		idleTTL:                    defaultIdleTTL,
		machineTTL:                 defaultMachineTTL,
		evictionInterval:           time.Minute,
		policy:                     SampleLatest,
		shardCount:                 defaultShardCount,
		queueDepth:                 defaultShardQueueDepth,
		registrationCapacity:       uint32(streamHandleSlotMask),
		registeredBatchConcurrency: registeredBatchDefaultConcurrent,
	}
	for _, opt := range opts {
		opt(o)
	}
	if o.store == nil {
		return nil, fmt.Errorf("dwellfsm: NewRuntime: StateStore must not be nil")
	}
	if o.absencePolicy != AbsencePause && o.absencePolicy != AbsenceReset {
		return nil, ErrInvalidAbsencePolicy
	}
	// ADR 0002 §4a: a stream evicted before it is ever marked stale reports
	// nothing, so the staleness deadline is useless unless it fires first.
	// Rejecting the ordering at construction turns a silent, timing-dependent
	// hole into a startup error.
	if o.staleAfter > 0 && o.machineTTL > 0 && o.staleAfter >= o.machineTTL {
		return nil, fmt.Errorf(
			"dwellfsm: NewRuntime: WithStaleAfter(%s) must be less than WithMachineTTL(%s), "+
				"otherwise a stream is evicted before it is ever reported stale",
			o.staleAfter, o.machineTTL)
	}
	// Explicit store-binding validation (ADR 0011 Appendix C): a nil bound
	// store, an Unknown/out-of-range mode, a mixture of legacy and explicit
	// binding options, or restore failure/retry options without a
	// RejectStream binding all fail before any worker goroutine starts.
	var restore *restoreBinding
	if o.bindingSet {
		if o.legacyStoreSet {
			return nil, fmt.Errorf("dwellfsm: NewRuntime: WithStateStore and WithStateStoreBinding cannot be combined; pass the store inside the binding")
		}
		if o.binding.Store == nil {
			return nil, fmt.Errorf("dwellfsm: NewRuntime: StateStoreBinding.Store must not be nil")
		}
		switch o.binding.RestoreFailureMode {
		case StateStoreRestoreStartFresh:
		case StateStoreRestoreRejectStream:
			rb, err := newRestoreBinding(o.shardCount, o.failureLimits, o.retryPolicy)
			if err != nil {
				return nil, fmt.Errorf("dwellfsm: NewRuntime: %w", err)
			}
			restore = rb
		default:
			return nil, fmt.Errorf("dwellfsm: NewRuntime: invalid StateStoreBinding.RestoreFailureMode %d", o.binding.RestoreFailureMode)
		}
		o.store = o.binding.Store
	}
	if (o.failureLimitsSet || o.retryPolicySet) && restore == nil {
		return nil, fmt.Errorf("dwellfsm: NewRuntime: restore failure/retry options require a StateStoreRestoreRejectStream binding")
	}
	if o.metrics == nil {
		return nil, fmt.Errorf("dwellfsm: NewRuntime: MetricsCollector must not be nil")
	}
	if o.sink == nil {
		return nil, fmt.Errorf("dwellfsm: NewRuntime: Sink must not be nil")
	}
	if o.registrationCapacitySet && (o.registrationCapacity == 0 || uint64(o.registrationCapacity) > streamHandleSlotMask) {
		return nil, fmt.Errorf("dwellfsm: NewRuntime: stream registration capacity must be between 1 and %d", streamHandleSlotMask)
	}
	batchSizing, err := registeredBatchMemorySizing(o.shardCount, o.queueDepth, o.registeredBatchConcurrency)
	if err != nil {
		return nil, fmt.Errorf("dwellfsm: NewRuntime: registered batch resources: %w", err)
	}
	log := o.logger
	if log == nil {
		log = slog.Default()
	}

	emitCtx, emitCancel := context.WithCancel(context.Background())
	r := &Runtime{
		store:                      o.store,
		restore:                    restore,
		metrics:                    o.metrics,
		sink:                       o.sink,
		components:                 o.components,
		logger:                     log.With("component", "dwellfsm.runtime"),
		emitCtx:                    emitCtx,
		emitCancel:                 emitCancel,
		idleTTL:                    o.idleTTL,
		machineTTL:                 o.machineTTL,
		maxResidentPerShard:        o.maxResidentPerShard,
		staleAfter:                 o.staleAfter,
		stalenessSink:              o.stalenessSink,
		evictionInterval:           o.evictionInterval,
		policy:                     o.policy,
		absencePolicy:              o.absencePolicy,
		trackActivity:              o.idleTTL > 0 || o.machineTTL > 0 || o.staleAfter > 0,
		shards:                     make([]*shard, o.shardCount),
		stagingFree:                make(chan *batchStaging, stagingFreeCap),
		stopCh:                     make(chan struct{}),
		admissionsDone:             make(chan struct{}),
		terminalCh:                 make(chan struct{}),
		terminalSettledCh:          make(chan struct{}),
		handleScopes:               scopes,
		registrationCapacity:       o.registrationCapacity,
		registeredBatchConcurrency: uint8(o.registeredBatchConcurrency),
		registeredBatchGroupLimit:  batchSizing.activeGroupsPerShard,
		claimByOwnerIdentity:       registrationClaimIndex{kind: registrationClaimIdentityIndex},
		claimByOwnerHandle:         registrationClaimIndex{kind: registrationClaimHandleIndex},
	}
	r.registeredBatchGate.cond.L = &r.registeredBatchGate.mu
	r.cfg.p.Store(frozenRC)

	for i := range r.shards {
		sh := &shard{
			index:       i,
			name:        "shard-" + strconv.Itoa(i),
			queue:       make(chan shardWork, o.queueDepth),
			streams:     make(map[StreamID]*streamState),
			snapPending: make(map[StreamID]pendingSnapshot),
			batchFree:   make(chan *sampleBatch, o.queueDepth+batchFreeSlack),
			workerDone:  make(chan struct{}),
		}
		sh.snapCond = sync.NewCond(&sh.snapMu)
		sh.idleCond = sync.NewCond(&sh.snapMu)
		r.shards[i] = sh
	}

	// Go 1.22+ scopes range variables per-iteration, so capturing for the
	// goroutine spawn no longer needs the explicit `i, sh := i, sh` shadow.
	for i, sh := range r.shards {
		// Snapshot worker first so it is ready to receive enqueues the moment
		// the shard worker starts emitting them.
		r.wg.Add(1)
		go r.runSnapshotWorker(sh)

		r.wg.Add(1)
		go r.runShard(i, sh)
	}

	// Start the background maintenance worker when either deadline it drives is
	// enabled. Staleness and TTL eviction share one sweep.
	if r.machineTTL > 0 || r.staleAfter > 0 {
		r.wg.Add(1)
		go r.runEvictionWorker()
	}

	return r, nil
}

// newStreamMachine constructs one Runtime-owned Machine and contains panics
// from user component factories so a bad stream setup becomes an ordinary
// creation error instead of killing its shard worker.
func (r *Runtime) newStreamMachine(id StreamID, cfg Config, sink MachineSink) (machine *Machine, err error) {
	defer func() {
		if rv := recover(); rv != nil {
			machine = nil
			err = fmt.Errorf("dwellfsm: component factory for %s panicked: %s", id, safePanicMessage(rv))
		}
	}()
	if r.components == nil {
		return New(cfg, sink, nil, WithAbsencePolicy(r.absencePolicy))
	}
	components := r.components(id)
	var options [4]MachineOption
	options[0] = WithAbsencePolicy(r.absencePolicy)
	n := 1
	if components.Smoother != nil {
		options[n] = WithSmoother(components.Smoother)
		n++
	}
	if components.Estimator != nil {
		options[n] = WithEstimator(components.Estimator)
		n++
	}
	if components.ThresholdAdapter != nil {
		options[n] = WithThresholdAdapter(components.ThresholdAdapter)
		n++
	}
	return New(cfg, sink, nil, options[:n]...)
}

// shardFor returns the shard responsible for id.
// Uses an inline FNV-32a hash over the components of StreamID.Key() to avoid
// a heap allocation from fnv.New32a() and the intermediate string/[]byte.
//
// The modulo is done in uint32 space, not int — on 32-bit platforms (e.g.
// linux/arm), int(uint32) can become negative when the high bit is set, and
// Go's `%` of a negative dividend is negative, which would panic on the
// subsequent slice index. Staying in uint32 keeps the value non-negative for
// every possible hash output.
func (r *Runtime) shardFor(id StreamID) *shard {
	return r.shards[fnv32a(id)%uint32(len(r.shards))]
}

const (
	fnv32aOffset = uint32(2166136261)
	fnv32aPrime  = uint32(16777619)
)

// fnv32a computes FNV-32a over the concatenated raw bytes of id, matching the
// byte sequence that StreamID.Key() would produce, without allocating a string
// or []byte. Byte indexing is load-bearing because in-memory StreamID permits
// invalid UTF-8 and distinct continuation bytes must affect placement.
func fnv32a(id StreamID) uint32 {
	h := fnv32aOffset
	for i := 0; i < len(id.OrgID); i++ {
		h = (h ^ uint32(id.OrgID[i])) * fnv32aPrime
	}
	h = (h ^ '/') * fnv32aPrime
	for i := 0; i < len(id.AssetID); i++ {
		h = (h ^ uint32(id.AssetID[i])) * fnv32aPrime
	}
	h = (h ^ '/') * fnv32aPrime
	for i := 0; i < len(id.CameraID); i++ {
		h = (h ^ uint32(id.CameraID[i])) * fnv32aPrime
	}
	h = (h ^ '/') * fnv32aPrime
	for i := 0; i < len(id.ZoneID); i++ {
		h = (h ^ uint32(id.ZoneID[i])) * fnv32aPrime
	}
	h = (h ^ '/') * fnv32aPrime
	for i := 0; i < len(id.ObjectClass); i++ {
		h = (h ^ uint32(id.ObjectClass[i])) * fnv32aPrime
	}
	h = (h ^ '/') * fnv32aPrime
	for i := 0; i < len(id.TrackID); i++ {
		h = (h ^ uint32(id.TrackID[i])) * fnv32aPrime
	}
	return h
}

// beginAdmission admits one producer-side operation unless Drain has already
// started. The high bit is observed in the value returned by Add, making the
// "increment + draining check" one atomic operation. Calls that lose the race
// roll themselves back and never enqueue work.
func (r *Runtime) beginAdmission() bool {
	state := r.admissions.Add(1)
	if state&runtimeDrainingBit == 0 {
		return true
	}
	r.endAdmission()
	return false
}

// endAdmission releases one admitted producer. The call that removes the last
// producer after Drain set runtimeDrainingBit closes admissionsDone, waking all
// shard workers for their final, now-race-free queue drain.
func (r *Runtime) endAdmission() {
	if r.admissions.Add(^uint64(0)) == runtimeDrainingBit {
		r.closeAdmissions()
	}
}

func (r *Runtime) closeAdmissions() {
	r.admissionsClose.Do(func() { close(r.admissionsDone) })
}

// Forget releases the Machine for the given StreamID. A final snapshot of the
// Machine's state is enqueued to the per-shard async snapshot worker before
// deletion; persistence is asynchronous (latest-wins coalescing per StreamID),
// so the store Save may not have completed when Forget returns. A successful
// Drain flushes all pending snapshots (a Drain that returns its context's
// error may leave snapshots unflushed). A subsequent Submit for the same
// StreamID will create a fresh Machine (restoring from the store if one is
// configured).
//
// Forget routes the request through the shard's work channel so it is
// serialised with in-flight samples — no Machine state is accessed from
// outside the shard goroutine.
//
// A detached live registration is invalidated successfully even when no
// Machine is resident. ErrNotFound means neither a resident Machine nor a live
// registration exists for the StreamID. Returns an error if Drain has already
// been called.
func (r *Runtime) Forget(streamID StreamID) error {
	if err := streamID.Validate(); err != nil {
		return err
	}
	if !r.beginAdmission() {
		return ErrRuntimeDraining
	}

	respCh := make(chan error, 1)
	work := shardWork{
		kind:       shardWorkForget,
		streamID:   streamID,
		forgetResp: respCh,
	}

	sh := r.shardFor(streamID)
	select {
	case sh.queue <- work:
	case <-r.terminalCh:
		return r.endAdmissionForTerminal(sh)
	case <-r.stopCh:
		r.endAdmission()
		return ErrRuntimeDraining
	}
	select {
	case err := <-respCh:
		r.endAdmission()
		return err
	case <-r.terminalCh:
		select {
		case err := <-respCh:
			r.endAdmission()
			return err
		default:
			return r.endAdmissionForTerminal(sh)
		}
	case <-sh.workerDone:
		select {
		case err := <-respCh:
			r.endAdmission()
			return err
		default:
			return r.endAdmissionForTerminal(sh)
		}
	}
}

// runEvictionWorker is a background goroutine that ticks on evictionInterval
// and sends a sweep work item to every shard. Runs only when machineTTL > 0.
func (r *Runtime) runEvictionWorker() {
	defer r.wg.Done()
	// Defensive: if a future caller forgets the guard at the spawn site there is
	// nothing for this worker to do. The old hazard here — a zero TTL meaning
	// "evict every stream older than now", i.e. all of them — is gone now that
	// the handler derives its own cutoffs and tests each deadline for itself.
	if r.machineTTL <= 0 && r.staleAfter <= 0 {
		return
	}
	ticker := time.NewTicker(r.evictionInterval)
	defer ticker.Stop()
	log := r.logger.With("component", "eviction-worker")

	for {
		select {
		case <-ticker.C:
			if !r.enqueueEvictionSweeps(time.Now(), log) {
				return
			}
		case <-r.stopCh:
			return
		}
	}
}

// enqueueEvictionSweeps admits one complete timer tick as producer work so a
// Drain racing the ticker cannot let a sweep land after a shard's final drain.
// now is the sweep instant; each shard derives its own cutoffs from it.
func (r *Runtime) enqueueEvictionSweeps(now time.Time, log *slog.Logger) bool {
	if !r.beginAdmission() {
		return false
	}
	defer r.endAdmission()

	log.Debug("maintenance sweep", "now", now)
	for _, sh := range r.shards {
		work := shardWork{
			kind:     shardWorkEvict,
			sweepNow: now,
		}
		// Non-blocking: if the shard queue is full, skip this sweep for that
		// shard. The next tick will catch it.
		select {
		case sh.queue <- work:
		default:
			log.Warn("shard queue full; skipping TTL sweep for shard", "shard", sh.index)
		}
	}
	return true
}

// Submit enqueues a sample for the given stream. The target shard is chosen
// deterministically so all samples for the same StreamID always land in the
// same goroutine, preserving per-stream ordering.
//
// If the shard queue is full the configured BackpressurePolicy is applied:
//   - SampleLatest (default): drains the queue and enqueues only the newest.
//   - DropNewest: silently discards the incoming sample.
//   - DropOldest: removes the oldest queued item, then enqueues.
//   - BlockProducer: blocks until capacity is available or ctx is cancelled.
//
// A nil return means the producer-side policy operation completed. It is not
// an enqueue or processing acknowledgement: DropNewest may discard the incoming
// sample and return nil, and SampleLatest/DropOldest may later evict a queued
// sample before shard dequeue. Only an actual channel handoff transfers the
// Runtime-owned work value's lifetime to the queue; restore, Machine.Update,
// sink delivery, and snapshot work happen after dequeue.
//
// Returns ctx.Err() if ctx is cancelled while blocking (BlockProducer only).
// Returns an error if Drain has already been called.
func (r *Runtime) Submit(ctx context.Context, streamID StreamID, sample Sample) error {
	if err := streamID.Validate(); err != nil {
		return err
	}
	if !r.beginAdmission() {
		return ErrRuntimeDraining
	}
	defer r.endAdmission()

	sh := r.shardFor(streamID)
	work := shardWork{streamID: streamID, sample: sample}

	// Keep this policy switch local to Submit. The compiler cannot inline the
	// shared registered helper; adding that call to the legacy path measurably
	// regresses every existing producer. inFlight is incremented BEFORE the
	// channel send so WaitForIdle cannot observe a window where the worker has
	// consumed the item but the producer has not yet incremented the counter.
	// Every failure path below rolls the increment back.
	switch r.policy {
	case BlockProducer:
		sh.inFlight.Add(1)
		select {
		case sh.queue <- work:
		case <-ctx.Done():
			sh.inFlight.Add(-1)
			r.metrics.SampleDropped(streamID, DropReasonBackpressure)
			return ctx.Err()
		case <-r.stopCh:
			sh.inFlight.Add(-1)
			return ErrRuntimeDraining
		}

	case DropNewest:
		sh.inFlight.Add(1)
		select {
		case sh.queue <- work:
		default:
			sh.inFlight.Add(-1)
			r.metrics.SampleDropped(streamID, DropReasonBackpressure)
		}

	case DropOldest:
		sh.inFlight.Add(1)
		select {
		case sh.queue <- work:
		default:
			// Queue full: drain into a local buffer, drop the oldest
			// sample entry, preserve control items, then re-enqueue.
			r.rebalanceQueue(sh, work, dropOldestSample)
		}

	default: // SampleLatest
		sh.inFlight.Add(1)
		select {
		case sh.queue <- work:
			// Fast path: queue not full.
		default:
			// Queue full: drop all queued sample entries, preserve
			// control items, then enqueue only this newest sample.
			r.rebalanceQueue(sh, work, dropAllSamples)
		}
	}

	return nil
}

// SubmitObservation enqueues an explicitly Known or Unknown observation.
// Existing Submit behavior is the exact Known path. Invalid validity values
// are rejected before admission and match ErrInvalidObservationValidity.
func (r *Runtime) SubmitObservation(ctx context.Context, streamID StreamID, observation Observation) error {
	if observation.Validity == ObservationKnown {
		return r.Submit(ctx, streamID, Sample{At: observation.At, Indicator: observation.Indicator})
	}
	if observation.Validity != ObservationUnknown {
		return ErrInvalidObservationValidity
	}
	if err := streamID.Validate(); err != nil {
		return err
	}
	if !r.beginAdmission() {
		return ErrRuntimeDraining
	}
	defer r.endAdmission()
	sh := r.shardFor(streamID)
	work := shardWork{
		streamID: streamID,
		sample:   Sample{At: observation.At},
		validity: ObservationUnknown,
	}
	return r.submitObservationWork(ctx, sh, streamID, work)
}

func (r *Runtime) submitObservationWork(ctx context.Context, sh *shard, id StreamID, work shardWork) error {
	switch r.policy {
	case BlockProducer:
		sh.inFlight.Add(1)
		select {
		case sh.queue <- work:
		case <-ctx.Done():
			sh.inFlight.Add(-1)
			r.metrics.SampleDropped(id, DropReasonBackpressure)
			return ctx.Err()
		case <-r.stopCh:
			sh.inFlight.Add(-1)
			return ErrRuntimeDraining
		}
	case DropNewest:
		sh.inFlight.Add(1)
		select {
		case sh.queue <- work:
		default:
			sh.inFlight.Add(-1)
			r.metrics.SampleDropped(id, DropReasonBackpressure)
		}
	case DropOldest:
		sh.inFlight.Add(1)
		select {
		case sh.queue <- work:
		default:
			r.rebalanceQueue(sh, work, dropOldestSample)
		}
	default:
		sh.inFlight.Add(1)
		select {
		case sh.queue <- work:
		default:
			r.rebalanceQueue(sh, work, dropAllSamples)
		}
	}
	return nil
}

// rebalanceMode selects the sample-dropping behaviour of rebalanceQueue.
type rebalanceMode int

const (
	// dropOldestSample drops a single sample (the first one popped) and
	// re-enqueues every other sample plus all control items. Used by
	// the DropOldest backpressure policy.
	dropOldestSample rebalanceMode = iota
	// dropAllSamples drops every sample currently in the queue and
	// re-enqueues only the control items. Used by SampleLatest, where
	// the incoming work item is the only sample that should remain.
	dropAllSamples
	rebalanceBufferRetain = 2
)

func (sh *shard) getRebalanceBuffer(need int) *rebalanceBuffer {
	sh.rebalancePoolMu.Lock()
	b := sh.rebalanceFree
	if b != nil {
		sh.rebalanceFree = b.next
		b.next = nil
		sh.rebalanceIdle--
	}
	sh.rebalancePoolMu.Unlock()
	if b == nil {
		b = &rebalanceBuffer{}
	}
	if cap(b.items) < need {
		b.items = make([]shardWork, 0, need)
	} else {
		b.items = b.items[:0]
	}
	return b
}

func (sh *shard) releaseRebalanceBuffer(b *rebalanceBuffer) {
	clear(b.items[:cap(b.items)])
	b.items = b.items[:0]
	sh.rebalancePoolMu.Lock()
	if sh.rebalanceIdle < rebalanceBufferRetain {
		b.next = sh.rebalanceFree
		sh.rebalanceFree = b
		sh.rebalanceIdle++
	}
	sh.rebalancePoolMu.Unlock()
	// A buffer above the small retention bound is already pointer-clean and
	// becomes collectible when this function returns.
}

// rebalanceQueue is the bounded "queue full" recovery path for
// DropOldest and SampleLatest. It pops every item out of the queue into
// a local slice (bounded by channel capacity — no spin, no data race),
// classifies sample-vs-control, and re-enqueues the appropriate
// subset plus the new work item. Controls are preserved in FIFO order. If a
// lock-free producer steals enough slots that an admitted control cannot be
// restored, the Runtime becomes terminal and explicitly wakes its waiter.
//
// Batch groups (shardWorkBatch and private shardWorkRegisteredBatch) are
// droppable sample content: dropAllSamples drops queued batches wholesale
// alongside queued singles;
// dropOldestSample treats the oldest queue ENTRY as the drop unit — if that
// entry is a batch, the whole group is dropped (queue slots, not samples,
// are the backpressure granularity; see Runtime.SubmitBatch godoc).
//
// inFlight is decremented exactly once per dropped sample (batch drops
// decrement by group size); the new work item's Submit-time reservation is
// rolled back if a concurrent producer wins the post-rebalance queue slot.
//
// Concurrent rebalances are serialized, but ordinary lock-free producers can
// still land in a slot freed mid-rebalance. Every item that then cannot be
// restored is detached under rebalanceMu and settled after unlock; the return
// value reports the incoming work's exact queue-admission fate. Per-stream
// ordering remains defined only for producer calls whose enqueues are ordered.
func (r *Runtime) rebalanceQueue(sh *shard, newWork shardWork, mode rebalanceMode) bool {
	// Scratch is lazy (no constructor cost), retained independently from GC,
	// pointer-cleared on release, and bounded even under callback reentry.
	pooled := sh.getRebalanceBuffer(cap(sh.queue))
	defer sh.releaseRebalanceBuffer(pooled)
	return r.rebalanceQueueWithBuffer(sh, newWork, mode, pooled.items)
}

func (r *Runtime) rebalanceQueueWithBuffer(sh *shard, newWork shardWork, mode rebalanceMode, buf []shardWork) bool {
	return r.runRebalanceLedger(sh, newWork, mode, buf, true)
}

// rebalanceDrainedQueue is the white-box entry point for a queue snapshot a
// caller already owns. Production uses rebalanceQueue above. It deliberately
// shares the same post-unlock settlement path so slot-steal/control tests
// exercise the real accounting and callback boundaries.
func (r *Runtime) rebalanceDrainedQueue(sh *shard, newWork shardWork, mode rebalanceMode, buf []shardWork) bool {
	return r.runRebalanceLedger(sh, newWork, mode, buf, false)
}

type rebalanceTestStage uint8

const (
	rebalanceTestAfterDrain rebalanceTestStage = iota
	rebalanceTestClassify
	rebalanceTestBeforeIncoming
)

type rebalanceLedger struct {
	buf              []shardWork
	incoming         shardWork
	current          shardWork
	next             int
	detachedN        int
	hasCurrent       bool
	incomingDecided  bool
	incomingAccepted bool
}

// runRebalanceLedger installs its recovery boundary immediately after taking
// rebalanceMu. On an internal panic, every item still owned outside the queue
// is restored when possible or detached, the mutex is released, exact
// terminal admission is published, exact settlement runs, and only then is
// the panic propagated. The originating producer still owns its admission, so
// terminal shard salvage cannot finish ahead of this settlement.
func (r *Runtime) runRebalanceLedger(sh *shard, newWork shardWork, mode rebalanceMode, buf []shardWork, drain bool) (accepted bool) {
	return r.runRebalanceLedgerObserved(sh, newWork, mode, buf, drain, nil)
}

func (r *Runtime) runRebalanceLedgerObserved(
	sh *shard,
	newWork shardWork,
	mode rebalanceMode,
	buf []shardWork,
	drain bool,
	decision *registeredBatchRebalanceDecision,
) (accepted bool) {
	ledger := rebalanceLedger{buf: buf, incoming: newWork}
	var panicValue any

	sh.rebalanceMu.Lock()
	func() {
		defer func() {
			if rv := recover(); rv != nil {
				panicValue = rv
				r.unwindRebalanceLocked(sh, &ledger)
			}
		}()
		if drain {
			for i := 0; i < cap(sh.queue); i++ {
				select {
				case w, ok := <-sh.queue:
					if !ok {
						panic("dwellfsm: shard queue closed during rebalance")
					}
					ledger.buf = append(ledger.buf, w)
				default:
					i = cap(sh.queue)
				}
			}
		}
		r.callRebalanceTestHook(rebalanceTestAfterDrain)
		r.rebalanceDrainedQueueLocked(sh, &ledger, mode)
	}()
	sh.rebalanceMu.Unlock()
	if decision != nil {
		decision.accepted = ledger.incomingAccepted
		decision.decided = true
	}

	if panicValue != nil {
		r.markRuntimeTerminal(fmt.Errorf("%w: shard %d queue reconstruction panic: %s", ErrRuntimeWorkerTerminal, sh.index, safePanicMessage(panicValue)))
	}
	r.markRebalanceTerminalBeforeSettlement(sh, ledger.buf[:ledger.detachedN], newWork, ledger.incomingAccepted)
	r.settleRebalanceOutcome(sh, ledger.buf[:ledger.detachedN], newWork, ledger.incomingAccepted)
	if panicValue != nil {
		panic(panicValue)
	}
	return ledger.incomingAccepted
}

func (r *Runtime) callRebalanceTestHook(stage rebalanceTestStage) {
	if r.rebalanceTestHook != nil {
		r.rebalanceTestHook(stage)
	}
}

// rebalanceDrainedQueueLocked performs only queue ownership decisions. It
// invokes no user code and does no buffer cleanup. Detached entries are
// compacted into the consumed prefix without an auxiliary allocation;
// retained work preserves FIFO order.
func (r *Runtime) rebalanceDrainedQueueLocked(sh *shard, ledger *rebalanceLedger, mode rebalanceMode) {
	droppedOne := false
	for ledger.next < len(ledger.buf) {
		ledger.current = ledger.buf[ledger.next]
		ledger.hasCurrent = true
		ledger.next++
		r.callRebalanceTestHook(rebalanceTestClassify)

		w := ledger.current
		drop := false
		if rebalanceDroppable(w.kind) {
			switch mode {
			case dropOldestSample:
				if !droppedOne {
					drop = true
					droppedOne = true
				}
			case dropAllSamples:
				drop = true
			}
		}
		if !drop {
			select {
			case sh.queue <- w:
				ledger.hasCurrent = false
				continue
			default:
				// A lock-free producer may have taken a freed slot. The
				// entry is now explicitly detached and settled after unlock.
			}
		}
		ledger.detachCurrent()
	}

	r.callRebalanceTestHook(rebalanceTestBeforeIncoming)
	select {
	case sh.queue <- ledger.incoming:
		ledger.incomingAccepted = true
	default:
		ledger.incomingAccepted = false
	}
	ledger.incomingDecided = true
}

func (ledger *rebalanceLedger) detachCurrent() {
	ledger.buf[ledger.detachedN] = ledger.current
	ledger.detachedN++
	ledger.hasCurrent = false
}

func (r *Runtime) unwindRebalanceLocked(sh *shard, ledger *rebalanceLedger) {
	if ledger.hasCurrent {
		if !tryRebalanceRestore(sh.queue, ledger.current) {
			ledger.detachCurrent()
		} else {
			ledger.hasCurrent = false
		}
	}
	for ledger.next < len(ledger.buf) {
		w := ledger.buf[ledger.next]
		ledger.next++
		if !tryRebalanceRestore(sh.queue, w) {
			ledger.current = w
			ledger.hasCurrent = true
			ledger.detachCurrent()
		}
	}
	if !ledger.incomingDecided {
		ledger.incomingAccepted = tryRebalanceRestore(sh.queue, ledger.incoming)
		ledger.incomingDecided = true
	}
}

func tryRebalanceRestore(queue chan shardWork, work shardWork) (sent bool) {
	defer func() {
		if recover() != nil {
			sent = false
		}
	}()
	select {
	case queue <- work:
		return true
	default:
		return false
	}
}

func rebalanceDroppable(kind shardWorkKind) bool {
	return kind == shardWorkSample || kind == shardWorkHandleSample || kind == shardWorkBatch || kind == shardWorkRegisteredBatch
}

// markRebalanceTerminalBeforeSettlement publishes a known terminal outcome
// before any detached sample can invoke user metrics or logging. The scan is
// deliberately callback-free: a refused admitted control is already fatal,
// regardless of where it appears in the FIFO settlement order.
func (r *Runtime) markRebalanceTerminalBeforeSettlement(sh *shard, detached []shardWork, incoming shardWork, incomingAccepted bool) {
	for i := range detached {
		if cause := rebalanceTerminalCause(sh.index, detached[i]); cause != nil {
			r.markRuntimeTerminal(cause)
			return
		}
	}
	if !incomingAccepted {
		if cause := rebalanceTerminalCause(sh.index, incoming); cause != nil {
			r.markRuntimeTerminal(cause)
		}
	}
}

func rebalanceTerminalCause(shardIndex int, work shardWork) error {
	switch work.kind {
	case shardWorkSample, shardWorkHandleSample, shardWorkBatch, shardWorkRegisteredBatch, shardWorkEvict:
		return nil
	case shardWorkForget, shardWorkForgetHandle:
		return fmt.Errorf("%w: shard %d refused admitted Forget control during rebalance", ErrRuntimeWorkerTerminal, shardIndex)
	case shardWorkReleaseRegistrations:
		return fmt.Errorf("%w: shard %d refused admitted registration release during rebalance", ErrRuntimeWorkerTerminal, shardIndex)
	case shardWorkStatus:
		return fmt.Errorf("%w: shard %d refused admitted status control during rebalance", ErrRuntimeWorkerTerminal, shardIndex)
	default:
		return fmt.Errorf("%w: shard %d cannot settle work kind %d during rebalance", ErrRuntimeWorkerTerminal, shardIndex, work.kind)
	}
}

// settleRebalanceOutcome runs after rebalanceMu is unlocked. Each detached
// entry is settled independently so a panicking MetricsCollector or
// slog.Handler cannot prevent later cleanup or strand an admission/control.
func (r *Runtime) settleRebalanceOutcome(sh *shard, detached []shardWork, incoming shardWork, incomingAccepted bool) {
	for i := range detached {
		r.settleRebalancedWork(sh, detached[i])
	}
	if !incomingAccepted {
		r.settleRebalancedWork(sh, incoming)
	}
}

func (r *Runtime) settleRebalancedWork(sh *shard, work shardWork) shardWorkBranch {
	switch work.kind {
	case shardWorkSample:
		r.safeBackpressureDropMetric(work.streamID)
		sh.inFlight.Add(-1)
		return shardWorkBranchSample
	case shardWorkHandleSample:
		reg := work.registrationPayload()
		if reg != nil {
			r.safeBackpressureDropMetric(reg.id)
		} else {
			safeLogError(r.logger, "nil registered sample detached during rebalance", "shard", sh.index)
		}
		sh.inFlight.Add(-1)
		return shardWorkBranchHandleSample
	case shardWorkBatch:
		batch := work.batchPayload()
		n := int64(0)
		if batch != nil {
			n = int64(len(batch.items))
			for i := range batch.items {
				r.safeBackpressureDropMetric(batch.items[i].ID)
			}
			sh.releaseBatch(batch)
		}
		sh.inFlight.Add(-n)
		return shardWorkBranchBatch
	case shardWorkRegisteredBatch:
		r.settleRebalancedRegisteredBatch(sh, work.registeredBatchPayload())
		return shardWorkBranchRegisteredBatch
	case shardWorkForget, shardWorkForgetHandle:
		cause := rebalanceTerminalCause(sh.index, work)
		r.markRuntimeTerminal(cause)
		if work.forgetResp != nil {
			select {
			case work.forgetResp <- cause:
			default:
			}
		}
		safeLogError(r.logger, "queue refused control during rebalance", "shard", sh.index, "kind", work.kind)
		if work.kind == shardWorkForget {
			return shardWorkBranchForget
		}
		return shardWorkBranchForgetHandle
	case shardWorkReleaseRegistrations:
		cause := rebalanceTerminalCause(sh.index, work)
		r.markRuntimeTerminal(cause)
		if group := work.releaseGroupPayload(); group != nil {
			group.complete()
		}
		safeLogError(r.logger, "queue refused registration release during rebalance", "shard", sh.index)
		return shardWorkBranchReleaseRegistrations
	case shardWorkStatus:
		cause := rebalanceTerminalCause(sh.index, work)
		r.markRuntimeTerminal(cause)
		if request := (*runtimeStatusRequest)(work.payload); request != nil {
			select {
			case request.response <- runtimeStatusResult{err: cause}:
			default:
			}
		}
		return shardWorkBranchStatus
	case shardWorkEvict:
		safeLogError(r.logger, "queue skipped TTL eviction sweep during rebalance", "shard", sh.index)
		return shardWorkBranchEvict
	default:
		cause := rebalanceTerminalCause(sh.index, work)
		r.markRuntimeTerminal(cause)
		safeLogError(r.logger, "queue refused unknown item during rebalance", "shard", sh.index, "kind", work.kind)
		return shardWorkBranchUnknown
	}
}

// safeBackpressureDropMetric contains user callback and logger panics after a
// queue ownership decision. It is used by saturated reconstruction and by the
// registered-batch direct-drop path so callback behavior does not depend on
// whether the queue happened to cross the saturation boundary.
func (r *Runtime) safeBackpressureDropMetric(id StreamID) {
	if r.metrics == nil {
		return
	}
	panicked := false
	func() {
		defer func() {
			if recover() != nil {
				panicked = true
			}
		}()
		r.metrics.SampleDropped(id, DropReasonBackpressure)
	}()
	if panicked {
		safeLogError(r.logger, "MetricsCollector.SampleDropped panicked during backpressure settlement", "stream", id)
	}
}

// runShard is the per-shard event loop. Unexpected outer failure makes the
// whole Runtime terminal, rejects/wakes producers, waits for the admission
// barrier, and salvages the dead shard's bounded queue without user callbacks.
func (r *Runtime) runShard(idx int, sh *shard) {
	r.runShardWorker(idx, sh)
}

func (r *Runtime) runtimeTerminalRequested() bool {
	return r.terminalRequested.Load()
}

func (r *Runtime) salvageTerminalUntilAdmissionsDone(sh *shard) {
	for {
		select {
		case work, ok := <-sh.queue:
			if !ok {
				<-r.admissionsDone
				sh.signalIfIdle()
				return
			}
			r.salvageTerminalWork(sh, work)
		case <-r.admissionsDone:
			r.salvageTerminalQueue(sh)
			return
		}
	}
}

func (r *Runtime) salvageTerminalQueue(sh *shard) {
	for {
		select {
		case work, ok := <-sh.queue:
			if !ok {
				sh.signalIfIdle()
				return
			}
			r.salvageTerminalWork(sh, work)
		default:
			sh.signalIfIdle()
			return
		}
	}
}

func (r *Runtime) salvageTerminalWork(sh *shard, work shardWork) {
	switch work.kind {
	case shardWorkSample, shardWorkHandleSample:
		sh.inFlight.Add(-1)
		r.recordTerminalSampleDiscard()
	case shardWorkBatch:
		batch := work.batchPayload()
		if batch == nil {
			return
		}
		n := int64(len(batch.items))
		for range batch.items {
			r.recordTerminalSampleDiscard()
		}
		sh.releaseBatch(batch)
		sh.inFlight.Add(-n)
	case shardWorkRegisteredBatch:
		r.salvageTerminalRegisteredBatch(sh, work.registeredBatchPayload())
	case shardWorkForget, shardWorkForgetHandle:
		if work.forgetResp != nil {
			select {
			case work.forgetResp <- r.workerTerminalErrorNow(sh):
			default:
			}
		}
	case shardWorkReleaseRegistrations:
		if group := work.releaseGroupPayload(); group != nil {
			group.complete() // all default-unsettled => conservative retention
		}
	case shardWorkStatus:
		if request := (*runtimeStatusRequest)(work.payload); request != nil {
			select {
			case request.response <- runtimeStatusResult{err: r.workerTerminalErrorNow(sh)}:
			default:
			}
		}
	case shardWorkEvict:
		// A terminal Runtime never retries maintenance. TTL sweeps own no
		// sample reservation and invoke no callback during salvage.
	default:
		r.markRuntimeTerminal(fmt.Errorf("%w: shard %d cannot salvage work kind %d", ErrRuntimeWorkerTerminal, sh.index, work.kind))
	}
}

func (r *Runtime) recordTerminalSampleDiscard() {
	saturatingIncrement(&r.terminalDiscardedSamples)
}

// TerminalDiscardedSampleCount reports samples discarded by Runtime-wide
// terminal salvage before they reached a Machine.
func (r *Runtime) TerminalDiscardedSampleCount() uint64 {
	return r.terminalDiscardedSamples.Load()
}

func (r *Runtime) closeStop() { r.stopOnce.Do(func() { close(r.stopCh) }) }

func (r *Runtime) markRuntimeTerminal(cause error) {
	_ = r.markRuntimeTerminalWithBatchGate(cause, false)
}

func (r *Runtime) workerTerminalError(sh *shard) error {
	r.waitForTerminalSettlement()
	return r.workerTerminalErrorNow(sh)
}

// endAdmissionForTerminal breaks the terminal worker/admission cycle before
// waiting for bounded salvage. Callers must own exactly one admission and no
// RegistrationSet mutex when they call it.
func (r *Runtime) endAdmissionForTerminal(sh *shard) error {
	err := r.workerTerminalErrorNow(sh)
	r.endAdmission()
	r.waitForTerminalSettlement()
	return err
}

func (r *Runtime) waitForTerminalSettlement() {
	if r.terminalSettledCh != nil && r.runtimeTerminalRequested() {
		<-r.terminalSettledCh
	}
}

func (r *Runtime) workerTerminalErrorNow(sh *shard) error {
	if cause := sh.workerCause.Load(); cause != nil {
		return errors.Join(ErrRuntimeWorkerTerminal, cause.err)
	}
	r.terminalMu.Lock()
	err := r.terminalErr
	r.terminalMu.Unlock()
	if err != nil {
		return errors.Join(ErrRuntimeWorkerTerminal, err)
	}
	return ErrRuntimeWorkerTerminal
}

// runSnapshotWorker is the per-shard async snapshot worker. It blocks on the
// shard's condition variable until snapPending is non-empty, drains all
// pending snapshots, and calls store.Save on each. On Drain, after the shard
// worker has flushed final snapshots and called closeSnapshots, this worker
// drains any remaining pending entries and exits.
//
// Coalesce-by-StreamID guarantee: each StreamID has at most one pending
// snapshot at any moment (latest wins). The worker swaps the pending map
// out under the lock, so any enqueues that arrive while the worker is
// calling store.Save land in a fresh map and are picked up on the next
// iteration.
func (r *Runtime) runSnapshotWorker(sh *shard) {
	defer r.wg.Done()
	log := r.logger
	var activeBatch map[StreamID]pendingSnapshot
	defer recoverPanic(sh.name+"-snap-outer", log, func(rv any) {
		r.terminateSnapshotWorker(sh, activeBatch, rv)
	})
	// Register terminal-state recovery before calling Logger.With: a hostile
	// Handler.WithAttrs must not bypass snapshot-worker bookkeeping.
	log = r.logger.With("component", "snapshot-worker", "shard", sh.index)

	for {
		sh.snapMu.Lock()
		for len(sh.snapPending) == 0 && !sh.snapClosed {
			sh.snapCond.Wait()
		}
		if len(sh.snapPending) == 0 && sh.snapClosed {
			sh.snapMu.Unlock()
			return
		}
		// Swap the pending map for a fresh empty one so enqueues during
		// the Save loop below do not race with our iteration. Mark busy
		// for WaitForIdle so it does not falsely report idle between the
		// swap-out and the end of the Save loop.
		activeBatch = sh.snapPending
		sh.snapPending = make(map[StreamID]pendingSnapshot, len(activeBatch))
		sh.snapBusy = true
		sh.snapMu.Unlock()

		r.processSnapshotBatch(sh, activeBatch, log)
		activeBatch = nil

		sh.snapMu.Lock()
		sh.snapBusy = false
		// Broadcast idleCond so a WaitForIdle waiter re-checks after the
		// snapshot busy → idle transition. This is the transition that makes
		// the shard idle once the sample path has already drained.
		sh.idleCond.Broadcast()
		sh.snapMu.Unlock()
	}
}

// terminateSnapshotWorker transitions a shard's persistence side to a terminal
// state after an unexpected outer-loop panic. activeBatch contains only work
// not yet completed by processSnapshotBatch; snapPending contains work queued
// after that batch was swapped out. Both sets are recorded as failed before
// they are discarded. Later enqueues observe snapTerminal and fail closed.
func (r *Runtime) terminateSnapshotWorker(sh *shard, activeBatch map[StreamID]pendingSnapshot, rv any) {
	sh.snapMu.Lock()
	sh.snapTerminal = true
	sh.snapTerminalQuiescent = false
	sh.snapBusy = false
	pending := sh.snapPending
	sh.snapPending = nil
	sh.snapMu.Unlock()

	abandoned := len(activeBatch) + len(pending)
	terminalErr := fmt.Errorf("panic in outer loop: %s; abandoned %d snapshot attempt(s)", safePanicMessage(rv), abandoned)
	r.recordSnapshotTerminalFailure(sh.index, snapshotSaveWorker, terminalErr)
	for id, snap := range activeBatch {
		r.recordSnapshotFailure(id, snap.epoch, fmt.Errorf("%w on shard %d after worker panic", errSnapshotWorkerUnavailable, sh.index))
	}
	for id, snap := range pending {
		r.recordSnapshotFailure(id, snap.epoch, fmt.Errorf("%w on shard %d after worker panic", errSnapshotWorkerUnavailable, sh.index))
	}

	sh.snapMu.Lock()
	sh.snapTerminalQuiescent = true
	sh.idleCond.Broadcast()
	sh.snapMu.Unlock()
}

// processSnapshotBatch persists each snapshot in batch via r.store.Save,
// recovering from panics on a per-save basis so a single misbehaving Save
// does not kill the snapshot worker or leave snapBusy wedged. The newest
// unresolved failure per stream is retained for a later success to clear or
// for Drain to return.
func (r *Runtime) processSnapshotBatch(_ *shard, batch map[StreamID]pendingSnapshot, log *slog.Logger) {
	for id, pending := range batch {
		if err := r.safeStoreSave(id, pending.snapshot); err != nil {
			r.recordSnapshotFailure(id, pending.epoch, err)
			delete(batch, id)
			log.Warn("store.Save failed; snapshot remains unresolved", "stream", id, "err", err)
			continue
		}
		r.clearSnapshotFailure(id, pending.epoch)
		delete(batch, id)
	}
}

// safeStoreSave converts a store panic into an ordinary persistence error so
// the snapshot worker continues and Drain can report the unresolved failure.
func (r *Runtime) safeStoreSave(id StreamID, snap StreamSnapshot) (err error) {
	defer func() {
		if rv := recover(); rv != nil {
			err = fmt.Errorf("store.Save panic for %s: %s", id, safePanicMessage(rv))
		}
	}()
	return r.store.Save(context.Background(), snap)
}

// handleWork processes one shardWork item with panic recovery.
// Panics in user code (sink, smoother) are logged; the worker continues.
func (r *Runtime) handleWork(sh *shard, work shardWork, log *slog.Logger) shardWorkBranch {
	switch work.kind {
	case shardWorkReleaseRegistrations:
		r.handleReleaseRegistrations(work.releaseGroupPayload())
		return shardWorkBranchReleaseRegistrations

	case shardWorkStatus:
		r.handleStatus(sh, (*runtimeStatusRequest)(work.payload))
		return shardWorkBranchStatus

	case shardWorkForget:
		// handleForget owns a deferred recovery + response so the caller is
		// released even when custom snapshot code panics.
		r.handleForget(sh, work.streamID, work.forgetResp, log)
		return shardWorkBranchForget

	case shardWorkForgetHandle:
		r.handleForgetRegistration(sh, work.registrationPayload(), work.forgetResp, log)
		return shardWorkBranchForgetHandle

	case shardWorkEvict:
		// Maintenance sweep: no caller is waiting; recover panics so the worker
		// survives.
		defer recoverPanic(sh.name, log, func(rv any) {
			safeLogError(log, "panic during maintenance sweep", "panic", safePanicMessage(rv))
		})
		r.handleEvictSweep(sh, work.sweepNow, log)
		return shardWorkBranchEvict

	case shardWorkBatch:
		// SubmitBatch group: per-sample processing + bookkeeping live in
		// runtime_batch.go. Panic recovery is per sample inside handleSample,
		// so one poisoned sample does not take down the rest of the group.
		r.handleBatch(sh, work.batchPayload(), log)
		return shardWorkBranchBatch

	case shardWorkRegisteredBatch:
		r.handleRegisteredBatch(sh, work.registeredBatchPayload(), log)
		return shardWorkBranchRegisteredBatch

	case shardWorkHandleSample:
		defer sh.inFlight.Add(-1)
		reg := work.registrationPayload()
		if reg != nil && reg.machineState != nil {
			r.handleAttachedRegisteredSample(sh, reg, work.sample, work.validity, log)
		} else {
			r.handleDetachedRegisteredSample(sh, reg, work.sample, work.validity, log)
		}
		return shardWorkBranchHandleSample
	case shardWorkSample:
		// Decrement inFlight after the sample is fully handled (sink emitted,
		// snapshot enqueued). handleSample's deferred recoverPanic runs before
		// this decrement fires, so WaitForIdle never wedges on a panic.
		defer sh.inFlight.Add(-1)
		r.handleSample(sh, work.streamID, work.sample, work.validity, log)
		return shardWorkBranchSample
	default:
		r.markRuntimeTerminal(fmt.Errorf("%w: shard %d cannot dispatch work kind %d", ErrRuntimeWorkerTerminal, sh.index, work.kind))
		return shardWorkBranchUnknown
	}
}

// handleSample runs the per-sample pipeline for one (StreamID, Sample) pair
// on the shard goroutine: config load, getOrCreate, hot-reload check,
// Machine.Update (which synchronously drives the sink), and inline idle
// eviction. Panics in user code (sink, smoother, adapter) are recovered here
// so the shard worker — and, for batches, the remaining samples in the group
// — continue. Shared by the shardWorkSample and shardWorkBatch paths; the
// caller owns the inFlight decrement.
func (r *Runtime) handleSample(sh *shard, id StreamID, sample Sample, validity ObservationValidity, log *slog.Logger) {
	defer recoverPanic(
		sh.name,
		log,
		func(rv any) {
			safeLogError(
				log,
				"panic in shard worker; stream continues",
				"stream", id,
				"panic", safePanicMessage(rv),
			)
		},
	)

	// Single cfg.Load() per sample. The loaded *RuntimeConfig is threaded
	// through getOrCreate / refreshMachineConfig and stashed on streamState
	// so the synchronous sink closure (makeStreamSink) reuses it instead of
	// loading again per emitted event.
	rc := r.cfg.Load()

	ss, wasResident := sh.streams[id]
	// A non-finite first touch cannot be handed to a Machine without creating
	// resident state for a sample the Machine is required to reject. Existing
	// Machines still receive it so their per-stream drop counters remain the
	// authoritative diagnostic surface.
	if !wasResident {
		if validity == ObservationKnown && !finite(sample.Indicator) {
			return
		}
		var err error
		ss, err = r.getOrCreate(sh, id, rc, log)
		if err != nil {
			if errors.Is(err, errResidentLimit) {
				// The sample was admitted to the queue and is only now being
				// refused, so the producer's Submit already returned nil. The
				// drop hook is the only signal the caller gets; see
				// WithMaxResidentMachinesPerShard.
				safeMetricSampleDropped(r.metrics, id, DropReasonResidentLimit)
				return
			}
			if restoreSettled(err) {
				// Restore rejection/quarantine is fully accounted inside the
				// reject path (frozen steps 2 and 4): the triggering sample is
				// consumed and discarded, and dynamic ingress increments no
				// registered-route creation counter.
				return
			}
			log.Error("failed to get or create stream state",
				"stream", id, "err", err)
			return
		}
	}

	// Keep this body on the legacy path rather than routing it through a
	// shared helper. It is too large for the compiler to inline, and the extra
	// call measurably regresses every existing Submit/SubmitBatch workload.
	r.refreshMachineConfig(ss, id, rc)
	ss.currentRC = rc
	r.metrics.SampleReceived(id)
	beforeEvidence := ss.machine.evidenceStatus
	seqBefore := ss.seq
	if !ss.machine.observe(Observation{At: sample.At, Indicator: sample.Indicator, Validity: validity}) {
		if !wasResident {
			// The only reachable new-state rejection is an out-of-order sample
			// against restored state. Persist its drop counter, then release the
			// residency the rejected first touch must not retain.
			if err := r.evictStream(sh, id, ss, log, false); err != nil {
				log.Warn("rejected first-touch eviction snapshot failed", "stream", id, "err", err)
			}
		}
		return
	}
	r.persistEvidenceEdge(sh, ss, beforeEvidence, seqBefore, log)
	var idleSince time.Time
	if r.trackActivity {
		idleSince = ss.lastActive
		ss.lastActive = time.Now()
	}
	r.refreshFreshness(id, ss, log)
	if r.idleTTL > 0 && !idleSince.IsZero() && ss.lastActive.Sub(idleSince) > r.idleTTL {
		if err := r.evictStream(sh, id, ss, log, false); err != nil {
			log.Warn("idle eviction snapshot failed", "stream", id, "err", err)
		}
	}
}

// handleAttachedRegisteredSample is the direct registered steady path. The
// active-slot check is a safety boundary: producer validation can race an
// explicit release and enqueue stale work afterward.
func (r *Runtime) handleAttachedRegisteredSample(sh *shard, reg *streamRegistration, sample Sample, validity ObservationValidity, log *slog.Logger) bool {
	defer recoverPanic(
		sh.name,
		log,
		func(rv any) {
			safeLogError(
				log,
				"panic in registered shard worker; stream continues",
				"stream", reg.id,
				"panic", safePanicMessage(rv),
			)
		},
	)
	if reg.slot.active.Load() != reg {
		r.staleHandleSamples.Add(1)
		return false
	}
	ss := reg.machineState
	rc := r.cfg.Load()
	// Keep the registered path in one worker call boundary.
	if rc.Rev != ss.lastConfigRev {
		r.refreshMachineConfig(ss, reg.id, rc)
	}
	if ss.currentRC != rc {
		ss.currentRC = rc
	}
	r.metrics.SampleReceived(reg.id)
	beforeEvidence := ss.machine.evidenceStatus
	seqBefore := ss.seq
	if !ss.machine.observe(Observation{At: sample.At, Indicator: sample.Indicator, Validity: validity}) {
		return false
	}
	r.persistEvidenceEdge(sh, ss, beforeEvidence, seqBefore, log)
	var idleSince time.Time
	if r.trackActivity {
		idleSince = ss.lastActive
		ss.lastActive = time.Now()
	}
	r.refreshFreshness(reg.id, ss, log)
	if r.idleTTL > 0 && !idleSince.IsZero() && ss.lastActive.Sub(idleSince) > r.idleTTL {
		if err := r.evictStream(sh, reg.id, ss, log, false); err != nil {
			log.Warn("idle eviction snapshot failed", "stream", reg.id, "err", err)
		}
	}
	return true
}

// handleDetachedRegisteredSample owns the cold first-sample attach. Splitting
// it from the attached path keeps factory/restore/error branches and their
// larger stack frame out of every steady registered sample.
func (r *Runtime) handleDetachedRegisteredSample(sh *shard, reg *streamRegistration, sample Sample, validity ObservationValidity, log *slog.Logger) {
	var id StreamID
	if reg != nil {
		id = reg.id
	}
	defer recoverPanic(
		sh.name,
		log,
		func(rv any) {
			safeLogError(
				log,
				"panic while attaching registered stream; stream continues",
				"stream", id,
				"panic", safePanicMessage(rv),
			)
		},
	)
	if reg == nil || reg.slot == nil || reg.slot.active.Load() != reg {
		r.staleHandleSamples.Add(1)
		return
	}
	if reg.machineState == nil && validity == ObservationKnown && !finite(sample.Indicator) {
		return
	}
	wasDetached := reg.machineState == nil
	if reg.machineState == nil && r.attachRegisteredState(sh, reg, log) == nil {
		return
	}
	if !r.handleAttachedRegisteredSample(sh, reg, sample, validity, log) && wasDetached && reg.machineState != nil {
		// An out-of-order first touch can only be known after restoring the
		// Machine. Keep the identity route, but return that newly attached
		// state to detached residency immediately.
		if err := r.evictStream(sh, reg.id, reg.machineState, log, false); err != nil {
			log.Warn("rejected registered first-touch eviction snapshot failed", "stream", reg.id, "err", err)
		}
	}
}

func (r *Runtime) persistEvidenceEdge(sh *shard, ss *streamState, before EvidenceStatus, seqBefore uint64, log *slog.Logger) {
	after := ss.machine.evidenceStatus
	if before == after || (before != EvidenceUnknown && after != EvidenceUnknown) || ss.seq != seqBefore {
		return
	}
	pending, err := r.buildSnapshot(sh, ss)
	if err != nil {
		if pending.epoch != 0 {
			r.recordSnapshotFailure(ss.id, pending.epoch, err)
		}
		safeLogWarn(log, "snapshot build failed; evidence transition remains unpersisted", "stream", ss.id, "err", err)
		return
	}
	if err := r.enqueueSnapshot(sh, pending); err != nil {
		safeLogWarn(log, "snapshot enqueue rejected; evidence transition remains unpersisted", "stream", ss.id, "err", err)
		return
	}
	r.metrics.SnapshotEnqueued(ss.id)
}

// attachRegisteredState keeps cold restore/factory/error handling out of the
// instruction footprint of the attached SubmitHandle worker path.
func (r *Runtime) attachRegisteredState(sh *shard, reg *streamRegistration, log *slog.Logger) *streamState {
	rc := r.cfg.Load()
	ss, err := r.getOrCreateRegistered(sh, reg, rc, log)
	if err != nil {
		if errors.Is(err, errResidentLimit) {
			// No factory ran and no store was touched, so this is not an
			// attachment failure: like quarantine it must not increment
			// StateCreationErrorCount. The route stays live and detached,
			// and a later sample attaches once the shard has headroom.
			safeMetricSampleDropped(r.metrics, reg.id, DropReasonResidentLimit)
			return nil
		}
		if errors.Is(err, errRestoreQuarantined) {
			// Frozen step 2: a pre-deadline registered sample is discarded
			// as QuarantinedSamples only. It is not an attachment attempt
			// and must not increment StateCreationErrorCount; the route
			// stays live and detached.
			return nil
		}
		saturatingIncrement(&r.stateCreationErrors)
		if errors.Is(err, errRestoreRejected) {
			// Frozen step 4, restore-failed: FailedAttempts/RejectedSamples
			// and the quarantine deadline were recorded inside the reject
			// path; the registered eligible attempt additionally counts
			// exactly one StateCreationErrorCount (above). The route stays
			// live and detached until a later eligible success attaches it.
			return nil
		}
		safeLogError(log, "failed to attach registered stream state", "stream", reg.id, "err", err)
		return nil
	}
	// Forget/release cannot interleave on this shard while this work item is
	// running, but keep the generation proof adjacent to attachment so a
	// future control-path refactor cannot publish state to a stale route.
	if reg.slot.active.Load() != reg {
		r.staleHandleSamples.Add(1)
		return nil
	}
	if reg.machineState == nil {
		if !r.noteRegistrationRouteAttached() {
			_ = r.poisonRegistration(fmt.Errorf("%w: registered attachment residency disagrees", ErrRegistrationInvariant))
			return nil
		}
		reg.machineState = ss
		return ss
	}
	if reg.machineState != ss {
		saturatingIncrement(&r.stateCreationErrors)
		safeLogError(log, "registered route attached to conflicting stream state", "stream", reg.id)
		return nil
	}
	return ss
}

// handleForget evicts the Machine for the given StreamID from the shard,
// enqueueing a final snapshot for async persistence first. Sends the result
// (nil or ErrNotFound) on respCh.
// Must be called only from the shard's goroutine.
func (r *Runtime) handleForget(sh *shard, id StreamID, respCh chan<- error, log *slog.Logger) {
	var result error
	responded := false
	defer func() {
		if rv := recover(); rv != nil {
			result = fmt.Errorf("%w: stream %s: panic during Forget: %s", ErrSnapshotPersistence, id, safePanicMessage(rv))
			if !responded {
				respCh <- result
				responded = true
			}
			safeLogError(log, "panic during Forget; caller released", "stream", id, "panic", safePanicMessage(rv))
		}
	}()
	reg, preflightErr := r.preflightForgetRouteOnShard(sh, id, nil)
	if preflightErr != nil {
		respCh <- preflightErr
		responded = true
		return
	}
	ss, ok := sh.streams[id]
	if !ok {
		// A detached registered identity is still forgettable: explicit Forget
		// is the destructive route boundary even when no Machine is resident.
		var found bool
		var invalidateErr error
		if reg != nil {
			found, invalidateErr = r.invalidateRegistrationForState(id, nil, reg)
		} else {
			found, invalidateErr = r.invalidateDetachedRegistration(id)
		}
		if invalidateErr != nil {
			result = invalidateErr
		} else if !found {
			result = ErrNotFound
		}
		respCh <- result
		responded = true
		return
	}
	active, enqueued, evicted, result := r.evictStreamCommit(sh, id, ss, true, reg)
	sh.compactStreamsIfSparse()
	respCh <- result
	responded = true
	r.reportStreamEviction(log, id, active, enqueued, evicted, "stream forgotten (explicit Forget)")
}

// handleForgetRegistration rejects a registration invalidated before its
// control item reaches the worker, otherwise evicts exactly its attached state.
// An old handle can therefore never forget a replacement registration.
func (r *Runtime) handleForgetRegistration(sh *shard, reg *streamRegistration, respCh chan<- error, log *slog.Logger) {
	var result error
	responded := false
	defer func() {
		if rv := recover(); rv != nil {
			result = fmt.Errorf("%w: stream %s: panic during ForgetHandle: %s", ErrSnapshotPersistence, reg.id, safePanicMessage(rv))
			if !responded {
				respCh <- result
				responded = true
			}
			safeLogError(log, "panic during ForgetHandle; caller released", "stream", reg.id, "panic", safePanicMessage(rv))
		}
	}()
	proved, preflightErr := r.preflightForgetRouteOnShard(sh, reg.id, reg)
	if preflightErr != nil {
		result = preflightErr
		respCh <- result
		responded = true
		return
	}
	reg = proved
	ss := reg.machineState
	if ss == nil {
		ss = sh.streams[reg.id]
	}
	if ss == nil {
		_, result = r.invalidateRegistrationForState(reg.id, nil, reg)
		respCh <- result
		responded = true
		return
	}
	active, enqueued, evicted, result := r.evictStreamCommit(sh, reg.id, ss, true, reg)
	sh.compactStreamsIfSparse()
	respCh <- result
	responded = true
	r.reportStreamEviction(log, reg.id, active, enqueued, evicted, "stream forgotten by handle")
}

// handleEvictSweep runs both silence-driven deadlines over the shard's streams:
// mark stale (WithStaleAfter), then evict (WithMachineTTL). Must be called only
// from the shard's goroutine. now is the instant the sweep was scheduled.
//
// Staleness runs first. Today that ordering is defensive rather than
// observable: evictStreamCommit only deletes the map entry, so ss survives as a
// local and swapping the two blocks still delivers the notification. It is kept
// because the sweep must not inspect state it has just detached — eviction is
// one refactor away from recycling a streamState or its Machine, at which point
// reading ss.machine afterwards is a use-after-free, and because reporting on a
// stream you have already dropped is incoherent regardless.
//
// What *is* observable is the WithStaleAfter < WithMachineTTL constraint
// enforced at construction: without it a stream is evicted and removed from the
// map before it ever ages into staleness, so no later sweep can see it and the
// consumer never hears about the loss.
//
// ADR 0002's invariant lives here: this function writes ss.freshness and
// nothing else. It does not touch ss.machine, does not emit an Event, and does
// not advance the FSM. Silence cannot become absence because the only code that
// runs during silence is structurally unable to say so.
func (r *Runtime) handleEvictSweep(sh *shard, now time.Time, log *slog.Logger) {
	var staleCutoff, evictCutoff time.Time
	if r.staleAfter > 0 {
		staleCutoff = now.Add(-r.staleAfter)
	}
	if r.machineTTL > 0 {
		evictCutoff = now.Add(-r.machineTTL)
	}

	for id, ss := range sh.streams {
		if !staleCutoff.IsZero() && ss.freshness != FreshnessStale && ss.lastActive.Before(staleCutoff) {
			ss.freshness = FreshnessStale
			log.Debug("stream stale", "stream", id, "lastActive", ss.lastActive)
			r.notifyFreshness(id, ss, log)
		}
		if !evictCutoff.IsZero() && ss.lastActive.Before(evictCutoff) {
			if err := r.evictStream(sh, id, ss, log, false); err != nil {
				log.Warn("TTL eviction snapshot failed", "stream", id, "err", err)
			}
			log.Debug("stream evicted (TTL)", "stream", id, "lastActive", ss.lastActive)
		}
	}
	sh.compactStreamsIfSparse()
}

// refreshFreshness marks a stream fresh again on an accepted sample, notifying
// once on the Stale -> Fresh edge. Freshness never latches: recovery is simply
// the next sample, so a source that flaps produces one notification per edge
// rather than a stream of them.
//
// This is on the sample path, so it does nothing at all when WithStaleAfter is
// disabled — the common case pays one predictable branch and no notification
// bookkeeping.
func (r *Runtime) refreshFreshness(id StreamID, ss *streamState, log *slog.Logger) {
	if r.staleAfter <= 0 || ss.freshness == FreshnessFresh {
		return
	}
	wasStale := ss.freshness == FreshnessStale
	ss.freshness = FreshnessFresh
	if wasStale {
		r.notifyFreshness(id, ss, log)
	}
}

// notifyFreshness reports ss.freshness to the configured StalenessSink. The
// State it passes is the last one actually observed: on a stale notification
// that is the claim that has stopped being confirmed, which is the entire
// content of the signal.
//
// User code runs here, so panics are contained the way every other user
// callback in this Runtime is. A returned error is logged and the sweep
// continues: one unhappy consumer must not stop the shard from noticing that
// its other streams have gone dark. The Runtime-scoped context is cancelled at
// the start of Drain so a cancellation-aware sink cannot pin shutdown.
func (r *Runtime) notifyFreshness(id StreamID, ss *streamState, log *slog.Logger) {
	if r.stalenessSink == nil {
		return
	}
	defer recoverPanic("staleness-sink", log, func(rv any) {
		safeLogError(log, "panic in StalenessSink.OnFreshness", "stream", id, "panic", safePanicMessage(rv))
	})
	state := StateAbsent
	if ss.machine != nil {
		state = ss.machine.State()
	}
	if err := r.stalenessSink.OnFreshness(r.emitCtx, id, state, ss.freshness, ss.lastActive); err != nil {
		safeLogError(log, "StalenessSink.OnFreshness failed", "stream", id, "freshness", ss.freshness.String(), "err", err)
	}
}

// getOrCreate returns the streamState for id in sh, creating it if it doesn't
// exist. On creation, it attempts to restore prior state from the store.
// The caller passes in the *RuntimeConfig it already loaded for this sample so
// new-stream creation does not require a second atomic load.
// Must be called only from the shard's goroutine.
func (r *Runtime) getOrCreate(sh *shard, id StreamID, rc *RuntimeConfig, log *slog.Logger) (*streamState, error) {
	if ss, ok := sh.streams[id]; ok {
		return ss, nil
	}

	// The RejectStream binding replaces the legacy start-fresh fallback on
	// the absent-stream path with the frozen ADR 0011 §5 precedence. An
	// existing attached Machine (the map hit above) bypasses restore
	// quarantine entirely. Its step-2 quarantine check must precede the
	// resident cap, so delegate before the legacy-path cap below.
	if r.restore != nil {
		return r.getOrCreateRejectStream(sh, id, rc, log)
	}

	// StartFresh/legacy restore has no quarantine class, so resident rejection
	// remains the first cold-path check and avoids store I/O.
	if r.maxResidentPerShard > 0 && len(sh.streams) >= r.maxResidentPerShard {
		return nil, errResidentLimit
	}

	// Attempt to restore from store.
	snap, err := r.store.Load(context.Background(), id)
	if err != nil {
		log.Warn("store.Load error; starting fresh", "stream", id, "err", err)
		// A snapshot returned alongside an error is not trustworthy. StateStore's
		// contract makes the error authoritative, so never validate or restore the
		// accompanying value.
		snap = nil
	}

	cfg := resolveConfigFrom(rc, id)

	// The sink stamps StreamID/Sequence/ConfigRev/EventID then forwards to r.sink.
	ss := &streamState{
		id:            id,
		lastActive:    time.Time{},
		lastConfigRev: rc.Rev,
		currentRC:     rc,
	}

	sink := r.makeStreamSink(ss, log)
	m, err := r.newStreamMachine(id, cfg, sink)
	if err != nil {
		return nil, fmt.Errorf("dwellfsm: create machine for %s: %w", id, err)
	}

	if snap != nil {
		if err := validateStreamSnapshot(*snap, id); err != nil {
			log.Warn("invalid stored snapshot; starting fresh", "stream", id, "err", err)
			snap = nil
		} else if err := restoreMachineState(m, snap); err != nil {
			log.Warn("stored snapshot restore failed; starting fresh", "stream", id, "err", err)
			snap = nil
			// The failed restore may have invoked a custom component that
			// mutated before returning. Re-run the factory so the published
			// Machine owns an entirely fresh component set.
			m, err = r.newStreamMachine(id, cfg, sink)
			if err != nil {
				return nil, fmt.Errorf("dwellfsm: recreate machine for %s after restore failure: %w", id, err)
			}
		} else {
			ss.seq = snap.Sequence
			ss.lastEventID = snap.LastEventID
		}
	}

	ss.machine = m
	sh.streams[id] = ss
	if len(sh.streams) > sh.streamsHigh {
		sh.streamsHigh = len(sh.streams)
	}
	active := int(r.activeStreams.Add(1))
	r.attachRegistrationForState(id, ss)
	safeMetricActiveStreams(r.metrics, active)
	safeLogDebug(log, "stream created", "stream", id, "restored", snap != nil)

	return ss, nil
}

// getOrCreateRegistered contains cold attach panics so a failed sample remains
// detached/retryable and the shard worker survives. A panic after getOrCreate
// has committed the state map is safe: the next sample attaches that exact
// state rather than creating a duplicate Machine.
func (r *Runtime) getOrCreateRegistered(sh *shard, reg *streamRegistration, rc *RuntimeConfig, log *slog.Logger) (ss *streamState, err error) {
	defer func() {
		if rv := recover(); rv != nil {
			err = fmt.Errorf("dwellfsm: attach registered stream %s panicked: %s", reg.id, safePanicMessage(rv))
		}
	}()
	if existing, ok := sh.streams[reg.id]; ok {
		// A legacy Submit may have created this Machine with strings borrowed
		// from a caller-owned oversized allocation. Once an identity-only route
		// exists, atomically re-key the shard map and streamState to the route's
		// compact canonical backing. The Machine and all temporal state remain
		// exactly the same object.
		delete(sh.streams, existing.id)
		existing.id = reg.id
		sh.streams[reg.id] = existing
		return existing, nil
	}
	return r.getOrCreate(sh, reg.id, rc, log)
}

// makeStreamSink returns a MachineSinkFunc that stamps Runtime fields into each
// Event before forwarding to r.sink, and enqueues a snapshot per transition.
//
// The closure reads ss.currentRC rather than calling r.cfg.Load(). handleWork
// publishes the per-sample *RuntimeConfig there before invoking Machine.Update,
// and Machine.Update calls this sink synchronously on the same goroutine — so
// ss.currentRC is always the *RuntimeConfig that was loaded at the top of the
// sample, with no extra atomic read in the hot path.
//
// Context plumbing: r.sink.Emit receives r.emitCtx, a Runtime-scoped context
// cancelled immediately at the start of Drain (right after close(r.stopCh),
// before r.wg.Wait). A user-supplied sink that does network I/O can observe
// the cancel and abort in-flight requests instead of pinning the shard
// goroutine — which would otherwise deadlock Drain on an unbounded ctx and
// only let it return after the orchestrator's TERM→KILL window with a
// bounded one. See Runtime.Drain for the ordering rationale.
//
// EventID ownership: the Runtime constructs one ordinary owned string before
// Sink.Emit. Sinks may retain it without cloning. The same string is then
// assigned to ss.lastEventID for snapshot continuity, moving the allocation
// that previously happened after Emit rather than adding another allocation.
//
// PA-5: the snapshot is no longer persisted inline. It is enqueued
// onto the shard's pending map and the per-shard snapshot worker performs
// the store.Save off the hot path. Coalesce-by-StreamID semantics: if a
// previous snapshot is still pending for ss.id, this enqueue overwrites it —
// the latest snapshot always wins, no drops. Because the worker reads the
// pending snapshot on a separate goroutine. EventID is already owned, so the
// snapshot shares its immutable string backing safely without another copy.
//
// MarshalState calls on smoother/estimator/adapter still happen inside
// buildSnapshot, which runs on the shard goroutine where Machine state is
// owned. Moving MarshalState to the snapshot worker would introduce a data
// race because the shard worker concurrently mutates Machine fields on the
// next sample.
func (r *Runtime) makeStreamSink(ss *streamState, log *slog.Logger) MachineSinkFunc {
	sh := r.shardFor(ss.id)
	return func(e Event) {
		ss.seq++
		seq := ss.seq

		rc := ss.currentRC

		e.StreamID = ss.id
		e.Sequence = seq
		e.ConfigRev = rc.RevHex
		// Allocate one owned string before delivery. ss.lastEventID adopts this
		// same immutable backing below, replacing the old post-delivery Clone.
		e.EventID = eventID(ss.id, seq, e.At.UnixNano(), e.Kind)

		if err := r.sink.Emit(r.emitCtx, e); err != nil {
			log.Warn(
				"sink.Emit error",
				"stream", ss.id,
				"kind", e.Kind.String(),
				"err", err,
			)
		}
		r.metrics.EventEmitted(ss.id, e.Kind)

		// Enqueue snapshot for async persistence (off the per-event hot path).
		ss.lastEventID = e.EventID
		pending, err := r.buildSnapshot(sh, ss)
		if err != nil {
			if pending.epoch != 0 {
				r.recordSnapshotFailure(ss.id, pending.epoch, err)
			}
			log.Warn("snapshot build failed; transition remains unpersisted", "stream", ss.id, "err", err)
			return
		}
		if err := r.enqueueSnapshot(sh, pending); err != nil {
			log.Warn("snapshot enqueue rejected; worker is terminal", "stream", ss.id, "err", err)
			return
		}
		r.metrics.SnapshotEnqueued(ss.id)
	}
}

// refreshMachineConfig propagates a new config to an existing Machine when the
// config rev has advanced since the Machine was last updated. It is called on
// every sample from handleWork (pull model). The caller supplies the
// *RuntimeConfig it already loaded for this sample.
//
// Only thresholds, durations, and EMA params are updated; FSM state (State,
// EMAValue, lastFiredAt, absentSince, etc.) is left intact per the state-
// continuity rule.
//
// Must be called only from the shard's goroutine (accesses Machine fields
// without a lock, which is safe because the Machine is shard-private).
func (r *Runtime) refreshMachineConfig(ss *streamState, id StreamID, rc *RuntimeConfig) {
	if rc.Rev == ss.lastConfigRev {
		return // fast path: config unchanged
	}
	cfg := resolveConfigFrom(rc, id)
	m := ss.machine
	m.cfg = cfg
	// Sync EMA params: the EMA struct carries its own alpha/tau copied at
	// construction, so we must update them here too. EMA value and seeded
	// flag are preserved — only the smoothing parameters change.
	m.ema.alpha = cfg.EMAAlpha
	m.ema.tau = cfg.EMATimeConstant
	ss.lastConfigRev = rc.Rev
}

// resolveConfigFrom returns the effective Config for id given an already-loaded
// RuntimeConfig, merging any stream-level override.
func resolveConfigFrom(rc *RuntimeConfig, id StreamID) Config {
	base := rc.Config
	key := id.Key()
	if override := rc.StreamOverrides[key]; override != nil {
		base = mergeConfig(base, *override)
	}
	if patch := rc.StreamPatches[key]; patch != nil {
		base = patch.Apply(base)
	}
	return base
}

// mergeConfig returns a copy of base where any non-zero field in override wins.
func mergeConfig(base, override Config) Config {
	if override.EMAAlpha != 0 {
		base.EMAAlpha = override.EMAAlpha
	}
	if override.EMATimeConstant != 0 {
		base.EMATimeConstant = override.EMATimeConstant
	}
	if override.EnterThreshold != 0 {
		base.EnterThreshold = override.EnterThreshold
	}
	if override.ExitThreshold != 0 {
		base.ExitThreshold = override.ExitThreshold
	}
	if override.DwellBeforeGone != 0 {
		base.DwellBeforeGone = override.DwellBeforeGone
	}
	if override.RateLimit != 0 {
		base.RateLimit = override.RateLimit
	}
	if override.PreRollRequired != 0 {
		base.PreRollRequired = override.PreRollRequired
	}
	return base
}

// buildSnapshot captures a point-in-time StreamSnapshot from ss, including
// Runtime-owned identity state that lives outside Machine.
// Must be called only from the shard's goroutine (accesses m.lastFiredAt).
func (r *Runtime) buildSnapshot(sh *shard, ss *streamState) (pending pendingSnapshot, err error) {
	pending.epoch, err = sh.nextSnapshotEpoch()
	if err != nil {
		r.recordSnapshotTerminalFailure(sh.index, snapshotEpochClock, err)
		return pending, err
	}
	defer func() {
		if rv := recover(); rv != nil {
			err = fmt.Errorf("snapshot component panic: %s", safePanicMessage(rv))
		}
	}()
	m := ss.machine
	snap, marshalErrs := snapshotMachineState(m, ss.id, ss.lastEventID, time.Now())
	snap.Sequence = ss.seq
	if marshalErrs.smoother != nil {
		return pending, &componentStageError{stage: "smoother MarshalState", cause: marshalErrs.smoother}
	}
	if marshalErrs.estimator != nil {
		return pending, &componentStageError{stage: "estimator MarshalState", cause: marshalErrs.estimator}
	}
	pending.snapshot = snap
	return pending, nil
}

// evictStreamCommit enqueues a final snapshot and commits route, state-map,
// and active-count bookkeeping without invoking user metrics or logging. A
// synchronous Forget handler can therefore publish its response before any
// hostile callback runs.
// Must be called only from the shard's goroutine.
// compactStreamsIfSparse rehashes the shard's stream map into a right-sized one
// once occupancy has fallen far below its high-water mark. Go's map never
// returns bucket memory on delete, so a shard that once held N streams keeps
// N-sized backing forever -- at 100k streams that measured ~14 MiB of live heap
// retained after every stream had been forgotten. The 4x slack and the floor
// keep this off the hot path: it runs only after a large collapse.
//
// Callers must not be iterating sh.streams. Deleting during a range is legal in
// Go, but replacing the map is not: the range would continue over the old map
// while later mutations landed on the new one. handleEvictSweep therefore calls
// this after its loop, never from inside evictStreamCommit.
func (sh *shard) compactStreamsIfSparse() {
	const minCompactHigh = 1024
	live := len(sh.streams)
	if sh.streamsHigh < minCompactHigh || live*4 > sh.streamsHigh {
		return
	}
	rebuilt := make(map[StreamID]*streamState, live)
	for id, ss := range sh.streams {
		rebuilt[id] = ss
	}
	sh.streams = rebuilt
	sh.streamsHigh = live
}

func (r *Runtime) evictStreamCommit(sh *shard, id StreamID, ss *streamState, invalidateRoute bool, exact *streamRegistration) (active int, enqueued, evicted bool, result error) {
	pending, buildErr := r.buildSnapshot(sh, ss)
	if buildErr != nil {
		if pending.epoch != 0 {
			r.recordSnapshotFailure(id, pending.epoch, buildErr)
		}
	} else if enqueueErr := r.enqueueSnapshot(sh, pending); enqueueErr != nil {
		buildErr = enqueueErr
	} else {
		enqueued = true
	}
	if invalidateRoute {
		if _, invalidateErr := r.invalidateRegistrationForState(id, ss, exact); invalidateErr != nil {
			if buildErr != nil {
				invalidateErr = errors.Join(invalidateErr,
					fmt.Errorf("%w: stream %s: %v", ErrSnapshotPersistence, id, buildErr))
			}
			return int(r.activeStreams.Load()), enqueued, false, invalidateErr
		}
	} else {
		r.detachRegistrationForState(id, ss)
	}
	delete(sh.streams, id)
	active = int(r.activeStreams.Add(-1))
	if buildErr != nil {
		result = fmt.Errorf("%w: stream %s: %v", ErrSnapshotPersistence, id, buildErr)
	}
	return active, enqueued, true, result
}

// errResidentLimit is returned by getOrCreate when admitting a new Machine
// would exceed the configured per-shard resident cap. Like the restore
// sentinels it is a settled terminal class, not a creation failure: no
// factory ran, no store I/O happened, and it must never increment
// StateCreationErrorCount.
var errResidentLimit = errors.New("dwellfsm: per-shard resident Machine limit reached")

func safeMetricSampleDropped(metrics MetricsCollector, id StreamID, reason DropReason) {
	defer func() { _ = recover() }()
	metrics.SampleDropped(id, reason)
}

func safeMetricSnapshotEnqueued(metrics MetricsCollector, id StreamID) {
	defer func() { _ = recover() }()
	metrics.SnapshotEnqueued(id)
}

func safeMetricActiveStreams(metrics MetricsCollector, active int) {
	defer func() { _ = recover() }()
	metrics.ActiveStreams(active)
}

func (r *Runtime) reportStreamEviction(log *slog.Logger, id StreamID, active int, enqueued, evicted bool, message string) {
	if enqueued {
		safeMetricSnapshotEnqueued(r.metrics, id)
	}
	if !evicted {
		return
	}
	safeMetricActiveStreams(r.metrics, active)
	safeLogDebug(log, message, "stream", id)
}

// evictStream is the TTL/idle wrapper. It preserves cleanup-before-callback
// ordering and contains hostile observability code. Synchronous Forget paths
// call evictStreamCommit directly so their response is committed first.
func (r *Runtime) evictStream(sh *shard, id StreamID, ss *streamState, log *slog.Logger, invalidateRoute bool) error {
	active, enqueued, evicted, result := r.evictStreamCommit(sh, id, ss, invalidateRoute, nil)
	r.reportStreamEviction(log, id, active, enqueued, evicted, "stream evicted (idle TTL)")
	return result
}

// persistShardState enqueues a final snapshot for every active stream in
// the shard. Called during Drain after the work queue is emptied. The
// snapshot worker drains the pending map before exiting; Drain joins the
// snapshot worker, so every final snapshot has been attempted when Drain
// returns. Unresolved build/save failures are returned to the caller.
//
// Must be called only from the shard's goroutine.
func (r *Runtime) persistShardState(sh *shard, log *slog.Logger) {
	for id, ss := range sh.streams {
		pending, err := r.buildSnapshot(sh, ss)
		if err != nil {
			if pending.epoch != 0 {
				r.recordSnapshotFailure(id, pending.epoch, err)
			}
			log.Warn("final snapshot build failed", "stream", id, "err", err)
			continue
		}
		if enqueueErr := r.enqueueSnapshot(sh, pending); enqueueErr != nil {
			log.Warn("final snapshot enqueue rejected; worker is terminal", "stream", id, "err", enqueueErr)
			continue
		}
		r.metrics.SnapshotEnqueued(id)
		log.Debug("final snapshot enqueued at drain", "stream", id)
	}
}

func (r *Runtime) recordSnapshotFailure(id StreamID, epoch uint64, err error) {
	r.snapshotErrMu.Lock()
	if current, ok := r.snapshotFailures[id]; !ok || epoch >= current.epoch {
		if r.snapshotFailures == nil {
			r.snapshotFailures = make(map[StreamID]snapshotFailure)
		}
		r.snapshotFailures[id] = snapshotFailure{epoch: epoch, err: err}
	}
	r.snapshotErrMu.Unlock()
}

func (r *Runtime) clearSnapshotFailure(id StreamID, epoch uint64) {
	r.snapshotErrMu.Lock()
	if current, ok := r.snapshotFailures[id]; ok && epoch >= current.epoch {
		delete(r.snapshotFailures, id)
	}
	r.snapshotErrMu.Unlock()
}

// recordSnapshotTerminalFailure retains failures that terminate a shard owner
// or its snapshot worker separately from ordinary per-stream attempts. A zero
// StreamID is valid, so worker failures must never be encoded as a synthetic
// stream entry. Terminal failures are never cleared by later stream saves.
func (r *Runtime) recordSnapshotTerminalFailure(shard int, kind snapshotWorkerKind, err error) {
	r.snapshotErrMu.Lock()
	if r.snapshotTerminalFailures == nil {
		r.snapshotTerminalFailures = make(map[snapshotTerminalKey]error)
	}
	r.snapshotTerminalFailures[snapshotTerminalKey{shard: shard, kind: kind}] = err
	r.snapshotErrMu.Unlock()
}

// snapshotPersistenceError snapshots unresolved failures into a deterministic
// errors.Join chain. It is called only after worker shutdown, but still locks
// so the helper remains safe if reused by a future health API.
func (r *Runtime) snapshotPersistenceError() error {
	r.snapshotErrMu.Lock()
	ids := make([]StreamID, 0, len(r.snapshotFailures))
	for id := range r.snapshotFailures {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i].Key() < ids[j].Key() })
	terminalKeys := make([]snapshotTerminalKey, 0, len(r.snapshotTerminalFailures))
	for key := range r.snapshotTerminalFailures {
		terminalKeys = append(terminalKeys, key)
	}
	sort.Slice(terminalKeys, func(i, j int) bool {
		if terminalKeys[i].shard != terminalKeys[j].shard {
			return terminalKeys[i].shard < terminalKeys[j].shard
		}
		return terminalKeys[i].kind < terminalKeys[j].kind
	})
	errs := make([]error, 0, len(ids)+len(terminalKeys))
	for _, id := range ids {
		failure := r.snapshotFailures[id]
		errs = append(errs, fmt.Errorf("%w: stream %s: %s", ErrSnapshotPersistence, id, safeErrorText(failure.err)))
	}
	for _, key := range terminalKeys {
		err := r.snapshotTerminalFailures[key]
		errs = append(errs, fmt.Errorf("%w: shard %d %s: %v", ErrSnapshotPersistence, key.shard, key.kind, err))
	}
	r.snapshotErrMu.Unlock()
	return errors.Join(errs...)
}

// ReloadConfig atomically installs a new RuntimeConfig. FSM state is preserved;
// threshold/timing changes take effect on the next sample evaluation.
// Returns an error if rc fails validation.
//
// Ordering: the swap does not fence in-flight work. Config is resolved
// once per sample on the shard worker, at evaluation time (see
// handleSample) — so a sample already accepted by Submit but still
// queued in a shard when ReloadConfig returns is evaluated under the
// NEW config. Callers that need a strict old-config/new-config boundary
// must quiesce submissions before reloading (tests can use WaitForIdle).
// Event.ConfigRev is the authoritative record of which config produced
// each event.
func (r *Runtime) ReloadConfig(rc *RuntimeConfig) error {
	if rc == nil {
		return fmt.Errorf("dwellfsm: ReloadConfig: RuntimeConfig must not be nil")
	}
	_, err := r.cfg.ReloadConfig(rc)
	return err
}

// WaitForIdle blocks until every shard has drained its work queue and processed
// all in-flight samples. A healthy snapshot worker must have attempted every
// enqueued snapshot; a terminal snapshot worker must have accounted every
// abandoned attempt as failed. WaitForIdle does not report those failures;
// production code must call Drain to receive ErrSnapshotPersistence.
//
// WaitForIdle is intended for deterministic test gates (allocation gates,
// snapshot-coalescing assertions). It must not be called concurrently with
// itself for the same Runtime — single-test-goroutine use is the contract.
//
// Healthy idle is defined as, for every shard simultaneously (see
// shard.idleLocked):
//   - the work channel has zero buffered items,
//   - inFlight (samples removed from the channel but not yet finished) is zero,
//   - snapPending is empty,
//   - snapBusy is false (the snapshot worker is not in the middle of a Save batch).
//
// Terminal idle replaces the last two predicates with
// snapTerminalQuiescent=true and snapRejectedInFlight=0, after active/pending
// and rejected-handoff failure records are durable in the Runtime's in-process
// registry.
//
// Implementation: WaitForIdle blocks on each shard's idleCond until that shard
// satisfies idleLocked. This is a condition-variable wait — the goroutine
// parks in sync.Cond.Wait rather than spinning a time.Sleep poll. Under testing/synctest
// a blocked WaitForIdle registers as a durably-blocked goroutine, so the
// bubble's scheduler advances fake time / detects deadlock correctly instead of
// being kept artificially alive by a sleep loop.
//
// Wakeups are driven by the SAME code that knows when work completes: the shard
// worker (shard.signalIfIdle, on drain-to-idle) and the snapshot worker (on the
// busy→idle transition). There is no second source of truth and no poll.
//
// Shards are checked sequentially: once shard i is observed idle, WaitForIdle
// moves to shard i+1. A shard that goes busy again after being passed is not
// re-checked — the single-test-goroutine contract (no concurrent Submit racing
// WaitForIdle) makes that safe, matching the previous poll-loop semantics.
func (r *Runtime) WaitForIdle() {
	for _, sh := range r.shards {
		sh.snapMu.Lock()
		for !sh.idleLocked() {
			sh.idleCond.Wait()
		}
		sh.snapMu.Unlock()
	}
}

// Snapshot queries the store for the most recent persisted state of a stream.
// If the stream has never fired an event (and thus never triggered a Save),
// returns (nil, nil). Active in-memory machines save a snapshot on every event
// so the store reflects recent state.
func (r *Runtime) Snapshot(streamID StreamID) (*StreamSnapshot, error) {
	return r.store.Load(context.Background(), streamID)
}

// Drain atomically closes producer admission, lets already-admitted Submit,
// SubmitBatch, SubmitHandle, PrepareRegisteredBatch, SubmitRegisteredBatch,
// registration-set, Forget, and ForgetHandle operations finish while shard
// workers continue consuming, drains the stable queue remainder, and persists
// final snapshots. It then audits registered
// route/claim arenas, owner indexes, and hierarchical free sets. Subsequent
// Runtime and handle operations return a draining/terminal error immediately;
// shutdown does not promise ErrStaleStreamHandle for former handles.
//
// The per-emit context (r.emitCtx) is cancelled immediately after Drain wins
// the race (right after close(r.stopCh)) — before r.wg.Wait. That ordering is
// load-bearing: a sink blocked inside Emit on <-ctx.Done() would otherwise
// keep a shard goroutine parked forever, and Drain(context.Background())
// would deadlock. Cancelling emitCtx up-front lets every wedged sink observe
// shutdown and return so r.wg can drain cleanly. If the caller's ctx then
// elapses before r.wg.Wait completes, Drain returns ctx.Err(); the emit
// context is already cancelled in that path too. Workers are not forcibly
// killed; they finish their current drain cycle before exiting. On a completed
// drain, snapshot persistence, registration invariant, terminal-retention, and
// worker-terminal errors are joined so callers can inspect every applicable
// cause with errors.Is.
func (r *Runtime) Drain(ctx context.Context) error {
	if !r.drainCalled.CompareAndSwap(false, true) {
		return fmt.Errorf("dwellfsm: Drain already called")
	}
	r.registeredBatchHook(registeredBatchTestBeforeDrainLock)
	old := r.closeRegisteredBatchGate(false, false)
	r.registeredBatchHook(registeredBatchTestAfterDrainGate)
	if old&^runtimeDrainingBit == 0 {
		r.closeAdmissions()
	}
	// Cancel the per-emit context before waiting on workers so any sink
	// parked on <-ctx.Done() inside Emit unblocks immediately. Doing this
	// only on ctx.Done() (the old ordering) means a clean-path Drain with
	// an unbounded ctx never makes progress.
	r.emitCancel()

	done := make(chan struct{})
	go func() {
		r.wg.Wait()
		close(done)
	}()

	select {
	case <-done:
		var registrationErr error
		r.registrationMu.Lock()
		r.handleMu.Lock()
		if err := r.auditOwnerIndexesLocked(); err != nil {
			registrationErr = r.poisonRegistrationLocked(err)
		}
		r.handleMu.Unlock()
		r.registrationMu.Unlock()
		r.terminalMu.Lock()
		terminalErr := r.terminalErr
		r.terminalMu.Unlock()
		return errors.Join(r.snapshotPersistenceError(), registrationErr, r.registrationTerminalRetainedError(), terminalErr)
	case <-ctx.Done():
		return ctx.Err()
	}
}

// restoreMachineState applies a StreamSnapshot to a freshly created Machine,
// restoring all durable per-Machine state so the machine continues correctly
// after a restart without re-firing suppressed events or cold-starting smoothers.
//
// Version-0 (old) snapshots have the new fields at zero values; that is safe —
// the machine behaves the same as before this change (slightly degraded durability
// on an old snapshot, full durability on a new one).
func restoreMachineState(m *Machine, snap *StreamSnapshot) error {
	// Component state is restored before scalar Machine state. Capture each
	// component's current state first so a later failure can be rolled back;
	// this makes RestoreSnapshot all-or-nothing for well-behaved Stateful*
	// implementations and lets Runtime discard a failed fresh Machine safely.
	type componentRestore struct {
		name      string
		old       []byte
		unmarshal func([]byte) error
		target    []byte
	}
	components := make([]componentRestore, 0, 3)
	if len(snap.AdapterState) > 0 {
		sa, ok := m.thresholdAdapter.(StatefulAdapter)
		if !ok {
			return errors.New("dwellfsm: snapshot contains adapter state but Machine has no matching StatefulAdapter")
		}
		old, err := safeComponentMarshal("adapter", sa.MarshalState)
		if err != nil {
			return err
		}
		components = append(components, componentRestore{name: "adapter", old: old, unmarshal: sa.UnmarshalState, target: snap.AdapterState})
	}
	if len(snap.SmootherState) > 0 {
		sm, ok := m.smoother.(StatefulSmoother)
		if !ok {
			return errors.New("dwellfsm: snapshot contains smoother state but Machine has no matching StatefulSmoother")
		}
		old, err := safeComponentMarshalErr("smoother", sm.MarshalState)
		if err != nil {
			return err
		}
		components = append(components, componentRestore{name: "smoother", old: old, unmarshal: sm.UnmarshalState, target: snap.SmootherState})
	}
	if len(snap.EstimatorState) > 0 {
		se, ok := m.estimator.(StatefulEstimator)
		if !ok {
			return errors.New("dwellfsm: snapshot contains estimator state but Machine has no matching StatefulEstimator")
		}
		old, err := safeComponentMarshalErr("estimator", se.MarshalState)
		if err != nil {
			return err
		}
		components = append(components, componentRestore{name: "estimator", old: old, unmarshal: se.UnmarshalState, target: snap.EstimatorState})
	}

	for i := range components {
		component := &components[i]
		if err := safeComponentUnmarshal(component.name, component.unmarshal, component.target); err != nil {
			errs := []error{err}
			// Roll back every captured component, including the failing one:
			// custom UnmarshalState implementations may mutate before returning.
			for j := len(components) - 1; j >= 0; j-- {
				rollback := &components[j]
				if rollbackErr := safeComponentUnmarshal(rollback.name+" rollback", rollback.unmarshal, rollback.old); rollbackErr != nil {
					errs = append(errs, rollbackErr)
				}
			}
			return errors.Join(errs...)
		}
	}

	m.state = snap.State

	// Restore EMA value into the internal EMA (used when no custom smoother is
	// wired). Version-1 LastSampleAt distinguishes a legitimately seeded zero
	// EMA from a never-sampled machine and restores the time-aware EMA clock;
	// without that clock, the first post-restart sample incorrectly uses fixed
	// alpha and diverges from uninterrupted execution.
	componentAt := snap.LastSampleAt
	if snap.Version >= 2 {
		componentAt = snap.LastKnownEvidenceAt
	}
	hasKnownEvidence := snap.EMAValue != 0 || !componentAt.IsZero()
	if snap.Version >= 2 {
		hasKnownEvidence = snap.HasKnownEvidence
	}
	if hasKnownEvidence {
		m.ema.value = snap.EMAValue
		m.ema.seeded = true
		m.ema.lastTime = componentAt
		// Also seed the EMAWrapper if it is the active smoother and no smoother
		// state blob is present (backward compat with Version-0 snapshots).
		if len(snap.SmootherState) == 0 {
			if w, ok := m.smoother.(*EMAWrapper); ok {
				w.ema.value = snap.EMAValue
				w.ema.seeded = true
				w.ema.lastTime = componentAt
			}
		}
	}

	// LastFiredAt is kind-indexed and the same length on both sides; a direct
	// copy preserves the previous "skip unknown kinds" tolerance trivially.
	m.lastFiredAt = snap.LastFiredAt

	// Restore absentSince: prefer the explicit AbsentSince field (Version >= 1);
	// fall back to the EventAbsent timestamp from LastFiredAt (Version 0 compat).
	if snap.State == StateAbsent {
		if !snap.AbsentSince.IsZero() {
			m.absentSince = snap.AbsentSince
			m.absentSinceSet = true
		} else if t := snap.LastFiredAt[EventAbsent]; !t.IsZero() {
			m.absentSince = t
			m.absentSinceSet = true
		}
	}

	// GoneSent prevents re-firing GONE immediately on restart mid-absence.
	m.goneSent = snap.GoneSent
	m.componentFaults = snap.ComponentFaultCount
	m.preRollCount = snap.PreRollCount

	// Restore drop counters.
	m.droppedNaNInf = snap.NaNInfSampleCount
	m.droppedOutOrder = snap.OutOfOrderSampleCount

	// Restore the observation watermark and evidence clock. Versions 0 and 1
	// predate explicit validity: every accepted input was Known and wall time
	// was evidence time.
	if snap.Version >= 2 {
		m.evidenceAt = snap.EvidenceAt
		m.lastKnownEvidenceAt = snap.LastKnownEvidenceAt
		m.evidenceStatus = snap.Evidence
		m.unknownSince = snap.UnknownSince
		m.unknownCount = snap.UnknownCount
		m.knownRecoveryCount = snap.KnownRecoveryCount
		m.invalidValidityCount = snap.InvalidValidityCount
		m.outOfOrderUnknownCount = snap.OutOfOrderUnknownCount
		m.hasKnownEvidence = snap.HasKnownEvidence
		if snap.Evidence != EvidenceUnseen {
			m.lastSampleAt = snap.LastSampleAt
			m.hasLastSample = true
		}
	} else if !snap.LastSampleAt.IsZero() {
		m.lastSampleAt = snap.LastSampleAt
		m.evidenceAt = snap.LastSampleAt
		m.lastKnownEvidenceAt = snap.LastSampleAt
		m.evidenceStatus = EvidenceKnown
		m.hasKnownEvidence = true
		m.hasLastSample = true
	}

	return nil
}

// componentStageError wraps an arbitrary component error without eagerly
// formatting it: fmt.Errorf("%w") renders the cause's Error() at
// construction, which would invoke arbitrary component code on the shard
// worker before the item's terminal class settles (a blocking Error()
// would stall the worker; ADR 0011 §5 / Appendix C — codex slice-5
// round-8 P0). The message renders lazily and defensively only if some
// consumer formats it; Unwrap preserves errors.Is/As.
type componentStageError struct {
	stage string
	cause error
}

func (e *componentStageError) Error() string {
	return "dwellfsm: snapshot " + e.stage + ": " + safeErrorText(e.cause)
}

func (e *componentStageError) Unwrap() error { return e.cause }

func safeComponentMarshal(name string, marshal func() []byte) (state []byte, err error) {
	defer func() {
		if rv := recover(); rv != nil {
			state = nil
			err = fmt.Errorf("dwellfsm: snapshot %s MarshalState panic: %s", name, safePanicMessage(rv))
		}
	}()
	return marshal(), nil
}

func safeComponentMarshalErr(name string, marshal func() ([]byte, error)) (state []byte, err error) {
	defer func() {
		if rv := recover(); rv != nil {
			state = nil
			err = fmt.Errorf("dwellfsm: snapshot %s MarshalState panic: %s", name, safePanicMessage(rv))
		}
	}()
	state, err = marshal()
	if err != nil {
		return nil, &componentStageError{stage: name + " MarshalState", cause: err}
	}
	return state, nil
}

func safeComponentUnmarshal(name string, unmarshal func([]byte) error, state []byte) (err error) {
	defer func() {
		if rv := recover(); rv != nil {
			err = fmt.Errorf("dwellfsm: snapshot %s UnmarshalState panic: %s", name, safePanicMessage(rv))
		}
	}()
	if err := unmarshal(state); err != nil {
		return &componentStageError{stage: name + " UnmarshalState", cause: err}
	}
	return nil
}
