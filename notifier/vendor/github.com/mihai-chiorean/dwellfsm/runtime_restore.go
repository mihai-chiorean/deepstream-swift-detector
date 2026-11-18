package dwellfsm

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"log/slog"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mihai-chiorean/dwellfsm/internal/binstate/format"
)

// This file implements the ADR 0011 Runtime restore binding: the explicit
// StateStoreBinding surface, the RejectStream restore policy, the bounded
// restore-failure diagnostic registry, the fixed quarantine table, and the
// frozen worker precedence across retained policies (ADR 0011 §5, "Worker
// precedence across retained policies (normative, frozen)").
//
// The frozen ordering evaluated for every dequeued absent-stream/detached-
// route item is exactly:
//
//  1. Active handle generation (registered work only, ADR 0010) — owned by
//     the callers (handleDetachedRegisteredSample and the registered batch
//     dispatch), which prove the exact active route before this file's code
//     can run. A stale item settles as StaleHandleSampleCount only and never
//     reads quarantine state, reserves residency, or calls Load.
//  2. Restore-quarantine eligibility (this file). A pre-deadline sample is
//     discarded as QuarantinedSamples only: no residency reservation, no
//     Load, allocation-free after initialization.
//  3. Resident reservation (ADR 0012). DISABLED in this release: the step
//     exists as the reserve/rollback/commit seam below and is an
//     unconditional pass that performs no work, takes no lock, and changes
//     no counter. The relative order of the remaining steps does not change.
//  4. Load / validate / component construction / restore. Only an item that
//     passed steps 1–3 may touch the StateStore. Restore-failed (Load,
//     snapshot validation, component restore) and creation-failed
//     (factory/New outside those stages) are distinguished and never
//     merged; each rolls back the step-3 reservation.
//  5. Machine publication: converts the reservation to a LIVE charge,
//     inserts shard state, increments ActiveStreams, and applies that
//     eligible sample exactly once.
//
// Changing this ordering, merging two steps, or letting a lower step observe
// state owned by a higher step is a contract change requiring a new ADR
// revision and re-acceptance.

// StateStoreRestoreFailureMode selects what the Runtime does when a
// configured StateStore cannot restore a stream on the shard-time
// absent-stream path. The zero value is invalid: NewRuntime rejects it so a
// forgotten mode can never silently select a policy.
type StateStoreRestoreFailureMode uint8

// Restore failure modes.
const (
	// StateStoreRestoreUnknown is the invalid zero value.
	StateStoreRestoreUnknown StateStoreRestoreFailureMode = iota
	// StateStoreRestoreStartFresh is the legacy shipped behavior bound by
	// the one-argument WithStateStore: a Load error, invalid snapshot, or
	// component restore failure logs a warning and starts the stream
	// fresh.
	StateStoreRestoreStartFresh
	// StateStoreRestoreRejectStream rejects stream creation on restore
	// failure instead of silently starting fresh: the triggering sample is
	// consumed and discarded, no Machine/event/snapshot is published, and
	// the identity retries only after a deterministic bounded quarantine
	// deadline. BinaryStore bindings must use this mode.
	StateStoreRestoreRejectStream
)

// StateStoreBinding makes restore behavior a property of the Runtime/store
// attachment (ADR 0011 Appendix C). Runtime never asks the StateStore or an
// optional interface: wrapping a store for metrics or caching cannot weaken
// the policy, because the wrapper is passed inside the same explicit
// binding.
type StateStoreBinding struct {
	Store              StateStore
	RestoreFailureMode StateStoreRestoreFailureMode
}

// WithStateStoreBinding installs the persistence backend together with its
// explicit restore-failure mode. It cannot be combined with the legacy
// one-argument WithStateStore (which remains compatible and binds
// StateStoreRestoreStartFresh); NewRuntime rejects the mixture, a nil
// Store, and Unknown/out-of-range modes before any worker starts.
func WithStateStoreBinding(b StateStoreBinding) RuntimeOption {
	return func(o *runtimeOptions) {
		o.binding = b
		o.bindingSet = true
	}
}

// StateRestoreFailureLimits bounds the Runtime-retained restore diagnostic
// state (ADR 0011 resource budget table). Zero fields expand to defaults.
// The limits are total Runtime budgets partitioned deterministically across
// shards at construction; every effective value must be at least the shard
// count and at most its hard cap.
type StateRestoreFailureLimits struct {
	// MaxIdentities caps retained per-identity failure statuses.
	// Default max(4,096, shards); hard cap 65,536.
	MaxIdentities int
	// SampleRing caps the merged recent-failure sample ring.
	// Default max(64, shards); hard cap 1,024.
	SampleRing int
	// MessageBytes caps one copied diagnostic message.
	// Default 256; hard cap 1,024.
	MessageBytes int
}

// StateRestoreRetryPolicy configures the deterministic restore-retry
// quarantine (ADR 0011 Appendix C). After an actual failed attempt the
// identity's deadline is min(InitialDelay*2^(streak-1), MaxDelay); a sample
// handled before that deadline is discarded without calling Load. Zero
// fields expand to defaults.
type StateRestoreRetryPolicy struct {
	// InitialDelay is the first-failure delay. Default 100ms.
	InitialDelay time.Duration
	// MaxDelay caps the exponential backoff. Default 30s.
	MaxDelay time.Duration
	// QuarantineBuckets sizes the fixed quarantine table.
	// Default max(4,096, shards); hard cap 65,536.
	QuarantineBuckets int
}

// WithStateRestoreFailureLimits overrides the restore diagnostic budgets.
// Valid only together with a StateStoreRestoreRejectStream binding.
func WithStateRestoreFailureLimits(l StateRestoreFailureLimits) RuntimeOption {
	return func(o *runtimeOptions) {
		o.failureLimits = l
		o.failureLimitsSet = true
	}
}

// WithStateRestoreRetryPolicy overrides the restore quarantine policy.
// Valid only together with a StateStoreRestoreRejectStream binding.
func WithStateRestoreRetryPolicy(p StateRestoreRetryPolicy) RuntimeOption {
	return func(o *runtimeOptions) {
		o.retryPolicy = p
		o.retryPolicySet = true
	}
}

// StateRestoreCounters is the allocation-free restore metrics snapshot.
// While the Runtime is live the fields are individually atomic but not one
// multi-field transaction; after a Drain that proves workers joined (nil or
// ErrSnapshotPersistence) they are stable. All counters saturate at
// MaxUint64.
type StateRestoreCounters struct {
	// FailedAttempts counts eligible Load/validate/restore attempts that
	// failed.
	FailedAttempts uint64
	// RejectedSamples counts triggering samples discarded after those
	// failures.
	RejectedSamples uint64
	// QuarantinedSamples counts samples discarded before Load because
	// their identity's retry deadline had not passed.
	QuarantinedSamples uint64
	// UnretainedFailures counts failed attempts whose identity could not
	// be retained in the full diagnostic registry.
	UnretainedFailures uint64
	// Saturated reports that one or more counters reached MaxUint64.
	Saturated bool
}

// DroppedSamples returns the saturating RejectedSamples+QuarantinedSamples
// sum and reports whether the addition or either source counter saturated.
func (c StateRestoreCounters) DroppedSamples() (count uint64, saturated bool) {
	sum := c.RejectedSamples + c.QuarantinedSamples
	if sum < c.RejectedSamples {
		return restoreCounterMax, true
	}
	return sum, c.RejectedSamples == restoreCounterMax || c.QuarantinedSamples == restoreCounterMax
}

// StateRestoreFailureSample is one bounded recent-failure record. Message
// is a bounded library diagnostic, never the source error's Error() text.
type StateRestoreFailureSample struct {
	StreamID            StreamID
	Stage               string
	Code                string
	Message             string
	MessageCut          bool
	ConsecutiveFailures uint64
	CountAvailable      bool
	CountSaturated      bool
	FailedAt            time.Time
	RetryEligibleAt     time.Time
}

// StateRestoreStreamStatus is one retained per-identity failure status.
type StateRestoreStreamStatus struct {
	StreamID            StreamID
	Stage               string
	Code                string
	Message             string
	MessageCut          bool
	ConsecutiveFailures uint64
	RejectedSamples     uint64
	QuarantinedSamples  uint64
	CountersSaturated   bool
	LastFailureAt       time.Time
	// RetryEligibleAt is the current bucket-derived wall projection. A
	// bucket collision may have conservatively extended it past the
	// deadline assigned at this identity's own last failure.
	RetryEligibleAt time.Time
}

// StateRestoreHealth is the bounded restore diagnostic polling surface.
// Every field is an owned copy; polling allocates only on the caller.
type StateRestoreHealth struct {
	Counters StateRestoreCounters
	// Retained is sorted lexicographically by the six raw StreamID fields.
	Retained []StateRestoreStreamStatus
	// RecentFailures merges the per-shard rings sorted by failure time
	// then raw identity.
	RecentFailures []StateRestoreFailureSample
}

// Restore-binding budget defaults and hard caps (ADR 0011 resource table).
const (
	restoreIdentityDefaultFloor = 4096
	restoreIdentityHardCap      = 65536
	restoreRingDefaultFloor     = 64
	restoreRingHardCap          = 1024
	restoreMessageDefault       = 256
	restoreMessageHardCap       = 1024
	restoreBucketsDefaultFloor  = 4096
	restoreBucketsHardCap       = 65536

	restoreRetryInitialDefault = 100 * time.Millisecond
	restoreRetryMaxDefault     = 30 * time.Second

	restoreCounterMax = ^uint64(0)
)

// Fixed restore diagnostic stages/codes/messages. The Runtime never
// retains, unwraps, formats, or calls Error() on an arbitrary store or
// component error: known failure classes map to these fixed
// library-controlled diagnostics, and unknown external detail is discarded
// with the original error after classification.
const (
	restoreStageLoad     = "load"
	restoreStageValidate = "validate"
	restoreStageRestore  = "restore"

	restoreCodeLoad     = "store-load-failed"
	restoreCodeValidate = "snapshot-invalid"
	restoreCodeRestore  = "component-restore-failed"

	restoreMsgLoad     = "StateStore.Load returned an error"
	restoreMsgValidate = "stored snapshot failed validation"
	restoreMsgRestore  = "component state restore failed"
)

// Internal settlement sentinels. Both classes are fully accounted inside
// the reject path before it returns; callers must not add creation-error
// accounting or arbitrary-error logging on top of them.
var (
	errRestoreQuarantined = errors.New("dwellfsm: restore sample quarantined before deadline")
	errRestoreRejected    = errors.New("dwellfsm: stream restore rejected")
)

// restorePrecedenceStep is the white-box observation seam for the frozen
// ADR 0011 §5 ordering. Production leaves the hook nil; precedence-freeze
// tests record the exact step sequence per item.
type restorePrecedenceStep uint8

const (
	restoreStepQuarantine restorePrecedenceStep = iota
	restoreStepResident
	restoreStepLoad
	restoreStepPublish
)

// restoreStage identifies which of the three restore stages failed.
type restoreStage uint8

const (
	restoreFailLoad restoreStage = iota
	restoreFailValidate
	restoreFailRestore
)

func (st restoreStage) fields() (stage, code, message string) {
	switch st {
	case restoreFailLoad:
		return restoreStageLoad, restoreCodeLoad, restoreMsgLoad
	case restoreFailValidate:
		return restoreStageValidate, restoreCodeValidate, restoreMsgValidate
	default:
		return restoreStageRestore, restoreCodeRestore, restoreMsgRestore
	}
}

// restoreQuarantineBucket is one fixed quarantine table cell. The full-
// identity digest deterministically selects a bucket; collisions
// conservatively share the later deadline and larger streak (bounded false
// throttling is allowed, eager retry bypass is not).
type restoreQuarantineBucket struct {
	deadline time.Time
	tag      [16]byte
	streak   uint32
	occupied bool
}

// restoreEntry is one retained per-identity failure status. The StreamID
// map key is a cloned copy so substrings cannot retain caller buffers.
type restoreEntry struct {
	stage       string
	code        string
	message     string
	messageCut  bool
	consecutive uint64
	rejected    uint64
	quarantined uint64
	saturated   bool
	lastFailure time.Time
	digest      [16]byte
}

// restorePartition is one shard's slice of the total budgets. The owning
// shard worker is the sole mutator; the partition mutex exists so
// StateRestoreHealth can copy a consistent view and is never touched by an
// existing-Machine sample.
type restorePartition struct {
	mu       sync.Mutex
	entries  map[StreamID]*restoreEntry
	entryCap int
	ring     []StateRestoreFailureSample
	ringNext int
	ringFull bool
	buckets  []restoreQuarantineBucket
}

// restoreBinding is the Runtime-wide RejectStream state: saturating global
// counters plus per-shard partitions of the registry, ring, and quarantine
// table. It is nil unless the Runtime was constructed with an explicit
// StateStoreRestoreRejectStream binding.
type restoreBinding struct {
	failedAttempts     atomic.Uint64
	rejectedSamples    atomic.Uint64
	quarantinedSamples atomic.Uint64
	unretainedFailures atomic.Uint64

	initialDelay time.Duration
	maxDelay     time.Duration
	messageBytes int

	// now supplies the retry-scheduling clock: Runtime wall/monotonic
	// time, never untrusted Sample.At. Tests inject a monotonic fake.
	now func() time.Time

	parts []restorePartition

	// testHook observes the frozen precedence steps; nil in production.
	testHook func(restorePrecedenceStep)
}

// newRestoreBinding validates and expands the RejectStream budgets and
// builds the per-shard partitions. Every effective capacity must be at
// least the shard count, so a shard count above a hard cap is rejected.
func newRestoreBinding(shards int, limits StateRestoreFailureLimits, retry StateRestoreRetryPolicy) (*restoreBinding, error) {
	if shards > restoreRingHardCap {
		return nil, fmt.Errorf("dwellfsm: RejectStream binding requires SampleRing >= shard count, but shard count %d exceeds the %d hard cap",
			shards, restoreRingHardCap)
	}
	identities, err := restoreEffectiveTotal("MaxIdentities", limits.MaxIdentities, restoreIdentityDefaultFloor, restoreIdentityHardCap, shards)
	if err != nil {
		return nil, err
	}
	ring, err := restoreEffectiveTotal("SampleRing", limits.SampleRing, restoreRingDefaultFloor, restoreRingHardCap, shards)
	if err != nil {
		return nil, err
	}
	buckets, err := restoreEffectiveTotal("QuarantineBuckets", retry.QuarantineBuckets, restoreBucketsDefaultFloor, restoreBucketsHardCap, shards)
	if err != nil {
		return nil, err
	}
	messageBytes := limits.MessageBytes
	switch {
	case messageBytes == 0:
		messageBytes = restoreMessageDefault
	case messageBytes < 0 || messageBytes > restoreMessageHardCap:
		return nil, fmt.Errorf("dwellfsm: restore MessageBytes %d outside 1..%d", messageBytes, restoreMessageHardCap)
	}
	initial := retry.InitialDelay
	if initial == 0 {
		initial = restoreRetryInitialDefault
	}
	maxDelay := retry.MaxDelay
	if maxDelay == 0 {
		maxDelay = restoreRetryMaxDefault
	}
	if initial < 0 || maxDelay < 0 || maxDelay < initial {
		return nil, fmt.Errorf("dwellfsm: restore retry policy invalid: initial %v, max %v", initial, maxDelay)
	}

	rb := &restoreBinding{
		initialDelay: initial,
		maxDelay:     maxDelay,
		messageBytes: messageBytes,
		now:          time.Now,
		parts:        make([]restorePartition, shards),
	}
	for i := range rb.parts {
		part := &rb.parts[i]
		part.entryCap = restorePartitionShare(identities, shards, i)
		part.entries = make(map[StreamID]*restoreEntry, part.entryCap)
		part.ring = make([]StateRestoreFailureSample, 0, restorePartitionShare(ring, shards, i))
		part.buckets = make([]restoreQuarantineBucket, restorePartitionShare(buckets, shards, i))
	}
	return rb, nil
}

// restoreEffectiveTotal expands a zero value to max(floor, shards) and
// range-checks an explicit one against [shards, hardCap].
func restoreEffectiveTotal(name string, value, floor, hardCap, shards int) (int, error) {
	if value == 0 {
		value = floor
		if shards > value {
			value = shards
		}
		return value, nil
	}
	if value < shards {
		return 0, fmt.Errorf("dwellfsm: restore %s %d is below the shard count %d", name, value, shards)
	}
	if value > hardCap {
		return 0, fmt.Errorf("dwellfsm: restore %s %d exceeds the %d hard cap", name, value, hardCap)
	}
	return value, nil
}

// restorePartitionShare deterministically splits a total budget across
// shards: base entries per shard plus one extra for the first total%shards
// shards. Every effective total is >= shards, so every share is >= 1.
func restorePartitionShare(total, shards, index int) int {
	share := total / shards
	if index < total%shards {
		share++
	}
	return share
}

// restoreIdentityDigest computes the 128-bit full-identity digest used by
// the quarantine table and the diagnostic registry tags. It is the same
// digest the binary store's index uses; allocation-free.
func restoreIdentityDigest(id StreamID) [16]byte {
	return format.Identity{
		OrgID:       id.OrgID,
		AssetID:     id.AssetID,
		CameraID:    id.CameraID,
		ZoneID:      id.ZoneID,
		ObjectClass: id.ObjectClass,
		TrackID:     id.TrackID,
	}.Digest()
}

func (p *restorePartition) bucketIndex(digest [16]byte) int {
	return int(binary.LittleEndian.Uint64(digest[:8]) % uint64(len(p.buckets)))
}

// hook fires the precedence observation seam; nil in production.
func (rb *restoreBinding) hook(step restorePrecedenceStep) {
	if rb.testHook != nil {
		rb.testHook(step)
	}
}

// quarantineSkip reports whether the identity's sample must be discarded
// before Load (frozen step 2). On a skip it performs the exact accounting —
// global QuarantinedSamples, plus the retained per-identity counter when an
// entry exists — and nothing else: no residency reservation, no Load, no
// diagnostic creation, no ring entry. Allocation-free after initialization.
func (rb *restoreBinding) quarantineSkip(part *restorePartition, id StreamID, digest [16]byte, now time.Time) bool {
	part.mu.Lock()
	bucket := &part.buckets[part.bucketIndex(digest)]
	if !bucket.occupied || !now.Before(bucket.deadline) {
		part.mu.Unlock()
		return false
	}
	entry := part.entries[id]
	if entry != nil {
		entry.quarantined, entry.saturated = restoreSaturatingAdd(entry.quarantined, entry.saturated)
	}
	part.mu.Unlock()
	saturatingIncrement(&rb.quarantinedSamples)
	return true
}

// recordFailure performs the complete restore-failed accounting for one
// eligible attempt (frozen step 4, restore-failed class): global counters,
// the bounded per-identity registry (or UnretainedFailures when full), the
// recent-failure ring, and the quarantine deadline. Publication of all
// bookkeeping precedes any best-effort log call by the caller, so a
// panicking logger handler cannot erase a restore drop.
//
// The failure clock is read here, at the failure, not at item entry: a
// Load that blocked past the retry delay must still arm a deadline in the
// future (backoff begins after the actual failed attempt), and FailedAt
// must be the failure time (codex slice-5 round-1 finding).
func (rb *restoreBinding) recordFailure(part *restorePartition, id StreamID, digest [16]byte, st restoreStage) {
	now := rb.now()
	stage, code, message := st.fields()
	message, messageCut := rb.boundMessage(message)
	saturatingIncrement(&rb.failedAttempts)
	saturatingIncrement(&rb.rejectedSamples)

	part.mu.Lock()
	entry := part.entries[id]
	retained := entry != nil
	if !retained && len(part.entries) < part.entryCap {
		cloned := cloneStreamID(id)
		entry = &restoreEntry{digest: digest}
		part.entries[cloned] = entry
		retained = true
	}
	var consecutive uint64
	var saturated bool
	if retained {
		entry.consecutive, entry.saturated = restoreSaturatingAdd(entry.consecutive, entry.saturated)
		entry.rejected, entry.saturated = restoreSaturatingAdd(entry.rejected, entry.saturated)
		entry.stage, entry.code, entry.message = stage, code, message
		entry.messageCut = messageCut
		entry.lastFailure = now
		entry.digest = digest
		consecutive = entry.consecutive
		saturated = entry.saturated
	}

	// Quarantine deadline: streak comes from the shared bucket so a
	// collision conservatively keeps the larger streak, and the deadline
	// never moves earlier than an existing one.
	bucket := &part.buckets[part.bucketIndex(digest)]
	streak := bucket.streak
	if streak < ^uint32(0) {
		streak++
	}
	deadline := now.Add(restoreRetryDelay(rb.initialDelay, rb.maxDelay, streak))
	if bucket.occupied && bucket.deadline.After(deadline) {
		deadline = bucket.deadline
	}
	*bucket = restoreQuarantineBucket{deadline: deadline, tag: digest, streak: streak, occupied: true}

	sample := StateRestoreFailureSample{
		StreamID:            cloneStreamID(id),
		Stage:               stage,
		Code:                code,
		Message:             message,
		MessageCut:          messageCut,
		ConsecutiveFailures: consecutive,
		CountAvailable:      retained,
		CountSaturated:      saturated,
		FailedAt:            now,
		RetryEligibleAt:     deadline,
	}
	if len(part.ring) < cap(part.ring) {
		part.ring = append(part.ring, sample)
	} else {
		part.ring[part.ringNext] = sample
		part.ringFull = true
	}
	part.ringNext++
	if part.ringNext == cap(part.ring) {
		part.ringNext = 0
	}
	part.mu.Unlock()

	if !retained {
		saturatingIncrement(&rb.unretainedFailures)
	}
}

// noteSuccess clears the retained current failure and resets the matching
// quarantine bucket after a successful eligible load. The bucket resets
// only when its stored tag matches this identity: a collision may retain
// conservative throttling but can never attach one identity to another
// route or bypass a later deadline.
func (rb *restoreBinding) noteSuccess(part *restorePartition, id StreamID, digest [16]byte) {
	part.mu.Lock()
	delete(part.entries, id)
	bucket := &part.buckets[part.bucketIndex(digest)]
	if bucket.occupied && bucket.tag == digest {
		*bucket = restoreQuarantineBucket{}
	}
	part.mu.Unlock()
}

func (rb *restoreBinding) boundMessage(message string) (string, bool) {
	if len(message) <= rb.messageBytes {
		return message, false
	}
	return message[:rb.messageBytes], true
}

// restoreRetryDelay computes min(initial*2^(streak-1), max) with checked
// saturating arithmetic: doubling happens only while delay <= maxDelay/2,
// so the product can never exceed maxDelay — and therefore can never
// overflow, even at the accepted boundary of initial = 1<<62 with
// maxDelay = MaxInt64 (codex slice-5 round-2 finding).
func restoreRetryDelay(initial, maxDelay time.Duration, streak uint32) time.Duration {
	if streak == 0 {
		return 0
	}
	delay := initial
	for i := uint32(1); i < streak; i++ {
		if delay > maxDelay/2 {
			return maxDelay
		}
		delay *= 2
	}
	if delay > maxDelay {
		return maxDelay
	}
	return delay
}

// restoreSaturatingAdd increments a retained per-entry counter, saturating
// at MaxUint64. The saturation flag is set on the increment that REACHES
// the maximum, not first on a later refused one (codex slice-5 round-4
// finding; ADR 0011 Appendix C: counters saturate and set the documented
// flag).
func restoreSaturatingAdd(value uint64, saturated bool) (uint64, bool) {
	if value == restoreCounterMax {
		return value, true
	}
	value++
	return value, saturated || value == restoreCounterMax
}

func cloneStreamID(id StreamID) StreamID {
	return StreamID{
		OrgID:       strings.Clone(id.OrgID),
		AssetID:     strings.Clone(id.AssetID),
		CameraID:    strings.Clone(id.CameraID),
		ZoneID:      strings.Clone(id.ZoneID),
		ObjectClass: strings.Clone(id.ObjectClass),
		TrackID:     strings.Clone(id.TrackID),
	}
}

// --- Resident reservation seam (ADR 0012, frozen step 3) -------------------

// residentReservation is the step-3 reservation token. The shipped logical
// cap needs no separate charge object because one shard worker owns the exact
// live map from check through publication; the token keeps the frozen
// quarantine → resident → restore structure explicit.
type residentReservation struct{}

// reserveResidentLimit is frozen step 3. The narrowed ADR 0012 implementation
// is one optional per-shard count, not the rejected root/tenant/source arena.
// A false return is the resident-rejected terminal class: async-drop
// accounting only — no Load, restore diagnostic, or quarantine deadline.
func (r *Runtime) reserveResidentLimit(sh *shard, _ StreamID) (residentReservation, bool) {
	// The shard worker is the sole map mutator, so this exact check is the
	// reservation: nothing can publish another Machine before step 5.
	return residentReservation{}, r.maxResidentPerShard <= 0 || len(sh.streams) < r.maxResidentPerShard
}

// rollbackResidentReservation is a structural no-op for the logical map-count
// cap: no charge is published until the Machine enters sh.streams.
func (r *Runtime) rollbackResidentReservation(residentReservation) {}

// commitResidentReservation is a structural no-op for the logical map-count
// cap: insertion into sh.streams is the live charge.
func (r *Runtime) commitResidentReservation(residentReservation) {}

// --- Frozen precedence: steps 2–5 for one dequeued item --------------------

// getOrCreateRejectStream is the RejectStream absent-stream path shared by
// every ingress shape (Submit, SubmitBatch, SubmitHandle, and
// SubmitRegisteredBatch entries). The caller has already proven frozen
// step 1 (the registered active-generation check) where a route exists; an
// existing attached Machine bypasses this path entirely via the shard map.
//
// Returned sentinels: errRestoreQuarantined (step-2 discard, QuarantinedSamples
// only) and errRestoreRejected (step-4 restore failure, fully accounted).
// Any other error is a creation failure with ADR 0010 semantics: the caller
// keeps its existing creation-error handling and the next sample may retry
// immediately — no restore counter, no quarantine deadline.
func (r *Runtime) getOrCreateRejectStream(sh *shard, id StreamID, rc *RuntimeConfig, log *slog.Logger) (*streamState, error) {
	rb := r.restore
	part := &rb.parts[sh.index]
	digest := restoreIdentityDigest(id)
	now := rb.now()

	// Step 2: restore-quarantine eligibility. A pre-deadline sample is
	// discarded as QuarantinedSamples only: it must not reserve residency
	// and must not call Load, so quarantine churn can never cause resident
	// reserve/rollback churn on ADR 0012 counters.
	rb.hook(restoreStepQuarantine)
	if rb.quarantineSkip(part, id, digest, now) {
		return nil, errRestoreQuarantined
	}

	// Step 3: resident reservation (ADR 0012 — disabled pass-through).
	rb.hook(restoreStepResident)
	reservation, ok := r.reserveResidentLimit(sh, id)
	if !ok {
		// Resident rejection is distinct from a restore failure: the caller
		// reports DropReasonResidentLimit, performs no Load, and creates no
		// quarantine deadline.
		return nil, errResidentLimit
	}

	// Step 4: Load / validate / component construction / restore. The
	// entire construct/restore window runs inside the step-3 reservation;
	// every failure below rolls back that exact reservation before the
	// worker completes the item.
	rb.hook(restoreStepLoad)
	snap, err := r.safeRestoreLoad(id)
	if err != nil {
		r.rollbackResidentReservation(reservation)
		rb.recordFailure(part, id, digest, restoreFailLoad)
		safeLogWarn(log, "stream restore rejected", "stream", id, "stage", restoreStageLoad, "code", restoreCodeLoad)
		return nil, errRestoreRejected
	}
	if snap != nil {
		if err := validateStreamSnapshot(*snap, id); err != nil {
			r.rollbackResidentReservation(reservation)
			rb.recordFailure(part, id, digest, restoreFailValidate)
			safeLogWarn(log, "stream restore rejected", "stream", id, "stage", restoreStageValidate, "code", restoreCodeValidate)
			return nil, errRestoreRejected
		}
	}

	cfg := resolveConfigFrom(rc, id)
	ss := &streamState{
		id:            id,
		lastActive:    time.Time{},
		lastConfigRev: rc.Rev,
		currentRC:     rc,
	}
	sink := r.makeStreamSink(ss, log)
	// Component construction (factory/New). A failure or contained panic
	// here is creation-failed, never merged with restore-failed: ADR 0010
	// semantics exactly — StateCreationErrorCount only (registered routes),
	// no restore counter, no quarantine deadline, immediate next-sample
	// retry — but the residency rollback still applies.
	m, err := r.newStreamMachine(id, cfg, sink)
	if err != nil {
		r.rollbackResidentReservation(reservation)
		return nil, fmt.Errorf("dwellfsm: create machine for %s: %w", id, err)
	}
	if snap != nil {
		if err := restoreMachineState(m, snap); err != nil {
			r.rollbackResidentReservation(reservation)
			rb.recordFailure(part, id, digest, restoreFailRestore)
			safeLogWarn(log, "stream restore rejected", "stream", id, "stage", restoreStageRestore, "code", restoreCodeRestore)
			return nil, errRestoreRejected
		}
		ss.seq = snap.Sequence
		ss.lastEventID = snap.LastEventID
	}

	// Step 5: Machine publication. Only a fully successful step 4 reaches
	// here: convert the reservation to LIVE, insert shard state, increment
	// ActiveStreams, and let the caller apply this eligible sample once.
	rb.hook(restoreStepPublish)
	ss.machine = m
	sh.streams[id] = ss
	r.commitResidentReservation(reservation)
	active := int(r.activeStreams.Add(1))
	r.attachRegistrationForState(id, ss)
	rb.noteSuccess(part, id, digest)
	safeMetricActiveStreams(r.metrics, active)
	safeLogDebug(log, "stream created", "stream", id, "restored", snap != nil)
	return ss, nil
}

// safeRestoreLoad contains a store panic so it classifies as a load-stage
// restore failure rather than escaping to the shard recovery boundary. The
// original error/panic value is discarded after classification: the Runtime
// never retains or formats it.
func (r *Runtime) safeRestoreLoad(id StreamID) (snap *StreamSnapshot, err error) {
	defer func() {
		if recover() != nil {
			snap, err = nil, errRestoreRejected
		}
	}()
	return r.store.Load(context.Background(), id)
}

// restoreSettled reports whether err is one of the internal settlement
// sentinels whose accounting already completed inside the reject path.
func restoreSettled(err error) bool {
	return errors.Is(err, errRestoreQuarantined) || errors.Is(err, errRestoreRejected)
}

// --- Polling surfaces ------------------------------------------------------

// StateRestoreCounters returns the allocation-free restore metrics
// snapshot. It reads only saturating atomics and never takes the per-shard
// observability locks. All-zero when no RejectStream binding is configured.
func (r *Runtime) StateRestoreCounters() StateRestoreCounters {
	rb := r.restore
	if rb == nil {
		return StateRestoreCounters{}
	}
	c := StateRestoreCounters{
		FailedAttempts:     rb.failedAttempts.Load(),
		RejectedSamples:    rb.rejectedSamples.Load(),
		QuarantinedSamples: rb.quarantinedSamples.Load(),
		UnretainedFailures: rb.unretainedFailures.Load(),
	}
	c.Saturated = c.FailedAttempts == restoreCounterMax ||
		c.RejectedSamples == restoreCounterMax ||
		c.QuarantinedSamples == restoreCounterMax ||
		c.UnretainedFailures == restoreCounterMax
	return c
}

// StateRestoreHealth returns the bounded restore diagnostic snapshot: the
// counter snapshot, an owned per-identity status slice sorted
// lexicographically by the six raw StreamID fields, and an owned bounded
// merge of the per-shard recent-failure rings sorted by failure time then
// raw identity. It copies each shard's partition under that shard's
// observability mutex and works after Drain.
func (r *Runtime) StateRestoreHealth() StateRestoreHealth {
	health := StateRestoreHealth{Counters: r.StateRestoreCounters()}
	rb := r.restore
	if rb == nil {
		return health
	}
	for i := range rb.parts {
		part := &rb.parts[i]
		part.mu.Lock()
		for id, entry := range part.entries {
			bucket := &part.buckets[part.bucketIndex(entry.digest)]
			var eligible time.Time
			if bucket.occupied {
				eligible = bucket.deadline
			}
			health.Retained = append(health.Retained, StateRestoreStreamStatus{
				StreamID:            id,
				Stage:               entry.stage,
				Code:                entry.code,
				Message:             entry.message,
				MessageCut:          entry.messageCut,
				ConsecutiveFailures: entry.consecutive,
				RejectedSamples:     entry.rejected,
				QuarantinedSamples:  entry.quarantined,
				CountersSaturated:   entry.saturated,
				LastFailureAt:       entry.lastFailure,
				RetryEligibleAt:     eligible,
			})
		}
		// Ring entries oldest to newest.
		if part.ringFull {
			health.RecentFailures = append(health.RecentFailures, part.ring[part.ringNext:]...)
			health.RecentFailures = append(health.RecentFailures, part.ring[:part.ringNext]...)
		} else {
			health.RecentFailures = append(health.RecentFailures, part.ring...)
		}
		part.mu.Unlock()
	}
	sort.Slice(health.Retained, func(i, j int) bool {
		return compareStreamIDRaw(health.Retained[i].StreamID, health.Retained[j].StreamID) < 0
	})
	sort.SliceStable(health.RecentFailures, func(i, j int) bool {
		a, b := &health.RecentFailures[i], &health.RecentFailures[j]
		if !a.FailedAt.Equal(b.FailedAt) {
			return a.FailedAt.Before(b.FailedAt)
		}
		return compareStreamIDRaw(a.StreamID, b.StreamID) < 0
	})
	return health
}

// compareStreamIDRaw orders identities lexicographically by their six raw
// fields, byte-wise, without building the canonical key.
func compareStreamIDRaw(a, b StreamID) int {
	if c := strings.Compare(a.OrgID, b.OrgID); c != 0 {
		return c
	}
	if c := strings.Compare(a.AssetID, b.AssetID); c != 0 {
		return c
	}
	if c := strings.Compare(a.CameraID, b.CameraID); c != 0 {
		return c
	}
	if c := strings.Compare(a.ZoneID, b.ZoneID); c != 0 {
		return c
	}
	if c := strings.Compare(a.ObjectClass, b.ObjectClass); c != 0 {
		return c
	}
	return strings.Compare(a.TrackID, b.TrackID)
}
