package dwellfsm

// Registered-batch resource substrate.
//
// Immutable public plan preparation lives in runtime_registered_batch_plan.go.
// This file owns the bounded Runtime-local resources that public dispatch
// borrows after structural validation: one lazy arena, a fixed
// call-permit mask, permit-exclusive ordinary/fair scratch, and bounded
// per-shard compact group pools.

import (
	"context"
	"errors"
	"fmt"
	"math/bits"
	"sync"
	"sync/atomic"
	"unsafe"
)

const (
	registeredBatchMaxItems = 4096
	// registeredBatchMaxIdleRetain caps how many groups a shard pool keeps for
	// reuse. Retention must cover the groups a producer has in flight before
	// backpressure makes it yield, or the pool allocates a fresh group and item
	// array on every acquire. 32 is the measured knee: it holds zero steady-state
	// allocations through 8 shards at the default queue depth while bounding the
	// worst-case retained payload. Groups beyond it are still created on demand,
	// they are simply not retained.
	// registeredBatchMaxIdleRetain is the free channel's count ceiling. It is
	// no longer the binding bound -- registeredBatchIdleRetainBytes is. A pure
	// count cap has to be sized for the worst-case group, so it either wastes
	// memory retaining small groups or thrashes discarding large ones; at
	// queue depth 4096 the pool could create 8,197 groups per shard and keep
	// 32, which measured 12-15 allocs/op of pure pool churn.
	registeredBatchMaxIdleRetain = 256

	// registeredBatchIdleRetainBytes bounds the item-slice bytes one shard
	// pool keeps idle. Bytes decouple the count from the per-group size: this
	// budget retains ~200 128-item groups or ~6 full 4096-item ones, and its
	// worst case (1 MiB/shard) is well below the count cap it replaces
	// (32 x 160 KiB = 5 MiB/shard).
	registeredBatchIdleRetainBytes = 1 << 20
	registeredBatchBitmapWords     = registeredBatchMaxItems / 64
	// DefaultRegisteredBatchConcurrency is the default Runtime-wide limit on
	// simultaneous SubmitRegisteredBatch calls.
	DefaultRegisteredBatchConcurrency = 4
	// MaxRegisteredBatchConcurrency is the largest accepted Runtime-wide
	// SubmitRegisteredBatch concurrency limit.
	MaxRegisteredBatchConcurrency = 64

	registeredBatchDefaultConcurrent = DefaultRegisteredBatchConcurrency
	registeredBatchMaxConcurrent     = MaxRegisteredBatchConcurrency
)

var (
	// ErrRegisteredBatchConcurrency reports that every configured registered-
	// batch call permit is already owned. The Runtime allocates no overflow
	// scratch; callers may serialize, retry, or use another ingestion API.
	ErrRegisteredBatchConcurrency = errors.New("dwellfsm: registered batch concurrency limit")
	// ErrRegisteredBatchCapacity reports that bounded registered-batch storage
	// is unavailable. Ordinary lossless BlockProducer traffic cannot exhaust
	// the checked group ceiling; this outcome is reserved for overlapping lossy
	// settlement or a defensive invariant path.
	ErrRegisteredBatchCapacity = errors.New("dwellfsm: registered batch capacity unavailable")
	// ErrRegisteredBatchProducerPanic is the fixed Runtime terminal cause used
	// when internal registered-batch producer code panics after structural
	// validation. Arbitrary recovered panic values are never retained.
	ErrRegisteredBatchProducerPanic = errors.New("dwellfsm: registered batch producer panic")
	// ErrAdmissionRequestTooLarge is reserved for future fair-ingress
	// all-or-nothing preflight. Ordinary SubmitRegisteredBatch never emits it.
	ErrAdmissionRequestTooLarge = errors.New("dwellfsm: admission request too large")

	errRegisteredBatchConcurrency = ErrRegisteredBatchConcurrency
	errRegisteredBatchCapacity    = ErrRegisteredBatchCapacity
	errRegisteredBatchInvariant   = errors.New("dwellfsm: registered batch resource invariant")
	errRegisteredBatchPanic       = ErrRegisteredBatchProducerPanic
)

type registeredBatchInitState uint32

const (
	registeredBatchUninitialized registeredBatchInitState = iota
	registeredBatchInitializing
	registeredBatchReady
	registeredBatchFailed
	registeredBatchAborted
)

// registeredBatchInitGate is inline in Runtime. Keep this exact field order:
// on Go 1.26 linux/amd64 it is 72 bytes (56-byte Cond, 8-byte Mutex, 4-byte
// atomic state plus alignment). Cond.L is bound once after Runtime allocation.
// Every close transition takes mu last and performs no wait or callback while
// holding it.
type registeredBatchInitGate struct {
	cond  sync.Cond
	mu    sync.Mutex
	state atomic.Uint32
}

// registeredBatchItem is the compact Runtime-owned record later dispatch work
// will enqueue. It intentionally owns no StreamID: the registration owns the
// validated identity, while Sample is copied by value.
type registeredBatchItem struct {
	registration *streamRegistration
	sample       Sample
}

type registeredSampleBatch struct {
	items      []registeredBatchItem
	pool       *registeredBatchGroupPool
	shardIndex uint32
}

// registeredBatchPermit is exclusively owned while its bit is set in the
// arena mask. Its group backing is retained at length zero between calls; the
// lease takes an exact-length-and-capacity logical view for one call.
type registeredBatchPermit struct {
	groups       []*registeredSampleBatch
	stale        [registeredBatchBitmapWords]uint64
	phase2Cursor uint16
}

// registeredBatchGroupPool has one lazy fixed-capacity free channel. created
// charges every group object, regardless of whether a producer, queue, worker,
// rebalance ledger, or the idle channel currently owns it. Pools intentionally
// remain compact instead of cache-line padded: created changes only on cold
// object creation/discard, while warmed traffic uses the per-pool channel.
// A later change can revisit padding only with cross-shard contention evidence that
// outweighs the permanent per-shard footprint.
type registeredBatchGroupPool struct {
	init       sync.Once
	created    atomic.Uint64
	free       chan *registeredSampleBatch
	maxCreated uint64
	idleRetain uint32
	// retainedBytes tracks the item-slice bytes currently parked in free.
	// Charged before a group is published and released after it is taken, so
	// the counter never under-reports what is actually retained; a transient
	// over-report costs at most one avoidable discard.
	retainedBytes atomic.Int64
	retainBudget  int64
}

type registeredBatchArena struct {
	permitMask atomic.Uint64
	permits    []registeredBatchPermit
	pools      []registeredBatchGroupPool
}

// registeredBatchLease owns one Runtime admission and one permit. It must not
// be copied after first use. release clears every pointer-bearing owner before
// making the permit visible and ends admission last.
type registeredBatchLease struct {
	runtime *Runtime
	arena   *registeredBatchArena
	permit  *registeredBatchPermit
	groups  []*registeredSampleBatch
	bit     uint64
	// callerSettlesPanic transfers panic cleanup to a higher-level disposition
	// owner. The dispatch kernel sets it before acquiring scratch so
	// stale bits/cursor remain available to its no-callback unwind. Direct
	// substrate callers keep the default false and retain local cleanup.
	callerSettlesPanic bool
}

type registeredBatchSizing struct {
	activeGroupsPerShard  uint64
	idleGroupsPerShard    uint64
	activePayloadPerShard uint64
	idlePayloadPerShard   uint64
	rebalancePerShard     uint64
	pointerPayload        uint64
	bitmapPayload         uint64
	cursorPayload         uint64
	fairResolvedPayload   uint64
	fairIndexPayload      uint64
	fairGroupPayload      uint64
	fairScratchPerPermit  uint64
	fairCombinedPayload   uint64
	fairSharedPayload     uint64
	mixedOneShardPayload  uint64
	accountedOneShardIdle uint64
	mixedTopologySubtotal uint64
	fleetAccountedMaximum uint64
}

// registeredBatchTestStage is package-private deterministic scheduling
// instrumentation. Production Runtimes leave the hook nil.
type registeredBatchTestStage uint8

const (
	registeredBatchTestInitializerClaimed registeredBatchTestStage = iota
	registeredBatchTestBeforeWait
	registeredBatchTestBeforeCandidate
	registeredBatchTestCandidateReady
	registeredBatchTestBeforeReadyLock
	registeredBatchTestBeforeDrainLock
	registeredBatchTestAfterDrainGate
	registeredBatchTestBeforeTerminalLock
	registeredBatchTestAfterPermit
	registeredBatchTestBeforeGroupScratch
	registeredBatchTestBeforeGroupAcquire
)

type registeredBatchTerminalTestStage uint8

const (
	registeredBatchTerminalWaiting registeredBatchTerminalTestStage = iota
	registeredBatchTerminalAfterArbitration
)

type registeredBatchTerminalTestObserver struct {
	winnerRunning atomic.Bool
	waiters       atomic.Uint64
}

func (r *Runtime) registeredBatchTerminalHook(stage registeredBatchTerminalTestStage, cause error) {
	if hook := r.registeredBatchTerminalTestHook; hook != nil {
		hook(stage, cause)
	}
}

func (r *Runtime) registeredBatchTerminalObserver() *registeredBatchTerminalTestObserver {
	if observer := r.registeredBatchTerminalTestObs.Load(); observer != nil {
		return observer
	}
	candidate := &registeredBatchTerminalTestObserver{}
	if r.registeredBatchTerminalTestObs.CompareAndSwap(nil, candidate) {
		return candidate
	}
	return r.registeredBatchTerminalTestObs.Load()
}

// WithRegisteredBatchConcurrency sets the Runtime-wide maximum number of
// simultaneous SubmitRegisteredBatch calls. Valid values are 1 through
// MaxRegisteredBatchConcurrency. Storage remains lazy; the option allocates
// no arena, permit slice, group pool, or backing array during construction.
func WithRegisteredBatchConcurrency(n int) RuntimeOption {
	return func(o *runtimeOptions) { o.registeredBatchConcurrency = n }
}

func withRegisteredBatchConcurrency(n int) RuntimeOption {
	return WithRegisteredBatchConcurrency(n)
}

func checkedAdd64(a, b uint64) (uint64, bool) {
	if ^uint64(0)-a < b {
		return 0, false
	}
	return a + b, true
}

func checkedMul64(a, b uint64) (uint64, bool) {
	if a != 0 && b > ^uint64(0)/a {
		return 0, false
	}
	return a * b, true
}

func checkedSub64(a, b uint64) (uint64, bool) {
	if b > a {
		return 0, false
	}
	return a - b, true
}

func registeredBatchMemorySizing(shards, queueDepth, concurrency int) (registeredBatchSizing, error) {
	if shards < 1 || queueDepth < 1 || concurrency < 1 || concurrency > registeredBatchMaxConcurrent {
		return registeredBatchSizing{}, fmt.Errorf("%w: shards, queue depth, and concurrency must be positive and concurrency at most %d", errRegisteredBatchCapacity, registeredBatchMaxConcurrent)
	}

	q := uint64(queueDepth)
	c := uint64(concurrency)
	s := uint64(shards)
	twoQ, ok := checkedMul64(2, q)
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	activeGroups, ok := checkedAdd64(twoQ, 1)
	if ok {
		activeGroups, ok = checkedAdd64(activeGroups, c)
	}
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	// Retention follows the creation bound, capped, but never drops below the
	// one-per-concurrent-caller floor. A retained group is the same object as a
	// created one, so sizing retention by concurrency alone saved no memory --
	// it only forced the pool to discard and reallocate groups that were
	// legitimately still cycling through an async shard worker.
	idleGroups := activeGroups
	if idleGroups > registeredBatchMaxIdleRetain {
		idleGroups = registeredBatchMaxIdleRetain
	}
	if floor := 1 + c; idleGroups < floor {
		idleGroups = floor
	}
	itemBytes := uint64(unsafe.Sizeof(registeredBatchItem{}))
	maxGroupPayload, ok := checkedMul64(registeredBatchMaxItems, itemBytes)
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	activePayload, ok := checkedMul64(activeGroups, maxGroupPayload)
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	// Idle retention is bounded by bytes, so this term is the budget itself
	// rather than idleGroups x maxGroupPayload. The old product charged every
	// retention slot a full 4096-item array, which over-reported by orders of
	// magnitude for the small groups that actually cycle through the pool.
	idlePayload := uint64(registeredBatchIdleRetainBytes)
	rebalanceItems, ok := checkedMul64(2, q)
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	rebalanceBytes, ok := checkedMul64(rebalanceItems, uint64(unsafe.Sizeof(shardWork{})))
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	groups := s
	if groups > registeredBatchMaxItems {
		groups = registeredBatchMaxItems
	}
	pointerPayload, ok := checkedMul64(c, groups)
	if ok {
		pointerPayload, ok = checkedMul64(pointerPayload, uint64(unsafe.Sizeof((*registeredSampleBatch)(nil))))
	}
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	bitmapPayload, ok := checkedMul64(c, registeredBatchBitmapWords*uint64(unsafe.Sizeof(uint64(0))))
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	cursorPayload, ok := checkedMul64(c, uint64(unsafe.Sizeof(uint16(0))))
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	fixedPayload, ok := checkedAdd64(
		uint64(unsafe.Sizeof(registeredBatchInitGate{})),
		uint64(unsafe.Sizeof(atomic.Pointer[registeredBatchArena]{})),
	)
	if ok {
		fixedPayload, ok = checkedAdd64(fixedPayload, uint64(unsafe.Sizeof(atomic.Uint64{})))
	}
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	// ADR 0013's fair scratch is deferred and its scaffolding is deleted, so
	// these terms are zero rather than removed: the sizing struct is part of
	// the memory-evidence contract, and dropping fields would silently change
	// what every recorded total means.
	fairResolvedPayload := uint64(0)
	fairIndexPayload := uint64(0)
	fairGroupPayload := uint64(0)
	fairScratchPerPermit := uint64(0)
	fairConfiguredScratch, ok := checkedMul64(c, fairScratchPerPermit)
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	fairCombinedPayload, ok := checkedAdd64(fairConfiguredScratch, bitmapPayload)
	if ok {
		fairCombinedPayload, ok = checkedAdd64(fairCombinedPayload, cursorPayload)
	}
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	fairSharedPayload, ok := checkedAdd64(fairCombinedPayload, fixedPayload)
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	oneShardPointers, ok := checkedMul64(c, uint64(unsafe.Sizeof((*registeredSampleBatch)(nil))))
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	mixedOneShardPayload, ok := checkedAdd64(fairSharedPayload, idlePayload)
	if ok {
		mixedOneShardPayload, ok = checkedAdd64(mixedOneShardPayload, oneShardPointers)
	}
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}

	oneShard := idlePayload
	for _, term := range [...]uint64{
		oneShardPointers,
		bitmapPayload,
		cursorPayload,
		rebalanceBytes,
		uint64(unsafe.Sizeof(registeredBatchInitGate{})),
		uint64(unsafe.Sizeof(atomic.Pointer[registeredBatchArena]{})),
		uint64(unsafe.Sizeof(atomic.Uint64{})),
	} {
		oneShard, ok = checkedAdd64(oneShard, term)
		if !ok {
			return registeredBatchSizing{}, errRegisteredBatchCapacity
		}
	}
	localFixed, ok := checkedSub64(oneShard, oneShardPointers)
	maxMixedPointers, pointersOK := checkedMul64(c, registeredBatchMaxItems)
	if pointersOK {
		maxMixedPointers, pointersOK = checkedMul64(maxMixedPointers, uint64(unsafe.Sizeof((*registeredSampleBatch)(nil))))
	}
	if !ok || !pointersOK {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	mixed, ok := checkedAdd64(localFixed, maxMixedPointers)
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}
	// activeGroups is the hard created-object cap and already includes every
	// idle group. Charge it once: idle retention is a subset, not another lane.
	shardPayload, ok := checkedAdd64(activePayload, rebalanceBytes)
	if ok {
		shardPayload, ok = checkedMul64(shardPayload, s)
	}
	if ok {
		shardPayload, ok = checkedAdd64(shardPayload, pointerPayload)
	}
	if ok {
		shardPayload, ok = checkedAdd64(shardPayload, fairConfiguredScratch)
	}
	if ok {
		shardPayload, ok = checkedAdd64(shardPayload, bitmapPayload)
	}
	if ok {
		shardPayload, ok = checkedAdd64(shardPayload, cursorPayload)
	}
	if ok {
		shardPayload, ok = checkedAdd64(shardPayload, fixedPayload)
	}
	if !ok {
		return registeredBatchSizing{}, errRegisteredBatchCapacity
	}

	return registeredBatchSizing{
		activeGroupsPerShard:  activeGroups,
		idleGroupsPerShard:    idleGroups,
		activePayloadPerShard: activePayload,
		idlePayloadPerShard:   idlePayload,
		rebalancePerShard:     rebalanceBytes,
		pointerPayload:        pointerPayload,
		bitmapPayload:         bitmapPayload,
		cursorPayload:         cursorPayload,
		fairResolvedPayload:   fairResolvedPayload,
		fairIndexPayload:      fairIndexPayload,
		fairGroupPayload:      fairGroupPayload,
		fairScratchPerPermit:  fairScratchPerPermit,
		fairCombinedPayload:   fairCombinedPayload,
		fairSharedPayload:     fairSharedPayload,
		mixedOneShardPayload:  mixedOneShardPayload,
		accountedOneShardIdle: oneShard,
		mixedTopologySubtotal: mixed,
		fleetAccountedMaximum: shardPayload,
	}, nil
}

func newRegisteredBatchArena(concurrency, shardCount int, maxGroups uint64, idleRetain uint32) *registeredBatchArena {
	a := &registeredBatchArena{
		permits: make([]registeredBatchPermit, concurrency),
		pools:   make([]registeredBatchGroupPool, shardCount),
	}
	for i := range a.pools {
		a.pools[i].maxCreated = maxGroups
		a.pools[i].idleRetain = idleRetain
		a.pools[i].retainBudget = registeredBatchIdleRetainBytes
	}
	return a
}

func (r *Runtime) registeredBatchHook(stage registeredBatchTestStage) {
	if hook := r.registeredBatchTestHook; hook != nil {
		hook(stage)
	}
}

func (r *Runtime) acquireRegisteredBatchResources(ctx context.Context) (lease registeredBatchLease, err error) {
	if ctx == nil {
		return registeredBatchLease{}, fmt.Errorf("%w: nil context", errRegisteredBatchCapacity)
	}
	if !r.beginAdmission() {
		return registeredBatchLease{}, ErrRuntimeDraining
	}
	ownedAdmission := true
	defer func() {
		if ownedAdmission {
			r.endAdmission()
		}
	}()
	defer func() {
		if rv := recover(); rv != nil {
			_ = r.markRuntimeTerminalWithBatchGate(errRegisteredBatchPanic, false)
			if lease.runtime != nil {
				lease.release()
				ownedAdmission = false
			}
			panic(rv)
		}
	}()

	a, err := r.registeredBatchArenaFor(ctx)
	if err != nil {
		return registeredBatchLease{}, err
	}
	bit, permit := a.acquirePermit()
	if permit == nil {
		return registeredBatchLease{}, errRegisteredBatchConcurrency
	}
	lease = registeredBatchLease{runtime: r, arena: a, permit: permit, bit: bit}
	r.registeredBatchHook(registeredBatchTestAfterPermit)
	if !permit.clean() {
		r.markRuntimeTerminal(fmt.Errorf("%w: dirty permit reuse", errRegisteredBatchInvariant))
		lease.release()
		ownedAdmission = false
		return registeredBatchLease{}, errRegisteredBatchInvariant
	}
	ownedAdmission = false
	return lease, nil
}

func (r *Runtime) registeredBatchArenaFor(ctx context.Context) (*registeredBatchArena, error) {
	if registeredBatchInitState(r.registeredBatchGate.state.Load()) == registeredBatchReady {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if a := r.registeredBatchArena.Load(); a != nil {
			return a, nil
		}
		r.markRuntimeTerminal(fmt.Errorf("%w: ready gate has nil arena", errRegisteredBatchInvariant))
		return nil, errRegisteredBatchInvariant
	}
	return r.registeredBatchArenaSlow(ctx)
}

func (r *Runtime) registeredBatchArenaSlow(ctx context.Context) (*registeredBatchArena, error) {
	g := &r.registeredBatchGate
	if ctx.Done() != nil {
		// Install one cancellation wake for the whole cold call. A Cond wake
		// need not mean that initialization finished, so recreating this after
		// every Wait would allocate once per spurious or shared broadcast.
		// Deferring the stop also unregisters the callback if a test hook or
		// another cold-path dependency panics.
		stopWake := context.AfterFunc(ctx, func() {
			g.mu.Lock()
			g.cond.Broadcast()
			g.mu.Unlock()
		})
		defer stopWake()
	}
	g.mu.Lock()
	locked := true
	unlock := func() {
		if locked {
			locked = false
			g.mu.Unlock()
		}
	}
	defer unlock()
	for {
		state := registeredBatchInitState(g.state.Load())
		if state == registeredBatchFailed {
			unlock()
			return nil, r.runtimeTerminalError()
		}
		if err := ctx.Err(); err != nil {
			unlock()
			return nil, err
		}
		if state == registeredBatchAborted || channelClosed(r.stopCh) {
			unlock()
			return nil, ErrRuntimeDraining
		}
		switch state {
		case registeredBatchReady:
			a := r.registeredBatchArena.Load()
			unlock()
			if a == nil {
				r.markRuntimeTerminal(fmt.Errorf("%w: ready gate has nil arena", errRegisteredBatchInvariant))
				return nil, errRegisteredBatchInvariant
			}
			return a, nil
		case registeredBatchUninitialized:
			g.state.Store(uint32(registeredBatchInitializing))
			unlock()
			return r.initializeRegisteredBatchArena(ctx)
		case registeredBatchInitializing:
			r.registeredBatchHook(registeredBatchTestBeforeWait)
			g.cond.Wait()
		default:
			unlock()
			r.markRuntimeTerminal(fmt.Errorf("%w: unknown initializer state %d", errRegisteredBatchInvariant, state))
			return nil, errRegisteredBatchInvariant
		}
	}
}

func (r *Runtime) initializeRegisteredBatchArena(ctx context.Context) (a *registeredBatchArena, err error) {
	defer func() {
		if rv := recover(); rv != nil {
			_ = r.markRuntimeTerminalWithBatchGate(errRegisteredBatchPanic, true)
			panic(rv)
		}
	}()
	r.registeredBatchHook(registeredBatchTestInitializerClaimed)
	r.registeredBatchHook(registeredBatchTestBeforeCandidate)
	concurrency := int(r.registeredBatchConcurrency)
	retain := r.registeredBatchGroupLimit
	if retain > registeredBatchMaxIdleRetain {
		retain = registeredBatchMaxIdleRetain
	}
	if floor := uint64(1 + concurrency); retain < floor {
		retain = floor
	}
	candidate := newRegisteredBatchArena(
		concurrency,
		len(r.shards),
		r.registeredBatchGroupLimit,
		uint32(retain),
	)
	r.registeredBatchHook(registeredBatchTestCandidateReady)
	r.registeredBatchHook(registeredBatchTestBeforeReadyLock)

	g := &r.registeredBatchGate
	g.mu.Lock()
	if registeredBatchInitState(g.state.Load()) == registeredBatchInitializing && r.admissions.Load()&runtimeDrainingBit == 0 {
		r.registeredBatchArena.Store(candidate)
		g.state.Store(uint32(registeredBatchReady))
		g.cond.Broadcast()
		g.mu.Unlock()
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		return candidate, nil
	}
	g.cond.Broadcast()
	g.mu.Unlock()
	return r.registeredBatchArenaFor(ctx)
}

func (a *registeredBatchArena) acquirePermit() (uint64, *registeredBatchPermit) {
	limit := ^uint64(0)
	if len(a.permits) < registeredBatchMaxConcurrent {
		limit = uint64(1)<<uint(len(a.permits)) - 1
	}
	for {
		used := a.permitMask.Load()
		free := ^used & limit
		if free == 0 {
			return 0, nil
		}
		bit := free & -free
		if a.permitMask.CompareAndSwap(used, used|bit) {
			return bit, &a.permits[bits.TrailingZeros64(bit)]
		}
	}
}

func (p *registeredBatchPermit) clean() bool {
	if len(p.groups) != 0 || p.phase2Cursor != 0 {
		return false
	}
	for _, group := range p.groups[:cap(p.groups)] {
		if group != nil {
			return false
		}
	}
	for _, word := range p.stale {
		if word != 0 {
			return false
		}
	}
	return true
}

func (l *registeredBatchLease) acquireGroupScratch(groupCount int) (err error) {
	if l.runtime == nil || l.arena == nil || l.permit == nil || l.groups != nil || groupCount < 1 || groupCount > registeredBatchMaxItems || groupCount > len(l.arena.pools) {
		return errRegisteredBatchInvariant
	}
	defer func() {
		if rv := recover(); rv != nil {
			_ = l.runtime.markRuntimeTerminalWithBatchGate(errRegisteredBatchPanic, false)
			if !l.callerSettlesPanic {
				l.release()
			}
			panic(rv)
		}
	}()
	l.runtime.registeredBatchHook(registeredBatchTestBeforeGroupScratch)
	p := l.permit
	if cap(p.groups) < groupCount {
		p.groups = make([]*registeredSampleBatch, 0, groupCount)
	}
	l.groups = p.groups[:groupCount:groupCount]
	return nil
}

func (l *registeredBatchLease) acquireGroup(groupIndex, shardIndex, itemCapacity int) (group *registeredSampleBatch, err error) {
	if l.runtime == nil || l.arena == nil || l.permit == nil || groupIndex < 0 || groupIndex >= len(l.groups) || l.groups[groupIndex] != nil || shardIndex < 0 || shardIndex >= len(l.arena.pools) || itemCapacity < 0 || itemCapacity > registeredBatchMaxItems {
		return nil, errRegisteredBatchInvariant
	}
	defer func() {
		if rv := recover(); rv != nil {
			_ = l.runtime.markRuntimeTerminalWithBatchGate(errRegisteredBatchPanic, false)
			if !l.callerSettlesPanic {
				l.release()
			}
			panic(rv)
		}
	}()
	l.runtime.registeredBatchHook(registeredBatchTestBeforeGroupAcquire)
	pool := &l.arena.pools[shardIndex]
	group, ok := pool.acquire(uint32(shardIndex), itemCapacity)
	if !ok {
		return nil, errRegisteredBatchCapacity
	}
	l.groups[groupIndex] = group
	return group, nil
}

func (l *registeredBatchLease) release() {
	if l.runtime == nil {
		return
	}
	r := l.runtime
	a := l.arena
	p := l.permit
	bit := l.bit
	if p != nil && a != nil {
		for i, group := range l.groups {
			if group != nil {
				shardIndex := int(group.shardIndex)
				if shardIndex >= 0 && shardIndex < len(a.pools) && group.pool == &a.pools[shardIndex] {
					a.pools[shardIndex].release(group)
				} else {
					accounted := a.discardGroup(group)
					r.markRuntimeTerminal(fmt.Errorf("%w: compact group has invalid shard %d", errRegisteredBatchInvariant, group.shardIndex))
					if !accounted {
						r.markRuntimeTerminal(fmt.Errorf("%w: compact group owner pool is unaccounted", errRegisteredBatchInvariant))
					}
				}
				l.groups[i] = nil
			}
		}
		if cap(p.groups) > 0 {
			clear(p.groups[:cap(p.groups)])
		}
		clear(p.stale[:])
		p.phase2Cursor = 0
		old := a.permitMask.And(^bit)
		if old&bit == 0 {
			r.markRuntimeTerminal(fmt.Errorf("%w: permit released without ownership", errRegisteredBatchInvariant))
		}
	}
	l.runtime = nil
	l.arena = nil
	l.permit = nil
	l.groups = nil
	l.bit = 0
	l.callerSettlesPanic = false
	r.endAdmission()
}

// idleByteBudget is the pool's retention budget, defaulting when unset. A
// zero-value pool must stay usable -- acquire already lazily creates its
// channel, and tests construct pools as bare struct literals -- so an unset
// budget means the package default, never "retain nothing".
func (p *registeredBatchGroupPool) idleByteBudget() int64 {
	if p.retainBudget > 0 {
		return p.retainBudget
	}
	return registeredBatchIdleRetainBytes
}

// retainedGroupBytes is the item-slice cost charged against the pool's idle
// byte budget. Computed from cap at both charge and release, which stay
// consistent because acquire releases the charge before it may regrow items.
func retainedGroupBytes(group *registeredSampleBatch) int64 {
	return int64(cap(group.items)) * int64(unsafe.Sizeof(registeredBatchItem{}))
}

func (p *registeredBatchGroupPool) acquire(shardIndex uint32, itemCapacity int) (group *registeredSampleBatch, ok bool) {
	p.init.Do(func() {
		p.free = make(chan *registeredSampleBatch, int(p.idleRetain))
	})
	for {
		select {
		case group = <-p.free:
			p.retainedBytes.Add(-retainedGroupBytes(group))
			if owner := group.pool; owner != p {
				if owner != nil {
					owner.discard(group)
				} else {
					clearRegisteredBatchItems(group.items)
					group.items = nil
				}
				continue
			}
			if cap(group.items) > registeredBatchMaxItems {
				clearRegisteredBatchItems(group.items)
				group.items = nil
				group.pool = nil
				p.decrementCreated()
				continue
			}
		default:
			for {
				created := p.created.Load()
				if created >= p.maxCreated {
					return nil, false
				}
				if p.created.CompareAndSwap(created, created+1) {
					charged := true
					defer func() {
						if rv := recover(); rv != nil {
							if charged {
								p.created.Add(^uint64(0))
							}
							panic(rv)
						}
					}()
					group = &registeredSampleBatch{pool: p}
					charged = false
					break
				}
			}
		}
		break
	}

	group.shardIndex = shardIndex
	if cap(group.items) < itemCapacity {
		clearRegisteredBatchItems(group.items)
		group.items = nil
		capacity := 1
		for capacity < itemCapacity {
			capacity <<= 1
		}
		func() {
			defer func() {
				if rv := recover(); rv != nil {
					p.release(group)
					panic(rv)
				}
			}()
			group.items = make([]registeredBatchItem, 0, capacity)
		}()
	} else {
		group.items = group.items[:0]
	}
	return group, true
}

func (p *registeredBatchGroupPool) release(group *registeredSampleBatch) {
	if group == nil {
		return
	}
	clearRegisteredBatchItems(group.items)
	if group.pool != p {
		if owner := group.pool; owner != nil {
			owner.discard(group)
		} else {
			group.items = nil
		}
		return
	}
	if cap(group.items) > registeredBatchMaxItems {
		group.items = nil
		group.pool = nil
		p.decrementCreated()
		return
	}
	group.items = group.items[:0]
	// Charge before publishing. A group visible in free can be taken -- and
	// its charge released -- before this goroutine could add it, so charging
	// afterwards could drive the counter negative.
	groupBytes := retainedGroupBytes(group)
	if p.retainedBytes.Add(groupBytes) > p.idleByteBudget() {
		p.retainedBytes.Add(-groupBytes)
		group.items = nil
		group.pool = nil
		p.decrementCreated()
		return
	}
	select {
	case p.free <- group:
	default:
		p.retainedBytes.Add(-groupBytes)
		group.items = nil
		group.pool = nil
		p.decrementCreated()
	}
}

// discard releases one group that can no longer be returned through the
// normal route. The immutable pool pointer is the exact creation charge;
// route metadata may be the corrupt value that brought us here.
func (p *registeredBatchGroupPool) discard(group *registeredSampleBatch) bool {
	if p == nil || group == nil || group.pool != p {
		if group != nil {
			clearRegisteredBatchItems(group.items)
			group.items = nil
		}
		return false
	}
	clearRegisteredBatchItems(group.items)
	group.items = nil
	group.pool = nil
	return p.decrementCreated()
}

func (p *registeredBatchGroupPool) decrementCreated() bool {
	for {
		created := p.created.Load()
		if created == 0 {
			return false
		}
		if p.created.CompareAndSwap(created, created-1) {
			return true
		}
	}
}

func (a *registeredBatchArena) discardGroup(group *registeredSampleBatch) bool {
	if group == nil {
		return true
	}
	for i := range a.pools {
		if group.pool == &a.pools[i] {
			return a.pools[i].discard(group)
		}
	}
	clearRegisteredBatchItems(group.items)
	group.items = nil
	group.pool = nil
	return false
}

func clearRegisteredBatchItems(items []registeredBatchItem) {
	if cap(items) > 0 {
		clear(items[:cap(items)])
	}
}

func (r *Runtime) runtimeTerminalError() error {
	r.terminalMu.Lock()
	err := r.terminalErr
	r.terminalMu.Unlock()
	if err == nil {
		return ErrRuntimeWorkerTerminal
	}
	return err
}

// markRuntimeTerminalWithBatchGate owns the cause-to-gate boundary. A losing
// candidate blocks in terminalOnce.Do until the winner has published the
// draining bit, signals, Broadcast, and any zero-producer admissions close.
// Only an initializer-panic winner may request FAILED.
func (r *Runtime) markRuntimeTerminalWithBatchGate(cause error, initializerFailed bool) error {
	won := false
	var observer *registeredBatchTerminalTestObserver
	if r.registeredBatchTerminalTestHook != nil {
		observer = r.registeredBatchTerminalObserver()
	}
	arbitrate := func() {
		if observer != nil {
			observer.winnerRunning.Store(true)
			defer observer.winnerRunning.Store(false)
		}
		won = true
		r.terminalMu.Lock()
		r.terminalErr = errors.Join(ErrRuntimeWorkerTerminal, cause)
		r.terminalMu.Unlock()
		r.terminalRequested.Store(true)
		r.registeredBatchHook(registeredBatchTestBeforeTerminalLock)
		old := r.closeRegisteredBatchGate(initializerFailed, true)
		if old&^runtimeDrainingBit == 0 {
			r.closeAdmissions()
		}
		r.emitCancel()
	}
	waiting := observer != nil && observer.winnerRunning.Load()
	if waiting {
		observer.waiters.Add(1)
		r.registeredBatchTerminalHook(registeredBatchTerminalWaiting, cause)
	}
	r.terminalOnce.Do(arbitrate)
	if waiting {
		observer.waiters.Add(^uint64(0))
		r.registeredBatchTerminalHook(registeredBatchTerminalAfterArbitration, cause)
	}
	if won {
		if r.terminalSettledCh != nil {
			go func() {
				for _, sh := range r.shards {
					if sh.workerDone != nil {
						<-sh.workerDone
					}
				}
				close(r.terminalSettledCh)
			}()
		}
	}
	return r.runtimeTerminalError()
}

// closeRegisteredBatchGate is the no-callback leaf transition shared by
// Drain and the terminalOnce winner. It publishes all watched signals and the
// Cond broadcast before unlock, returning the admission word captured by Or.
func (r *Runtime) closeRegisteredBatchGate(initializerFailed, terminal bool) uint64 {
	g := &r.registeredBatchGate
	g.mu.Lock()
	state := registeredBatchInitState(g.state.Load())
	if state == registeredBatchUninitialized || state == registeredBatchInitializing {
		if initializerFailed && state == registeredBatchInitializing {
			g.state.Store(uint32(registeredBatchFailed))
		} else {
			g.state.Store(uint32(registeredBatchAborted))
		}
	}
	old := r.admissions.Or(runtimeDrainingBit)
	if terminal {
		for _, sh := range r.shards {
			sh.terminal.Store(true)
		}
		close(r.terminalCh)
	}
	r.closeStop()
	g.cond.Broadcast()
	g.mu.Unlock()
	return old
}

// channelClosed is used only on cold control paths.
func channelClosed(ch <-chan struct{}) bool {
	select {
	case <-ch:
		return true
	default:
		return false
	}
}
