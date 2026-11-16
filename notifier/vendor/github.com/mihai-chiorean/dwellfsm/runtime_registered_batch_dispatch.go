package dwellfsm

// Registered-batch dispatch and settlement kernel.

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"unsafe"
)

var (
	// ErrForeignRegisteredBatch reports that a plan belongs to another Runtime.
	// The check occurs before admission, output writes, or handle-page access.
	ErrForeignRegisteredBatch = errors.New("dwellfsm: foreign registered batch")
	errForeignRegisteredBatch = ErrForeignRegisteredBatch
)

// RegisteredBatchDisposition is the terminal queue-admission outcome for one
// original caller index in a registered batch.
type RegisteredBatchDisposition uint8

const (
	RegisteredBatchDispositionUnset RegisteredBatchDisposition = iota
	RegisteredBatchEnqueued
	RegisteredBatchDroppedBackpressure
	RegisteredBatchRejectedStaleHandle
	RegisteredBatchNotAdmittedCanceled
	RegisteredBatchNotAdmittedDraining
	RegisteredBatchNotAdmittedConcurrency
	// RegisteredBatchNotAdmittedRequestTooLarge is reserved for future fair
	// ingress. Ordinary SubmitRegisteredBatch never emits it.
	RegisteredBatchNotAdmittedRequestTooLarge
	RegisteredBatchNotAdmittedCapacity
	registeredBatchDispositionCount
)

type registeredBatchDisposition = RegisteredBatchDisposition

const (
	registeredBatchDispositionUnset           = RegisteredBatchDispositionUnset
	registeredBatchEnqueued                   = RegisteredBatchEnqueued
	registeredBatchDroppedBackpressure        = RegisteredBatchDroppedBackpressure
	registeredBatchRejectedStaleHandle        = RegisteredBatchRejectedStaleHandle
	registeredBatchNotAdmittedCanceled        = RegisteredBatchNotAdmittedCanceled
	registeredBatchNotAdmittedDraining        = RegisteredBatchNotAdmittedDraining
	registeredBatchNotAdmittedConcurrency     = RegisteredBatchNotAdmittedConcurrency
	registeredBatchNotAdmittedRequestTooLarge = RegisteredBatchNotAdmittedRequestTooLarge
	registeredBatchNotAdmittedCapacity        = RegisteredBatchNotAdmittedCapacity
)

// RegisteredBatchResult summarizes the caller-indexed dispositions written by
// SubmitRegisteredBatch. Total always equals Enqueued + DroppedBackpressure +
// RejectedStale + NotAdmitted after structural validation succeeds.
type RegisteredBatchResult struct {
	Total               uint32
	Enqueued            uint32
	DroppedBackpressure uint32
	RejectedStale       uint32
	NotAdmitted         uint32
}

type registeredBatchResult struct {
	total               uint32
	enqueued            uint32
	droppedBackpressure uint32
	rejectedStale       uint32
	notAdmitted         uint32
}

type registeredBatchDispatchTestStage uint8

const (
	registeredBatchDispatchAfterPhase1 registeredBatchDispatchTestStage = iota
	registeredBatchDispatchBeforeStaleCommit
	registeredBatchDispatchAfterStaleCommit
	registeredBatchDispatchBeforeGroupSend
	registeredBatchDispatchAfterGroupCommit
	registeredBatchDispatchBeforeDropCallback
)

type registeredBatchRebalanceDecision struct {
	decided  bool
	accepted bool
}

type registeredBatchPendingGroup struct {
	group      *registeredSampleBatch
	shard      *shard
	decision   *registeredBatchRebalanceDecision
	groupIndex int
	count      int64
	counted    bool
	owned      bool
}

func (r *Runtime) registeredBatchDispatchHook(stage registeredBatchDispatchTestStage, group int) {
	if hook := r.registeredBatchDispatchTestHook; hook != nil {
		hook(stage, group)
	}
}

func (r *Runtime) noteRegisteredBatchDisposition(index int, disposition registeredBatchDisposition) {
	if hook := r.registeredBatchDispositionTestHook; hook != nil {
		hook(index, disposition)
	}
}

func registeredBatchPlanStructureValid(plan *RegisteredBatchPlan) bool {
	if plan == nil || len(plan.entries) < 1 || len(plan.entries) > registeredBatchMaxItems ||
		len(plan.groups) < 1 || len(plan.groups) > len(plan.entries) || plan.scope == 0 {
		return false
	}
	var seen [registeredBatchBitmapWords]uint64
	next := 0
	for i := range plan.groups {
		group := plan.groups[i]
		if int(group.start) != next || group.count == 0 || int(group.count) > len(plan.entries)-next {
			return false
		}
		for j := next; j < next+int(group.count); j++ {
			input := int(plan.entries[j].input)
			if input >= len(plan.entries) {
				return false
			}
			word, bit := input>>6, uint(input&63)
			mask := uint64(1) << bit
			if seen[word]&mask != 0 {
				return false
			}
			seen[word] |= mask
		}
		next += int(group.count)
	}
	return next == len(plan.entries)
}

func registeredBatchBitSet(bitmap *[registeredBatchBitmapWords]uint64, index int) bool {
	return bitmap[index>>6]&(uint64(1)<<uint(index&63)) != 0
}

func registeredBatchSetBit(bitmap *[registeredBatchBitmapWords]uint64, index int) {
	bitmap[index>>6] |= uint64(1) << uint(index&63)
}

func addRegisteredBatchResult(result *registeredBatchResult, disposition registeredBatchDisposition) {
	switch disposition {
	case registeredBatchEnqueued:
		result.enqueued++
	case registeredBatchDroppedBackpressure:
		result.droppedBackpressure++
	case registeredBatchRejectedStaleHandle:
		result.rejectedStale++
	case registeredBatchNotAdmittedCanceled,
		registeredBatchNotAdmittedDraining,
		registeredBatchNotAdmittedConcurrency,
		registeredBatchNotAdmittedRequestTooLarge,
		registeredBatchNotAdmittedCapacity:
		result.notAdmitted++
	}
}

// SubmitRegisteredBatch borrows samples and dispositions until it returns.
// Both slices must have length plan.Len(); neither slice nor its backing array
// is retained. The caller may immediately reuse both after return, but must not
// mutate either concurrently with the call. A plan is immutable and may be
// shared by concurrent calls that use distinct buffers.
//
// Every position receives one terminal disposition after structural
// validation. Structural errors leave dispositions untouched. Enqueued means
// queue admission, not Machine processing or event delivery; a later lossy
// rebalance may still evict queued work. Policy drops are represented in the
// result and dispositions and do not by themselves return an error.
//
// The Runtime contains MetricsCollector.SampleDropped panics uniformly for
// registered batches, but publication order differs by path. Direct
// non-rebalance drops commit caller dispositions and the Phase-2 cursor before
// callbacks. On saturated rebalance the ledger first commits/transfers queue
// ownership and its decision, contains settlement callbacks, and only then lets the producer
// publish the incoming caller dispositions and cursor. Legacy Submit,
// SubmitBatch, and SubmitHandle remain
// path-dependent: direct non-rebalance drop callbacks propagate a
// SampleDropped panic, while saturated rebalance settlement already contains
// it through safeBackpressureDropMetric. Registered batching reuses that
// saturated helper and does not normalize legacy direct behavior. Internal
// producer/invariant panics instead terminalize the Runtime, finish every
// disposition and owned resource, then propagate the original panic.
func (r *Runtime) SubmitRegisteredBatch(
	ctx context.Context,
	plan *RegisteredBatchPlan,
	samples []Sample,
	dispositions []RegisteredBatchDisposition,
) (RegisteredBatchResult, error) {
	result, err := r.submitRegisteredBatch(ctx, plan, samples, dispositions)
	return RegisteredBatchResult{
		Total:               result.total,
		Enqueued:            result.enqueued,
		DroppedBackpressure: result.droppedBackpressure,
		RejectedStale:       result.rejectedStale,
		NotAdmitted:         result.notAdmitted,
	}, err
}

// commitRegisteredBatchStale is the write-then-bit classification boundary.
// No hook, callback, allocation, or fallible operation may be inserted between
// the caller-visible write and the private bitmap publication.
func (r *Runtime) commitRegisteredBatchStale(
	dispositions []registeredBatchDisposition,
	bitmap *[registeredBatchBitmapWords]uint64,
	result *registeredBatchResult,
	input int,
) {
	r.registeredBatchDispatchHook(registeredBatchDispatchBeforeStaleCommit, input)
	dispositions[input] = registeredBatchRejectedStaleHandle
	registeredBatchSetBit(bitmap, input)
	result.rejectedStale++
	r.noteRegisteredBatchDisposition(input, registeredBatchRejectedStaleHandle)
	r.registeredBatchDispatchHook(registeredBatchDispatchAfterStaleCommit, input)
}

// commitRegisteredBatchGroup writes every non-stale original caller position
// and advances the whole-group cursor before any observer/test hook can run.
// Plan structure is validated before output ownership, making the loop itself
// non-fallible.
func (r *Runtime) commitRegisteredBatchGroup(
	plan *RegisteredBatchPlan,
	dispositions []registeredBatchDisposition,
	permit *registeredBatchPermit,
	result *registeredBatchResult,
	groupIndex int,
	disposition registeredBatchDisposition,
) {
	group := plan.groups[groupIndex]
	start, end := int(group.start), int(group.start)+int(group.count)
	for i := start; i < end; i++ {
		input := int(plan.entries[i].input)
		if registeredBatchBitSet(&permit.stale, input) {
			continue
		}
		dispositions[input] = disposition
		addRegisteredBatchResult(result, disposition)
	}
	permit.phase2Cursor = uint16(groupIndex + 1)
	for i := start; i < end; i++ {
		input := int(plan.entries[i].input)
		if !registeredBatchBitSet(&permit.stale, input) {
			r.noteRegisteredBatchDisposition(input, disposition)
		}
	}
}

func (r *Runtime) finalizeRegisteredBatch(
	plan *RegisteredBatchPlan,
	dispositions []registeredBatchDisposition,
	permit *registeredBatchPermit,
	result *registeredBatchResult,
	disposition registeredBatchDisposition,
) {
	for groupIndex := int(permit.phase2Cursor); groupIndex < len(plan.groups); groupIndex++ {
		r.commitRegisteredBatchGroup(plan, dispositions, permit, result, groupIndex, disposition)
	}
}

func (r *Runtime) commitRegisteredBatchAll(
	plan *RegisteredBatchPlan,
	dispositions []registeredBatchDisposition,
	result *registeredBatchResult,
	disposition registeredBatchDisposition,
	committed *bool,
) {
	for i := range plan.entries {
		input := int(plan.entries[i].input)
		dispositions[input] = disposition
		addRegisteredBatchResult(result, disposition)
	}
	*committed = true
	for i := range plan.entries {
		input := int(plan.entries[i].input)
		r.noteRegisteredBatchDisposition(input, disposition)
	}
}

// submitRegisteredBatch is the internal kernel behind SubmitRegisteredBatch.
// Structural failure leaves dispositions untouched.
// After structural validation, every original input receives one terminal
// write, even when producer code panics and the panic is propagated.
func (r *Runtime) submitRegisteredBatch(
	ctx context.Context,
	plan *RegisteredBatchPlan,
	samples []Sample,
	dispositions []registeredBatchDisposition,
) (result registeredBatchResult, retErr error) {
	if r == nil || ctx == nil || plan == nil {
		return registeredBatchResult{}, ErrInvalidRegisteredBatch
	}
	if plan.scope != r.handleScope.Load() {
		return registeredBatchResult{}, errForeignRegisteredBatch
	}
	if len(samples) != len(plan.entries) || len(dispositions) != len(plan.entries) ||
		!registeredBatchPlanStructureValid(plan) {
		return registeredBatchResult{}, ErrInvalidRegisteredBatch
	}
	result.total = uint32(len(plan.entries))

	var (
		lease                     registeredBatchLease
		wholeCallCommittedNoLease bool
		pending                   registeredBatchPendingGroup
	)
	defer func() {
		rv := recover()
		if rv != nil {
			_ = r.markRuntimeTerminalWithBatchGate(errRegisteredBatchPanic, false)
			if lease.permit != nil {
				if pending.decision != nil && pending.decision.decided &&
					int(lease.permit.phase2Cursor) == pending.groupIndex {
					disposition := registeredBatchDroppedBackpressure
					if pending.decision.accepted {
						disposition = registeredBatchEnqueued
					}
					r.commitRegisteredBatchGroup(plan, dispositions, lease.permit, &result, pending.groupIndex, disposition)
				}
				if pending.owned && pending.group != nil {
					r.releaseRegisteredBatchGroup(pending.shard, pending.group)
					if pending.counted {
						pending.shard.inFlight.Add(-pending.count)
					}
				}
				r.finalizeRegisteredBatch(plan, dispositions, lease.permit, &result, registeredBatchNotAdmittedDraining)
			} else if !wholeCallCommittedNoLease {
				r.commitRegisteredBatchAll(plan, dispositions, &result, registeredBatchNotAdmittedDraining, &wholeCallCommittedNoLease)
			}
		}
		if lease.runtime != nil {
			lease.release() // clears every pointer owner and ends admission last
		}
		if rv != nil {
			panic(rv)
		}
	}()

	var err error
	lease, err = r.acquireRegisteredBatchResources(ctx)
	if err != nil {
		disposition := registeredBatchNotAdmittedDraining
		switch {
		case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
			disposition = registeredBatchNotAdmittedCanceled
		case errors.Is(err, errRegisteredBatchConcurrency):
			disposition = registeredBatchNotAdmittedConcurrency
		case errors.Is(err, errRegisteredBatchCapacity):
			disposition = registeredBatchNotAdmittedCapacity
		}
		r.commitRegisteredBatchAll(plan, dispositions, &result, disposition, &wholeCallCommittedNoLease)
		return result, err
	}
	lease.callerSettlesPanic = true
	if err := lease.acquireGroupScratch(len(plan.groups)); err != nil {
		r.finalizeRegisteredBatch(plan, dispositions, lease.permit, &result, registeredBatchNotAdmittedDraining)
		return result, r.markRuntimeTerminalWithBatchGate(err, false)
	}

	// Phase 1 resolves every expected generation exactly once and copies each
	// live Sample into Runtime-owned compact storage. No queue mutation occurs
	// until the entire pass, including the hard-capacity preflight, succeeds.
	capacityMiss := false
	staleSeen := false
	for groupIndex := range plan.groups {
		groupPlan := plan.groups[groupIndex]
		start, end := int(groupPlan.start), int(groupPlan.start)+int(groupPlan.count)
		for entryIndex := start; entryIndex < end; entryIndex++ {
			entry := plan.entries[entryIndex]
			reg, resolveErr := r.resolveRegisteredBatchPlanEntry(groupPlan, entry)
			if resolveErr != nil {
				if errors.Is(resolveErr, ErrStaleStreamHandle) {
					staleSeen = true
					r.commitRegisteredBatchStale(dispositions, &lease.permit.stale, &result, int(entry.input))
					continue
				}
				cause := resolveErr
				if !errors.Is(resolveErr, ErrRegistrationInvariant) {
					cause = fmt.Errorf("%w: registered batch plan entry cannot be revalidated: %v", ErrRegistrationInvariant, resolveErr)
					r.markRuntimeTerminal(cause)
				}
				r.finalizeRegisteredBatch(plan, dispositions, lease.permit, &result, registeredBatchNotAdmittedDraining)
				return result, cause
			}
			if capacityMiss {
				continue
			}
			group := lease.groups[groupIndex]
			if group == nil {
				group, err = lease.acquireGroup(groupIndex, int(groupPlan.shardIndex), int(groupPlan.count))
				if err != nil {
					if errors.Is(err, errRegisteredBatchCapacity) {
						capacityMiss = true
						continue
					}
					r.finalizeRegisteredBatch(plan, dispositions, lease.permit, &result, registeredBatchNotAdmittedDraining)
					return result, r.markRuntimeTerminalWithBatchGate(err, false)
				}
			}
			group.items = append(group.items, registeredBatchItem{registration: reg, sample: samples[entry.input]})
		}
	}
	r.registeredBatchDispatchHook(registeredBatchDispatchAfterPhase1, -1)
	if capacityMiss {
		r.finalizeRegisteredBatch(plan, dispositions, lease.permit, &result, registeredBatchNotAdmittedCapacity)
		return result, errRegisteredBatchCapacity
	}

	// Phase 2 sends first-touch-ordered groups. A whole-group disposition and
	// cursor commit precedes every propagation-permitted direct drop callback.
	for groupIndex := range plan.groups {
		group := lease.groups[groupIndex]
		if group == nil || len(group.items) == 0 {
			r.commitRegisteredBatchGroup(plan, dispositions, lease.permit, &result, groupIndex, registeredBatchEnqueued)
			continue
		}
		sh := r.shards[group.shardIndex]
		lease.groups[groupIndex] = nil
		pending = registeredBatchPendingGroup{
			group: group, shard: sh, groupIndex: groupIndex,
			count: int64(len(group.items)), owned: true,
		}
		r.registeredBatchDispatchHook(registeredBatchDispatchBeforeGroupSend, groupIndex)

		switch r.policy {
		case BlockProducer:
			sh.inFlight.Add(pending.count)
			pending.counted = true
			select {
			case sh.queue <- shardWork{kind: shardWorkRegisteredBatch, payload: unsafe.Pointer(group)}:
				pending.owned = false
				r.commitRegisteredBatchGroup(plan, dispositions, lease.permit, &result, groupIndex, registeredBatchEnqueued)
			case <-ctx.Done():
				r.commitRegisteredBatchGroup(plan, dispositions, lease.permit, &result, groupIndex, registeredBatchNotAdmittedCanceled)
				r.registeredBatchDispatchHook(registeredBatchDispatchBeforeDropCallback, groupIndex)
				for i := range group.items {
					r.safeBackpressureDropMetric(group.items[i].registration.id)
				}
				r.releaseRegisteredBatchGroup(sh, group)
				sh.inFlight.Add(-pending.count)
				pending.owned, pending.counted = false, false
				pending = registeredBatchPendingGroup{}
				r.finalizeRegisteredBatch(plan, dispositions, lease.permit, &result, registeredBatchNotAdmittedCanceled)
				return result, ctx.Err()
			case <-r.stopCh:
				if ctxErr := ctx.Err(); ctxErr != nil {
					r.commitRegisteredBatchGroup(plan, dispositions, lease.permit, &result, groupIndex, registeredBatchNotAdmittedCanceled)
					r.registeredBatchDispatchHook(registeredBatchDispatchBeforeDropCallback, groupIndex)
					for i := range group.items {
						r.safeBackpressureDropMetric(group.items[i].registration.id)
					}
					r.releaseRegisteredBatchGroup(sh, group)
					sh.inFlight.Add(-pending.count)
					pending.owned, pending.counted = false, false
					pending = registeredBatchPendingGroup{}
					r.finalizeRegisteredBatch(plan, dispositions, lease.permit, &result, registeredBatchNotAdmittedCanceled)
					return result, ctxErr
				}
				r.commitRegisteredBatchGroup(plan, dispositions, lease.permit, &result, groupIndex, registeredBatchNotAdmittedDraining)
				r.releaseRegisteredBatchGroup(sh, group)
				sh.inFlight.Add(-pending.count)
				pending.owned, pending.counted = false, false
				pending = registeredBatchPendingGroup{}
				r.finalizeRegisteredBatch(plan, dispositions, lease.permit, &result, registeredBatchNotAdmittedDraining)
				return result, ErrRuntimeDraining
			}

		case DropNewest:
			sh.inFlight.Add(pending.count)
			pending.counted = true
			select {
			case sh.queue <- shardWork{kind: shardWorkRegisteredBatch, payload: unsafe.Pointer(group)}:
				pending.owned = false
				r.commitRegisteredBatchGroup(plan, dispositions, lease.permit, &result, groupIndex, registeredBatchEnqueued)
			default:
				r.commitRegisteredBatchGroup(plan, dispositions, lease.permit, &result, groupIndex, registeredBatchDroppedBackpressure)
				r.registeredBatchDispatchHook(registeredBatchDispatchBeforeDropCallback, groupIndex)
				for i := range group.items {
					r.safeBackpressureDropMetric(group.items[i].registration.id)
				}
				r.releaseRegisteredBatchGroup(sh, group)
				sh.inFlight.Add(-pending.count)
				pending.owned, pending.counted = false, false
			}

		default: // SampleLatest, including unknown policy values like legacy Submit paths.
			sh.inFlight.Add(pending.count)
			pending.counted = true
			work := shardWork{kind: shardWorkRegisteredBatch, payload: unsafe.Pointer(group)}
			select {
			case sh.queue <- work:
				pending.owned = false
				r.commitRegisteredBatchGroup(plan, dispositions, lease.permit, &result, groupIndex, registeredBatchEnqueued)
			default:
				pooled := sh.getRebalanceBuffer(cap(sh.queue))
				decision := registeredBatchRebalanceDecision{}
				pending.decision = &decision
				pending.owned = false // ledger owns group + reservation from this edge
				mode := dropAllSamples
				if r.policy == DropOldest {
					mode = dropOldestSample
				}
				accepted := func() bool {
					defer sh.releaseRebalanceBuffer(pooled)
					return r.runRebalanceLedgerObserved(
						sh,
						work,
						mode,
						pooled.items,
						true,
						&decision,
					)
				}()
				disposition := registeredBatchDroppedBackpressure
				if accepted {
					disposition = registeredBatchEnqueued
				}
				r.commitRegisteredBatchGroup(plan, dispositions, lease.permit, &result, groupIndex, disposition)
			}
		}
		pending = registeredBatchPendingGroup{}
		r.registeredBatchDispatchHook(registeredBatchDispatchAfterGroupCommit, groupIndex)
	}

	if staleSeen {
		return result, ErrStaleStreamHandle
	}
	return result, nil
}

func (r *Runtime) releaseRegisteredBatchGroup(sh *shard, batch *registeredSampleBatch) {
	if batch == nil {
		return
	}
	arena := r.registeredBatchArena.Load()
	if arena == nil || sh == nil || sh.index < 0 || sh.index >= len(arena.pools) ||
		uint32(sh.index) != batch.shardIndex || batch.pool != &arena.pools[sh.index] {
		accounted := false
		if arena != nil {
			accounted = arena.discardGroup(batch)
		} else {
			clearRegisteredBatchItems(batch.items)
			batch.items = nil
			batch.pool = nil
		}
		r.markRuntimeTerminal(fmt.Errorf("%w: compact group release route disagrees", errRegisteredBatchInvariant))
		if !accounted {
			r.markRuntimeTerminal(fmt.Errorf("%w: compact group release owner pool is unaccounted", errRegisteredBatchInvariant))
		}
		return
	}
	arena.pools[sh.index].release(batch)
}

func (r *Runtime) handleRegisteredBatch(sh *shard, batch *registeredSampleBatch, log *slog.Logger) {
	if batch == nil {
		safeLogError(log, "nil registered batch reached shard worker", "shard", sh.index)
		return
	}
	n := int64(len(batch.items))
	defer sh.inFlight.Add(-n)
	defer r.releaseRegisteredBatchGroup(sh, batch)
	for i := range batch.items {
		item := batch.items[i]
		reg := item.registration
		if reg != nil && reg.machineState != nil {
			r.handleAttachedRegisteredSample(sh, reg, item.sample, ObservationKnown, log)
		} else {
			r.handleDetachedRegisteredSample(sh, reg, item.sample, ObservationKnown, log)
		}
	}
}

func (r *Runtime) settleRebalancedRegisteredBatch(sh *shard, batch *registeredSampleBatch) {
	n := int64(0)
	if batch != nil {
		n = int64(len(batch.items))
		for i := range batch.items {
			reg := batch.items[i].registration
			if reg != nil {
				r.safeBackpressureDropMetric(reg.id)
			}
		}
		r.releaseRegisteredBatchGroup(sh, batch)
	}
	sh.inFlight.Add(-n)
}

func (r *Runtime) salvageTerminalRegisteredBatch(sh *shard, batch *registeredSampleBatch) {
	n := int64(0)
	if batch != nil {
		n = int64(len(batch.items))
		for range batch.items {
			r.recordTerminalSampleDiscard()
		}
		r.releaseRegisteredBatchGroup(sh, batch)
	}
	sh.inFlight.Add(-n)
}
