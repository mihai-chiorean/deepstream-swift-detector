package dwellfsm

// runtime_batch.go — Runtime.SubmitBatch: amortize the shard-channel
// crossing by grouping a caller-supplied batch of samples per shard and
// sending each group as ONE queue item, instead of one channel op per sample.
//
// Steady-state Machine.Update is ~15ns while Runtime.Submit is ~150ns — ~90%
// of the per-sample cost is shard routing plus one channel send per sample.
// A per-frame producer that has samples for N streams at the same tick can
// hand them over in a single SubmitBatch call and pay the channel-crossing
// cost once per shard per batch.
//
// Zero-alloc discipline: the grouping scratch (batchStaging) and the
// per-shard group buffers (sampleBatch) are recycled through free-list
// channels rather than sync.Pool. A sync.Pool can be emptied by any GC
// cycle, which would make the alloc gate (TestAllocs_RuntimeSubmitBatch_*)
// non-deterministic; a buffered-channel free list has no such failure mode
// and its Get/Put are alloc-free.

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"unsafe"
)

// StreamSample pairs a StreamID with one Sample for batch submission via
// Runtime.SubmitBatch. The typical producer builds one []StreamSample per
// frame/tick containing the latest sample for every active stream.
type StreamSample struct {
	// ID identifies the stream the sample belongs to. It determines the
	// shard the sample is routed to (same routing as Runtime.Submit).
	ID StreamID
	// Sample is the timestamped indicator observation.
	Sample Sample
}

// sampleBatch is a reusable per-shard group of samples. Ownership crosses
// goroutines exactly once per use: the producer (SubmitBatch) acquires it
// from the shard's free list, fills it, and hands it to the shard worker via
// the queue; the worker (or the backpressure path that drops it) releases it
// back to the free list. It is never referenced by both sides at once.
type sampleBatch struct {
	items []StreamSample
}

// batchFreeSlack is the free-list capacity added on top of the shard queue
// depth. Buffers in circulation per shard are bounded by queue occupancy
// (≤ queueDepth) + 1 being processed by the worker + up to stagingFreeCap
// producer-held buffers being filled concurrently (the concurrency level the
// zero-alloc contract extends to — see SubmitBatch godoc). A free list of
// queueDepth+batchFreeSlack therefore guarantees releaseBatch never has to
// discard a buffer and getBatch always hits after warm-up — the property the
// 0-alloc gate and the throughput benches rely on. Cost is a few pointers
// per shard beyond queue depth, which is negligible.
const batchFreeSlack = 1 + stagingFreeCap

// getBatch returns a group buffer from the shard's free list, or a fresh one
// if the list is empty. The returned buffer has len(items) == 0.
func (sh *shard) getBatch() *sampleBatch {
	select {
	case b := <-sh.batchFree:
		return b
	default:
		return &sampleBatch{}
	}
}

// releaseBatch resets b and returns it to the shard's free list, dropping it
// for GC if the list is full. Safe to call from any goroutine — the shard
// worker on the normal path, a producer goroutine on backpressure drop paths.
func (sh *shard) releaseBatch(b *sampleBatch) {
	// StreamID strings and Sample.At may retain caller-owned identity and
	// time.Location objects. Clear the full used range before truncating so a
	// later small reuse cannot pin the old pointer-bearing tail indefinitely.
	clear(b.items)
	b.items = b.items[:0]
	select {
	case sh.batchFree <- b:
	default: // free list full; let GC reclaim it
	}
}

// batchStaging is the reusable grouping scratch for one SubmitBatch call.
// perShard is indexed by shard index and holds the group buffer being filled
// for that shard (nil = shard untouched by this batch); touched records the
// indexes of non-nil entries in first-touch order so the send loop does not
// scan all shards.
type batchStaging struct {
	perShard []*sampleBatch
	touched  []int
}

// stagingFreeCap bounds the Runtime-level free list of staging structs, and
// with it the number of concurrent SubmitBatch callers the zero-alloc
// steady-state contract extends to: each caller holds one staging for the
// duration of a call, so up to stagingFreeCap concurrent callers recycle
// warm scratch. Callers beyond that still work correctly but allocate (and
// discard) fresh scratch for the duration of the overload — the alternative,
// an unbounded free list, would trade a transient allocation for permanent
// buffer retention sized to the historical concurrency high-water mark.
const stagingFreeCap = 4

// getStaging returns a grouping scratch from the free list, or a fresh one
// sized to the shard count. Invariant on return: every perShard entry is nil
// and touched is empty (releaseStaging and the send loop maintain this).
func (r *Runtime) getStaging() *batchStaging {
	select {
	case st := <-r.stagingFree:
		return st
	default:
		return &batchStaging{
			perShard: make([]*sampleBatch, len(r.shards)),
			touched:  make([]int, 0, len(r.shards)),
		}
	}
}

// releaseStaging resets st and returns it to the free list (or drops it for
// GC when full). The send loop has already nil'ed every touched perShard
// entry, so only touched needs truncating.
func (r *Runtime) releaseStaging(st *batchStaging) {
	st.touched = st.touched[:0]
	select {
	case r.stagingFree <- st:
	default: // free list full; let GC reclaim it
	}
}

// SubmitBatch enqueues a batch of samples, grouping them by target shard and
// crossing each shard's channel once per group instead of once per sample.
// Prefer it over per-sample Submit when one producer has samples for many
// streams at the same tick (e.g. one detector frame covering N zones): the
// per-sample cost approaches the Machine.Update floor as the batch grows.
//
// Routing and ordering are identical to Submit: every sample for the same
// StreamID lands on the same shard, and samples for the same stream are
// processed in batch order. Ordering across different streams is not defined
// (streams may live on different shards). Samples from a SubmitBatch call
// are ordered after any previously enqueued Submit/SubmitBatch samples for
// the same stream, and before any later ones — the two APIs interleave
// safely.
//
// Slice lifetime: batch is fully consumed before SubmitBatch returns. The
// Runtime copies every element into internal per-shard staging and retains
// no reference to the caller's slice, so the caller may reuse or mutate it
// immediately.
//
// Backpressure: each per-shard group occupies ONE slot in that shard's
// queue, regardless of group size, and the configured BackpressurePolicy is
// applied per group send:
//   - SampleLatest (default): on a full queue, previously queued samples and
//     batches for that shard are dropped and the new group is enqueued.
//   - DropNewest: on a full queue, the entire incoming group for that shard
//     is dropped.
//   - DropOldest: on a full queue, the oldest queued item for that shard (a
//     single sample, or a whole earlier batch group) is dropped to make room.
//   - BlockProducer: blocks until the shard has capacity or ctx is cancelled.
//
// Every dropped sample is reported via MetricsCollector.SampleDropped with
// DropReasonBackpressure, exactly as Submit does per sample.
//
// Partial-failure semantics: policy-driven drops are NOT errors — consistent
// with Submit, which returns nil when a sample is dropped by a drop policy.
// A nil return therefore reports producer-policy completion, not that every
// group was enqueued or processed. Actual queue handoff transfers the internal
// group buffer's lifetime to Runtime, but SampleLatest/DropOldest may still
// evict that queued group before shard dequeue; only dequeue begins per-sample
// restore/Machine processing.
// A non-nil error is returned only for shutdown failures: an ordinary Drain,
// a published Runtime terminal, or (BlockProducer only) ctx cancellation while
// blocked. An ordinary admission rejection matches ErrRuntimeDraining. A
// published terminal instead matches ErrRuntimeWorkerTerminal and its stored
// cause (including ErrRegistrationInvariant). At a blocked send, the stable
// precedence is terminal, then ctx.Err, then ErrRuntimeDraining, independent
// of which ready failure channel woke the select. Shard
// groups are sent in first-touch order; on a terminal failure the failing
// group and all not-yet-sent groups are dropped. Already-enqueued groups stay
// governed by the queue policy: the worker may dequeue them, or a later
// SampleLatest/DropOldest submission may evict them first. The returned error
// wraps the cause and reports how many samples were enqueued. Drop metrics on
// the terminal paths mirror Submit: ctx cancellation reports SampleDropped
// for every dropped sample; ordinary-drain and Runtime-terminal aborts do not
// (Submit's drain path does not report either).
//
// SubmitBatch is safe for concurrent use with itself and with Submit, same
// as Submit. The zero-alloc steady state extends to up to 4 concurrent
// SubmitBatch callers (the staging free-list bound); beyond that, calls
// remain correct but may allocate transient grouping scratch. A call admitted
// before Drain starts either completes its policy-defined enqueue/drop work or
// returns a terminal error; shard workers do not exit while an admitted call
// can still enqueue.
//
// An empty or nil batch returns nil immediately.
func (r *Runtime) SubmitBatch(ctx context.Context, batch []StreamSample) error {
	for i := range batch {
		if err := batch[i].ID.Validate(); err != nil {
			return fmt.Errorf("dwellfsm: SubmitBatch item %d: %w", i, err)
		}
	}
	if len(batch) == 0 {
		return nil
	}
	if !r.beginAdmission() {
		return r.submitBatchAdmissionError()
	}
	defer r.endAdmission()

	// Phase 1: group by shard into reusable staging. Same FNV-32a routing as
	// Submit.shardFor; the uint32 modulo keeps the index non-negative on
	// 32-bit platforms (see shardFor).
	st := r.getStaging()
	// Any panic from producer-side metrics must still release every group the
	// call has not transferred to a worker and return the staging object. The
	// send loop nils a slot immediately before handing that group's ownership
	// to sendBatchGroup/rebalanceQueue.
	defer func() {
		for _, idx := range st.touched {
			if g := st.perShard[idx]; g != nil {
				st.perShard[idx] = nil
				r.shards[idx].releaseBatch(g)
			}
		}
		r.releaseStaging(st)
	}()
	nShards := uint32(len(r.shards))
	for i := range batch {
		idx := int(fnv32a(batch[i].ID) % nShards)
		g := st.perShard[idx]
		if g == nil {
			g = r.shards[idx].getBatch()
			st.perShard[idx] = g
			st.touched = append(st.touched, idx)
		}
		g.items = append(g.items, batch[i])
	}

	// Phase 2: one queue send per touched shard, honoring the backpressure
	// policy per group. A successful send transfers the group buffer's lifetime
	// to Runtime; dequeue or a later backpressure eviction releases it. Failure
	// paths release it here.
	var (
		enqueued   int
		termErr    error
		metricRest bool
	)
	for _, idx := range st.touched {
		sh := r.shards[idx]
		g := st.perShard[idx]
		st.perShard[idx] = nil
		if termErr != nil {
			// A previous group hit a terminal failure (drain or ctx cancel).
			// Drop the remaining groups: their samples were never enqueued,
			// so no inFlight rollback is needed. Metric reporting follows
			// the cause — ctx cancellation metrics every dropped sample, a
			// drain abort metrics none — so the remaining groups are
			// accounted the same way as the group that failed.
			r.dropBatchGroup(sh, g, metricRest)
			continue
		}
		n, err := r.sendBatchGroup(ctx, sh, g)
		enqueued += n
		if err != nil {
			termErr = err
			// Only an actual context outcome metrics the remaining suffix;
			// Runtime-terminal errors may retain arbitrary wrapped causes.
			metricRest = submitBatchContextError(err)
		}
	}
	if termErr != nil {
		return fmt.Errorf("dwellfsm: SubmitBatch: enqueued %d of %d samples: %w",
			enqueued, len(batch), termErr)
	}
	return nil
}

// sendBatchGroup enqueues one per-shard group as a single shardWorkBatch
// item, applying the runtime's BackpressurePolicy. Returns the number of
// samples enqueued (len(g.items) or 0) and a terminal error, if any.
//
// Mirrors Submit's per-policy structure, including the inFlight discipline:
// the group's sample count is added BEFORE the channel send so WaitForIdle
// cannot observe a consumed-but-uncounted window, and every failure path
// rolls the increment back.
func (r *Runtime) sendBatchGroup(ctx context.Context, sh *shard, g *sampleBatch) (int, error) {
	n := int64(len(g.items))
	work := shardWork{kind: shardWorkBatch, payload: unsafe.Pointer(g)}

	switch r.policy {
	case BlockProducer:
		sh.inFlight.Add(n)
		select {
		case sh.queue <- work:
			return int(n), nil
		case <-ctx.Done():
		case <-r.stopCh:
		}
		// Classify from published state after either failure wake. This is
		// deliberately independent of which ready select case won: a Runtime
		// terminal dominates cancellation, cancellation dominates an ordinary
		// Drain, and only the cancellation outcome reports drop metrics.
		err := r.submitBatchBlockedError(ctx)
		metric := submitBatchContextError(err)
		r.dropCountedBatchGroup(sh, g, metric)
		return 0, err

	case DropNewest:
		sh.inFlight.Add(n)
		select {
		case sh.queue <- work:
			return int(n), nil
		default:
			// Queue full: drop the entire incoming group. Like Submit's
			// DropNewest, a policy drop is not an error.
			r.dropCountedBatchGroup(sh, g, true)
			return 0, nil
		}

	case DropOldest:
		sh.inFlight.Add(n)
		select {
		case sh.queue <- work:
		default:
			// Queue full: drop the oldest queued item (sample or batch),
			// preserve control items, enqueue the new group.
			if !r.rebalanceQueue(sh, work, dropOldestSample) {
				return 0, nil
			}
		}
		return int(n), nil

	default: // SampleLatest
		sh.inFlight.Add(n)
		select {
		case sh.queue <- work:
		default:
			// Queue full: drop ALL queued samples and batches, preserve
			// control items, enqueue only the new group.
			if !r.rebalanceQueue(sh, work, dropAllSamples) {
				return 0, nil
			}
		}
		return int(n), nil
	}
}

// submitBatchAdmissionError classifies an initial SubmitBatch admission
// rejection without waiting for terminal settlement.
func (r *Runtime) submitBatchAdmissionError() error {
	if r.runtimeTerminalRequested() {
		return r.runtimeTerminalError()
	}
	return ErrRuntimeDraining
}

// submitBatchBlockedError classifies either blocked-wait failure wake from
// published state, independent of which select case won.
func (r *Runtime) submitBatchBlockedError(ctx context.Context) error {
	if r.runtimeTerminalRequested() {
		return r.runtimeTerminalError()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return ErrRuntimeDraining
}

func submitBatchContextError(err error) bool {
	return !errors.Is(err, ErrRuntimeWorkerTerminal) &&
		(errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded))
}

// dropBatchGroup discards a group whose samples were never handed to a shard
// worker: reports SampleDropped per sample when metric is true (matching
// Submit, which reports the ctx-cancel and DropNewest paths but not the
// drain path) and returns the buffer to the shard's free list. The caller is
// responsible for any inFlight rollback (none is needed for groups that were
// never counted).
func (r *Runtime) dropBatchGroup(sh *shard, g *sampleBatch, metric bool) {
	defer sh.releaseBatch(g)
	if metric {
		for i := range g.items {
			r.metrics.SampleDropped(g.items[i].ID, DropReasonBackpressure)
		}
	}
}

// dropCountedBatchGroup settles a producer-owned group after its inFlight
// reservation was made. Buffer clearing/release completes before the exact
// decrement even if a producer-side MetricsCollector panics.
func (r *Runtime) dropCountedBatchGroup(sh *shard, g *sampleBatch, metric bool) {
	n := int64(len(g.items))
	defer sh.inFlight.Add(-n)
	r.dropBatchGroup(sh, g, metric)
}

// handleBatch processes one shardWorkBatch item on the shard goroutine:
// every sample in the group runs through the same per-sample path as
// shardWorkSample (handleSample — config load, getOrCreate, Machine.Update,
// sink, snapshot enqueue, per-sample panic recovery), in group order.
//
// Ordering: SubmitBatch appends same-stream samples to the group in batch
// order and this loop preserves it, so per-stream ordering holds end-to-end.
//
// Bookkeeping order is load-bearing for the alloc gates: the group buffer is
// released BEFORE inFlight is decremented, so once WaitForIdle observes the
// shard idle the buffer is guaranteed to be back on the free list and the
// next SubmitBatch reuses it instead of allocating.
func (r *Runtime) handleBatch(sh *shard, b *sampleBatch, log *slog.Logger) {
	for i := range b.items {
		r.handleSample(sh, b.items[i].ID, b.items[i].Sample, ObservationKnown, log)
	}
	n := int64(len(b.items))
	sh.releaseBatch(b)
	sh.inFlight.Add(-n)
}
