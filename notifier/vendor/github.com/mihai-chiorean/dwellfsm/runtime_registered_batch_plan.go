package dwellfsm

import (
	"errors"
	"fmt"
	"math/bits"
	"unsafe"
)

// MaxRegisteredBatchItems is the largest ordered handle layout accepted by
// PrepareRegisteredBatch. The bound keeps every copied caller index and group
// offset representable as uint16 and caps detached plan metadata below 128 KiB.
const MaxRegisteredBatchItems = registeredBatchMaxItems

const registeredBatchPlanMaxRetainedBytes = 128 << 10

var (
	// ErrInvalidRegisteredBatch identifies malformed registered-batch input.
	// PrepareRegisteredBatch returns it for a nil Runtime or an empty layout.
	// SubmitRegisteredBatch returns it for a nil Runtime, context, or plan; a
	// sample/disposition length mismatch; or an invalid opaque plan structure.
	// Submission structural failures happen before admission and leave the
	// caller's disposition buffer untouched. Empty plans are deliberately not a
	// post-Drain no-op escape hatch.
	ErrInvalidRegisteredBatch = errors.New("dwellfsm: invalid registered batch")
	// ErrRegisteredBatchTooLarge identifies a layout above
	// MaxRegisteredBatchItems.
	ErrRegisteredBatchTooLarge = errors.New("dwellfsm: registered batch too large")
)

// registeredBatchPlanEntry is group ordered. It intentionally contains only
// detached numeric values: no Runtime, page, slot, registration, Machine, or
// caller-slice pointer can be retained by a plan.
type registeredBatchPlanEntry struct {
	handle StreamHandle
	input  uint16
}

// registeredBatchPlanGroup describes one first-touch-ordered internal route.
// Shard indexes remain opaque and are revalidated against live registrations
// before later dispatch can copy a sample.
type registeredBatchPlanGroup struct {
	shardIndex uint32
	start      uint16
	count      uint16
}

// RegisteredBatchPlan is an immutable Runtime-local grouping plan prepared
// from an ordered list of StreamHandles. Its representation is deliberately
// opaque: callers can observe only the original item count through Len.
//
// A plan copies the numeric handles and retains no reference to the input
// slice. It contains no Runtime, registration, or Machine pointer, does not
// keep state resident, remains valid across Machine TTL detachment, and must
// not be persisted. Explicit owner release or Forget makes the affected
// stored generation stale; a replacement registration after that invalidation
// receives a new generation, which later dispatch must not follow. Repeating a
// live same-owner registration is idempotent and leaves the handle unchanged.
type RegisteredBatchPlan struct {
	entries []registeredBatchPlanEntry
	groups  []registeredBatchPlanGroup
	scope   uint32
}

// Len reports the number of positions in the original ordered handle list. A
// nil plan has length zero.
func (p *RegisteredBatchPlan) Len() int {
	if p == nil {
		return 0
	}
	return len(p.entries)
}

type registeredBatchPlanBuildEntry struct {
	handle StreamHandle
	group  uint16
	input  uint16
}

type registeredBatchPlanSizing struct {
	itemCount     int
	groupCapacity int
	hashSlots     int
	retainedBytes uint64
}

// registeredBatchPlanSize validates every public and representation bound
// before PrepareRegisteredBatch allocates construction or retained storage.
func registeredBatchPlanSize(itemCount, shardCount int) (registeredBatchPlanSizing, error) {
	if itemCount < 1 {
		return registeredBatchPlanSizing{}, ErrInvalidRegisteredBatch
	}
	if itemCount > MaxRegisteredBatchItems {
		return registeredBatchPlanSizing{}, fmt.Errorf(
			"%w: got %d handles, maximum is %d",
			ErrRegisteredBatchTooLarge, itemCount, MaxRegisteredBatchItems,
		)
	}
	if shardCount < 1 {
		return registeredBatchPlanSizing{}, fmt.Errorf(
			"%w: Runtime has no shard routes", ErrRegistrationInvariant,
		)
	}

	groupCapacity := itemCount
	if shardCount < groupCapacity {
		groupCapacity = shardCount
	}
	// Keep the open-addressed construction table at <= 50% occupancy. The
	// public item bound makes this at most 8,192 uint16 cells.
	hashSlots := 1 << bits.Len(uint(groupCapacity*2-1))

	entryBytes, ok := checkedMul64(uint64(itemCount), uint64(unsafe.Sizeof(registeredBatchPlanEntry{})))
	if !ok {
		return registeredBatchPlanSizing{}, ErrRegisteredBatchTooLarge
	}
	groupBytes, ok := checkedMul64(uint64(groupCapacity), uint64(unsafe.Sizeof(registeredBatchPlanGroup{})))
	if !ok {
		return registeredBatchPlanSizing{}, ErrRegisteredBatchTooLarge
	}
	retainedBytes, ok := checkedAdd64(uint64(unsafe.Sizeof(RegisteredBatchPlan{})), entryBytes)
	if !ok {
		return registeredBatchPlanSizing{}, ErrRegisteredBatchTooLarge
	}
	retainedBytes, ok = checkedAdd64(retainedBytes, groupBytes)
	if !ok || retainedBytes > registeredBatchPlanMaxRetainedBytes {
		return registeredBatchPlanSizing{}, fmt.Errorf(
			"%w: detached metadata requires %d bytes, maximum is %d",
			ErrRegisteredBatchTooLarge, retainedBytes, registeredBatchPlanMaxRetainedBytes,
		)
	}

	// Validate transient construction byte products as well. These values are
	// not retained by the plan, but no allocation may be reached through a
	// wrapped size calculation.
	if _, ok := checkedMul64(uint64(itemCount), uint64(unsafe.Sizeof(registeredBatchPlanBuildEntry{}))); !ok {
		return registeredBatchPlanSizing{}, ErrRegisteredBatchTooLarge
	}
	if _, ok := checkedMul64(uint64(hashSlots), uint64(unsafe.Sizeof(uint16(0)))); !ok {
		return registeredBatchPlanSizing{}, ErrRegisteredBatchTooLarge
	}

	return registeredBatchPlanSizing{
		itemCount:     itemCount,
		groupCapacity: groupCapacity,
		hashSlots:     hashSlots,
		retainedBytes: retainedBytes,
	}, nil
}

// PrepareRegisteredBatch validates and copies an ordered handle layout into an
// immutable opaque plan. Duplicate handles are legal and preserve their input
// order. Internal route groups are ordered by the first input position that
// touches each route; no shard identifier is exposed.
//
// Preparation participates in the Runtime admission barrier. After bounded
// structural validation, it fails with ErrRuntimeDraining once Drain or
// terminal settlement begins. It is not atomic with a later Forget or owner
// release: success proves that each handle was live when resolved, while later
// dispatch must revalidate every stored generation. The caller may mutate or
// discard handles after return; the slice and its backing array are never
// retained.
func (r *Runtime) PrepareRegisteredBatch(handles []StreamHandle) (*RegisteredBatchPlan, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil Runtime", ErrInvalidRegisteredBatch)
	}
	sizing, err := registeredBatchPlanSize(len(handles), len(r.shards))
	if err != nil {
		return nil, err
	}
	if !r.beginAdmission() {
		return nil, ErrRuntimeDraining
	}
	defer r.endAdmission()

	build := make([]registeredBatchPlanBuildEntry, sizing.itemCount)
	groups := make([]registeredBatchPlanGroup, 0, sizing.groupCapacity)
	groupTable := make([]uint16, sizing.hashSlots)
	mask := uint32(sizing.hashSlots - 1)
	scope := r.handleScope.Load()

	for input, handle := range handles {
		reg, resolveErr := r.resolveRegistration(handle)
		if resolveErr != nil {
			return nil, fmt.Errorf("dwellfsm: PrepareRegisteredBatch: handle[%d]: %w", input, resolveErr)
		}
		shardIndex, routeErr := r.registeredBatchRoute(reg)
		if routeErr != nil {
			r.markRuntimeTerminal(routeErr)
			return nil, routeErr
		}

		position := registeredBatchPlanRouteHash(shardIndex) & mask
		var groupIndex uint16
		for probes := 0; probes < len(groupTable); probes++ {
			code := groupTable[position]
			if code == 0 {
				if len(groups) >= sizing.groupCapacity {
					cause := fmt.Errorf("%w: prepared route count exceeds checked group capacity", ErrRegistrationInvariant)
					r.markRuntimeTerminal(cause)
					return nil, cause
				}
				groupIndex = uint16(len(groups))
				groups = append(groups, registeredBatchPlanGroup{shardIndex: shardIndex})
				groupTable[position] = groupIndex + 1
				break
			}
			candidate := code - 1
			if groups[candidate].shardIndex == shardIndex {
				groupIndex = candidate
				break
			}
			position = (position + 1) & mask
			if probes == len(groupTable)-1 {
				cause := fmt.Errorf("%w: prepared route table has no free cell", ErrRegistrationInvariant)
				r.markRuntimeTerminal(cause)
				return nil, cause
			}
		}

		if groups[groupIndex].count == ^uint16(0) {
			cause := fmt.Errorf("%w: prepared route count overflow", ErrRegistrationInvariant)
			r.markRuntimeTerminal(cause)
			return nil, cause
		}
		groups[groupIndex].count++
		build[input] = registeredBatchPlanBuildEntry{
			handle: handle,
			group:  groupIndex,
			input:  uint16(input),
		}
	}

	var next uint32
	for i := range groups {
		groups[i].start = uint16(next)
		next += uint32(groups[i].count)
	}
	if next != uint32(sizing.itemCount) {
		cause := fmt.Errorf("%w: prepared group counts cover %d of %d entries", ErrRegistrationInvariant, next, sizing.itemCount)
		r.markRuntimeTerminal(cause)
		return nil, cause
	}

	entries := make([]registeredBatchPlanEntry, sizing.itemCount)
	clear(groupTable[:len(groups)]) // reuse the construction table as cursors
	for _, source := range build {
		groupIndex := int(source.group)
		cursor := groupTable[groupIndex]
		group := groups[groupIndex]
		if cursor >= group.count {
			cause := fmt.Errorf("%w: prepared group cursor exceeds count", ErrRegistrationInvariant)
			r.markRuntimeTerminal(cause)
			return nil, cause
		}
		target := uint32(group.start) + uint32(cursor)
		entries[target] = registeredBatchPlanEntry{handle: source.handle, input: source.input}
		groupTable[groupIndex] = cursor + 1
	}

	return &RegisteredBatchPlan{entries: entries, groups: groups, scope: scope}, nil
}

func registeredBatchPlanRouteHash(shardIndex uint32) uint32 {
	value := shardIndex * 0x9e3779b1
	return value ^ value>>16
}

// registeredBatchRoute converts one live immutable registration route to the
// detached numeric plan representation. A disagreement is terminal because a
// later plan must never route through corrupt topology metadata.
func (r *Runtime) registeredBatchRoute(reg *streamRegistration) (uint32, error) {
	if reg == nil || reg.shard == nil || reg.shard.index < 0 || reg.shard.index >= len(r.shards) || r.shards[reg.shard.index] != reg.shard {
		return 0, fmt.Errorf("%w: registered batch route disagrees with Runtime topology", ErrRegistrationInvariant)
	}
	if uint64(reg.shard.index) > uint64(^uint32(0)) {
		return 0, fmt.Errorf("%w: registered batch route index exceeds uint32", ErrRegistrationInvariant)
	}
	return uint32(reg.shard.index), nil
}

// resolveRegisteredBatchPlanEntry is the lifecycle boundary later dispatch
// uses for each copied numeric expectation. It follows neither cached pointers
// nor a replacement generation.
func (r *Runtime) resolveRegisteredBatchPlanEntry(group registeredBatchPlanGroup, entry registeredBatchPlanEntry) (*streamRegistration, error) {
	reg, err := r.resolveRegistration(entry.handle)
	if err != nil {
		return nil, err
	}
	shardIndex, err := r.registeredBatchRoute(reg)
	if err != nil {
		r.markRuntimeTerminal(err)
		return nil, err
	}
	if shardIndex != group.shardIndex {
		cause := fmt.Errorf("%w: registered batch cached route changed", ErrRegistrationInvariant)
		r.markRuntimeTerminal(cause)
		return nil, cause
	}
	return reg, nil
}
