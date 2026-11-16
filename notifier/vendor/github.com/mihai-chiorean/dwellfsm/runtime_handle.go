package dwellfsm

import (
	"context"
	"errors"
	"fmt"
	"hash/maphash"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"
)

// StreamHandle is an opaque Runtime-local numeric reference to a registered
// stream identity. Registration does not create or pin a Machine. A handle
// remains valid across idle/TTL Machine eviction and becomes stale only after
// explicit Forget, ForgetHandle, or owner release. After Runtime shutdown the
// Runtime and all bound handles are unusable; operations return a draining or
// terminal error rather than promising ErrStaleStreamHandle.
//
// Handles must not be persisted. The encoding is deliberately opaque: 20 bits
// name a process-unique Runtime scope, 20 bits name a no-wrap slot generation,
// and 24 bits name a lazily materialized route slot. Zero is invalid.
type StreamHandle uint64

var (
	ErrInvalidStreamHandle  = errors.New("dwellfsm: invalid stream handle")
	ErrForeignStreamHandle  = errors.New("dwellfsm: foreign stream handle")
	ErrStaleStreamHandle    = errors.New("dwellfsm: stale stream handle")
	ErrStreamHandleCapacity = errors.New(
		"dwellfsm: stream registration capacity exhausted",
	)

	// ErrRuntimeDraining identifies a closed Runtime admission barrier. Most
	// producer and setup methods return this sentinel after either ordinary
	// Drain or terminal shutdown; method-specific documentation names any
	// stronger terminal-cause contract.
	ErrRuntimeDraining = errors.New("dwellfsm: runtime is draining")
	// ErrStreamRegistrationBusy means an identity is already owned by raw
	// process-lifetime registration or by a different RegistrationSet.
	ErrStreamRegistrationBusy = errors.New("dwellfsm: stream registration is owned by another lifecycle")
	// ErrRegistrationNotOwned means a set was asked to release a handle it
	// does not own (including an already-unregistered handle).
	ErrRegistrationNotOwned = errors.New("dwellfsm: stream registration is not owned by this set")
	// ErrRegistrationSetClosed identifies registration control attempted after
	// a set entered Close.
	ErrRegistrationSetClosed = errors.New("dwellfsm: registration set is closed")
	// ErrRuntimeWorkerTerminal identifies a Runtime-wide terminal worker state.
	// SubmitBatch and admitted controls can wrap this sentinel together with the
	// stored terminal cause as documented by those methods. Other methods may
	// expose only ErrRuntimeDraining when their initial admission is rejected.
	ErrRuntimeWorkerTerminal = errors.New("dwellfsm: runtime worker terminated")
	// ErrRegistrationInvariant identifies a disagreement between the owner
	// list, either owner-qualified index, and the active identity route. The
	// Runtime fails closed and must be drained.
	ErrRegistrationInvariant = errors.New("dwellfsm: registration invariant failure")
)

const (
	streamHandleSlotBits       = 24
	streamHandleGenerationBits = 20
	streamHandleScopeBits      = 20

	streamHandleSlotMask        = uint64(1<<streamHandleSlotBits) - 1
	streamHandleGenerationMask  = uint64(1<<streamHandleGenerationBits) - 1
	streamHandleScopeMask       = uint64(1<<streamHandleScopeBits) - 1
	streamHandleGenerationShift = streamHandleSlotBits
	streamHandleScopeShift      = streamHandleSlotBits + streamHandleGenerationBits
	streamHandleIndexBits       = 8
	streamHandleIndexMask       = uint32(1<<streamHandleIndexBits) - 1
)

type runtimeHandleScopeAllocator struct{ next atomic.Uint64 }

func (a *runtimeHandleScopeAllocator) allocate() (uint32, error) {
	for {
		current := a.next.Load()
		if current >= streamHandleScopeMask {
			return 0, fmt.Errorf("%w: all %d Runtime scopes have been consumed", ErrStreamHandleCapacity, streamHandleScopeMask)
		}
		if a.next.CompareAndSwap(current, current+1) {
			return uint32(current + 1), nil
		}
	}
}

var processRuntimeHandleScopes runtimeHandleScopeAllocator

// streamHandleSlot has a stable address for the Runtime lifetime. active is
// the producer/worker ABA boundary; all route publication stores it last.
type streamHandleSlot struct {
	active     atomic.Pointer[streamRegistration]
	generation uint32 // handleMu only; zero is never published
}

// The 24-bit slot index is resolved through a 256x256x256 lazy page table.
// Nodes never move or disappear, so steady handle resolution is lock-free.
type streamHandleRoot struct {
	branches [1 << streamHandleIndexBits]atomic.Pointer[streamHandleBranch]
}
type streamHandleBranch struct {
	pages [1 << streamHandleIndexBits]atomic.Pointer[streamHandlePage]
}
type streamHandlePage struct {
	slots [1 << streamHandleIndexBits]streamHandleSlot
}

type streamRegistrationStatus uint8

const (
	streamRegistrationActive streamRegistrationStatus = iota + 1
	streamRegistrationStale
)

// streamRegistration is immutable after slot.active publishes, except for
// machineState, which is read and written only by its shard worker, and the
// status/owner/claim lifecycle fields protected by handleMu. id/key share one
// exactly-sized backing. claim is a generation-checked arena locator, never a
// retained pointer into a reusable claim slot.
type streamRegistration struct {
	id           StreamID
	machineState *streamState
	handle       StreamHandle
	shard        *shard
	slot         *streamHandleSlot
	key          string
	owner        *RegistrationSet
	claim        registrationClaimRef
	slotIndex    uint32
	status       streamRegistrationStatus
}

type registrationIdentityKey struct {
	owner *RegistrationSet
	key   string
}

type registrationHandleKey struct {
	owner  *RegistrationSet
	handle StreamHandle
}

type registrationClaimLocator struct {
	ref        registrationClaimRef
	claim      *registrationClaim
	generation uint32
}

type registrationClaimIndexKind uint8

const (
	registrationClaimIdentityIndex registrationClaimIndexKind = iota
	registrationClaimHandleIndex

	registrationClaimPageBits      = 6
	registrationClaimPageSize      = 1 << registrationClaimPageBits
	registrationClaimDirectoryBits = 9
	registrationClaimDirectorySize = 1 << registrationClaimDirectoryBits
	registrationClaimIndexMinSize  = 8
)

// registrationClaimRef is both an arena locator and its ABA proof. The low
// word is the one-based arena slot; the high word is the no-wrap generation.
// Zero is the only empty owner-index bucket.
type registrationClaimRef uint64

type registrationClaimIndex struct {
	buckets []registrationClaimRef
	live    uint32
	kind    registrationClaimIndexKind
	seed    maphash.Seed
	seeded  bool
}

func makeRegistrationClaimRef(index, generation uint32) registrationClaimRef {
	if generation == 0 {
		return 0
	}
	return registrationClaimRef(uint64(generation)<<32 | uint64(index+1))
}

func (ref registrationClaimRef) parts() (index, generation uint32, ok bool) {
	code := uint32(ref)
	generation = uint32(uint64(ref) >> 32)
	if code == 0 || generation == 0 {
		return 0, 0, false
	}
	return code - 1, generation, true
}

func (index *registrationClaimIndex) keyHash(owner *RegistrationSet, key string, handle StreamHandle) uint64 {
	ownerHash := maphash.Comparable(index.seed, uintptr(unsafe.Pointer(owner)))
	if index.kind == registrationClaimIdentityIndex {
		return ownerHash ^ maphash.String(index.seed, key)
	}
	return ownerHash ^ maphash.Comparable(index.seed, handle)
}

func (index *registrationClaimIndex) claimHash(claim *registrationClaim) uint64 {
	if index.kind == registrationClaimIdentityIndex {
		return uint64(claim.identityHash)
	}
	return uint64(claim.handleHash)
}

func (index *registrationClaimIndex) validateClaimHash(claim *registrationClaim) error {
	if claim == nil || claim.reg == nil || uint32(index.claimHash(claim)) != uint32(index.keyHash(claim.owner, claim.reg.key, claim.reg.handle)) {
		return fmt.Errorf("%w: owner-index cached hash disagrees", ErrRegistrationInvariant)
	}
	return nil
}

func (index *registrationClaimIndex) validatePlacement(position int, claim *registrationClaim) error {
	mask := len(index.buckets) - 1
	ideal := int(index.claimHash(claim) & uint64(mask))
	for probe, steps := ideal, 0; probe != position; probe, steps = (probe+1)&mask, steps+1 {
		if steps >= len(index.buckets) || index.buckets[probe] == 0 {
			return fmt.Errorf("%w: owner-index locator is outside its probe cluster", ErrRegistrationInvariant)
		}
	}
	return nil
}

func (index *registrationClaimIndex) matches(claim *registrationClaim, owner *RegistrationSet, key string, handle StreamHandle) bool {
	if claim == nil || claim.owner != owner || claim.reg == nil {
		return false
	}
	if index.kind == registrationClaimIdentityIndex {
		return claim.reg.key == key
	}
	return claim.reg.handle == handle
}

func validRegistrationClaimIndexSize(size int) bool {
	return size >= registrationClaimIndexMinSize && size&(size-1) == 0
}

func registrationClaimIndexSize(live uint32) (int, error) {
	if live == 0 {
		return 0, nil
	}
	// At most 75% full. registrationCapacity is at most 2^24-1, so
	// required is bounded below 2^25, but keep all arithmetic checked.
	required := (uint64(live)*4 + 2) / 3
	size := uint64(registrationClaimIndexMinSize)
	for size < required {
		if size > uint64(int(^uint(0)>>1))/2 {
			return 0, fmt.Errorf("%w: owner-index size overflow", ErrStreamHandleCapacity)
		}
		size <<= 1
	}
	return int(size), nil
}

func (index *registrationClaimIndex) lookup(r *Runtime, owner *RegistrationSet, key string, handle StreamHandle) (registrationClaimLocator, bool, error) {
	if len(index.buckets) == 0 {
		if index.live != 0 {
			return registrationClaimLocator{}, false, fmt.Errorf("%w: owner-index header disagrees", ErrRegistrationInvariant)
		}
		return registrationClaimLocator{}, false, nil
	}
	if !index.seeded || !validRegistrationClaimIndexSize(len(index.buckets)) || index.live >= uint32(len(index.buckets)) {
		return registrationClaimLocator{}, false, fmt.Errorf("%w: owner-index header disagrees", ErrRegistrationInvariant)
	}
	hash := index.keyHash(owner, key, handle)
	position := int(hash & uint64(len(index.buckets)-1))
	for probes := 0; probes < len(index.buckets); probes++ {
		ref := index.buckets[position]
		if ref == 0 {
			return registrationClaimLocator{}, false, nil
		}
		if index.live == 0 {
			return registrationClaimLocator{}, false, fmt.Errorf("%w: owner-index header disagrees", ErrRegistrationInvariant)
		}
		claim, err := r.resolveRegistrationClaimRefLocked(ref)
		if err != nil {
			return registrationClaimLocator{}, false, err
		}
		if err := index.validateClaimHash(claim); err != nil {
			return registrationClaimLocator{}, false, err
		}
		if err := index.validatePlacement(position, claim); err != nil {
			return registrationClaimLocator{}, false, err
		}
		if index.matches(claim, owner, key, handle) {
			return registrationClaimLocator{ref: ref, claim: claim, generation: claim.generation}, true, nil
		}
		position = (position + 1) & (len(index.buckets) - 1)
	}
	return registrationClaimLocator{}, false, fmt.Errorf("%w: owner-index probe found no empty bucket", ErrRegistrationInvariant)
}

func (index *registrationClaimIndex) insertKnown(r *Runtime, ref registrationClaimRef) error {
	claim, err := r.resolveRegistrationClaimRefLocked(ref)
	if err != nil {
		return err
	}
	if err := index.validateClaimHash(claim); err != nil {
		return err
	}
	if len(index.buckets) == 0 || !index.seeded || !validRegistrationClaimIndexSize(len(index.buckets)) ||
		index.live >= uint32(len(index.buckets)) {
		return fmt.Errorf("%w: owner-index insert table is invalid", ErrRegistrationInvariant)
	}
	position := int(index.claimHash(claim) & uint64(len(index.buckets)-1))
	for probes := 0; probes < len(index.buckets); probes++ {
		current := index.buckets[position]
		if current == 0 {
			index.buckets[position] = ref
			index.live++
			return nil
		}
		if current == ref {
			return fmt.Errorf("%w: owner-index contains a duplicate claim", ErrRegistrationInvariant)
		}
		other, resolveErr := r.resolveRegistrationClaimRefLocked(current)
		if resolveErr != nil {
			return resolveErr
		}
		if hashErr := index.validateClaimHash(other); hashErr != nil {
			return hashErr
		}
		if placementErr := index.validatePlacement(position, other); placementErr != nil {
			return placementErr
		}
		if index.matches(other, claim.owner, claim.reg.key, claim.reg.handle) {
			return fmt.Errorf("%w: owner-index key names two claims", ErrRegistrationInvariant)
		}
		position = (position + 1) & (len(index.buckets) - 1)
	}
	return fmt.Errorf("%w: owner-index insert found no free bucket", ErrRegistrationInvariant)
}

func (index *registrationClaimIndex) insert(r *Runtime, claim *registrationClaim) error {
	if claim == nil || claim.reg == nil || claim.generation == 0 || len(index.buckets) == 0 {
		return fmt.Errorf("%w: owner-index insert claim is invalid", ErrRegistrationInvariant)
	}
	if err := index.validateClaimHash(claim); err != nil {
		return err
	}
	ref, err := r.registrationClaimRefLocked(claim)
	if err != nil {
		return err
	}
	existing, ok, err := index.lookup(r, claim.owner, claim.reg.key, claim.reg.handle)
	if err != nil {
		return err
	}
	if ok {
		if existing.ref == ref {
			return nil
		}
		return fmt.Errorf("%w: owner-index key already names another claim", ErrRegistrationInvariant)
	}
	return index.insertKnown(r, ref)
}

func registrationProbeDistance(mask, ideal, position int) int {
	return (position - ideal) & mask
}

func (index *registrationClaimIndex) prepareDelete(r *Runtime, owner *RegistrationSet, key string, handle StreamHandle, claim *registrationClaim) (int, error) {
	if len(index.buckets) == 0 || index.live == 0 || !index.seeded ||
		!validRegistrationClaimIndexSize(len(index.buckets)) || index.live >= uint32(len(index.buckets)) {
		return -1, fmt.Errorf("%w: owner-index delete found no table", ErrRegistrationInvariant)
	}
	hash := index.keyHash(owner, key, handle)
	mask := len(index.buckets) - 1
	position := int(hash & uint64(mask))
	target := -1
	for probes := 0; probes < len(index.buckets); probes++ {
		ref := index.buckets[position]
		if ref == 0 {
			return -1, fmt.Errorf("%w: owner-index delete target is absent", ErrRegistrationInvariant)
		}
		current, err := r.resolveRegistrationClaimRefLocked(ref)
		if err != nil {
			return -1, err
		}
		if err := index.validateClaimHash(current); err != nil {
			return -1, err
		}
		if err := index.validatePlacement(position, current); err != nil {
			return -1, err
		}
		if current == claim && index.matches(current, owner, key, handle) {
			target = position
			break
		}
		position = (position + 1) & mask
	}
	if target < 0 {
		return -1, fmt.Errorf("%w: owner-index delete lost target", ErrRegistrationInvariant)
	}

	// Validation pass: no table mutation occurs until every entry in the
	// affected forward cluster has a current arena generation and valid key.
	for scan, probes := (target+1)&mask, 0; ; scan, probes = (scan+1)&mask, probes+1 {
		if probes >= len(index.buckets) {
			return -1, fmt.Errorf("%w: owner-index delete cluster has no empty bucket", ErrRegistrationInvariant)
		}
		ref := index.buckets[scan]
		if ref == 0 {
			break
		}
		current, err := r.resolveRegistrationClaimRefLocked(ref)
		if err != nil {
			return -1, err
		}
		if current == claim {
			return -1, fmt.Errorf("%w: owner-index delete suffix repeats target", ErrRegistrationInvariant)
		}
		if err := index.validateClaimHash(current); err != nil {
			return -1, err
		}
		if err := index.validatePlacement(scan, current); err != nil {
			return -1, err
		}
	}
	return target, nil
}

func (index *registrationClaimIndex) delete(r *Runtime, owner *RegistrationSet, key string, handle StreamHandle, claim *registrationClaim) error {
	target, err := index.prepareDelete(r, owner, key, handle, claim)
	if err != nil {
		return err
	}
	index.deletePrepared(r, target)
	return nil
}

// deletePrepared commits a deletion whose complete forward cluster was
// validated by prepareDelete while handleMu remained held. The helper cannot
// fail: every arena reference and placement read below was proved by that
// validation pass, and no concurrent index mutation can intervene.
func (index *registrationClaimIndex) deletePrepared(r *Runtime, target int) {
	mask := len(index.buckets) - 1

	hole := target
	for scan := (target + 1) & mask; index.buckets[scan] != 0; scan = (scan + 1) & mask {
		ref := index.buckets[scan]
		current, _ := r.resolveRegistrationClaimRefLocked(ref) // proved above under handleMu
		ideal := int(index.claimHash(current) & uint64(mask))
		if registrationProbeDistance(mask, ideal, hole) < registrationProbeDistance(mask, ideal, scan) {
			index.buckets[hole] = ref
			hole = scan
		}
	}
	index.buckets[hole] = 0
	index.live--
}

// insertPrepared commits a new claim reference after lookup proved the key
// absent and prepareDelete proved the complete old delete suffix. Deletion
// cannot fill an empty bucket, so the new probe retains a reachable empty slot;
// no fallible validation remains after the old reference is removed.
func (index *registrationClaimIndex) insertPrepared(ref registrationClaimRef, hash uint32) {
	mask := len(index.buckets) - 1
	position := int(uint64(hash) & uint64(mask))
	for index.buckets[position] != 0 {
		position = (position + 1) & mask
	}
	index.buckets[position] = ref
	index.live++
}

func (index *registrationClaimIndex) each(r *Runtime, fn func(registrationClaimLocator) error) error {
	seen := uint32(0)
	for _, ref := range index.buckets {
		if ref == 0 {
			continue
		}
		claim, err := r.resolveRegistrationClaimRefLocked(ref)
		if err != nil {
			return err
		}
		seen++
		if err := fn(registrationClaimLocator{ref: ref, claim: claim, generation: claim.generation}); err != nil {
			return err
		}
	}
	if seen != index.live {
		return fmt.Errorf("%w: owner-index live count disagrees", ErrRegistrationInvariant)
	}
	return nil
}

func (index *registrationClaimIndex) len() int { return int(index.live) }

func (index *registrationClaimIndex) rebuilt(r *Runtime, size int) (registrationClaimIndex, error) {
	if !validRegistrationClaimIndexSize(size) || !index.seeded {
		return registrationClaimIndex{}, fmt.Errorf("%w: owner-index rebuild target is invalid", ErrRegistrationInvariant)
	}
	rebuilt := registrationClaimIndex{
		buckets: make([]registrationClaimRef, size),
		kind:    index.kind,
		seed:    index.seed,
		seeded:  true,
	}
	for _, ref := range index.buckets {
		if ref == 0 {
			continue
		}
		if err := rebuilt.insertKnown(r, ref); err != nil {
			return registrationClaimIndex{}, err
		}
	}
	if rebuilt.live != index.live {
		return registrationClaimIndex{}, fmt.Errorf("%w: owner-index rebuild count disagrees", ErrRegistrationInvariant)
	}
	return rebuilt, nil
}

type registrationClaim struct {
	reg            *streamRegistration
	owner          *RegistrationSet
	ordinal        uint64
	identityHash   uint32 // low seeded owner+identity hash; indexes use <=25 bits
	handleHash     uint32 // low seeded owner+handle hash; reactivation updates it
	prev           uint32 // one-based arena index; zero is nil
	next           uint32 // one-based owner-list arena index; zero is nil
	arenaIndex     uint32
	generation     uint32
	closeProof     uint32 // reserved zero Close-proof sentinel; registration locks
	listed         bool
	tombstone      bool
	releaseSettled bool // one in-flight owner control; synchronized by group.done
}

type registrationClaimPage [registrationClaimPageSize]registrationClaim
type registrationClaimDirectory [registrationClaimDirectorySize]*registrationClaimPage
type registrationClaimRoot [registrationClaimDirectorySize]*registrationClaimDirectory

// registrationClaimReservation records enough allocator state to make a
// failed, unpublished registration invisible. The owner ordinal is still
// deliberately burned, but neither a reusable generation nor arena high-water
// is consumed before the route publication boundary.
type registrationClaimReservation struct {
	claim            *registrationClaim
	prior            registrationClaim
	freePreparation  registrationFreeSetPreparation
	fromFree         bool
	createdRoot      bool
	createdDirectory bool
	createdPage      bool
}

type routeReservation struct {
	freePreparation registrationFreeSetPreparation
	newSlot         bool
}

type registrationSetState uint8

const (
	registrationSetOpen registrationSetState = iota
	registrationSetClosing
	registrationSetClosed
	registrationSetClosedTerminalRetained
)

// RegistrationSet owns a bounded group of Runtime registrations. It is safe
// for concurrent cold-path use and must not be copied. Close is idempotent and
// invalidates owned routes without evicting their resident Machines.
type RegistrationSet struct {
	_ noCopy

	mu      sync.Mutex
	runtime *Runtime
	head    uint32 // one-based claim arena index; zero is nil
	tail    uint32 // one-based claim arena index; zero is nil
	state   registrationSetState
	result  error

	claimCount       uint64
	identityEntries  uint64
	handleEntries    uint64
	nextOrdinal      uint64
	terminalReported bool
}

type noCopy struct{}

func (*noCopy) Lock()   {}
func (*noCopy) Unlock() {}

type registrationReleaseGroup struct {
	once                      sync.Once
	done                      chan struct{}
	plan                      *registrationReleasePlan
	shard                     *shard
	claims                    []*registrationClaim
	validationIndex           uint32
	validationGroups          uint32
	validationActiveRoutes    uint32
	validationDetachedRoutes  uint32
	validationIdentityBuckets uint32
	validationHandleBuckets   uint32
	commitClaimsRetired       uint32
	commitClaimsFreed         uint32
	commitHandleSlotsRetired  uint32
	commitHandleSlotsFreed    uint32
	commitReleased            uint32
	commitDetachedReleased    uint32
	commitTombstonesReleased  uint32
	validationOK              bool
	commitOK                  bool
}

type registrationReleaseMode uint8

const (
	// registrationReleaseSkip is deliberately the zero value. A Close that
	// cannot finish its post-barrier proof can unblock workers without letting
	// them mutate routes that were not proved safe to release.
	registrationReleaseSkip registrationReleaseMode = iota
	registrationReleaseNormal
	registrationReleaseExclusiveValidate
	registrationReleaseExclusiveCommitted
)

type registrationAllocatorProof struct {
	validated       bool
	claimFreeEmpty  bool
	handleFreeEmpty bool
}

// registrationReleasePlan is shared by every shard control published by one
// Close. A worker signals ready only after all earlier work on that shard is
// complete, then waits for proceed. Closing proceed publishes mode to every
// worker without another lock or one channel per shard.
type registrationReleasePlan struct {
	proceed            chan struct{}
	finish             chan struct{}
	ready              chan struct{}
	validated          chan struct{}
	done               chan struct{}
	readyRemaining     atomic.Uint32
	validatedRemaining atomic.Uint32
	doneRemaining      atomic.Uint32
	mode               registrationReleaseMode
	finalMode          registrationReleaseMode
	owner              *RegistrationSet
	claimFreeEmpty     bool
	handleFreeEmpty    bool
}

func (r *Runtime) prepareRegistrationAllocatorProofLocked() (registrationAllocatorProof, error) {
	if err := r.validateClaimAllocatorConservationLocked(); err != nil {
		return registrationAllocatorProof{}, err
	}
	if err := r.validateRouteAllocatorConservationLocked(); err != nil {
		return registrationAllocatorProof{}, err
	}
	claimFreeEmpty, err := r.claimFree.certifyPhysicallyEmptyLocked(r.claimSlotsCreated)
	if err != nil {
		return registrationAllocatorProof{}, err
	}
	handleFreeEmpty, err := r.handleFree.certifyPhysicallyEmptyLocked(r.handleSlotsCreated)
	if err != nil {
		return registrationAllocatorProof{}, err
	}
	return registrationAllocatorProof{
		validated: true, claimFreeEmpty: claimFreeEmpty, handleFreeEmpty: handleFreeEmpty,
	}, nil
}

func (plan *registrationReleasePlan) signalReady() {
	if plan.readyRemaining.Add(^uint32(0)) == 0 {
		close(plan.ready)
	}
}

func (plan *registrationReleasePlan) signalValidated() {
	if plan.validatedRemaining.Add(^uint32(0)) == 0 {
		close(plan.validated)
	}
}

func (plan *registrationReleasePlan) signalDone() {
	if plan.doneRemaining.Add(^uint32(0)) == 0 {
		close(plan.done)
	}
}

func (group *registrationReleaseGroup) complete() {
	group.once.Do(func() {
		if group.plan != nil {
			group.plan.signalDone()
			return
		}
		close(group.done)
	})
}

func registrationClaimCode(index uint32) uint32 { return index + 1 }

func registrationClaimIndexes(index uint32) (rootIndex, directoryIndex, pageIndex uint32) {
	page := index >> registrationClaimPageBits
	return page >> registrationClaimDirectoryBits,
		page & (registrationClaimDirectorySize - 1),
		index & (registrationClaimPageSize - 1)
}

func (r *Runtime) registrationClaimAtLocked(index uint32) (*registrationClaim, bool) {
	if index >= r.claimSlotsCreated || r.registrationClaims == nil {
		return nil, false
	}
	rootIndex, directoryIndex, pageIndex := registrationClaimIndexes(index)
	if rootIndex >= registrationClaimDirectorySize {
		return nil, false
	}
	directory := r.registrationClaims[rootIndex]
	if directory == nil || directory[directoryIndex] == nil {
		return nil, false
	}
	return &directory[directoryIndex][pageIndex], true
}

func (r *Runtime) registrationClaimByCodeLocked(code uint32) (*registrationClaim, bool) {
	if code == 0 {
		return nil, false
	}
	return r.registrationClaimAtLocked(code - 1)
}

func (r *Runtime) ensureRegistrationClaimAtLocked(index uint32) *registrationClaim {
	if r.registrationClaims == nil {
		r.registrationClaims = new(registrationClaimRoot)
	}
	rootIndex, directoryIndex, pageIndex := registrationClaimIndexes(index)
	if r.registrationClaims[rootIndex] == nil {
		r.registrationClaims[rootIndex] = new(registrationClaimDirectory)
	}
	directory := r.registrationClaims[rootIndex]
	if directory[directoryIndex] == nil {
		directory[directoryIndex] = new(registrationClaimPage)
	}
	return &directory[directoryIndex][pageIndex]
}

func (r *Runtime) registrationClaimRefLocked(claim *registrationClaim) (registrationClaimRef, error) {
	if claim == nil || claim.generation == 0 || claim.generation == ^uint32(0) ||
		claim.arenaIndex >= r.claimSlotsCreated || claim.arenaIndex >= r.registrationCapacity {
		return 0, fmt.Errorf("%w: claim arena metadata disagrees", ErrRegistrationInvariant)
	}
	stored, ok := r.registrationClaimAtLocked(claim.arenaIndex)
	if !ok || stored != claim {
		return 0, fmt.Errorf("%w: claim is not in its arena slot", ErrRegistrationInvariant)
	}
	return makeRegistrationClaimRef(claim.arenaIndex, claim.generation), nil
}

func (r *Runtime) resolveRegistrationClaimRefLocked(ref registrationClaimRef) (*registrationClaim, error) {
	index, generation, ok := ref.parts()
	if !ok || index >= r.registrationCapacity || index >= r.claimSlotsCreated {
		return nil, fmt.Errorf("%w: owner-index claim locator is out of bounds", ErrRegistrationInvariant)
	}
	claim, exists := r.registrationClaimAtLocked(index)
	if !exists || claim.arenaIndex != index || claim.generation != generation || generation == ^uint32(0) ||
		!claim.listed || claim.owner == nil || claim.reg == nil {
		return nil, fmt.Errorf("%w: owner-index claim generation/state disagrees", ErrRegistrationInvariant)
	}
	return claim, nil
}

// validateClaimAllocatorConservationLocked proves the stable claim partition
// without walking the free set. Unpublished reservations are transient under
// handleMu and must be published or rolled back before this gate is called.
func (r *Runtime) validateClaimAllocatorConservationLocked() error {
	return r.claimFree.validateConservationLocked(
		r.claimSlotsCreated, r.claimsLive, r.claimSlotsRetired, r.registrationCapacity,
	)
}

func (r *Runtime) reserveRegistrationClaimLocked() (registrationClaimReservation, error) {
	if err := r.validateClaimAllocatorConservationLocked(); err != nil {
		return registrationClaimReservation{}, err
	}
	if index, reusable, err := r.claimFree.peekLocked(r.claimSlotsCreated); err != nil {
		return registrationClaimReservation{}, err
	} else if reusable {
		claim, ok := r.registrationClaimAtLocked(index)
		if !ok || claim.arenaIndex != index || claim.generation == 0 || claim.generation == ^uint32(0) ||
			claim.listed || claim.owner != nil || claim.reg != nil || claim.prev != 0 || claim.next != 0 ||
			claim.ordinal != 0 || claim.tombstone || claim.releaseSettled {
			return registrationClaimReservation{}, fmt.Errorf("%w: reusable claim metadata disagrees", ErrRegistrationInvariant)
		}
		reservation := registrationClaimReservation{claim: claim, prior: *claim, fromFree: true}
		if err := r.claimFree.removeLocked(index); err != nil {
			return registrationClaimReservation{}, err
		}
		return reservation, nil
	}
	if r.claimSlotsCreated >= r.registrationCapacity {
		return registrationClaimReservation{}, fmt.Errorf("%w: Runtime reached its %d-claim arena limit", ErrStreamHandleCapacity, r.registrationCapacity)
	}
	index := r.claimSlotsCreated
	rootIndex, directoryIndex, _ := registrationClaimIndexes(index)
	createdRoot := r.registrationClaims == nil
	createdDirectory := createdRoot || r.registrationClaims[rootIndex] == nil
	createdPage := createdDirectory || r.registrationClaims[rootIndex][directoryIndex] == nil
	claim := r.ensureRegistrationClaimAtLocked(index)
	if claim.reg != nil || claim.owner != nil || claim.ordinal != 0 || claim.prev != 0 || claim.next != 0 ||
		claim.arenaIndex != 0 || claim.generation != 0 || claim.listed || claim.tombstone || claim.releaseSettled {
		return registrationClaimReservation{}, fmt.Errorf("%w: new claim arena slot is not pristine", ErrRegistrationInvariant)
	}
	claim.arenaIndex = index
	claim.generation = 1
	freePreparation, err := r.claimFree.prepareReservationLocked(index)
	if err != nil {
		*claim = registrationClaim{}
		return registrationClaimReservation{}, err
	}
	r.claimSlotsCreated++
	return registrationClaimReservation{
		claim: claim, freePreparation: freePreparation, createdRoot: createdRoot,
		createdDirectory: createdDirectory, createdPage: createdPage,
	}, nil
}

func (r *Runtime) allocateRegistrationClaimLocked() (*registrationClaim, error) {
	reservation, err := r.reserveRegistrationClaimLocked()
	return reservation.claim, err
}

func (r *Runtime) rollbackRegistrationClaimReservationLocked(reservation registrationClaimReservation) error {
	claim := reservation.claim
	if claim == nil {
		return fmt.Errorf("%w: nil unpublished claim reservation", ErrRegistrationInvariant)
	}
	if reservation.fromFree {
		if claim.arenaIndex != reservation.prior.arenaIndex || claim.generation != reservation.prior.generation ||
			r.claimFree.contains(claim.arenaIndex) {
			return fmt.Errorf("%w: reused claim rollback metadata disagrees", ErrRegistrationInvariant)
		}
		if claim.reg != nil {
			ref := makeRegistrationClaimRef(claim.arenaIndex, claim.generation)
			if claim.reg.claim != ref {
				return fmt.Errorf("%w: reused claim rollback route locator disagrees", ErrRegistrationInvariant)
			}
			claim.reg.claim = 0
			claim.reg.owner = nil
		}
		*claim = reservation.prior
		if err := r.claimFree.addLocked(claim.arenaIndex); err != nil {
			return err
		}
		return r.validateClaimAllocatorConservationLocked()
	}
	index := claim.arenaIndex
	if r.claimSlotsCreated == 0 || index+1 != r.claimSlotsCreated || claim.generation != 1 {
		return fmt.Errorf("%w: new claim rollback does not name the allocation tail", ErrRegistrationInvariant)
	}
	rootIndex, directoryIndex, _ := registrationClaimIndexes(index)
	if r.registrationClaims == nil || r.registrationClaims[rootIndex] == nil ||
		r.registrationClaims[rootIndex][directoryIndex] == nil {
		return fmt.Errorf("%w: new claim rollback lost materialized arena path", ErrRegistrationInvariant)
	}
	if claim.reg != nil {
		ref := makeRegistrationClaimRef(index, claim.generation)
		if claim.reg.claim != ref {
			return fmt.Errorf("%w: new claim rollback route locator disagrees", ErrRegistrationInvariant)
		}
		claim.reg.claim = 0
		claim.reg.owner = nil
	}
	*claim = registrationClaim{}
	r.claimSlotsCreated--
	r.claimFree.rollbackPreparationLocked(reservation.freePreparation)
	if reservation.createdPage {
		r.registrationClaims[rootIndex][directoryIndex] = nil
	}
	if reservation.createdDirectory {
		r.registrationClaims[rootIndex] = nil
	}
	if reservation.createdRoot {
		r.registrationClaims = nil
	}
	return r.validateClaimAllocatorConservationLocked()
}

func (r *Runtime) validateRegistrationClaimFreeTargetLocked(claim *registrationClaim) error {
	if claim == nil || claim.arenaIndex >= r.claimSlotsCreated || claim.generation == 0 {
		return fmt.Errorf("%w: claim free metadata disagrees", ErrRegistrationInvariant)
	}
	stored, ok := r.registrationClaimAtLocked(claim.arenaIndex)
	if !ok || stored != claim {
		return fmt.Errorf("%w: claim free target is not in the arena", ErrRegistrationInvariant)
	}
	index, generation := claim.arenaIndex, claim.generation
	if generation == ^uint32(0) {
		return fmt.Errorf("%w: retired claim cannot be freed again", ErrRegistrationInvariant)
	}
	if err := r.claimFree.validateExclusiveAddLocked(index); err != nil {
		return err
	}
	if claim.reg != nil {
		ref := makeRegistrationClaimRef(index, generation)
		if claim.reg.claim != ref {
			return fmt.Errorf("%w: claim free route locator disagrees", ErrRegistrationInvariant)
		}
	}
	return nil
}

func (r *Runtime) validateRegistrationClaimFreeLocked(claim *registrationClaim) error {
	if err := r.validateRegistrationClaimFreeTargetLocked(claim); err != nil {
		return err
	}
	if claim.listed {
		if err := r.validateClaimAllocatorConservationLocked(); err != nil {
			return err
		}
	} else {
		// Direct allocator tests and unpublished registration rollback may free
		// the one reservation currently excluded from the stable partition.
		accounted := uint64(r.claimsLive) + uint64(r.claimFree.countValue()) + uint64(r.claimSlotsRetired) + 1
		if accounted != uint64(r.claimSlotsCreated) {
			return fmt.Errorf("%w: reserved claim allocator conservation disagrees", ErrRegistrationInvariant)
		}
	}
	return nil
}

func (r *Runtime) freeRegistrationClaimValidatedLocked(claim *registrationClaim) {
	index, generation := claim.arenaIndex, claim.generation
	if claim.reg != nil {
		claim.reg.claim = 0
		claim.reg.owner = nil
	}
	*claim = registrationClaim{arenaIndex: index, generation: generation}
	if generation >= ^uint32(0)-1 {
		claim.generation = ^uint32(0)
		r.claimSlotsRetired++
		return
	}
	claim.generation++
	r.claimFree.commitExclusiveAdd(index)
}

func (r *Runtime) freeRegistrationClaimLocked(claim *registrationClaim) error {
	if err := r.validateRegistrationClaimFreeLocked(claim); err != nil {
		return err
	}
	r.freeRegistrationClaimValidatedLocked(claim)
	return nil
}

func encodeStreamHandle(scope, generation, slotIndex uint32) StreamHandle {
	return StreamHandle(uint64(scope)<<streamHandleScopeShift |
		uint64(generation)<<streamHandleGenerationShift |
		uint64(slotIndex+1))
}

func decodeStreamHandle(handle StreamHandle) (scope, generation, slotIndex uint32, ok bool) {
	v := uint64(handle)
	if v == 0 {
		return 0, 0, 0, false
	}
	slotCode := v & streamHandleSlotMask
	generationCode := (v >> streamHandleGenerationShift) & streamHandleGenerationMask
	scopeCode := (v >> streamHandleScopeShift) & streamHandleScopeMask
	if slotCode == 0 || generationCode == 0 || scopeCode == 0 {
		return 0, 0, 0, false
	}
	return uint32(scopeCode), uint32(generationCode), uint32(slotCode - 1), true
}

type streamIdentityOffsets struct {
	start [6]uint16
	end   [6]uint16
}

// canonicalStreamProbe constructs the canonical key in caller-owned stack
// storage. The returned string is borrowed and must only be used for a
// synchronous map lookup. It must never be stored.
func canonicalStreamProbe(id StreamID, buf *[MaxStreamKeyBytes]byte) (string, streamIdentityOffsets) {
	fields := [...]string{id.OrgID, id.AssetID, id.CameraID, id.ZoneID, id.ObjectClass, id.TrackID}
	var offsets streamIdentityOffsets
	n := 0
	for i, field := range fields {
		offsets.start[i] = uint16(n)
		n += copy(buf[n:], field)
		offsets.end[i] = uint16(n)
		if i != len(fields)-1 {
			buf[n] = '/'
			n++
		}
	}
	return unsafe.String(&buf[0], n), offsets
}

func ownCanonicalStream(probe string, offsets streamIdentityOffsets) (StreamID, string) {
	// A string conversion from the stack-backed byte view creates the one exact
	// Runtime-owned immutable backing required by the lifecycle contract.
	owned := strings.Clone(probe)
	field := func(i int) string { return owned[offsets.start[i]:offsets.end[i]] }
	return StreamID{
		OrgID: field(0), AssetID: field(1), CameraID: field(2),
		ZoneID: field(3), ObjectClass: field(4), TrackID: field(5),
	}, owned
}

// RegisterStream publishes an identity-only, process-lifetime route. It does
// no shard exchange, store load, component-factory call, Machine creation, or
// resident-stream accounting. The first successfully attached worker sample
// creates/restores state and applies that sample exactly once.
func (r *Runtime) RegisterStream(ctx context.Context, id StreamID) (StreamHandle, error) {
	if ctx == nil {
		return 0, fmt.Errorf("dwellfsm: RegisterStream: context must not be nil")
	}
	if err := id.Validate(); err != nil {
		return 0, err
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if !r.beginAdmission() {
		return 0, ErrRuntimeDraining
	}
	defer r.endAdmission()

	var storage [MaxStreamKeyBytes]byte
	probe, offsets := canonicalStreamProbe(id, &storage)
	sh := r.shards[fnv32a(id)%uint32(len(r.shards))]
	r.registrationMu.Lock()
	r.handleMu.Lock()
	defer r.handleMu.Unlock()
	defer r.registrationMu.Unlock()
	if err := r.registrationControlErrorLocked(); err != nil {
		return 0, err
	}
	if err := r.validateRegistrationRouteCounterConservationLocked(); err != nil {
		return 0, r.poisonRegistrationLocked(err)
	}
	if existing := r.handleByIdentity[probe]; existing != nil {
		if err := r.validateActiveRouteLocked(probe, existing); err != nil {
			return 0, r.poisonRegistrationLocked(err)
		}
		if existing.owner != nil {
			return 0, ErrStreamRegistrationBusy
		}
		return existing.handle, nil
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if !r.routeCapacityAvailableLocked() {
		if err := r.auditOwnerIndexesLocked(); err != nil {
			return 0, r.poisonRegistrationLocked(err)
		}
		saturatingIncrement(&r.routeCapacityExhaustions)
		return 0, fmt.Errorf("%w: Runtime reached its %d-route limit", ErrStreamHandleCapacity, r.registrationCapacity)
	}
	ownedID, key := ownCanonicalStream(probe, offsets)
	reg, _, err := r.reserveRouteLocked(ownedID, key, sh, nil, 0)
	if err != nil {
		return 0, err
	}
	_ = r.ensureRegistrationIndexesLocked(false)
	r.noteRegistrationRoutePublished(nil)
	r.handleByIdentity[key] = reg
	reg.slot.active.Store(reg) // publication boundary: always last
	return reg.handle, nil
}

// NewRegistrationSet returns a Runtime-bound owner for lifecycle-scoped
// registrations. The pointer itself is the owner identity and cannot wrap.
func (r *Runtime) NewRegistrationSet() *RegistrationSet {
	return &RegistrationSet{runtime: r, state: registrationSetOpen}
}

// RegisterStream publishes or reactivates a route owned by s. Repeating the
// same identity in the same set is idempotent; another owner receives
// ErrStreamRegistrationBusy.
func (s *RegistrationSet) RegisterStream(ctx context.Context, id StreamID) (StreamHandle, error) {
	if s == nil || s.runtime == nil {
		return 0, ErrRegistrationSetClosed
	}
	if ctx == nil {
		return 0, fmt.Errorf("dwellfsm: RegistrationSet.RegisterStream: context must not be nil")
	}
	if err := id.Validate(); err != nil {
		return 0, err
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	r := s.runtime
	if !r.beginAdmission() {
		return 0, ErrRuntimeDraining
	}
	defer r.endAdmission()

	var storage [MaxStreamKeyBytes]byte
	probe, offsets := canonicalStreamProbe(id, &storage)
	sh := r.shards[fnv32a(id)%uint32(len(r.shards))]
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state != registrationSetOpen {
		return 0, ErrRegistrationSetClosed
	}
	r.registrationMu.Lock()
	r.handleMu.Lock()
	defer r.handleMu.Unlock()
	defer r.registrationMu.Unlock()
	if err := r.registrationControlErrorLocked(); err != nil {
		return 0, err
	}
	if err := r.validateRegistrationRouteCounterConservationLocked(); err != nil {
		return 0, r.poisonRegistrationLocked(err)
	}
	ownerKey := registrationIdentityKey{owner: s, key: probe}
	loc, ok, lookupErr := r.claimByOwnerIdentity.lookup(r, ownerKey.owner, ownerKey.key, 0)
	if lookupErr != nil {
		return 0, r.poisonRegistrationLocked(lookupErr)
	}
	if ok {
		claim, err := r.validateIdentityLocatorLocked(ownerKey, loc)
		if err != nil {
			return 0, r.poisonRegistrationLocked(err)
		}
		if !claim.tombstone {
			return claim.reg.handle, nil
		}
		if replacement := r.handleByIdentity[probe]; replacement != nil {
			if err := r.validateActiveRouteLocked(probe, replacement); err != nil {
				return 0, r.poisonRegistrationLocked(err)
			}
			return 0, ErrStreamRegistrationBusy
		}
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		return r.reactivateClaimLocked(claim)
	}
	if existing := r.handleByIdentity[probe]; existing != nil {
		if err := r.validateActiveRouteLocked(probe, existing); err != nil {
			return 0, r.poisonRegistrationLocked(err)
		}
		return 0, ErrStreamRegistrationBusy
	}
	if r.claimsLive >= r.registrationCapacity {
		if err := r.auditOwnerIndexesLocked(); err != nil {
			return 0, r.poisonRegistrationLocked(err)
		}
		saturatingIncrement(&r.claimCapacityExhaustions)
		return 0, fmt.Errorf("%w: Runtime reached its %d-claim limit", ErrStreamHandleCapacity, r.registrationCapacity)
	}
	if !r.routeCapacityAvailableLocked() {
		if err := r.auditOwnerIndexesLocked(); err != nil {
			return 0, r.poisonRegistrationLocked(err)
		}
		saturatingIncrement(&r.routeCapacityExhaustions)
		return 0, fmt.Errorf("%w: Runtime reached its %d-route limit", ErrStreamHandleCapacity, r.registrationCapacity)
	}
	if s.nextOrdinal == ^uint64(0) {
		return 0, fmt.Errorf("%w: registration ordinal exhausted", ErrStreamHandleCapacity)
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if err := r.ensureRegistrationIndexesLocked(true); err != nil {
		return 0, r.poisonRegistrationLocked(err)
	}
	s.nextOrdinal++ // values are burned after assignment and never reused
	ownedID, key := ownCanonicalStream(probe, offsets)
	reservation, err := r.reserveRegistrationClaimLocked()
	if err != nil {
		if errors.Is(err, ErrStreamHandleCapacity) {
			saturatingIncrement(&r.claimCapacityExhaustions)
			return 0, err
		}
		return 0, r.poisonRegistrationLocked(err)
	}
	claim := reservation.claim
	claimIndex, claimGeneration := claim.arenaIndex, claim.generation
	*claim = registrationClaim{
		owner: s, ordinal: s.nextOrdinal, arenaIndex: claimIndex,
		generation: claimGeneration, listed: true,
	}
	claimRef, err := r.registrationClaimRefLocked(claim)
	if err != nil {
		if rollbackErr := r.rollbackRegistrationClaimReservationLocked(reservation); rollbackErr != nil {
			return 0, r.poisonRegistrationLocked(rollbackErr)
		}
		return 0, r.poisonRegistrationLocked(err)
	}
	reg, routeReservation, err := r.reserveRouteLocked(ownedID, key, sh, s, claimRef)
	if err != nil {
		if rollbackErr := r.rollbackRegistrationClaimReservationLocked(reservation); rollbackErr != nil {
			return 0, r.poisonRegistrationLocked(rollbackErr)
		}
		return 0, err
	}
	claim.reg = reg
	claim.identityHash = uint32(r.claimByOwnerIdentity.keyHash(s, reg.key, 0))
	claim.handleHash = uint32(r.claimByOwnerHandle.keyHash(s, "", reg.handle))
	if err := r.claimByOwnerIdentity.insert(r, claim); err != nil {
		r.rollbackReservedRouteLocked(reg, routeReservation)
		if rollbackErr := r.rollbackRegistrationClaimReservationLocked(reservation); rollbackErr != nil {
			return 0, r.poisonRegistrationLocked(rollbackErr)
		}
		return 0, r.poisonRegistrationLocked(err)
	}
	if err := r.claimByOwnerHandle.insert(r, claim); err != nil {
		if deleteErr := r.claimByOwnerIdentity.delete(r, s, key, 0, claim); deleteErr != nil {
			return 0, r.poisonRegistrationLocked(deleteErr)
		}
		r.rollbackReservedRouteLocked(reg, routeReservation)
		if rollbackErr := r.rollbackRegistrationClaimReservationLocked(reservation); rollbackErr != nil {
			return 0, r.poisonRegistrationLocked(rollbackErr)
		}
		return 0, r.poisonRegistrationLocked(err)
	}
	claimCode := registrationClaimCode(claim.arenaIndex)
	if s.tail == 0 {
		if s.head != 0 || s.claimCount != 0 {
			if deleteErr := r.claimByOwnerHandle.delete(r, s, "", reg.handle, claim); deleteErr != nil {
				return 0, r.poisonRegistrationLocked(deleteErr)
			}
			if deleteErr := r.claimByOwnerIdentity.delete(r, s, key, 0, claim); deleteErr != nil {
				return 0, r.poisonRegistrationLocked(deleteErr)
			}
			r.rollbackReservedRouteLocked(reg, routeReservation)
			if rollbackErr := r.rollbackRegistrationClaimReservationLocked(reservation); rollbackErr != nil {
				return 0, r.poisonRegistrationLocked(rollbackErr)
			}
			return 0, r.poisonRegistrationLocked(fmt.Errorf("owner list tail/head disagree before append"))
		}
		s.head, s.tail = claimCode, claimCode
	} else {
		tail, tailOK := r.registrationClaimByCodeLocked(s.tail)
		if !tailOK || !tail.listed || tail.owner != s || tail.next != 0 {
			if deleteErr := r.claimByOwnerHandle.delete(r, s, "", reg.handle, claim); deleteErr != nil {
				return 0, r.poisonRegistrationLocked(deleteErr)
			}
			if deleteErr := r.claimByOwnerIdentity.delete(r, s, key, 0, claim); deleteErr != nil {
				return 0, r.poisonRegistrationLocked(deleteErr)
			}
			r.rollbackReservedRouteLocked(reg, routeReservation)
			if rollbackErr := r.rollbackRegistrationClaimReservationLocked(reservation); rollbackErr != nil {
				return 0, r.poisonRegistrationLocked(rollbackErr)
			}
			return 0, r.poisonRegistrationLocked(fmt.Errorf("owner list tail disagrees before append"))
		}
		claim.prev = s.tail
		tail.next = claimCode
		s.tail = claimCode
	}
	s.claimCount++
	s.identityEntries++
	s.handleEntries++
	r.claimsLive++
	r.noteRegistrationRoutePublished(s)
	r.handleByIdentity[key] = reg
	reg.slot.active.Store(reg) // publish only after every ownership view
	return reg.handle, nil
}

func (r *Runtime) reactivateClaimLocked(claim *registrationClaim) (StreamHandle, error) {
	// A tombstone remains a live owned claim, never a reusable allocator slot.
	// Prove that exact target before reserving a route or changing either owner
	// handle index.
	if err := r.validateRegistrationClaimFreeLocked(claim); err != nil {
		return 0, r.poisonRegistrationLocked(err)
	}
	if !r.routeCapacityAvailableLocked() {
		if err := r.auditOwnerIndexesLocked(); err != nil {
			return 0, r.poisonRegistrationLocked(err)
		}
		saturatingIncrement(&r.routeCapacityExhaustions)
		return 0, fmt.Errorf("%w: Runtime reached its %d-route limit", ErrStreamHandleCapacity, r.registrationCapacity)
	}
	oldReg := claim.reg
	if oldReg == nil {
		return 0, r.poisonRegistrationLocked(fmt.Errorf("tombstone lost its owned identity"))
	}
	if r.tombstoneRegistrationClaims.Load() == 0 {
		return 0, r.poisonRegistrationLocked(fmt.Errorf("%w: tombstone claim charge is not decrementable", ErrRegistrationInvariant))
	}
	claimRef, err := r.registrationClaimRefLocked(claim)
	if err != nil {
		return 0, r.poisonRegistrationLocked(err)
	}
	if oldReg.claim != claimRef {
		return 0, r.poisonRegistrationLocked(fmt.Errorf("tombstone route claim locator disagrees"))
	}
	identityKey := registrationIdentityKey{owner: claim.owner, key: oldReg.key}
	if _, err := r.claimByOwnerIdentity.prepareDelete(r, identityKey.owner, identityKey.key, 0, claim); err != nil {
		return 0, r.poisonRegistrationLocked(err)
	}
	reg, routeReservation, err := r.reserveRouteLocked(oldReg.id, oldReg.key, oldReg.shard, claim.owner, claimRef)
	if err != nil {
		return 0, err
	}
	oldKey := registrationHandleKey{owner: claim.owner, handle: oldReg.handle}
	oldLoc, ok, lookupErr := r.claimByOwnerHandle.lookup(r, oldKey.owner, "", oldKey.handle)
	if lookupErr != nil {
		r.rollbackReservedRouteLocked(reg, routeReservation)
		return 0, r.poisonRegistrationLocked(lookupErr)
	}
	if !ok || oldLoc.claim != claim || oldLoc.generation != claim.generation {
		r.rollbackReservedRouteLocked(reg, routeReservation)
		return 0, r.poisonRegistrationLocked(fmt.Errorf("reactivation old handle index disagrees"))
	}
	if _, exists, probeErr := r.claimByOwnerHandle.lookup(r, claim.owner, "", reg.handle); probeErr != nil {
		r.rollbackReservedRouteLocked(reg, routeReservation)
		return 0, r.poisonRegistrationLocked(probeErr)
	} else if exists {
		r.rollbackReservedRouteLocked(reg, routeReservation)
		return 0, r.poisonRegistrationLocked(fmt.Errorf("reactivation new handle is already owner-indexed"))
	}
	oldHandlePosition, err := r.claimByOwnerHandle.prepareDelete(r, oldKey.owner, "", oldKey.handle, claim)
	if err != nil {
		r.rollbackReservedRouteLocked(reg, routeReservation)
		return 0, r.poisonRegistrationLocked(err)
	}
	newHandleHash := uint32(r.claimByOwnerHandle.keyHash(claim.owner, "", reg.handle))
	// Every fallible check is complete. Commit the proved old deletion and new
	// insertion without relying on a best-effort restoration of the old index.
	r.claimByOwnerHandle.deletePrepared(r, oldHandlePosition)
	claim.reg = reg
	claim.handleHash = newHandleHash
	claim.tombstone = false
	r.claimByOwnerHandle.insertPrepared(claimRef, newHandleHash)
	r.noteRegistrationRouteReactivated(claim.owner)
	r.handleByIdentity[reg.key] = reg
	oldReg.claim = 0
	oldReg.owner = nil
	reg.slot.active.Store(reg) // replacement route becomes visible last
	return reg.handle, nil
}

// LookupStream resolves a live handle without hashing or a map lookup.
func (r *Runtime) LookupStream(handle StreamHandle) (StreamID, error) {
	if !r.beginAdmission() {
		return StreamID{}, ErrRuntimeDraining
	}
	defer r.endAdmission()
	reg, err := r.resolveRegistration(handle)
	if err != nil {
		return StreamID{}, err
	}
	return reg.id, nil
}

// SubmitHandle enqueues through a registered route. The attached steady path
// validates the numeric handle's encoding, Runtime scope, slot generation, and
// active route without identity hashing, a map lookup, or allocation. A
// detached route lazily creates/restores its Machine on the worker.
func (r *Runtime) SubmitHandle(ctx context.Context, handle StreamHandle, sample Sample) error {
	if !r.beginAdmission() {
		return ErrRuntimeDraining
	}
	defer r.endAdmission()
	reg, err := r.resolveRegistration(handle)
	if err != nil {
		return err
	}
	work := shardWork{kind: shardWorkHandleSample, payload: unsafe.Pointer(reg), sample: sample}
	sh := reg.shard
	switch r.policy {
	case BlockProducer:
		sh.inFlight.Add(1)
		select {
		case sh.queue <- work:
		case <-ctx.Done():
			sh.inFlight.Add(-1)
			r.metrics.SampleDropped(reg.id, DropReasonBackpressure)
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
			r.metrics.SampleDropped(reg.id, DropReasonBackpressure)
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

// SubmitHandleObservation is SubmitHandle with explicit evidence validity.
// Invalid validity values are rejected before admission.
func (r *Runtime) SubmitHandleObservation(ctx context.Context, handle StreamHandle, observation Observation) error {
	if observation.Validity == ObservationKnown {
		return r.SubmitHandle(ctx, handle, Sample{At: observation.At, Indicator: observation.Indicator})
	}
	if observation.Validity != ObservationUnknown {
		return ErrInvalidObservationValidity
	}
	if !r.beginAdmission() {
		return ErrRuntimeDraining
	}
	defer r.endAdmission()
	reg, err := r.resolveRegistration(handle)
	if err != nil {
		return err
	}
	work := shardWork{
		kind:     shardWorkHandleSample,
		payload:  unsafe.Pointer(reg),
		sample:   Sample{At: observation.At},
		validity: ObservationUnknown,
	}
	return r.submitObservationWork(ctx, reg.shard, reg.id, work)
}

// ForgetHandle destructively snapshots/evicts resident state and invalidates
// the exact route. An owner claim becomes a tombstone that its set can reap or
// reactivate later without accumulating claim debt.
func (r *Runtime) ForgetHandle(handle StreamHandle) error {
	if !r.beginAdmission() {
		return ErrRuntimeDraining
	}
	reg, err := r.resolveRegistration(handle)
	if err != nil {
		r.endAdmission()
		return err
	}
	sh, err := r.validateForgetHandleRouting(reg)
	if err != nil {
		r.endAdmission()
		return err
	}
	respCh := make(chan error, 1)
	work := shardWork{kind: shardWorkForgetHandle, payload: unsafe.Pointer(reg), forgetResp: respCh}
	select {
	case sh.queue <- work:
	case <-r.terminalCh:
		return r.endAdmissionForTerminal(sh)
	case <-sh.workerDone:
		return r.endAdmissionForTerminal(sh)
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

// UnregisterStream releases one route owned by s without touching its Machine.
//
// Releasing a route does NOT reclaim resident state. Registration is
// identity-only -- it never created the Machine, so releasing it never destroys
// one. The Machine was created by a sample and stays addressable by StreamID
// after the handle goes stale.
//
// That leaves reclamation to the sample-lifetime domain, and neither of its two
// paths is on by default:
//
//   - Runtime.Forget(id) by StreamID, which reclaims immediately; or
//   - WithMachineTTL, whose sweep is disabled at the zero-value default.
//
// A caller that only ever uses the registered path and does neither retains one
// streamState + Machine + components per released identity for the Runtime's
// lifetime. Measured at 20,000 fresh identities per cycle that is roughly
// 18 MiB and 100,000 heap objects per cycle, growing without bound.
func (s *RegistrationSet) UnregisterStream(handle StreamHandle) error {
	if s == nil || s.runtime == nil {
		return ErrRegistrationSetClosed
	}
	s.mu.Lock()
	r := s.runtime
	admitted := false
	waitTerminal := false
	defer func() {
		if admitted {
			r.endAdmission()
		}
		s.mu.Unlock()
		if waitTerminal {
			r.waitForTerminalSettlement()
		}
	}()
	if s.state != registrationSetOpen {
		return ErrRegistrationSetClosed
	}
	if !r.beginAdmission() {
		waitTerminal = r.runtimeTerminalRequested()
		return ErrRuntimeDraining
	}
	admitted = true

	r.registrationMu.Lock()
	r.handleMu.Lock()
	key := registrationHandleKey{owner: s, handle: handle}
	loc, ok, lookupErr := r.claimByOwnerHandle.lookup(r, key.owner, "", key.handle)
	if lookupErr != nil {
		err := r.poisonRegistrationLocked(lookupErr)
		r.handleMu.Unlock()
		r.registrationMu.Unlock()
		s.setTerminalRetainedLocked(err)
		waitTerminal = true
		return s.result
	}
	if !ok {
		r.handleMu.Unlock()
		r.registrationMu.Unlock()
		return ErrRegistrationNotOwned
	}
	claim, err := r.validateHandleLocatorLocked(key, loc)
	if err != nil {
		err = r.poisonRegistrationLocked(err)
		r.handleMu.Unlock()
		r.registrationMu.Unlock()
		s.setTerminalRetainedLocked(err)
		waitTerminal = true
		return s.result
	}
	// Prove the exact owner list, both complete backward-shift delete clusters,
	// global claim counters, canonical route metadata, and claim-free membership
	// before publishing a shard control. Route residency and gauges are
	// shard-owned; the worker re-proves those after this queue barrier and
	// immediately before mutation.
	if err := r.validateOwnedClaimControlLocked(s, claim, false, true); err != nil {
		err = r.poisonRegistrationLocked(err)
		r.handleMu.Unlock()
		r.registrationMu.Unlock()
		s.setTerminalRetainedLocked(err)
		waitTerminal = true
		return s.result
	}
	r.handleMu.Unlock()
	r.registrationMu.Unlock()

	group := &registrationReleaseGroup{
		done:   make(chan struct{}),
		shard:  claim.reg.shard,
		claims: []*registrationClaim{claim},
	}
	claim.releaseSettled = false
	if err := r.publishReleaseGroup(claim.reg.shard, group); err != nil {
		s.setTerminalRetainedLocked(err)
		waitTerminal = r.runtimeTerminalRequested()
		return err
	}
	if !claim.releaseSettled {
		err := r.workerTerminalErrorNow(claim.reg.shard)
		s.setTerminalRetainedLocked(err)
		waitTerminal = r.runtimeTerminalRequested()
		return err
	}
	r.registrationMu.Lock()
	r.handleMu.Lock()
	err = r.unlinkClaimLocked(s, claim)
	r.handleMu.Unlock()
	r.registrationMu.Unlock()
	if err != nil {
		s.setTerminalRetainedLocked(r.poisonRegistration(err))
		waitTerminal = true
		return s.result
	}
	return nil
}

// Close releases every route owned by s using at most one shard control per
// touched shard. It is idempotent. A terminally ambiguous claim is retained
// and never reused; later calls return the same stored result.
//
// Close releases routes, not resident state. Every Machine attached by a sample
// stays resident and StreamID-addressable afterwards; see UnregisterStream for
// how that state is reclaimed and why neither path is enabled by default.
func (s *RegistrationSet) Close() error {
	if s == nil || s.runtime == nil {
		return ErrRegistrationSetClosed
	}
	s.mu.Lock()
	r := s.runtime
	admitted := false
	waitTerminal := false
	defer func() {
		if admitted {
			r.endAdmission()
		}
		s.mu.Unlock()
		if waitTerminal {
			r.waitForTerminalSettlement()
		}
	}()
	switch s.state {
	case registrationSetClosed, registrationSetClosedTerminalRetained:
		return s.result
	case registrationSetClosing:
		return ErrRegistrationSetClosed
	}
	s.state = registrationSetClosing
	if !r.beginAdmission() {
		if s.claimCount == 0 {
			s.state = registrationSetClosed
			s.result = ErrRuntimeDraining
		} else {
			s.setTerminalRetainedLocked(ErrRuntimeDraining)
		}
		waitTerminal = r.runtimeTerminalRequested()
		return s.result
	}
	admitted = true
	if s.claimCount == 0 {
		r.registrationMu.Lock()
		r.handleMu.Lock()
		allocatorProof, err := r.prepareRegistrationAllocatorProofLocked()
		if err == nil {
			err = r.scrubSetLocked(s, false, true, allocatorProof)
		}
		r.handleMu.Unlock()
		r.registrationMu.Unlock()
		if err != nil {
			s.setTerminalRetainedLocked(r.poisonRegistration(err))
			waitTerminal = true
			return s.result
		}
		s.state = registrationSetClosed
		return nil
	}
	// A non-empty Close publishes one parked barrier control per touched shard.
	// Serialize complete plans before any snapshot scratch or control publication:
	// otherwise two owners spanning the same shards in opposite worker order can
	// each park one shard while their remaining controls sit behind the other
	// plan, and neither ready barrier can close. The admission is already held, so
	// Drain keeps workers alive while a later plan waits here and until both plans
	// settle. Keep this outside registrationMu/handleMu; the established cold lock
	// order is set.mu -> registrationClosePlanMu -> registrationMu -> handleMu.
	r.registrationClosePlanMu.Lock()
	defer r.registrationClosePlanMu.Unlock()
	if s.claimCount > uint64(r.registrationCapacity) || uint64(int(s.claimCount)) != s.claimCount {
		s.setTerminalRetainedLocked(r.poisonRegistration(fmt.Errorf("claim count %d exceeds physical capacity", s.claimCount)))
		waitTerminal = true
		return s.result
	}
	// Checked bytes bound before allocation. registrationCapacity is validated
	// so multiplication by pointer size cannot overflow uint64, but retain the
	// explicit division check as an invariant boundary.
	bytes := s.claimCount * uint64(unsafe.Sizeof(registrationClaimRef(0)))
	if s.claimCount != 0 && bytes/s.claimCount != uint64(unsafe.Sizeof(registrationClaimRef(0))) {
		s.setTerminalRetainedLocked(r.poisonRegistration(fmt.Errorf("Close scratch size overflow")))
		waitTerminal = true
		return s.result
	}
	if !r.reserveCloseScratch(s.claimCount) {
		s.setTerminalRetainedLocked(r.poisonRegistration(fmt.Errorf("aggregate Close scratch exceeds physical capacity")))
		waitTerminal = true
		return s.result
	}
	defer r.releaseCloseScratch(s.claimCount)

	r.registrationMu.Lock()
	r.handleMu.Lock()
	for _, sh := range r.shards {
		sh.registrationCloseCount = 0
		sh.registrationCloseNext = 0
	}
	err := r.scrubSetLocked(s, true, false, registrationAllocatorProof{})
	var claims []*registrationClaim
	if err == nil {
		// Allocate/fill only after the first allocation-free scrub proves the
		// count and list. The first walk counted claims into bounded per-shard
		// metadata; prefix offsets let this second walk fill the sole pointer
		// scratch directly in stable (shard, ordinal) order.
		claims = make([]*registrationClaim, int(s.claimCount))
		next := uint32(0)
		for _, sh := range r.shards {
			sh.registrationCloseNext = next
			next += sh.registrationCloseCount
		}
		if next != uint32(s.claimCount) {
			err = fmt.Errorf("%w: Close shard bucket counts disagree", ErrRegistrationInvariant)
		}
		code := s.head
		for i := 0; err == nil && i < len(claims); i++ {
			claim, ok := r.registrationClaimByCodeLocked(code)
			if !ok {
				err = fmt.Errorf("%w: owner list changed during Close snapshot", ErrRegistrationInvariant)
				break
			}
			sh := claim.reg.shard
			position := sh.registrationCloseNext
			if position >= uint32(len(claims)) {
				err = fmt.Errorf("%w: Close shard bucket offset exceeds scratch", ErrRegistrationInvariant)
				break
			}
			claims[position] = claim
			sh.registrationCloseNext++
			code = claim.next
		}
		if err == nil && code != 0 {
			err = fmt.Errorf("%w: owner list changed during Close snapshot", ErrRegistrationInvariant)
		} else if err == nil {
			for _, sh := range r.shards {
				start := sh.registrationCloseNext - sh.registrationCloseCount
				if sh.registrationCloseNext != start+sh.registrationCloseCount {
					err = fmt.Errorf("%w: Close shard bucket fill disagrees", ErrRegistrationInvariant)
					break
				}
			}
		}
	}
	for _, sh := range r.shards {
		sh.registrationCloseCount = 0
		sh.registrationCloseNext = 0
	}
	r.handleMu.Unlock()
	r.registrationMu.Unlock()
	if err != nil {
		s.setTerminalRetainedLocked(r.poisonRegistration(err))
		waitTerminal = true
		return s.result
	}
	groupCapacity := len(r.shards)
	if len(claims) < groupCapacity {
		groupCapacity = len(claims)
	}
	plan := &registrationReleasePlan{
		proceed: make(chan struct{}), finish: make(chan struct{}),
		ready: make(chan struct{}), validated: make(chan struct{}),
		done: make(chan struct{}), owner: s,
	}
	proceeded := false
	finished := false
	groupsDone := false
	var terminalErr error
	defer func() {
		// A panic must never strand shard workers at either Close barrier. Skip
		// is the zero-value mode, so an abnormal caller exit before proceed
		// cannot release routes.
		if !proceeded {
			close(plan.proceed)
		}
		if !finished {
			close(plan.finish)
		}
	}()
	groups := make([]registrationReleaseGroup, 0, groupCapacity)
	for start := 0; start < len(claims); {
		end := start + 1
		for end < len(claims) && claims[end].reg.shard == claims[start].reg.shard {
			end++
		}
		for i := start; i < end; i++ {
			claims[i].releaseSettled = false
		}
		groups = append(groups, registrationReleaseGroup{
			plan: plan, shard: claims[start].reg.shard, claims: claims[start:end],
		})
		start = end
	}
	groupCount := uint32(len(groups))
	plan.readyRemaining.Store(groupCount)
	plan.validatedRemaining.Store(groupCount)
	plan.doneRemaining.Store(groupCount)
	for i := range groups {
		groups[i].validationIndex = uint32(i)
		groups[i].validationGroups = groupCount
		if err := r.enqueueReleaseGroup(groups[i].shard, &groups[i]); err != nil {
			terminalErr = errors.Join(terminalErr, err)
			groups[i].complete()
		}
	}

	// Each ready signal is a shard-queue barrier: all work admitted before the
	// release control has completed. Only then can the caller hold
	// registrationMu across exclusive controls without deadlocking an earlier
	// Forget/TTL operation on a touched shard.
	allReady := false
	select {
	case <-plan.ready:
		allReady = true
	case <-r.terminalCh:
	}
	exclusiveAttempt := false
	exclusiveCommitted := false
	if allReady {
		r.registrationMu.Lock()
		r.handleMu.Lock()
		exclusiveAttempt, err = r.prepareExclusiveReleaseProofLocked(s, claims, plan)
		if err == nil && !exclusiveAttempt {
			// Mixed/raw ownership cannot retain registrationMu across the
			// controls. Perform the ordinary exact point-lookup scrub now that
			// every touched shard is parked, before allowing any route mutation.
			allocatorProof, proofErr := r.prepareRegistrationAllocatorProofLocked()
			if proofErr != nil {
				err = proofErr
			} else {
				err = r.scrubSetLocked(s, false, true, allocatorProof)
			}
		}
		if err != nil {
			s.result = r.poisonRegistrationLocked(err)
			plan.mode = registrationReleaseSkip
		} else if exclusiveAttempt {
			// The caller retains registrationMu as the mutation barrier while
			// the already-parked shards prove their disjoint route-map entries
			// concurrently. handleMu is deliberately released: the workers only
			// read the map and every legal writer must first take registrationMu.
			plan.mode = registrationReleaseExclusiveValidate
			r.handleMu.Unlock()
			close(plan.proceed)
			proceeded = true
			valid := true
			<-plan.validated
			for i := range groups {
				if !groups[i].validationOK {
					valid = false
				}
			}
			r.handleMu.Lock()
			proofExclusive := false
			if valid {
				proofExclusive, err = r.finishExclusiveReleaseProofLocked(claims, groups)
				valid = err == nil
			}
			if valid && !proofExclusive {
				// All owned claims were proved, but additional raw routes make a
				// whole-map commit invalid. Re-prove the selective path before the
				// parked workers perform ordinary exact releases.
				allocatorProof, proofErr := r.prepareRegistrationAllocatorProofLocked()
				if proofErr != nil {
					err = proofErr
				} else {
					err = r.scrubSetLocked(s, false, true, allocatorProof)
				}
				valid = err == nil
				if valid {
					plan.finalMode = registrationReleaseNormal
					exclusiveAttempt = false
				}
			}
			if valid && proofExclusive {
				// Reserve disjoint free-set output and publish the proved exclusive
				// commit. Each parked shard then invalidates only its own routes and
				// slots while registrationMu remains the global mutation barrier.
				r.prepareExclusiveRegistrationSetCommitLocked(groups)
				plan.finalMode = registrationReleaseExclusiveCommitted
				r.handleMu.Unlock()
				close(plan.finish)
				finished = true
				<-plan.done
				groupsDone = true
				r.handleMu.Lock()
				commitOK := true
				for i := range groups {
					if !groups[i].commitOK {
						commitOK = false
					}
				}
				if commitOK {
					if err = r.finalizeExclusiveRegistrationSetCommitLocked(s, groups); err == nil {
						exclusiveCommitted = true
					} else {
						s.result = r.poisonRegistrationLocked(err)
					}
				} else {
					err = fmt.Errorf("%w: exclusive Close parallel commit disagrees", ErrRegistrationInvariant)
					s.result = r.poisonRegistrationLocked(err)
				}
			} else if !valid {
				if err == nil {
					err = fmt.Errorf("%w: exclusive Close parallel proof disagrees", ErrRegistrationInvariant)
				}
				plan.finalMode = registrationReleaseSkip
				s.result = r.poisonRegistrationLocked(err)
			}
		} else {
			plan.mode = registrationReleaseNormal
		}
		r.handleMu.Unlock()
		r.registrationMu.Unlock()
	} else {
		// A terminal transition may have completed controls without a ready
		// signal, so an owner-wide post-barrier proof is impossible. Retain every
		// claim and route instead of allowing any partial mutation.
		plan.mode = registrationReleaseSkip
	}
	if !proceeded {
		close(plan.proceed)
		proceeded = true
	}
	if !finished {
		close(plan.finish)
		finished = true
	}
	if !groupsDone {
		<-plan.done
	}
	if exclusiveAttempt {
		if !exclusiveCommitted {
			if s.result == nil {
				s.setTerminalRetainedLocked(ErrRuntimeWorkerTerminal)
			} else {
				s.setTerminalRetainedLocked(s.result)
			}
			waitTerminal = r.runtimeTerminalRequested()
			return s.result
		}
		if s.claimCount != 0 {
			if s.result == nil {
				s.setTerminalRetainedLocked(ErrRuntimeWorkerTerminal)
			} else {
				s.setTerminalRetainedLocked(s.result)
			}
			waitTerminal = r.runtimeTerminalRequested()
			return s.result
		}
		s.state = registrationSetClosed
		s.result = nil
		return nil
	}

	terminal := false
	r.registrationMu.Lock()
	r.handleMu.Lock()
	for i := range groups {
		for _, claim := range groups[i].claims {
			if !claim.releaseSettled {
				terminal = true
				continue
			}
			if err := r.unlinkClaimLocked(s, claim); err != nil {
				terminal = true
				s.result = r.poisonRegistrationLocked(err)
			}
		}
	}
	r.handleMu.Unlock()
	r.registrationMu.Unlock()
	if terminal || s.claimCount != 0 {
		if s.result == nil {
			if terminalErr == nil {
				if r.runtimeTerminalRequested() && len(groups) != 0 {
					terminalErr = r.workerTerminalErrorNow(groups[0].shard)
				} else {
					terminalErr = ErrRuntimeWorkerTerminal
				}
			}
			s.setTerminalRetainedLocked(terminalErr)
		} else {
			s.setTerminalRetainedLocked(s.result)
		}
		waitTerminal = r.runtimeTerminalRequested()
		return s.result
	}
	s.state = registrationSetClosed
	s.result = nil
	return nil
}

// prepareExclusiveReleaseProofLocked runs only after every touched shard has
// reached its release-control barrier. The pre-allocation scrub already proved
// the owner list and populated claims while set.mu excluded legal owner-list
// mutation. This phase therefore rechecks only global/header counts. Parked
// shard workers prove every claim's exact generation-bearing locator while
// counting disjoint physical owner-index ranges. The caller retains
// registrationMu as the mutation barrier.
func (r *Runtime) prepareExclusiveReleaseProofLocked(s *RegistrationSet, claims []*registrationClaim, plan *registrationReleasePlan) (exclusive bool, err error) {
	n := uint64(len(claims))
	if n == 0 || s.claimCount != n || uint64(r.claimsLive) != n {
		return false, nil
	}
	allocatorProof, err := r.prepareRegistrationAllocatorProofLocked()
	if err != nil {
		return false, err
	}
	if uint64(r.claimByOwnerIdentity.live) != n || uint64(r.claimByOwnerHandle.live) != n {
		return false, fmt.Errorf("%w: exclusive Close owner-index counts disagree", ErrRegistrationInvariant)
	}
	if !r.claimByOwnerIdentity.seeded || !r.claimByOwnerHandle.seeded ||
		!validRegistrationClaimIndexSize(len(r.claimByOwnerIdentity.buckets)) ||
		!validRegistrationClaimIndexSize(len(r.claimByOwnerHandle.buckets)) {
		return false, fmt.Errorf("%w: exclusive Close owner-index headers disagree", ErrRegistrationInvariant)
	}
	plan.claimFreeEmpty = allocatorProof.claimFreeEmpty
	plan.handleFreeEmpty = allocatorProof.handleFreeEmpty
	return true, nil
}

func registrationValidationRange(length int, groupIndex, groupCount uint32) (start, end int) {
	start = int(uint64(length) * uint64(groupIndex) / uint64(groupCount))
	end = int(uint64(length) * uint64(groupIndex+1) / uint64(groupCount))
	return start, end
}

// validateExactClaimRef proves that claim's generation-bearing reference is
// reachable from its recomputed key hash without crossing an empty bucket.
// Together with a successful lookup for every distinct owner-list claim and
// an exact physical bucket count, this proves one-to-one index coverage without
// shared per-claim marks between shard workers.
func (index *registrationClaimIndex) validateExactClaimRef(claim *registrationClaim) bool {
	if err := index.validateClaimHash(claim); err != nil {
		return false
	}
	ref := makeRegistrationClaimRef(claim.arenaIndex, claim.generation)
	if ref == 0 {
		return false
	}
	mask := len(index.buckets) - 1
	position := int(index.claimHash(claim) & uint64(mask))
	for probes := 0; probes < len(index.buckets); probes++ {
		candidate := index.buckets[position]
		if candidate == 0 {
			return false
		}
		if candidate == ref {
			return true
		}
		position = (position + 1) & mask
	}
	return false
}

func validateExclusiveOwnerIndexRange(index *registrationClaimIndex, groupIndex, groupCount uint32) uint32 {
	start, end := registrationValidationRange(len(index.buckets), groupIndex, groupCount)
	var physical uint32
	for position := start; position < end; position++ {
		if index.buckets[position] != 0 {
			physical++
		}
	}
	return physical
}

func (r *Runtime) validateExclusiveReleaseGroup(group *registrationReleaseGroup) bool {
	plan := group.plan
	owner := plan.owner
	var activeRoutes, detachedRoutes uint32
	for _, claim := range group.claims {
		if claim == nil || claim.owner != owner || !claim.listed || claim.reg == nil ||
			claim.reg.shard != group.shard || claim.generation == 0 || claim.generation == ^uint32(0) {
			return false
		}
		ref := makeRegistrationClaimRef(claim.arenaIndex, claim.generation)
		reg := claim.reg
		if ref == 0 || reg.owner != owner || reg.claim != ref {
			return false
		}
		var storage [MaxStreamKeyBytes]byte
		probe, _ := canonicalStreamProbe(reg.id, &storage)
		if probe != reg.key || reg.shard != r.shards[fnv32a(reg.id)%uint32(len(r.shards))] {
			return false
		}
		if !plan.claimFreeEmpty {
			if err := r.claimFree.validateExclusiveAddLocked(claim.arenaIndex); err != nil {
				return false
			}
		}
		if !r.claimByOwnerIdentity.validateExactClaimRef(claim) ||
			!r.claimByOwnerHandle.validateExactClaimRef(claim) {
			return false
		}
		if claim.tombstone {
			if reg.status != streamRegistrationStale || registrationIsActive(reg) {
				return false
			}
			continue
		}
		scope, generation, slotIndex, ok := decodeStreamHandle(reg.handle)
		physicalSlot, slotOK := r.handleSlot(reg.slotIndex)
		if reg.status != streamRegistrationActive || !registrationIsActive(reg) ||
			!ok || scope != r.handleScope.Load() || generation != reg.slot.generation ||
			slotIndex != reg.slotIndex || !slotOK || physicalSlot != reg.slot ||
			r.handleByIdentity[reg.key] != reg {
			return false
		}
		if !plan.handleFreeEmpty {
			if err := r.handleFree.validateExclusiveAddLocked(reg.slotIndex); err != nil {
				return false
			}
		}
		activeRoutes++
		if reg.machineState == nil {
			detachedRoutes++
		}
	}
	identityBuckets := validateExclusiveOwnerIndexRange(
		&r.claimByOwnerIdentity, group.validationIndex, group.validationGroups,
	)
	handleBuckets := validateExclusiveOwnerIndexRange(
		&r.claimByOwnerHandle, group.validationIndex, group.validationGroups,
	)
	group.validationActiveRoutes = activeRoutes
	group.validationDetachedRoutes = detachedRoutes
	group.validationIdentityBuckets = identityBuckets
	group.validationHandleBuckets = handleBuckets
	return true
}

func (r *Runtime) finishExclusiveReleaseProofLocked(claims []*registrationClaim, groups []registrationReleaseGroup) (bool, error) {
	var activeRoutes, detachedRoutes, identityBuckets, handleBuckets uint64
	for i := range groups {
		activeRoutes += uint64(groups[i].validationActiveRoutes)
		detachedRoutes += uint64(groups[i].validationDetachedRoutes)
		identityBuckets += uint64(groups[i].validationIdentityBuckets)
		handleBuckets += uint64(groups[i].validationHandleBuckets)
	}
	n := uint64(len(claims))
	if identityBuckets != n || handleBuckets != n {
		return false, fmt.Errorf("%w: exclusive Close parallel proof counts disagree", ErrRegistrationInvariant)
	}
	if activeRoutes > uint64(len(r.handleByIdentity)) {
		return false, fmt.Errorf("%w: exclusive Close route-map count disagrees", ErrRegistrationInvariant)
	}
	if err := r.validateRegistrationRouteCounterTotalsLocked(activeRoutes, detachedRoutes, activeRoutes); err != nil {
		return false, err
	}
	return activeRoutes == uint64(len(r.handleByIdentity)), nil
}

// ClosedTerminalRetained reports whether Close could not prove every route
// settlement and conservatively retained bounded ownership bookkeeping.
func (s *RegistrationSet) ClosedTerminalRetained() bool {
	if s == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state == registrationSetClosedTerminalRetained
}

func (r *Runtime) enqueueReleaseGroup(sh *shard, group *registrationReleaseGroup) error {
	work := shardWork{kind: shardWorkReleaseRegistrations, payload: unsafe.Pointer(group)}
	select {
	case sh.queue <- work:
		return nil
	case <-r.terminalCh:
		return r.workerTerminalErrorNow(sh)
	case <-sh.workerDone:
		return r.workerTerminalErrorNow(sh)
	}
}

func (r *Runtime) awaitReleaseGroup(sh *shard, group *registrationReleaseGroup) error {
	select {
	case <-group.done:
		return nil
	case <-r.terminalCh:
		select {
		case <-group.done:
			return nil
		default:
			return r.workerTerminalErrorNow(sh)
		}
	case <-sh.workerDone:
		select {
		case <-group.done:
			return nil
		default:
			return r.workerTerminalErrorNow(sh)
		}
	}
}

func (r *Runtime) publishReleaseGroup(sh *shard, group *registrationReleaseGroup) error {
	if err := r.enqueueReleaseGroup(sh, group); err != nil {
		return err
	}
	return r.awaitReleaseGroup(sh, group)
}

func (r *Runtime) handleReleaseRegistrations(group *registrationReleaseGroup) {
	defer group.complete()
	mode := registrationReleaseNormal
	if group.plan != nil {
		group.plan.signalReady()
		<-group.plan.proceed
		mode = group.plan.mode
		if mode == registrationReleaseSkip {
			return
		}
	}
	if mode == registrationReleaseExclusiveValidate {
		// registrationMu remains held by the caller, excluding every legal map
		// writer while parked shard workers validate disjoint claim groups and
		// physical owner-index ranges in parallel. Closing validated publishes
		// every result field. After that close, this worker must not dereference a
		// claim: the caller may return every record to the arena before finish.
		func() {
			defer group.plan.signalValidated()
			group.validationOK = r.validateExclusiveReleaseGroup(group)
		}()
		<-group.plan.finish
		switch group.plan.finalMode {
		case registrationReleaseNormal:
			// Mixed raw + owned routes require the ordinary selective commit.
		case registrationReleaseExclusiveCommitted:
			r.commitExclusiveRegistrationGroup(group)
			group.commitOK = true
			return
		case registrationReleaseSkip:
			return
		default:
			_ = r.poisonRegistration(fmt.Errorf("%w: exclusive Close final mode disagrees", ErrRegistrationInvariant))
			return
		}
	}
	r.registrationMu.Lock()
	r.handleMu.Lock()
	// Defers are function-scoped: keep both registry locks through the complete
	// normal release loop below, then unlock in reverse order on return.
	defer r.handleMu.Unlock()
	defer r.registrationMu.Unlock()
	var released, detachedReleased uint64
	for _, claim := range group.claims {
		if err := r.validateClaimForReleaseLocked(claim, false); err != nil {
			_ = r.poisonRegistrationLocked(err)
			continue
		}
		reg := claim.reg
		if claim.tombstone {
			if reg.status != streamRegistrationStale || registrationIsActive(reg) {
				_ = r.poisonRegistrationLocked(fmt.Errorf("release control tombstone is active"))
				continue
			}
			claim.releaseSettled = true
			continue
		}
		if registrationIsActive(reg) {
			if group.plan == nil {
				provedClaim, err := r.validateRouteReleaseLocked(reg)
				if err != nil || provedClaim != claim {
					if err == nil {
						err = fmt.Errorf("%w: single release route claim disagrees", ErrRegistrationInvariant)
					}
					_ = r.poisonRegistrationLocked(err)
					continue
				}
			}
			if r.releaseProvedOwnedRouteLocked(reg, claim, true) {
				detachedReleased++
			}
			released++
			if registrationIsActive(reg) {
				_ = r.poisonRegistrationLocked(fmt.Errorf("release control failed to invalidate exact route"))
				continue
			}
			claim.releaseSettled = true
			continue
		}
		// Global Forget and earlier idempotent release always publish the
		// tombstone bit under these same locks. Inactive-without-tombstone is
		// therefore duplicated-state corruption, never an ordinary no-op.
		_ = r.poisonRegistrationLocked(fmt.Errorf("release control found inactive live claim"))
	}
	if released != 0 {
		r.commitRegistrationRouteReleaseTotals(released, detachedReleased, released, released)
	}
}

// prepareExclusiveRegistrationSetCommitLocked drops the proved exclusive map
// and publishes empty owner-index headers in O(1). Each worker later clears its
// disjoint physical index ranges and atomically adds distinct route/claim
// targets to the authoritative hierarchical free sets.
func (r *Runtime) prepareExclusiveRegistrationSetCommitLocked(_ []registrationReleaseGroup) {
	clear(r.handleByIdentity)
	r.claimByOwnerIdentity.live = 0
	r.claimByOwnerHandle.live = 0
}

// commitExclusiveRegistrationGroup writes only shard-owned registrations,
// distinct handle/claim free-set targets, and disjoint owner-index ranges. It
// runs after the exact proof and performs no validation, locking, or allocation.
func (r *Runtime) commitExclusiveRegistrationGroup(group *registrationReleaseGroup) {
	var claimsRetired, claimsFreed, handleSlotsRetired, handleSlotsFreed, tombstonesReleased uint32
	var released, detachedReleased uint32
	for _, claim := range group.claims {
		reg := claim.reg
		reg.owner = nil
		reg.claim = 0
		if !claim.tombstone {
			slot := reg.slot
			slot.active.Store(nil)
			if reg.machineState == nil {
				detachedReleased++
			}
			if slot.generation >= uint32(streamHandleGenerationMask)-1 {
				slot.generation = uint32(streamHandleGenerationMask)
				handleSlotsRetired++
			} else {
				slot.generation++
				r.handleFree.commitExclusiveAddNoCount(reg.slotIndex)
				handleSlotsFreed++
			}
			reg.status = streamRegistrationStale
			reg.machineState = nil
			released++
		} else {
			tombstonesReleased++
		}
		index, generation := claim.arenaIndex, claim.generation
		*claim = registrationClaim{arenaIndex: index, generation: generation}
		if generation >= ^uint32(0)-1 {
			claim.generation = ^uint32(0)
			claimsRetired++
			continue
		}
		claim.generation++
		r.claimFree.commitExclusiveAddNoCount(index)
		claimsFreed++
	}
	identityStart, identityEnd := registrationValidationRange(
		len(r.claimByOwnerIdentity.buckets), group.validationIndex, group.validationGroups,
	)
	handleStart, handleEnd := registrationValidationRange(
		len(r.claimByOwnerHandle.buckets), group.validationIndex, group.validationGroups,
	)
	clear(r.claimByOwnerIdentity.buckets[identityStart:identityEnd])
	clear(r.claimByOwnerHandle.buckets[handleStart:handleEnd])
	group.commitClaimsRetired = claimsRetired
	group.commitClaimsFreed = claimsFreed
	group.commitHandleSlotsRetired = handleSlotsRetired
	group.commitHandleSlotsFreed = handleSlotsFreed
	group.commitReleased = released
	group.commitDetachedReleased = detachedReleased
	group.commitTombstonesReleased = tombstonesReleased
}

// finalizeExclusiveRegistrationSetCommitLocked runs only after every parked
func (r *Runtime) finalizeExclusiveRegistrationSetCommitLocked(s *RegistrationSet, groups []registrationReleaseGroup) error {
	var released, detachedReleased, tombstonesReleased uint64
	var claimsRetired, claimsFreed, handleSlotsRetired, handleSlotsFreed uint32
	for i := range groups {
		released += uint64(groups[i].commitReleased)
		detachedReleased += uint64(groups[i].commitDetachedReleased)
		tombstonesReleased += uint64(groups[i].commitTombstonesReleased)
		claimsRetired += groups[i].commitClaimsRetired
		claimsFreed += groups[i].commitClaimsFreed
		handleSlotsRetired += groups[i].commitHandleSlotsRetired
		handleSlotsFreed += groups[i].commitHandleSlotsFreed
	}
	r.claimFree.commitExclusiveCount(claimsFreed)
	r.handleFree.commitExclusiveCount(handleSlotsFreed)
	r.claimSlotsRetired += claimsRetired
	r.handleSlotsRetired += handleSlotsRetired
	r.claimsLive = 0
	s.head, s.tail = 0, 0
	s.claimCount = 0
	s.identityEntries = 0
	s.handleEntries = 0
	if released != 0 {
		r.commitRegistrationRouteReleaseTotals(released, detachedReleased, released, 0)
	}
	if tombstonesReleased != 0 {
		r.commitTombstoneClaimRelease(tombstonesReleased)
	}
	if err := r.validateClaimAllocatorConservationLocked(); err != nil {
		return err
	}
	return r.validateRouteAllocatorConservationLocked()
}

// validateClaimForReleaseLocked re-proves the immutable claim locator and the
// exact route relationship needed by a shard release control. Close's
// admission-first scrub has already proved both owner indexes, and set.mu is
// retained until all controls and caller-side unlinks finish, so no legal
// owner mutation can change those indexes in this interval. Global Forget may
// only turn this exact claim into a tombstone under these same Runtime locks.
func (r *Runtime) validateClaimForReleaseLocked(claim *registrationClaim, routeMapRetained bool) error {
	if claim == nil || claim.owner == nil || claim.reg == nil || !claim.listed ||
		claim.generation == 0 || claim.ordinal == 0 || claim.reg.shard == nil ||
		claim.reg.shard.index < 0 || claim.reg.shard.index >= len(r.shards) ||
		r.shards[claim.reg.shard.index] != claim.reg.shard {
		return fmt.Errorf("%w: release claim metadata disagrees", ErrRegistrationInvariant)
	}
	// The scrub proved this arena pointer before the scratch escaped the
	// Runtime locks. set.mu prevents every legal free/reuse until Close ends,
	// so reconstructing the locator avoids a redundant page-table walk on each
	// worker classification.
	ref := makeRegistrationClaimRef(claim.arenaIndex, claim.generation)
	reg := claim.reg
	if reg.owner != claim.owner || reg.claim != ref {
		return fmt.Errorf("%w: release claim route ownership disagrees", ErrRegistrationInvariant)
	}
	if claim.tombstone {
		if reg.status != streamRegistrationStale || registrationIsActive(reg) {
			return fmt.Errorf("%w: release tombstone route disagrees", ErrRegistrationInvariant)
		}
		return nil
	}
	if reg.status != streamRegistrationActive || reg.slot == nil || reg.slot.active.Load() != reg ||
		(!routeMapRetained && r.handleByIdentity[reg.key] != reg) {
		return fmt.Errorf("%w: release claim active route disagrees", ErrRegistrationInvariant)
	}
	return nil
}

// releaseProvedOwnedRouteLocked is the mutation half of the immediately
// preceding validateClaimForReleaseLocked call. Both Runtime locks remain held
// between proof and commit, so repeating route/claim hashing here would add no
// safety and would make grouped Close serialize redundant work on every shard.
func (r *Runtime) releaseProvedOwnedRouteLocked(reg *streamRegistration, claim *registrationClaim, deleteRouteMap bool) (wasDetached bool) {
	reg.slot.active.Store(nil)
	wasDetached = reg.machineState == nil
	if deleteRouteMap {
		delete(r.handleByIdentity, reg.key)
	}
	reg.status = streamRegistrationStale
	reg.machineState = nil
	claim.tombstone = true
	r.releaseHandleSlotLocked(reg.slot, reg.slotIndex)
	return wasDetached
}

// StaleHandleSampleCount counts worker-side samples that lost an explicit
// route invalidation race. TTL detach is not stale and is not included.
func (r *Runtime) StaleHandleSampleCount() uint64 { return r.staleHandleSamples.Load() }

// StateCreationErrorCount counts lazy registered-route attach failures. The
// failed sample is never replayed; the next sample retries attachment.
func (r *Runtime) StateCreationErrorCount() uint64 { return r.stateCreationErrors.Load() }

// RegistrationInvariantFailureCount is a saturating Runtime-lifetime health
// counter. A non-zero value means registration control is poisoned.
func (r *Runtime) RegistrationInvariantFailureCount() uint64 {
	return r.registrationInvariantFailures.Load()
}

// validateRouteAllocatorConservationLocked proves the stable route-slot
// partition in O(1). A reservation temporarily leaves one slot unpublished,
// but it is always published or rolled back under the same handleMu hold.
func (r *Runtime) validateRouteAllocatorConservationLocked() error {
	return r.handleFree.validateConservationLocked(
		r.handleSlotsCreated, uint32(len(r.handleByIdentity)), r.handleSlotsRetired, r.registrationCapacity,
	)
}

func (r *Runtime) reserveRouteLocked(id StreamID, key string, sh *shard, owner *RegistrationSet, claim registrationClaimRef) (*streamRegistration, routeReservation, error) {
	if err := r.validateRouteAllocatorConservationLocked(); err != nil {
		return nil, routeReservation{}, r.poisonRegistrationLocked(err)
	}
	var slot *streamHandleSlot
	var slotIndex uint32
	reuse := false
	if reusableIndex, reusable, err := r.handleFree.peekLocked(r.handleSlotsCreated); err != nil {
		return nil, routeReservation{}, r.poisonRegistrationLocked(err)
	} else if reusable {
		slotIndex = reusableIndex
		if slotIndex >= r.handleSlotsCreated || slotIndex >= r.registrationCapacity {
			return nil, routeReservation{}, r.poisonRegistrationLocked(fmt.Errorf("free route slot %d exceeds created/capacity bounds", slotIndex))
		}
		var ok bool
		slot, ok = r.handleSlot(slotIndex)
		if !ok || slot == nil {
			return nil, routeReservation{}, r.poisonRegistrationLocked(fmt.Errorf("free route slot %d is not materialized", slotIndex))
		}
		if slot.generation == 0 || slot.generation >= uint32(streamHandleGenerationMask) {
			return nil, routeReservation{}, r.poisonRegistrationLocked(fmt.Errorf("free route slot %d has invalid generation %d", slotIndex, slot.generation))
		}
		if slot.active.Load() != nil {
			return nil, routeReservation{}, r.poisonRegistrationLocked(fmt.Errorf("free route slot %d is active", slotIndex))
		}
		reuse = true
	} else {
		if r.handleSlotsCreated >= r.registrationCapacity {
			saturatingIncrement(&r.routeCapacityExhaustions)
			return nil, routeReservation{}, fmt.Errorf("%w: Runtime reached its %d-route limit", ErrStreamHandleCapacity, r.registrationCapacity)
		}
		slotIndex = r.handleSlotsCreated
	}

	scope := r.handleScope.Load()
	if scope == 0 {
		if r.handleSlotsCreated != 0 {
			return nil, routeReservation{}, r.poisonRegistrationLocked(fmt.Errorf("created route slots lost their Runtime scope"))
		}
		var err error
		scope, err = r.handleScopes.allocate()
		if err != nil {
			if errors.Is(err, ErrStreamHandleCapacity) {
				saturatingIncrement(&r.routeCapacityExhaustions)
			}
			return nil, routeReservation{}, err
		}
		r.handleScope.Store(scope)
	}
	if reuse {
		if err := r.handleFree.removeLocked(slotIndex); err != nil {
			return nil, routeReservation{}, r.poisonRegistrationLocked(err)
		}
	} else {
		slot = r.ensureHandleSlotLocked(slotIndex)
		if slot.active.Load() != nil || slot.generation != 0 || r.handleFree.contains(slotIndex) {
			return nil, routeReservation{}, r.poisonRegistrationLocked(fmt.Errorf("new route slot %d is not pristine", slotIndex))
		}
		freePreparation, err := r.handleFree.prepareReservationLocked(slotIndex)
		if err != nil {
			return nil, routeReservation{}, r.poisonRegistrationLocked(err)
		}
		slot.generation = 1
		r.handleSlotsCreated++
		reg := &streamRegistration{
			id: id, key: key, handle: encodeStreamHandle(scope, slot.generation, slotIndex),
			shard: sh, slot: slot, slotIndex: slotIndex,
			owner: owner, claim: claim, status: streamRegistrationActive,
		}
		return reg, routeReservation{freePreparation: freePreparation, newSlot: true}, nil
	}
	reg := &streamRegistration{
		id: id, key: key, handle: encodeStreamHandle(scope, slot.generation, slotIndex),
		shard: sh, slot: slot, slotIndex: slotIndex,
		owner: owner, claim: claim, status: streamRegistrationActive,
	}
	return reg, routeReservation{}, nil
}

// rollbackReservedRouteLocked returns an unpublished reservation to the exact
// allocator state that preceded reserveRouteLocked. It is used only before
// slot.active publication, so no producer can observe the transient route.
func (r *Runtime) rollbackReservedRouteLocked(reg *streamRegistration, reservation routeReservation) {
	if reg == nil || reg.slot == nil || reg.slot.active.Load() != nil {
		_ = r.poisonRegistrationLocked(fmt.Errorf("unpublished route rollback metadata disagrees"))
		return
	}
	if reservation.newSlot {
		if r.handleSlotsCreated == 0 || reg.slotIndex+1 != r.handleSlotsCreated || reg.slot.generation != 1 || r.handleFree.contains(reg.slotIndex) {
			_ = r.poisonRegistrationLocked(fmt.Errorf("new route rollback does not name the allocation tail"))
			return
		}
		reg.slot.generation = 0
		r.handleSlotsCreated--
		r.rollbackHandleMaterializationLocked(reg.slotIndex)
		r.handleFree.rollbackPreparationLocked(reservation.freePreparation)
		if err := r.validateRouteAllocatorConservationLocked(); err != nil {
			_ = r.poisonRegistrationLocked(err)
		}
		return
	}
	if reg.slot.generation == 0 || reg.slot.generation >= uint32(streamHandleGenerationMask) || r.handleFree.contains(reg.slotIndex) {
		_ = r.poisonRegistrationLocked(fmt.Errorf("reused route rollback metadata disagrees"))
		return
	}
	if err := r.handleFree.addLocked(reg.slotIndex); err != nil {
		_ = r.poisonRegistrationLocked(err)
		return
	}
	if err := r.validateRouteAllocatorConservationLocked(); err != nil {
		_ = r.poisonRegistrationLocked(err)
	}
}

func (r *Runtime) rollbackHandleMaterializationLocked(slotIndex uint32) {
	rootIndex, branchIndex, pageIndex := handleSlotIndexes(slotIndex)
	if pageIndex != 0 {
		return
	}
	root := r.handleRoot.Load()
	if root == nil {
		return
	}
	branch := root.branches[rootIndex].Load()
	if branch == nil {
		return
	}
	branch.pages[branchIndex].Store(nil)
	if branchIndex == 0 {
		root.branches[rootIndex].Store(nil)
	}
	if slotIndex == 0 {
		r.handleRoot.Store(nil)
	}
}

func (r *Runtime) ensureRegistrationIndexesLocked(withClaims bool) error {
	if r.handleByIdentity == nil {
		r.handleByIdentity = make(map[string]*streamRegistration)
	}
	if !withClaims {
		return nil
	}
	r.claimByOwnerIdentity.kind = registrationClaimIdentityIndex
	r.claimByOwnerHandle.kind = registrationClaimHandleIndex
	if !r.claimByOwnerIdentity.seeded {
		r.claimByOwnerIdentity.seed = maphash.MakeSeed()
		r.claimByOwnerIdentity.seeded = true
	}
	if !r.claimByOwnerHandle.seeded {
		r.claimByOwnerHandle.seed = maphash.MakeSeed()
		r.claimByOwnerHandle.seeded = true
	}
	needed := r.claimsLive + 1
	target, err := registrationClaimIndexSize(needed)
	if err != nil {
		return err
	}
	if len(r.claimByOwnerIdentity.buckets) >= target && len(r.claimByOwnerHandle.buckets) >= target {
		return nil
	}
	if r.claimSlotsCreated != 0 {
		if err := r.auditRegistrationClaimIndexesLocked(); err != nil {
			return err
		}
	}
	identity, err := r.claimByOwnerIdentity.rebuilt(r, target)
	if err != nil {
		return err
	}
	handle, err := r.claimByOwnerHandle.rebuilt(r, target)
	if err != nil {
		return err
	}
	// Publish both rebuilt views only after each complete local table has
	// validated and inserted every old locator exactly once.
	r.claimByOwnerIdentity = identity
	r.claimByOwnerHandle = handle
	return nil
}

func (r *Runtime) routeCapacityAvailableLocked() bool {
	return r.handleFree.countValue() != 0 || r.handleSlotsCreated < r.registrationCapacity
}

func (r *Runtime) routeClaimLocked(reg *streamRegistration) (*registrationClaim, error) {
	if reg == nil {
		return nil, fmt.Errorf("%w: nil route", ErrRegistrationInvariant)
	}
	if reg.owner == nil {
		if reg.claim != 0 {
			return nil, fmt.Errorf("%w: raw route retains owner claim locator", ErrRegistrationInvariant)
		}
		return nil, nil
	}
	if reg.claim == 0 {
		return nil, fmt.Errorf("%w: owned route lost claim locator", ErrRegistrationInvariant)
	}
	claim, err := r.resolveRegistrationClaimRefLocked(reg.claim)
	if err != nil {
		return nil, err
	}
	if claim.owner != reg.owner || claim.reg != reg {
		return nil, fmt.Errorf("%w: route claim ownership/back-reference disagrees", ErrRegistrationInvariant)
	}
	return claim, nil
}

// validateRouteReleaseLocked proves every route, allocator, ownership, and
// counter view that release will mutate. Callers performing a multi-route
// commit must run it for every live route before publishing any shard work.
func (r *Runtime) validateRouteReleaseLocked(reg *streamRegistration) (*registrationClaim, error) {
	return r.validateRouteReleaseWithAllocatorProofLocked(reg, registrationAllocatorProof{})
}

func (r *Runtime) validateRouteReleaseWithAllocatorProofLocked(reg *streamRegistration, proof registrationAllocatorProof) (*registrationClaim, error) {
	if reg == nil || reg.status != streamRegistrationActive || !registrationIsActive(reg) {
		return nil, fmt.Errorf("%w: route is not active", ErrRegistrationInvariant)
	}
	if err := r.validateActiveRouteLocked(reg.key, reg); err != nil {
		return nil, err
	}
	// Prove the physical slot and all handle views before changing any published
	// lifecycle state. The max generation is the retired sentinel, and a valid
	// but mismatched generation is still an ABA/invariant failure.
	slot, ok := r.handleSlot(reg.slotIndex)
	scope, generation, handleIndex, handleOK := decodeStreamHandle(reg.handle)
	if !ok || slot != reg.slot || reg.slotIndex >= r.handleSlotsCreated ||
		reg.slotIndex >= r.registrationCapacity || slot.generation == 0 ||
		slot.generation >= uint32(streamHandleGenerationMask) ||
		r.handleByIdentity[reg.key] != reg || !handleOK || scope != r.handleScope.Load() ||
		generation != slot.generation || handleIndex != reg.slotIndex {
		return nil, fmt.Errorf("%w: route is not releasable", ErrRegistrationInvariant)
	}
	var storage [MaxStreamKeyBytes]byte
	probe, _ := canonicalStreamProbe(reg.id, &storage)
	if probe != reg.key || reg.shard != r.shards[fnv32a(reg.id)%uint32(len(r.shards))] {
		return nil, fmt.Errorf("%w: route canonical identity/shard disagrees", ErrRegistrationInvariant)
	}
	if !proof.validated {
		if err := r.validateRouteAllocatorConservationLocked(); err != nil {
			return nil, err
		}
	}
	if !proof.handleFreeEmpty {
		if err := r.handleFree.validateExclusiveAddLocked(reg.slotIndex); err != nil {
			return nil, err
		}
	}
	claim, err := r.routeClaimLocked(reg)
	if err != nil {
		return nil, err
	}
	if claim != nil && !proof.claimFreeEmpty {
		if proof.validated {
			if err := r.validateRegistrationClaimFreeTargetLocked(claim); err != nil {
				return nil, err
			}
		} else {
			if err := r.validateRegistrationClaimFreeLocked(claim); err != nil {
				return nil, err
			}
		}
	}
	if err := r.validateRegistrationRouteCountersLocked(reg); err != nil {
		return nil, err
	}
	return claim, nil
}

func (r *Runtime) releaseRouteLocked(reg *streamRegistration, tombstone bool) error {
	if reg == nil || reg.status != streamRegistrationActive || !registrationIsActive(reg) {
		return nil
	}
	claim, err := r.validateRouteReleaseLocked(reg)
	if err != nil {
		return err
	}
	detached := uint64(0)
	if reg.machineState == nil {
		detached = 1
	}
	setOwned, tombstones := uint64(0), uint64(0)
	if reg.owner != nil {
		setOwned = 1
		if tombstone {
			tombstones = 1
		}
	}
	r.commitRegistrationRouteReleaseTotals(1, detached, setOwned, tombstones)
	reg.slot.active.Store(nil)
	if r.handleByIdentity[reg.key] == reg {
		delete(r.handleByIdentity, reg.key)
	}
	reg.status = streamRegistrationStale
	reg.machineState = nil
	if tombstone && claim != nil {
		claim.tombstone = true
	}
	r.releaseHandleSlotLocked(reg.slot, reg.slotIndex)
	return nil
}

func (r *Runtime) releaseHandleSlotLocked(slot *streamHandleSlot, slotIndex uint32) {
	slot.active.Store(nil)
	if slot.generation >= uint32(streamHandleGenerationMask)-1 {
		slot.generation = uint32(streamHandleGenerationMask)
		r.handleSlotsRetired++
		return // permanently retired; wrapping would reintroduce ABA
	}
	slot.generation++
	r.handleFree.commitExclusiveAdd(slotIndex)
}

func (r *Runtime) resolveRegistration(handle StreamHandle) (*streamRegistration, error) {
	scope, _, slotIndex, ok := decodeStreamHandle(handle)
	if !ok {
		return nil, ErrInvalidStreamHandle
	}
	if scope != r.handleScope.Load() {
		return nil, ErrForeignStreamHandle
	}
	slot, ok := r.handleSlot(slotIndex)
	if !ok {
		return nil, ErrStaleStreamHandle
	}
	reg := slot.active.Load()
	if reg == nil || reg.handle != handle {
		return nil, ErrStaleStreamHandle
	}
	return reg, nil
}

// validateForgetHandleRouting proves only immutable route selection before a
// control is enqueued. Residency and gauges are shard-owned and deliberately
// excluded until the worker reaches this item behind its queue barrier.
func (r *Runtime) validateForgetHandleRouting(reg *streamRegistration) (*shard, error) {
	r.registrationMu.Lock()
	r.handleMu.Lock()
	defer r.handleMu.Unlock()
	defer r.registrationMu.Unlock()
	if !registrationIsActive(reg) {
		return nil, ErrStaleStreamHandle
	}
	if err := r.validateActiveRouteLocked(reg.key, reg); err != nil {
		return nil, r.poisonRegistrationLocked(err)
	}
	return reg.shard, nil
}

func registrationIsActive(reg *streamRegistration) bool {
	return reg != nil && reg.slot != nil && reg.slot.active.Load() == reg
}

// preflightForgetRouteOnShard runs before a Forget worker reads Machine state,
// allocates a snapshot epoch, or mutates a route. Queue ordering makes the
// owning shard's residency stable while the registry locks prove all global
// route, gauge, ownership, index, list, and allocator views.
func (r *Runtime) preflightForgetRouteOnShard(sh *shard, id StreamID, exact *streamRegistration) (*streamRegistration, error) {
	var storage [MaxStreamKeyBytes]byte
	probe, _ := canonicalStreamProbe(id, &storage)
	r.registrationMu.Lock()
	r.handleMu.Lock()
	defer r.handleMu.Unlock()
	defer r.registrationMu.Unlock()
	reg := r.handleByIdentity[probe]
	if exact != nil && reg != exact {
		return nil, ErrStaleStreamHandle
	}
	if reg == nil {
		return nil, nil
	}
	if reg.shard != sh {
		return nil, r.poisonRegistrationLocked(fmt.Errorf("%w: Forget route reached a noncanonical shard", ErrRegistrationInvariant))
	}
	claim, err := r.validateRouteReleaseLocked(reg)
	if err != nil {
		return nil, r.poisonRegistrationLocked(err)
	}
	if claim != nil {
		if err := r.validateOwnedClaimControlLocked(reg.owner, claim, true, false); err != nil {
			return nil, r.poisonRegistrationLocked(err)
		}
	}
	return reg, nil
}

// attachRegistrationForState is called only after cold legacy Machine
// creation. It reconciles a pre-existing identity route without adding a
// registration lookup or lock to steady legacy Submit/SubmitBatch.
func (r *Runtime) attachRegistrationForState(id StreamID, ss *streamState) {
	var storage [MaxStreamKeyBytes]byte
	probe, _ := canonicalStreamProbe(id, &storage)
	r.registrationMu.Lock()
	r.handleMu.Lock()
	if reg := r.handleByIdentity[probe]; reg != nil && reg.machineState == nil && registrationIsActive(reg) {
		if !r.noteRegistrationRouteAttached() {
			_ = r.poisonRegistrationLocked(fmt.Errorf("%w: legacy attachment residency disagrees", ErrRegistrationInvariant))
		} else {
			reg.machineState = ss
		}
	}
	r.handleMu.Unlock()
	r.registrationMu.Unlock()
}

// detachRegistrationForState is TTL/idle-only. It clears worker-owned
// residency but deliberately leaves the identity route and generation live.
func (r *Runtime) detachRegistrationForState(id StreamID, ss *streamState) {
	var storage [MaxStreamKeyBytes]byte
	probe, _ := canonicalStreamProbe(id, &storage)
	r.registrationMu.Lock()
	r.handleMu.Lock()
	if reg := r.handleByIdentity[probe]; reg != nil && reg.machineState == ss && registrationIsActive(reg) {
		if !r.noteRegistrationRouteDetached() {
			_ = r.poisonRegistrationLocked(fmt.Errorf("%w: registration detachment residency disagrees", ErrRegistrationInvariant))
		} else {
			reg.machineState = nil
		}
	}
	r.handleMu.Unlock()
	r.registrationMu.Unlock()
}

// invalidateRegistrationForState invalidates the active route for id. When
// exact is non-nil, the identity index must still name that exact generation.
// A nil ss means the caller proved there is no resident Machine; an attached
// route in that case is corruption, not a detachable success.
func (r *Runtime) invalidateRegistrationForState(id StreamID, ss *streamState, exact *streamRegistration) (bool, error) {
	var storage [MaxStreamKeyBytes]byte
	probe, _ := canonicalStreamProbe(id, &storage)
	r.registrationMu.Lock()
	r.handleMu.Lock()
	defer r.handleMu.Unlock()
	defer r.registrationMu.Unlock()
	reg := r.handleByIdentity[probe]
	if reg == nil {
		if exact != nil {
			return false, r.poisonRegistrationLocked(fmt.Errorf("exact route is absent from identity index"))
		}
		return false, nil
	}
	if !registrationIsActive(reg) || (exact != nil && reg != exact) {
		return true, r.poisonRegistrationLocked(fmt.Errorf("identity index no longer names the exact active route"))
	}
	if ss == nil {
		if reg.machineState != nil {
			return true, r.poisonRegistrationLocked(fmt.Errorf("route remains attached without resident stream state"))
		}
	} else if reg.machineState != nil && reg.machineState != ss {
		return true, r.poisonRegistrationLocked(fmt.Errorf("route is attached to conflicting stream state"))
	}
	if reg.owner != nil {
		claim, err := r.routeClaimLocked(reg)
		if err != nil {
			return true, r.poisonRegistrationLocked(err)
		}
		if err := r.validateOwnedClaimControlLocked(reg.owner, claim, true, false); err != nil {
			return true, r.poisonRegistrationLocked(err)
		}
	}
	if err := r.releaseRouteLocked(reg, true); err != nil {
		return true, r.poisonRegistrationLocked(err)
	}
	return true, nil
}

func (r *Runtime) invalidateDetachedRegistration(id StreamID) (bool, error) {
	return r.invalidateRegistrationForState(id, nil, nil)
}

func (r *Runtime) validateIdentityLocatorLocked(key registrationIdentityKey, loc registrationClaimLocator) (*registrationClaim, error) {
	claim := loc.claim
	if claim == nil || claim.generation != loc.generation || claim.owner != key.owner ||
		claim.reg == nil || claim.reg.key != key.key || !claim.listed {
		return nil, fmt.Errorf("%w: owner identity locator disagrees", ErrRegistrationInvariant)
	}
	ref, err := r.registrationClaimRefLocked(claim)
	if err != nil || ref != loc.ref {
		return nil, fmt.Errorf("%w: owner identity arena locator disagrees", ErrRegistrationInvariant)
	}
	if err := r.validateClaimViewsLocked(claim); err != nil {
		return nil, err
	}
	return claim, nil
}

func (r *Runtime) validateRegistrationCanonicalRouteLocked(reg *streamRegistration) error {
	if reg == nil || reg.shard == nil || len(r.shards) == 0 {
		return fmt.Errorf("%w: route canonical metadata is incomplete", ErrRegistrationInvariant)
	}
	var storage [MaxStreamKeyBytes]byte
	probe, _ := canonicalStreamProbe(reg.id, &storage)
	if probe != reg.key || reg.shard != r.shards[fnv32a(reg.id)%uint32(len(r.shards))] {
		return fmt.Errorf("%w: route canonical identity/shard disagrees", ErrRegistrationInvariant)
	}
	return nil
}

func (r *Runtime) validateActiveRouteLocked(key string, reg *streamRegistration) error {
	if reg == nil || reg.slot == nil || reg.shard == nil || reg.key != key ||
		reg.status != streamRegistrationActive || !registrationIsActive(reg) ||
		reg.slotIndex >= r.handleSlotsCreated || r.handleByIdentity[key] != reg {
		return fmt.Errorf("%w: identity route index disagrees", ErrRegistrationInvariant)
	}
	slot, ok := r.handleSlot(reg.slotIndex)
	if !ok || slot != reg.slot || slot.active.Load() != reg {
		return fmt.Errorf("%w: identity route physical slot disagrees", ErrRegistrationInvariant)
	}
	if err := r.validateRegistrationCanonicalRouteLocked(reg); err != nil {
		return err
	}
	scope, generation, slotIndex, ok := decodeStreamHandle(reg.handle)
	if !ok || slot.generation >= uint32(streamHandleGenerationMask) || scope != r.handleScope.Load() ||
		generation != slot.generation || slotIndex != reg.slotIndex {
		return fmt.Errorf("%w: identity route handle disagrees", ErrRegistrationInvariant)
	}
	if reg.owner == nil {
		if reg.claim != 0 {
			return fmt.Errorf("%w: raw identity route retains an owner claim", ErrRegistrationInvariant)
		}
		return nil
	}
	claim, err := r.routeClaimLocked(reg)
	if err != nil || claim.reg.handle != reg.handle || claim.tombstone || !claim.listed {
		return fmt.Errorf("%w: owned identity route claim disagrees", ErrRegistrationInvariant)
	}
	return nil
}

func (r *Runtime) validateHandleLocatorLocked(key registrationHandleKey, loc registrationClaimLocator) (*registrationClaim, error) {
	claim := loc.claim
	if claim == nil || claim.generation != loc.generation || claim.owner != key.owner ||
		claim.reg == nil || claim.reg.handle != key.handle || !claim.listed {
		return nil, fmt.Errorf("%w: owner handle locator disagrees", ErrRegistrationInvariant)
	}
	ref, err := r.registrationClaimRefLocked(claim)
	if err != nil || ref != loc.ref {
		return nil, fmt.Errorf("%w: owner handle arena locator disagrees", ErrRegistrationInvariant)
	}
	if err := r.validateClaimViewsLocked(claim); err != nil {
		return nil, err
	}
	return claim, nil
}

func (r *Runtime) validateClaimViewsLocked(claim *registrationClaim) error {
	if r.claimByOwnerIdentity.live != r.claimsLive || r.claimByOwnerHandle.live != r.claimsLive {
		return fmt.Errorf("%w: claim owner-index live headers disagree", ErrRegistrationInvariant)
	}
	if err := r.validateClaimAllocatorConservationLocked(); err != nil {
		return err
	}
	if claim == nil || claim.owner == nil || claim.generation == 0 || claim.generation == ^uint32(0) || claim.ordinal == 0 || claim.reg == nil ||
		claim.reg.shard == nil || claim.reg.shard.index < 0 || claim.reg.shard.index >= len(r.shards) || !claim.listed {
		return fmt.Errorf("%w: claim metadata disagrees", ErrRegistrationInvariant)
	}
	ref, err := r.registrationClaimRefLocked(claim)
	if err != nil {
		return err
	}
	if err := r.claimByOwnerIdentity.validateClaimHash(claim); err != nil {
		return err
	}
	if err := r.claimByOwnerHandle.validateClaimHash(claim); err != nil {
		return err
	}
	if err := r.validateRegistrationCanonicalRouteLocked(claim.reg); err != nil {
		return err
	}
	identityKey := registrationIdentityKey{owner: claim.owner, key: claim.reg.key}
	identityLoc, identityOK, err := r.claimByOwnerIdentity.lookup(r, identityKey.owner, identityKey.key, 0)
	if err != nil {
		return err
	}
	handleKey := registrationHandleKey{owner: claim.owner, handle: claim.reg.handle}
	handleLoc, handleOK, err := r.claimByOwnerHandle.lookup(r, handleKey.owner, "", handleKey.handle)
	if err != nil {
		return err
	}
	if !identityOK || !handleOK || identityLoc.claim != claim || handleLoc.claim != claim ||
		identityLoc.ref != ref || handleLoc.ref != ref || identityLoc.generation != claim.generation || handleLoc.generation != claim.generation {
		return fmt.Errorf("%w: claim owner indexes disagree", ErrRegistrationInvariant)
	}
	return r.validateClaimRouteViewsLocked(claim, ref)
}

func (r *Runtime) validateClaimRouteViewsLocked(claim *registrationClaim, ref registrationClaimRef) error {
	if claim.tombstone {
		if claim.reg.status != streamRegistrationStale || claim.reg.claim != ref ||
			claim.reg.owner != claim.owner || registrationIsActive(claim.reg) {
			return fmt.Errorf("%w: tombstone route metadata disagrees", ErrRegistrationInvariant)
		}
		return nil
	}
	if claim.reg.claim != ref || claim.reg.owner != claim.owner ||
		!registrationIsActive(claim.reg) || r.handleByIdentity[claim.reg.key] != claim.reg {
		return fmt.Errorf("%w: live claim route disagrees", ErrRegistrationInvariant)
	}
	return nil
}

// validateOwnedClaimControlLocked builds the complete target-unlink proof for
// one owned control in O(1) expected time: exact reciprocal neighbors or owner
// endpoints, decrementable owner/global counters, both owner-index entries,
// and (when requested) every entry in both backward-shift delete suffixes.
// Close owns the separate O(n) whole-owner audit; single-target controls must
// not turn UnregisterEach into O(n²).
func (r *Runtime) validateOwnedClaimControlLocked(
	owner *RegistrationSet,
	target *registrationClaim,
	requireActive bool,
	preflightDelete bool,
) error {
	if owner == nil || owner.runtime != r || target == nil || target.owner != owner || !target.listed || owner.claimCount == 0 ||
		owner.claimCount > uint64(r.registrationCapacity) || owner.identityEntries != owner.claimCount ||
		owner.handleEntries != owner.claimCount || uint64(r.claimsLive) < owner.claimCount ||
		r.claimByOwnerIdentity.live != r.claimsLive || r.claimByOwnerHandle.live != r.claimsLive {
		return fmt.Errorf("%w: owned control counters disagree", ErrRegistrationInvariant)
	}
	if err := r.validateClaimViewsLocked(target); err != nil {
		return err
	}
	if err := r.validateRegistrationClaimFreeLocked(target); err != nil {
		return err
	}
	code := registrationClaimCode(target.arenaIndex)
	if target.prev == 0 {
		if owner.head != code {
			return fmt.Errorf("%w: owned control head disagrees", ErrRegistrationInvariant)
		}
	} else {
		if owner.head == code {
			return fmt.Errorf("%w: owned control head endpoint disagrees", ErrRegistrationInvariant)
		}
		prev, ok := r.registrationClaimByCodeLocked(target.prev)
		if !ok || !prev.listed || prev.owner != owner || prev.next != code {
			return fmt.Errorf("%w: owned control previous link disagrees", ErrRegistrationInvariant)
		}
	}
	if target.next == 0 {
		if owner.tail != code {
			return fmt.Errorf("%w: owned control tail disagrees", ErrRegistrationInvariant)
		}
	} else {
		if owner.tail == code {
			return fmt.Errorf("%w: owned control tail endpoint disagrees", ErrRegistrationInvariant)
		}
		next, ok := r.registrationClaimByCodeLocked(target.next)
		if !ok || !next.listed || next.owner != owner || next.prev != code {
			return fmt.Errorf("%w: owned control next link disagrees", ErrRegistrationInvariant)
		}
	}
	if owner.claimCount == 1 {
		if owner.head != code || owner.tail != code || target.prev != 0 || target.next != 0 {
			return fmt.Errorf("%w: singleton owned control list disagrees", ErrRegistrationInvariant)
		}
	} else if owner.head == owner.tail || (target.prev == 0 && target.next == 0) ||
		(target.prev != 0 && target.prev == target.next) {
		return fmt.Errorf("%w: multi-claim owned control list disagrees", ErrRegistrationInvariant)
	}
	if requireActive && (target.tombstone || !registrationIsActive(target.reg) || target.reg.status != streamRegistrationActive) {
		return fmt.Errorf("%w: owned Forget target is not a live claim", ErrRegistrationInvariant)
	}
	if !preflightDelete {
		return nil
	}
	identityKey := registrationIdentityKey{owner: owner, key: target.reg.key}
	handleKey := registrationHandleKey{owner: owner, handle: target.reg.handle}
	if _, err := r.claimByOwnerIdentity.prepareDelete(r, identityKey.owner, identityKey.key, 0, target); err != nil {
		return err
	}
	if _, err := r.claimByOwnerHandle.prepareDelete(r, handleKey.owner, "", handleKey.handle, target); err != nil {
		return err
	}
	return nil
}

func (r *Runtime) scrubSetLocked(s *RegistrationSet, countByShard, fullProof bool, allocatorProof registrationAllocatorProof) error {
	if s.claimCount > uint64(r.registrationCapacity) || s.identityEntries != s.claimCount || s.handleEntries != s.claimCount {
		return fmt.Errorf("%w: owner counts disagree", ErrRegistrationInvariant)
	}
	prev := uint32(0)
	code := s.head
	steps := uint64(0)
	lastOrdinal := uint64(0)
	var activeRoutes, detachedRoutes uint64
	for code != 0 {
		steps++
		if steps > uint64(r.registrationCapacity) {
			return fmt.Errorf("%w: owner list exceeds physical capacity", ErrRegistrationInvariant)
		}
		claim, ok := r.registrationClaimByCodeLocked(code)
		if !ok || claim.arenaIndex+1 != code || claim.prev != prev || claim.owner != s || !claim.listed ||
			claim.generation == 0 || claim.generation == ^uint32(0) || claim.ordinal == 0 ||
			claim.ordinal <= lastOrdinal || claim.reg == nil || claim.reg.shard == nil ||
			claim.reg.shard.index < 0 || claim.reg.shard.index >= len(r.shards) ||
			r.shards[claim.reg.shard.index] != claim.reg.shard || claim.closeProof != 0 {
			return fmt.Errorf("%w: owner list link or claim metadata disagrees", ErrRegistrationInvariant)
		}
		if fullProof {
			if claim.tombstone {
				if !allocatorProof.claimFreeEmpty {
					if allocatorProof.validated {
						if err := r.validateRegistrationClaimFreeTargetLocked(claim); err != nil {
							return err
						}
					} else if err := r.validateRegistrationClaimFreeLocked(claim); err != nil {
						return err
					}
				}
			} else {
				if _, err := r.validateRouteReleaseWithAllocatorProofLocked(claim.reg, allocatorProof); err != nil {
					return err
				}
				activeRoutes++
				if claim.reg.machineState == nil {
					detachedRoutes++
				}
			}
			if err := r.validateClaimViewsLocked(claim); err != nil {
				return err
			}
			identityKey := registrationIdentityKey{owner: s, key: claim.reg.key}
			if _, err := r.claimByOwnerIdentity.prepareDelete(r, identityKey.owner, identityKey.key, 0, claim); err != nil {
				return err
			}
			handleKey := registrationHandleKey{owner: s, handle: claim.reg.handle}
			if _, err := r.claimByOwnerHandle.prepareDelete(r, handleKey.owner, "", handleKey.handle, claim); err != nil {
				return err
			}
		}
		if countByShard {
			claim.reg.shard.registrationCloseCount++
		}
		lastOrdinal = claim.ordinal
		prev = code
		code = claim.next
	}
	if prev != s.tail || steps != s.claimCount || (s.claimCount == 0) != (s.head == 0 && s.tail == 0) {
		return fmt.Errorf("%w: owner head/tail/count disagree", ErrRegistrationInvariant)
	}
	if fullProof {
		if err := r.validateRegistrationRouteCounterTotalsLocked(activeRoutes, detachedRoutes, activeRoutes); err != nil {
			return err
		}
	}
	return nil
}

func (r *Runtime) unlinkClaimLocked(s *RegistrationSet, claim *registrationClaim) error {
	if claim == nil || claim.owner != s || !claim.listed {
		return fmt.Errorf("%w: unlink target is not live", ErrRegistrationInvariant)
	}
	if claim.reg == nil || !claim.tombstone {
		return fmt.Errorf("%w: unlink claim is not a settled tombstone", ErrRegistrationInvariant)
	}
	if claim.generation == ^uint32(0) || s.claimCount == 0 || s.identityEntries == 0 ||
		s.handleEntries == 0 || r.claimsLive == 0 {
		return fmt.Errorf("%w: unlink counters or generation are not decrementable", ErrRegistrationInvariant)
	}
	if err := r.validateRegistrationClaimFreeLocked(claim); err != nil {
		return err
	}
	if err := r.validateRegistrationRouteCounterConservationLocked(); err != nil {
		return err
	}
	if r.tombstoneRegistrationClaims.Load() == 0 {
		return fmt.Errorf("%w: unlink tombstone charge is not decrementable", ErrRegistrationInvariant)
	}
	identityKey := registrationIdentityKey{owner: s, key: claim.reg.key}
	handleKey := registrationHandleKey{owner: s, handle: claim.reg.handle}
	if registrationIsActive(claim.reg) {
		return fmt.Errorf("%w: unlink attempted before route settlement", ErrRegistrationInvariant)
	}
	var prevClaim, nextClaim *registrationClaim
	if claim.prev != 0 {
		var ok bool
		prevClaim, ok = r.registrationClaimByCodeLocked(claim.prev)
		if !ok || !prevClaim.listed || prevClaim.owner != s || prevClaim.next != registrationClaimCode(claim.arenaIndex) {
			return fmt.Errorf("%w: unlink previous list link disagrees", ErrRegistrationInvariant)
		}
	} else if s.head != registrationClaimCode(claim.arenaIndex) {
		return fmt.Errorf("%w: unlink head disagrees", ErrRegistrationInvariant)
	}
	if claim.next != 0 {
		var ok bool
		nextClaim, ok = r.registrationClaimByCodeLocked(claim.next)
		if !ok || !nextClaim.listed || nextClaim.owner != s || nextClaim.prev != registrationClaimCode(claim.arenaIndex) {
			return fmt.Errorf("%w: unlink next list link disagrees", ErrRegistrationInvariant)
		}
	} else if s.tail != registrationClaimCode(claim.arenaIndex) {
		return fmt.Errorf("%w: unlink tail disagrees", ErrRegistrationInvariant)
	}
	// Prevalidate both affected probe clusters before either index mutates, so
	// corruption in the second view cannot leave a one-index partial unlink.
	identityPosition, err := r.claimByOwnerIdentity.prepareDelete(r, identityKey.owner, identityKey.key, 0, claim)
	if err != nil {
		return err
	}
	handlePosition, err := r.claimByOwnerHandle.prepareDelete(r, handleKey.owner, "", handleKey.handle, claim)
	if err != nil {
		return err
	}
	r.claimByOwnerIdentity.deletePrepared(r, identityPosition)
	r.claimByOwnerHandle.deletePrepared(r, handlePosition)
	if claim.prev == 0 {
		s.head = claim.next
	} else {
		prevClaim.next = claim.next
	}
	if claim.next == 0 {
		s.tail = claim.prev
	} else {
		nextClaim.prev = claim.prev
	}
	claim.prev, claim.next = 0, 0
	claim.listed = false
	s.claimCount--
	s.identityEntries--
	s.handleEntries--
	r.claimsLive--
	r.commitTombstoneClaimRelease(1)
	r.freeRegistrationClaimValidatedLocked(claim)
	return nil
}

func (r *Runtime) auditRegistrationClaimIndexLocked(index *registrationClaimIndex, mark byte, seen []byte) error {
	if len(index.buckets) == 0 {
		if index.live != 0 {
			return fmt.Errorf("%w: empty owner-index storage has live entries", ErrRegistrationInvariant)
		}
		return nil
	}
	if !index.seeded || !validRegistrationClaimIndexSize(len(index.buckets)) || index.live >= uint32(len(index.buckets)) ||
		uint64(index.live)*4 > uint64(len(index.buckets))*3 {
		return fmt.Errorf("%w: owner-index size/load disagrees", ErrRegistrationInvariant)
	}
	mask := len(index.buckets) - 1
	count := uint32(0)
	for position, ref := range index.buckets {
		if ref == 0 {
			continue
		}
		claim, err := r.resolveRegistrationClaimRefLocked(ref)
		if err != nil {
			return err
		}
		if err := index.validateClaimHash(claim); err != nil {
			return err
		}
		if claim.arenaIndex >= r.claimSlotsCreated || seen[claim.arenaIndex]&mark != 0 {
			return fmt.Errorf("%w: owner-index contains duplicate claim locator", ErrRegistrationInvariant)
		}
		ideal := int(index.claimHash(claim) & uint64(mask))
		for probe, steps := ideal, 0; probe != position; probe, steps = (probe+1)&mask, steps+1 {
			if steps >= len(index.buckets) || index.buckets[probe] == 0 {
				return fmt.Errorf("%w: owner-index locator is outside its probe cluster", ErrRegistrationInvariant)
			}
		}
		seen[claim.arenaIndex] |= mark
		count++
	}
	if count != index.live {
		return fmt.Errorf("%w: owner-index physical/live count disagrees", ErrRegistrationInvariant)
	}
	return nil
}

const registrationClaimOwnerListMark byte = 1 << 3

// auditRegistrationOwnerListLocked proves the authoritative intrusive list
// for one owner. Healthy owners are traversed once: the first arena claim for
// that owner marks the entire list, and later claims observe the mark. A lost
// head/orphan claim triggers one bounded retry and then fails closed.
func (r *Runtime) auditRegistrationOwnerListLocked(owner *RegistrationSet, seen []byte) error {
	if owner == nil || owner.runtime != r || owner.claimCount == 0 ||
		owner.claimCount > uint64(r.registrationCapacity) ||
		owner.identityEntries != owner.claimCount || owner.handleEntries != owner.claimCount ||
		owner.head == 0 || owner.tail == 0 {
		return fmt.Errorf("%w: physical owner header/counts disagree", ErrRegistrationInvariant)
	}
	prev := uint32(0)
	code := owner.head
	steps := uint64(0)
	for code != 0 {
		steps++
		if steps > uint64(r.registrationCapacity) {
			return fmt.Errorf("%w: physical owner list exceeds capacity", ErrRegistrationInvariant)
		}
		claim, ok := r.registrationClaimByCodeLocked(code)
		if !ok || claim.arenaIndex+1 != code || claim.owner != owner || !claim.listed ||
			claim.generation == 0 || claim.generation == ^uint32(0) || claim.ordinal == 0 ||
			claim.reg == nil || claim.prev != prev || claim.arenaIndex >= uint32(len(seen)) ||
			seen[claim.arenaIndex]&3 != 3 {
			return fmt.Errorf("%w: physical owner list claim disagrees", ErrRegistrationInvariant)
		}
		if seen[claim.arenaIndex]&registrationClaimOwnerListMark != 0 {
			return fmt.Errorf("%w: physical owner list repeats a claim", ErrRegistrationInvariant)
		}
		seen[claim.arenaIndex] |= registrationClaimOwnerListMark
		prev = code
		code = claim.next
	}
	if prev != owner.tail || steps != owner.claimCount {
		return fmt.Errorf("%w: physical owner head/tail/count disagree", ErrRegistrationInvariant)
	}
	return nil
}
func (r *Runtime) auditRegistrationClaimIndexesLocked() error {
	if err := r.validateClaimAllocatorConservationLocked(); err != nil {
		return err
	}
	if err := r.claimFree.auditLocked(r.claimSlotsCreated); err != nil {
		return err
	}
	if r.claimSlotsCreated == 0 {
		if r.registrationClaims != nil || !r.claimFree.isZeroValue() || r.claimSlotsRetired != 0 || r.claimsLive != 0 ||
			r.claimByOwnerIdentity.live != 0 || r.claimByOwnerHandle.live != 0 {
			return fmt.Errorf("%w: empty claim arena retains ownership state", ErrRegistrationInvariant)
		}
		return nil
	}
	if r.registrationClaims == nil {
		return fmt.Errorf("%w: materialized claims have no arena root", ErrRegistrationInvariant)
	}
	seen := make([]byte, int(r.claimSlotsCreated))
	if err := r.auditRegistrationClaimIndexLocked(&r.claimByOwnerIdentity, 1, seen); err != nil {
		return err
	}
	if err := r.auditRegistrationClaimIndexLocked(&r.claimByOwnerHandle, 2, seen); err != nil {
		return err
	}

	retired := uint32(0)
	for arenaIndex := uint32(0); arenaIndex < r.claimSlotsCreated; arenaIndex++ {
		claim, ok := r.registrationClaimAtLocked(arenaIndex)
		if !ok || claim.arenaIndex != arenaIndex || claim.generation == 0 {
			return fmt.Errorf("%w: materialized claim slot disagrees", ErrRegistrationInvariant)
		}
		marks := seen[arenaIndex]
		free := r.claimFree.contains(arenaIndex)
		if claim.listed {
			if marks&3 != 3 || free || claim.owner == nil || claim.reg == nil ||
				claim.ordinal == 0 || claim.generation == ^uint32(0) || claim.closeProof != 0 {
				return fmt.Errorf("%w: live claim/index reachability disagrees", ErrRegistrationInvariant)
			}
			if marks&registrationClaimOwnerListMark == 0 {
				if err := r.auditRegistrationOwnerListLocked(claim.owner, seen); err != nil {
					return err
				}
				if seen[arenaIndex]&registrationClaimOwnerListMark == 0 {
					return fmt.Errorf("%w: indexed claim is unreachable from its owner list", ErrRegistrationInvariant)
				}
			}
			continue
		}
		if marks&(3|registrationClaimOwnerListMark) != 0 || claim.owner != nil || claim.reg != nil ||
			claim.ordinal != 0 || claim.prev != 0 || claim.next != 0 || claim.closeProof != 0 ||
			claim.tombstone || claim.releaseSettled {
			return fmt.Errorf("%w: inactive claim retains ownership state", ErrRegistrationInvariant)
		}
		if claim.generation == ^uint32(0) {
			if free {
				return fmt.Errorf("%w: retired claim appears reusable", ErrRegistrationInvariant)
			}
			retired++
		} else if !free {
			return fmt.Errorf("%w: reusable claim is absent from free set", ErrRegistrationInvariant)
		}
	}
	freeCount := r.claimFree.countValue()
	if retired != r.claimSlotsRetired || r.claimsLive+freeCount+retired != r.claimSlotsCreated ||
		r.claimByOwnerIdentity.live != r.claimsLive || r.claimByOwnerHandle.live != r.claimsLive {
		return fmt.Errorf("%w: claim arena/index counts disagree", ErrRegistrationInvariant)
	}
	return nil
}

func (r *Runtime) auditOwnerIndexesLocked() error {
	if err := r.auditHandleSlotsLocked(); err != nil {
		return err
	}
	if err := r.auditRegistrationClaimIndexesLocked(); err != nil {
		return err
	}
	if len(r.handleByIdentity) > int(r.registrationCapacity) {
		return fmt.Errorf("%w: identity route index exceeds physical capacity", ErrRegistrationInvariant)
	}
	for key, reg := range r.handleByIdentity {
		if err := r.validateActiveRouteLocked(key, reg); err != nil {
			return err
		}
		if reg.owner == nil {
			if reg.claim != 0 {
				return fmt.Errorf("%w: raw route retains owner claim", ErrRegistrationInvariant)
			}
			continue
		}
		claim, err := r.routeClaimLocked(reg)
		if err != nil || claim.tombstone {
			return fmt.Errorf("%w: owned route claim disagrees", ErrRegistrationInvariant)
		}
	}
	if r.claimByOwnerIdentity.len() != int(r.claimsLive) || r.claimByOwnerHandle.len() != int(r.claimsLive) {
		return fmt.Errorf("%w: global owner index counts disagree", ErrRegistrationInvariant)
	}
	if err := r.claimByOwnerIdentity.each(r, func(loc registrationClaimLocator) error {
		claim := loc.claim
		_, err := r.validateIdentityLocatorLocked(registrationIdentityKey{owner: claim.owner, key: claim.reg.key}, loc)
		return err
	}); err != nil {
		return err
	}
	if err := r.claimByOwnerHandle.each(r, func(loc registrationClaimLocator) error {
		claim := loc.claim
		_, err := r.validateHandleLocatorLocked(registrationHandleKey{owner: claim.owner, handle: claim.reg.handle}, loc)
		return err
	}); err != nil {
		return err
	}
	return nil
}

// auditHandleSlotsLocked proves that the bounded physical allocator agrees
// with every materialized slot. It is intentionally cold: it runs only on
// capacity pressure and Drain, never on SubmitHandle's lock-free hot path.
func (r *Runtime) auditHandleSlotsLocked() error {
	if err := r.validateRouteAllocatorConservationLocked(); err != nil {
		return err
	}
	if err := r.handleFree.auditLocked(r.handleSlotsCreated); err != nil {
		return err
	}
	created := r.handleSlotsCreated
	if created == 0 {
		if !r.handleFree.isZeroValue() || len(r.handleByIdentity) != 0 || r.handleSlotsRetired != 0 {
			return fmt.Errorf("%w: zero created slots retain routes or free entries", ErrRegistrationInvariant)
		}
		return nil
	}
	if r.handleScope.Load() == 0 {
		return fmt.Errorf("%w: created route slots have no Runtime scope", ErrRegistrationInvariant)
	}

	activeCount := 0
	retiredCount := uint32(0)
	scope := r.handleScope.Load()
	for slotIndex := uint32(0); slotIndex < created; slotIndex++ {
		slot, ok := r.handleSlot(slotIndex)
		if !ok || slot == nil {
			return fmt.Errorf("%w: created route slot %d is not materialized", ErrRegistrationInvariant, slotIndex)
		}
		if slot.generation == 0 || slot.generation > uint32(streamHandleGenerationMask) {
			return fmt.Errorf("%w: route slot %d generation is invalid", ErrRegistrationInvariant, slotIndex)
		}
		reg := slot.active.Load()
		free := r.handleFree.contains(slotIndex)
		if reg == nil {
			if slot.generation < uint32(streamHandleGenerationMask) {
				if !free {
					return fmt.Errorf("%w: reusable route slot %d is absent from free set", ErrRegistrationInvariant, slotIndex)
				}
			} else if free {
				return fmt.Errorf("%w: retired route slot %d appears reusable", ErrRegistrationInvariant, slotIndex)
			} else {
				retiredCount++
			}
			continue
		}
		activeCount++
		if slot.generation >= uint32(streamHandleGenerationMask) || free || reg.slot != slot || reg.slotIndex != slotIndex ||
			reg.status != streamRegistrationActive || r.handleByIdentity[reg.key] != reg {
			return fmt.Errorf("%w: active route slot %d metadata disagrees", ErrRegistrationInvariant, slotIndex)
		}
		handleScope, generation, handleIndex, ok := decodeStreamHandle(reg.handle)
		if !ok || handleScope != scope || generation != slot.generation || handleIndex != slotIndex {
			return fmt.Errorf("%w: active route slot %d handle disagrees", ErrRegistrationInvariant, slotIndex)
		}
	}
	if activeCount != len(r.handleByIdentity) || retiredCount != r.handleSlotsRetired {
		return fmt.Errorf("%w: active route slot count disagrees with identity index", ErrRegistrationInvariant)
	}
	return nil
}

func (r *Runtime) reserveCloseScratch(n uint64) bool {
	for {
		current := r.registrationCloseScratch.Load()
		if current > uint64(r.registrationCapacity) || n > uint64(r.registrationCapacity)-current {
			return false
		}
		if r.registrationCloseScratch.CompareAndSwap(current, current+n) {
			return true
		}
	}
}

func (r *Runtime) releaseCloseScratch(n uint64) {
	if n == 0 {
		return
	}
	r.registrationCloseScratch.Add(^uint64(n - 1))
}

func (r *Runtime) registrationControlErrorLocked() error {
	if r.registrationPoison != nil {
		return errors.Join(ErrRegistrationInvariant, r.registrationPoison)
	}
	return nil
}

func (r *Runtime) poisonRegistrationLocked(cause error) error {
	if r.registrationPoison == nil {
		r.registrationPoison = cause
		saturatingIncrement(&r.registrationInvariantFailures)
	}
	err := errors.Join(ErrRegistrationInvariant, r.registrationPoison)
	r.markRuntimeTerminal(err)
	return err
}

func (r *Runtime) poisonRegistration(cause error) error {
	r.registrationMu.Lock()
	r.handleMu.Lock()
	err := r.poisonRegistrationLocked(cause)
	r.handleMu.Unlock()
	r.registrationMu.Unlock()
	r.markRuntimeTerminal(err)
	return err
}

func saturatingIncrement(counter *atomic.Uint64) {
	for {
		old := counter.Load()
		if old == ^uint64(0) || counter.CompareAndSwap(old, old+1) {
			return
		}
	}
}

func handleSlotIndexes(slotIndex uint32) (root, branch, page uint32) {
	return (slotIndex >> 16) & streamHandleIndexMask,
		(slotIndex >> 8) & streamHandleIndexMask,
		slotIndex & streamHandleIndexMask
}

func (r *Runtime) handleSlot(slotIndex uint32) (*streamHandleSlot, bool) {
	rootIndex, branchIndex, pageIndex := handleSlotIndexes(slotIndex)
	root := r.handleRoot.Load()
	if root == nil {
		return nil, false
	}
	branch := root.branches[rootIndex].Load()
	if branch == nil {
		return nil, false
	}
	page := branch.pages[branchIndex].Load()
	if page == nil {
		return nil, false
	}
	return &page.slots[pageIndex], true
}

func (r *Runtime) ensureHandleSlotLocked(slotIndex uint32) *streamHandleSlot {
	rootIndex, branchIndex, pageIndex := handleSlotIndexes(slotIndex)
	root := r.handleRoot.Load()
	if root == nil {
		root = &streamHandleRoot{}
		r.handleRoot.Store(root)
	}
	branch := root.branches[rootIndex].Load()
	if branch == nil {
		branch = &streamHandleBranch{}
		root.branches[rootIndex].Store(branch)
	}
	page := branch.pages[branchIndex].Load()
	if page == nil {
		page = &streamHandlePage{}
		branch.pages[branchIndex].Store(page)
	}
	return &page.slots[pageIndex]
}
