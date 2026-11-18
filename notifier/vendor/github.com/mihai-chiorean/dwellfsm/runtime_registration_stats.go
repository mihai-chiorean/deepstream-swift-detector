package dwellfsm

import (
	"errors"
	"fmt"
	"sync/atomic"
)

// ErrRegistrationTerminalRetained reports that terminal shutdown could not
// prove release of every owner claim. The old Runtime remains unusable and
// conservatively holds the reported identity and claim charges until it is
// no longer referenced.
var ErrRegistrationTerminalRetained = errors.New("dwellfsm: terminal registration ownership retained")

const (
	registrationResidencyDetachedShift = streamHandleSlotBits
	registrationResidencyFieldMask     = uint64(streamHandleSlotMask)
	registrationResidencyWordMask      = registrationResidencyFieldMask |
		registrationResidencyFieldMask<<registrationResidencyDetachedShift
)

func packRegistrationResidency(attached, detached uint64) uint64 {
	return attached | detached<<registrationResidencyDetachedShift
}

func unpackRegistrationResidency(word uint64) (attached, detached uint64, ok bool) {
	if word&^registrationResidencyWordMask != 0 {
		return 0, 0, false
	}
	return word & registrationResidencyFieldMask,
		(word >> registrationResidencyDetachedShift) & registrationResidencyFieldMask,
		true
}

// transitionRegistrationResidency atomically moves the packed residency
// partition. Attach/detach can run on different shard workers concurrently;
// one CAS keeps their total stable in every observable word.
func (r *Runtime) transitionRegistrationResidency(attachedAdd, attachedRemove, detachedAdd, detachedRemove uint64) bool {
	for {
		old := r.registrationResidency.Load()
		attached, detached, ok := unpackRegistrationResidency(old)
		if !ok || attachedRemove > attached || detachedRemove > detached {
			return false
		}
		attached = attached - attachedRemove + attachedAdd
		detached = detached - detachedRemove + detachedAdd
		if attached > registrationResidencyFieldMask || detached > registrationResidencyFieldMask {
			return false
		}
		if r.registrationResidency.CompareAndSwap(old, packRegistrationResidency(attached, detached)) {
			return true
		}
	}
}

// transitionRegistrationClaimResidency updates the independent ownership
// category witness. Public set-owned/tombstone gauges remain separately
// observable; requiring both views to agree catches count-preserving category
// skew without walking the claim arena on every cold-path control.
func (r *Runtime) transitionRegistrationClaimResidency(activeAdd, activeRemove, tombstoneAdd, tombstoneRemove uint64) bool {
	for {
		old := r.registrationClaimResidency.Load()
		active, tombstones, ok := unpackRegistrationResidency(old)
		if !ok || activeRemove > active || tombstoneRemove > tombstones {
			return false
		}
		active = active - activeRemove + activeAdd
		tombstones = tombstones - tombstoneRemove + tombstoneAdd
		if active > registrationResidencyFieldMask || tombstones > registrationResidencyFieldMask {
			return false
		}
		if r.registrationClaimResidency.CompareAndSwap(old, packRegistrationResidency(active, tombstones)) {
			return true
		}
	}
}

// RegistrationStats is a cold-path snapshot of Runtime registration health.
// Lifecycle gauges are atomic observations; allocator partition fields are
// captured together under the registry locks.
type RegistrationStats struct {
	RegisteredIdentities            uint64
	DetachedIdentities              uint64
	SetOwnedIdentities              uint64
	TerminalRetainedClaims          uint64
	TerminalRetainedIdentityCharges uint64
	TerminalRetainedClaimCharges    uint64
	RouteCapacityExhaustions        uint64
	ClaimCapacityExhaustions        uint64
	MaterializedRouteSlots          uint64
	LiveRouteSlots                  uint64
	FreeRouteSlots                  uint64
	RetiredRouteSlots               uint64
	MaterializedClaimSlots          uint64
	LiveClaimSlots                  uint64
	FreeClaimSlots                  uint64
	RetiredClaimSlots               uint64
}

// RegisteredIdentityCount returns the number of live numeric identity routes.
// It includes raw and RegistrationSet-owned routes, resident and detached.
func (r *Runtime) RegisteredIdentityCount() uint64 {
	if r == nil {
		return 0
	}
	return r.registeredIdentities.Load()
}

// DetachedRegisteredIdentityCount returns live routes whose registration is
// not attached to a resident Machine. New registrations start detached;
// successful lazy attachment removes the charge, and idle/TTL eviction
// restores it without staling the route. This is route-attachment state, not
// a global Machine count: a Machine created through legacy Submit may already
// exist until the registered-handle path next reconciles that identity.
func (r *Runtime) DetachedRegisteredIdentityCount() uint64 {
	if r == nil {
		return 0
	}
	_, detached, _ := unpackRegistrationResidency(r.registrationResidency.Load())
	return detached
}

// SetOwnedRegisteredIdentityCount returns live routes owned by a
// RegistrationSet. Tombstone claims whose routes were explicitly forgotten
// are excluded.
func (r *Runtime) SetOwnedRegisteredIdentityCount() uint64 {
	if r == nil {
		return 0
	}
	return r.setOwnedRegisteredIdentities.Load()
}

// TerminalRetainedClaimCount returns claims deliberately retained after owner
// release became ambiguous in a permanently terminal Runtime.
func (r *Runtime) TerminalRetainedClaimCount() uint64 {
	if r == nil {
		return 0
	}
	return r.terminalRetainedClaims.Load()
}

// TerminalRetainedIdentityChargeCount returns identity-capacity charges still
// held by terminal-retained owner claims.
func (r *Runtime) TerminalRetainedIdentityChargeCount() uint64 {
	if r == nil {
		return 0
	}
	return r.terminalRetainedIdentityCharges.Load()
}

// TerminalRetainedClaimChargeCount returns claim-capacity charges still held by
// terminal-retained owner claims.
func (r *Runtime) TerminalRetainedClaimChargeCount() uint64 {
	if r == nil {
		return 0
	}
	return r.terminalRetainedClaimCharges.Load()
}

// RouteCapacityExhaustionCount returns route-slot capacity rejections. It does
// not include independent claim-arena or owner-ordinal exhaustion.
func (r *Runtime) RouteCapacityExhaustionCount() uint64 {
	if r == nil {
		return 0
	}
	return r.routeCapacityExhaustions.Load()
}

// ClaimCapacityExhaustionCount returns owner-claim capacity rejections. It
// does not include route-slot or owner-ordinal exhaustion.
func (r *Runtime) ClaimCapacityExhaustionCount() uint64 {
	if r == nil {
		return 0
	}
	return r.claimCapacityExhaustions.Load()
}

// RegistrationStats returns the registration health counters as one cold-path
// value. It does not run on Submit or SubmitHandle.
func (r *Runtime) RegistrationStats() RegistrationStats {
	if r == nil {
		return RegistrationStats{}
	}
	r.registrationMu.Lock()
	r.handleMu.Lock()
	stats := RegistrationStats{
		RegisteredIdentities:            r.RegisteredIdentityCount(),
		DetachedIdentities:              r.DetachedRegisteredIdentityCount(),
		SetOwnedIdentities:              r.SetOwnedRegisteredIdentityCount(),
		TerminalRetainedClaims:          r.TerminalRetainedClaimCount(),
		TerminalRetainedIdentityCharges: r.TerminalRetainedIdentityChargeCount(),
		TerminalRetainedClaimCharges:    r.TerminalRetainedClaimChargeCount(),
		RouteCapacityExhaustions:        r.RouteCapacityExhaustionCount(),
		ClaimCapacityExhaustions:        r.ClaimCapacityExhaustionCount(),
		MaterializedRouteSlots:          uint64(r.handleSlotsCreated),
		LiveRouteSlots:                  uint64(len(r.handleByIdentity)),
		FreeRouteSlots:                  uint64(r.handleFree.countValue()),
		RetiredRouteSlots:               uint64(r.handleSlotsRetired),
		MaterializedClaimSlots:          uint64(r.claimSlotsCreated),
		LiveClaimSlots:                  uint64(r.claimsLive),
		FreeClaimSlots:                  uint64(r.claimFree.countValue()),
		RetiredClaimSlots:               uint64(r.claimSlotsRetired),
	}
	r.handleMu.Unlock()
	r.registrationMu.Unlock()
	return stats
}

func (r *Runtime) noteRegistrationRoutePublished(owner *RegistrationSet) {
	if !r.transitionRegistrationResidency(0, 0, 1, 0) {
		panic("dwellfsm: proved registration publication residency transition failed")
	}
	r.registeredIdentities.Add(1)
	if owner != nil {
		if !r.transitionRegistrationClaimResidency(1, 0, 0, 0) {
			panic("dwellfsm: proved registration claim publication transition failed")
		}
		r.setOwnedRegisteredIdentities.Add(1)
	}
}

func (r *Runtime) noteRegistrationRouteReactivated(owner *RegistrationSet) {
	if owner == nil {
		panic("dwellfsm: tombstone reactivation has no owner")
	}
	if !r.transitionRegistrationResidency(0, 0, 1, 0) {
		panic("dwellfsm: proved registration reactivation residency transition failed")
	}
	if !r.transitionRegistrationClaimResidency(1, 0, 0, 1) {
		panic("dwellfsm: proved registration claim reactivation transition failed")
	}
	r.registeredIdentities.Add(1)
	r.setOwnedRegisteredIdentities.Add(1)
	r.tombstoneRegistrationClaims.Add(^uint64(0))
}

func (r *Runtime) noteRegistrationRouteAttached() bool {
	return r.transitionRegistrationResidency(1, 0, 0, 1)
}

func (r *Runtime) noteRegistrationRouteDetached() bool {
	return r.transitionRegistrationResidency(0, 1, 1, 0)
}

func (r *Runtime) validateRegistrationRouteCounterConservationLocked() error {
	registered := r.registeredIdentities.Load()
	setOwned := r.setOwnedRegisteredIdentities.Load()
	tombstones := r.tombstoneRegistrationClaims.Load()
	attached, detached, residencyOK := unpackRegistrationResidency(r.registrationResidency.Load())
	activeWitness, tombstoneWitness, claimWitnessOK := unpackRegistrationResidency(r.registrationClaimResidency.Load())
	if !residencyOK || registered != uint64(len(r.handleByIdentity)) || registered > uint64(r.registrationCapacity) ||
		attached+detached != registered || setOwned > registered || tombstones > uint64(r.claimsLive) ||
		!claimWitnessOK || setOwned != activeWitness || tombstones != tombstoneWitness ||
		activeWitness+tombstoneWitness != uint64(r.claimsLive) {
		return fmt.Errorf("%w: registration route counter conservation disagrees", ErrRegistrationInvariant)
	}
	return nil
}

// validateRegistrationRouteCountersLocked proves every gauge that release
// will decrement before the route, identity index, or slot is mutated.
// Route lifecycle writers serialize through handleMu; attachment decrements
// are shard-owned, but cannot consume the target route's own detached charge.
func (r *Runtime) validateRegistrationRouteCountersLocked(reg *streamRegistration) error {
	detached := uint64(0)
	if reg.machineState == nil {
		detached = 1
	}
	setOwned := uint64(0)
	if reg.owner != nil {
		setOwned = 1
	}
	return r.validateRegistrationRouteCounterTotalsLocked(1, detached, setOwned)
}

// validateRegistrationRouteCounterTotalsLocked proves that an entire release
// set can be decremented without underflow and that every post-release gauge
// remains a valid subset of registered identities.
func (r *Runtime) validateRegistrationRouteCounterTotalsLocked(registeredRelease, detachedRelease, setOwnedRelease uint64) error {
	if err := r.validateRegistrationRouteCounterConservationLocked(); err != nil {
		return err
	}
	registered := r.registeredIdentities.Load()
	attached, detached, _ := unpackRegistrationResidency(r.registrationResidency.Load())
	setOwned := r.setOwnedRegisteredIdentities.Load()
	if detachedRelease > registeredRelease || registeredRelease > registered || detachedRelease > detached ||
		registeredRelease-detachedRelease > attached || setOwnedRelease > setOwned {
		return fmt.Errorf("%w: registration route counter totals disagree", ErrRegistrationInvariant)
	}
	return nil
}

func (r *Runtime) commitRegistrationRouteReleaseTotals(registered, detached, setOwned, tombstones uint64) {
	attached := registered - detached
	if !r.transitionRegistrationResidency(0, attached, 0, detached) {
		panic("dwellfsm: proved registration release residency transition failed")
	}
	if !r.transitionRegistrationClaimResidency(0, setOwned, tombstones, 0) {
		panic("dwellfsm: proved registration claim release transition failed")
	}
	if registered != 0 {
		r.registeredIdentities.Add(^uint64(registered - 1))
	}
	if setOwned != 0 {
		r.setOwnedRegisteredIdentities.Add(^uint64(setOwned - 1))
	}
	if tombstones != 0 {
		r.tombstoneRegistrationClaims.Add(tombstones)
	}
}

func (r *Runtime) commitTombstoneClaimRelease(count uint64) {
	if count == 0 {
		return
	}
	if !r.transitionRegistrationClaimResidency(0, 0, 0, count) {
		panic("dwellfsm: proved tombstone claim release transition failed")
	}
	r.tombstoneRegistrationClaims.Add(^uint64(count - 1))
}

func (s *RegistrationSet) setTerminalRetainedLocked(err error) {
	s.state = registrationSetClosedTerminalRetained
	s.result = err
	if s.terminalReported || s.claimCount == 0 {
		return
	}
	s.terminalReported = true
	saturatingAdd(&s.runtime.terminalRetainedClaims, s.claimCount)
	saturatingAdd(&s.runtime.terminalRetainedIdentityCharges, s.identityEntries)
	saturatingAdd(&s.runtime.terminalRetainedClaimCharges, s.claimCount)
}

func (r *Runtime) registrationTerminalRetainedError() error {
	claims := r.TerminalRetainedClaimCount()
	if claims == 0 {
		return nil
	}
	return fmt.Errorf("%w: claims=%d identity_charges=%d claim_charges=%d",
		ErrRegistrationTerminalRetained,
		claims,
		r.TerminalRetainedIdentityChargeCount(),
		r.TerminalRetainedClaimChargeCount(),
	)
}

func saturatingAdd(counter *atomic.Uint64, delta uint64) {
	for {
		old := counter.Load()
		if old == ^uint64(0) {
			return
		}
		if delta > ^uint64(0)-old {
			if counter.CompareAndSwap(old, ^uint64(0)) {
				return
			}
			continue
		}
		if counter.CompareAndSwap(old, old+delta) {
			return
		}
	}
}
