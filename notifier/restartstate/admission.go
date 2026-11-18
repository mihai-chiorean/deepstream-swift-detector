package restartstate

import (
	"errors"
	"sync"
	"time"
)

type AdmissionOutcome uint8

const (
	AdmissionUnchanged AdmissionOutcome = iota
	AdmissionAdmitted
	AdmissionExpired
	AdmissionBroken
)

type AdmissionResolution struct {
	Outcome AdmissionOutcome
	SavedAt time.Time
}

// Admission is the shared two-phase recovery gate. A decoded checkpoint is
// pending until one current frame has both passed feed/scene gates and updated
// the restored temporal state. Timers remain paused while Pending is true.
// Any continuity break discards the admission.
type Admission struct {
	mu      sync.Mutex
	pending bool
	savedAt time.Time
	maxAge  time.Duration
}

func (a *Admission) Adopt(savedAt time.Time, maxAge time.Duration) error {
	if a == nil {
		return errors.New("nil checkpoint admission")
	}
	if savedAt.IsZero() || maxAge <= 0 {
		return errors.New("checkpoint admission requires saved_at and positive max age")
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.pending = true
	a.savedAt = savedAt
	a.maxAge = maxAge
	return nil
}

func (a *Admission) Pending() bool {
	if a == nil {
		return false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.pending
}

func (a *Admission) Break() AdmissionResolution {
	if a == nil {
		return AdmissionResolution{}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.pending {
		return AdmissionResolution{}
	}
	return a.resolveLocked(AdmissionBroken)
}

// BeforeFrame rechecks freshness against the current observation before any
// restored temporal state is updated. Exact maxAge is admissible; only a
// strictly older checkpoint expires.
func (a *Admission) BeforeFrame(now time.Time) AdmissionResolution {
	if a == nil {
		return AdmissionResolution{}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.pending || !a.expiredLocked(now) {
		return AdmissionResolution{}
	}
	return a.resolveLocked(AdmissionExpired)
}

// AdmitAfterFrame consumes a pending restore only after stateUpdated is true.
// Freshness is checked again so callers cannot admit state against a later
// clock than the frame they prepared.
func (a *Admission) AdmitAfterFrame(stateUpdated bool, now time.Time) AdmissionResolution {
	if a == nil {
		return AdmissionResolution{}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.pending {
		return AdmissionResolution{}
	}
	if a.expiredLocked(now) {
		return a.resolveLocked(AdmissionExpired)
	}
	if !stateUpdated {
		return AdmissionResolution{}
	}
	return a.resolveLocked(AdmissionAdmitted)
}

func (a *Admission) Reset() {
	if a == nil {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.pending = false
	a.savedAt = time.Time{}
	a.maxAge = 0
}

func (a *Admission) expiredLocked(now time.Time) bool {
	return now.Before(a.savedAt) || now.Sub(a.savedAt) > a.maxAge
}

func (a *Admission) resolveLocked(outcome AdmissionOutcome) AdmissionResolution {
	resolution := AdmissionResolution{Outcome: outcome, SavedAt: a.savedAt}
	a.pending = false
	a.savedAt = time.Time{}
	a.maxAge = 0
	return resolution
}
