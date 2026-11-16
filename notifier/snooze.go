// snooze.go — the "ride-out snooze": owner-initiated suppression of the
// departure-burst alerts (PERSON_AT_BIKE → INTERACTION_OBSERVED → BIKE_GONE) that an
// authorized ride-out produces, with auto-rearm when the bike comes home.
//
// The problem: a legitimate
// ride-out is visually indistinguishable from a theft. The rider approaches
// (PERSON_AT_BIKE), un-tarps/mounts (INTERACTION_OBSERVED), and leaves (BIKE_GONE),
// then re-covers on return (more of the same). Identity is out-of-band: the
// owner taps a button on their phone that arms this snooze.
//
// While snoozed, the three departure-burst pushes are SUPPRESSED at the ntfy
// boundary — but the events still flow to the hub + durable history, tagged
// metadata["suppressed"]="snooze" so the dashboard renders them muted. Nothing
// is dropped; only the phone push is held.
//
// Auto-rearm: a snooze that saw the bike go GONE (the ride-out actually left)
// clears itself the moment the bike returns to PRESENT (it's home). A hard
// timeout (default 24h, capped) is the backstop — whichever fires first.
//
// Concurrency: mirrors the alert-state components. Arm/Clear/State run on
// the HTTP handler goroutine; Snoozed() and onBikeEvent() run on the SSE-ingest
// goroutine; the hard-timeout AfterFunc runs on its own timer goroutine. A
// single RWMutex guards every field. The timer callback captures an epoch so a
// stale timeout (from a prior snooze that was cleared and re-armed) is a no-op.
package main

import (
	"log/slog"
	"sync"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
)

const (
	// snoozeDefaultCap is the hard-timeout ceiling AND default when the arm
	// request supplies no duration. A ride-out that never comes back (or whose
	// return is missed) still self-clears within a day so the alert path can
	// never be silently disarmed forever.
	snoozeDefaultCap = 24 * time.Hour
	// snoozeMinDuration guards against a zero/absurd arm duration silently
	// disabling the snooze. Anything below this is clamped up to it.
	snoozeMinDuration = 1 * time.Minute
)

// suppressedMetaKey / suppressedMetaVal tag an alert event that fired while the
// ride-out snooze was active. The dashboard reads metadata["suppressed"] to
// render the event muted in the live feed and history. The event is fully
// recorded; only the phone push is held.
const (
	suppressedMetaKey = "suppressed"
	suppressedMetaVal = "snooze"
)

// markSuppressed tags an event's metadata as snooze-suppressed. The alert
// builders always allocate a non-nil metadata map, but this guards nil anyway so
// it is safe from any caller.
func markSuppressed(md map[string]string) {
	if md == nil {
		return
	}
	md[suppressedMetaKey] = suppressedMetaVal
}

// mergeMeta returns a NEW map that is a copy of md with key=val set. Used where
// the source event carries a nil (or shared) Metadata that must not be mutated
// in place — the bike machine emits nil Metadata, and the same event value fans
// out to multiple sinks, so tagging must produce an independent map.
func mergeMeta(md map[string]string, key, val string) map[string]string {
	out := make(map[string]string, len(md)+1)
	for k, v := range md {
		out[k] = v
	}
	out[key] = val
	return out
}

// snoozeReason annotates why a snooze ended, for logs and the GET state.
type snoozeReason string

const (
	snoozeReasonManual   snoozeReason = "manual"    // POST /api/snooze/clear
	snoozeReasonReturn   snoozeReason = "bike_home" // auto-rearm on GONE→PRESENT
	snoozeReasonTimeout  snoozeReason = "timeout"   // 24h hard cap elapsed
	snoozeReasonReplaced snoozeReason = "replaced"  // a new Arm superseded it
)

// snoozeState holds the ride-out snooze. The zero value is a valid, not-snoozed
// state; use newSnoozeState so the time source and logger are wired.
type snoozeState struct {
	log *slog.Logger
	now dwellfsm.TimeSource

	mu    sync.RWMutex
	until time.Time // zero == not snoozed; snoozed while now < until
	armed time.Time // when the current snooze was armed (for State/observability)
	// wentGone records that the bike machine went GONE while THIS snooze was
	// active — i.e. the ride-out actually departed. Only then does a return
	// (GONE→PRESENT) auto-rearm; a spurious PRESENT with no preceding GONE (the
	// bike never left) must not clear a snooze the owner armed pre-departure.
	wentGone bool
	// lastReason records why the last snooze ended (surfaced in State()).
	lastReason snoozeReason
	// epoch is bumped on every Arm/Clear so the hard-timeout AfterFunc can tell
	// whether it is still the current snooze's timer. Timer.Stop cannot cancel an
	// already-running callback, so the callback re-checks the epoch under the lock.
	epoch uint64
	timer *time.Timer
}

// newSnoozeState builds a not-snoozed snoozeState. now defaults to time.Now.
func newSnoozeState(log *slog.Logger, now dwellfsm.TimeSource) *snoozeState {
	if now == nil {
		now = time.Now
	}
	return &snoozeState{log: log, now: now}
}

// snoozeStatus is the JSON shape returned by GET /api/snooze and the POST
// responses. snake_case to match the dashboard's event wire convention.
type snoozeStatus struct {
	Snoozed      bool   `json:"snoozed"`
	Until        string `json:"until,omitempty"`         // RFC3339, when snoozed
	ArmedAt      string `json:"armed_at,omitempty"`      // RFC3339, when snoozed
	RemainingSec int64  `json:"remaining_sec,omitempty"` // whole seconds, when snoozed
	WentGone     bool   `json:"went_gone"`               // bike departed under this snooze
	LastReason   string `json:"last_reason,omitempty"`   // why the last snooze ended
}

// clampDuration bounds an arm duration to [snoozeMinDuration, snoozeDefaultCap].
// A non-positive request means "use the default cap".
func clampDuration(d time.Duration) time.Duration {
	switch {
	case d <= 0:
		return snoozeDefaultCap
	case d < snoozeMinDuration:
		return snoozeMinDuration
	case d > snoozeDefaultCap:
		return snoozeDefaultCap
	default:
		return d
	}
}

// Arm starts (or restarts) a snooze for the given duration, clamped to
// [snoozeMinDuration, snoozeDefaultCap]. A zero/negative duration uses the 24h
// cap. Re-arming while already snoozed replaces the window and resets the
// went-gone flag (a fresh ride-out). Returns the resulting status.
func (s *snoozeState) Arm(d time.Duration) snoozeStatus {
	d = clampDuration(d)
	s.mu.Lock()
	now := s.now()
	// Supersede any prior timer: bump the epoch so its callback is a no-op, and
	// stop it best-effort (Stop can't cancel an already-running callback — the
	// epoch guard covers that).
	if s.timer != nil {
		s.timer.Stop()
		s.timer = nil
	}
	if !s.until.IsZero() {
		s.lastReason = snoozeReasonReplaced
	}
	s.epoch++
	epoch := s.epoch
	s.armed = now
	s.until = now.Add(d)
	s.wentGone = false
	// Arm the hard-timeout backstop. On fire it clears the snooze IF it is still
	// the current one (epoch match) and still expired.
	s.timer = time.AfterFunc(d, func() { s.onTimeout(epoch) })
	st := s.statusLocked(now)
	s.mu.Unlock()
	s.log.Info("snooze_armed", "until", st.Until, "duration", d.String())
	return st
}

// Clear ends the snooze immediately with the given reason. Idempotent: clearing
// a not-snoozed state is a no-op that still records the reason. Returns the
// resulting (not-snoozed) status.
func (s *snoozeState) Clear(reason snoozeReason) snoozeStatus {
	s.mu.Lock()
	wasSnoozed := !s.until.IsZero()
	s.clearLocked(reason)
	now := s.now()
	st := s.statusLocked(now)
	s.mu.Unlock()
	if wasSnoozed {
		s.log.Info("snooze_cleared", "reason", string(reason))
	}
	return st
}

// clearLocked resets the snooze window. Caller holds s.mu.
func (s *snoozeState) clearLocked(reason snoozeReason) {
	if s.timer != nil {
		s.timer.Stop()
		s.timer = nil
	}
	s.epoch++ // invalidate any in-flight timeout callback
	s.until = time.Time{}
	s.armed = time.Time{}
	s.wentGone = false
	s.lastReason = reason
}

// Snoozed reports whether alerts should currently be suppressed. Read on the
// SSE-ingest goroutine (in the push paths) via a read lock. A window that has
// passed its `until` deadline but not yet been reaped by the timer still reads
// false here — the deadline, not the timer, is authoritative.
func (s *snoozeState) Snoozed() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return !s.until.IsZero() && s.now().Before(s.until)
}

// State returns the current snooze status for GET /api/snooze.
func (s *snoozeState) State() snoozeStatus {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.statusLocked(s.now())
}

// statusLocked builds the status snapshot. Caller holds s.mu (read or write).
func (s *snoozeState) statusLocked(now time.Time) snoozeStatus {
	active := !s.until.IsZero() && now.Before(s.until)
	st := snoozeStatus{
		Snoozed:    active,
		WentGone:   s.wentGone,
		LastReason: string(s.lastReason),
	}
	if active {
		st.Until = s.until.Format(time.RFC3339)
		st.ArmedAt = s.armed.Format(time.RFC3339)
		if rem := s.until.Sub(now); rem > 0 {
			st.RemainingSec = int64(rem.Seconds())
		}
	}
	return st
}

// onBikeEvent hooks the bike machine's transition stream for auto-rearm and
// returns whether the event should be SUPPRESSED (only meaningful for GONE). It
// runs on the SSE-ingest goroutine (from the bike sink).
//
// On GONE under an active snooze it records the departure (wentGone) AND reports
// suppressed=true in ONE locked operation — so the BIKE_GONE suppression
// decision and the wentGone bookkeeping can never disagree (an Arm racing
// between a separate Snoozed() read and this call previously could suppress the
// push while leaving wentGone unset, defeating auto-rearm). On the first PRESENT
// after such a GONE it clears the snooze (bike home). ABSENT is a no-op.
func (s *snoozeState) onBikeEvent(e dwellfsm.Event) (suppressed bool) {
	switch e.Kind {
	case dwellfsm.EventGone:
		s.mu.Lock()
		if !s.until.IsZero() && s.now().Before(s.until) {
			s.wentGone = true
			suppressed = true
			s.log.Info("snooze_bike_gone_under_snooze")
		}
		s.mu.Unlock()
	case dwellfsm.EventPresent:
		s.mu.Lock()
		active := !s.until.IsZero() && s.now().Before(s.until)
		if active && s.wentGone {
			s.clearLocked(snoozeReasonReturn)
			s.mu.Unlock()
			s.log.Info("snooze_auto_rearmed", "reason", string(snoozeReasonReturn))
			return false
		}
		s.mu.Unlock()
	default:
		// EventAbsent: no-op. Absence alone is not departure; only the dwell-timed
		// GONE (bike absent 60s) counts toward auto-rearm.
	}
	return suppressed
}

// onTimeout is the hard-timeout AfterFunc callback. It clears the snooze if it
// is still the one this timer was armed for (epoch match) and has actually
// expired. Runs on its own timer goroutine.
func (s *snoozeState) onTimeout(epoch uint64) {
	s.mu.Lock()
	if epoch != s.epoch {
		// A newer Arm/Clear superseded this timer; nothing to do.
		s.mu.Unlock()
		return
	}
	if s.until.IsZero() || s.now().Before(s.until) {
		// Already cleared, or (clock skew) not yet due — leave it.
		s.mu.Unlock()
		return
	}
	s.clearLocked(snoozeReasonTimeout)
	s.mu.Unlock()
	s.log.Info("snooze_cleared", "reason", string(snoozeReasonTimeout))
}

// stop cancels the hard-timeout timer on shutdown. Safe to call multiple times.
func (s *snoozeState) stop() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.timer != nil {
		s.timer.Stop()
		s.timer = nil
	}
	s.epoch++
}
