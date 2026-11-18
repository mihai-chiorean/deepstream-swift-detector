package temporal

import (
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/presence"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/restartstate"
)

// personAlertTimer is the deterministic projection of production's
// while-present PERSON_AT_BIKE timer. It has no goroutine: replay advances it
// at each ordered trace record, allowing crash points and due times to be
// compared without wall-clock sleeps.
type personAlertTimer struct {
	present      bool
	bikePresent  bool
	presentSince time.Time
	dueAt        time.Time
	lastFired    time.Time
	snoozedAtArm bool
}

func (timer *personAlertTimer) setBikePresent(present bool) {
	timer.bikePresent = present
}

func (timer *personAlertTimer) onPersonEvent(event dwellfsm.Event) {
	switch event.Kind {
	case dwellfsm.EventPresent:
		timer.present = true
		timer.presentSince = event.At
		timer.dueAt = event.At.Add(presence.PersonDwellWindow)
	case dwellfsm.EventAbsent:
		timer.present = false
		timer.presentSince = time.Time{}
		timer.dueAt = time.Time{}
	}
}

func (timer *personAlertTimer) resetSpatial() {
	timer.present = false
	timer.bikePresent = false
	timer.presentSince = time.Time{}
	timer.dueAt = time.Time{}
	timer.snoozedAtArm = false
}

func (timer *personAlertTimer) advance(at time.Time) *Event {
	if timer.dueAt.IsZero() || at.Before(timer.dueAt) {
		return nil
	}
	dueAt := timer.dueAt
	firedAt := restartstate.PersonAlertFireTime(dueAt, at)
	// Production's timer is one-shot for an episode even when the fire is
	// suppressed by the bike gate or rate limit.
	timer.dueAt = time.Time{}
	if !timer.present || !timer.bikePresent {
		return nil
	}
	if !timer.lastFired.IsZero() && firedAt.Sub(timer.lastFired) < presence.RateLimit {
		return nil
	}
	timer.lastFired = firedAt
	return &Event{
		Stream: "person_alert", Kind: "PERSON_AT_BIKE",
		AtNS: firedAt.Sub(replayEpoch).Nanoseconds(), EMA: 1, Raw: 1,
		EventID: restartstate.PersonAlertEventID(presence.PersonStreamID.Key(), firedAt),
	}
}

func (timer *personAlertTimer) projection() PersonAlertProjection {
	projection := PersonAlertProjection{Armed: !timer.dueAt.IsZero()}
	if !timer.dueAt.IsZero() {
		projection.DueAtNS = timer.dueAt.Sub(replayEpoch).Nanoseconds()
	}
	if !timer.lastFired.IsZero() {
		projection.LastFiredAtNS = timer.lastFired.Sub(replayEpoch).Nanoseconds()
	}
	return projection
}
