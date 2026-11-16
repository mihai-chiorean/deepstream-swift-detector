// personalert.go — the PERSON_AT_BIKE dwell alert.
//
// Trigger timing (rework):
//
// PERSON_AT_BIKE is a theft signal. It MUST fire WHILE a person is still at the
// bike, not after they leave. The person dwellfsm.Machine (EMA-smoothed,
// hysteretic — see personMachineConfig) is excellent at deciding *stable
// presence* through detection gaps, but its EventGone fires ~personDwellWindow
// AFTER the zone goes clear — i.e. after the person has already left. That is
// backwards for an alert.
//
// So the FSM is kept only as the presence oracle: we drive the alert off its
// PRESENT/ABSENT edges instead of its GONE edge.
//
//	person machine → EventPresent  : arm a personDwellWindow (15s) timer
//	person machine → EventAbsent   : disarm the timer (person left before 15s)
//	timer fires (person still present, bike present, rate-limit ok)
//	                               : PERSON_AT_BIKE ntfy + hub/history event,
//	                                 emitted while the person is on scene
//
// dwellfsm.Machine itself only times absence→GONE, so the "present for ≥15s"
// timer lives here in the notifier. It is a time.AfterFunc — self-contained,
// cancellable, and independent of whether a detection frame happens to land at
// exactly t+15s (frames can gap for seconds). The AfterFunc callback runs on its
// own goroutine, so every field it touches is guarded by mu; the SSE ingest
// goroutine (which delivers the OnEvent edges) takes the same lock.
package main

import (
	"context"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	ntfysink "github.com/mihai-chiorean/dwellfsm/sinks/ntfy"
	"github.com/mihai-chiorean/edgelink/eventfeed"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/restartstate"
)

// personAlertKind is the wire kind carried by the synthetic PERSON_AT_BIKE
// event on the hub + history feeds. It is EventPresent — the alert fires while
// the person IS present, so "present" is the honest transition token; the
// dashboard renders the person stream's EventPresent as "person entered". The
// alert is distinguished from the routine rising edge by its Metadata (see
// alertMetadata), which the dashboard detail view surfaces.
const personAlertKind = dwellfsm.EventPresent

// alertMetadata marks a synthetic PERSON_AT_BIKE event so the dashboard (and any
// history consumer) can tell it apart from the routine person-present edge that
// fired ~personDwellWindow earlier. Values are static.
func alertMetadata() map[string]string {
	return map[string]string{
		"alert":           "person_at_bike",
		"dwell_confirmed": personDwellWindow.String(),
	}
}

// ntfyEmitter sends the PERSON_AT_BIKE push. It is a seam so tests can assert a
// fire without a real HTTP POST. The production implementation posts to ntfy.
type ntfyEmitter func(ctx context.Context, e dwellfsm.Event) error

// newNtfyEmitter returns an ntfyEmitter that POSTs a PERSON_AT_BIKE push to
// ntfy.sh WITH the "It's me — riding out" Action button.
//
// It publishes through the ntfy Client directly rather than the Sink, because
// the vendored Sink.post drops the Actions header (its EventConfig carries no
// Actions field) — the Client's Message is the only path that carries it. The
// button POSTs to the snooze endpoint via the proxy so an owner ride-out can be
// acknowledged straight from the push (see snoozeActionHeader).
func newNtfyEmitter(log *slog.Logger, cfg config) ntfyEmitter {
	client := ntfysink.NewClient(nil, strings.TrimRight(cfg.NtfyBaseURL, "/"), cfg.NtfyTopic, 5*time.Second)
	return func(ctx context.Context, e dwellfsm.Event) error {
		// Mint a fresh short-lived signed ticket PER PUSH — a reusable secret in the
		// public-topic button URL would be replayable. The proxy injects the
		// notifier token server-side; only the ticket rides in this public URL.
		actions := snoozeActionHeader(cfg.SnoozeActionBaseURL, mintSnoozeTicket(cfg.SnoozeActionSecret, time.Now()), 0)
		_, err := client.Publish(ctx, ntfysink.Message{
			Title:    "Edge vision — person at bike",
			Body:     "Person at the bike for >15s and still there (motorcycle_buffer_zone dwell)",
			Priority: "high",
			Tags:     "warning,motorcycle",
			Actions:  actions,
			// Tap-body deep-links to this event in the dashboard history view;
			// e.EventID is the SAME id store.Append persists (see alertEvent).
			// Coexists with the ride-out Action button above.
			Click: clickURL(cfg.DashboardBaseURL, e.EventID),
		})
		return err
	}
}

// personAtBikeAlerter turns the person machine's presence edges into a
// dwell-confirmed PERSON_AT_BIKE alert that fires WHILE the person is present.
//
// Concurrency: onEvent runs on the single SSE-ingest goroutine; the AfterFunc
// callback (fireLocked's caller) runs on its own timer goroutine. mu guards
// timer, present, and lastFired so the two paths never race. State()
// reads on the machines are lock-free int reads (documented safe).
type personAtBikeAlerter struct {
	log     *slog.Logger
	bikeM   *dwellfsm.Machine
	hub     *eventfeed.Hub
	store   historyStore // nil when history disabled
	pinner  *clipPinner  // nil when the clip layer is disabled
	snooze  *snoozeState // nil ⇒ no ride-out snooze (never suppresses)
	emitter ntfyEmitter
	now     dwellfsm.TimeSource
	arrival *anchorArrivalClassifier
	// observationDiagnostics contributes only bounded semantic transitions to
	// alert metadata. It is intentionally not part of person alert authority.
	observationDiagnostics *observationDiagnostics

	// dwell is the present-duration threshold (personDwellWindow in prod). Held
	// as a field so tests can shorten it without waiting real seconds.
	dwell time.Duration
	// rateLimit is the per-kind minimum gap between PERSON_AT_BIKE fires.
	rateLimit time.Duration

	// bikePresent is a lock-free snapshot of the bike machine's presence, written
	// on the SSE-ingest goroutine (setBikePresent, from onFrame) and read on the
	// dwell timer goroutine (fire). dwellfsm.Machine is sequential-access only and
	// State() is a plain field read, so it must not be read off-goroutine while
	// Update() writes it — this snapshot is the safe substitute.
	bikePresent atomic.Bool

	// checkpointTrigger marks the restart checkpoint dirty when the fire
	// callback mutates checkpointed state (dueAt/lastFired) on the timer
	// goroutine, off the frame path. Arm/disarm need no call here:
	// they only run inside the person machine's sink dispatch, whose tee
	// already marked the transition. Nil-safe; a single atomic store.
	checkpointTrigger *checkpointWriteTrigger

	mu           sync.Mutex
	timer        *time.Timer
	epoch        uint64    // bumped on every arm/disarm; the fire callback captures
	present      bool      // person machine currently PRESENT (per last edge)
	presentSince time.Time // when the current PRESENT episode began (clip t1)
	dueAt        time.Time // original one-shot deadline; persisted across restart
	snoozedAtArm bool      // snooze was active when THIS episode armed (see fire)
	lastFired    time.Time // last PERSON_AT_BIKE fire (rate-limit accounting)
	firedCount   int       // number of PERSON_AT_BIKE fires (test observability)
	// beforeTimerCallback is a deterministic test seam captured when a timer is
	// armed. Production leaves it nil.
	beforeTimerCallback func()
	// spatialAlertsPaused closes the one-frame race between the feed-loss
	// watcher raising its lock-free frozen gate and cancelling this timer. It is
	// read while mu is held: an arm either completes before the reset (and is
	// then cancelled) or observes the pause and refuses to arm.
	spatialAlertsPaused func() bool
}

// setBikePresent updates the lock-free bike-present snapshot. Called from
// onFrame (via the interaction alerter's propagation) on the SSE-ingest goroutine.
func (a *personAtBikeAlerter) setBikePresent(present bool) {
	a.bikePresent.Store(present)
}

// observeBikePresence updates both the cross-machine alert gate and the
// deterministic anchored-arrival classifier from one accepted spatial frame.
func (a *personAtBikeAlerter) observeBikePresence(present bool, at time.Time) {
	a.setBikePresent(present)
	a.arrival.Observe(present, at)
}

func (a *personAtBikeAlerter) resetArrivalBaseline() {
	a.arrival.Reset()
}

// newPersonAtBikeAlerter constructs an alerter. emitter and now default to the
// production ntfy POST and time.Now when nil (tests inject fakes).
func newPersonAtBikeAlerter(
	log *slog.Logger,
	cfg config,
	bikeM *dwellfsm.Machine,
	hub *eventfeed.Hub,
	store historyStore,
	pinner *clipPinner,
	snooze *snoozeState,
	emitter ntfyEmitter,
	now dwellfsm.TimeSource,
) *personAtBikeAlerter {
	if emitter == nil {
		emitter = newNtfyEmitter(log, cfg)
	}
	if now == nil {
		now = time.Now
	}
	a := &personAtBikeAlerter{
		log:       log,
		bikeM:     bikeM,
		hub:       hub,
		store:     store,
		pinner:    pinner,
		snooze:    snooze,
		emitter:   emitter,
		now:       now,
		arrival:   newAnchorArrivalClassifier(bikeAbsenceWindow, arrivalWithAnchorWindow),
		dwell:     personDwellWindow,
		rateLimit: rateLimitPerEventKind,
	}
	// Seed the bike-present snapshot (safe: single-threaded at construction).
	if bikeM != nil {
		a.bikePresent.Store(bikeM.State() == dwellfsm.StatePresent)
	}
	return a
}

// onEvent hooks the person machine's transition stream. It arms a dwell timer on
// the PRESENT edge and disarms it on the ABSENT edge. EventGone (the old,
// backwards trigger) is intentionally ignored — the alert no longer fires on
// absence. Runs on the SSE-ingest goroutine.
func (a *personAtBikeAlerter) onEvent(e dwellfsm.Event) {
	switch e.Kind {
	case dwellfsm.EventPresent:
		a.arm()
	case dwellfsm.EventAbsent:
		a.disarm()
	default:
		// EventGone: no-op. The alert is a while-present signal now.
	}
}

// arm marks the person present and (re)starts the dwell timer. If the person is
// still present when it expires, fire runs. Called on the PRESENT edge.
func (a *personAtBikeAlerter) arm() {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.spatialAlertsPaused != nil && a.spatialAlertsPaused() {
		a.present = false
		a.presentSince = time.Time{}
		a.dueAt = time.Time{}
		a.snoozedAtArm = false
		a.epoch++
		if a.timer != nil {
			a.timer.Stop()
			a.timer = nil
		}
		a.log.Info("person_at_bike_suppressed", "reason", "spatial_alerts_paused")
		return
	}
	a.present = true
	a.presentSince = a.now() // episode start → clip range t1 (pre-padded on stamp)
	a.dueAt = a.presentSince.Add(a.dwell)
	// Snapshot the snooze at arm time. An episode that armed under a ride-out
	// snooze must stay suppressed even if the snooze auto-rearms (bike returns)
	// between arm and fire — otherwise a return-triggered clear could let a
	// ride-out's own dwell push through. fire() ORs this with the live check.
	a.snoozedAtArm = a.snooze != nil && a.snooze.Snoozed()
	a.epoch++ // invalidate any prior episode's in-flight fire callback
	epoch := a.epoch
	if a.timer != nil {
		a.timer.Stop()
	}
	// Ordinary timers have one stable semantic fire time: their original dueAt.
	// Callback scheduling latency must not change the event timestamp or identity.
	semanticFireAt := restartstate.PersonAlertFireTime(a.dueAt, a.dueAt)
	a.scheduleTimerLocked(a.dwell, epoch, semanticFireAt)
	a.log.Info("person_at_bike_timer_armed", "dwell", a.dwell.String())
}

// disarm marks the person absent and cancels any pending dwell timer. Called on
// the ABSENT edge — the person left before the dwell elapsed, so no alert.
func (a *personAtBikeAlerter) disarm() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.present = false
	a.presentSince = time.Time{} // episode ended
	a.dueAt = time.Time{}
	a.epoch++ // invalidate any in-flight fire callback for this episode
	if a.timer != nil {
		a.timer.Stop()
		a.timer = nil
	}
	a.log.Info("person_at_bike_timer_disarmed")
}

// resetSpatialState cancels any zone-dependent dwell when the detector cannot
// prove that its frame is registered to this notifier's exact ZoneSpec.
func (a *personAtBikeAlerter) resetSpatialState() {
	a.disarm()
}

// fire is the AfterFunc callback for a semantic fire time captured when the
// timer was scheduled. It re-checks that the person is still present (a late
// ABSENT could have raced the timer), that the bike is present, and that the
// rate-limit has elapsed, then dispatches the PERSON_AT_BIKE alert. Runs on the
// timer goroutine.
func (a *personAtBikeAlerter) fire(epoch uint64, semanticFireAt time.Time) {
	a.mu.Lock()
	// Stale-callback guard: arm/disarm bump a.epoch and Timer.Stop cannot cancel
	// an already-running callback, so a fire from a prior episode can reach here
	// against a newer episode's state (wrong clip t1, spurious alert). Bail if the
	// epoch we were armed under is no longer current.
	if epoch != a.epoch {
		a.mu.Unlock()
		a.log.Info("person_at_bike_suppressed", "reason", "stale_epoch")
		return
	}
	// Feed loss raises its atomic pause gate before waiting for this mutex. If
	// the timer callback won the mutex race but the outage edge arrived before
	// the safety checks below, fail closed here instead of emitting from stale
	// spatial state. The serialized feed reset will clear the remaining episode.
	if a.spatialAlertsPaused != nil && a.spatialAlertsPaused() {
		a.timer = nil
		a.dueAt = time.Time{}
		a.checkpointTrigger.MarkDirty()
		a.mu.Unlock()
		a.log.Info("person_at_bike_suppressed", "reason", "spatial_alerts_paused")
		return
	}
	// The timer is one-shot even when the bike/rate-limit gate suppresses it.
	a.timer = nil
	a.dueAt = time.Time{}
	// Every path past the epoch guard mutates checkpointed state (the cleared
	// deadline; on a real fire, lastFired too) on the timer goroutine. Mark
	// the checkpoint dirty so the next frame boundary captures it.
	a.checkpointTrigger.MarkDirty()
	// Guard against a race: disarm() may have run between the timer expiring and
	// this callback acquiring the lock. If so, the person just left — suppress.
	if !a.present {
		a.mu.Unlock()
		a.log.Info("person_at_bike_suppressed", "reason", "person_left_before_fire")
		return
	}
	// Rate-limit PERSON_AT_BIKE the same 5 min per kind the FSM applied to the
	// old EventGone path. Accounted here because the fire no longer flows through
	// the FSM's own rate-limiter.
	if a.rateLimit > 0 && !a.lastFired.IsZero() && semanticFireAt.Sub(a.lastFired) < a.rateLimit {
		a.mu.Unlock()
		a.log.Info("person_at_bike_suppressed", "reason", "rate_limited")
		return
	}
	// Cross-machine gate: only alert when the bike is actually present. Read the
	// lock-free snapshot written on the SSE goroutine (setBikePresent), never the
	// machine directly — this callback runs on the timer goroutine and a plain
	// bikeM.State() read here would race bikeM.Update().
	if !a.bikePresent.Load() {
		a.mu.Unlock()
		a.log.Info("person_at_bike_suppressed", "reason", "bike_not_present")
		return
	}
	a.lastFired = semanticFireAt
	a.firedCount++
	// Snapshot the episode start under the lock for the clip range. The person is
	// still present at fire time (a while-present alert), so the episode is open
	// and the clip is pinned partial (t1→semanticFireAt).
	episodeStart := a.presentSince
	if episodeStart.IsZero() {
		episodeStart = semanticFireAt
	}
	snoozedAtArm := a.snoozedAtArm
	a.mu.Unlock()

	ev := a.alertEvent(semanticFireAt, episodeStart)

	// Ride-out snooze (snooze.go): while snoozed, the phone push is SUPPRESSED but
	// the event still flows to the hub + history, tagged suppressed=snooze so the
	// dashboard renders it muted. Suppress if the snooze was active WHEN THIS
	// EPISODE ARMED (snoozedAtArm) OR is active now — the former closes the window
	// where a ride-out's own return auto-rearms the snooze between arm and fire,
	// which would otherwise let this dwell's push through. The live read is a
	// lock-free RWMutex read, safe on the timer goroutine.
	suppressed := snoozedAtArm || (a.snooze != nil && a.snooze.Snoozed())
	if suppressed {
		markSuppressed(ev.Metadata)
	}
	a.log.Info("person_at_bike_firing", "at", semanticFireAt.Format(time.RFC3339), "event_id", ev.EventID, "suppressed", suppressed)

	// Pin the clip range for retention (async, never blocks). The episode is open
	// (partial) — the person is still on scene. Playback uses the range, not this
	// file; the pin is the durable artifact + the gap/duration validation.
	if start, ok := clipStart(ev.Metadata); ok {
		a.pinner.Pin(ev, start, clipDuration(ev.Metadata), true)
	}

	// ntfy POST must not block the timer goroutine indefinitely; bound it. Skipped
	// entirely when snoozed — no phone buzz during an acknowledged ride-out.
	if !suppressed {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if err := a.emitter(ctx, ev); err != nil {
				a.log.Warn("person_at_bike ntfy failed", "err", err.Error())
				return
			}
			a.log.Info("person_at_bike_sent")
		}()
	}

	// Fan out to the live SSE hub and durable history so the dashboard renders
	// the alert (muted when suppressed). Both are non-blocking.
	if a.hub != nil {
		a.hub.Publish(ev)
	}
	if a.store != nil {
		a.store.Append(ev)
	}
}

// alertEvent builds the synthetic PERSON_AT_BIKE event carried on the hub +
// history feeds. It reuses the person stream identity so the dashboard shows the
// right camera/zone/object, stamps a stable synthetic EventID (the FSM's
// deterministic eventID hasher is unexported), and carries alertMetadata so the
// event is distinguishable from the routine person-present edge.
func (a *personAtBikeAlerter) alertEvent(at, episodeStart time.Time) dwellfsm.Event {
	metadata := alertMetadata()
	for key, value := range a.arrival.Metadata(at) {
		metadata[key] = value
	}
	event := dwellfsm.Event{
		At:       at,
		StreamID: personStreamID,
		Kind:     personAlertKind,
		Metadata: withClipRange(metadata, episodeStart, at),
		EventID:  restartstate.PersonAlertEventID(personStreamID.Key(), at),
		EMAValue: 1.0,
		RawValue: 1.0,
	}
	return enrichObservationMetadata(event, a.observationDiagnostics)
}

// pauseForShutdown prevents a timer callback from racing the final durable
// checkpoint while preserving the episode and original dueAt for restart.
func (a *personAtBikeAlerter) pauseForShutdown() {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.timer != nil {
		a.timer.Stop()
		a.timer = nil
	}
	a.epoch++
}

// stop cancels any pending timer and clears its state after the final shutdown
// checkpoint. Safe to call multiple times.
func (a *personAtBikeAlerter) stop() {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.timer != nil {
		a.timer.Stop()
		a.timer = nil
	}
	a.present = false
	a.presentSince = time.Time{}
	a.dueAt = time.Time{}
	a.epoch++ // invalidate any in-flight fire callback racing shutdown
}

func (a *personAtBikeAlerter) checkpoint() restartstate.PersonAlert {
	a.mu.Lock()
	defer a.mu.Unlock()
	return restartstate.PersonAlert{
		Present: a.present, PresentSince: a.presentSince, DueAt: a.dueAt,
		SnoozedAtArm: a.snoozedAtArm, LastFired: a.lastFired,
	}
}

// restoreCheckpoint is called before worker goroutines start, after the bike
// machine has been restored. It re-arms the original deadline rather than
// restarting a full dwell window.
func (a *personAtBikeAlerter) restoreCheckpoint(snapshot restartstate.PersonAlert, armTimer bool) error {
	if err := restartstate.ValidatePersonAlert(snapshot); err != nil {
		return err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.timer != nil {
		a.timer.Stop()
		a.timer = nil
	}
	a.epoch++
	a.present = snapshot.Present
	a.presentSince = snapshot.PresentSince
	a.dueAt = snapshot.DueAt
	a.snoozedAtArm = snapshot.SnoozedAtArm
	a.lastFired = snapshot.LastFired
	if armTimer {
		a.armRestoredTimerLocked(a.now())
	}
	return nil
}

func (a *personAtBikeAlerter) resumeRestoredTimer(admittedAt time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.armRestoredTimerLocked(admittedAt)
}

func (a *personAtBikeAlerter) armRestoredTimerLocked(admittedAt time.Time) {
	if !a.present || a.dueAt.IsZero() || a.timer != nil {
		return
	}
	epoch := a.epoch
	semanticFireAt := restartstate.PersonAlertFireTime(a.dueAt, admittedAt)
	delay := semanticFireAt.Sub(admittedAt)
	if delay < 0 {
		delay = 0
	}
	a.scheduleTimerLocked(delay, epoch, semanticFireAt)
}

// scheduleTimerLocked captures every input that defines event time and
// identity before the callback is asynchronous. The callback still evaluates
// the epoch and live safety gates when it actually runs.
func (a *personAtBikeAlerter) scheduleTimerLocked(delay time.Duration, epoch uint64, semanticFireAt time.Time) {
	beforeCallback := a.beforeTimerCallback
	a.timer = time.AfterFunc(delay, func() {
		if beforeCallback != nil {
			beforeCallback()
		}
		a.fire(epoch, semanticFireAt)
	})
}
