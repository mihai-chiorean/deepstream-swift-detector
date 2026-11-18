// interactionalert.go emits high-priority alerts only after the versioned
// interaction engine observes sustained person-bike proximity and a bike/cover
// outcome. Posture and person track loss are supporting evidence, never alert
// predicates.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	ntfysink "github.com/mihai-chiorean/dwellfsm/sinks/ntfy"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/interaction"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/restartstate"
)

const (
	interactionAlertKind   = dwellfsm.EventPresent
	interactionAlertName   = interaction.DecisionInteractionObserved
	interactionEvidenceKey = "interaction.evidence"
	interactionSchemaKey   = "interaction.schema"
	interactionSummaryKey  = "interaction.summary"
	lightningCooldown      = interaction.LightningCooldown
)

func newInteractionNtfyEmitter(log *slog.Logger, cfg config) ntfyEmitter {
	client := ntfysink.NewClient(nil, strings.TrimRight(cfg.NtfyBaseURL, "/"), cfg.NtfyTopic, 5*time.Second)
	return func(ctx context.Context, e dwellfsm.Event) error {
		actions := snoozeActionHeader(cfg.SnoozeActionBaseURL, mintSnoozeTicket(cfg.SnoozeActionSecret, time.Now()), 0)
		_, err := client.Publish(ctx, ntfysink.Message{
			Title: "Edge vision — interaction at bike",
			Body:  interactionBody(e.Metadata), Priority: "high",
			Tags: "rotating_light,motorcycle", Actions: actions,
			Click: clickURL(cfg.DashboardBaseURL, e.EventID),
		})
		return err
	}
}

func interactionBody(md map[string]string) string {
	if summary := strings.TrimSpace(md[interactionSummaryKey]); summary != "" {
		return summary
	}
	return "Sustained person-bike proximity with an observable bike or cover change"
}

type interactionAlerter struct {
	log     *slog.Logger
	person  *personAtBikeAlerter
	hub     *eventfeed.Hub
	store   historyStore
	pinner  *clipPinner
	snooze  *snoozeState
	emitter ntfyEmitter
	engine  *interaction.Engine
	// observationDiagnostics is description context only. It cannot create,
	// suppress, or alter the real-time interaction decision.
	observationDiagnostics *observationDiagnostics

	freezeUntil      atomic.Int64
	stopped          atomic.Bool
	mu               sync.Mutex
	snoozedCandidate bool
	// spatialAlertsPaused is the feed watcher's lock-free frozen predicate.
	// Checking it under mu prevents a frame already admitted by onFrame's outer
	// gate from rebuilding interaction/arrival state after feed-down reset.
	spatialAlertsPaused func() bool

	// checkpointTrigger marks the restart checkpoint dirty on the interaction
	// write triggers: candidate open/close, an
	// evidence decision, and a lightning-freeze set. Nil-safe; a single
	// atomic store — capture happens later at the frame boundary.
	checkpointTrigger *checkpointWriteTrigger
}

func newInteractionAlerter(
	log *slog.Logger,
	cfg config,
	person *personAtBikeAlerter,
	hub *eventfeed.Hub,
	store historyStore,
	pinner *clipPinner,
	snooze *snoozeState,
	emitter ntfyEmitter,
	engine *interaction.Engine,
) *interactionAlerter {
	if emitter == nil {
		emitter = newInteractionNtfyEmitter(log, cfg)
	}
	if engine == nil {
		engine = interaction.NewEngine(interaction.DefaultConfig())
	}
	a := &interactionAlerter{log: log, person: person, hub: hub, store: store, pinner: pinner, snooze: snooze, emitter: emitter, engine: engine}
	return a
}

func (a *interactionAlerter) setBikePresent(present bool) {
	if a.person != nil {
		a.person.setBikePresent(present)
	}
}

func (a *interactionAlerter) observeBikePresence(present bool, at time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.spatialAlertsPaused != nil && a.spatialAlertsPaused() {
		return
	}
	if a.person != nil {
		a.person.observeBikePresence(present, at)
	}
}

func (a *interactionAlerter) freeze(now time.Time) {
	until := now.Add(lightningCooldown).UnixNano()
	if until > a.freezeUntil.Load() {
		a.freezeUntil.Store(until)
		// A freeze SET is a checkpoint write trigger; expiry is passive time
		// passage and deliberately is not.
		a.checkpointTrigger.MarkDirty()
	}
}

func (a *interactionAlerter) frozen(now time.Time) bool {
	return now.UnixNano() < a.freezeUntil.Load()
}

func (a *interactionAlerter) resetSpatialState() {
	a.mu.Lock()
	a.engine.Reset()
	a.snoozedCandidate = false
	a.mu.Unlock()
	if a.person != nil {
		a.person.resetArrivalBaseline()
	}
}

func (a *interactionAlerter) checkpoint() restartstate.InteractionAlert {
	a.mu.Lock()
	defer a.mu.Unlock()
	var freezeUntil time.Time
	if value := a.freezeUntil.Load(); value != 0 {
		freezeUntil = time.Unix(0, value).UTC()
	}
	return restartstate.InteractionAlert{
		Engine: a.engine.StateSnapshot(), FreezeUntil: freezeUntil,
		SnoozedCandidate: a.snoozedCandidate,
	}
}

func (a *interactionAlerter) baselineStatus() interaction.BaselineStatus {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.engine.BaselineStatus()
}

func (a *interactionAlerter) restoreCheckpoint(snapshot restartstate.InteractionAlert) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.engine.RestoreSnapshot(snapshot.Engine); err != nil {
		return err
	}
	freezeUntil := int64(0)
	if !snapshot.FreezeUntil.IsZero() {
		freezeUntil = snapshot.FreezeUntil.UnixNano()
	}
	a.freezeUntil.Store(freezeUntil)
	a.snoozedCandidate = snapshot.SnoozedCandidate
	a.stopped.Store(false)
	return nil
}

func (a *interactionAlerter) stop() {
	a.stopped.Store(true)
	a.resetSpatialState()
}

func (a *interactionAlerter) pauseForShutdown() {
	a.stopped.Store(true)
}

func (a *interactionAlerter) onFrame(o interaction.Observation) {
	a.mu.Lock()
	if a.stopped.Load() || (a.spatialAlertsPaused != nil && a.spatialAlertsPaused()) {
		a.mu.Unlock()
		return
	}
	candidateBefore := a.engine.CandidateActive()
	evidence := a.engine.Update(o)
	if evidence != nil || a.engine.CandidateActive() != candidateBefore {
		// Candidate open/close and evidence decisions are checkpoint write
		// triggers: the episode/baseline state just changed.
		a.checkpointTrigger.MarkDirty()
	}
	if a.engine.CandidateActive() && a.snooze != nil && a.snooze.Snoozed() {
		a.snoozedCandidate = true
	}
	if evidence == nil {
		if !a.engine.CandidateActive() {
			a.snoozedCandidate = false
		}
		a.mu.Unlock()
		return
	}
	suppressed := a.snoozedCandidate || (a.snooze != nil && a.snooze.Snoozed())
	a.dispatch(o.At, evidence, suppressed)
	a.snoozedCandidate = false
	a.mu.Unlock()
}

func interactionSummary(e *interaction.EvidenceV1) string {
	switch {
	case e.MotionDeparture.Departed:
		return "Person stayed near the bike; bike motion and departure were observed"
	case e.LocalChange.ClassBefore != e.LocalChange.ClassAfter:
		return fmt.Sprintf("Person stayed near the bike; cover state changed from %s to %s", e.LocalChange.ClassBefore, e.LocalChange.ClassAfter)
	default:
		return "Person stayed near the bike; local bike change and motion were observed"
	}
}

func (a *interactionAlerter) dispatch(now time.Time, evidence *interaction.EvidenceV1, suppressed bool) {
	payload, err := json.Marshal(evidence)
	if err != nil {
		a.log.Error("interaction_evidence_encode_failed", "err", err.Error())
		return
	}
	episodeStart := evidence.Episode.StartedAt
	if episodeStart.IsZero() {
		episodeStart = now
	}
	md := withClipRange(map[string]string{
		"alert":                interactionAlertName,
		interactionSchemaKey:   interaction.SchemaV1,
		interactionEvidenceKey: string(payload),
		interactionSummaryKey:  interactionSummary(evidence),
	}, episodeStart, now)
	ev := dwellfsm.Event{
		At: now, StreamID: personStreamID, Kind: interactionAlertKind,
		Metadata: md,
		EventID:  fmt.Sprintf("%s#interaction-%d", personStreamID.Key(), now.UnixNano()),
		EMAValue: 1, RawValue: 1,
	}
	ev = enrichObservationMetadata(ev, a.observationDiagnostics)
	if suppressed {
		markSuppressed(ev.Metadata)
	}
	a.log.Info("interaction_observed", "event_id", ev.EventID, "summary", ev.Metadata[interactionSummaryKey], "suppressed", suppressed)
	if a.pinner != nil {
		if start, ok := clipStart(ev.Metadata); ok {
			a.pinner.Pin(ev, start, clipDuration(ev.Metadata), true)
		}
	}
	if !suppressed && a.emitter != nil {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if err := a.emitter(ctx, ev); err != nil {
				a.log.Warn("interaction ntfy failed", "err", err.Error())
			}
		}()
	}
	if a.hub != nil {
		a.hub.Publish(ev)
	}
	if a.store != nil {
		a.store.Append(ev)
	}
}
