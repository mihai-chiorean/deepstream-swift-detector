package main

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/interaction"
	observationclassifier "github.com/mihai-chiorean/deepstream-swift-detector/notifier/observation"
)

func TestInteractionDispatchCarriesVersionedEvidence(t *testing.T) {
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	got := make(chan dwellfsm.Event, 1)
	a := newInteractionAlerter(discardLog(), config{}, nil, nil, nil, nil, nil,
		func(_ context.Context, e dwellfsm.Event) error { got <- e; return nil },
		interaction.NewEngine(interaction.DefaultConfig()))
	diagnostics := &observationDiagnostics{}
	diagnostics.publish(observationclassifier.Decision{
		Validity: observationclassifier.Known, Reason: observationclassifier.ReasonVisible,
	}, 1, t0.Add(-time.Second))
	a.observationDiagnostics = diagnostics
	evidence := &interaction.EvidenceV1{
		Schema: interaction.SchemaV1, Candidate: interaction.CandidatePersonBike, CandidateObserved: true,
		Decision:    interaction.DecisionInteractionObserved,
		Episode:     interaction.EpisodeEvidence{StartedAt: t0.Add(-3 * time.Second), DecidedAt: t0, DurationSeconds: 3},
		Proximity:   interaction.ProximityEvidence{Observed: true, SampleCount: 4},
		Temporal:    interaction.TemporalEvidence{MinimumSatisfied: true, NearSeconds: 3},
		LocalChange: interaction.LocalChangeEvidence{Observed: true, ClassBefore: "covered_motorcycle", ClassAfter: "uncovered_motorcycle"},
		Verifier:    interaction.VerifierEvidence{Schema: interaction.VerifierSchemaV1, Status: "pending", Effect: "post_alert_annotation_only", OriginalDecisionUnchanged: true},
	}
	a.dispatch(t0, evidence, false)
	select {
	case ev := <-got:
		if ev.Metadata["alert"] != interactionAlertName || ev.Metadata[interactionSchemaKey] != interaction.SchemaV1 {
			t.Fatalf("metadata=%v", ev.Metadata)
		}
		decodeObservationChronology(t, ev)
		var decoded interaction.EvidenceV1
		if err := json.Unmarshal([]byte(ev.Metadata[interactionEvidenceKey]), &decoded); err != nil {
			t.Fatal(err)
		}
		if decoded.Supporting.BentObserved {
			t.Fatal("posture unexpectedly became decisive")
		}
	case <-time.After(time.Second):
		t.Fatal("interaction emitter not called")
	}
}

func TestInteractionBodyUsesObservableSummary(t *testing.T) {
	got := interactionBody(map[string]string{interactionSummaryKey: "bike moved after sustained proximity"})
	if got != "bike moved after sustained proximity" {
		t.Fatalf("body=%q", got)
	}
}

func TestInteractionCandidateOpenedDuringSnoozeStaysSuppressed(t *testing.T) {
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(t0)
	snooze := newSnoozeState(discardLog(), clock.now)
	t.Cleanup(snooze.stop)
	snooze.Arm(time.Hour)
	hub := eventfeed.NewHub()
	events, stopHub := drainHub(t, hub)
	emitted := make(chan dwellfsm.Event, 1)
	a := newInteractionAlerter(discardLog(), config{}, nil, hub, nil, nil, snooze,
		func(_ context.Context, e dwellfsm.Event) error { emitted <- e; return nil }, nil)
	t.Cleanup(a.stop)
	bike := &interaction.Object{Class: "covered_motorcycle", Confidence: .9, Box: interaction.Rect{X: 100, Y: 100, W: 200, H: 150}}
	person := &interaction.Object{Class: "person", Confidence: .9, Box: interaction.Rect{X: 270, Y: 80, W: 80, H: 220}}
	for i := 0; i < 3; i++ {
		a.onFrame(interaction.Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike})
	}
	for i := 3; i <= 5; i++ {
		a.onFrame(interaction.Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike, Person: person})
	}
	// Auto-rearm/clear can happen before the observable outcome. The candidate's
	// arm-time snooze snapshot must still suppress the eventual push.
	snooze.Clear(snoozeReasonManual)
	changed := &interaction.Object{Class: "uncovered_motorcycle", Confidence: .9, Box: bike.Box}
	for i := 6; i <= 7; i++ {
		a.onFrame(interaction.Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: changed, Person: person})
	}
	stopHub()
	if len(*events) != 1 || (*events)[0].Metadata[suppressedMetaKey] != suppressedMetaVal {
		t.Fatalf("suppressed interaction event=%+v", *events)
	}
	select {
	case ev := <-emitted:
		t.Fatalf("snoozed candidate sent push: %+v", ev)
	default:
	}
}
