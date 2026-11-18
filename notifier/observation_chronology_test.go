package main

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	observationclassifier "github.com/mihai-chiorean/deepstream-swift-detector/notifier/observation"
)

func decodeObservationChronology(t *testing.T, event dwellfsm.Event) observationChronologyWire {
	t.Helper()
	raw := event.Metadata[observationChronologyKey]
	if raw == "" {
		t.Fatalf("missing %s: %v", observationChronologyKey, event.Metadata)
	}
	var chronology observationChronologyWire
	if err := json.Unmarshal([]byte(raw), &chronology); err != nil {
		t.Fatal(err)
	}
	return chronology
}

func TestObservationChronologyCollapsesTransitionsAndCapturesRecovery(t *testing.T) {
	diagnostics := &observationDiagnostics{}
	base := time.Date(2026, 9, 4, 18, 0, 0, 0, time.UTC)
	diagnostics.publish(observationclassifier.Decision{
		Validity: observationclassifier.Known, Reason: observationclassifier.ReasonVisible,
	}, 1, base)
	diagnostics.publish(observationclassifier.Decision{
		Validity: observationclassifier.Known, Reason: observationclassifier.ReasonVisible,
	}, 2, base.Add(time.Second))
	diagnostics.publish(observationclassifier.Decision{
		Validity: observationclassifier.Unknown, Reason: observationclassifier.ReasonOccluded,
	}, 3, base.Add(2*time.Second))
	diagnostics.publish(observationclassifier.Decision{
		Validity: observationclassifier.Known, Reason: observationclassifier.ReasonVisibleLowConfidence,
	}, 4, base.Add(5*time.Second))
	diagnostics.publish(observationclassifier.Decision{
		Validity: observationclassifier.Known, Reason: observationclassifier.ReasonClearAbsent,
	}, 5, base.Add(10*time.Second))

	event := enrichObservationMetadata(dwellfsm.Event{At: base.Add(10 * time.Second)}, diagnostics)
	chronology := decodeObservationChronology(t, event)
	if chronology.Schema != observationChronologySchema || len(chronology.Transitions) != 4 {
		t.Fatalf("chronology=%+v", chronology)
	}
	wantReasons := []string{"visible", "occluded", "visible_low_confidence", "clear_absent"}
	wantOffsets := []float64{-10, -8, -5, 0}
	for i, transition := range chronology.Transitions {
		if transition.Reason != wantReasons[i] || transition.OffsetSeconds != wantOffsets[i] {
			t.Fatalf("transition[%d]=%+v, want reason=%s offset=%v", i, transition, wantReasons[i], wantOffsets[i])
		}
	}
	if strings.Contains(event.Metadata[observationChronologyKey], `"track_id"`) ||
		strings.Contains(event.Metadata[observationChronologyKey], `"bbox"`) ||
		strings.Contains(event.Metadata[observationChronologyKey], `"detector_confidence"`) ||
		strings.Contains(event.Metadata[observationChronologyKey], `"tracker_confidence"`) {
		t.Fatalf("raw tracker evidence leaked: %s", event.Metadata[observationChronologyKey])
	}
}

func TestObservationChronologyIsBoundedByCountAndTime(t *testing.T) {
	diagnostics := &observationDiagnostics{}
	base := time.Date(2026, 9, 4, 18, 0, 0, 0, time.UTC)
	for i := 0; i < observationChronologyLimit+5; i++ {
		decision := observationclassifier.Decision{
			Validity: observationclassifier.Known, Reason: observationclassifier.ReasonVisible,
		}
		if i%2 == 1 {
			decision.Validity = observationclassifier.Unknown
			decision.Reason = observationclassifier.ReasonOccluded
		}
		diagnostics.publish(decision, int64(i+1), base.Add(time.Duration(i)*time.Second))
	}
	eventAt := base.Add(time.Duration(observationChronologyLimit+4) * time.Second)
	chronology := decodeObservationChronology(t, enrichObservationMetadata(dwellfsm.Event{At: eventAt}, diagnostics))
	if len(chronology.Transitions) != observationChronologyLimit {
		t.Fatalf("transitions=%d, want %d", len(chronology.Transitions), observationChronologyLimit)
	}

	old := &observationDiagnostics{}
	old.publish(observationclassifier.Decision{
		Validity: observationclassifier.Known, Reason: observationclassifier.ReasonVisible,
	}, 1, base)
	metadata := enrichObservationMetadata(dwellfsm.Event{At: base.Add(observationChronologyWindow + time.Second)}, old).Metadata
	if _, ok := metadata[observationChronologyKey]; ok {
		t.Fatalf("stale chronology survived time bound: %v", metadata)
	}
}

func TestObservationChronologyDoesNotCrossResetOrDiscontinuity(t *testing.T) {
	base := time.Date(2026, 9, 4, 18, 0, 0, 0, time.UTC)
	diagnostics := &observationDiagnostics{}
	diagnostics.publish(observationclassifier.Decision{
		Validity: observationclassifier.Known, Reason: observationclassifier.ReasonVisible,
	}, 1, base)
	diagnostics.publish(observationclassifier.Decision{
		Validity: observationclassifier.Unknown, Reason: observationclassifier.ReasonDiscontinuity,
		TrustReset: true,
	}, 4, base.Add(time.Second))
	event := enrichObservationMetadata(dwellfsm.Event{At: base.Add(time.Second)}, diagnostics)
	if _, ok := event.Metadata[observationChronologyKey]; ok {
		t.Fatalf("pre-gap chronology crossed discontinuity: %v", event.Metadata)
	}

	diagnostics.publish(observationclassifier.Decision{
		Validity: observationclassifier.Known, Reason: observationclassifier.ReasonVisible,
	}, 5, base.Add(2*time.Second))
	chronology := decodeObservationChronology(t, enrichObservationMetadata(
		dwellfsm.Event{At: base.Add(2 * time.Second)}, diagnostics,
	))
	if len(chronology.Transitions) != 1 || chronology.Transitions[0].Reason != "visible" {
		t.Fatalf("post-gap chronology=%+v", chronology)
	}

	diagnostics.clear()
	if metadata := diagnostics.metadataAt(base.Add(3 * time.Second)); metadata != nil {
		t.Fatalf("reset retained chronology: %v", metadata)
	}
}

func TestPersonAlertReceivesBoundedChronology(t *testing.T) {
	base := time.Date(2026, 9, 4, 18, 0, 0, 0, time.UTC)
	diagnostics := &observationDiagnostics{}
	diagnostics.publish(observationclassifier.Decision{
		Validity: observationclassifier.Known, Reason: observationclassifier.ReasonVisible,
	}, 1, base)

	arrival := newAnchorArrivalClassifier(time.Minute, 30*time.Second)
	arrival.Observe(true, base)
	person := &personAtBikeAlerter{arrival: arrival, observationDiagnostics: diagnostics}
	personEvent := person.alertEvent(base.Add(15*time.Second), base)
	if personEvent.Metadata[arrivalMetadataKey] != arrivalApproachExisting {
		t.Fatalf("approach-existing metadata lost: %v", personEvent.Metadata)
	}
	decodeObservationChronology(t, personEvent)
}
