package interaction

import (
	"reflect"
	"testing"
	"time"
)

func obj(class string, x, y, w, h float64) *Object {
	return &Object{Class: class, Confidence: .9, Box: Rect{X: x, Y: y, W: w, H: h}}
}

func TestBaselineStatusMatchesEpisodeAdmissionState(t *testing.T) {
	e := NewEngine(DefaultConfig())
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	covered := obj("covered_motorcycle", 100, 100, 200, 150)
	person := obj("person", 90, 80, 80, 220)

	if got := e.BaselineStatus(); got != BaselineUnknown {
		t.Fatalf("initial baseline status = %q, want unknown", got)
	}
	e.Update(Observation{At: t0, Bike: covered, Person: person})
	if got := e.BaselineStatus(); got != BaselineUnknown {
		t.Fatalf("near-person baseline status = %q, want unknown", got)
	}
	e.Update(Observation{At: t0.Add(time.Second), Bike: covered})
	if got := e.BaselineStatus(); got != BaselineBaselining {
		t.Fatalf("one quiet sample status = %q, want baselining", got)
	}
	e.Update(Observation{At: t0.Add(2 * time.Second), Bike: covered})
	if got := e.BaselineStatus(); got != BaselineKnown {
		t.Fatalf("two quiet samples status = %q, want known", got)
	}
	e.Update(Observation{At: t0.Add(3 * time.Second), Bike: obj("uncovered_motorcycle", 100, 100, 200, 150)})
	if got := e.BaselineStatus(); got != BaselineBaselining {
		t.Fatalf("class-change status = %q, want baselining", got)
	}
	e.Reset()
	if got := e.BaselineStatus(); got != BaselineUnknown {
		t.Fatalf("reset status = %q, want unknown", got)
	}
}

func TestClassChangeWithSustainedProximityFires(t *testing.T) {
	e := NewEngine(DefaultConfig())
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	covered := obj("covered_motorcycle", 100, 100, 200, 150)
	for i := 0; i < 3; i++ {
		e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: covered})
	}
	person := obj("person", 270, 80, 80, 220)
	var got *EvidenceV1
	for i := 3; i <= 6; i++ {
		bike := covered
		if i >= 5 {
			bike = obj("uncovered_motorcycle", 100, 100, 200, 150)
		}
		if ev := e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike, Person: person, PostureHW: 1.2}); ev != nil {
			got = ev
		}
	}
	if got == nil {
		t.Fatal("expected interaction decision")
	}
	if got.Schema != SchemaV1 || !got.LocalChange.Observed {
		t.Fatalf("unexpected evidence: %+v", got)
	}
	if !got.Supporting.BentObserved {
		t.Fatal("posture should be retained as supporting evidence")
	}
	wantBasis := []string{"proximity", "temporal_relation", "local_bike_or_cover_change"}
	if !reflect.DeepEqual(got.DecisionBasis, wantBasis) {
		t.Fatalf("decision basis=%v, want %v", got.DecisionBasis, wantBasis)
	}
}

func TestPostureAndTrackLossCannotFire(t *testing.T) {
	e := NewEngine(DefaultConfig())
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	bike := obj("covered_motorcycle", 100, 100, 200, 150)
	person := obj("person", 270, 80, 80, 220)
	for i := 0; i < 3; i++ {
		e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike})
	}
	for i := 3; i < 8; i++ {
		if got := e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike, Person: person, PostureHW: 1.1}); got != nil {
			t.Fatalf("posture-only frame fired: %+v", got)
		}
	}
	for i := 8; i < 13; i++ {
		if got := e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike}); got != nil {
			t.Fatalf("track-loss-only frame fired: %+v", got)
		}
	}
}

func TestInterruptedProximityDoesNotSatisfyTemporalGate(t *testing.T) {
	cfg := DefaultConfig()
	cfg.MinimumNear = 3 * time.Second
	e := NewEngine(cfg)
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	bike := obj("covered_motorcycle", 100, 100, 200, 150)
	person := obj("person", 270, 80, 80, 220)
	for i := 0; i < 3; i++ {
		e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike})
	}
	// Two short proximity bursts separated by more than the continuity gap
	// cannot be added together to satisfy the three-second minimum.
	for _, second := range []int{3, 4, 8, 9} {
		e.Update(Observation{At: t0.Add(time.Duration(second) * time.Second), Bike: bike, Person: person})
	}
	changed := obj("uncovered_motorcycle", 100, 100, 200, 150)
	for _, second := range []int{14, 15} {
		if got := e.Update(Observation{At: t0.Add(time.Duration(second) * time.Second), Bike: changed, Person: person}); got != nil {
			t.Fatalf("interrupted proximity fired: %+v", got)
		}
	}
}

func TestSingleFrameClassFlickerDoesNotFire(t *testing.T) {
	e := NewEngine(DefaultConfig())
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	bike := obj("covered_motorcycle", 100, 100, 200, 150)
	person := obj("person", 270, 80, 80, 220)
	for i := 0; i < 3; i++ {
		e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike})
	}
	for i := 3; i <= 5; i++ {
		e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike, Person: person})
	}
	if got := e.Update(Observation{At: t0.Add(6 * time.Second), Bike: obj("uncovered_motorcycle", 100, 100, 200, 150), Person: person}); got != nil {
		t.Fatalf("single-frame class flicker fired: %+v", got)
	}
	if got := e.Update(Observation{At: t0.Add(7 * time.Second), Bike: bike, Person: person}); got != nil {
		t.Fatalf("return to baseline fired: %+v", got)
	}
}

func TestWalkByWithStableBikeDoesNotFire(t *testing.T) {
	e := NewEngine(DefaultConfig())
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	bike := obj("covered_motorcycle", 100, 100, 200, 150)
	for i := 0; i < 4; i++ {
		e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike})
	}
	for i := 4; i < 12; i++ {
		person := obj("person", float64(20+i*30), 80, 70, 220)
		if got := e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike, Person: person}); got != nil {
			t.Fatalf("walk-by fired: %+v", got)
		}
	}
}

func TestResetClearsCandidateAndRequiresFreshQuietBaseline(t *testing.T) {
	e := NewEngine(DefaultConfig())
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	bike := obj("covered_motorcycle", 100, 100, 200, 150)
	person := obj("person", 270, 80, 80, 220)
	for i := 0; i < 3; i++ {
		e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike})
	}
	e.Update(Observation{At: t0.Add(3 * time.Second), Bike: bike, Person: person})
	if !e.CandidateActive() {
		t.Fatal("precondition: candidate did not open")
	}
	e.Reset()
	if e.CandidateActive() {
		t.Fatal("reset retained candidate")
	}
	changed := obj("uncovered_motorcycle", 100, 100, 200, 150)
	for i := 4; i <= 8; i++ {
		if got := e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: changed, Person: person}); got != nil {
			t.Fatalf("reset frame reused stale baseline: %+v", got)
		}
	}
}

func TestSnapshotRestorePreservesActiveDecisionAndCooldown(t *testing.T) {
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	bike := obj("covered_motorcycle", 100, 100, 200, 150)
	person := obj("person", 270, 80, 80, 220)
	control := NewEngine(DefaultConfig())
	for i := 0; i < 3; i++ {
		control.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike})
	}
	control.Update(Observation{At: t0.Add(3 * time.Second), Bike: bike, Person: person})
	if !control.CandidateActive() {
		t.Fatal("precondition: candidate did not open")
	}
	restored := NewEngine(DefaultConfig())
	if err := restored.RestoreSnapshot(control.StateSnapshot()); err != nil {
		t.Fatal(err)
	}

	var controlDecision, restoredDecision *EvidenceV1
	for i := 4; i <= 6; i++ {
		current := bike
		if i >= 5 {
			current = obj("uncovered_motorcycle", 100, 100, 200, 150)
		}
		observation := Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: current, Person: person}
		if decision := control.Update(observation); decision != nil {
			controlDecision = decision
		}
		if decision := restored.Update(observation); decision != nil {
			restoredDecision = decision
		}
	}
	if !reflect.DeepEqual(controlDecision, restoredDecision) || controlDecision == nil {
		t.Fatalf("decisions differ control=%+v restored=%+v", controlDecision, restoredDecision)
	}

	afterDecision := NewEngine(DefaultConfig())
	if err := afterDecision.RestoreSnapshot(restored.StateSnapshot()); err != nil {
		t.Fatal(err)
	}
	if got := afterDecision.Update(Observation{
		At: t0.Add(10 * time.Second), Bike: obj("covered_motorcycle", 100, 100, 200, 150), Person: person,
	}); got != nil {
		t.Fatalf("restored cooldown emitted a duplicate decision: %+v", got)
	}
}

func TestMotionAndDepartureFires(t *testing.T) {
	cfg := DefaultConfig()
	cfg.DepartureHold = time.Second
	e := NewEngine(cfg)
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	bike := obj("uncovered_motorcycle", 100, 100, 200, 150)
	person := obj("person", 270, 80, 80, 220)
	for i := 0; i < 3; i++ {
		e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike})
	}
	for i := 3; i <= 5; i++ {
		moved := obj("uncovered_motorcycle", 100+float64((i-3)*50), 100, 200, 150)
		if got := e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: moved, Person: person}); got != nil && i < 5 {
			t.Fatalf("fired too early: %+v", got)
		}
	}
	got := e.Update(Observation{At: t0.Add(7 * time.Second), Person: person})
	if got == nil || !got.MotionDeparture.Departed {
		t.Fatalf("expected departure evidence, got %+v", got)
	}
	wantBasis := []string{"proximity", "temporal_relation", "bike_motion", "bike_departure"}
	if !reflect.DeepEqual(got.DecisionBasis, wantBasis) {
		t.Fatalf("decision basis=%v, want %v", got.DecisionBasis, wantBasis)
	}
}

func TestStrongLocalChangeBasisIncludesOnlySuccessfulBranch(t *testing.T) {
	e := NewEngine(DefaultConfig())
	t0 := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	bike := obj("covered_motorcycle", 100, 100, 200, 150)
	person := obj("person", 270, 80, 80, 220)
	for i := 0; i < 3; i++ {
		e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: bike})
	}
	var got *EvidenceV1
	for i := 3; i <= 5; i++ {
		current := bike
		if i == 5 {
			current = obj("covered_motorcycle", 225, 100, 280, 150)
		}
		got = e.Update(Observation{At: t0.Add(time.Duration(i) * time.Second), Bike: current, Person: person})
	}
	if got == nil {
		t.Fatal("expected strong local-change decision")
	}
	wantBasis := []string{"proximity", "temporal_relation", "local_bike_or_cover_change", "bike_motion"}
	if !reflect.DeepEqual(got.DecisionBasis, wantBasis) {
		t.Fatalf("decision basis=%v, want %v", got.DecisionBasis, wantBasis)
	}
}
