package temporal

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/swift-edge-vision/notifier/interaction"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/presence"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/restartcheckpoint"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/restartstate"
)

func TestCommittedRestartFixturesPassCheckpointStrategy(t *testing.T) {
	paths, err := filepath.Glob(filepath.Join("testdata", "restart-*.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) == 0 {
		t.Fatal("no committed restart fixtures found")
	}
	for _, path := range paths {
		path := path
		t.Run(filepath.Base(path), func(t *testing.T) {
			payload, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			trace, err := DecodeTrace(bytes.NewReader(payload))
			if err != nil {
				t.Fatal(err)
			}
			result, err := Replay(trace, "checkpoint")
			if err != nil {
				t.Fatal(err)
			}
			if !result.Comparison.CorrectnessGatePass {
				t.Fatalf("checkpoint restart diverged: %+v", result.Comparison)
			}
		})
	}
}

func TestCheckpointStrategyFailsClosedOnStaleAndCorruptState(t *testing.T) {
	for _, action := range []string{"stale_checkpoint", "corrupt_checkpoint"} {
		t.Run(action, func(t *testing.T) {
			payload := encodedTrace(t, validHeader("checkpoint-"+action),
				observation(0, .8, 0), observation(50_000_000, .8, 0),
				Marker{Schema: TraceSchema, Type: "marker", AtNS: 75_000_000, Name: action, Action: action},
				observation(100_000_000, .8, 0),
			)
			result, err := Replay(decodeForTest(t, payload), "checkpoint")
			if err != nil {
				t.Fatal(err)
			}
			if result.Comparison.CorrectnessGatePass || len(result.Faulted.Restarts) != 1 {
				t.Fatalf("%s did not fail closed: %+v", action, result)
			}
			if result.Faulted.Restarts[0].After.RecoveryPhase != "unknown" || result.Faulted.Restarts[0].After.BikeState != "ABSENT" {
				t.Fatalf("%s admitted state: %+v", action, result.Faulted.Restarts[0].After)
			}
		})
	}
}

func TestCheckpointStrategyUsesPeriodicDurableCuts(t *testing.T) {
	// The pre-crash prefix carries EMA state (0.2 seeds the bike smoother)
	// while staying strictly below every enter threshold, so no transition
	// fires and no transition-triggered cut exists: the periodic grid is the
	// only durable-cut source, exactly what this test pins. The post-crash
	// 0.1 sample makes the surviving EMA state observable in Terminal.
	for _, testCase := range []struct {
		name      string
		restartAt int64
		wantPass  bool
	}{
		{name: "before-first-write", restartAt: 250_000_000, wantPass: false},
		{name: "on-first-write", restartAt: 500_000_000, wantPass: true},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			payload := encodedTrace(t, validHeader("periodic-"+testCase.name),
				observation(0, .2, 0),
				Marker{Schema: TraceSchema, Type: "marker", AtNS: testCase.restartAt, Name: testCase.name, Action: "crash_restart"},
				observation(1_000_000_000, .1, 0),
			)
			result, err := Replay(decodeForTest(t, payload), "checkpoint")
			if err != nil {
				t.Fatal(err)
			}
			if result.Comparison.CorrectnessGatePass != testCase.wantPass {
				t.Fatalf("gate pass=%v, want %v: %+v", result.Comparison.CorrectnessGatePass, testCase.wantPass, result.Comparison)
			}
		})
	}
}

func TestTransitionCutPersistsEdgeBeforeAnyPeriodicWrite(t *testing.T) {
	// The 0.8 sample seeds the bike EMA above the enter threshold: PRESENT
	// fires at t=0 and production's transition-triggered saver makes that
	// edge durable at the frame boundary — long before the first 500 ms
	// periodic write. A crash at 250 ms must therefore restore the edge.
	payload := encodedTrace(t, validHeader("transition-cut-before-grid"),
		observation(0, .8, 0),
		Marker{Schema: TraceSchema, Type: "marker", AtNS: 250_000_000, Name: "before-first-periodic-write", Action: "crash_restart"},
		observation(1_000_000_000, .8, 0),
	)
	result, err := Replay(decodeForTest(t, payload), "checkpoint")
	if err != nil {
		t.Fatal(err)
	}
	if !result.Comparison.CorrectnessGatePass {
		t.Fatalf("transition-cut restore diverged: %+v", result.Comparison)
	}
	if len(result.Faulted.Restarts) != 1 || result.Faulted.Restarts[0].After.BikeState != "PRESENT" {
		t.Fatalf("restart projection = %+v, want restored PRESENT", result.Faulted.Restarts)
	}
}

func TestRestartFixturesEquivalentUnderPeriodicAndTransitionCuts(t *testing.T) {
	// Checkpoint equivalence hard gate: the committed fixtures must produce
	// IDENTICAL green results whether the pre-crash cut is carried by the
	// implicit 500 ms grid alone (the original materialization) or by the
	// explicit pre-crash markers plus transition cuts alone (what survives
	// the Stage 2b cadence change). Only then does a later floor change
	// leave the fixtures meaningful without touching timelines or outputs.
	paths, err := filepath.Glob(filepath.Join("testdata", "restart-*.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) != 4 {
		t.Fatalf("committed correctness-gating restart fixtures = %d, want 4", len(paths))
	}
	paths = append(paths, filepath.Join("testdata", "overdue-person-alert-admission.jsonl"))
	for _, path := range paths {
		path := path
		t.Run(filepath.Base(path), func(t *testing.T) {
			payload, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			trace, err := DecodeTrace(bytes.NewReader(payload))
			if err != nil {
				t.Fatal(err)
			}
			periodic, err := replayWithCuts(trace, "checkpoint", cutsPeriodic)
			if err != nil {
				t.Fatal(err)
			}
			transitions, err := replayWithCuts(trace, "checkpoint", cutsTransitions)
			if err != nil {
				t.Fatal(err)
			}
			if trace.Header.Eligibility.Correctness {
				if !periodic.Comparison.CorrectnessGatePass {
					t.Fatalf("periodic materialization diverged: %+v", periodic.Comparison)
				}
				if !transitions.Comparison.CorrectnessGatePass {
					t.Fatalf("marker+transition materialization diverged: %+v", transitions.Comparison)
				}
			}
			left, err := json.Marshal(periodic)
			if err != nil {
				t.Fatal(err)
			}
			right, err := json.Marshal(transitions)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(left, right) {
				t.Fatalf("materializations disagree:\nperiodic:    %s\ntransitions: %s", left, right)
			}
		})
	}
}

func TestEvaluatorCheckpointUsesCompleteSharedProductionSnapshot(t *testing.T) {
	d, err := newDriver()
	if err != nil {
		t.Fatal(err)
	}
	coverage := Coverage{}
	for second := int64(0); second < 3; second++ {
		d.step(quietBikeObservation(second*1_000_000_000, "covered_motorcycle"), &coverage)
	}
	for second := int64(3); second < 6; second++ {
		near := quietBikeObservation(second*1_000_000_000, "covered_motorcycle")
		near.Person = &interaction.Object{Class: "person", Confidence: .9, Box: interaction.Rect{X: 270, Y: 80, W: 80, H: 220}}
		near.PersonIndicator = 1
		d.step(near, &coverage)
	}
	if !d.interaction.CandidateActive() || !d.personAlert.present {
		t.Fatal("test driver did not establish active shared state")
	}
	d.personAlert.snoozedAtArm = true
	d.snoozedCandidate = true
	d.freezeUntilNS = 6_000_000_000
	digest := strings.Repeat("a", 64)
	binding := restartcheckpoint.Binding{ConfigSHA256: digest, ZoneSpecSHA256: digest}
	zone := restartstate.ZoneSpecAck{Schema: "swift-edge-vision.zone-spec/v1", Revision: 9, ContentSHA256: digest, CameraID: "trace-camera"}
	payload, _, err := d.checkpoint(5_000_000_000, binding, zone)
	if err != nil {
		t.Fatal(err)
	}
	var snapshot restartstate.Snapshot
	savedAt, err := restartcheckpoint.Decode(payload, binding, replayEpoch.Add(5*time.Second), restartcheckpoint.DefaultMaxAge, &snapshot)
	if err != nil {
		t.Fatal(err)
	}
	if err := snapshot.Validate(savedAt); err != nil {
		t.Fatal(err)
	}
	if snapshot.ZoneSpec != zone || !snapshot.PersonAlert.SnoozedAtArm || !snapshot.Interaction.SnoozedCandidate || snapshot.Interaction.FreezeUntil.IsZero() {
		t.Fatalf("shared snapshot omitted production fields: %+v", snapshot)
	}
}

func TestFeedLossDisarmsPersonAlertBeforeDueTimerAdvances(t *testing.T) {
	for _, testCase := range []struct {
		name       string
		dueAt      time.Duration
		wantAlerts int
	}{
		{name: "deadline-on-feed-loss-edge", dueAt: 15 * time.Second, wantAlerts: 0},
		{name: "deadline-before-feed-loss-edge", dueAt: 15*time.Second - time.Nanosecond, wantAlerts: 1},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			d, err := newDriver()
			if err != nil {
				t.Fatal(err)
			}
			coverage := Coverage{}
			d.personAlert.present = true
			d.personAlert.bikePresent = true
			d.personAlert.presentSince = replayEpoch
			d.personAlert.dueAt = replayEpoch.Add(testCase.dueAt)

			fault := observation(int64(15*time.Second), .8, 1)
			*fault.Gates.FeedAvailable = false
			d.step(fault, &coverage)
			if d.personAlert.projection().Armed {
				t.Fatal("feed loss left temporal PERSON_AT_BIKE projection armed")
			}
			alerts := 0
			for _, event := range d.events {
				if event.Stream == "person_alert" {
					alerts++
				}
			}
			if alerts != testCase.wantAlerts {
				t.Fatalf("PERSON_AT_BIKE events = %d, want %d", alerts, testCase.wantAlerts)
			}

			// Recovery rebaselines rather than resurrecting the old deadline.
			d.step(observation(int64(16*time.Second), .8, 0), &coverage)
			d.advanceTimers(int64(60 * time.Second))
			alerts = 0
			for _, event := range d.events {
				if event.Stream == "person_alert" {
					alerts++
				}
			}
			if alerts != testCase.wantAlerts {
				t.Fatalf("feed restore changed alert count to %d, want %d", alerts, testCase.wantAlerts)
			}
		})
	}
}

func TestCheckpointReplayFeedLossAtPersonDeadlineFailsClosed(t *testing.T) {
	probe, err := newDriver()
	if err != nil {
		t.Fatal(err)
	}
	coverage := Coverage{}
	records := make([]any, 0, 32)
	for index := int64(0); index < 200 && probe.personAlert.dueAt.IsZero(); index++ {
		value := observation(index*50_000_000, .8, 1)
		records = append(records, value)
		probe.step(value, &coverage)
	}
	if probe.personAlert.dueAt.IsZero() {
		t.Fatal("prelude did not arm temporal PERSON_AT_BIKE timer")
	}
	dueAtNS := probe.personAlert.dueAt.Sub(replayEpoch).Nanoseconds()
	fault := observation(dueAtNS, .8, 1)
	*fault.Gates.FeedAvailable = false
	records = append(records,
		fault,
		Marker{Schema: TraceSchema, Type: "marker", AtNS: dueAtNS + 1, Name: "restart-at-feed-loss-deadline", Action: "crash_restart"},
		observation(dueAtNS+int64(time.Second), .8, 0),
		observation(dueAtNS+int64(2*time.Second), .8, 0),
	)

	result, err := Replay(decodeForTest(t, encodedTrace(t, validHeader("feed-loss-at-person-deadline"), records...)), "checkpoint")
	if err != nil {
		t.Fatal(err)
	}
	// Feed loss invalidates the durable checkpoint, so a restart deliberately
	// rebaselines and may renumber later presence edges. That fail-closed reset is
	// not bit-equivalent to the uninterrupted run; the safety contract here is
	// that neither side invents the stale wall-clock alert.
	if result.Comparison.CorrectnessGatePass || !result.Comparison.InputHandlingEqual {
		t.Fatalf("feed-loss restart did not take the expected fail-closed path: %+v", result.Comparison)
	}
	if len(result.Faulted.Restarts) != 1 || result.Faulted.Restarts[0].After.PersonAlert.Armed {
		t.Fatalf("restart retained feed-invalid person timer: %+v", result.Faulted.Restarts)
	}
	for _, run := range []Run{result.Baseline, result.Faulted} {
		for _, event := range run.Events {
			if event.Stream == "person_alert" {
				t.Fatalf("feed-loss deadline emitted stale PERSON_AT_BIKE event: %+v", event)
			}
		}
	}
	for _, event := range append(result.Comparison.MissingEvents, result.Comparison.InventedEvents...) {
		if event.Stream == "person_alert" {
			t.Fatalf("restart comparison disagreed on PERSON_AT_BIKE safety: %+v", result.Comparison)
		}
	}
}

func boolPointer(value bool) *bool { return &value }

func validHeader(caseID string) Header {
	digest := strings.Repeat("a", 64)
	return Header{
		Schema: TraceSchema, Type: "header", CaseID: caseID,
		SourceSHA256: digest, ModelSHA256: digest, ZoneSpecSHA256: digest,
		ConfigSHA256: ProductionConfigSHA256(),
		Cadence:      Cadence{Kind: "synthetic", Hz: 20},
		Eligibility:  Eligibility{Correctness: true},
	}
}

func observation(atNS int64, bike, person float64) Observation {
	return Observation{
		Schema: TraceSchema, Type: "observation", AtNS: atNS,
		BikeIndicator: bike, PersonIndicator: person,
		PostureHW: 0,
		Gates:     Gates{FeedAvailable: boolPointer(true), SceneValid: boolPointer(true), GlobalChange: boolPointer(false)},
	}
}

func quietBikeObservation(atNS int64, class string) Observation {
	value := observation(atNS, .8, 0)
	value.Bike = &interaction.Object{
		Class: class, Confidence: .9,
		Box: interaction.Rect{X: 100, Y: 100, W: 200, H: 150},
	}
	return value
}

func encodedTrace(t *testing.T, header Header, records ...any) []byte {
	t.Helper()
	var buffer bytes.Buffer
	write := func(record any) {
		payload, err := json.Marshal(record)
		if err != nil {
			t.Fatal(err)
		}
		buffer.Write(payload)
		buffer.WriteByte('\n')
	}
	write(header)
	observations, markers := 0, 0
	for _, record := range records {
		write(record)
		switch record.(type) {
		case Observation:
			observations++
		case Marker:
			markers++
		}
	}
	write(Footer{Schema: TraceSchema, Type: "footer", Observations: observations, Markers: markers})
	return buffer.Bytes()
}

func decodeForTest(t *testing.T, payload []byte) Trace {
	t.Helper()
	trace, err := DecodeTrace(bytes.NewReader(payload))
	if err != nil {
		t.Fatalf("DecodeTrace: %v", err)
	}
	return trace
}

func TestDecodeTraceRejectsUnknownField(t *testing.T) {
	header := validHeader("unknown-field")
	payload := encodedTrace(t, header, observation(0, 0.8, 0))
	payload = bytes.Replace(payload, []byte(`"bike_indicator":0.8`), []byte(`"bike_indicator":0.8,"bike_indictor":0.8`), 1)
	if _, err := DecodeTrace(bytes.NewReader(payload)); err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("DecodeTrace error = %v, want unknown field", err)
	}
}

func TestDecodeTraceRejectsStaleConfig(t *testing.T) {
	header := validHeader("stale-config")
	header.ConfigSHA256 = strings.Repeat("b", 64)
	trace := decodeForTest(t, encodedTrace(t, header, observation(0, 0.8, 0)))
	if _, err := Replay(trace, "reset"); err == nil || !strings.Contains(err.Error(), "does not match production") {
		t.Fatalf("Replay error = %v, want config mismatch", err)
	}
}

func TestReplayRejectsPublicIgnore(t *testing.T) {
	trace := decodeForTest(t, encodedTrace(t, validHeader("public-mode"), observation(0, 0.8, 0)))
	if _, err := Replay(trace, "ignore"); err == nil || !strings.Contains(err.Error(), "want reset or checkpoint") {
		t.Fatalf("Replay ignore error = %v, want public-mode rejection", err)
	}
}

func TestReplayIsByteDeterministicWithoutFaults(t *testing.T) {
	payload := encodedTrace(t, validHeader("deterministic"),
		observation(0, 0.8, 0), observation(50_000_000, 0.8, 0))
	trace := decodeForTest(t, payload)
	first, err := Replay(trace, "reset")
	if err != nil {
		t.Fatal(err)
	}
	second, err := Replay(trace, "reset")
	if err != nil {
		t.Fatal(err)
	}
	left, _ := json.Marshal(first)
	right, _ := json.Marshal(second)
	if !bytes.Equal(left, right) {
		t.Fatal("identical trace produced different normalized results")
	}
	if !first.Comparison.CorrectnessGatePass {
		t.Fatalf("no-fault replay should pass: %+v", first.Comparison)
	}
}

func TestRestartOracleExposesTimeAwareEMALoss(t *testing.T) {
	payload := encodedTrace(t, validHeader("restart-time-aware-ema"),
		observation(0, 0.8, 1),
		observation(1_000_000_000, 0.8, 0),
		Marker{Schema: TraceSchema, Type: "marker", AtNS: 2_000_000_000, Name: "mid-person-decay", Action: "crash_restart"},
		observation(4_000_000_000, 0.8, 0),
	)
	result, err := Replay(decodeForTest(t, payload), "reset")
	if err != nil {
		t.Fatal(err)
	}
	if result.Comparison.CorrectnessGatePass || result.Comparison.TerminalEqual {
		t.Fatalf("current reset-only restart unexpectedly matched uninterrupted state: %+v", result.Comparison)
	}
	if got := result.Baseline.Terminal.PersonEMA; got < 0.44 || got > 0.46 {
		t.Fatalf("uninterrupted person EMA = %v, want approximately exp(-4/5)", got)
	}
	if got := result.Faulted.Terminal.PersonEMA; got != 0 {
		t.Fatalf("reset person EMA = %v, want 0", got)
	}
	if len(result.Faulted.Restarts) != 1 {
		t.Fatalf("restart points = %d, want 1", len(result.Faulted.Restarts))
	}
}

func TestRestartOracleExposesActiveInteractionLoss(t *testing.T) {
	bikeCovered := &interaction.Object{Class: "covered_motorcycle", Confidence: .9, Box: interaction.Rect{X: 100, Y: 100, W: 200, H: 150}}
	bikeUncovered := &interaction.Object{Class: "uncovered_motorcycle", Confidence: .9, Box: interaction.Rect{X: 110, Y: 100, W: 200, H: 150}}
	person := &interaction.Object{Class: "person", Confidence: .9, Box: interaction.Rect{X: 90, Y: 100, W: 60, H: 170}}
	withObjects := func(atNS int64, bike *interaction.Object, person *interaction.Object) Observation {
		value := observation(atNS, .8, 0)
		value.Bike, value.Person = bike, person
		if person != nil {
			value.PersonIndicator = 1
			value.PostureHW = person.Box.H / person.Box.W
		}
		return value
	}
	payload := encodedTrace(t, validHeader("restart-active-interaction"),
		withObjects(0, bikeCovered, nil),
		withObjects(1_000_000_000, bikeCovered, nil),
		withObjects(2_000_000_000, bikeCovered, person),
		Marker{Schema: TraceSchema, Type: "marker", AtNS: 2_500_000_000, Name: "active-candidate", Action: "crash_restart"},
		withObjects(3_000_000_000, bikeCovered, person),
		withObjects(4_000_000_000, bikeUncovered, person),
		withObjects(4_500_000_000, bikeUncovered, person),
	)
	result, err := Replay(decodeForTest(t, payload), "reset")
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Baseline.Interactions) != 1 || len(result.Faulted.Interactions) != 0 {
		t.Fatalf("interaction decisions uninterrupted/faulted = %d/%d, want 1/0", len(result.Baseline.Interactions), len(result.Faulted.Interactions))
	}
	if result.Comparison.InteractionsEqual || result.Comparison.CorrectnessGatePass {
		t.Fatalf("active interaction loss was not exposed: %+v", result.Comparison)
	}
}

func TestGlobalChangeFreezesSharedTwoSecondCooldown(t *testing.T) {
	flash := observation(1_000_000_000, 0, 0)
	*flash.Gates.GlobalChange = true
	payload := encodedTrace(t, validHeader("global-change-cooldown"),
		observation(0, .8, 0), flash,
		observation(2_000_000_000, 0, 1),
		observation(3_000_000_000, .8, 0),
	)
	result, err := Replay(decodeForTest(t, payload), "reset")
	if err != nil {
		t.Fatal(err)
	}
	coverage := result.Baseline.Coverage
	if coverage.Processed != 2 || coverage.GlobalChange != 1 || coverage.GlobalChangeCooldown != 1 {
		t.Fatalf("coverage = %+v, want processed=2 flash=1 cooldown=1", coverage)
	}
}

func TestCommittedRestartFixturesExposeKnownResetGaps(t *testing.T) {
	cases := []struct {
		path              string
		baselineDecisions int
		faultedDecisions  int
		baselineAlerts    int
		faultedAlerts     int
	}{
		{"testdata/restart-time-aware-ema.jsonl", 0, 0, 0, 0},
		{"testdata/restart-active-interaction.jsonl", 1, 0, 0, 0},
		{"testdata/restart-person-alert-dwell.jsonl", 0, 0, 1, 0},
		{"testdata/restart-global-change-cooldown.jsonl", 0, 0, 0, 0},
	}
	for _, testCase := range cases {
		t.Run(testCase.path, func(t *testing.T) {
			file, err := os.Open(testCase.path)
			if err != nil {
				t.Fatal(err)
			}
			defer file.Close()
			trace, err := DecodeTrace(file)
			if err != nil {
				t.Fatal(err)
			}
			result, err := Replay(trace, "reset")
			if err != nil {
				t.Fatal(err)
			}
			if result.Comparison.CorrectnessGatePass {
				t.Fatal("current reset-only strategy unexpectedly passed a restart oracle")
			}
			if len(result.Baseline.Interactions) != testCase.baselineDecisions || len(result.Faulted.Interactions) != testCase.faultedDecisions {
				t.Fatalf("interaction decisions = %d/%d, want %d/%d", len(result.Baseline.Interactions), len(result.Faulted.Interactions), testCase.baselineDecisions, testCase.faultedDecisions)
			}
			countAlerts := func(events []Event) int {
				count := 0
				for _, event := range events {
					if event.Stream == "person_alert" {
						count++
					}
				}
				return count
			}
			if gotBaseline, gotFaulted := countAlerts(result.Baseline.Events), countAlerts(result.Faulted.Events); gotBaseline != testCase.baselineAlerts || gotFaulted != testCase.faultedAlerts {
				t.Fatalf("person alerts = %d/%d, want %d/%d", gotBaseline, gotFaulted, testCase.baselineAlerts, testCase.faultedAlerts)
			}
		})
	}
}

func TestRestartDuringGlobalChangeCooldownIsObservable(t *testing.T) {
	file, err := os.Open("testdata/restart-global-change-cooldown.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	trace, err := DecodeTrace(file)
	if err != nil {
		t.Fatal(err)
	}
	result, err := Replay(trace, "reset")
	if err != nil {
		t.Fatal(err)
	}
	if result.Baseline.Terminal.FreezeUntilNS != 3_000_000_000 || result.Faulted.Terminal.FreezeUntilNS != 0 {
		t.Fatalf("freeze deadlines = %d/%d, want 3000000000/0", result.Baseline.Terminal.FreezeUntilNS, result.Faulted.Terminal.FreezeUntilNS)
	}
	if result.Comparison.InputHandlingEqual || result.Comparison.CorrectnessGatePass {
		t.Fatalf("lost cooldown was not exposed: %+v", result.Comparison)
	}
}

func TestDroppedFrameMarkerDropsNextFaultedObservation(t *testing.T) {
	payload := encodedTrace(t, validHeader("dropped-critical-frame"),
		Marker{Schema: TraceSchema, Type: "marker", AtNS: 0, Name: "drop-bike-arrival", Action: "dropped_frame"},
		observation(0, .8, 0),
		observation(50_000_000, 0, 0),
	)
	result, err := Replay(decodeForTest(t, payload), "reset")
	if err != nil {
		t.Fatal(err)
	}
	if result.Baseline.Coverage.DroppedObservations != 0 || result.Faulted.Coverage.DroppedObservations != 1 {
		t.Fatalf("dropped observations = %d/%d, want 0/1", result.Baseline.Coverage.DroppedObservations, result.Faulted.Coverage.DroppedObservations)
	}
	if result.Comparison.EventsEqual || result.Comparison.InputHandlingEqual || result.Comparison.CorrectnessGatePass {
		t.Fatalf("dropped critical frame was not exposed: %+v", result.Comparison)
	}
}

func TestDroppedFrameMarkerRequiresFollowingObservation(t *testing.T) {
	payload := encodedTrace(t, validHeader("dangling-dropped-frame"),
		observation(0, 0, 0),
		Marker{Schema: TraceSchema, Type: "marker", AtNS: 1, Name: "dangling", Action: "dropped_frame"},
	)
	if _, err := Replay(decodeForTest(t, payload), "reset"); err == nil || !strings.Contains(err.Error(), "no following observation") {
		t.Fatalf("Replay error = %v, want dangling dropped-frame rejection", err)
	}
}

func TestRestartMatrixCoversBikePresentAbsentGone(t *testing.T) {
	records := []any{observation(0, .8, 0)}
	for index := int64(1); index <= 55; index++ {
		records = append(records, observation(index*50_000_000, 0, 0))
	}
	records = append(records,
		Marker{Schema: TraceSchema, Type: "marker", AtNS: 32_750_000_000, Name: "mid-bike-absence", Action: "crash_restart"},
		observation(62_750_000_000, 0, 0),
	)
	result, err := Replay(decodeForTest(t, encodedTrace(t, validHeader("bike-present-absent-gone"), records...)), "reset")
	if err != nil {
		t.Fatal(err)
	}
	kinds := func(events []Event) []string {
		var values []string
		for _, event := range events {
			if event.Stream == "bike" {
				values = append(values, event.Kind)
			}
		}
		return values
	}
	if got := kinds(result.Baseline.Events); !reflect.DeepEqual(got, []string{"PRESENT", "ABSENT", "GONE"}) {
		t.Fatalf("baseline bike transitions = %v, want PRESENT/ABSENT/GONE", got)
	}
	if got := kinds(result.Faulted.Events); reflect.DeepEqual(got, []string{"PRESENT", "ABSENT", "GONE"}) {
		t.Fatalf("reset-only fault unexpectedly preserved bike dwell: %v", got)
	}
	if result.Comparison.CorrectnessGatePass {
		t.Fatal("reset-only bike dwell unexpectedly passed")
	}
	checkpointRecords := []any{observation(0, .8, 0)}
	for index := int64(1); index <= 800; index++ {
		atNS := index * 50_000_000
		if atNS == 15_000_000_000 {
			checkpointRecords = append(checkpointRecords, Marker{
				Schema: TraceSchema, Type: "marker", AtNS: atNS,
				Name: "mid-bike-absence-dwell", Action: "crash_restart",
			})
		}
		checkpointRecords = append(checkpointRecords, observation(atNS, 0, 0))
	}
	checkpointResult, err := Replay(decodeForTest(t, encodedTrace(t, validHeader("bike-present-absent-gone-checkpoint"), checkpointRecords...)), "checkpoint")
	if err != nil {
		t.Fatal(err)
	}
	if !checkpointResult.Comparison.CorrectnessGatePass {
		t.Fatalf("checkpoint bike transition replay diverged: %+v", checkpointResult.Comparison)
	}
}

func TestRestartMatrixCoversFeedAndSceneRecovery(t *testing.T) {
	for _, testCase := range []struct {
		name       string
		faultGate  func(*Observation)
		faultField func(Coverage) int
	}{
		{
			name:       "feed-recovery",
			faultGate:  func(value *Observation) { *value.Gates.FeedAvailable = false },
			faultField: func(value Coverage) int { return value.FeedUnavailable },
		},
		{
			name:       "scene-rebaseline",
			faultGate:  func(value *Observation) { *value.Gates.SceneValid = false },
			faultField: func(value Coverage) int { return value.SceneInvalid },
		},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			fault := quietBikeObservation(100_000_000, "covered_motorcycle")
			testCase.faultGate(&fault)
			payload := encodedTrace(t, validHeader(testCase.name),
				quietBikeObservation(0, "covered_motorcycle"), fault,
				Marker{Schema: TraceSchema, Type: "marker", AtNS: 150_000_000, Name: "restart-during-" + testCase.name, Action: "crash_restart"},
				quietBikeObservation(200_000_000, "covered_motorcycle"), quietBikeObservation(250_000_000, "covered_motorcycle"),
			)
			result, err := Replay(decodeForTest(t, payload), "reset")
			if err != nil {
				t.Fatal(err)
			}
			if testCase.faultField(result.Baseline.Coverage) != 1 || testCase.faultField(result.Faulted.Coverage) != 1 {
				t.Fatalf("gate coverage baseline/faulted = %d/%d, want 1/1", testCase.faultField(result.Baseline.Coverage), testCase.faultField(result.Faulted.Coverage))
			}
			if result.Baseline.Terminal.RecoveryPhase != "known" || result.Faulted.Terminal.RecoveryPhase != "known" {
				t.Fatalf("terminal recovery phases = %q/%q, want known/known", result.Baseline.Terminal.RecoveryPhase, result.Faulted.Terminal.RecoveryPhase)
			}
			if result.Comparison.CorrectnessGatePass || result.Comparison.EventsEqual {
				t.Fatalf("reset-only restart during explicit rebaseline was not exposed: %+v", result.Comparison)
			}
		})
	}
}

func TestCheckpointRestartDuringFeedAndSceneBreakFailsClosed(t *testing.T) {
	for _, testCase := range []struct {
		name      string
		faultGate func(*Observation)
	}{
		{name: "feed", faultGate: func(value *Observation) { *value.Gates.FeedAvailable = false }},
		{name: "scene", faultGate: func(value *Observation) { *value.Gates.SceneValid = false }},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			fault := quietBikeObservation(1_000_000_000, "covered_motorcycle")
			testCase.faultGate(&fault)
			payload := encodedTrace(t, validHeader("checkpoint-"+testCase.name+"-break"),
				quietBikeObservation(0, "covered_motorcycle"),
				quietBikeObservation(500_000_000, "covered_motorcycle"),
				fault,
				Marker{Schema: TraceSchema, Type: "marker", AtNS: 1_250_000_000, Name: "restart-during-" + testCase.name, Action: "crash_restart"},
				quietBikeObservation(1_500_000_000, "covered_motorcycle"),
				quietBikeObservation(2_000_000_000, "covered_motorcycle"),
			)
			result, err := Replay(decodeForTest(t, payload), "checkpoint")
			if err != nil {
				t.Fatal(err)
			}
			if len(result.Faulted.Restarts) != 1 || result.Faulted.Restarts[0].After.RecoveryPhase != "unknown" || result.Faulted.Restarts[0].After.BikeState != "ABSENT" {
				t.Fatalf("restart did not fail closed: %+v", result.Faulted.Restarts)
			}
			for _, event := range result.Faulted.Events {
				if event.Stream == "bike" && event.Kind == "GONE" {
					t.Fatalf("%s break invented a bike departure: %+v", testCase.name, event)
				}
			}
			if result.Faulted.Terminal.RecoveryPhase != "known" {
				t.Fatalf("terminal recovery=%q, want known", result.Faulted.Terminal.RecoveryPhase)
			}
		})
	}
}

func TestCheckpointAdmissionFreshnessUsesCurrentFrameBoundary(t *testing.T) {
	for _, testCase := range []struct {
		name         string
		frameAtNS    int64
		wantExpired  int
		wantGatePass bool
	}{
		{name: "exact-max-age", frameAtNS: 15_000_000_000, wantGatePass: true},
		{name: "waited-past-max-age", frameAtNS: 24_000_000_000, wantExpired: 1, wantGatePass: false},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			payload := encodedTrace(t, validHeader("checkpoint-admission-"+testCase.name),
				quietBikeObservation(0, "covered_motorcycle"),
				Marker{Schema: TraceSchema, Type: "marker", AtNS: 14_000_000_000, Name: "restart-before-admission", Action: "crash_restart"},
				quietBikeObservation(testCase.frameAtNS, "covered_motorcycle"),
			)
			result, err := Replay(decodeForTest(t, payload), "checkpoint")
			if err != nil {
				t.Fatal(err)
			}
			if got := result.Faulted.Coverage.AdmissionExpired; got != testCase.wantExpired {
				t.Fatalf("admission expired=%d, want %d", got, testCase.wantExpired)
			}
			if result.Comparison.CorrectnessGatePass != testCase.wantGatePass {
				t.Fatalf("gate pass=%v, want %v: %+v", result.Comparison.CorrectnessGatePass, testCase.wantGatePass, result.Comparison)
			}
			for _, event := range result.Faulted.Events {
				if event.Stream == "bike" && event.Kind == "GONE" {
					t.Fatalf("freshness rejection invented bike departure: %+v", event)
				}
			}
		})
	}
}

func TestOverduePersonAlertFixtureUsesAdmissionTimeAndIdentity(t *testing.T) {
	file, err := os.Open("testdata/overdue-person-alert-admission.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	trace, err := DecodeTrace(file)
	if err != nil {
		t.Fatal(err)
	}
	result, err := Replay(trace, "checkpoint")
	if err != nil {
		t.Fatal(err)
	}
	alerts := func(events []Event) []Event {
		var result []Event
		for _, event := range events {
			if event.Stream == "person_alert" {
				result = append(result, event)
			}
		}
		return result
	}
	baseline, faulted := alerts(result.Baseline.Events), alerts(result.Faulted.Events)
	if len(baseline) != 1 || len(faulted) != 1 {
		t.Fatalf("person alerts baseline/faulted=%v/%v", baseline, faulted)
	}
	if baseline[0].AtNS != 15_000_000_000 || faulted[0].AtNS != 16_000_000_000 {
		t.Fatalf("person alert times baseline/faulted=%d/%d, want due/admission", baseline[0].AtNS, faulted[0].AtNS)
	}
	wantFaultedID := restartstate.PersonAlertEventID(presence.PersonStreamID.Key(), replayEpoch.Add(16*time.Second))
	if faulted[0].EventID != wantFaultedID {
		t.Fatalf("faulted event id=%q, want %q", faulted[0].EventID, wantFaultedID)
	}
	if len(result.Comparison.TimingDrift) != 1 || result.Comparison.TimingDrift[0].DriftNS != time.Second.Nanoseconds() {
		t.Fatalf("timing drift=%+v, want one +1s admission delay", result.Comparison.TimingDrift)
	}
	if result.Comparison.CorrectnessGatePass {
		t.Fatal("non-gating physical admission delay was hidden")
	}
}

func TestRestartMatrixReportsUnknownBaseliningKnown(t *testing.T) {
	payload := encodedTrace(t, validHeader("restore-readiness"),
		quietBikeObservation(0, "covered_motorcycle"), quietBikeObservation(50_000_000, "covered_motorcycle"),
		Marker{Schema: TraceSchema, Type: "marker", AtNS: 75_000_000, Name: "known-state-restart", Action: "crash_restart"},
		quietBikeObservation(100_000_000, "covered_motorcycle"), quietBikeObservation(150_000_000, "covered_motorcycle"),
	)
	result, err := Replay(decodeForTest(t, payload), "reset")
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Faulted.Restarts) != 1 || result.Faulted.Restarts[0].Before.RecoveryPhase != "known" || result.Faulted.Restarts[0].After.RecoveryPhase != "unknown" {
		t.Fatalf("restart projection = %+v, want known -> unknown", result.Faulted.Restarts)
	}
	want := []RecoveryTransition{
		{AtNS: 0, From: "unknown", To: "baselining", Reason: "interaction_baseline_status"},
		{AtNS: 50_000_000, From: "baselining", To: "known", Reason: "interaction_baseline_status"},
		{AtNS: 75_000_000, From: "known", To: "unknown", Reason: "crash_restart"},
		{AtNS: 100_000_000, From: "unknown", To: "baselining", Reason: "interaction_baseline_status"},
		{AtNS: 150_000_000, From: "baselining", To: "known", Reason: "interaction_baseline_status"},
	}
	if !reflect.DeepEqual(result.Faulted.Recovery, want) {
		t.Fatalf("faulted recovery transitions = %+v, want %+v", result.Faulted.Recovery, want)
	}
}

func TestRecoveryReadinessMirrorsProductionBaselineRules(t *testing.T) {
	t.Run("nil bike remains unknown", func(t *testing.T) {
		payload := encodedTrace(t, validHeader("nil-bike-readiness"),
			observation(0, 0, 0), observation(50_000_000, 0, 0),
		)
		result, err := Replay(decodeForTest(t, payload), "reset")
		if err != nil {
			t.Fatal(err)
		}
		if result.Baseline.Terminal.RecoveryPhase != "unknown" || len(result.Baseline.Recovery) != 0 {
			t.Fatalf("nil-bike readiness = %q transitions=%+v, want unknown", result.Baseline.Terminal.RecoveryPhase, result.Baseline.Recovery)
		}
	})

	t.Run("near person cannot seed baseline", func(t *testing.T) {
		first := quietBikeObservation(0, "covered_motorcycle")
		first.Person = &interaction.Object{Class: "person", Confidence: .9, Box: interaction.Rect{X: 90, Y: 100, W: 60, H: 170}}
		first.PersonIndicator = 1
		second := first
		second.AtNS = 50_000_000
		payload := encodedTrace(t, validHeader("near-person-readiness"), first, second)
		result, err := Replay(decodeForTest(t, payload), "reset")
		if err != nil {
			t.Fatal(err)
		}
		if result.Baseline.Terminal.RecoveryPhase != "unknown" || len(result.Baseline.Recovery) != 0 {
			t.Fatalf("near-person readiness = %q transitions=%+v, want unknown", result.Baseline.Terminal.RecoveryPhase, result.Baseline.Recovery)
		}
	})

	t.Run("class change restarts baseline", func(t *testing.T) {
		payload := encodedTrace(t, validHeader("class-change-readiness"),
			quietBikeObservation(0, "covered_motorcycle"),
			quietBikeObservation(50_000_000, "covered_motorcycle"),
			quietBikeObservation(100_000_000, "uncovered_motorcycle"),
			quietBikeObservation(150_000_000, "uncovered_motorcycle"),
		)
		result, err := Replay(decodeForTest(t, payload), "reset")
		if err != nil {
			t.Fatal(err)
		}
		wantPhases := []string{"baselining", "known", "baselining", "known"}
		var gotPhases []string
		for _, transition := range result.Baseline.Recovery {
			gotPhases = append(gotPhases, transition.To)
		}
		if !reflect.DeepEqual(gotPhases, wantPhases) {
			t.Fatalf("class-change phases = %v, want %v", gotPhases, wantPhases)
		}
	})
}

func TestRestartMatrixCoversStaleAndCorruptCheckpoints(t *testing.T) {
	for _, action := range []string{"stale_checkpoint", "corrupt_checkpoint"} {
		t.Run(action, func(t *testing.T) {
			payload := encodedTrace(t, validHeader(action),
				observation(0, .8, 0), observation(50_000_000, .8, 0),
				Marker{Schema: TraceSchema, Type: "marker", AtNS: 75_000_000, Name: action, Action: action},
				observation(100_000_000, .8, 0),
			)
			result, err := Replay(decodeForTest(t, payload), "reset")
			if err != nil {
				t.Fatal(err)
			}
			if len(result.Faulted.Restarts) != 1 || result.Faulted.Restarts[0].Fault != action {
				t.Fatalf("restart faults = %+v, want %q", result.Faulted.Restarts, action)
			}
			if result.Comparison.CorrectnessGatePass || result.Comparison.EventsEqual {
				t.Fatalf("unsafe %s fallback was not exposed: %+v", action, result.Comparison)
			}
		})
	}
}

func TestCheckpointMarkerAloneDoesNotChangeReplay(t *testing.T) {
	payload := encodedTrace(t, validHeader("checkpoint-only"),
		observation(0, .8, 0),
		Marker{Schema: TraceSchema, Type: "marker", AtNS: 25_000_000, Name: "durable-cut", Action: "checkpoint"},
		observation(50_000_000, .8, 0),
	)
	result, err := Replay(decodeForTest(t, payload), "reset")
	if err != nil {
		t.Fatal(err)
	}
	if !result.Comparison.CorrectnessGatePass || result.Faulted.Coverage.Markers != 1 || result.Faulted.Coverage.RestartFaults != 0 {
		t.Fatalf("checkpoint-only replay = %+v coverage=%+v, want equivalent non-fault", result.Comparison, result.Faulted.Coverage)
	}
}
