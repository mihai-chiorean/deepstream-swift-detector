package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/presence"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/restartcheckpoint"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/restartstate"
)

var snapshotReaderFixtureSavedAt = time.Date(2026, 9, 1, 20, 0, 2, 0, time.UTC)

func loadPublishedV011MachineSnapshot(t *testing.T, object string, version int) dwellfsm.MachineSnapshot {
	t.Helper()
	fixturePath := filepath.Join("testdata", "restartstate", fmt.Sprintf("machine-%s-v%d.json", object, version))
	payload, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Fatal(err)
	}
	var snapshot dwellfsm.MachineSnapshot
	if err := json.Unmarshal(payload, &snapshot); err != nil {
		t.Fatalf("decode %s: %v", fixturePath, err)
	}
	return snapshot
}

func nestedSnapshotFixture(t *testing.T, bikeVersion, personVersion int) restartstate.Snapshot {
	t.Helper()
	return restartstate.Snapshot{
		Bike:   loadPublishedV011MachineSnapshot(t, "bike", bikeVersion),
		Person: loadPublishedV011MachineSnapshot(t, "person", personVersion),
	}
}

func TestRestartStateAcceptsNestedV1AndV2Independently(t *testing.T) {
	for _, tc := range []struct {
		name         string
		bike, person int
	}{
		{name: "v1-v1", bike: 1, person: 1},
		{name: "v1-v2", bike: 1, person: 2},
		{name: "v2-v1", bike: 2, person: 1},
		{name: "v2-v2", bike: 2, person: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			state := nestedSnapshotFixture(t, tc.bike, tc.person)
			if err := state.Validate(snapshotReaderFixtureSavedAt); err != nil {
				t.Fatalf("validate nested %s: %v", tc.name, err)
			}
		})
	}
}

func TestStateCheckpointRestoresFrozenNestedV1AndV2WithoutStartupEvents(t *testing.T) {
	zoneSHA := strings.Repeat("a", 64)
	for _, tc := range []struct {
		name         string
		bike, person int
	}{
		{name: "v1-v1", bike: 1, person: 1},
		{name: "v1-v2", bike: 1, person: 2},
		{name: "v2-v1", bike: 2, person: 1},
		{name: "v2-v2", bike: 2, person: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
			h := newCheckpointHarness(t, path, zoneSHA, func() time.Time { return snapshotReaderFixtureSavedAt })
			state := nestedSnapshotFixture(t, tc.bike, tc.person)
			state.ZoneSpec = ackForZones(h.zones.Load())
			payload, err := restartcheckpoint.Encode(snapshotReaderFixtureSavedAt, h.manager.binding(h.zones.Load()), state)
			if err != nil {
				t.Fatal(err)
			}
			var outer struct {
				Schema  string `json:"schema"`
				Version int    `json:"version"`
			}
			if err := json.Unmarshal(payload, &outer); err != nil {
				t.Fatal(err)
			}
			if restartcheckpoint.Version != 1 {
				t.Fatalf("outer checkpoint package version=%d, want unchanged v1", restartcheckpoint.Version)
			}
			if outer.Schema != restartcheckpoint.Schema || outer.Version != restartcheckpoint.Version {
				t.Fatalf("outer checkpoint=%+v, want unchanged v1 envelope", outer)
			}
			if err := restartcheckpoint.SaveAtomic(path, payload); err != nil {
				t.Fatal(err)
			}

			events, cancel := h.hub.Subscribe()
			defer cancel()
			if err := h.manager.restore(snapshotReaderFixtureSavedAt.Add(time.Second)); err != nil {
				t.Fatalf("restore nested %s: %v", tc.name, err)
			}
			select {
			case event := <-events:
				t.Fatalf("restore emitted startup event: %+v", event)
			default:
			}
			bikeAfter, err := h.bike.Snapshot(snapshotReaderFixtureSavedAt.Add(time.Second))
			if err != nil {
				t.Fatal(err)
			}
			personAfter, err := h.person.Snapshot(snapshotReaderFixtureSavedAt.Add(time.Second))
			if err != nil {
				t.Fatal(err)
			}
			if bikeAfter.Stream.Version != tc.bike || personAfter.Stream.Version != tc.person {
				t.Fatalf("restored nested versions=%d/%d, want %d/%d", bikeAfter.Stream.Version, personAfter.Stream.Version, tc.bike, tc.person)
			}
			if h.manager.metrics.checkpointPending.Load() != 1 || h.manager.metrics.checkpointRestoreSuccess.Load() != 0 {
				t.Fatalf("restore metrics pending=%d success=%d, want 1/0 before scene admission", h.manager.metrics.checkpointPending.Load(), h.manager.metrics.checkpointRestoreSuccess.Load())
			}
		})
	}
}

func TestStateCheckpointRejectsUnsupportedAndMalformedNestedSnapshotsBeforeMutation(t *testing.T) {
	zoneSHA := strings.Repeat("a", 64)
	for _, tc := range []struct {
		name   string
		mutate func(*restartstate.Snapshot)
	}{
		{name: "bike-v0", mutate: func(state *restartstate.Snapshot) { state.Bike.Stream.Version = 0 }},
		{name: "person-v0", mutate: func(state *restartstate.Snapshot) { state.Person.Stream.Version = 0 }},
		{name: "bike-future", mutate: func(state *restartstate.Snapshot) { state.Bike.Stream.Version = 3 }},
		{name: "person-future", mutate: func(state *restartstate.Snapshot) { state.Person.Stream.Version = 3 }},
		{name: "v1-with-v2-fields", mutate: func(state *restartstate.Snapshot) {
			state.Person = loadPublishedV011MachineSnapshot(t, "person", 2)
			state.Person.Stream.Version = 1
		}},
		{name: "malformed-v2", mutate: func(state *restartstate.Snapshot) {
			state.Person = loadPublishedV011MachineSnapshot(t, "person", 2)
			state.Person.Stream.UnknownCount = 0
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
			h := newCheckpointHarness(t, path, zoneSHA, func() time.Time { return snapshotReaderFixtureSavedAt })
			state := nestedSnapshotFixture(t, 1, 1)
			// A valid first nested snapshot would visibly mutate a partially
			// restoring reader before a later person-snapshot rejection.
			state.Bike.Stream.State = dwellfsm.StatePresent
			state.Bike.Stream.EMAValue = 1
			state.Bike.Stream.Sequence = 7
			state.Bike.Sequence = 7
			state.ZoneSpec = ackForZones(h.zones.Load())
			tc.mutate(&state)
			payload, err := restartcheckpoint.Encode(snapshotReaderFixtureSavedAt, h.manager.binding(h.zones.Load()), state)
			if err != nil {
				t.Fatal(err)
			}
			if err := restartcheckpoint.SaveAtomic(path, payload); err != nil {
				t.Fatal(err)
			}

			events, cancel := h.hub.Subscribe()
			defer cancel()
			if err := h.manager.restore(snapshotReaderFixtureSavedAt.Add(time.Second)); err == nil {
				t.Fatal("invalid nested snapshot restored successfully")
			}
			if h.bike.State() != dwellfsm.StateAbsent || h.person.State() != dwellfsm.StateAbsent {
				t.Fatalf("failed restore partially mutated states bike=%v person=%v", h.bike.State(), h.person.State())
			}
			bikeAfter, err := h.bike.Snapshot(snapshotReaderFixtureSavedAt.Add(time.Second))
			if err != nil {
				t.Fatal(err)
			}
			if bikeAfter.Sequence != 0 || bikeAfter.Stream.Sequence != 0 || bikeAfter.Stream.Version != 1 {
				t.Fatalf("failed restore partially mutated bike snapshot: %+v", bikeAfter)
			}
			if h.scene.restoreAdmission.Pending() || h.manager.metrics.checkpointPending.Load() != 0 || h.manager.metrics.checkpointRestoreSuccess.Load() != 0 {
				t.Fatalf("failed restore exposed recovery lifecycle pending=%v pending_metric=%d success=%d", h.scene.restoreAdmission.Pending(), h.manager.metrics.checkpointPending.Load(), h.manager.metrics.checkpointRestoreSuccess.Load())
			}
			select {
			case event := <-events:
				t.Fatalf("failed restore emitted startup event: %+v", event)
			default:
			}
		})
	}
}

func TestKnownOnlyCheckpointWriterRemainsNestedV1(t *testing.T) {
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	zoneSHA := strings.Repeat("a", 64)
	h := newCheckpointHarness(t, path, zoneSHA, func() time.Time { return snapshotReaderFixtureSavedAt })
	primeCheckpointHarness(t, h, snapshotReaderFixtureSavedAt.Add(-2*time.Second))
	if err := h.manager.saveNow(snapshotReaderFixtureSavedAt); err != nil {
		t.Fatal(err)
	}
	var state restartstate.Snapshot
	if _, err := restartcheckpoint.Load(path, h.manager.binding(h.zones.Load()), snapshotReaderFixtureSavedAt, restartcheckpoint.DefaultMaxAge, &state); err != nil {
		t.Fatal(err)
	}
	if state.Bike.Stream.Version != 1 || state.Person.Stream.Version != 1 {
		t.Fatalf("known-only writer emitted nested versions %d/%d, want 1/1", state.Bike.Stream.Version, state.Person.Stream.Version)
	}
	if h.bike.Status().UnknownCount != 0 || h.person.Status().UnknownCount != 0 {
		t.Fatalf("known-only production machines recorded UNKNOWN: bike=%+v person=%+v", h.bike.Status(), h.person.Status())
	}
}

func TestDwellFSMV011KnownObservationMatchesUpdate(t *testing.T) {
	base := time.Date(2026, 9, 1, 19, 0, 0, 0, time.UTC)
	var updateEvents, observeEvents []dwellfsm.Event
	newMachine := func(sink dwellfsm.MachineSink) *dwellfsm.Machine {
		machine, err := dwellfsm.New(presence.BikeConfig(), sink, func() time.Time { return base }, dwellfsm.WithStreamID(bikeStreamID))
		if err != nil {
			t.Fatal(err)
		}
		return machine
	}
	updated := newMachine(dwellfsm.MachineSinkFunc(func(event dwellfsm.Event) { updateEvents = append(updateEvents, event) }))
	observed := newMachine(dwellfsm.MachineSinkFunc(func(event dwellfsm.Event) { observeEvents = append(observeEvents, event) }))
	for i, indicator := range []float64{0, 1, 1, 1, 0.3, 0, 0, 0} {
		at := base.Add(time.Duration(i) * time.Second)
		updated.Update(indicator, at)
		observed.Observe(dwellfsm.Observation{At: at, Indicator: indicator, Validity: dwellfsm.ObservationKnown})
	}
	updateSnapshot, err := updated.Snapshot(base.Add(10 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	observeSnapshot, err := observed.Snapshot(base.Add(10 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	updateJSON, err := json.Marshal(updateSnapshot)
	if err != nil {
		t.Fatal(err)
	}
	observeJSON, err := json.Marshal(observeSnapshot)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(updateJSON, observeJSON) || !reflect.DeepEqual(updateEvents, observeEvents) {
		t.Fatalf("Known observation diverged from Update\nupdate=%s events=%+v\nobserve=%s events=%+v", updateJSON, updateEvents, observeJSON, observeEvents)
	}
	if len(updateEvents) != 2 || updateEvents[0].Kind != dwellfsm.EventPresent || updateEvents[1].Kind != dwellfsm.EventAbsent {
		t.Fatalf("equivalence trace events=%+v, want PRESENT then ABSENT", updateEvents)
	}
	if updateSnapshot.Stream.Version != 1 || observeSnapshot.Stream.Version != 1 || observed.Status().UnknownCount != 0 {
		t.Fatalf("known-only snapshots/status update=%+v observe=%+v status=%+v", updateSnapshot, observeSnapshot, observed.Status())
	}
}

func TestProductionUnknownSubmissionIsConfinedToGatedRuntime(t *testing.T) {
	const dwellfsmImport = "github.com/mihai-chiorean/dwellfsm"
	fileSet := token.NewFileSet()
	allowedPath := "observation_shadow.go"
	allowedSelectors := map[string]int{}
	err := filepath.WalkDir(".", func(path string, entry os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if entry.IsDir() {
			if path != "." && (entry.Name() == "vendor" || entry.Name() == "testdata" || strings.HasPrefix(entry.Name(), ".")) {
				return filepath.SkipDir
			}
			// This deterministic scorer may construct candidate UNKNOWN
			// observations because it has no network, persistence, or production
			// machine entry point. Keep the exemption exact so the production
			// source guard remains load-bearing.
			if path == filepath.Join("cmd", "observation-replay") {
				return filepath.SkipDir
			}
			return nil
		}
		if filepath.Ext(path) != ".go" || strings.HasSuffix(path, "_test.go") {
			return nil
		}
		file, err := parser.ParseFile(fileSet, path, nil, parser.ImportsOnly)
		if err != nil {
			return err
		}
		aliases := map[string]struct{}{}
		for _, imported := range file.Imports {
			if strings.Trim(imported.Path.Value, "\"") != dwellfsmImport {
				continue
			}
			alias := "dwellfsm"
			if imported.Name != nil {
				alias = imported.Name.Name
			}
			if alias == "." {
				return fmt.Errorf("%s: dot-import of dwellfsm bypasses the UNKNOWN source guard", path)
			}
			if alias != "_" {
				aliases[alias] = struct{}{}
			}
		}
		if len(aliases) == 0 {
			return nil
		}
		file, err = parser.ParseFile(fileSet, path, nil, 0)
		if err != nil {
			return err
		}
		var guardedErr error
		ast.Inspect(file, func(node ast.Node) bool {
			selector, ok := node.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			identifier, ok := selector.X.(*ast.Ident)
			if !ok {
				return true
			}
			if _, ok := aliases[identifier.Name]; ok && (selector.Sel.Name == "Observation" || selector.Sel.Name == "ObservationUnknown") {
				if path != allowedPath {
					guardedErr = fmt.Errorf("%s: production dwellfsm.%s callsite bypasses the one gated motorcycle observation runtime", path, selector.Sel.Name)
					return false
				}
				allowedSelectors[selector.Sel.Name]++
			}
			return true
		})
		return guardedErr
	})
	if err != nil {
		t.Fatal(err)
	}
	if allowedSelectors["Observation"] != 1 || allowedSelectors["ObservationUnknown"] != 1 {
		t.Fatalf("gated runtime UNKNOWN surface changed: %v", allowedSelectors)
	}
}
