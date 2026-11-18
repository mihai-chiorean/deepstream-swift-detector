package main

import (
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
)

func newTestObservationRuntime(t *testing.T, mode string, diagnostics *observationDiagnostics, metrics *notifierMetrics) (*motorcycleObservationRuntime, *dwellfsm.Machine, *[]dwellfsm.Event) {
	t.Helper()
	events := &[]dwellfsm.Event{}
	runtime, authoritative, err := newMotorcycleObservationRuntime(
		discardLog(), mode, diagnostics, metrics,
		dwellfsm.MachineSinkFunc(func(event dwellfsm.Event) { *events = append(*events, event) }),
		time.Now,
	)
	if err != nil {
		t.Fatal(err)
	}
	return runtime, authoritative, events
}

func TestAdaptLiveObservationFrameMapsExistingTrackerEvidence(t *testing.T) {
	inferenceRan := true
	fr := frame{
		FrameNum: 7, PtsNs: 350_000_000,
		TrackerEvidence: &trackerEvidenceWire{
			BInferDone: &inferenceRan,
			Objects: []trackerEvidenceObjectWire{{
				TrackID: "9007199254740993", ClassID: classCoveredMotorcycle,
				DetectorConfidence: .2, TrackerConfidence: .9, DetectedThisFrame: true,
				TrackerBBox:  trackerEvidenceBBoxWire{X: 10, Y: 20, W: 30, H: 40},
				DetectorBBox: &trackerEvidenceBBoxWire{X: 10, Y: 20, W: 30, H: 40},
			}},
			ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
		},
	}
	adapted := adaptLiveObservationFrame(fr, [][2]float64{{0, 0}, {100, 0}, {100, 100}}, sceneRegistrationTransform{Scale: 1})
	if !adapted.MetadataAvailable || !adapted.ShadowAvailable || adapted.InferenceRan == nil || !*adapted.InferenceRan {
		t.Fatalf("availability not preserved: %+v", adapted)
	}
	if len(adapted.Objects) != 1 || adapted.Objects[0].TrackID != "9007199254740993" || adapted.Objects[0].DetectorBBox == nil {
		t.Fatalf("object identity not preserved: %+v", adapted.Objects)
	}
}

func TestAdaptLiveObservationFrameUnknownAvailabilityFailsClosed(t *testing.T) {
	inferenceRan := true
	fr := frame{FrameNum: 1, PtsNs: 1, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan, ShadowMeta: &trackerShadowMetaWire{Availability: "future"},
	}}
	adapted := adaptLiveObservationFrame(fr, [][2]float64{{0, 0}, {1, 0}, {0, 1}}, sceneRegistrationTransform{Scale: 1})
	if !adapted.MetadataMalformed {
		t.Fatalf("unknown availability must fail closed: %+v", adapted)
	}
}

func TestObservationDiagnosticsEnrichHistoryMetadataWithoutRawEvidence(t *testing.T) {
	diagnostics := &observationDiagnostics{}
	runtime, _, _ := newTestObservationRuntime(t, motorcycleObservationModeShadow, diagnostics, &notifierMetrics{})
	inferenceRan := true
	fr := frame{FrameNum: 1, PtsNs: 50_000_000, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan, ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
	}}
	runtime.Observe(fr, [][2]float64{{0, 0}, {100, 0}, {100, 100}, {0, 100}}, sceneRegistrationTransform{Scale: 1}, 0, time.Unix(1, 0))
	event := enrichObservationMetadata(dwellfsm.Event{}, diagnostics)
	if event.Metadata[observationMetadataValidity] == "" || event.Metadata[observationMetadataReason] == "" {
		t.Fatalf("missing bounded diagnostics: %v", event.Metadata)
	}
	for key := range event.Metadata {
		if strings.Contains(key, "tracker") || strings.Contains(key, "bbox") || strings.Contains(key, "confidence") {
			t.Fatalf("raw evidence leaked into history metadata: %v", event.Metadata)
		}
	}
}

func TestInvalidExplicitObservationModeReturnsStartupError(t *testing.T) {
	if _, _, err := newMotorcycleObservationRuntime(discardLog(), "typo", &observationDiagnostics{}, &notifierMetrics{}, dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {}), time.Now); err == nil {
		t.Fatal("unknown mode must fail closed")
	}
	newTestObservationRuntime(t, motorcycleObservationModeActive, &observationDiagnostics{}, &notifierMetrics{})
}

func TestObservationResetClearsStaleDiagnostics(t *testing.T) {
	diagnostics := &observationDiagnostics{}
	runtime, _, _ := newTestObservationRuntime(t, motorcycleObservationModeShadow, diagnostics, &notifierMetrics{})
	inferenceRan := true
	runtime.Observe(frame{FrameNum: 1, PtsNs: 1, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan, ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
	}}, [][2]float64{{0, 0}, {1, 0}, {0, 1}}, sceneRegistrationTransform{Scale: 1}, 0, time.Unix(1, 0))
	if diagnostics.metadata() == nil {
		t.Fatal("precondition: diagnostic not published")
	}
	runtime.Reset("test", time.Unix(2, 0))
	if metadata := diagnostics.metadata(); metadata != nil {
		t.Fatalf("stale diagnostic survived reset: %v", metadata)
	}
}

func TestObservationMetricsUseFixedReasonLabels(t *testing.T) {
	metrics := &notifierMetrics{}
	runtime, _, _ := newTestObservationRuntime(t, motorcycleObservationModeShadow, &observationDiagnostics{}, metrics)
	inferenceRan := true
	runtime.Observe(frame{FrameNum: 1, PtsNs: 1, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan, ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
	}}, [][2]float64{{0, 0}, {1, 0}, {0, 1}}, sceneRegistrationTransform{Scale: 1}, 0, time.Unix(1, 0))
	recorder := httptest.NewRecorder()
	metricsHandler(metrics, nil, nil, time.Now)(recorder, httptest.NewRequest("GET", "/metrics", nil))
	body := recorder.Body.String()
	if !strings.Contains(body, `sev_notifier_motorcycle_observation_shadow_enabled 1`) ||
		!strings.Contains(body, `reason="unobservable"} 1`) ||
		!strings.Contains(body, `sev_notifier_motorcycle_observation_mode_info{mode="shadow",policy="absence_pause"} 1`) {
		t.Fatalf("classifier metrics missing:\n%s", body)
	}
}

func TestObservationProcessCountersDoNotResetWithMachineState(t *testing.T) {
	metrics := &notifierMetrics{}
	runtime, _, _ := newTestObservationRuntime(t, motorcycleObservationModeShadow, &observationDiagnostics{}, metrics)
	inferenceRan := true
	zone := [][2]float64{{0, 0}, {100, 0}, {100, 100}, {0, 100}}
	runtime.Observe(frame{FrameNum: 1, PtsNs: 1, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan, ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
	}}, zone, sceneRegistrationTransform{Scale: 1}, 0, time.Unix(1, 0))
	box := trackerEvidenceBBoxWire{X: 10, Y: 10, W: 80, H: 80}
	runtime.Observe(frame{FrameNum: 2, PtsNs: 2, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan,
		Objects: []trackerEvidenceObjectWire{{
			TrackID: "7", ClassID: classCoveredMotorcycle, DetectorConfidence: .8,
			TrackerConfidence: .9, DetectedThisFrame: true, TrackerBBox: box, DetectorBBox: &box,
		}},
		ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
	}}, zone, sceneRegistrationTransform{Scale: 1}, 1, time.Unix(2, 0))
	if got := metrics.observationUnknownCount.Load(); got != 1 {
		t.Fatalf("unknown decisions=%d, want 1", got)
	}
	if got := metrics.observationKnownRecoveries.Load(); got != 1 {
		t.Fatalf("known recoveries=%d, want 1", got)
	}
	runtime.Reset("test", time.Unix(3, 0))
	if metrics.observationUnknownCount.Load() != 1 || metrics.observationKnownRecoveries.Load() != 1 {
		t.Fatal("process counters decreased across a machine reset")
	}
}

func TestObservationRuntimeSwitchChangesOnlyAuthority(t *testing.T) {
	zone := [][2]float64{{0, 0}, {100, 0}, {100, 100}, {0, 100}}
	inferenceRan := true
	unknownFrame := frame{FrameNum: 1, PtsNs: 50_000_000, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan, ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
	}}

	shadow, shadowAuthoritative, shadowEvents := newTestObservationRuntime(t, motorcycleObservationModeShadow, &observationDiagnostics{}, &notifierMetrics{})
	active, activeAuthoritative, activeEvents := newTestObservationRuntime(t, motorcycleObservationModeActive, &observationDiagnostics{}, &notifierMetrics{})
	if shadowAuthoritative != shadow.legacy || activeAuthoritative != active.candidate {
		t.Fatal("mode selected the wrong authoritative lane")
	}
	at := time.Unix(1, 0)
	shadow.Observe(unknownFrame, zone, sceneRegistrationTransform{Scale: 1}, 1, at)
	active.Observe(unknownFrame, zone, sceneRegistrationTransform{Scale: 1}, 1, at)

	if shadow.legacy.State() != active.legacy.State() || shadow.candidate.Status() != active.candidate.Status() {
		t.Fatalf("mode changed lane computation: shadow=%+v/%+v active=%+v/%+v",
			shadow.legacy.Status(), shadow.candidate.Status(), active.legacy.Status(), active.candidate.Status())
	}
	if len(*shadowEvents) != 1 || (*shadowEvents)[0].Kind != dwellfsm.EventPresent {
		t.Fatalf("shadow did not route the legacy edge: %+v", *shadowEvents)
	}
	if len(*activeEvents) != 0 {
		t.Fatalf("active leaked a non-authoritative legacy edge: %+v", *activeEvents)
	}
}

func TestObservationRuntimeActiveRoutesCandidateKnownEvent(t *testing.T) {
	runtime, authoritative, events := newTestObservationRuntime(t, motorcycleObservationModeActive, &observationDiagnostics{}, &notifierMetrics{})
	inferenceRan := true
	box := trackerEvidenceBBoxWire{X: 10, Y: 10, W: 80, H: 80}
	fr := frame{FrameNum: 1, PtsNs: 50_000_000, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan,
		Objects: []trackerEvidenceObjectWire{{
			TrackID: "7", ClassID: classCoveredMotorcycle, DetectorConfidence: .8,
			TrackerConfidence: .9, DetectedThisFrame: true, TrackerBBox: box, DetectorBBox: &box,
		}},
		ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
	}}
	runtime.Observe(fr, [][2]float64{{0, 0}, {100, 0}, {100, 100}, {0, 100}}, sceneRegistrationTransform{Scale: 1}, 1, time.Unix(1, 0))
	if authoritative.State() != dwellfsm.StatePresent || len(*events) != 1 || (*events)[0].Kind != dwellfsm.EventPresent {
		t.Fatalf("candidate authority not routed: state=%s events=%+v", authoritative.State(), *events)
	}
}

func TestMotorcycleObservationStatusReportsLiveUnknownDuration(t *testing.T) {
	runtime, _, _ := newTestObservationRuntime(t, motorcycleObservationModeShadow, &observationDiagnostics{}, &notifierMetrics{})
	inferenceRan := true
	at := time.Unix(10, 0)
	runtime.Observe(frame{FrameNum: 1, PtsNs: 1, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan, ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
	}}, [][2]float64{{0, 0}, {1, 0}, {0, 1}}, sceneRegistrationTransform{Scale: 1}, 0, at)
	recorder := httptest.NewRecorder()
	motorcycleObservationHandler(runtime, func() time.Time { return at.Add(3 * time.Second) })(recorder, httptest.NewRequest("GET", "/api/presence/motorcycle-observation", nil))
	var got motorcycleObservationSnapshot
	if err := json.Unmarshal(recorder.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Mode != motorcycleObservationModeShadow || got.Candidate.Evidence != "unknown" || got.Candidate.UnknownForSeconds != 3 {
		t.Fatalf("status=%+v", got)
	}
}

func TestActiveUnknownMakesAuthoritativeSnapshotV2(t *testing.T) {
	runtime, authoritative, _ := newTestObservationRuntime(t, motorcycleObservationModeActive, &observationDiagnostics{}, &notifierMetrics{})
	inferenceRan := true
	at := time.Unix(10, 0)
	runtime.Observe(frame{FrameNum: 1, PtsNs: 1, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan, ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
	}}, [][2]float64{{0, 0}, {1, 0}, {0, 1}}, sceneRegistrationTransform{Scale: 1}, 0, at)
	snapshot, err := authoritative.Snapshot(at)
	if err != nil {
		t.Fatal(err)
	}
	if snapshot.Stream.Version != 2 || authoritative.Status().Evidence != dwellfsm.EvidenceUnknown {
		t.Fatalf("active UNKNOWN did not make snapshot v2: snapshot=%+v status=%+v", snapshot.Stream, authoritative.Status())
	}
}

func TestShadowCheckpointPeerRestoresExactly(t *testing.T) {
	runtime, authoritative, _ := newTestObservationRuntime(t, motorcycleObservationModeShadow, &observationDiagnostics{}, &notifierMetrics{})
	base := time.Unix(10, 0)
	authoritative.Update(1, base)
	snapshot, err := authoritative.Snapshot(base)
	if err != nil {
		t.Fatal(err)
	}
	if err := runtime.validatePeerSnapshot(snapshot); err != nil {
		t.Fatal(err)
	}
	if err := runtime.restorePeerSnapshot(snapshot, nil, base); err != nil {
		t.Fatal(err)
	}
	if runtime.legacy.Status() != runtime.candidate.Status() || runtime.legacy.EMAValue() != runtime.candidate.EMAValue() {
		t.Fatalf("peer restore diverged: legacy=%+v candidate=%+v", runtime.legacy.Status(), runtime.candidate.Status())
	}
}

func TestActiveCheckpointCarriesAndRestoresClassifierTrust(t *testing.T) {
	runtime, authoritative, _ := newTestObservationRuntime(t, motorcycleObservationModeActive, &observationDiagnostics{}, &notifierMetrics{})
	inferenceRan := true
	box := trackerEvidenceBBoxWire{X: 10, Y: 10, W: 80, H: 80}
	zone := [][2]float64{{0, 0}, {100, 0}, {100, 100}, {0, 100}}
	runtime.Observe(frame{FrameNum: 1, PtsNs: 1, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan,
		Objects: []trackerEvidenceObjectWire{{
			TrackID: "7", ClassID: classCoveredMotorcycle, DetectorConfidence: .8,
			TrackerConfidence: .9, DetectedThisFrame: true, TrackerBBox: box, DetectorBBox: &box,
		}},
		ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
	}}, zone, sceneRegistrationTransform{Scale: 1}, 1, time.Unix(1, 0))
	machineSnapshot, err := authoritative.Snapshot(time.Unix(1, 0))
	if err != nil {
		t.Fatal(err)
	}
	classifierSnapshot := runtime.classifierCheckpoint()
	if classifierSnapshot == nil || !classifierSnapshot.HaveTrusted {
		t.Fatalf("active classifier checkpoint=%+v", classifierSnapshot)
	}

	restored, restoredAuthoritative, _ := newTestObservationRuntime(t, motorcycleObservationModeActive, &observationDiagnostics{}, &notifierMetrics{})
	if err := restoredAuthoritative.RestoreSnapshot(machineSnapshot); err != nil {
		t.Fatal(err)
	}
	if err := restored.validatePeerSnapshot(machineSnapshot); err != nil {
		t.Fatal(err)
	}
	if err := restored.validateClassifierCheckpoint(classifierSnapshot); err != nil {
		t.Fatal(err)
	}
	if err := restored.restorePeerSnapshot(machineSnapshot, classifierSnapshot, time.Unix(1, 0)); err != nil {
		t.Fatal(err)
	}
	if !restored.classifier.Snapshot().HaveTrusted {
		t.Fatal("active restore lost trusted classifier state")
	}
}
