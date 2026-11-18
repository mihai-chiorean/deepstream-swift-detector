package main

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	observationclassifier "github.com/mihai-chiorean/deepstream-swift-detector/notifier/observation"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/presence"
)

const (
	motorcycleObservationModeOff    = "off"
	motorcycleObservationModeShadow = "shadow"
	motorcycleObservationModeActive = "active"
	motorcycleObservationSchema     = "swift-edge-vision.motorcycle-observation-runtime/v1"
	motorcycleObservationPolicy     = "absence_pause"

	observationMetadataValidity = "observation.validity"
	observationMetadataReason   = "observation.reason"
	observationMetadataFrame    = "observation.frame_num"
	observationMetadataAt       = "observation.at"
	observationChronologyKey    = "observation.chronology"
	observationChronologySchema = "swift-edge-vision.observation-chronology/v1"
	observationChronologyLimit  = 12
	observationChronologyWindow = 2 * time.Minute
)

type trackerEvidenceBBoxWire struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
	W float64 `json:"w"`
	H float64 `json:"h"`
}

type trackerEvidenceObjectWire struct {
	TrackID            string                   `json:"trackId"`
	ClassID            int                      `json:"classId"`
	DetectorConfidence float64                  `json:"detectorConfidence"`
	TrackerConfidence  float64                  `json:"trackerConfidence"`
	DetectedThisFrame  bool                     `json:"detectedThisFrame"`
	TrackerBBox        trackerEvidenceBBoxWire  `json:"trackerBbox"`
	DetectorBBox       *trackerEvidenceBBoxWire `json:"detectorBbox"`
}

type trackerShadowTrackWire struct {
	TrackID                   string                  `json:"trackId"`
	ClassID                   int                     `json:"classId"`
	TrackerState              string                  `json:"trackerState"`
	RawTrackerState           int32                   `json:"rawTrackerState"`
	TrackerConfidence         float64                 `json:"trackerConfidence"`
	ConsecutiveInactiveFrames uint32                  `json:"consecutiveInactiveFrames"`
	BBox                      trackerEvidenceBBoxWire `json:"bbox"`
}

type trackerShadowMetaWire struct {
	Availability string                   `json:"availability"`
	Tracks       []trackerShadowTrackWire `json:"tracks"`
}

type trackerEvidenceWire struct {
	BInferDone *bool                       `json:"bInferDone"`
	Objects    []trackerEvidenceObjectWire `json:"objects"`
	ShadowMeta *trackerShadowMetaWire      `json:"shadowMeta"`
}

type observationDiagnosticSnapshot struct {
	Observed bool
	Decision observationclassifier.Decision
	FrameNum int64
	At       time.Time
	Timeline []observationChronologyPoint
}

type observationDiagnostics struct {
	mu      sync.RWMutex
	current *observationDiagnosticSnapshot
}

// observationChronologyPoint is the notifier's private, absolute-time ring.
// Only its bounded, event-relative projection is persisted. Raw boxes, track
// identity, confidence, and frame numbers never enter the chronology contract.
type observationChronologyPoint struct {
	At       time.Time
	Validity string
	Reason   string
}

type observationChronologyWire struct {
	Schema      string                            `json:"schema"`
	Transitions []observationChronologyTransition `json:"transitions"`
}

type observationChronologyTransition struct {
	OffsetSeconds float64 `json:"offset_s"`
	Validity      string  `json:"validity"`
	Reason        string  `json:"reason"`
}

func (d *observationDiagnostics) publish(decision observationclassifier.Decision, frameNum int64, at time.Time) {
	if d == nil {
		return
	}
	at = at.UTC()
	d.mu.Lock()
	defer d.mu.Unlock()

	// A continuity-breaking input cannot be joined to facts from the preceding
	// source epoch. Keep the latest diagnostic for operators, but start no prompt
	// chronology until trustworthy evidence resumes.
	if chronologyBreaksContinuity(decision) {
		d.current = &observationDiagnosticSnapshot{
			Observed: true, Decision: decision, FrameNum: frameNum, At: at,
		}
		return
	}

	var timeline []observationChronologyPoint
	if d.current != nil {
		timeline = d.current.Timeline
	}
	validity, reason := decision.Validity.String(), decision.Reason.String()
	if len(timeline) == 0 || timeline[len(timeline)-1].Validity != validity || timeline[len(timeline)-1].Reason != reason {
		point := observationChronologyPoint{At: at, Validity: validity, Reason: reason}
		if len(timeline) == observationChronologyLimit {
			copy(timeline, timeline[1:])
			timeline[len(timeline)-1] = point
		} else {
			timeline = append(timeline, point)
		}
	}
	d.current = &observationDiagnosticSnapshot{
		Observed: true, Decision: decision, FrameNum: frameNum, At: at, Timeline: timeline,
	}
}

func (d *observationDiagnostics) clear() {
	if d == nil {
		return
	}
	d.mu.Lock()
	d.current = nil
	d.mu.Unlock()
}

func chronologyBreaksContinuity(decision observationclassifier.Decision) bool {
	if decision.TrustReset {
		return true
	}
	switch decision.Reason {
	case observationclassifier.ReasonMetadataMissing,
		observationclassifier.ReasonInferenceSkipped,
		observationclassifier.ReasonDiscontinuity,
		observationclassifier.ReasonMalformed:
		return true
	default:
		return false
	}
}

func (d *observationDiagnostics) metadata() map[string]string {
	return d.metadataAt(time.Time{})
}

func (d *observationDiagnostics) metadataAt(eventAt time.Time) map[string]string {
	if d == nil {
		return nil
	}
	d.mu.RLock()
	if d.current == nil {
		d.mu.RUnlock()
		return nil
	}
	snapshot := *d.current
	snapshot.Timeline = append([]observationChronologyPoint(nil), d.current.Timeline...)
	d.mu.RUnlock()
	if !snapshot.Observed {
		return nil
	}
	metadata := make(map[string]string, 5)
	if eventAt.IsZero() || !snapshot.At.After(eventAt) {
		metadata[observationMetadataValidity] = snapshot.Decision.Validity.String()
		metadata[observationMetadataReason] = snapshot.Decision.Reason.String()
		metadata[observationMetadataFrame] = strconv.FormatInt(snapshot.FrameNum, 10)
		metadata[observationMetadataAt] = snapshot.At.Format(time.RFC3339Nano)
	}
	if eventAt.IsZero() || len(snapshot.Timeline) == 0 {
		return metadata
	}
	anchor := eventAt.UTC()
	oldest := anchor.Add(-observationChronologyWindow)
	wire := observationChronologyWire{Schema: observationChronologySchema}
	for _, point := range snapshot.Timeline {
		if point.At.After(anchor) || point.At.Before(oldest) {
			continue
		}
		wire.Transitions = append(wire.Transitions, observationChronologyTransition{
			OffsetSeconds: math.Round(point.At.Sub(anchor).Seconds()*1000) / 1000,
			Validity:      point.Validity,
			Reason:        point.Reason,
		})
	}
	if len(wire.Transitions) == 0 {
		return metadata
	}
	encoded, err := json.Marshal(wire)
	if err == nil {
		metadata[observationChronologyKey] = string(encoded)
	}
	return metadata
}

func enrichObservationMetadata(event dwellfsm.Event, diagnostics *observationDiagnostics) dwellfsm.Event {
	if diagnostics == nil {
		return event
	}
	for key, value := range diagnostics.metadataAt(event.At) {
		event.Metadata = mergeMeta(event.Metadata, key, value)
	}
	return event
}

type observationMachineProjection struct {
	State                  string    `json:"state"`
	Evidence               string    `json:"evidence"`
	EMA                    float64   `json:"ema"`
	UnknownSince           time.Time `json:"unknown_since,omitempty"`
	UnknownForSeconds      float64   `json:"unknown_for_seconds"`
	UnknownCount           uint64    `json:"unknown_count"`
	KnownRecoveryCount     uint64    `json:"known_recovery_count"`
	InvalidValidityCount   uint64    `json:"invalid_validity_count"`
	OutOfOrderUnknownCount uint64    `json:"out_of_order_unknown_count"`
}

type motorcycleObservationSnapshot struct {
	Schema                 string                       `json:"schema"`
	Enabled                bool                         `json:"enabled"`
	Mode                   string                       `json:"mode"`
	Policy                 string                       `json:"policy,omitempty"`
	ClassifierConfigSHA256 string                       `json:"classifier_config_sha256,omitempty"`
	Observed               bool                         `json:"observed"`
	FrameNum               int64                        `json:"frame_num,omitempty"`
	At                     time.Time                    `json:"at,omitempty"`
	Validity               string                       `json:"validity,omitempty"`
	Reason                 string                       `json:"reason,omitempty"`
	Indicator              float64                      `json:"indicator"`
	TrustReset             bool                         `json:"trust_reset"`
	Legacy                 observationMachineProjection `json:"legacy"`
	Candidate              observationMachineProjection `json:"candidate"`
	StateDisagreement      bool                         `json:"state_disagreement"`
	EventDisagreement      bool                         `json:"event_disagreement"`
	CandidateGoneLatencyS  float64                      `json:"candidate_gone_latency_seconds"`
	LastResetReason        string                       `json:"last_reset_reason,omitempty"`
	LastResetAt            time.Time                    `json:"last_reset_at,omitempty"`
}

// motorcycleObservationRuntime owns the two exact lanes used for both shadow
// comparison and production. Both modes execute the same raw legacy Update and
// validity-aware candidate Observe; mode changes only which lane's events and
// state are authoritative downstream.
type motorcycleObservationRuntime struct {
	log           *slog.Logger
	mode          string
	configSHA     string
	classifier    *observationclassifier.Classifier
	diagnostics   *observationDiagnostics
	metrics       *notifierMetrics
	legacy        *dwellfsm.Machine
	candidate     *dwellfsm.Machine
	authoritative *dwellfsm.Machine
	authoritySink dwellfsm.MachineSink

	current atomic.Pointer[motorcycleObservationSnapshot]

	// Sequential state: Observe, Reset, and checkpoint restore all execute under
	// scene.spatialMu on the ingest owner path.
	lastDecision      observationclassifier.Decision
	haveLastDecision  bool
	stateDisagreement bool
	candidateAbsentAt time.Time
	candidateGoneLag  time.Duration
	lastResetReason   string
	lastResetAt       time.Time
}

func newMotorcycleObservationRuntime(
	log *slog.Logger,
	mode string,
	diagnostics *observationDiagnostics,
	metrics *notifierMetrics,
	authoritySink dwellfsm.MachineSink,
	now dwellfsm.TimeSource,
) (*motorcycleObservationRuntime, *dwellfsm.Machine, error) {
	if mode == "" {
		mode = motorcycleObservationModeOff
	}
	if mode != motorcycleObservationModeShadow && mode != motorcycleObservationModeActive {
		return nil, nil, &invalidObservationModeError{mode: mode}
	}
	if log == nil {
		log = slog.Default()
	}
	if now == nil {
		now = time.Now
	}
	classifierConfig := observationclassifier.DefaultConfig()
	discard := dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {})
	legacy, err := dwellfsm.New(
		presence.BikeConfig(), discard, now, dwellfsm.WithStreamID(bikeStreamID),
	)
	if err != nil {
		return nil, nil, fmt.Errorf("build legacy bike comparison: %w", err)
	}
	candidate, err := dwellfsm.New(
		presence.BikeConfig(), discard, now,
		dwellfsm.WithStreamID(bikeStreamID), dwellfsm.WithAbsencePolicy(dwellfsm.AbsencePause),
	)
	if err != nil {
		return nil, nil, fmt.Errorf("build validity-aware bike candidate: %w", err)
	}
	runtime := &motorcycleObservationRuntime{
		log: log, mode: mode, configSHA: observationclassifier.ConfigSHA256(classifierConfig),
		classifier:  observationclassifier.NewClassifier(classifierConfig),
		diagnostics: diagnostics, metrics: metrics, legacy: legacy, candidate: candidate,
		authoritySink: authoritySink,
	}
	if mode == motorcycleObservationModeActive {
		runtime.authoritative = candidate
	} else {
		runtime.authoritative = legacy
	}
	if metrics != nil {
		metrics.observationClassifierEnabled.Store(1)
		metrics.setObservationMode(mode)
		metrics.resetObservationGauges()
	}
	runtime.publishCurrent(false, 0, now(), observationclassifier.Decision{}, false)
	return runtime, runtime.authoritative, nil
}

type invalidObservationModeError struct{ mode string }

func (e *invalidObservationModeError) Error() string {
	return "MOTORCYCLE_OBSERVATION_MODE must be off, shadow, or active; got " + strconv.Quote(e.mode)
}

func (s *motorcycleObservationRuntime) Reset(reason string, at time.Time) {
	if s == nil {
		return
	}
	s.legacy.Reset()
	s.candidate.Reset()
	s.classifier.Reset()
	s.diagnostics.clear()
	s.haveLastDecision = false
	s.stateDisagreement = false
	s.candidateAbsentAt = time.Time{}
	s.candidateGoneLag = 0
	s.lastResetReason = reason
	s.lastResetAt = at.UTC()
	if s.metrics != nil {
		s.metrics.resetObservationGauges()
	}
	s.publishCurrent(false, 0, at, observationclassifier.Decision{}, false)
	s.log.Info("motorcycle_observation_runtime_reset", "mode", s.mode, "reason", reason, "at", at.UTC().Format(time.RFC3339Nano))
}

func (s *motorcycleObservationRuntime) Observe(fr frame, zone [][2]float64, registration sceneRegistrationTransform, rawIndicator float64, at time.Time) {
	if s == nil {
		return
	}
	input := adaptLiveObservationFrame(fr, zone, registration)
	decision := s.classifier.Classify(input)
	s.diagnostics.publish(decision, fr.FrameNum, at)
	if s.metrics != nil {
		s.metrics.observeClassifierDecision(decision)
	}
	if !s.haveLastDecision || decision.Validity != s.lastDecision.Validity || decision.Reason != s.lastDecision.Reason || decision.TrustReset {
		s.log.Info("motorcycle_observation_decision",
			"mode", s.mode,
			"frame_num", fr.FrameNum, "validity", decision.Validity.String(),
			"reason", decision.Reason.String(), "indicator", decision.Indicator,
			"trust_reset", decision.TrustReset)
	}
	s.lastDecision = decision
	s.haveLastDecision = true

	var legacyEvents, candidateEvents [2]dwellfsm.Event
	legacyCount := s.legacy.UpdateInto(dwellfsm.Sample{Indicator: rawIndicator, At: at}, &legacyEvents)
	priorCandidateEvidence := s.candidate.Status().Evidence
	validity := dwellfsm.ObservationKnown
	if decision.Validity == observationclassifier.Unknown {
		validity = dwellfsm.ObservationUnknown
	}
	candidateCount := s.candidate.ObserveInto(dwellfsm.Observation{
		At: at, Indicator: decision.Indicator, Validity: validity,
	}, &candidateEvents)
	candidateStatus := s.candidate.Status()
	if s.metrics != nil && priorCandidateEvidence == dwellfsm.EvidenceUnknown && candidateStatus.Evidence == dwellfsm.EvidenceKnown {
		s.metrics.observationKnownRecoveries.Add(1)
	}

	s.observeCandidateEvents(candidateEvents[:candidateCount])
	eventDisagreement := s.observeEventDisagreement(legacyEvents[:legacyCount], candidateEvents[:candidateCount])
	authoritativeEvents := legacyEvents[:legacyCount]
	if s.mode == motorcycleObservationModeActive {
		authoritativeEvents = candidateEvents[:candidateCount]
	}
	for _, event := range authoritativeEvents {
		s.authoritySink.OnEvent(event)
	}

	disagreement := s.legacy.State() != s.candidate.State()
	if disagreement != s.stateDisagreement {
		s.log.Info("motorcycle_observation_state_disagreement",
			"mode", s.mode, "active", disagreement,
			"legacy", s.legacy.State().String(), "candidate", s.candidate.State().String())
		s.stateDisagreement = disagreement
	}
	if s.metrics != nil {
		s.metrics.observeObservationState(candidateStatus, disagreement, s.candidateGoneLag)
	}
	s.publishCurrent(true, fr.FrameNum, at, decision, eventDisagreement)
}

func (s *motorcycleObservationRuntime) observeCandidateEvents(events []dwellfsm.Event) {
	for _, event := range events {
		if s.metrics != nil {
			s.metrics.observationCandidateEvents[event.Kind].Add(1)
		}
		switch event.Kind {
		case dwellfsm.EventPresent:
			s.candidateAbsentAt = time.Time{}
		case dwellfsm.EventAbsent:
			s.candidateAbsentAt = event.At
		case dwellfsm.EventGone:
			if !s.candidateAbsentAt.IsZero() && !event.At.Before(s.candidateAbsentAt) {
				s.candidateGoneLag = event.At.Sub(s.candidateAbsentAt)
			}
		}
	}
}

func (s *motorcycleObservationRuntime) observeEventDisagreement(legacy, candidate []dwellfsm.Event) bool {
	var legacyKinds, candidateKinds [3]uint64
	for _, event := range legacy {
		if event.Kind >= dwellfsm.EventPresent && event.Kind <= dwellfsm.EventGone {
			legacyKinds[event.Kind]++
			if s.metrics != nil {
				s.metrics.observationLegacyEvents[event.Kind].Add(1)
			}
		}
	}
	for _, event := range candidate {
		if event.Kind >= dwellfsm.EventPresent && event.Kind <= dwellfsm.EventGone {
			candidateKinds[event.Kind]++
		}
	}
	disagreement := false
	for kind := dwellfsm.EventPresent; kind <= dwellfsm.EventGone; kind++ {
		if legacyKinds[kind] == candidateKinds[kind] {
			continue
		}
		disagreement = true
		if s.metrics == nil {
			continue
		}
		if legacyKinds[kind] > candidateKinds[kind] {
			s.metrics.observationLegacyOnlyEvents[kind].Add(legacyKinds[kind] - candidateKinds[kind])
		} else {
			s.metrics.observationCandidateOnlyEvents[kind].Add(candidateKinds[kind] - legacyKinds[kind])
		}
	}
	if disagreement {
		s.log.Info("motorcycle_observation_event_disagreement",
			"mode", s.mode, "legacy_events", eventKinds(legacy), "candidate_events", eventKinds(candidate))
	}
	return disagreement
}

func eventKinds(events []dwellfsm.Event) []string {
	result := make([]string, 0, len(events))
	for _, event := range events {
		result = append(result, event.Kind.String())
	}
	return result
}

func (s *motorcycleObservationRuntime) validatePeerSnapshot(snapshot dwellfsm.MachineSnapshot) error {
	if s == nil {
		return nil
	}
	return s.peer().ValidateSnapshot(snapshot)
}

func (s *motorcycleObservationRuntime) classifierCheckpoint() *observationclassifier.ClassifierSnapshot {
	if s == nil || s.mode != motorcycleObservationModeActive {
		return nil
	}
	snapshot := s.classifier.Snapshot()
	return &snapshot
}

func (s *motorcycleObservationRuntime) validateClassifierCheckpoint(snapshot *observationclassifier.ClassifierSnapshot) error {
	if s == nil {
		if snapshot != nil {
			return fmt.Errorf("motorcycle observation checkpoint present while runtime is off")
		}
		return nil
	}
	if s.mode == motorcycleObservationModeActive {
		if snapshot == nil {
			return fmt.Errorf("active motorcycle observation checkpoint is missing classifier state")
		}
		return snapshot.Validate()
	}
	if snapshot != nil {
		return fmt.Errorf("shadow motorcycle observation checkpoint unexpectedly contains authoritative classifier state")
	}
	return nil
}

func (s *motorcycleObservationRuntime) restorePeerSnapshot(snapshot dwellfsm.MachineSnapshot, classifierSnapshot *observationclassifier.ClassifierSnapshot, at time.Time) error {
	if s == nil {
		return nil
	}
	if err := s.peer().RestoreSnapshot(snapshot); err != nil {
		return err
	}
	if classifierSnapshot == nil {
		s.classifier.Reset()
	} else if err := s.classifier.RestoreSnapshot(*classifierSnapshot); err != nil {
		return err
	}
	s.diagnostics.clear()
	s.haveLastDecision = false
	s.candidateAbsentAt = time.Time{}
	s.candidateGoneLag = 0
	s.lastResetReason = "checkpoint_restore"
	s.lastResetAt = at.UTC()
	if s.metrics != nil {
		s.metrics.observeObservationState(s.candidate.Status(), s.legacy.State() != s.candidate.State(), 0)
	}
	s.publishCurrent(false, 0, at, observationclassifier.Decision{}, false)
	return nil
}

func (s *motorcycleObservationRuntime) peer() *dwellfsm.Machine {
	if s.mode == motorcycleObservationModeActive {
		return s.legacy
	}
	return s.candidate
}

func (s *motorcycleObservationRuntime) publishCurrent(observed bool, frameNum int64, at time.Time, decision observationclassifier.Decision, eventDisagreement bool) {
	legacy := projectObservationMachine(s.legacy, at)
	candidate := projectObservationMachine(s.candidate, at)
	snapshot := motorcycleObservationSnapshot{
		Schema: motorcycleObservationSchema, Enabled: true, Mode: s.mode,
		Policy: motorcycleObservationPolicy, ClassifierConfigSHA256: s.configSHA,
		Observed: observed, FrameNum: frameNum, At: at.UTC(),
		Legacy: legacy, Candidate: candidate,
		StateDisagreement: legacy.State != candidate.State, EventDisagreement: eventDisagreement,
		CandidateGoneLatencyS: s.candidateGoneLag.Seconds(),
		LastResetReason:       s.lastResetReason, LastResetAt: s.lastResetAt,
	}
	if observed {
		snapshot.Validity = decision.Validity.String()
		snapshot.Reason = decision.Reason.String()
		snapshot.Indicator = decision.Indicator
		snapshot.TrustReset = decision.TrustReset
	}
	s.publishSnapshot(snapshot)
}

func projectObservationMachine(machine *dwellfsm.Machine, now time.Time) observationMachineProjection {
	if machine == nil {
		return observationMachineProjection{State: "unobserved", Evidence: "unseen"}
	}
	status := machine.Status()
	projection := observationMachineProjection{
		State: status.State.String(), Evidence: observationEvidenceString(status.Evidence),
		EMA: machine.EMAValue(), UnknownSince: status.UnknownSince,
		UnknownCount: status.UnknownCount, KnownRecoveryCount: status.KnownRecoveryCount,
		InvalidValidityCount:   status.InvalidValidityCount,
		OutOfOrderUnknownCount: status.OutOfOrderUnknownCount,
	}
	if !status.UnknownSince.IsZero() && !now.Before(status.UnknownSince) {
		projection.UnknownForSeconds = now.Sub(status.UnknownSince).Seconds()
	}
	return projection
}

func observationEvidenceString(status dwellfsm.EvidenceStatus) string {
	switch status {
	case dwellfsm.EvidenceKnown:
		return "known"
	case dwellfsm.EvidenceUnknown:
		return "unknown"
	default:
		return "unseen"
	}
}

func (s *motorcycleObservationRuntime) publishSnapshot(snapshot motorcycleObservationSnapshot) {
	copy := snapshot
	s.current.Store(&copy)
}

func (s *motorcycleObservationRuntime) snapshot(now time.Time) motorcycleObservationSnapshot {
	if s == nil {
		return motorcycleObservationSnapshot{Schema: motorcycleObservationSchema, Mode: motorcycleObservationModeOff}
	}
	current := s.current.Load()
	if current == nil {
		return motorcycleObservationSnapshot{Schema: motorcycleObservationSchema, Enabled: true, Mode: s.mode}
	}
	result := *current
	if !result.Candidate.UnknownSince.IsZero() && !now.Before(result.Candidate.UnknownSince) {
		result.Candidate.UnknownForSeconds = now.Sub(result.Candidate.UnknownSince).Seconds()
	}
	return result
}

func motorcycleObservationHandler(runtime *motorcycleObservationRuntime, now func() time.Time) http.HandlerFunc {
	if now == nil {
		now = time.Now
	}
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		if err := json.NewEncoder(w).Encode(runtime.snapshot(now())); err != nil {
			http.Error(w, "encode motorcycle observation status", http.StatusInternalServerError)
		}
	}
}

func adaptLiveObservationFrame(fr frame, zone [][2]float64, registration sceneRegistrationTransform) observationclassifier.Frame {
	result := observationclassifier.Frame{
		FrameNum: fr.FrameNum, PTSNS: fr.PtsNs, Zone: zone,
	}
	if fr.TrackerEvidence == nil {
		return result
	}
	result.InferenceRan = fr.TrackerEvidence.BInferDone
	if fr.TrackerEvidence.ShadowMeta == nil {
		return result
	}
	switch fr.TrackerEvidence.ShadowMeta.Availability {
	case "available":
		result.MetadataAvailable = true
		result.ShadowAvailable = true
	case "missing":
		return result
	case "malformed", "truncated":
		result.MetadataMalformed = true
		return result
	default:
		result.MetadataMalformed = true
		return result
	}

	for _, object := range fr.TrackerEvidence.Objects {
		trackerBox, ok := registerObservationBBox(object.TrackerBBox, registration)
		if !ok {
			result.MetadataMalformed = true
			return result
		}
		var detectorBox *observationclassifier.BBox
		if object.DetectorBBox != nil {
			registered, detectorOK := registerObservationBBox(*object.DetectorBBox, registration)
			if !detectorOK {
				result.MetadataMalformed = true
				return result
			}
			detectorBox = &registered
		}
		result.Objects = append(result.Objects, observationclassifier.Object{
			TrackID: object.TrackID, ClassID: object.ClassID,
			DetectorConfidence: object.DetectorConfidence, TrackerConfidence: object.TrackerConfidence,
			DetectedThisFrame: object.DetectedThisFrame, TrackerBBox: trackerBox, DetectorBBox: detectorBox,
		})
	}
	for _, shadow := range fr.TrackerEvidence.ShadowMeta.Tracks {
		box, ok := registerObservationBBox(shadow.BBox, registration)
		if !ok {
			result.MetadataMalformed = true
			return result
		}
		result.ShadowTracks = append(result.ShadowTracks, observationclassifier.ShadowTrack{
			TrackID: shadow.TrackID, ClassID: shadow.ClassID, State: shadow.TrackerState,
			RawState: shadow.RawTrackerState, TrackerConfidence: shadow.TrackerConfidence,
			ConsecutiveInactiveFrames: shadow.ConsecutiveInactiveFrames, BBox: box,
		})
	}
	return result
}

func registerObservationBBox(box trackerEvidenceBBoxWire, transform sceneRegistrationTransform) (observationclassifier.BBox, bool) {
	return transform.RegisterBBox(observationclassifier.BBox{X: box.X, Y: box.Y, W: box.W, H: box.H})
}
