package temporal

import (
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"sort"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/interaction"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/presence"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/restartcheckpoint"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/restartstate"
)

var replayEpoch = time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC)

// checkpointCuts selects how the faulted "checkpoint" run materializes its
// durable cuts. Production writes on the periodic ticker
// AND at the frame boundary after a semantic transition, so Replay models
// both. The single-materialization values exist for the Stage 1 equivalence
// gate: the committed restart fixtures must produce identical green results
// whether only the implicit periodic grid or only the explicit markers plus
// transition cuts carry the pre-crash state.
type checkpointCuts int

const (
	// cutsPeriodic materializes the implicit DefaultInterval grid.
	cutsPeriodic checkpointCuts = 1 << iota
	// cutsTransitions materializes a cut at the boundary of every frame whose
	// processing changed semantic state (machine edges, person-alert
	// arm/disarm/fire, interaction candidate open/close/decision, freeze set).
	cutsTransitions
)

// productionCuts mirrors the live notifier's writer. Explicit `checkpoint`
// markers are honored under every materialization.
const productionCuts = cutsPeriodic | cutsTransitions

// transitionSignature summarizes exactly the state whose change marks a frame
// dirty in production: emitted machine/person-alert
// events, interaction decisions, candidate open/close, the person-alert
// deadline (a suppressed fire clears it without an event), and the
// lightning-freeze deadline. Freeze expiry is passive time passage, not a
// write trigger, so only a freeze EXTENSION counts as a transition.
type transitionSignature struct {
	events        int
	decisions     int
	dueAtNS       int64
	lastFiredNS   int64
	candidate     bool
	freezeUntilNS int64
}

func (d *driver) transitionSignature() transitionSignature {
	signature := transitionSignature{
		events: len(d.events), decisions: len(d.decisions),
		candidate: d.interaction.CandidateActive(), freezeUntilNS: d.freezeUntilNS,
	}
	if !d.personAlert.dueAt.IsZero() {
		signature.dueAtNS = d.personAlert.dueAt.Sub(replayEpoch).Nanoseconds()
	}
	if !d.personAlert.lastFired.IsZero() {
		signature.lastFiredNS = d.personAlert.lastFired.Sub(replayEpoch).Nanoseconds()
	}
	return signature
}

func transitionOccurred(before, after transitionSignature) bool {
	return after.events != before.events || after.decisions != before.decisions ||
		after.dueAtNS != before.dueAtNS || after.lastFiredNS != before.lastFiredNS ||
		after.candidate != before.candidate || after.freezeUntilNS > before.freezeUntilNS
}

type Event struct {
	Stream   string  `json:"stream"`
	Kind     string  `json:"kind"`
	AtNS     int64   `json:"at_ns"`
	EMA      float64 `json:"ema"`
	Raw      float64 `json:"raw"`
	Sequence uint64  `json:"sequence"`
	EventID  string  `json:"event_id"`
}

type InteractionDecision struct {
	AtNS     int64                  `json:"at_ns"`
	Evidence interaction.EvidenceV1 `json:"evidence"`
}

type StateProjection struct {
	BikeState            string                `json:"bike_state"`
	BikeEMA              float64               `json:"bike_ema"`
	PersonState          string                `json:"person_state"`
	PersonEMA            float64               `json:"person_ema"`
	PersonAlert          PersonAlertProjection `json:"person_alert"`
	InteractionCandidate bool                  `json:"interaction_candidate"`
	RecoveryPhase        string                `json:"recovery_phase"`
	FreezeUntilNS        int64                 `json:"freeze_until_ns,omitempty"`
}

type PersonAlertProjection struct {
	Armed         bool  `json:"armed"`
	DueAtNS       int64 `json:"due_at_ns,omitempty"`
	LastFiredAtNS int64 `json:"last_fired_at_ns,omitempty"`
}

type RestartPoint struct {
	Marker string          `json:"marker"`
	AtNS   int64           `json:"at_ns"`
	Fault  string          `json:"fault"`
	Before StateProjection `json:"before"`
	After  StateProjection `json:"after"`
}

type RecoveryTransition struct {
	AtNS   int64  `json:"at_ns"`
	From   string `json:"from"`
	To     string `json:"to"`
	Reason string `json:"reason"`
}

type Coverage struct {
	Observations         int `json:"observations"`
	Processed            int `json:"processed"`
	FeedUnavailable      int `json:"feed_unavailable"`
	SceneInvalid         int `json:"scene_invalid"`
	GlobalChange         int `json:"global_change"`
	GlobalChangeCooldown int `json:"global_change_cooldown"`
	Markers              int `json:"markers"`
	RestartFaults        int `json:"restart_faults"`
	AdmissionExpired     int `json:"checkpoint_admission_expired"`
	DroppedFrameMarkers  int `json:"dropped_frame_markers"`
	DroppedObservations  int `json:"dropped_observations"`
}

type Run struct {
	Events       []Event               `json:"events"`
	Interactions []InteractionDecision `json:"interactions"`
	Restarts     []RestartPoint        `json:"restarts,omitempty"`
	Recovery     []RecoveryTransition  `json:"recovery"`
	Terminal     StateProjection       `json:"terminal"`
	Coverage     Coverage              `json:"coverage"`
}

type TimingDrift struct {
	Stream  string `json:"stream"`
	Kind    string `json:"kind"`
	Ordinal int    `json:"ordinal"`
	DriftNS int64  `json:"drift_ns"`
}

type Comparison struct {
	EventsEqual         bool          `json:"events_equal"`
	InteractionsEqual   bool          `json:"interactions_equal"`
	RecoveryEqual       bool          `json:"recovery_equal"`
	TerminalEqual       bool          `json:"terminal_equal"`
	InputHandlingEqual  bool          `json:"input_handling_equal"`
	MissingEvents       []Event       `json:"missing_events"`
	InventedEvents      []Event       `json:"invented_events"`
	DuplicateEventIDs   []string      `json:"duplicate_event_ids"`
	TimingDrift         []TimingDrift `json:"timing_drift"`
	CorrectnessGatePass bool          `json:"correctness_gate_pass"`
}

type Result struct {
	Schema       string      `json:"schema"`
	CaseID       string      `json:"case_id"`
	ClipID       string      `json:"clip_id,omitempty"`
	TraceSHA256  string      `json:"trace_sha256"`
	SourceSHA256 string      `json:"source_sha256"`
	ModelSHA256  string      `json:"model_sha256"`
	ZoneSHA256   string      `json:"zone_spec_sha256"`
	ConfigSHA256 string      `json:"config_sha256"`
	Cadence      Cadence     `json:"cadence"`
	Eligibility  Eligibility `json:"eligibility"`
	Limitations  []string    `json:"limitations,omitempty"`
	RestartMode  string      `json:"restart_mode"`
	Baseline     Run         `json:"baseline"`
	Faulted      Run         `json:"faulted"`
	Comparison   Comparison  `json:"comparison"`
}

type driver struct {
	bike                  *dwellfsm.Machine
	person                *dwellfsm.Machine
	interaction           *interaction.Engine
	personAlert           *personAlertTimer
	events                []Event
	decisions             []InteractionDecision
	lastFeed              bool
	lastScene             bool
	freezeUntilNS         int64
	recoveryPhase         string
	recovery              []RecoveryTransition
	checkpointReady       bool
	restoreAdmission      restartstate.Admission
	lastTrustedFrameAtNS  int64
	snoozedCandidate      bool
	checkpointInvalidated bool
}

func newDriver() (*driver, error) {
	d := &driver{lastFeed: true, lastScene: true, recoveryPhase: "unknown"}
	if err := d.reconstruct(); err != nil {
		return nil, err
	}
	return d, nil
}

func (d *driver) reconstruct() error {
	d.personAlert = &personAlertTimer{}
	d.freezeUntilNS = 0
	d.lastFeed = true
	d.lastScene = true
	d.recoveryPhase = "unknown"
	d.checkpointReady = false
	d.restoreAdmission.Reset()
	d.lastTrustedFrameAtNS = 0
	d.snoozedCandidate = false
	d.checkpointInvalidated = false
	bike, err := dwellfsm.New(presence.BikeConfig(), dwellfsm.MachineSinkFunc(func(event dwellfsm.Event) {
		d.events = append(d.events, normalizeEvent("bike", event))
	}), func() time.Time { return replayEpoch }, dwellfsm.WithStreamID(presence.BikeStreamID))
	if err != nil {
		return fmt.Errorf("construct bike machine: %w", err)
	}
	person, err := dwellfsm.New(presence.PersonConfig(), dwellfsm.MachineSinkFunc(func(event dwellfsm.Event) {
		d.events = append(d.events, normalizeEvent("person", event))
		d.personAlert.onPersonEvent(event)
	}), func() time.Time { return replayEpoch }, dwellfsm.WithStreamID(presence.PersonStreamID))
	if err != nil {
		return fmt.Errorf("construct person machine: %w", err)
	}
	d.bike = bike
	d.person = person
	d.interaction = interaction.NewEngine(interaction.DefaultConfig())
	return nil
}

func (d *driver) checkpoint(atNS int64, binding restartcheckpoint.Binding, zoneSpec restartstate.ZoneSpecAck) ([]byte, restartstate.Snapshot, error) {
	savedAt := replayEpoch.Add(time.Duration(atNS))
	bike, err := d.bike.Snapshot(savedAt)
	if err != nil {
		return nil, restartstate.Snapshot{}, err
	}
	person, err := d.person.Snapshot(savedAt)
	if err != nil {
		return nil, restartstate.Snapshot{}, err
	}
	var freezeUntil time.Time
	if d.freezeUntilNS != 0 {
		freezeUntil = replayEpoch.Add(time.Duration(d.freezeUntilNS))
	}
	state := restartstate.Snapshot{
		ZoneSpec: zoneSpec, Bike: bike, Person: person,
		PersonAlert: restartstate.PersonAlert{
			Present: d.personAlert.present, PresentSince: d.personAlert.presentSince,
			DueAt: d.personAlert.dueAt, SnoozedAtArm: d.personAlert.snoozedAtArm,
			LastFired: d.personAlert.lastFired,
		},
		Interaction: restartstate.InteractionAlert{
			Engine: d.interaction.StateSnapshot(), FreezeUntil: freezeUntil,
			SnoozedCandidate: d.snoozedCandidate,
		},
	}
	payload, err := restartcheckpoint.Encode(savedAt, binding, state)
	return payload, state, err
}

func (d *driver) restoreCheckpoint(payload []byte, binding restartcheckpoint.Binding, zoneSpec restartstate.ZoneSpecAck, atNS int64) error {
	var state restartstate.Snapshot
	savedAt, err := restartcheckpoint.Decode(payload, binding, replayEpoch.Add(time.Duration(atNS)), restartcheckpoint.DefaultMaxAge, &state)
	if err != nil {
		return err
	}
	if state.ZoneSpec != zoneSpec {
		return errors.New("checkpoint ZoneSpec acknowledgement mismatch")
	}
	if err := state.Validate(savedAt); err != nil {
		return err
	}
	if err := d.bike.ValidateSnapshot(state.Bike); err != nil {
		return err
	}
	if err := d.person.ValidateSnapshot(state.Person); err != nil {
		return err
	}
	if err := d.reconstruct(); err != nil {
		return err
	}
	if err := d.bike.RestoreSnapshot(state.Bike); err != nil {
		return err
	}
	if err := d.person.RestoreSnapshot(state.Person); err != nil {
		return err
	}
	if err := d.interaction.RestoreSnapshot(state.Interaction.Engine); err != nil {
		return err
	}
	d.personAlert.present = state.PersonAlert.Present
	d.personAlert.bikePresent = d.bike.State() == dwellfsm.StatePresent
	d.personAlert.presentSince = state.PersonAlert.PresentSince
	d.personAlert.dueAt = state.PersonAlert.DueAt
	d.personAlert.snoozedAtArm = state.PersonAlert.SnoozedAtArm
	d.personAlert.lastFired = state.PersonAlert.LastFired
	d.lastFeed = true
	d.lastScene = true
	d.freezeUntilNS = 0
	if !state.Interaction.FreezeUntil.IsZero() {
		d.freezeUntilNS = state.Interaction.FreezeUntil.Sub(replayEpoch).Nanoseconds()
	}
	d.snoozedCandidate = state.Interaction.SnoozedCandidate
	d.recoveryPhase = string(d.interaction.BaselineStatus())
	d.lastTrustedFrameAtNS = savedAt.Sub(replayEpoch).Nanoseconds()
	d.checkpointReady = false
	return d.restoreAdmission.Adopt(savedAt, restartcheckpoint.DefaultMaxAge)
}

func normalizeEvent(stream string, event dwellfsm.Event) Event {
	return Event{
		Stream: stream, Kind: event.Kind.String(), AtNS: event.At.Sub(replayEpoch).Nanoseconds(),
		EMA: event.EMAValue, Raw: event.RawValue, Sequence: event.Sequence, EventID: event.EventID,
	}
}

func (d *driver) projection() StateProjection {
	return StateProjection{
		BikeState: d.bike.State().String(), BikeEMA: d.bike.EMAValue(),
		PersonState: d.person.State().String(), PersonEMA: d.person.EMAValue(),
		PersonAlert:          d.personAlert.projection(),
		InteractionCandidate: d.interaction.CandidateActive(),
		RecoveryPhase:        d.recoveryPhase,
		FreezeUntilNS:        d.freezeUntilNS,
	}
}

func (d *driver) setRecoveryPhase(atNS int64, phase, reason string) {
	if d.recoveryPhase == phase {
		return
	}
	d.recovery = append(d.recovery, RecoveryTransition{
		AtNS: atNS, From: d.recoveryPhase, To: phase, Reason: reason,
	})
	d.recoveryPhase = phase
}

func (d *driver) markUnknown(atNS int64, reason string) {
	d.setRecoveryPhase(atNS, "unknown", reason)
}

func (d *driver) syncRecoveryPhase(atNS int64) {
	d.setRecoveryPhase(atNS, string(d.interaction.BaselineStatus()), "interaction_baseline_status")
}

func (d *driver) resetSpatial() {
	d.bike.Reset()
	d.person.Reset()
	d.interaction.Reset()
	d.personAlert.resetSpatial()
}

// resetFeedLoss matches feedWatcher's notifier-owned spatialReset callback. It
// cancels the wall-clock PERSON_AT_BIKE timer and interaction episode at the
// down edge without touching the dwellfsm Machines off their owner path.
func (d *driver) resetFeedLoss() {
	d.interaction.Reset()
	d.personAlert.resetSpatial()
}

// resetFeedRecovery matches feedWatcher.restoreLocked plus the idempotent
// interaction reset performed before recovered observations are admitted.
func (d *driver) resetFeedRecovery() {
	d.bike.Reset()
	d.person.Reset()
	d.interaction.Reset()
	d.personAlert.resetSpatial()
}

func (d *driver) advanceTimers(atNS int64) {
	if d.freezeUntilNS != 0 && atNS >= d.freezeUntilNS {
		d.freezeUntilNS = 0
	}
	if d.restoreAdmission.Pending() {
		return
	}
	fireAtNS := atNS
	if !d.personAlert.dueAt.IsZero() {
		dueAtNS := d.personAlert.dueAt.Sub(replayEpoch).Nanoseconds()
		if dueAtNS < fireAtNS {
			// A normal production AfterFunc runs at its deadline even when the
			// trace has no record at that instant. Only a pending restored timer
			// is delayed to the later admission observation.
			fireAtNS = dueAtNS
		}
	}
	d.advancePersonTimer(fireAtNS)
}

// advanceTimersBefore preserves wall-clock ordering at a gate edge. A timer
// whose deadline is strictly before the feed/scene failure has already fired;
// one due exactly on the failure record loses to the fail-closed reset, matching
// production's frozen-gate check inside the timer lock.
func (d *driver) advanceTimersBefore(atNS int64) {
	if d.freezeUntilNS != 0 && d.freezeUntilNS < atNS {
		d.freezeUntilNS = 0
	}
	if d.restoreAdmission.Pending() || d.personAlert.dueAt.IsZero() {
		return
	}
	dueAtNS := d.personAlert.dueAt.Sub(replayEpoch).Nanoseconds()
	if dueAtNS < atNS {
		d.advancePersonTimer(dueAtNS)
	}
}

func (d *driver) advancePersonTimer(atNS int64) {
	if event := d.personAlert.advance(replayEpoch.Add(time.Duration(atNS))); event != nil {
		d.events = append(d.events, *event)
	}
}

func (d *driver) step(observation Observation, coverage *Coverage) {
	d.checkpointInvalidated = false
	coverage.Observations++
	feedAvailable := *observation.Gates.FeedAvailable
	sceneValid := *observation.Gates.SceneValid
	globalChange := *observation.Gates.GlobalChange
	if !feedAvailable {
		d.advanceTimersBefore(observation.AtNS)
		if d.lastFeed {
			d.resetFeedLoss()
		}
		if d.restoreAdmission.Break().Outcome == restartstate.AdmissionBroken {
			d.resetSpatial()
			d.checkpointInvalidated = true
		}
		d.checkpointReady = false
		coverage.FeedUnavailable++
		d.markUnknown(observation.AtNS, "feed_unavailable")
		d.lastFeed = false
		return
	}
	if !d.lastFeed {
		d.resetFeedRecovery()
		d.lastFeed = true
	}
	if !sceneValid {
		d.advanceTimersBefore(observation.AtNS)
		if d.restoreAdmission.Break().Outcome == restartstate.AdmissionBroken {
			d.resetSpatial()
			d.checkpointInvalidated = true
		}
		d.checkpointReady = false
		coverage.SceneInvalid++
		d.markUnknown(observation.AtNS, "scene_invalid")
		if d.lastScene {
			d.resetSpatial()
		}
		d.lastScene = false
		return
	}
	d.advanceTimers(observation.AtNS)
	d.lastScene = true
	at := replayEpoch.Add(time.Duration(observation.AtNS))
	if resolution := d.restoreAdmission.BeforeFrame(at); resolution.Outcome == restartstate.AdmissionExpired {
		d.resetSpatial()
		d.checkpointInvalidated = true
		coverage.AdmissionExpired++
		d.markUnknown(observation.AtNS, "checkpoint_admission_expired")
	}
	// Production can persist a healthy current observation even when global
	// change or its cooldown suppresses spatial updates. A restored checkpoint
	// remains inadmissible until one full spatial update has run, so keep that
	// stricter gate while admission is pending.
	if !d.restoreAdmission.Pending() {
		d.checkpointReady = true
		d.lastTrustedFrameAtNS = observation.AtNS
	}
	if globalChange {
		coverage.GlobalChange++
		until := observation.AtNS + int64(interaction.LightningCooldown)
		if until > d.freezeUntilNS {
			d.freezeUntilNS = until
		}
		return
	}
	if observation.AtNS < d.freezeUntilNS {
		coverage.GlobalChangeCooldown++
		return
	}
	d.bike.Update(observation.BikeIndicator, at)
	d.personAlert.setBikePresent(d.bike.State() == dwellfsm.StatePresent)
	d.person.Update(observation.PersonIndicator, at)
	if evidence := d.interaction.Update(interaction.Observation{
		At: at, Bike: observation.Bike, Person: observation.Person, PostureHW: observation.PostureHW,
	}); evidence != nil {
		d.decisions = append(d.decisions, InteractionDecision{AtNS: observation.AtNS, Evidence: *evidence})
	}
	d.syncRecoveryPhase(observation.AtNS)
	resolution := d.restoreAdmission.AdmitAfterFrame(true, at)
	d.checkpointReady = true
	d.lastTrustedFrameAtNS = observation.AtNS
	if resolution.Outcome == restartstate.AdmissionAdmitted {
		d.advancePersonTimer(observation.AtNS)
	} else if resolution.Outcome == restartstate.AdmissionExpired {
		d.resetSpatial()
		d.checkpointInvalidated = true
		d.checkpointReady = false
		coverage.AdmissionExpired++
		d.markUnknown(observation.AtNS, "checkpoint_admission_expired_after_frame")
	}
	coverage.Processed++
}

func run(trace Trace, faulted bool, restartMode string, cuts checkpointCuts) (Run, error) {
	d, err := newDriver()
	if err != nil {
		return Run{}, err
	}
	result := Run{Events: []Event{}, Interactions: []InteractionDecision{}, Restarts: []RestartPoint{}, Recovery: []RecoveryTransition{}}
	dropNextObservation := false
	binding := restartcheckpoint.Binding{ConfigSHA256: ProductionConfigSHA256(), ZoneSpecSHA256: trace.Header.ZoneSpecSHA256}
	zoneSpec := restartstate.ZoneSpecAck{
		Schema: "swift-edge-vision.zone-spec/v1", Revision: 1,
		ContentSHA256: trace.Header.ZoneSpecSHA256, CameraID: "temporal-replay",
	}
	var latestCheckpoint []byte
	var latestState restartstate.Snapshot
	checkpointAt := func() error {
		if !d.checkpointReady {
			return nil
		}
		payload, state, err := d.checkpoint(d.lastTrustedFrameAtNS, binding, zoneSpec)
		if err != nil {
			return err
		}
		latestCheckpoint, latestState = payload, state
		return nil
	}
	checkpointIntervalNS := int64(restartcheckpoint.DefaultInterval)
	nextCheckpointNS := checkpointIntervalNS
	advanceCheckpoints := func(beforeOrAt int64, inclusive bool) error {
		if cuts&cutsPeriodic == 0 {
			return nil
		}
		for nextCheckpointNS < beforeOrAt || (inclusive && nextCheckpointNS == beforeOrAt) {
			d.advanceTimers(nextCheckpointNS)
			if err := checkpointAt(); err != nil {
				return err
			}
			nextCheckpointNS += checkpointIntervalNS
		}
		return nil
	}
	// Transition-triggered cuts mirror production's frame-boundary capture:
	// a frame whose processing changed semantic state
	// is followed by a durable cut of that same frame's state. The signature
	// is compared across the whole record stream, so a timer fire that lands
	// between observations (production: the AfterFunc goroutine marks dirty)
	// is captured at the next frame boundary exactly as the live saver does.
	lastSignature := d.transitionSignature()
	transitionCut := func() error {
		if cuts&cutsTransitions == 0 {
			return nil
		}
		current := d.transitionSignature()
		changed := transitionOccurred(lastSignature, current)
		lastSignature = current
		if !changed {
			return nil
		}
		return checkpointAt()
	}
	for _, record := range trace.Records {
		if record.Observation != nil {
			if restartMode == "checkpoint" {
				if err := advanceCheckpoints(record.Observation.AtNS, false); err != nil {
					return Run{}, err
				}
			}
			if dropNextObservation {
				d.advanceTimers(record.Observation.AtNS)
				result.Coverage.Observations++
				result.Coverage.DroppedObservations++
				dropNextObservation = false
				if restartMode == "checkpoint" {
					if err := advanceCheckpoints(record.Observation.AtNS, true); err != nil {
						return Run{}, err
					}
				}
				continue
			}
			d.step(*record.Observation, &result.Coverage)
			if restartMode == "checkpoint" {
				if d.checkpointInvalidated {
					latestCheckpoint = nil
				}
				if !d.checkpointReady {
					latestCheckpoint = nil
				}
				if err := transitionCut(); err != nil {
					return Run{}, err
				}
				if err := advanceCheckpoints(record.Observation.AtNS, true); err != nil {
					return Run{}, err
				}
			}
			continue
		}
		marker := *record.Marker
		if restartMode == "checkpoint" {
			if err := advanceCheckpoints(marker.AtNS, false); err != nil {
				return Run{}, err
			}
		}
		d.advanceTimers(marker.AtNS)
		if restartMode == "checkpoint" {
			if err := advanceCheckpoints(marker.AtNS, true); err != nil {
				return Run{}, err
			}
			if marker.Action == "checkpoint" {
				if err := checkpointAt(); err != nil {
					return Run{}, err
				}
			}
		}
		result.Coverage.Markers++
		if marker.Action == "dropped_frame" {
			result.Coverage.DroppedFrameMarkers++
			if faulted {
				if dropNextObservation {
					return Run{}, fmt.Errorf("dropped_frame marker %q precedes an unresolved dropped frame", marker.Name)
				}
				dropNextObservation = true
			}
			continue
		}
		if marker.Action == "checkpoint" || !faulted {
			continue
		}
		result.Coverage.RestartFaults++
		before := d.projection()
		switch restartMode {
		case "reset":
			fromPhase := d.recoveryPhase
			if err := d.reconstruct(); err != nil {
				return Run{}, err
			}
			if fromPhase != "unknown" {
				d.recovery = append(d.recovery, RecoveryTransition{
					AtNS: marker.AtNS, From: fromPhase, To: "unknown", Reason: marker.Action,
				})
			}
		case "checkpoint":
			fromPhase := d.recoveryPhase
			candidate := latestCheckpoint
			switch marker.Action {
			case "corrupt_checkpoint":
				candidate = append([]byte(nil), latestCheckpoint...)
				if len(candidate) > 8 {
					candidate[len(candidate)/2] ^= 1
				}
			case "stale_checkpoint":
				staleAt := replayEpoch.Add(time.Duration(marker.AtNS)).Add(-restartcheckpoint.DefaultMaxAge - time.Nanosecond)
				var encodeErr error
				candidate, encodeErr = restartcheckpoint.Encode(staleAt, binding, latestState)
				if encodeErr != nil {
					return Run{}, encodeErr
				}
			}
			if err := d.restoreCheckpoint(candidate, binding, zoneSpec, marker.AtNS); err != nil {
				// Corrupt, stale, missing, or incompatible state fails closed to the
				// same unknown/rebaseline path as production startup.
				if reconstructErr := d.reconstruct(); reconstructErr != nil {
					return Run{}, reconstructErr
				}
				latestCheckpoint = nil
				if fromPhase != "unknown" {
					d.recovery = append(d.recovery, RecoveryTransition{
						AtNS: marker.AtNS, From: fromPhase, To: "unknown", Reason: marker.Action,
					})
				}
			}
		default:
			return Run{}, fmt.Errorf("unsupported restart mode %q", restartMode)
		}
		// A crash restore (or its fail-closed reconstruct) changes the
		// projected state without being a semantic transition; resync the
		// signature so the next frame is not spuriously marked dirty.
		lastSignature = d.transitionSignature()
		result.Restarts = append(result.Restarts, RestartPoint{
			Marker: marker.Name, AtNS: marker.AtNS, Fault: marker.Action,
			Before: before, After: d.projection(),
		})
	}
	if dropNextObservation {
		return Run{}, fmt.Errorf("dropped_frame marker has no following observation")
	}
	result.Events = d.events
	result.Interactions = d.decisions
	result.Recovery = d.recovery
	if result.Events == nil {
		result.Events = []Event{}
	}
	if result.Interactions == nil {
		result.Interactions = []InteractionDecision{}
	}
	result.Terminal = d.projection()
	return result, nil
}

// Replay runs the trace once without process faults and once with the declared
// restart faults. "reset" models the historical process-local notifier;
// "checkpoint" uses the same integrity/binding/freshness envelope as production
// and materializes durable cuts the way the live writer does: the periodic
// cadence plus transition-triggered frame-boundary cuts.
func Replay(trace Trace, restartMode string) (Result, error) {
	return replayWithCuts(trace, restartMode, productionCuts)
}

// replayWithCuts exists so the checkpoint equivalence gate can replay
// the committed fixtures under a single cut materialization at a time. The
// CLI and every production caller go through Replay.
func replayWithCuts(trace Trace, restartMode string, cuts checkpointCuts) (Result, error) {
	if restartMode != "reset" && restartMode != "checkpoint" {
		return Result{}, fmt.Errorf("unsupported restart mode %q: want reset or checkpoint", restartMode)
	}
	configSHA := ProductionConfigSHA256()
	if trace.Header.ConfigSHA256 != configSHA {
		return Result{}, fmt.Errorf("trace config_sha256 %s does not match production %s", trace.Header.ConfigSHA256, configSHA)
	}
	baseline, err := run(trace, false, "ignore", cuts)
	if err != nil {
		return Result{}, err
	}
	faulted, err := run(trace, true, restartMode, cuts)
	if err != nil {
		return Result{}, err
	}
	comparison := compareRuns(baseline, faulted, trace.Header.Eligibility.Correctness)
	return Result{
		Schema: ResultSchema, CaseID: trace.Header.CaseID, ClipID: trace.Header.ClipID,
		TraceSHA256: trace.SHA256, SourceSHA256: trace.Header.SourceSHA256,
		ModelSHA256: trace.Header.ModelSHA256, ZoneSHA256: trace.Header.ZoneSpecSHA256,
		ConfigSHA256: configSHA, Cadence: trace.Header.Cadence,
		Eligibility: trace.Header.Eligibility, Limitations: trace.Header.Limitations,
		RestartMode: restartMode, Baseline: baseline, Faulted: faulted, Comparison: comparison,
	}, nil
}

func compareRuns(baseline, faulted Run, eligible bool) Comparison {
	missing, invented := eventDifference(baseline.Events, faulted.Events)
	duplicates := duplicateEventIDs(faulted.Events)
	comparison := Comparison{
		EventsEqual:        reflect.DeepEqual(baseline.Events, faulted.Events),
		InteractionsEqual:  reflect.DeepEqual(baseline.Interactions, faulted.Interactions),
		RecoveryEqual:      reflect.DeepEqual(baseline.Recovery, faulted.Recovery),
		TerminalEqual:      reflect.DeepEqual(baseline.Terminal, faulted.Terminal),
		InputHandlingEqual: processingCoverage(baseline.Coverage) == processingCoverage(faulted.Coverage),
		MissingEvents:      missing, InventedEvents: invented, DuplicateEventIDs: duplicates,
		TimingDrift: timingDrift(baseline.Events, faulted.Events),
	}
	comparison.CorrectnessGatePass = eligible && comparison.EventsEqual && comparison.InteractionsEqual && comparison.RecoveryEqual && comparison.TerminalEqual && comparison.InputHandlingEqual && len(duplicates) == 0
	return comparison
}

type comparableCoverage struct {
	Observations, Processed, FeedUnavailable, SceneInvalid                       int
	GlobalChange, GlobalChangeCooldown, DroppedFrameMarkers, DroppedObservations int
}

func processingCoverage(coverage Coverage) comparableCoverage {
	return comparableCoverage{
		Observations: coverage.Observations, Processed: coverage.Processed,
		FeedUnavailable: coverage.FeedUnavailable, SceneInvalid: coverage.SceneInvalid,
		GlobalChange: coverage.GlobalChange, GlobalChangeCooldown: coverage.GlobalChangeCooldown,
		DroppedFrameMarkers: coverage.DroppedFrameMarkers,
		DroppedObservations: coverage.DroppedObservations,
	}
}

func eventDifference(want, got []Event) ([]Event, []Event) {
	wantCounts, gotCounts := make(map[string]int), make(map[string]int)
	for _, event := range want {
		wantCounts[eventKey(event)]++
	}
	for _, event := range got {
		gotCounts[eventKey(event)]++
	}
	missing, invented := make([]Event, 0), make([]Event, 0)
	for _, event := range want {
		key := eventKey(event)
		if gotCounts[key] > 0 {
			gotCounts[key]--
		} else {
			missing = append(missing, event)
		}
	}
	for _, event := range got {
		key := eventKey(event)
		if wantCounts[key] > 0 {
			wantCounts[key]--
		} else {
			invented = append(invented, event)
		}
	}
	return missing, invented
}

func eventKey(event Event) string {
	payload, _ := json.Marshal(event)
	return string(payload)
}

func duplicateEventIDs(events []Event) []string {
	seen, duplicates := make(map[string]bool), make(map[string]bool)
	for _, event := range events {
		if event.EventID == "" {
			continue
		}
		if seen[event.EventID] {
			duplicates[event.EventID] = true
		}
		seen[event.EventID] = true
	}
	result := make([]string, 0, len(duplicates))
	for eventID := range duplicates {
		result = append(result, eventID)
	}
	sort.Strings(result)
	return result
}

func timingDrift(want, got []Event) []TimingDrift {
	type key struct{ stream, kind string }
	groupsWant, groupsGot := make(map[key][]Event), make(map[key][]Event)
	for _, event := range want {
		groupsWant[key{event.Stream, event.Kind}] = append(groupsWant[key{event.Stream, event.Kind}], event)
	}
	for _, event := range got {
		groupsGot[key{event.Stream, event.Kind}] = append(groupsGot[key{event.Stream, event.Kind}], event)
	}
	keys := make([]key, 0, len(groupsWant))
	for k := range groupsWant {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].stream == keys[j].stream {
			return keys[i].kind < keys[j].kind
		}
		return keys[i].stream < keys[j].stream
	})
	result := make([]TimingDrift, 0)
	for _, k := range keys {
		count := min(len(groupsWant[k]), len(groupsGot[k]))
		for i := 0; i < count; i++ {
			drift := groupsGot[k][i].AtNS - groupsWant[k][i].AtNS
			if drift != 0 {
				result = append(result, TimingDrift{Stream: k.stream, Kind: k.kind, Ordinal: i + 1, DriftNS: drift})
			}
		}
	}
	return result
}
