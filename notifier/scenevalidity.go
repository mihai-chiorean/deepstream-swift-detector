package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	ntfysink "github.com/mihai-chiorean/dwellfsm/sinks/ntfy"
	"github.com/mihai-chiorean/edgelink/eventfeed"
	observationclassifier "github.com/mihai-chiorean/swift-edge-vision/notifier/observation"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/restartstate"
)

const zoneSpecSchema = "swift-edge-vision.zone-spec/v1"

type zoneSpecAck = restartstate.ZoneSpecAck

type sceneValidityWire struct {
	Level              string      `json:"level"`
	Reason             string      `json:"reason"`
	ZoneSpec           zoneSpecAck `json:"zone_spec"`
	TranslationX       float64     `json:"translation_x_px"`
	TranslationY       float64     `json:"translation_y_px"`
	RotationDegrees    float64     `json:"rotation_degrees"`
	Scale              float64     `json:"scale"`
	ConfidentLandmarks int         `json:"confident_landmarks"`
	TotalLandmarks     int         `json:"total_landmarks"`
}

type sceneRegistrationTransform = observationclassifier.RegistrationTransform

type sceneGateSnapshot struct {
	Level        string      `json:"level"`
	Reason       string      `json:"reason"`
	ZoneSpec     zoneSpecAck `json:"zone_spec"`
	DetectorSpec zoneSpecAck `json:"detector_zone_spec"`
	UpdatedAt    time.Time   `json:"updated_at"`
}

type sceneNtfyEmitter func(context.Context, dwellfsm.Event) error

func newSceneNtfyEmitter(cfg config) sceneNtfyEmitter {
	client := ntfysink.NewClient(nil, strings.TrimRight(cfg.NtfyBaseURL, "/"), cfg.NtfyTopic, 5*time.Second)
	return func(ctx context.Context, e dwellfsm.Event) error {
		title := "Edge vision — camera alignment invalid"
		body := "Camera alignment cannot be verified — spatial alerts paused; review alignment in the dashboard"
		if e.Metadata["alert"] == "camera_scene_moved" {
			title = "Edge vision — camera moved"
			body = "Camera movement detected — automatic alignment is being verified; spatial alerts are temporarily paused"
		}
		_, err := client.Publish(ctx, ntfysink.Message{
			Title:    title,
			Body:     body,
			Priority: "high",
			Tags:     "warning,video_camera",
			Click:    clickURL(cfg.DashboardBaseURL, e.EventID),
		})
		return err
	}
}

var sceneStreamID = dwellfsm.StreamID{
	CameraID: "driveway", ZoneID: "camera-alignment", ObjectClass: "camera",
}

// sceneGate is the fail-closed boundary between detector registration and all
// notifier spatial state. spatialMu serializes frame processing with zone
// publication and the resulting FSM reset. mu separately protects status reads.
type sceneGate struct {
	log                   *slog.Logger
	bikeM                 *dwellfsm.Machine
	personM               *dwellfsm.Machine
	asymmetricShadow      *asymmetricEMAShadow
	observationRuntime    *motorcycleObservationRuntime
	person                *personAtBikeAlerter
	interaction           *interactionAlerter
	hub                   *eventfeed.Hub
	store                 historyStore
	emitter               sceneNtfyEmitter
	frozen                atomic.Bool
	invalidAnnounced      atomic.Bool
	physicalAnnounced     atomic.Bool
	configurationPending  atomic.Bool
	checkpointInvalidator func(string)
	checkpointAdmission   func(restartstate.AdmissionResolution)
	restoreCleanupPending atomic.Bool
	restoreAdmission      restartstate.Admission // internally synchronized; cleanup is coordinated by spatialMu
	spatialMu             sync.Mutex
	mu                    sync.Mutex
	snapshot              sceneGateSnapshot
}

func newSceneGate(
	log *slog.Logger,
	z *loadedZones,
	bikeM, personM *dwellfsm.Machine,
	person *personAtBikeAlerter,
	interaction *interactionAlerter,
	hub *eventfeed.Hub,
	store historyStore,
	emitter sceneNtfyEmitter,
) *sceneGate {
	g := &sceneGate{
		log: log, bikeM: bikeM, personM: personM, person: person, interaction: interaction,
		hub: hub, store: store, emitter: emitter,
		snapshot: sceneGateSnapshot{
			Level: "suspect", Reason: "awaiting_scene_validity",
			ZoneSpec: ackForZones(z), UpdatedAt: time.Now(),
		},
	}
	g.frozen.Store(true)
	return g
}

func ackForZones(z *loadedZones) zoneSpecAck {
	if z == nil {
		return zoneSpecAck{}
	}
	return zoneSpecAck{
		Schema: z.schema, Revision: z.revision,
		ContentSHA256: z.contentHash, CameraID: z.cameraID,
	}
}

func (g *sceneGate) allowFrame(z *loadedZones, validity *sceneValidityWire, now time.Time) (bool, sceneRegistrationTransform) {
	expected := ackForZones(z)
	reason := ""
	detector := zoneSpecAck{}
	exactAck := false
	if validity == nil {
		reason = "scene_validity_missing"
	} else {
		detector = validity.ZoneSpec
		exactAck = detector == expected
		switch {
		case validity.Level != "valid":
			reason = "detector_" + validity.Level + ":" + validity.Reason
		case !exactAck:
			reason = "zone_spec_ack_mismatch"
		case !isFinite(validity.TranslationX) || !isFinite(validity.TranslationY) ||
			!isFinite(validity.RotationDegrees) || !isFinite(validity.Scale) || validity.Scale <= 1e-9:
			reason = "invalid_registration_transform"
		}
	}
	configurationPending := g.configurationPending.Load()
	if configurationPending && exactAck {
		g.configurationPending.Store(false)
		configurationPending = false
		// A newly acknowledged spec starts a fresh physical-validity episode.
		// If that exact spec is itself invalid, it must notify rather than inherit
		// suppression from expected mismatch frames during propagation.
		if reason != "" {
			g.invalidAnnounced.Store(false)
		}
	}

	if reason != "" {
		rejectedRestore := g.rejectPendingCheckpoint()
		g.frozen.Store(true)
		first := !g.invalidAnnounced.Swap(true)
		physicalInvalid := validity != nil && validity.Level == "invalid" && exactAck
		firstPhysical := physicalInvalid && !g.physicalAnnounced.Swap(true)
		gateLevel := "invalid"
		if validity != nil && validity.Level == "suspect" && exactAck {
			gateLevel = "suspect"
		}
		g.setSnapshot(sceneGateSnapshot{
			Level: gateLevel, Reason: reason, ZoneSpec: expected,
			DetectorSpec: detector, UpdatedAt: now,
		})
		if first {
			g.invalidateCheckpoint("scene_invalid")
			g.resetSpatialState()
			g.restoreCleanupPending.Store(false)
			g.log.Warn("scene_invalid_spatial_alerts_paused", "reason", reason,
				"zone_revision", expected.Revision, "detector_revision", detector.Revision)
			if !physicalInvalid && !configurationPending {
				alert := "camera_scene_suspect"
				if validity == nil || !exactAck {
					alert = "camera_zone_sync_invalid"
				}
				g.emit(now, alert, reason, false)
			}
		} else if rejectedRestore {
			// Startup normally sees this as the first invalid frame. Keep the
			// rejection complete even if an invalid episode was already announced
			// before restore was invoked (for example, in a hot recovery test).
			g.invalidateCheckpoint("scene_invalid_before_restore_admission")
			g.resetSpatialState()
			g.restoreCleanupPending.Store(false)
		}
		// A probationary automatic-registration candidate is not evidence that the
		// camera moved. Keep its fail-closed pause and diagnostic event above, but
		// page only after the detector promotes exact-spec evidence to invalid.
		// This deliberately keeps the existing spatial reset: the candidate is
		// outside the safe transform band, so carrying zone-relative state across
		// it could produce an alert against the wrong geometry.
		if firstPhysical {
			g.emit(now, "camera_scene_moved", reason, true)
		}
		return false, sceneRegistrationTransform{}
	}

	if resolution := g.restoreAdmission.BeforeFrame(now); resolution.Outcome == restartstate.AdmissionExpired {
		g.restoreCleanupPending.Store(true)
		g.observeCheckpointAdmission(resolution)
		g.invalidateCheckpoint("checkpoint_expired_before_admission")
	}
	cleanedRejectedRestore := g.applyPendingRestoreCleanupLocked()

	restored := g.frozen.Swap(false)
	hadInvalidEpisode := g.invalidAnnounced.Swap(false)
	g.physicalAnnounced.Store(false)
	g.setSnapshot(sceneGateSnapshot{
		Level: "valid", Reason: validity.Reason, ZoneSpec: expected,
		DetectorSpec: detector, UpdatedAt: now,
	})
	if restored {
		// Both the invalid transition and recovery rebaseline. This frame then
		// seeds the fresh machines using the current registered geometry.
		if g.restoreAdmission.Pending() {
			// A fresh, config/ZoneSpec-bound checkpoint may cross only this exact
			// first-valid-frame boundary. Any invalid/mismatched frame above clears
			// the flag and follows the ordinary fail-closed rebaseline path.
			// Admission is consumed only after this frame updates all restored
			// temporal state; processSpatialFrame performs that second phase.
		} else if !cleanedRejectedRestore {
			g.resetSpatialState()
		}
		g.log.Info("scene_valid_spatial_alerts_resumed", "revision", expected.Revision,
			"translation_x_px", validity.TranslationX, "translation_y_px", validity.TranslationY)
		if hadInvalidEpisode {
			g.emit(now, "camera_scene_restored", validity.Reason, false)
		}
	}
	return true, sceneRegistrationTransform{
		TranslationX: validity.TranslationX, TranslationY: validity.TranslationY,
		RotationDegrees: validity.RotationDegrees, Scale: validity.Scale,
	}
}

// rejectSpatialFrame surfaces an upstream geometry contract violation through
// the same fail-closed health state as registration failures. It is called
// under spatialMu before any machine update, so the first bad frame atomically
// invalidates checkpoint continuity and rebaselines all spatial state.
func (g *sceneGate) rejectSpatialFrame(z *loadedZones, validity *sceneValidityWire, now time.Time, reason string) {
	expected := ackForZones(z)
	detector := zoneSpecAck{}
	if validity != nil {
		detector = validity.ZoneSpec
	}
	g.rejectPendingCheckpoint()
	g.frozen.Store(true)
	first := !g.invalidAnnounced.Swap(true)
	g.setSnapshot(sceneGateSnapshot{
		Level: "suspect", Reason: reason, ZoneSpec: expected,
		DetectorSpec: detector, UpdatedAt: now,
	})
	if first {
		g.invalidateCheckpoint(reason)
		g.resetSpatialState()
		g.restoreCleanupPending.Store(false)
		g.log.Warn("spatial_frame_rejected", "reason", reason, "zone_revision", expected.Revision)
	}
}

func (g *sceneGate) configurationReloaded(z *loadedZones, now time.Time) {
	g.spatialMu.Lock()
	defer g.spatialMu.Unlock()
	g.configurationReloadedLocked(z, now)
}

// configurationReloadedLocked requires spatialMu. Keeping zone publication and
// the reset in this same critical section prevents a frame from observing new
// geometry with dwell state accumulated under the old geometry.
func (g *sceneGate) configurationReloadedLocked(z *loadedZones, now time.Time) {
	g.rejectPendingCheckpoint()
	g.invalidateCheckpoint("zone_spec_reload")
	g.frozen.Store(true)
	g.invalidAnnounced.Store(false)
	g.physicalAnnounced.Store(false)
	g.configurationPending.Store(true)
	g.resetSpatialState()
	g.restoreCleanupPending.Store(false)
	g.setSnapshot(sceneGateSnapshot{
		Level: "suspect", Reason: "awaiting_detector_zone_spec_ack",
		ZoneSpec: ackForZones(z), UpdatedAt: now,
	})
}

func (g *sceneGate) adoptRestoredCheckpointLocked(savedAt time.Time, maxAge time.Duration) error {
	return g.restoreAdmission.Adopt(savedAt, maxAge)
}

// discardRestoredCheckpointOnFeedGap is used only during startup recovery. A
// feed outage before the first exact valid frame breaks continuity and must
// cancel the restored person timer as well as the ordinary machine/interaction
// rebaseline. Established runtime feed-gap behavior is otherwise unchanged.
func (g *sceneGate) discardRestoredCheckpointOnFeedGap() {
	if g.rejectPendingCheckpoint() {
		g.invalidateCheckpoint("feed_gap_before_restore_admission")
	}
	g.applyPendingRestoreCleanupLocked()
}

func (g *sceneGate) admitRestoredCheckpointAfterFrame(stateUpdated bool, now time.Time) {
	resolution := g.restoreAdmission.AdmitAfterFrame(stateUpdated, now)
	switch resolution.Outcome {
	case restartstate.AdmissionAdmitted:
		g.observeCheckpointAdmission(resolution)
		if g.person != nil {
			g.person.resumeRestoredTimer(now)
		}
	case restartstate.AdmissionExpired:
		// BeforeFrame performs the same check before state mutation. Keep this
		// defensive path fail-closed if a future caller supplies a later clock.
		g.restoreCleanupPending.Store(true)
		g.observeCheckpointAdmission(resolution)
		g.invalidateCheckpoint("checkpoint_expired_during_admission")
		g.applyPendingRestoreCleanupLocked()
	}
}

// rejectPendingCheckpoint is safe from feed-monitor goroutines: Admission has
// its own lock and cleanup is deferred behind spatialMu before another frame
// can update the machines.
func (g *sceneGate) rejectPendingCheckpoint() bool {
	resolution := g.restoreAdmission.Break()
	if resolution.Outcome != restartstate.AdmissionBroken {
		return false
	}
	g.restoreCleanupPending.Store(true)
	g.observeCheckpointAdmission(resolution)
	return true
}

func (g *sceneGate) applyPendingRestoreCleanupLocked() bool {
	if !g.restoreCleanupPending.Swap(false) {
		return false
	}
	g.resetSpatialState()
	return true
}

func (g *sceneGate) observeCheckpointAdmission(resolution restartstate.AdmissionResolution) {
	if resolution.Outcome != restartstate.AdmissionUnchanged && g.checkpointAdmission != nil {
		g.checkpointAdmission(resolution)
	}
}

func (g *sceneGate) invalidateCheckpoint(reason string) {
	if g.checkpointInvalidator != nil {
		g.checkpointInvalidator(reason)
	}
}

func (g *sceneGate) resetSpatialState() {
	if g.observationRuntime != nil {
		g.observationRuntime.Reset("scene_rebaseline", time.Now())
	} else if g.bikeM != nil {
		g.bikeM.Reset()
	}
	if g.personM != nil {
		g.personM.Reset()
	}
	if g.asymmetricShadow != nil {
		g.asymmetricShadow.Reset("scene_rebaseline", time.Now())
	}
	if g.person != nil {
		g.person.resetSpatialState()
	}
	if g.interaction != nil {
		g.interaction.resetSpatialState()
	}
}

func (g *sceneGate) setSnapshot(snapshot sceneGateSnapshot) {
	g.mu.Lock()
	g.snapshot = snapshot
	g.mu.Unlock()
}

func (g *sceneGate) status(z *loadedZones) sceneGateSnapshot {
	g.mu.Lock()
	snapshot := g.snapshot
	g.mu.Unlock()
	snapshot.ZoneSpec = ackForZones(z)
	return snapshot
}

func (g *sceneGate) isValid() bool { return !g.frozen.Load() }

func (g *sceneGate) emit(now time.Time, alert, reason string, push bool) {
	ev := dwellfsm.Event{
		At: now, StreamID: sceneStreamID, Kind: dwellfsm.EventAbsent,
		Metadata: map[string]string{"alert": alert, "reason": reason},
		EventID:  sceneStreamID.Key() + "#" + alert + "-" + strconv.FormatInt(now.UnixNano(), 10),
	}
	if g.hub != nil {
		g.hub.Publish(ev)
	}
	if g.store != nil {
		g.store.Append(ev)
	}
	if push && g.emitter != nil {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if err := g.emitter(ctx, ev); err != nil {
				g.log.Warn("scene validity ntfy failed", "err", err.Error())
			}
		}()
	}
}

type zoneAPI struct {
	log   *slog.Logger
	cfg   config
	zones *atomic.Pointer[loadedZones]
	scene *sceneGate
}

func (a *zoneAPI) register(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/zones/status", a.handleStatus)
	mux.HandleFunc("POST /api/zones/reload", a.handleReload)
}

func (a *zoneAPI) handleStatus(w http.ResponseWriter, _ *http.Request) {
	a.writeStatus(w, http.StatusOK, "")
}

func (a *zoneAPI) handleReload(w http.ResponseWriter, _ *http.Request) {
	outcome := reloadZonesForScene(a.log, a.cfg, a.zones, a.scene, time.Now())
	if outcome == reloadError {
		a.writeStatus(w, http.StatusBadRequest, "reload_rejected")
		return
	}
	a.writeStatus(w, http.StatusOK, "")
}

func (a *zoneAPI) writeStatus(w http.ResponseWriter, status int, errText string) {
	a.scene.spatialMu.Lock()
	defer a.scene.spatialMu.Unlock()
	z := a.zones.Load()
	payload := struct {
		ZoneSpec zoneSpecAck       `json:"zone_spec"`
		Scene    sceneGateSnapshot `json:"scene_validity"`
		Error    string            `json:"error,omitempty"`
	}{ZoneSpec: ackForZones(z), Scene: a.scene.status(z), Error: errText}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func sceneHealthReason(scene *sceneGate) string {
	if scene == nil {
		return "scene_gate_not_configured"
	}
	if !scene.isValid() {
		return "scene_invalid"
	}
	return ""
}

func sceneSummary(scene *sceneGate, z *loadedZones) string {
	if scene == nil {
		return ""
	}
	s := scene.status(z)
	return fmt.Sprintf("%s:%s", s.Level, s.Reason)
}
