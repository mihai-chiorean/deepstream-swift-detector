package main

import (
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

func TestMetricsHandler_ExportsBacklogAndOutcomes(t *testing.T) {
	store, err := newEventStore(filepath.Join(t.TempDir(), "events.jsonl"), testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	// Leave the writer stopped so the queue depth is deterministic.
	store.ch <- historyAppend{event: protocol.EventJSON{EventID: "queued"}}
	store.dropped.Store(3)

	now := time.Date(2026, 7, 30, 12, 0, 0, 0, time.UTC)
	metrics := &notifierMetrics{}
	metrics.setConfidenceMin(0.17)
	metrics.clipPinAttempts.Store(7)
	metrics.clipPinSuccess.Store(5)
	metrics.clipPinFailure.Store(2)
	metrics.clipPinInFlight.Store(1)
	metrics.descriptionSuccess.Store(4)
	metrics.descriptionRetry.Store(2)
	metrics.descriptionInvalid.Store(1)
	metrics.descriptionNotFound.Store(3)
	metrics.descriptionQueueFull.Store(1)
	metrics.descriptionUnavailable.Store(4)
	metrics.descriptionPersistFailure.Store(2)
	metrics.descriptionAttemptRetryable.Store(5)
	metrics.descriptionAttemptFailed.Store(1)
	metrics.descriptionManualRetrySuccess.Store(2)
	metrics.pendingScanErrors.Store(2)
	metrics.checkpointSaveSuccess.Store(8)
	metrics.checkpointSaveFailure.Store(1)
	metrics.checkpointRestoreSuccess.Store(1)
	metrics.checkpointRestoreStale.Store(2)
	metrics.checkpointRestoreRejected.Store(3)
	metrics.checkpointRecovered.Store(1)
	metrics.checkpointLastSavedNano.Store(now.Add(-time.Second).UnixNano())
	metrics.checkpointLoadedNano.Store(now.Add(-4 * time.Second).UnixNano())
	metrics.checkpointRecoveryPhase.Store(2)
	metrics.checkpointWriteLagNano.Store((25 * time.Millisecond).Nanoseconds())
	metrics.checkpointWriteLagMaxNano.Store((80 * time.Millisecond).Nanoseconds())
	metrics.checkpointWritePending.Store(1)
	metrics.mqttBufferDropped.Store(7)
	metrics.mqttStaleDropped.Store(3)
	metrics.observePending([]pendingDescription{
		{Event: protocol.EventJSON{EventID: "new"}, EnqueuedAt: now.Add(-time.Minute), Status: descriptionStatusPending},
		{Event: protocol.EventJSON{EventID: "old"}, EnqueuedAt: now.Add(-10 * time.Minute), Status: descriptionStatusRetryable},
	}, now)

	rec := httptest.NewRecorder()
	metricsHandler(metrics, store, nil, func() time.Time { return now })(rec, httptest.NewRequest("GET", "/metrics", nil))
	if rec.Code != 200 {
		t.Fatalf("status=%d, want 200", rec.Code)
	}
	if got := rec.Header().Get("Content-Type"); !strings.Contains(got, "version=0.0.4") {
		t.Fatalf("Content-Type=%q, want Prometheus text format", got)
	}
	for _, want := range []string{
		`sev_notifier_detector_confidence_floor{class="covered_motorcycle",class_id="0"} 0.1`,
		`sev_notifier_detector_confidence_floor{class="uncovered_motorcycle",class_id="1"} 0.45`,
		`sev_notifier_detector_confidence_floor{class="person",class_id="3"} 0.25`,
		"sev_notifier_confidence_extra_floor 0.17",
		"sev_notifier_history_queue_depth 1",
		"sev_notifier_history_queue_capacity 256",
		"sev_notifier_history_dropped_total 3",
		"sev_notifier_pending_descriptions 2",
		"sev_notifier_pending_description_oldest_age_seconds 600",
		`sev_notifier_description_queue_depth{state="pending"} 1`,
		`sev_notifier_description_queue_depth{state="retryable"} 1`,
		`sev_notifier_description_queue_oldest_age_seconds{state="pending"} 60`,
		`sev_notifier_description_queue_oldest_age_seconds{state="retryable"} 600`,
		"sev_notifier_clip_pin_attempts_total 7",
		"sev_notifier_clip_pin_success_total 5",
		"sev_notifier_clip_pin_failure_total 2",
		"sev_notifier_clip_pin_in_flight 1",
		`sev_notifier_description_amendments_total{outcome="retry"} 2`,
		`sev_notifier_description_amendments_total{outcome="queue_full"} 1`,
		`sev_notifier_description_amendments_total{outcome="unavailable"} 4`,
		`sev_notifier_description_amendments_total{outcome="persist_failure"} 2`,
		`sev_notifier_description_attempts_total{outcome="retryable"} 5`,
		`sev_notifier_description_attempts_total{outcome="failed"} 1`,
		`sev_notifier_description_manual_retries_total{outcome="success"} 2`,
		"sev_notifier_checkpoint_recovered 1",
		"sev_notifier_checkpoint_pending 0",
		"sev_notifier_checkpoint_loaded_age_seconds 4",
		"sev_notifier_checkpoint_recovery_phase 2",
		"sev_notifier_checkpoint_write_lag_seconds 0.025",
		"sev_notifier_checkpoint_write_lag_max_seconds 0.08",
		"sev_notifier_checkpoint_write_pending 1",
		`sev_notifier_checkpoint_saves_total{outcome="success"} 8`,
		`sev_notifier_checkpoint_saves_total{outcome="failure"} 1`,
		`sev_notifier_checkpoint_restores_total{outcome="success"} 1`,
		`sev_notifier_checkpoint_restores_total{outcome="stale"} 2`,
		`sev_notifier_checkpoint_restores_total{outcome="rejected"} 3`,
		`sev_notifier_mqtt_frames_dropped_total{reason="buffer_full"} 7`,
		`sev_notifier_mqtt_frames_dropped_total{reason="stale"} 3`,
	} {
		if !strings.Contains(rec.Body.String(), want) {
			t.Errorf("metrics body missing %q:\n%s", want, rec.Body.String())
		}
	}
}

func TestRefreshPendingMetrics_ExpiredWorkIsIdle(t *testing.T) {
	// Wall-clock now, not a fixed date: newEventStore rotates records older
	// than historyMaxAge against time.Now() at open, so a pinned calendar
	// date silently ages the seeds out of the store once real time passes it.
	now := time.Now().UTC()
	expired := alertRecord("expired", alertTamper, now.Add(-descriptionMaxAge-time.Hour), nil)
	store := newDrainingStore(t, []protocol.EventJSON{expired})
	metrics := &notifierMetrics{}

	refreshPendingMetrics(store, metrics, now)

	if got := metrics.pendingCount.Load(); got != 0 {
		t.Fatalf("pending count=%d, want 0 for expired work", got)
	}
	if got := metrics.pendingOldestAtNano.Load(); got != 0 {
		t.Fatalf("oldest timestamp=%d, want 0 while idle", got)
	}
	if got := metrics.pendingLastScanNano.Load(); got != now.UnixNano() {
		t.Fatalf("last scan=%d, want %d", got, now.UnixNano())
	}
}

func TestRefreshPendingMetrics_ClipAmendmentDoesNotResetQueueAge(t *testing.T) {
	// Wall-clock now for the same rotation reason as ExpiredWorkIsIdle above.
	now := time.Now().UTC()
	originalAt := now.Add(-6 * time.Hour)
	original := alertRecord("waiting", alertTamper, originalAt, nil)
	recentPin := protocol.EventJSON{
		EventID: "waiting",
		Kind:    protocol.KindPresent,
		At:      now.Add(-time.Minute).Format(time.RFC3339Nano),
		Metadata: map[string]string{
			clipMetaPinned: "true",
		},
	}
	store := newDrainingStore(t, []protocol.EventJSON{original, recentPin})
	metrics := &notifierMetrics{}

	refreshPendingMetrics(store, metrics, now)

	if got := metrics.pendingCount.Load(); got != 1 {
		t.Fatalf("pending count=%d, want 1", got)
	}
	if got := metrics.pendingOldestAtNano.Load(); got != originalAt.UnixNano() {
		t.Fatalf("oldest=%s, want original alert time %s", time.Unix(0, got), originalAt)
	}
	if got := ageSeconds(now, metrics.pendingOldestAtNano.Load()); got != (6 * time.Hour).Seconds() {
		t.Fatalf("oldest age=%v, want %v", got, (6 * time.Hour).Seconds())
	}
}

func TestAgeSeconds_ClampsMissingAndFutureTimestamps(t *testing.T) {
	now := time.Now()
	if got := ageSeconds(now, 0); got != 0 {
		t.Fatalf("missing timestamp age=%v, want 0", got)
	}
	if got := ageSeconds(now, now.Add(time.Minute).UnixNano()); got != 0 {
		t.Fatalf("future timestamp age=%v, want 0", got)
	}
}
