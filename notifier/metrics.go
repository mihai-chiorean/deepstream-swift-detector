package main

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"net/http"
	"sync/atomic"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	observationclassifier "github.com/mihai-chiorean/swift-edge-vision/notifier/observation"
)

const pendingMetricsRefreshInterval = 30 * time.Second

// notifierMetrics contains only atomics: recording an outcome must never wait,
// allocate, log, or perform I/O on the alert path.
type notifierMetrics struct {
	// confidenceMinBits is the immutable, effective optional notifier floor.
	// Atomic storage keeps the scrape path consistent with the rest of this
	// struct without adding a lock or a mutable global.
	confidenceMinBits atomic.Uint64

	clipPinAttempts atomic.Uint64
	clipPinSuccess  atomic.Uint64
	clipPinFailure  atomic.Uint64
	clipPinInFlight atomic.Int64

	descriptionSuccess                   atomic.Uint64
	descriptionRetry                     atomic.Uint64
	descriptionInvalid                   atomic.Uint64
	descriptionNotFound                  atomic.Uint64
	descriptionQueueFull                 atomic.Uint64
	descriptionUnavailable               atomic.Uint64
	descriptionPersistFailure            atomic.Uint64
	descriptionAttemptRetryable          atomic.Uint64
	descriptionAttemptFailed             atomic.Uint64
	descriptionAttemptInvalid            atomic.Uint64
	descriptionAttemptNotFound           atomic.Uint64
	descriptionAttemptPersistFailure     atomic.Uint64
	descriptionManualRetrySuccess        atomic.Uint64
	descriptionManualRetryInvalid        atomic.Uint64
	descriptionManualRetryNotFound       atomic.Uint64
	descriptionManualRetryPersistFailure atomic.Uint64

	pendingCount             atomic.Int64
	pendingOldestAtNano      atomic.Int64
	pendingNewCount          atomic.Int64
	pendingNewOldestAtNano   atomic.Int64
	pendingRetryableCount    atomic.Int64
	pendingRetryOldestAtNano atomic.Int64
	pendingLastScanNano      atomic.Int64
	pendingScanErrors        atomic.Uint64

	checkpointSaveSuccess         atomic.Uint64
	checkpointSaveFailure         atomic.Uint64
	checkpointRestoreSuccess      atomic.Uint64
	checkpointRestoreMissing      atomic.Uint64
	checkpointRestoreStale        atomic.Uint64
	checkpointRestoreCorrupt      atomic.Uint64
	checkpointRestoreIncompatible atomic.Uint64
	checkpointRestoreRejected     atomic.Uint64
	checkpointPending             atomic.Int64
	checkpointRecovered           atomic.Int64
	checkpointLastSavedNano       atomic.Int64
	checkpointLoadedNano          atomic.Int64
	checkpointRecoveryPhase       atomic.Int64
	// Checkpoint write lag: capture time → fsync completion for
	// durable checkpoint writes. The async transition path makes this the
	// honest measure of the crash-loss window; the Stage 4 gate bounds it.
	checkpointWriteLagNano    atomic.Int64 // gauge: most recent write
	checkpointWriteLagMaxNano atomic.Int64 // gauge: maximum since process start
	checkpointWritePending    atomic.Int64 // gauge: dirty, captured, or in-flight semantic write

	// Frame-clock health (frameClock in main.go). The machines run on the
	// detector's emit timestamp, not delivery time; these counters surface
	// every frame where that contract needed a repair, plus transport loss
	// made visible by frame-number continuity.
	frameTimestampFallback atomic.Uint64 // timestampMs missing/implausible; arrival time used
	frameTimestampClamped  atomic.Uint64 // timestampMs went backwards; clamped to last seen
	frameGaps              atomic.Uint64 // frame-number discontinuities observed
	framesMissed           atomic.Uint64 // frames the detector emitted that never arrived
	detectorRestarts       atomic.Uint64 // frame-number regressions (detector pipeline rebuilds)

	// MQTT ingest transport (mqtt.go). The frame-clock
	// metrics above sit below the transport and are shared with SSE.
	mqttConnected     atomic.Int64  // gauge: 1 while the broker session is up
	mqttMessages      atomic.Uint64 // detections-topic messages delivered from the bounded buffer to ingest policy
	mqttReconnects    atomic.Uint64 // broker sessions that ended and re-entered the dial loop
	mqttBufferDropped atomic.Uint64 // older detections evicted by the bounded newest-wins buffer
	mqttStaleDropped  atomic.Uint64 // detections rejected because detector emit time was too old

	// SQLite history backend (historydb.go). Always exported so the
	// jsonl backend is distinguishable (all zeros) from missing instrumentation.
	historyAlertOverflow atomic.Int64  // gauge: alert-class records admitted but not yet durably resolved (queue/overflow/in-flight/held)
	historyDBWriteErrors atomic.Uint64 // failed batch-commit transactions
	historyDBReadErrors  atomic.Uint64 // failed serving-path queries
	historyDBBytes       atomic.Int64  // gauge: db + WAL bytes on disk, sampled by the 30 s refresher
	historyJournalRows   atomic.Int64  // gauge: amendments rows, sampled by the 30 s refresher (-1: count failed)

	// Motorcycle observation classifier. Fixed reason cardinality;
	// recording a frame is one atomic increment with no label allocation.
	observationClassifierEnabled   atomic.Int64
	observationMode                atomic.Int64 // 0 off, 1 shadow, 2 active
	observationDecisionCounts      [observationclassifier.ReasonCount]atomic.Uint64
	observationTrustResets         atomic.Uint64
	observationLegacyEvents        [3]atomic.Uint64
	observationCandidateEvents     [3]atomic.Uint64
	observationLegacyOnlyEvents    [3]atomic.Uint64
	observationCandidateOnlyEvents [3]atomic.Uint64
	observationStateDisagreement   atomic.Int64
	observationCandidateEvidence   atomic.Int64 // -1 unseen, 0 known, 1 unknown
	observationUnknownSinceNano    atomic.Int64
	observationUnknownCount        atomic.Uint64
	observationKnownRecoveries     atomic.Uint64
	observationGoneLatencyNano     atomic.Int64
}

func (m *notifierMetrics) observeClassifierDecision(decision observationclassifier.Decision) {
	if m == nil {
		return
	}
	index := int(decision.Reason)
	if index < 0 || index >= len(m.observationDecisionCounts) {
		index = int(observationclassifier.ReasonMalformed)
	}
	m.observationDecisionCounts[index].Add(1)
	if decision.Validity == observationclassifier.Unknown {
		m.observationUnknownCount.Add(1)
	}
	if decision.TrustReset {
		m.observationTrustResets.Add(1)
	}
}

func (m *notifierMetrics) setObservationMode(mode string) {
	if m == nil {
		return
	}
	value := int64(0)
	if mode == motorcycleObservationModeShadow {
		value = 1
	} else if mode == motorcycleObservationModeActive {
		value = 2
	}
	m.observationMode.Store(value)
	if value == 0 {
		m.observationCandidateEvidence.Store(-1)
	}
}

func (m *notifierMetrics) resetObservationGauges() {
	if m == nil {
		return
	}
	m.observationStateDisagreement.Store(0)
	m.observationCandidateEvidence.Store(-1)
	m.observationUnknownSinceNano.Store(0)
	m.observationGoneLatencyNano.Store(0)
}

func (m *notifierMetrics) observeObservationState(status dwellfsm.MachineStatus, disagreement bool, goneLatency time.Duration) {
	if m == nil {
		return
	}
	m.observationStateDisagreement.Store(int64(boolMetric(disagreement)))
	evidence := int64(-1)
	if status.Evidence == dwellfsm.EvidenceKnown {
		evidence = 0
	} else if status.Evidence == dwellfsm.EvidenceUnknown {
		evidence = 1
	}
	m.observationCandidateEvidence.Store(evidence)
	unknownSince := int64(0)
	if !status.UnknownSince.IsZero() {
		unknownSince = status.UnknownSince.UnixNano()
	}
	m.observationUnknownSinceNano.Store(unknownSince)
	m.observationGoneLatencyNano.Store(int64(goneLatency))
}

func (m *notifierMetrics) setConfidenceMin(value float64) {
	if m != nil {
		m.confidenceMinBits.Store(math.Float64bits(value))
	}
}

func (m *notifierMetrics) confidenceMin() float64 {
	if m == nil {
		return defaultConfidenceMin
	}
	return math.Float64frombits(m.confidenceMinBits.Load())
}

// observePending caches the result of the derived persistent work-queue scan.
// Unparseable timestamps do not make the queue disappear: count remains exact,
// while oldest age stays zero until at least one timestamp can be interpreted.
func (m *notifierMetrics) observePending(events []pendingDescription, now time.Time) {
	if m == nil {
		return
	}
	var oldest, pendingOldest, retryableOldest time.Time
	var pendingCount, retryableCount int64
	for _, pending := range events {
		if !pending.EnqueuedAt.IsZero() && (oldest.IsZero() || pending.EnqueuedAt.Before(oldest)) {
			oldest = pending.EnqueuedAt
		}
		switch pending.Status {
		case descriptionStatusRetryable:
			retryableCount++
			if !pending.EnqueuedAt.IsZero() && (retryableOldest.IsZero() || pending.EnqueuedAt.Before(retryableOldest)) {
				retryableOldest = pending.EnqueuedAt
			}
		default:
			pendingCount++
			if !pending.EnqueuedAt.IsZero() && (pendingOldest.IsZero() || pending.EnqueuedAt.Before(pendingOldest)) {
				pendingOldest = pending.EnqueuedAt
			}
		}
	}
	toNano := func(value time.Time) int64 {
		if value.IsZero() {
			return 0
		}
		return value.UnixNano()
	}
	m.pendingCount.Store(int64(len(events)))
	m.pendingOldestAtNano.Store(toNano(oldest))
	m.pendingNewCount.Store(pendingCount)
	m.pendingNewOldestAtNano.Store(toNano(pendingOldest))
	m.pendingRetryableCount.Store(retryableCount)
	m.pendingRetryOldestAtNano.Store(toNano(retryableOldest))
	m.pendingLastScanNano.Store(now.UnixNano())
}

func (m *notifierMetrics) observePendingError() {
	if m != nil {
		m.pendingScanErrors.Add(1)
	}
}

// refreshPendingMetrics folds durable history away from the alert path. The
// history file is retention-bounded, and a scan failure preserves the last good
// snapshot while incrementing an explicit error counter.
func refreshPendingMetrics(store historyStore, metrics *notifierMetrics, now time.Time) {
	if store == nil || metrics == nil {
		return
	}
	events, err := store.pendingDescriptionStates(now.Add(-descriptionMaxAge))
	if err != nil {
		metrics.observePendingError()
		return
	}
	metrics.observePending(events, now)
	// SQLite footprint sampling lives here — the ticker path that already does
	// database I/O — so the /metrics scrape handler stays atomic-loads-only
	// and Prometheus can never contend with or stall history serving.
	if ss, ok := store.(interface{ storageStats() (int64, int64) }); ok {
		dbBytes, journalRows := ss.storageStats()
		metrics.historyDBBytes.Store(dbBytes)
		metrics.historyJournalRows.Store(journalRows)
	}
}

func runPendingMetrics(ctx context.Context, store historyStore, metrics *notifierMetrics, interval time.Duration) {
	if store == nil || metrics == nil {
		return
	}
	if interval <= 0 {
		interval = pendingMetricsRefreshInterval
	}
	refreshPendingMetrics(store, metrics, time.Now())
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-ticker.C:
			refreshPendingMetrics(store, metrics, now)
		}
	}
}

// metricsHandler renders Prometheus' text exposition format using atomic loads
// only. A scrape cannot contend with the notifier's FSM, network push, clip
// workers, or history writer.
func metricsHandler(metrics *notifierMetrics, store historyStore, asymmetricShadow *asymmetricEMAShadow, now func() time.Time) http.HandlerFunc {
	if now == nil {
		now = time.Now
	}
	return func(w http.ResponseWriter, _ *http.Request) {
		var queueDepth, queueCapacity uint64
		var historyDropped uint64
		if store != nil {
			queueDepth, queueCapacity, historyDropped = store.queueMetrics()
		}

		var (
			clipAttempts, clipSuccess, clipFailure                   uint64
			clipInFlight                                             int64
			descSuccess, descRetry, descInvalid, descNotFound        uint64
			descQueueFull, descUnavailable, descPersistFailure       uint64
			descAttemptRetryable, descAttemptFailed                  uint64
			descAttemptInvalid, descAttemptNotFound                  uint64
			descAttemptPersistFailure                                uint64
			descManualRetrySuccess, descManualRetryInvalid           uint64
			descManualRetryNotFound, descManualRetryPersistFailure   uint64
			pendingScanErrors                                        uint64
			pendingCount, pendingOldestAtNano, pendingLastScanAtNano int64
			pendingNewCount, pendingNewOldestAtNano                  int64
			pendingRetryableCount, pendingRetryOldestAtNano          int64
			checkpointSaveSuccess, checkpointSaveFailure             uint64
			checkpointRestoreSuccess, checkpointRestoreMissing       uint64
			checkpointRestoreStale, checkpointRestoreCorrupt         uint64
			checkpointRestoreIncompatible, checkpointRestoreRejected uint64
			checkpointPending, checkpointRecovered                   int64
			checkpointLastSavedNano                                  int64
			checkpointLoadedNano, checkpointRecoveryPhase            int64
			checkpointWriteLagNano, checkpointWriteLagMaxNano        int64
			checkpointWritePending                                   int64
			frameTimestampFallback, frameTimestampClamped            uint64
			frameGaps, framesMissed, detectorRestarts                uint64
			mqttConnected                                            int64
			mqttMessages, mqttReconnects                             uint64
			mqttBufferDropped, mqttStaleDropped                      uint64
			historyAlertOverflow                                     int64
			historyDBWriteErrors, historyDBReadErrors                uint64
			historyDBBytes, historyJournalRows                       int64
		)
		if metrics != nil {
			clipAttempts = metrics.clipPinAttempts.Load()
			clipSuccess = metrics.clipPinSuccess.Load()
			clipFailure = metrics.clipPinFailure.Load()
			clipInFlight = metrics.clipPinInFlight.Load()
			descSuccess = metrics.descriptionSuccess.Load()
			descRetry = metrics.descriptionRetry.Load()
			descInvalid = metrics.descriptionInvalid.Load()
			descNotFound = metrics.descriptionNotFound.Load()
			descQueueFull = metrics.descriptionQueueFull.Load()
			descUnavailable = metrics.descriptionUnavailable.Load()
			descPersistFailure = metrics.descriptionPersistFailure.Load()
			descAttemptRetryable = metrics.descriptionAttemptRetryable.Load()
			descAttemptFailed = metrics.descriptionAttemptFailed.Load()
			descAttemptInvalid = metrics.descriptionAttemptInvalid.Load()
			descAttemptNotFound = metrics.descriptionAttemptNotFound.Load()
			descAttemptPersistFailure = metrics.descriptionAttemptPersistFailure.Load()
			descManualRetrySuccess = metrics.descriptionManualRetrySuccess.Load()
			descManualRetryInvalid = metrics.descriptionManualRetryInvalid.Load()
			descManualRetryNotFound = metrics.descriptionManualRetryNotFound.Load()
			descManualRetryPersistFailure = metrics.descriptionManualRetryPersistFailure.Load()
			pendingCount = metrics.pendingCount.Load()
			pendingOldestAtNano = metrics.pendingOldestAtNano.Load()
			pendingNewCount = metrics.pendingNewCount.Load()
			pendingNewOldestAtNano = metrics.pendingNewOldestAtNano.Load()
			pendingRetryableCount = metrics.pendingRetryableCount.Load()
			pendingRetryOldestAtNano = metrics.pendingRetryOldestAtNano.Load()
			pendingLastScanAtNano = metrics.pendingLastScanNano.Load()
			pendingScanErrors = metrics.pendingScanErrors.Load()
			checkpointSaveSuccess = metrics.checkpointSaveSuccess.Load()
			checkpointSaveFailure = metrics.checkpointSaveFailure.Load()
			checkpointRestoreSuccess = metrics.checkpointRestoreSuccess.Load()
			checkpointRestoreMissing = metrics.checkpointRestoreMissing.Load()
			checkpointRestoreStale = metrics.checkpointRestoreStale.Load()
			checkpointRestoreCorrupt = metrics.checkpointRestoreCorrupt.Load()
			checkpointRestoreIncompatible = metrics.checkpointRestoreIncompatible.Load()
			checkpointRestoreRejected = metrics.checkpointRestoreRejected.Load()
			checkpointPending = metrics.checkpointPending.Load()
			checkpointRecovered = metrics.checkpointRecovered.Load()
			checkpointLastSavedNano = metrics.checkpointLastSavedNano.Load()
			checkpointLoadedNano = metrics.checkpointLoadedNano.Load()
			checkpointRecoveryPhase = metrics.checkpointRecoveryPhase.Load()
			checkpointWriteLagNano = metrics.checkpointWriteLagNano.Load()
			checkpointWriteLagMaxNano = metrics.checkpointWriteLagMaxNano.Load()
			checkpointWritePending = metrics.checkpointWritePending.Load()
			frameTimestampFallback = metrics.frameTimestampFallback.Load()
			frameTimestampClamped = metrics.frameTimestampClamped.Load()
			frameGaps = metrics.frameGaps.Load()
			framesMissed = metrics.framesMissed.Load()
			detectorRestarts = metrics.detectorRestarts.Load()
			mqttConnected = metrics.mqttConnected.Load()
			mqttMessages = metrics.mqttMessages.Load()
			mqttReconnects = metrics.mqttReconnects.Load()
			mqttBufferDropped = metrics.mqttBufferDropped.Load()
			mqttStaleDropped = metrics.mqttStaleDropped.Load()
			historyAlertOverflow = metrics.historyAlertOverflow.Load()
			historyDBWriteErrors = metrics.historyDBWriteErrors.Load()
			historyDBReadErrors = metrics.historyDBReadErrors.Load()
			historyDBBytes = metrics.historyDBBytes.Load()
			historyJournalRows = metrics.historyJournalRows.Load()
		}

		scrapeAt := now()
		oldestAge := ageSeconds(scrapeAt, pendingOldestAtNano)
		pendingNewOldestAge := ageSeconds(scrapeAt, pendingNewOldestAtNano)
		pendingRetryOldestAge := ageSeconds(scrapeAt, pendingRetryOldestAtNano)
		lastScanAt := float64(pendingLastScanAtNano) / float64(time.Second)

		var out bytes.Buffer
		// Fixed-cardinality evidence for the confidence ownership boundary. These
		// detector floors are informational only; the notifier applies only the
		// separately exported optional extra floor.
		fmt.Fprint(&out, "# HELP sev_notifier_detector_confidence_floor Detector-owned nvinfer confidence floor for each class consumed by the notifier.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_detector_confidence_floor gauge\n")
		fmt.Fprintf(&out, "sev_notifier_detector_confidence_floor{class=\"covered_motorcycle\",class_id=\"%d\"} %g\n", classCoveredMotorcycle, detectorCoveredMotorcycleConfidenceMin)
		fmt.Fprintf(&out, "sev_notifier_detector_confidence_floor{class=\"uncovered_motorcycle\",class_id=\"%d\"} %g\n", classUncoveredMotorcycle, detectorUncoveredMotorcycleConfidenceMin)
		fmt.Fprintf(&out, "sev_notifier_detector_confidence_floor{class=\"person\",class_id=\"%d\"} %g\n", classPerson, detectorPersonConfidenceMin)
		fmt.Fprint(&out, "# HELP sev_notifier_confidence_extra_floor Optional global confidence floor applied after detector admission.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_confidence_extra_floor gauge\n")
		fmt.Fprintf(&out, "sev_notifier_confidence_extra_floor %g\n", metrics.confidenceMin())
		writeMetric := func(help, typ, name string, value any) {
			fmt.Fprintf(&out, "# HELP %s %s\n# TYPE %s %s\n%s %v\n", name, help, name, typ, name, value)
		}
		writeMetric("Current records waiting for the durable history writer.", "gauge", "sev_notifier_history_queue_depth", queueDepth)
		writeMetric("Maximum records accepted by the durable history writer queue.", "gauge", "sev_notifier_history_queue_capacity", queueCapacity)
		writeMetric("Records shed because the durable history writer queue was full.", "counter", "sev_notifier_history_dropped_total", historyDropped)
		writeMetric("Alert events still waiting for a video description.", "gauge", "sev_notifier_pending_descriptions", pendingCount)
		writeMetric("Age in seconds of the oldest pending description; zero when idle or no parseable timestamp exists.", "gauge", "sev_notifier_pending_description_oldest_age_seconds", oldestAge)
		fmt.Fprint(&out, "# HELP sev_notifier_description_queue_depth Actionable description jobs by durable state.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_description_queue_depth gauge\n")
		fmt.Fprintf(&out, "sev_notifier_description_queue_depth{state=\"pending\"} %d\n", pendingNewCount)
		fmt.Fprintf(&out, "sev_notifier_description_queue_depth{state=\"retryable\"} %d\n", pendingRetryableCount)
		fmt.Fprint(&out, "# HELP sev_notifier_description_queue_oldest_age_seconds Oldest actionable description-job age by durable state.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_description_queue_oldest_age_seconds gauge\n")
		fmt.Fprintf(&out, "sev_notifier_description_queue_oldest_age_seconds{state=\"pending\"} %g\n", pendingNewOldestAge)
		fmt.Fprintf(&out, "sev_notifier_description_queue_oldest_age_seconds{state=\"retryable\"} %g\n", pendingRetryOldestAge)
		writeMetric("Unix timestamp of the last successful pending-description scan; zero before the first successful scan.", "gauge", "sev_notifier_pending_description_last_scan_timestamp_seconds", lastScanAt)
		writeMetric("Failed pending-description history scans.", "counter", "sev_notifier_pending_description_scan_errors_total", pendingScanErrors)
		writeMetric("Clip pin jobs requested while pinning is enabled.", "counter", "sev_notifier_clip_pin_attempts_total", clipAttempts)
		writeMetric("Clip pin jobs that materialized a validated clip.", "counter", "sev_notifier_clip_pin_success_total", clipSuccess)
		writeMetric("Clip pin jobs that failed validation, timed out, were cancelled, or were shed.", "counter", "sev_notifier_clip_pin_failure_total", clipFailure)
		writeMetric("Clip pin jobs currently running.", "gauge", "sev_notifier_clip_pin_in_flight", clipInFlight)
		writeMetric("Whether startup loaded a checkpoint that is still waiting for a current valid frame and final freshness check.", "gauge", "sev_notifier_checkpoint_pending", checkpointPending)
		writeMetric("Whether startup fully admitted a fresh integrity/config/ZoneSpec-bound checkpoint.", "gauge", "sev_notifier_checkpoint_recovered", checkpointRecovered)
		writeMetric("Unix timestamp of the last successful atomic state checkpoint.", "gauge", "sev_notifier_checkpoint_last_saved_timestamp_seconds", float64(checkpointLastSavedNano)/float64(time.Second))
		writeMetric("Capture-to-fsync latency in seconds of the most recent durable checkpoint write.", "gauge", "sev_notifier_checkpoint_write_lag_seconds", float64(checkpointWriteLagNano)/float64(time.Second))
		writeMetric("Maximum capture-to-fsync checkpoint write latency in seconds since process start.", "gauge", "sev_notifier_checkpoint_write_lag_max_seconds", float64(checkpointWriteLagMaxNano)/float64(time.Second))
		writeMetric("Whether semantic checkpoint work remains dirty, captured, or in flight.", "gauge", "sev_notifier_checkpoint_write_pending", checkpointWritePending)
		writeMetric("Age in seconds of the checkpoint admitted at startup; zero when none was admitted.", "gauge", "sev_notifier_checkpoint_loaded_age_seconds", ageSeconds(scrapeAt, checkpointLoadedNano))
		writeMetric("Admitted interaction recovery readiness: 0 none/unknown, 1 baselining, 2 known.", "gauge", "sev_notifier_checkpoint_recovery_phase", checkpointRecoveryPhase)
		writeMetric("Frames whose detector timestamp was missing or implausible; arrival time was used instead.", "counter", "sev_notifier_frame_timestamp_fallback_total", frameTimestampFallback)
		writeMetric("Frames whose detector timestamp went backwards and was clamped to the last accepted timestamp.", "counter", "sev_notifier_frame_timestamp_clamped_total", frameTimestampClamped)
		writeMetric("Frame-number discontinuities observed on the detections stream.", "counter", "sev_notifier_frame_gaps_total", frameGaps)
		writeMetric("Frames the detector emitted that the notifier never received (sum of gap sizes).", "counter", "sev_notifier_frames_missed_total", framesMissed)
		writeMetric("Frame-number regressions, indicating detector pipeline rebuilds.", "counter", "sev_notifier_detector_restarts_total", detectorRestarts)
		writeMetric("Whether the MQTT detections broker session is up; always 0 on the SSE transport.", "gauge", "sev_notifier_mqtt_connected", mqttConnected)
		writeMetric("Messages delivered from the bounded MQTT detections buffer to ingest policy.", "counter", "sev_notifier_mqtt_messages_total", mqttMessages)
		writeMetric("MQTT broker sessions that ended and re-entered the reconnect loop.", "counter", "sev_notifier_mqtt_reconnects_total", mqttReconnects)
		fmt.Fprint(&out, "# HELP sev_notifier_mqtt_frames_dropped_total MQTT detection frames deliberately dropped to preserve bounded newest-wins processing.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_mqtt_frames_dropped_total counter\n")
		fmt.Fprintf(&out, "sev_notifier_mqtt_frames_dropped_total{reason=\"buffer_full\"} %d\n", mqttBufferDropped)
		fmt.Fprintf(&out, "sev_notifier_mqtt_frames_dropped_total{reason=\"stale\"} %d\n", mqttStaleDropped)
		writeMetric("Alert-class records admitted but not yet durably resolved (queued, overflowed, in a blocked in-flight commit, or held for retry); always 0 on the jsonl backend.", "gauge", "sev_notifier_history_alert_overflow", historyAlertOverflow)
		fmt.Fprint(&out, "# HELP sev_notifier_history_db_errors_total SQLite history backend failures by operation; always 0 on the jsonl backend.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_history_db_errors_total counter\n")
		fmt.Fprintf(&out, "sev_notifier_history_db_errors_total{op=\"write\"} %d\n", historyDBWriteErrors)
		fmt.Fprintf(&out, "sev_notifier_history_db_errors_total{op=\"read\"} %d\n", historyDBReadErrors)
		// SQLite footprint monitors (review follow-up: the 10k cap bounds
		// folded events, not journal/WAL bytes — these gauges watch that).
		// Values are SAMPLED by the 30 s metrics refresher, never queried
		// here: the scrape path stays atomic-loads-only.
		writeMetric("Bytes on disk for the history database plus its WAL sidecar; sampled every 30 s, 0 on the jsonl backend.", "gauge", "sev_notifier_history_db_bytes", historyDBBytes)
		writeMetric("Rows in the amendments journal; sampled every 30 s, 0 on the jsonl backend, -1 when the count query fails.", "gauge", "sev_notifier_history_journal_rows", historyJournalRows)
		observationEnabled, observationModeValue := int64(0), int64(0)
		observationMode := motorcycleObservationModeOff
		candidateEvidence, observationDisagreement := int64(-1), int64(0)
		var unknownSinceNano, goneLatencyNano int64
		var trustResets, unknownCount, knownRecoveries uint64
		if metrics != nil {
			observationEnabled = metrics.observationClassifierEnabled.Load()
			observationModeValue = metrics.observationMode.Load()
			candidateEvidence = metrics.observationCandidateEvidence.Load()
			observationDisagreement = metrics.observationStateDisagreement.Load()
			unknownSinceNano = metrics.observationUnknownSinceNano.Load()
			goneLatencyNano = metrics.observationGoneLatencyNano.Load()
			trustResets = metrics.observationTrustResets.Load()
			unknownCount = metrics.observationUnknownCount.Load()
			knownRecoveries = metrics.observationKnownRecoveries.Load()
		}
		if observationModeValue == 1 {
			observationMode = motorcycleObservationModeShadow
		} else if observationModeValue == 2 {
			observationMode = motorcycleObservationModeActive
		}
		observationShadowEnabled := int64(0)
		if observationMode == motorcycleObservationModeShadow {
			observationShadowEnabled = 1
		}
		writeMetric("Whether the motorcycle evidence classifier is running in non-authoritative shadow mode.", "gauge", "sev_notifier_motorcycle_observation_shadow_enabled", observationShadowEnabled)
		fmt.Fprint(&out, "# HELP sev_notifier_motorcycle_observation_mode_info Selected motorcycle observation authority mode.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_motorcycle_observation_mode_info gauge\n")
		policy := ""
		if observationEnabled != 0 {
			policy = motorcycleObservationPolicy
		}
		fmt.Fprintf(&out, "sev_notifier_motorcycle_observation_mode_info{mode=%q,policy=%q} 1\n", observationMode, policy)
		fmt.Fprint(&out, "# HELP sev_notifier_motorcycle_observation_decisions_total Classifier decisions by bounded validity and reason.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_motorcycle_observation_decisions_total counter\n")
		for _, reason := range observationclassifier.Reasons() {
			var count uint64
			if metrics != nil {
				count = metrics.observationDecisionCounts[int(reason)].Load()
			}
			fmt.Fprintf(&out, "sev_notifier_motorcycle_observation_decisions_total{validity=%q,reason=%q} %d\n", reason.Validity().String(), reason.String(), count)
		}
		writeMetric("Classifier decisions that invalidated previously trusted motorcycle identity or geometry.", "counter", "sev_notifier_motorcycle_observation_trust_resets_total", trustResets)
		writeMetric("Whether legacy and candidate motorcycle truth states currently disagree.", "gauge", "sev_notifier_motorcycle_observation_state_disagreement", observationDisagreement)
		writeMetric("Candidate evidence status: -1 unseen, 0 known, 1 unknown.", "gauge", "sev_notifier_motorcycle_observation_candidate_evidence", candidateEvidence)
		writeMetric("Current candidate UNKNOWN duration in seconds; zero while evidence is known or unseen.", "gauge", "sev_notifier_motorcycle_observation_unknown_duration_seconds", ageSeconds(scrapeAt, unknownSinceNano))
		writeMetric("Classifier UNKNOWN decisions since process start.", "counter", "sev_notifier_motorcycle_observation_unknown_total", unknownCount)
		writeMetric("Candidate transitions from UNKNOWN back to Known evidence since process start.", "counter", "sev_notifier_motorcycle_observation_known_recoveries_total", knownRecoveries)
		writeMetric("Wall-clock seconds from the candidate ABSENT edge to its most recent GONE event.", "gauge", "sev_notifier_motorcycle_observation_candidate_gone_latency_seconds", float64(goneLatencyNano)/float64(time.Second))
		fmt.Fprint(&out, "# HELP sev_notifier_motorcycle_observation_events_total Bike-machine lifecycle events by lane.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_motorcycle_observation_events_total counter\n")
		fmt.Fprint(&out, "# HELP sev_notifier_motorcycle_observation_event_disagreements_total Per-frame event-kind deltas between legacy and candidate lanes.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_motorcycle_observation_event_disagreements_total counter\n")
		for kind := dwellfsm.EventPresent; kind <= dwellfsm.EventGone; kind++ {
			var legacyEvents, candidateEvents, legacyOnly, candidateOnly uint64
			if metrics != nil {
				legacyEvents = metrics.observationLegacyEvents[kind].Load()
				candidateEvents = metrics.observationCandidateEvents[kind].Load()
				legacyOnly = metrics.observationLegacyOnlyEvents[kind].Load()
				candidateOnly = metrics.observationCandidateOnlyEvents[kind].Load()
			}
			fmt.Fprintf(&out, "sev_notifier_motorcycle_observation_events_total{lane=\"legacy\",kind=%q} %d\n", kind.String(), legacyEvents)
			fmt.Fprintf(&out, "sev_notifier_motorcycle_observation_events_total{lane=\"candidate\",kind=%q} %d\n", kind.String(), candidateEvents)
			fmt.Fprintf(&out, "sev_notifier_motorcycle_observation_event_disagreements_total{only=\"legacy\",kind=%q} %d\n", kind.String(), legacyOnly)
			fmt.Fprintf(&out, "sev_notifier_motorcycle_observation_event_disagreements_total{only=\"candidate\",kind=%q} %d\n", kind.String(), candidateOnly)
		}

		fmt.Fprint(&out, "# HELP sev_notifier_checkpoint_saves_total Atomic checkpoint write outcomes.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_checkpoint_saves_total counter\n")
		fmt.Fprintf(&out, "sev_notifier_checkpoint_saves_total{outcome=\"success\"} %d\n", checkpointSaveSuccess)
		fmt.Fprintf(&out, "sev_notifier_checkpoint_saves_total{outcome=\"failure\"} %d\n", checkpointSaveFailure)
		fmt.Fprint(&out, "# HELP sev_notifier_checkpoint_restores_total Final startup checkpoint outcomes after two-phase admission.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_checkpoint_restores_total counter\n")
		fmt.Fprintf(&out, "sev_notifier_checkpoint_restores_total{outcome=\"success\"} %d\n", checkpointRestoreSuccess)
		fmt.Fprintf(&out, "sev_notifier_checkpoint_restores_total{outcome=\"missing\"} %d\n", checkpointRestoreMissing)
		fmt.Fprintf(&out, "sev_notifier_checkpoint_restores_total{outcome=\"stale\"} %d\n", checkpointRestoreStale)
		fmt.Fprintf(&out, "sev_notifier_checkpoint_restores_total{outcome=\"corrupt\"} %d\n", checkpointRestoreCorrupt)
		fmt.Fprintf(&out, "sev_notifier_checkpoint_restores_total{outcome=\"incompatible\"} %d\n", checkpointRestoreIncompatible)
		fmt.Fprintf(&out, "sev_notifier_checkpoint_restores_total{outcome=\"rejected\"} %d\n", checkpointRestoreRejected)

		fmt.Fprint(&out, "# HELP sev_notifier_description_amendments_total Description PATCH outcomes; retry means an already-described event was safely amended again.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_description_amendments_total counter\n")
		fmt.Fprintf(&out, "sev_notifier_description_amendments_total{outcome=\"success\"} %d\n", descSuccess)
		fmt.Fprintf(&out, "sev_notifier_description_amendments_total{outcome=\"retry\"} %d\n", descRetry)
		fmt.Fprintf(&out, "sev_notifier_description_amendments_total{outcome=\"invalid\"} %d\n", descInvalid)
		fmt.Fprintf(&out, "sev_notifier_description_amendments_total{outcome=\"not_found\"} %d\n", descNotFound)
		fmt.Fprintf(&out, "sev_notifier_description_amendments_total{outcome=\"queue_full\"} %d\n", descQueueFull)
		fmt.Fprintf(&out, "sev_notifier_description_amendments_total{outcome=\"unavailable\"} %d\n", descUnavailable)
		fmt.Fprintf(&out, "sev_notifier_description_amendments_total{outcome=\"persist_failure\"} %d\n", descPersistFailure)
		fmt.Fprint(&out, "# HELP sev_notifier_description_attempts_total Durable failed-attempt outcomes.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_description_attempts_total counter\n")
		fmt.Fprintf(&out, "sev_notifier_description_attempts_total{outcome=\"retryable\"} %d\n", descAttemptRetryable)
		fmt.Fprintf(&out, "sev_notifier_description_attempts_total{outcome=\"failed\"} %d\n", descAttemptFailed)
		fmt.Fprintf(&out, "sev_notifier_description_attempts_total{outcome=\"invalid\"} %d\n", descAttemptInvalid)
		fmt.Fprintf(&out, "sev_notifier_description_attempts_total{outcome=\"not_found\"} %d\n", descAttemptNotFound)
		fmt.Fprintf(&out, "sev_notifier_description_attempts_total{outcome=\"persist_failure\"} %d\n", descAttemptPersistFailure)
		fmt.Fprint(&out, "# HELP sev_notifier_description_manual_retries_total Explicit operator retry outcomes.\n")
		fmt.Fprint(&out, "# TYPE sev_notifier_description_manual_retries_total counter\n")
		fmt.Fprintf(&out, "sev_notifier_description_manual_retries_total{outcome=\"success\"} %d\n", descManualRetrySuccess)
		fmt.Fprintf(&out, "sev_notifier_description_manual_retries_total{outcome=\"invalid\"} %d\n", descManualRetryInvalid)
		fmt.Fprintf(&out, "sev_notifier_description_manual_retries_total{outcome=\"not_found\"} %d\n", descManualRetryNotFound)
		fmt.Fprintf(&out, "sev_notifier_description_manual_retries_total{outcome=\"persist_failure\"} %d\n", descManualRetryPersistFailure)

		shadow := asymmetricShadow.metricsSnapshot()
		shadowEnabled := 0
		if shadow.Snapshot.Enabled {
			shadowEnabled = 1
		}
		writeMetric("Whether the bike AsymmetricEMA observer is enabled; it never drives alerts.", "gauge", "sev_notifier_asymmetric_ema_shadow_enabled", shadowEnabled)
		if shadow.Snapshot.Enabled {
			fmt.Fprint(&out, "# HELP sev_notifier_asymmetric_ema_shadow_config_info Immutable candidate provenance and tuning.\n")
			fmt.Fprint(&out, "# TYPE sev_notifier_asymmetric_ema_shadow_config_info gauge\n")
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_config_info{stream=%q,attack_alpha=%q,release_alpha=%q,config_sha256=%q} 1\n",
				shadow.Snapshot.Stream,
				fmt.Sprintf("%g", shadow.Snapshot.AttackAlpha),
				fmt.Sprintf("%g", shadow.Snapshot.ReleaseAlpha),
				shadow.Snapshot.ConfigSHA256)
			writeMetric("Accepted bike observations evaluated by the AsymmetricEMA shadow.", "counter", "sev_notifier_asymmetric_ema_shadow_observations_total", shadow.Observations)
			writeMetric("Whether production and candidate share a comparable post-startup baseline.", "gauge", "sev_notifier_asymmetric_ema_shadow_baseline_ready", boolMetric(shadow.Snapshot.BaselineReady))
			writeMetric("Whether a fresh shadow PRESENT edge has made this episode comparable after startup/reset.", "gauge", "sev_notifier_asymmetric_ema_shadow_episode_eligible", boolMetric(shadow.Snapshot.EpisodeEligible))
			writeMetric("Whether authoritative and shadow bike presence states currently disagree.", "gauge", "sev_notifier_asymmetric_ema_shadow_disagreement", boolMetric(shadow.Snapshot.Disagreement))
			fmt.Fprint(&out, "# HELP sev_notifier_presence_state Current bike presence state: 0 absent, 1 present, -1 unobserved.\n")
			fmt.Fprint(&out, "# TYPE sev_notifier_presence_state gauge\n")
			fmt.Fprintf(&out, "sev_notifier_presence_state{stream=\"bike\",variant=\"production\"} %d\n", shadowStateMetric(shadow.Snapshot.Production.State))
			fmt.Fprintf(&out, "sev_notifier_presence_state{stream=\"bike\",variant=\"asymmetric_ema\"} %d\n", shadowStateMetric(shadow.Snapshot.Candidate.State))
			fmt.Fprint(&out, "# HELP sev_notifier_presence_smoothed_value Current bike smoother output.\n")
			fmt.Fprint(&out, "# TYPE sev_notifier_presence_smoothed_value gauge\n")
			fmt.Fprintf(&out, "sev_notifier_presence_smoothed_value{stream=\"bike\",variant=\"production\"} %g\n", shadow.Snapshot.Production.EMA)
			fmt.Fprintf(&out, "sev_notifier_presence_smoothed_value{stream=\"bike\",variant=\"asymmetric_ema\"} %g\n", shadow.Snapshot.Candidate.EMA)
			fmt.Fprint(&out, "# HELP sev_notifier_asymmetric_ema_shadow_transitions_total Comparable candidate-only FSM transitions; these never enter alert sinks.\n")
			fmt.Fprint(&out, "# TYPE sev_notifier_asymmetric_ema_shadow_transitions_total counter\n")
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_transitions_total{stream=\"bike\",kind=\"present\"} %d\n", shadow.Transitions[0])
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_transitions_total{stream=\"bike\",kind=\"absent\"} %d\n", shadow.Transitions[1])
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_transitions_total{stream=\"bike\",kind=\"gone\"} %d\n", shadow.Transitions[2])
			fmt.Fprint(&out, "# HELP sev_notifier_asymmetric_ema_shadow_initialization_transitions_total Candidate transitions excluded because startup/checkpoint baselines were not comparable.\n")
			fmt.Fprint(&out, "# TYPE sev_notifier_asymmetric_ema_shadow_initialization_transitions_total counter\n")
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_initialization_transitions_total{stream=\"bike\",kind=\"present\"} %d\n", shadow.InitializationTransitions[0])
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_initialization_transitions_total{stream=\"bike\",kind=\"absent\"} %d\n", shadow.InitializationTransitions[1])
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_initialization_transitions_total{stream=\"bike\",kind=\"gone\"} %d\n", shadow.InitializationTransitions[2])
			fmt.Fprint(&out, "# HELP sev_notifier_asymmetric_ema_shadow_disagreement_episodes_total Comparable state-disagreement episodes by which variant was PRESENT.\n")
			fmt.Fprint(&out, "# TYPE sev_notifier_asymmetric_ema_shadow_disagreement_episodes_total counter\n")
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_disagreement_episodes_total{direction=\"production_present\"} %d\n", shadow.DisagreementProdPresent)
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_disagreement_episodes_total{direction=\"candidate_present\"} %d\n", shadow.DisagreementCandidatePresent)
			fmt.Fprint(&out, "# HELP sev_notifier_asymmetric_ema_shadow_resets_total Shadow rebaseline boundaries by reason.\n")
			fmt.Fprint(&out, "# TYPE sev_notifier_asymmetric_ema_shadow_resets_total counter\n")
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_resets_total{reason=\"feed_restore\"} %d\n", shadow.FeedResets)
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_resets_total{reason=\"scene_rebaseline\"} %d\n", shadow.SceneResets)
			fmt.Fprintf(&out, "sev_notifier_asymmetric_ema_shadow_resets_total{reason=\"other\"} %d\n", shadow.OtherResets)
		}

		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(out.Bytes())
	}
}

func boolMetric(value bool) int {
	if value {
		return 1
	}
	return 0
}

func shadowStateMetric(state string) int {
	switch state {
	case "ABSENT":
		return 0
	case "PRESENT":
		return 1
	default:
		return -1
	}
}

func ageSeconds(now time.Time, atNano int64) float64 {
	if atNano <= 0 {
		return 0
	}
	at := time.Unix(0, atNano)
	if !now.After(at) {
		return 0
	}
	return now.Sub(at).Seconds()
}
