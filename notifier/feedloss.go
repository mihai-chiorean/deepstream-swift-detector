// feedloss.go — feed-loss gating for the dwell machines.
//
// Problem (overnight false-alarm storm, 2026-07-23): the bike dwell machine
// cannot tell "the bike left" from "the camera feed died". When the detector's
// SSE stops delivering frames — the camera's WiFi flapping, go2rtc losing its
// upstream, the detector wedging — the machines stop receiving Update calls.
// The bike machine's absence clock (absentSince) keeps accruing wall-clock time,
// so the NEXT Update after the gap (or a decayed indicator) trips
// DwellBeforeGone and fires a spurious BIKE_GONE. Overnight, a WiFi flap cycled
// the feed 17× → one false BIKE_GONE push per cycle.
//
// Fix: watch the SSE frame flow. If no frame arrives for FeedDownAfter (default
// 30s) — or the SSE connection drops entirely — enter FEED_DOWN:
//
//   - FREEZE the bike + person machines (onFrame short-circuits, exactly like
//     the lightning guard): no Update, no transition, so no BIKE_GONE can fire
//     from a dead feed. Because bike-GONE is Update-driven (fsm.go checks
//     t.Sub(absentSince) inside Update, there is no background timer), simply
//     not calling Update is sufficient to cancel any pending GONE countdown.
//   - Emit ONE camera_down event to the hub + durable history, and ONE ntfy
//     push ("Camera feed lost — alerts paused"), on the feed-down bucket's own
//     rate limit.
//
// On frames resuming:
//
//   - Emit camera_restored (event always; push optional, default off).
//   - Unfreeze and REBASELINE the machines: Machine.Reset() returns each to
//     StateAbsent with the EMA and absence clock cleared, so the machines seed
//     fresh from the resuming detections instead of letting a stale EMA / stale
//     absentSince fire a spurious PRESENT or GONE the instant the feed is back.
//
// Concurrency: enter/restore run on the single SSE-ingest goroutine (frame
// arrival, connection-drop) and on the monitor-ticker goroutine (timeout). mu
// serialises the two. frozen is an atomic.Bool so onFrame — hot path on the
// SSE goroutine — reads it lock-free, mirroring the lightning freeze gate.
package main

import (
	"context"
	"log/slog"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	ntfysink "github.com/mihai-chiorean/dwellfsm/sinks/ntfy"
	"github.com/mihai-chiorean/edgelink/eventfeed"
)

const (
	// feedDownDefault is the no-frames grace period before the feed is declared
	// down. Long enough to ride out a routine 1-3s detection gap or a brief SSE
	// reconnect, short enough to freeze the machines well before the 60s
	// bikeAbsenceWindow would fire a spurious BIKE_GONE. Override via
	// FEED_DOWN_AFTER (whole seconds).
	feedDownDefault = 30 * time.Second

	// feedMonitorInterval is how often the monitor goroutine checks the
	// last-frame clock. It must be well under feedDownAfter so the down edge is
	// detected within one tick of the deadline.
	feedMonitorInterval = 5 * time.Second

	// cameraDownRateLimit is the feed-down alert's own bucket: at most one
	// camera_down push per window, independent of the bike/person/interaction
	// buckets. A camera that flaps every few minutes must not machine-gun the
	// phone; one push when it first goes down is the signal.
	cameraDownRateLimit = 10 * time.Minute

	// feedStreamCameraID / feedStreamZoneID identify the camera-health stream on
	// the hub + history feeds. It is a distinct stream from the bike/person
	// object streams so the dashboard can render feed-health on its own lane.
	feedStreamCameraID = "driveway"
	feedStreamZoneID   = "camera-feed"
)

// feedStreamID is the identity stamped on camera_down / camera_restored events.
// Distinct ObjectClass ("camera") keeps it off the object streams' filters.
var feedStreamID = dwellfsm.StreamID{CameraID: feedStreamCameraID, ZoneID: feedStreamZoneID, ObjectClass: "camera"}

const (
	feedAlertKey      = "alert"
	feedAlertDown     = "camera_down"
	feedAlertRestored = "camera_restored"
)

// feedNtfyEmitter sends a camera-health push. Seam for tests (mirrors
// personalert.go's ntfyEmitter) so a fire can be asserted without a real POST.
type feedNtfyEmitter func(ctx context.Context, e dwellfsm.Event) error

// newFeedNtfyEmitter returns a feedNtfyEmitter that POSTs the camera-health push
// at normal priority. camera_down and camera_restored share the emitter; the
// event Metadata["alert"] selects the title/body.
func newFeedNtfyEmitter(cfg config) feedNtfyEmitter {
	client := ntfysink.NewClient(nil, strings.TrimRight(cfg.NtfyBaseURL, "/"), cfg.NtfyTopic, 5*time.Second)
	return func(ctx context.Context, e dwellfsm.Event) error {
		title, body, tags := "Edge vision — camera feed lost", "Camera feed lost — alerts paused", "no_entry_sign,video_camera"
		if e.Metadata[feedAlertKey] == feedAlertRestored {
			title, body, tags = "Edge vision — camera feed restored", "Camera feed restored — alerts resumed", "white_check_mark,video_camera"
		}
		_, err := client.Publish(ctx, ntfysink.Message{
			Title:    title,
			Body:     body,
			Priority: "default",
			Tags:     tags,
			Click:    clickURL(cfg.DashboardBaseURL, e.EventID),
		})
		return err
	}
}

// feedWatcher tracks SSE frame flow and freezes the dwell machines when the
// feed goes dark. It is the notifier-side camera-health gate.
//
// The zero value is not usable; construct with newFeedWatcher. onFrameArrival,
// onConnected, and connectionDropped are called from the SSE-ingest goroutine;
// run's ticker calls checkTimeout from its own goroutine. mu serialises the
// enter/restore transitions; frozen is read lock-free by onFrame.
type feedWatcher struct {
	log     *slog.Logger
	bikeM   *dwellfsm.Machine
	personM *dwellfsm.Machine
	// asymmetricShadow is observer-only and is reset at the same continuity
	// boundary as the authoritative machines. It never affects feed decisions.
	asymmetricShadow   *asymmetricEMAShadow
	observationRuntime *motorcycleObservationRuntime
	hub                *eventfeed.Hub
	store              historyStore // nil when history disabled
	emitter            feedNtfyEmitter
	now                func() time.Time

	feedDownAfter time.Duration
	rateLimit     time.Duration
	// restorePush, when true, sends a camera_restored ntfy push on recovery.
	// Default off: the restore event always reaches the hub + history, but a
	// phone buzz on every recovery of a flapping camera is noise. Enable via
	// FEED_RESTORE_PUSH=1.
	restorePush           bool
	checkpointInvalidator func(string)
	// spatialReset cancels notifier-owned alert/timing state that cannot be
	// trusted across an unobserved interval. It deliberately does not touch the
	// dwellfsm Machines: those remain on the spatial pipeline's owner path and
	// are rebaselined by restoreLocked before the first recovered frame.
	//
	// The callback runs once per down transition, under mu, after frozen is
	// raised. It must not call back into feedWatcher.
	spatialReset func()

	// frozen is the lock-free gate onFrame reads to short-circuit machine
	// and interaction-evidence updates while the feed is down.
	frozen atomic.Bool

	mu sync.Mutex
	// lastFrame is when the most recent frame (or connection-established) was
	// observed. checkTimeout compares it against feedDownAfter. Guarded by mu.
	lastFrame time.Time
	// lastIngestFrame is the most recent actual detector frame. Unlike
	// lastFrame, a connection-established event never advances it. /healthz
	// uses this timestamp so a connected-but-silent SSE stream is unhealthy.
	lastIngestFrame time.Time
	hasIngestFrame  bool
	// down is the current feed-health state. Guarded by mu.
	down bool
	// lastDownPush is the rate-limit bucket for camera_down pushes. Guarded by mu.
	lastDownPush time.Time
	// started guards the initial grace: until the first frame (or connection)
	// arrives, an all-quiet startup must not immediately declare the feed down.
	started bool
}

// newFeedWatcher builds a feedWatcher. A nil store disables history (events
// still reach the hub). A nil emitter disables pushes (events still reach the
// hub + history). now defaults to time.Now when nil.
func newFeedWatcher(
	log *slog.Logger,
	cfg config,
	bikeM, personM *dwellfsm.Machine,
	hub *eventfeed.Hub,
	store historyStore,
	emitter feedNtfyEmitter,
	now func() time.Time,
) *feedWatcher {
	if now == nil {
		now = time.Now
	}
	return &feedWatcher{
		log:           log,
		bikeM:         bikeM,
		personM:       personM,
		hub:           hub,
		store:         store,
		emitter:       emitter,
		now:           now,
		feedDownAfter: cfg.FeedDownAfter,
		rateLimit:     cameraDownRateLimit,
		restorePush:   cfg.FeedRestorePush,
	}
}

// isFrozen reports whether the feed is currently down and the machines are
// therefore frozen. Lock-free; safe to call from the onFrame hot path.
func (w *feedWatcher) isFrozen() bool {
	return w.frozen.Load()
}

// onFrameArrival records that a frame just arrived and, if the preceding gap was
// an outage, rebaselines the machines BEFORE this frame is processed. Called from
// the SSE-ingest goroutine on every parsed frame.
//
// Two outage cases, handled atomically so no false BIKE_GONE can slip through:
//
//   - Already down (the monitor or a connection-drop declared it): restore.
//   - Not yet down, but the gap since the last frame is >= feedDownAfter: the
//     feed was dark for a full window that the 5s monitor tick had not yet caught
//     (a frame landing between ticks). We MUST NOT just overwrite lastFrame and
//     proceed — the machines still carry a stale absentSince that would fire a
//     false GONE on this very frame. So we run the full down→restore cycle here:
//     the outage is recorded (camera_down, rate-limited push) AND the machines
//     are rebaselined, exactly as if the monitor had caught it.
//
// The gap check reads lastFrame BEFORE it is overwritten. Everything runs under a
// single mu hold (via the *Locked helpers) so the down/frozen/machine state stays
// consistent and this frame — processed by onFrame right after — sees fresh
// machines, never a stale absence clock.
func (w *feedWatcher) onFrameArrival(now time.Time) bool {
	w.mu.Lock()
	expiredGap := w.started && !w.down && now.Sub(w.lastFrame) >= w.feedDownAfter
	w.lastFrame = now
	w.lastIngestFrame = now
	w.hasIngestFrame = true
	w.started = true

	var (
		downEv         dwellfsm.Event
		downPush       bool
		emitDown       bool
		restoreEv      dwellfsm.Event
		emitRestore    bool
		restorePushNow = w.restorePush
	)
	if expiredGap {
		// Monitor missed it (frame landed between ticks): synthesise the down edge
		// now so the outage is recorded and the push bucket is honoured.
		downEv, downPush, emitDown = w.enterDownLocked(now)
	}
	if w.down {
		// Either we were already down, or enterDownLocked just set it: restore +
		// rebaseline before this frame is processed.
		restoreEv, emitRestore = w.restoreLocked(now)
	}
	w.mu.Unlock()

	if emitDown {
		w.emit(downEv, downPush)
	}
	if emitRestore {
		w.emit(restoreEv, restorePushNow)
	}
	return emitRestore
}

type feedHealthSnapshot struct {
	healthy      bool
	reason       string
	lastFrameAge time.Duration
	hasLastFrame bool
}

// health reports end-to-end detector ingest health, not merely HTTP-process
// liveness. It deliberately requires an actual parsed frame: an open SSE socket
// with no data cannot produce alerts.
func (w *feedWatcher) health(now time.Time) feedHealthSnapshot {
	w.mu.Lock()
	defer w.mu.Unlock()

	snapshot := feedHealthSnapshot{}
	if w.hasIngestFrame {
		snapshot.hasLastFrame = true
		snapshot.lastFrameAge = now.Sub(w.lastIngestFrame)
		if snapshot.lastFrameAge < 0 {
			snapshot.lastFrameAge = 0
		}
	}

	if w.down {
		snapshot.reason = "feed_down"
		return snapshot
	}
	if !w.started {
		snapshot.reason = "not_started"
		return snapshot
	}
	if !w.hasIngestFrame {
		snapshot.reason = "no_frames"
		return snapshot
	}

	if snapshot.lastFrameAge >= w.feedDownAfter {
		snapshot.reason = "stale_frames"
		return snapshot
	}
	snapshot.healthy = true
	snapshot.reason = "ok"
	return snapshot
}

// checkpointTime returns the last actual detector-frame time only while the
// feed is trustworthy. Using observation time (rather than write time) prevents
// repeated checkpoint writes from extending the apparent freshness of state
// during a silent or frozen feed.
func (w *feedWatcher) checkpointTime(now time.Time) (time.Time, bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.down || !w.started || !w.hasIngestFrame || now.Before(w.lastIngestFrame) || now.Sub(w.lastIngestFrame) >= w.feedDownAfter {
		return time.Time{}, false
	}
	return w.lastIngestFrame, true
}

// onConnected records a fresh SSE connection as liveness. A reconnect that
// immediately delivers frames rides through onFrameArrival; onConnected covers
// the window between connect and the first frame so a slow-but-live stream is
// not declared down. Does NOT clear an active feed-down on its own — only a
// real frame does (onFrameArrival), so a connection that flaps without ever
// delivering a frame stays down.
func (w *feedWatcher) onConnected(now time.Time) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.lastFrame = now
	w.started = true
}

// connectionDropped declares the feed down immediately: an ended SSE connection
// is unambiguous feed-loss (the notifier will reconnect via runSSE's backoff).
// Called from the SSE-ingest goroutine when consumeSSEOnce returns.
func (w *feedWatcher) connectionDropped(now time.Time) {
	w.enterDown(now)
}

// checkTimeout declares the feed down if no frame has arrived within
// feedDownAfter. Called from the monitor ticker. The timeout DECISION and the
// down TRANSITION happen under a single mu hold (enterDownLocked) so a frame
// arriving between "decide" and "act" cannot leave a stale decision standing —
// its onFrameArrival either wins the lock first (bumping lastFrame, so the
// timeout no longer holds) or after (finding down already set, triggering a
// clean restore). No-op before the first frame (started) and while already down.
func (w *feedWatcher) checkTimeout(now time.Time) {
	w.mu.Lock()
	var (
		ev     dwellfsm.Event
		pushOK bool
		ok     bool
	)
	if w.started && !w.down && now.Sub(w.lastFrame) >= w.feedDownAfter {
		ev, pushOK, ok = w.enterDownLocked(now)
	}
	w.mu.Unlock()
	if ok {
		w.emit(ev, pushOK)
	}
}

// enterDownLocked performs the full FEED_DOWN transition while the caller holds
// mu: flips down, raises the frozen gate, and computes the rate-limit decision —
// all atomically, so down and frozen can never disagree and onFrame (which reads
// frozen lock-free) never slips an Update through mid-transition. Returns the
// camera_down event, whether the push bucket allows a buzz, and ok=false when
// already down (idempotent no-op). The caller emits AFTER releasing mu so the
// blocking ntfy POST never holds the lock; publish ordering vs restore is
// preserved because both transitions are serialised by mu and emit in the same
// order they flip state.
func (w *feedWatcher) enterDownLocked(now time.Time) (dwellfsm.Event, bool, bool) {
	if w.down {
		return dwellfsm.Event{}, false, false
	}
	w.down = true
	// Raise the gate under mu, BEFORE any Update can observe the new down state.
	w.frozen.Store(true)
	if w.spatialReset != nil {
		w.spatialReset()
	}
	if w.checkpointInvalidator != nil {
		w.checkpointInvalidator("feed_down")
	}
	pushOK := w.rateLimit <= 0 || w.lastDownPush.IsZero() || now.Sub(w.lastDownPush) >= w.rateLimit
	if pushOK {
		w.lastDownPush = now
	}
	w.log.Info("feed_down", "no_frames_for", w.feedDownAfter.String(), "at", now.Format(time.RFC3339), "push", pushOK)
	ev := w.event(now, feedAlertDown)
	// Publish to hub + history UNDER mu (both are non-blocking, drop-newest, and
	// never re-enter the watcher): this guarantees a camera_restored can never
	// overtake its camera_down on the feed, since transitions are serialised by mu.
	w.publish(ev)
	return ev, pushOK, true
}

// enterDown acquires mu and runs the locked down-transition, then emits.
func (w *feedWatcher) enterDown(now time.Time) {
	w.mu.Lock()
	ev, pushOK, ok := w.enterDownLocked(now)
	w.mu.Unlock()
	if ok {
		w.emit(ev, pushOK)
	}
}

// restoreLocked performs the full restore transition while the caller holds mu.
// Reset (rebaseline) happens while frozen is still up so the triggering frame
// cannot race an Update against a half-reset machine; frozen is then dropped and
// down cleared atomically. Returns the camera_restored event and ok=false when
// not down (no-op).
func (w *feedWatcher) restoreLocked(now time.Time) (dwellfsm.Event, bool) {
	if !w.down {
		return dwellfsm.Event{}, false
	}
	// Rebaseline BEFORE dropping the gate: Reset while frozen is still true so the
	// frame that triggered restore (already recorded in onFrameArrival) does not
	// race an Update against a half-reset machine. onFrame re-checks isFrozen
	// after this returns; the NEXT frame seeds the fresh machines.
	if w.observationRuntime != nil {
		w.observationRuntime.Reset("feed_restore", now)
	} else {
		w.bikeM.Reset()
	}
	w.personM.Reset()
	if w.asymmetricShadow != nil {
		w.asymmetricShadow.Reset("feed_restore", now)
	}
	w.frozen.Store(false)
	w.down = false
	w.log.Info("feed_restored", "at", now.Format(time.RFC3339), "push", w.restorePush)
	ev := w.event(now, feedAlertRestored)
	// Publish under mu (see enterDownLocked): preserves down-before-restore order.
	w.publish(ev)
	return ev, true
}

// emit sends the ntfy push when push is true. The hub + history publish already
// happened under mu inside the locked transition; only the blocking ntfy POST is
// deferred to here, off the lock. No-op push otherwise.
//
// ntfy push ORDERING across transitions is intentionally best-effort, not
// guaranteed: sendPush spawns a goroutine, so a camera_restored push could in
// principle land before its camera_down push. This is benign — restore pushes
// are OFF by default (restorePush), the camera_down bucket is rate-limited, and
// the durable/hub record (which IS strictly ordered, published under mu) is the
// authority the dashboard renders. We do not serialise the phone buzzes.
func (w *feedWatcher) emit(ev dwellfsm.Event, push bool) {
	if push {
		w.sendPush(ev)
	}
}

// event builds the synthetic camera-health event for the hub + history: distinct
// feed stream identity, stable synthetic
// EventID, alert metadata the dashboard surfaces.
func (w *feedWatcher) event(now time.Time, alert string) dwellfsm.Event {
	return dwellfsm.Event{
		At:       now,
		StreamID: feedStreamID,
		Kind:     dwellfsm.EventAbsent, // camera_down ≈ stream absent; the Metadata alert is the real signal the dashboard renders.
		Metadata: map[string]string{feedAlertKey: alert},
		EventID:  feedStreamID.Key() + "#" + alert + "-" + strconv.FormatInt(now.UnixNano(), 10),
		EMAValue: 0,
		RawValue: 0,
	}
}

// publish fans the event out to the live hub + durable history. Both are
// best-effort and nil-guarded. Called UNDER mu from the locked transitions so
// down/restore ordering on the feed matches the state-flip order; safe because
// Hub.Publish (drop-newest) and eventStore.Append (non-blocking channel send)
// never block and never re-enter the watcher.
func (w *feedWatcher) publish(ev dwellfsm.Event) {
	if w.hub != nil {
		w.hub.Publish(ev)
	}
	if w.store != nil {
		w.store.Append(ev)
	}
}

// sendPush POSTs the camera-health push on its own goroutine (the ntfy POST must
// not block the caller). No-op when the emitter is nil.
func (w *feedWatcher) sendPush(ev dwellfsm.Event) {
	if w.emitter == nil {
		return
	}
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := w.emitter(ctx, ev); err != nil {
			w.log.Warn("feed ntfy failed", "alert", ev.Metadata[feedAlertKey], "err", err.Error())
			return
		}
		w.log.Info("feed_push_sent", "alert", ev.Metadata[feedAlertKey])
	}()
}

// run drives the timeout monitor until ctx is cancelled. It ticks every
// feedMonitorInterval and calls checkTimeout. The SSE goroutine feeds
// onFrameArrival / connectionDropped concurrently; mu serialises them.
func (w *feedWatcher) run(ctx context.Context) {
	t := time.NewTicker(feedMonitorInterval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			w.checkTimeout(w.now())
		}
	}
}
