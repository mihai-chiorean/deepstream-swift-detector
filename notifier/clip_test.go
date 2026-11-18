package main

import (
	"context"
	"encoding/binary"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

// newTestStore returns a running eventStore backed by a temp JSONL file. The
// writer goroutine is started and stopped via t.Cleanup so appended records
// (including the pinner's async amendment) are flushed to disk for readback.
func newTestStore(t *testing.T) *eventStore {
	t.Helper()
	path := filepath.Join(t.TempDir(), "events.jsonl")
	s, err := newEventStore(path, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	go s.run()
	t.Cleanup(s.Stop)
	return s
}

// waitForStored polls the store's on-disk log for the first record matching
// pred. It fails the test if none appears within the deadline.
func waitForStored(t *testing.T, s *eventStore, pred func(protocol.EventJSON) bool) protocol.EventJSON {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		s.mu.Lock()
		recs, _ := s.readAllLocked(time.Time{})
		s.mu.Unlock()
		for _, r := range recs {
			if pred(r) {
				return r
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("no stored record matched the predicate within 2s")
	return protocol.EventJSON{}
}

// waitForAmend polls for the pinner's follow-up amendment record (clip.pinned
// set) for the given event ID.
func waitForAmend(t *testing.T, s *eventStore, eventID string) protocol.EventJSON {
	t.Helper()
	return waitForStored(t, s, func(e protocol.EventJSON) bool {
		return e.EventID == eventID && e.Metadata[clipMetaPinned] == "true"
	})
}

// box builds one ISO-BMFF box (4-byte big-endian size, 4-char type, payload).
func box(typ string, payload []byte) []byte {
	out := make([]byte, 8+len(payload))
	binary.BigEndian.PutUint32(out[0:4], uint32(8+len(payload)))
	copy(out[4:8], typ)
	copy(out[8:], payload)
	return out
}

// buildMvhdMP4 returns a minimal blob: ftyp + moov{mvhd(v0)} with the given
// duration/timescale. It is NOT a playable MP4 — only enough for the box-aware
// duration reader, which is all the gap-validation path inspects.
func buildMvhdMP4(durationSecs float64, timescale uint32) []byte {
	dur := uint32(durationSecs * float64(timescale))
	mvhd := make([]byte, 0, 20)
	mvhd = append(mvhd, 0, 0, 0, 0) // version 0 + flags
	mvhd = append(mvhd, 0, 0, 0, 0) // creation
	mvhd = append(mvhd, 0, 0, 0, 0) // modification
	ts := make([]byte, 4)
	binary.BigEndian.PutUint32(ts, timescale)
	mvhd = append(mvhd, ts...)
	d := make([]byte, 4)
	binary.BigEndian.PutUint32(d, dur)
	mvhd = append(mvhd, d...)
	ftyp := box("ftyp", []byte("isom\x00\x00\x02\x00isomiso2"))
	moov := box("moov", box("mvhd", mvhd))
	return append(ftyp, moov...)
}

// buildMvhdMP4V1 returns a ftyp + moov{mvhd(v1, 64-bit)} blob.
func buildMvhdMP4V1(durationSecs float64, timescale uint32) []byte {
	dur := uint64(durationSecs * float64(timescale))
	mvhd := make([]byte, 0, 32)
	mvhd = append(mvhd, 1, 0, 0, 0)          // version 1 + flags
	mvhd = append(mvhd, make([]byte, 16)...) // creation(8) + modification(8)
	ts := make([]byte, 4)
	binary.BigEndian.PutUint32(ts, timescale)
	mvhd = append(mvhd, ts...)
	d := make([]byte, 8)
	binary.BigEndian.PutUint64(d, dur)
	mvhd = append(mvhd, d...)
	ftyp := box("ftyp", []byte("isom"))
	moov := box("moov", box("mvhd", mvhd))
	return append(ftyp, moov...)
}

// fakeMediamtx is an httptest server mimicking mediamtx's playback /get. It
// records every request and serves a body whose mvhd duration is controllable
// per test (to drive the gap validation).
type fakeMediamtx struct {
	mu        sync.Mutex
	requests  []url.Values
	status    int    // response status (default 200)
	body      []byte // response body (an mvhd-bearing blob)
	blockCh   chan struct{}
	requestCh chan url.Values
}

func newFakeMediamtx(body []byte) *fakeMediamtx {
	return &fakeMediamtx{
		status:    http.StatusOK,
		body:      body,
		requestCh: make(chan url.Values, 8),
	}
}

func (f *fakeMediamtx) handler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		f.mu.Lock()
		f.requests = append(f.requests, q)
		block := f.blockCh
		status := f.status
		body := f.body
		f.mu.Unlock()
		f.requestCh <- q
		if block != nil {
			<-block // hold the response open until the test releases it
		}
		w.WriteHeader(status)
		_, _ = w.Write(body)
	}
}

// block installs a gate that holds every response open until unblock is called.
// Used to simulate a slow/wedged mediamtx so a fetch is in flight when Stop runs.
func (f *fakeMediamtx) block() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.blockCh = make(chan struct{})
}

func (f *fakeMediamtx) unblock() {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.blockCh != nil {
		close(f.blockCh)
		f.blockCh = nil
	}
}

func (f *fakeMediamtx) lastRequest(t *testing.T) url.Values {
	t.Helper()
	select {
	case q := <-f.requestCh:
		return q
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for a mediamtx /get request")
		return nil
	}
}

// newTestPinner wires a pinner against a fake mediamtx and a temp events dir.
// store is the backend seam type (historyStore) so a nil argument stays a nil
// interface — the pinner's "history disabled" path — rather than a typed-nil
// *eventStore that would defeat the pinner's nil check.
func newTestPinner(t *testing.T, fake *fakeMediamtx, store historyStore) (*clipPinner, string) {
	t.Helper()
	srv := httptest.NewServer(fake.handler())
	t.Cleanup(srv.Close)
	dir := t.TempDir()
	cfg := clipConfig{
		PlaybackBaseURL: srv.URL,
		Path:            "driveway",
		EventsDir:       dir,
		Enabled:         true,
	}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	p := newClipPinner(cfg, log, store, srv.Client(), nil)
	p.settle = 0 // no real-time settle wait in tests
	// Neutralize the faststart remux by default: the fake mediamtx serves
	// synthetic mvhd blobs (not playable MP4s), so a real ffmpeg would fail and
	// the pinner would fall back to the un-remuxed file anyway. Disabling it keeps
	// the default Pin tests deterministic and independent of the host's ffmpeg.
	// Tests that exercise the remux path set ffmpegBin explicitly via a stub.
	setFFmpegBin(t, "")
	setFFprobeBin(t, "")
	t.Cleanup(p.Stop)
	return p, dir
}

// setFFmpegBin overrides the package ffmpegBin for the duration of a test,
// restoring it (via t.Cleanup) so cases don't leak into one another.
func setFFmpegBin(t *testing.T, bin string) {
	t.Helper()
	prev := ffmpegBin
	ffmpegBin = bin
	t.Cleanup(func() { ffmpegBin = prev })
}

func setFFprobeBin(t *testing.T, bin string) {
	t.Helper()
	prev := ffprobeBin
	ffprobeBin = bin
	t.Cleanup(func() { ffprobeBin = prev })
}

func testEvent() dwellfsm.Event {
	return dwellfsm.Event{
		At:       time.Date(2026, 7, 21, 12, 0, 0, 0, time.UTC),
		StreamID: personStreamID,
		Kind:     dwellfsm.EventPresent,
		EventID:  personStreamID.Key() + "#person-at-bike-123",
		Metadata: map[string]string{"alert": "person_at_bike"},
	}
}

// waitForFile polls for a pinned .mp4 to appear (the pin is async).
func waitForFile(t *testing.T, dir string) string {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		entries, _ := os.ReadDir(dir)
		for _, e := range entries {
			if filepath.Ext(e.Name()) == ".mp4" {
				return filepath.Join(dir, e.Name())
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("pinned .mp4 never appeared")
	return ""
}

// ── loadClipConfig ───────────────────────────────────────────────────────────

func TestLoadClipConfig(t *testing.T) {
	t.Setenv("CLIP_PLAYBACK_URL", "http://recorder.example:9996/")
	t.Setenv("CLIP_PATH", "sidegate")
	t.Setenv("CLIP_EVENTS_DIR", "/tmp/ev")
	t.Setenv("CLIP_PIN_ENABLED", "1")
	cfg := loadClipConfig()
	if cfg.PlaybackBaseURL != "http://recorder.example:9996" {
		t.Errorf("playback url = %q (trailing slash not trimmed)", cfg.PlaybackBaseURL)
	}
	if cfg.Path != "sidegate" || cfg.EventsDir != "/tmp/ev" {
		t.Errorf("path/dir override failed: %+v", cfg)
	}
	if !cfg.Enabled {
		t.Error("CLIP_PIN_ENABLED=1 should enable pinning")
	}

	t.Setenv("CLIP_PIN_ENABLED", "")
	if loadClipConfig().Enabled {
		t.Error("pinning should be disabled by default")
	}
}

func TestLoadClipConfig_Defaults(t *testing.T) {
	for _, k := range []string{"CLIP_PLAYBACK_URL", "CLIP_PATH", "CLIP_EVENTS_DIR", "CLIP_PIN_ENABLED"} {
		t.Setenv(k, "")
	}
	cfg := loadClipConfig()
	if cfg.PlaybackBaseURL != "http://127.0.0.1:9996" || cfg.Path != "driveway" || cfg.EventsDir != "/data/events" {
		t.Errorf("defaults wrong: %+v", cfg)
	}
}

// ── pin: fetch error path ────────────────────────────────────────────────────

func TestPin_FetchErrorNoFile(t *testing.T) {
	// Point at a closed port so the HTTP Do fails; the pinner must log + return
	// without writing a file or panicking.
	dir := t.TempDir()
	cfg := clipConfig{PlaybackBaseURL: "http://127.0.0.1:1", Path: "driveway", EventsDir: dir, Enabled: true}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	p := newClipPinner(cfg, log, nil, &http.Client{Timeout: 200 * time.Millisecond}, nil)

	p.Pin(testEvent(), time.Now(), 30*time.Second, false)
	time.Sleep(400 * time.Millisecond) // let the async worker fail

	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if filepath.Ext(e.Name()) == ".mp4" {
			t.Fatalf("fetch failure wrote a file: %s", e.Name())
		}
	}
}

// ── withClipRange: range stamping ────────────────────────────────────────────

func TestWithClipRange_PadsAndFormats(t *testing.T) {
	start := time.Date(2026, 7, 21, 12, 0, 0, 0, time.UTC)
	alert := start.Add(20 * time.Second)
	md := withClipRange(map[string]string{"alert": "tamper_posture"}, start, alert)

	if md["alert"] != "tamper_posture" {
		t.Errorf("existing metadata dropped: %v", md)
	}
	t1, ok := parseClipTime(md[clipMetaT1])
	if !ok {
		t.Fatalf("clip.t1 unparseable: %q", md[clipMetaT1])
	}
	t2, ok := parseClipTime(md[clipMetaT2])
	if !ok {
		t.Fatalf("clip.t2 unparseable: %q", md[clipMetaT2])
	}
	// t1 = start − 10s, t2 = alert + 5s.
	if want := start.Add(-clipPadPre); !t1.Equal(want) {
		t.Errorf("t1 = %v, want %v", t1, want)
	}
	if want := alert.Add(clipPadPost); !t2.Equal(want) {
		t.Errorf("t2 = %v, want %v", t2, want)
	}
	// Total padded span = 20s episode + 10s pre + 5s post = 35s.
	if got := clipDuration(md); got != 35*time.Second {
		t.Errorf("clipDuration = %v, want 35s", got)
	}
}

func TestWithClipRange_NilMetadata(t *testing.T) {
	start := time.Now()
	md := withClipRange(nil, start, start.Add(time.Second))
	if md == nil {
		t.Fatal("nil metadata should yield a fresh map, got nil")
	}
	if _, ok := md[clipMetaT1]; !ok {
		t.Error("clip.t1 not stamped on nil input")
	}
}

func TestWithClipRange_InvertedEpisodeGuard(t *testing.T) {
	// episodeStart AFTER alert (clock skew / zero) must never yield t1 >= t2.
	alert := time.Date(2026, 7, 21, 12, 0, 0, 0, time.UTC)
	skewed := alert.Add(time.Hour) // start after the alert
	md := withClipRange(nil, skewed, alert)
	t1, _ := parseClipTime(md[clipMetaT1])
	t2, _ := parseClipTime(md[clipMetaT2])
	if !t1.Before(t2) {
		t.Errorf("guard failed: t1 %v not before t2 %v", t1, t2)
	}
}

// ── Pin: trigger, request shape, async non-blocking ──────────────────────────

func TestPin_FetchesAndWritesFile(t *testing.T) {
	fake := newFakeMediamtx(buildMvhdMP4(30, 1000))
	p, dir := newTestPinner(t, fake, nil)

	ev := testEvent()
	start := time.Date(2026, 7, 21, 12, 0, 0, 0, time.UTC)
	p.Pin(ev, start, 30*time.Second, false)

	q := fake.lastRequest(t)
	if q.Get("path") != "driveway" {
		t.Errorf("path = %q, want driveway", q.Get("path"))
	}
	if q.Get("start") != "2026-07-21T12:00:00Z" {
		t.Errorf("start = %q", q.Get("start"))
	}
	if q.Get("duration") != "30s" {
		t.Errorf("duration = %q, want 30s", q.Get("duration"))
	}

	path := waitForFile(t, dir)
	// Filename is the sanitized event_id (no '/' or '#').
	base := filepath.Base(path)
	if want := "__driveway_motorcycle-buffer-zone_person__person-at-bike-123.mp4"; base != want {
		t.Errorf("pinned filename = %q, want %q", base, want)
	}
}

func TestPin_AsyncDoesNotBlock(t *testing.T) {
	fake := newFakeMediamtx(buildMvhdMP4(30, 1000))
	fake.blockCh = make(chan struct{}) // hold the HTTP response open
	p, _ := newTestPinner(t, fake, nil)

	done := make(chan struct{})
	go func() {
		p.Pin(testEvent(), time.Now(), 30*time.Second, false)
		close(done)
	}()

	select {
	case <-done:
		// Pin returned immediately despite the server being blocked — good.
	case <-time.After(time.Second):
		t.Fatal("Pin blocked on a slow mediamtx (must be async)")
	}
	// Release the blocked worker so the goroutine and server can clean up.
	<-fake.requestCh
	close(fake.blockCh)
}

func TestPin_DisabledNoop(t *testing.T) {
	fake := newFakeMediamtx(buildMvhdMP4(30, 1000))
	p, dir := newTestPinner(t, fake, nil)
	p.cfg.Enabled = false

	p.Pin(testEvent(), time.Now(), 30*time.Second, false)
	// No request should ever arrive; no file should be written.
	select {
	case <-fake.requestCh:
		t.Fatal("disabled pinner issued a mediamtx request")
	case <-time.After(150 * time.Millisecond):
	}
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if filepath.Ext(e.Name()) == ".mp4" {
			t.Fatalf("disabled pinner wrote a file: %s", e.Name())
		}
	}
}

func TestPin_NonPositiveDurationSkipped(t *testing.T) {
	fake := newFakeMediamtx(buildMvhdMP4(30, 1000))
	p, _ := newTestPinner(t, fake, nil)
	p.Pin(testEvent(), time.Now(), 0, false)
	select {
	case <-fake.requestCh:
		t.Fatal("zero-duration pin issued a request")
	case <-time.After(150 * time.Millisecond):
	}
}

func TestPin_NilPinnerSafe(t *testing.T) {
	var p *clipPinner
	// Must not panic on a nil receiver (clip layer disabled path).
	p.Pin(testEvent(), time.Now(), 30*time.Second, false)
	p.Stop() // nil Stop is a no-op
}

func TestPin_ShedsAboveConcurrencyLimitAndCountsOutcomes(t *testing.T) {
	fake := newFakeMediamtx(buildMvhdMP4(30, 1000))
	fake.block()
	p, _ := newTestPinner(t, fake, nil)
	metrics := &notifierMetrics{}
	p.metrics = metrics

	for i := 0; i < clipMaxInFlight+1; i++ {
		ev := testEvent()
		ev.EventID = "bounded-" + strconv.Itoa(i)
		p.Pin(ev, time.Now(), 30*time.Second, false)
	}

	deadline := time.Now().Add(2 * time.Second)
	for metrics.clipPinInFlight.Load() != clipMaxInFlight && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if got := metrics.clipPinInFlight.Load(); got != clipMaxInFlight {
		t.Fatalf("in-flight=%d, want %d", got, clipMaxInFlight)
	}
	if got := metrics.clipPinAttempts.Load(); got != clipMaxInFlight+1 {
		t.Fatalf("attempts=%d, want %d", got, clipMaxInFlight+1)
	}
	if got := metrics.clipPinFailure.Load(); got != 1 {
		t.Fatalf("failures=%d, want one shed job", got)
	}

	fake.unblock()
	deadline = time.Now().Add(2 * time.Second)
	for metrics.clipPinSuccess.Load() != clipMaxInFlight && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	p.Stop()
	if got := metrics.clipPinInFlight.Load(); got != 0 {
		t.Fatalf("in-flight after drain=%d, want 0", got)
	}
	if got := metrics.clipPinSuccess.Load(); got != clipMaxInFlight {
		t.Fatalf("successes=%d, want %d", got, clipMaxInFlight)
	}
	if got := metrics.clipPinFailure.Load(); got != 1 {
		t.Fatalf("failures after drain=%d, want only the shed job", got)
	}
}

// TestPin_WaitsForRangeToSettle proves the worker delays the fetch until the
// range end (clip.t2) is in the past plus the settle margin — so post-roll is
// recorded, not truncated at alert time.
func TestPin_WaitsForRangeToSettle(t *testing.T) {
	fake := newFakeMediamtx(buildMvhdMP4(1, 1000))
	p, _ := newTestPinner(t, fake, nil)
	p.settle = 60 * time.Millisecond

	// t2 is ~80ms in the future; the fetch must not fire before then + settle.
	start := time.Now().Add(-1*time.Second + 80*time.Millisecond)
	p.Pin(testEvent(), start, 1*time.Second, true)

	select {
	case <-fake.requestCh:
		t.Fatal("fetch fired before the range settled")
	case <-time.After(50 * time.Millisecond):
	}
	// After the settle window elapses the fetch arrives.
	select {
	case <-fake.requestCh:
	case <-time.After(time.Second):
		t.Fatal("fetch never fired after settle")
	}
}

// TestPin_StopAbortsSettleWait proves Stop() releases a worker parked on its
// settle-wait without issuing the fetch.
func TestPin_StopAbortsSettleWait(t *testing.T) {
	fake := newFakeMediamtx(buildMvhdMP4(30, 1000))
	p, _ := newTestPinner(t, fake, nil)
	p.settle = 10 * time.Second // long enough that Stop wins the race

	start := time.Now() // t2 far in the future → the worker parks
	p.Pin(testEvent(), start, 30*time.Second, false)

	p.Stop() // must return promptly and abort the parked worker

	select {
	case <-fake.requestCh:
		t.Fatal("fetch fired despite Stop aborting the settle-wait")
	case <-time.After(100 * time.Millisecond):
	}
}

// TestPin_StopAbortsInFlightFetch proves Stop() cancels an in-flight playback
// fetch (client.Do) promptly, rather than blocking for up to clipPinTimeout
// (30s). The fake holds the response open; without a p.done-cancelled request
// context, Stop() would park on wg.Wait until the client's own timeout fired.
func TestPin_StopAbortsInFlightFetch(t *testing.T) {
	fake := newFakeMediamtx(buildMvhdMP4(30, 1000))
	fake.block() // hold the response open — the fetch will be wedged in client.Do
	p, dir := newTestPinner(t, fake, nil)
	t.Cleanup(fake.unblock) // release the still-parked handler goroutine at teardown

	// settle is already 0 (newTestPinner), so the worker goes straight to fetch.
	p.Pin(testEvent(), time.Now(), 30*time.Second, false)

	// Wait for the fetch to actually reach the server (in flight, blocked).
	fake.lastRequest(t)

	// Stop must abort the in-flight fetch and return well under clipPinTimeout.
	stopped := make(chan struct{})
	go func() { p.Stop(); close(stopped) }()
	select {
	case <-stopped:
		// Good: Stop returned promptly because the request ctx was cancelled.
	case <-time.After(2 * time.Second):
		t.Fatal("Stop() blocked on an in-flight fetch — request ctx not cancelled by Stop")
	}

	// No .mp4 should have been committed: the aborted fetch errors out before
	// writing/renaming a pinned file.
	if entries, _ := os.ReadDir(dir); len(entries) != 0 {
		t.Errorf("aborted fetch left artifacts in events dir: %d entries", len(entries))
	}
}

// ── Duration validation (the gap check) ──────────────────────────────────────

func TestPin_ShortClipFlagsGap(t *testing.T) {
	store := newTestStore(t)
	// Requested 30s, delivered only 10s → 10/30 = 33% < 75% → gap.
	fake := newFakeMediamtx(buildMvhdMP4(10, 1000))
	p, _ := newTestPinner(t, fake, store)

	ev := testEvent()
	p.Pin(ev, time.Now(), 30*time.Second, false)
	fake.lastRequest(t)

	amend := waitForAmend(t, store, ev.EventID)
	if amend.Metadata[clipMetaGap] != "true" {
		t.Errorf("short clip not flagged clip.gap=true: %v", amend.Metadata)
	}
	if amend.Metadata[clipMetaPinned] != "true" {
		t.Errorf("clip.pinned not set: %v", amend.Metadata)
	}
}

func TestPin_FullClipNoGap(t *testing.T) {
	store := newTestStore(t)
	// Requested 30s, delivered 29s → 29/30 = 97% ≥ 75% → no gap.
	fake := newFakeMediamtx(buildMvhdMP4(29, 1000))
	p, _ := newTestPinner(t, fake, store)

	ev := testEvent()
	p.Pin(ev, time.Now(), 30*time.Second, false)
	fake.lastRequest(t)

	amend := waitForAmend(t, store, ev.EventID)
	if _, ok := amend.Metadata[clipMetaGap]; ok {
		t.Errorf("full clip wrongly flagged gap: %v", amend.Metadata)
	}
	if amend.Metadata[clipMetaPinnedPath] == "" {
		t.Error("clip.pinned_path missing on a good pin")
	}
}

func TestPin_PartialFlagsPartial(t *testing.T) {
	store := newTestStore(t)
	fake := newFakeMediamtx(buildMvhdMP4(30, 1000))
	p, _ := newTestPinner(t, fake, store)

	ev := testEvent()
	p.Pin(ev, time.Now(), 30*time.Second, true) // still-open episode
	fake.lastRequest(t)

	amend := waitForAmend(t, store, ev.EventID)
	if amend.Metadata[clipMetaPartial] != "true" {
		t.Errorf("partial pin not flagged clip.partial=true: %v", amend.Metadata)
	}
}

func TestPin_CorruptBodyNoPin(t *testing.T) {
	store := newTestStore(t)
	// A non-MP4 body: duration reads 0 → the temp file is discarded, no rename,
	// no amend. A corrupt clip must never surface as "pinned".
	fake := newFakeMediamtx([]byte("this is not an mp4"))
	p, dir := newTestPinner(t, fake, store)

	p.Pin(testEvent(), time.Now().Add(-time.Minute), 30*time.Second, false)
	fake.lastRequest(t)

	time.Sleep(150 * time.Millisecond)
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if filepath.Ext(e.Name()) == ".mp4" {
			t.Fatalf("corrupt body was pinned: %s", e.Name())
		}
		if filepath.Ext(e.Name()) == ".tmp" {
			t.Fatalf("temp file leaked on discard: %s", e.Name())
		}
	}
}

func TestPin_404NoAmend(t *testing.T) {
	store := newTestStore(t)
	fake := newFakeMediamtx(nil)
	fake.status = http.StatusNotFound // inside a source-flap gap
	p, dir := newTestPinner(t, fake, store)

	p.Pin(testEvent(), time.Now(), 30*time.Second, false)
	fake.lastRequest(t)

	// No file, no amend — a 404 gap is non-fatal and produces no record.
	time.Sleep(100 * time.Millisecond)
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if filepath.Ext(e.Name()) == ".mp4" {
			t.Fatalf("404 wrote a file: %s", e.Name())
		}
	}
}

// ── mvhd duration parser ─────────────────────────────────────────────────────

func TestParseMvhdDuration(t *testing.T) {
	tests := []struct {
		name string
		blob []byte
		want time.Duration
	}{
		{"v0_30s", buildMvhdMP4(30, 1000), 30 * time.Second},
		{"v0_fractional", buildMvhdMP4(12.5, 90000), 12500 * time.Millisecond},
		{"v1_45s", buildMvhdMP4V1(45, 1000), 45 * time.Second},
		{"no_mvhd", []byte("not an mp4 at all"), 0},
		{"empty", nil, 0},
		{"truncated", []byte("mvhd\x00\x00"), 0},
		// A bare mvhd NOT nested in moov must be ignored (box-aware, not substring).
		{"mvhd_not_in_moov", box("mvhd", buildMvhdMP4(30, 1000)[16:]), 0},
		// "mvhd" bytes buried in a media payload must not be mistaken for the box.
		{"mvhd_in_payload", box("mdat", []byte("....mvhd....junk....")), 0},
		// A moov whose declared child-box size overruns is malformed → 0.
		{"overrun_child", box("moov", []byte{0xff, 0xff, 0xff, 0xff, 'm', 'v', 'h', 'd'}), 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := parseMvhdDuration(tc.blob)
			// Allow 1ms slop for float rounding.
			if d := got - tc.want; d < -time.Millisecond || d > time.Millisecond {
				t.Errorf("parseMvhdDuration = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestMp4Duration_MissingFile(t *testing.T) {
	if d := mp4Duration(filepath.Join(t.TempDir(), "nope.mp4")); d != 0 {
		t.Errorf("missing file duration = %v, want 0", d)
	}
}

func TestDeliveredMP4Duration_FallsBackToFFprobe(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "fragmented.mp4")
	if err := os.WriteFile(path, buildMvhdMP4(0, 1000), 0o644); err != nil {
		t.Fatal(err)
	}
	probe := filepath.Join(dir, "ffprobe")
	if err := os.WriteFile(probe, []byte("#!/bin/sh\nprintf '%s\\n' 15.25\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	setFFprobeBin(t, probe)
	if got := deliveredMP4Duration(context.Background(), path); got != 15250*time.Millisecond {
		t.Fatalf("deliveredMP4Duration = %v, want 15.25s", got)
	}
}

func TestDeliveredMP4Duration_MediaMTXShapedFixture(t *testing.T) {
	if _, err := exec.LookPath("ffprobe"); err != nil {
		t.Skip("ffprobe is part of the production image but unavailable on this test host")
	}
	setFFprobeBin(t, "ffprobe")
	path := filepath.Join("testdata", "mediamtx-fragmented.mp4")
	if got := mp4Duration(path); got != 0 {
		t.Fatalf("fixture mvhd duration = %v, want zero to exercise fragment fallback", got)
	}
	got := deliveredMP4Duration(context.Background(), path)
	if got < 900*time.Millisecond || got > 1100*time.Millisecond {
		t.Fatalf("fragmented fixture duration = %v, want approximately 1s", got)
	}
}

// FuzzParseMvhdDuration ensures the mvhd reader never panics or returns a
// negative duration on arbitrary input — it validates delivered clips, so it
// must be robust to truncated / adversarial mediamtx responses.
func FuzzParseMvhdDuration(f *testing.F) {
	f.Add([]byte("mvhd"))
	f.Add(buildMvhdMP4(30, 1000))
	f.Add(buildMvhdMP4V1(45, 90000))
	f.Add([]byte{})
	f.Fuzz(func(t *testing.T, b []byte) {
		if d := parseMvhdDuration(b); d < 0 {
			t.Errorf("negative duration %v from input len %d", d, len(b))
		}
	})
}

// ── safeEventFilename ─────────────────────────────────────────────────────────

func TestSafeEventFilename(t *testing.T) {
	tests := []struct{ in, want string }{
		{"//driveway/motorcycle-buffer-zone/person/#tamper-posture-9", "__driveway_motorcycle-buffer-zone_person__tamper-posture-9.mp4"},
		{"", "event.mp4"},
		{"plain", "plain.mp4"},
	}
	for _, tc := range tests {
		if got := safeEventFilename(tc.in); got != tc.want {
			t.Errorf("safeEventFilename(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

// ── getURL request shape ─────────────────────────────────────────────────────

func TestGetURL(t *testing.T) {
	p := &clipPinner{cfg: clipConfig{PlaybackBaseURL: "http://127.0.0.1:9996", Path: "driveway"}}
	start := time.Date(2026, 7, 21, 12, 30, 15, 0, time.UTC)
	got := p.getURL(start, 45*time.Second)
	u, err := url.Parse(got)
	if err != nil {
		t.Fatalf("getURL produced unparseable URL %q: %v", got, err)
	}
	q := u.Query()
	if q.Get("path") != "driveway" || q.Get("start") != "2026-07-21T12:30:15Z" || q.Get("duration") != "45s" {
		t.Errorf("getURL query = %v", q)
	}
}

// ── bikeGonePersist ──────────────────────────────────────────────────────────

func TestBikeGonePersist_StampsGoneWithClipRange(t *testing.T) {
	store := newTestStore(t)
	fake := newFakeMediamtx(buildMvhdMP4(60, 1000))
	p, _ := newTestPinner(t, fake, store)
	log := slog.New(slog.NewTextHandler(io.Discard, nil))

	now := time.Date(2026, 7, 21, 12, 0, 0, 0, time.UTC)

	// A non-GONE edge: persisted as-is, no clip metadata, no pin.
	bikePersistNonGone(store, dwellfsm.Event{At: now, StreamID: bikeStreamID, Kind: dwellfsm.EventPresent, EventID: "b#present"})
	// A gone edge: enriched with a clip range and pinned.
	goneID := bikeStreamID.Key() + "#gone-1"
	bikeGonePersist(log, store, p, dwellfsm.Event{At: now.Add(time.Hour), StreamID: bikeStreamID, Kind: dwellfsm.EventGone, EventID: goneID})

	fake.lastRequest(t) // the gone pin fired a fetch

	// The persisted gone record carries a clip range.
	gone := waitForStored(t, store, func(e protocol.EventJSON) bool {
		return e.EventID == goneID && e.Metadata[clipMetaT1] != ""
	})
	if gone.Metadata[clipMetaT1] == "" || gone.Metadata[clipMetaT2] == "" {
		t.Errorf("gone record missing clip range: %v", gone.Metadata)
	}
	// The present record must NOT carry clip metadata.
	pres := waitForStored(t, store, func(e protocol.EventJSON) bool { return e.EventID == "b#present" })
	if _, ok := pres.Metadata[clipMetaT1]; ok {
		t.Errorf("present record wrongly stamped with clip range: %v", pres.Metadata)
	}
}

// TestPinner_StopDuringConcurrentPin exercises the WaitGroup Add/Wait lifecycle:
// many Pin calls racing a Stop must not trip the race detector or the WaitGroup's
// "Add called concurrently with Wait" panic, and Stop must return once workers
// drain.
func TestPinner_StopDuringConcurrentPin(t *testing.T) {
	fake := newFakeMediamtx(buildMvhdMP4(15, 1000))
	p, _ := newTestPinner(t, fake, nil)

	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			p.Pin(testEvent(), time.Now(), 15*time.Second, false)
		}()
	}
	// Stop concurrently with the Pin storm.
	p.Stop()
	wg.Wait()
	// A second Stop is idempotent.
	p.Stop()
}

// TestPinner_PinAfterStopIsNoop: a Pin arriving after Stop must not spawn a
// worker that outlives the drain. After Stop, no file is ever written.
func TestPinner_PinAfterStopIsNoop(t *testing.T) {
	fake := newFakeMediamtx(buildMvhdMP4(15, 1000))
	p, dir := newTestPinner(t, fake, nil)
	p.Stop()

	p.Pin(testEvent(), time.Now(), 15*time.Second, false)
	// Give any (erroneously) spawned worker a chance to write.
	time.Sleep(100 * time.Millisecond)
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("readdir: %v", err)
	}
	if len(entries) != 0 {
		t.Fatalf("Pin after Stop wrote %d files, want 0", len(entries))
	}
}

// ── faststart remux ──────────────────────────────────────────────────────────

// writeStubFFmpeg writes an executable shell script that mimics the pieces of
// ffmpeg the remux uses: it locates the "-i <src>" argument and the final
// positional argument (the output path) and copies src → output verbatim, so a
// synthetic mvhd blob survives the "remux" and still parses to a duration. If
// the environment variable STUB_FFMPEG_FAIL is set it exits non-zero instead
// (to exercise the failure→fallback path). Returns the script path.
func writeStubFFmpeg(t *testing.T, fail bool) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "ffmpeg-stub.sh")
	script := `#!/bin/sh
if [ -n "$STUB_FFMPEG_FAIL" ]; then
  echo "stub ffmpeg forced failure" 1>&2
  exit 1
fi
src=""
out=""
while [ $# -gt 0 ]; do
  case "$1" in
    -i) src="$2"; shift 2 ;;
    -*) # flags: -y, -loglevel error, -c copy, -movflags +faststart, -f mp4
        # some take a value; consume conservatively.
        case "$1" in
          -y) shift ;;
          *) shift 2 ;;
        esac ;;
    *) out="$1"; shift ;;
  esac
done
if [ -z "$src" ] || [ -z "$out" ]; then
  echo "stub ffmpeg: missing src/out (src=$src out=$out)" 1>&2
  exit 2
fi
cp "$src" "$out"
`
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatalf("write stub ffmpeg: %v", err)
	}
	if fail {
		t.Setenv("STUB_FFMPEG_FAIL", "1")
	}
	return path
}

// TestFaststartRemux_Success: with a working ffmpeg stub, the remux produces a
// sibling temp file whose duration still parses, and faststartRemux returns it.
func TestFaststartRemux_Success(t *testing.T) {
	setFFmpegBin(t, writeStubFFmpeg(t, false))
	dir := t.TempDir()
	src := filepath.Join(dir, "in.mp4")
	if err := os.WriteFile(src, buildMvhdMP4(15, 1000), 0o644); err != nil {
		t.Fatal(err)
	}
	p := &clipPinner{cfg: clipConfig{EventsDir: dir}, log: slog.New(slog.NewTextHandler(io.Discard, nil))}
	out, err := p.faststartRemux(context.Background(), src)
	if err != nil {
		t.Fatalf("faststartRemux: %v", err)
	}
	if out == src {
		t.Fatal("remux returned the source path, want a new temp file")
	}
	if got := mp4Duration(out); got != 15*time.Second {
		t.Fatalf("remuxed duration = %v, want 15s", got)
	}
	// Source is left untouched (the caller removes it).
	if _, err := os.Stat(src); err != nil {
		t.Fatalf("source removed by remux: %v", err)
	}
}

// TestFaststartRemux_Disabled: an empty ffmpegBin yields errFFmpegDisabled and
// leaves the source untouched (the caller commits it).
func TestFaststartRemux_Disabled(t *testing.T) {
	setFFmpegBin(t, "")
	dir := t.TempDir()
	src := filepath.Join(dir, "in.mp4")
	if err := os.WriteFile(src, buildMvhdMP4(10, 1000), 0o644); err != nil {
		t.Fatal(err)
	}
	p := &clipPinner{cfg: clipConfig{EventsDir: dir}, log: slog.New(slog.NewTextHandler(io.Discard, nil))}
	if _, err := p.faststartRemux(context.Background(), src); err == nil {
		t.Fatal("faststartRemux with empty ffmpegBin should error")
	}
}

// TestFaststartRemux_MissingBinary: a non-existent ffmpeg errors (not found).
func TestFaststartRemux_MissingBinary(t *testing.T) {
	setFFmpegBin(t, filepath.Join(t.TempDir(), "does-not-exist-ffmpeg"))
	dir := t.TempDir()
	src := filepath.Join(dir, "in.mp4")
	if err := os.WriteFile(src, buildMvhdMP4(10, 1000), 0o644); err != nil {
		t.Fatal(err)
	}
	p := &clipPinner{cfg: clipConfig{EventsDir: dir}, log: slog.New(slog.NewTextHandler(io.Discard, nil))}
	if _, err := p.faststartRemux(context.Background(), src); err == nil {
		t.Fatal("faststartRemux with missing binary should error")
	}
}

// TestFaststartRemux_FFmpegFailureFallback: an ffmpeg that exits non-zero yields
// an error (the caller then commits the un-remuxed file). No output temp leaks.
func TestFaststartRemux_FFmpegFailureFallback(t *testing.T) {
	setFFmpegBin(t, writeStubFFmpeg(t, true))
	dir := t.TempDir()
	src := filepath.Join(dir, "in.mp4")
	if err := os.WriteFile(src, buildMvhdMP4(10, 1000), 0o644); err != nil {
		t.Fatal(err)
	}
	p := &clipPinner{cfg: clipConfig{EventsDir: dir}, log: slog.New(slog.NewTextHandler(io.Discard, nil))}
	if _, err := p.faststartRemux(context.Background(), src); err == nil {
		t.Fatal("faststartRemux with a failing ffmpeg should error")
	}
	// No leftover remux temp file (only the source remains).
	entries, _ := os.ReadDir(dir)
	if len(entries) != 1 {
		t.Fatalf("remux failure left %d files, want 1 (source only)", len(entries))
	}
}

// TestPin_RemuxProducesFile: end-to-end with a working ffmpeg stub, Pin writes
// the final .mp4 (remuxed) and appends the pinned amendment.
func TestPin_RemuxProducesFile(t *testing.T) {
	store := newTestStore(t)
	fake := newFakeMediamtx(buildMvhdMP4(15, 1000))
	p, dir := newTestPinner(t, fake, store)
	setFFmpegBin(t, writeStubFFmpeg(t, false)) // override newTestPinner's disable

	ev := testEvent()
	p.Pin(ev, time.Now(), 15*time.Second, false)
	path := waitForFile(t, dir)
	if got := mp4Duration(path); got != 15*time.Second {
		t.Fatalf("pinned (remuxed) duration = %v, want 15s", got)
	}
	amend := waitForAmend(t, store, ev.EventID)
	if amend.Metadata[clipMetaRemuxed] != "true" {
		t.Fatalf("remuxed pin: clip.remuxed = %q, want true", amend.Metadata[clipMetaRemuxed])
	}
}

// TestPin_RemuxFailureStillPins: when ffmpeg fails, Pin commits the un-remuxed
// file (the fix degrades gracefully — a pin is never dropped over a remux error)
// and does NOT mark it remuxed (the dashboard must not trust its native duration).
func TestPin_RemuxFailureStillPins(t *testing.T) {
	store := newTestStore(t)
	fake := newFakeMediamtx(buildMvhdMP4(15, 1000))
	p, dir := newTestPinner(t, fake, store)
	setFFmpegBin(t, writeStubFFmpeg(t, true)) // failing ffmpeg

	ev := testEvent()
	p.Pin(ev, time.Now(), 15*time.Second, false)
	path := waitForFile(t, dir)
	if got := mp4Duration(path); got != 15*time.Second {
		t.Fatalf("fallback pinned duration = %v, want 15s", got)
	}
	amend := waitForAmend(t, store, ev.EventID)
	if _, ok := amend.Metadata[clipMetaRemuxed]; ok {
		t.Fatalf("fallback pin should NOT set clip.remuxed, got %q", amend.Metadata[clipMetaRemuxed])
	}
}

// ── servePinnedClip (notifier :9093 handler) ─────────────────────────────────

// TestServePinnedClip_ServesAndSanitizes covers the pinned-file route: it serves
// a real file by event_id (mapped through safeEventFilename), 404s a missing id,
// 400s an empty id, rejects non-GET, and cannot be walked out of the events dir.
func TestServePinnedClip_ServesAndSanitizes(t *testing.T) {
	dir := t.TempDir()
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := servePinnedClip(dir, log)

	// The event_id used by the pinner carries '/' and '#'; the file on disk is the
	// safeEventFilename mapping of it.
	eventID := personStreamID.Key() + "#person-at-bike-123"
	body := buildMvhdMP4(15, 1000)
	if err := os.WriteFile(filepath.Join(dir, safeEventFilename(eventID)), body, 0o644); err != nil {
		t.Fatal(err)
	}

	// Happy path: the raw event_id resolves to the on-disk file.
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/events/pinned/"+url.PathEscape(eventID), nil)
	req.SetPathValue("event_id", eventID)
	h(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET pinned = %d, want 200", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "video/mp4" {
		t.Fatalf("Content-Type = %q, want video/mp4", ct)
	}
	if rec.Body.Len() != len(body) {
		t.Fatalf("served %d bytes, want %d", rec.Body.Len(), len(body))
	}

	// Missing file → 404.
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodGet, "/api/events/pinned/nope", nil)
	req.SetPathValue("event_id", "nope")
	h(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("missing id = %d, want 404", rec.Code)
	}

	// Empty id → 400.
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodGet, "/api/events/pinned/", nil)
	req.SetPathValue("event_id", "")
	h(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("empty id = %d, want 400", rec.Code)
	}

	// Non-GET → 405.
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodPost, "/api/events/pinned/x", nil)
	req.SetPathValue("event_id", "x")
	h(rec, req)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST = %d, want 405", rec.Code)
	}

	// Traversal attempt: safeEventFilename collapses separators to '_', so the
	// resolved name is a single flat file under dir — never an escape. A crafted
	// "../../etc/passwd" maps to a harmless in-dir filename that does not exist.
	rec = httptest.NewRecorder()
	trav := "../../etc/passwd"
	req = httptest.NewRequest(http.MethodGet, "/api/events/pinned/"+url.PathEscape(trav), nil)
	req.SetPathValue("event_id", trav)
	h(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("traversal id = %d, want 404 (mapped to a non-existent in-dir file)", rec.Code)
	}
}

// TestServePinnedClip_RejectsSymlink: a symlink leaf inside the events dir
// pointing outside it must not be served (Lstat rejection).
func TestServePinnedClip_RejectsSymlink(t *testing.T) {
	dir := t.TempDir()
	outside := filepath.Join(t.TempDir(), "secret.mp4")
	if err := os.WriteFile(outside, []byte("SECRET"), 0o644); err != nil {
		t.Fatal(err)
	}
	eventID := "evil"
	link := filepath.Join(dir, safeEventFilename(eventID))
	if err := os.Symlink(outside, link); err != nil {
		t.Skipf("symlink unsupported: %v", err)
	}
	h := servePinnedClip(dir, slog.New(slog.NewTextHandler(io.Discard, nil)))
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/events/pinned/"+eventID, nil)
	req.SetPathValue("event_id", eventID)
	h(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("symlink leaf served with %d, want 404 (Lstat should reject)", rec.Code)
	}
}

// TestServePinnedClip_RejectsFIFO: a non-regular file (named pipe) inside the
// events dir must not be served, and must not hang. O_NONBLOCK makes the open of
// a writer-less FIFO return immediately; the IsRegular() check then 404s it. The
// handler must complete well within the timeout — a regression to a blocking
// O_RDONLY open (no O_NONBLOCK) would hang here with no writer end.
func TestServePinnedClip_RejectsFIFO(t *testing.T) {
	dir := t.TempDir()
	eventID := "fifo"
	fifo := filepath.Join(dir, safeEventFilename(eventID))
	if err := syscall.Mkfifo(fifo, 0o644); err != nil {
		t.Skipf("mkfifo unsupported: %v", err)
	}
	h := servePinnedClip(dir, slog.New(slog.NewTextHandler(io.Discard, nil)))
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/events/pinned/"+eventID, nil)
	req.SetPathValue("event_id", eventID)
	done := make(chan struct{})
	go func() { h(rec, req); close(done) }()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("servePinnedClip hung on a FIFO leaf — O_NONBLOCK missing?")
	}
	if rec.Code != http.StatusNotFound {
		t.Fatalf("FIFO leaf served with %d, want 404 (non-regular rejected)", rec.Code)
	}
}

// TestFaststartRemuxArgs_TranscodesAudioForIOS pins the argv: video is a
// stream copy, the optional audio track is re-encoded to AAC (the camera's
// 'ipcm' PCM does not open in AVFoundation), and faststart is kept.
func TestFaststartRemuxArgs_TranscodesAudioForIOS(t *testing.T) {
	got := strings.Join(faststartRemuxArgs("in.mp4", "out.mp4"), " ")
	for _, want := range []string{"-i in.mp4", "-map 0:v:0", "-map 0:a?", "-c:v copy", "-c:a aac",
		"-movflags +faststart", "-f mp4 out.mp4"} {
		if !strings.Contains(got, want) {
			t.Errorf("argv %q missing %q", got, want)
		}
	}
	if strings.Contains(got, "-c copy") {
		t.Errorf("argv %q still stream-copies the audio", got)
	}
}

// TestFaststartRemux_RealFFmpegReplacesIPCMWithAAC runs the real ffmpeg (when
// installed) on an MP4 with an 'ipcm' audio track, the shape MediaMTX records.
func TestFaststartRemux_RealFFmpegReplacesIPCMWithAAC(t *testing.T) {
	bin, err := exec.LookPath("ffmpeg")
	if err != nil {
		t.Skip("ffmpeg not installed")
	}
	probe, err := exec.LookPath("ffprobe")
	if err != nil {
		t.Skip("ffprobe not installed")
	}
	setFFmpegBin(t, bin)
	dir := t.TempDir()
	src := filepath.Join(dir, "in.mp4")
	gen := exec.Command(bin, "-y", "-loglevel", "error",
		"-f", "lavfi", "-i", "testsrc=duration=1:size=64x64:rate=10",
		"-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000:duration=1",
		"-c:v", "mpeg4", "-c:a", "pcm_s16be", "-f", "mp4", src)
	if out, err := gen.CombinedOutput(); err != nil {
		t.Skipf("cannot build the ipcm fixture with this ffmpeg: %v %s", err, out)
	}
	p := &clipPinner{cfg: clipConfig{EventsDir: dir}, log: slog.New(slog.NewTextHandler(io.Discard, nil))}
	out, err := p.faststartRemux(context.Background(), src)
	if err != nil {
		t.Fatalf("faststartRemux: %v", err)
	}
	streams, err := exec.Command(probe, "-v", "error", "-show_entries", "stream=codec_type,codec_name",
		"-of", "csv=p=0", out).Output()
	if err != nil {
		t.Fatal(err)
	}
	got := strings.TrimSpace(string(streams))
	if !strings.Contains(got, "mpeg4,video") || !strings.Contains(got, "aac,audio") || strings.Contains(got, "pcm") {
		t.Fatalf("remuxed streams = %q, want copied video and AAC audio", got)
	}
}
