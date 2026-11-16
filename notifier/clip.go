// clip.go — the clip layer glue.
//
// Events are the source of truth; clips are artifacts keyed by event ID, virtual
// by default. This file does two things, both off the alert hot path:
//
//  1. Range stamping (synchronous, no I/O). Every alert-class event carries a
//     padded time range in its metadata:
//
//     clip.t1  = <episode PRESENT edge> − clipPadPre   (RFC3339)
//     clip.t2  = <alert time>           + clipPadPost  (RFC3339)
//
//     The dashboard plays that range through the playback proxy
//     (GET /clips/get?path=driveway&start=clip.t1&duration=clip.t2−clip.t1).
//     The range is the source of truth for playback; the pinned file below is
//     for retention, not playback.
//
//  2. Pinning (asynchronous, must NEVER block the push). On an alert, the pinner
//     materializes the range to /data/events/<event_id>.mp4 via mediamtx's
//     playback API (GET :9996/get?path&start&duration), validates the delivered
//     duration against what was requested (the Frigate validate-before-trust
//     lesson), and appends a follow-up history record carrying:
//
//     clip.pinned      = "true"
//     clip.pinned_path = /data/events/<event_id>.mp4
//     clip.gap         = "true"   (only if delivered < 75% of requested)
//     clip.partial     = "true"   (only if the episode was still open)
//
// The follow-up record reuses the same event_id so the dashboard can correlate
// it with the alert. Pinning failures are logged, never fatal — a wedged clip
// fetch must not delay a theft push or take down the notifier.
package main

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
)

// Remux sentinel errors.
var (
	// errFFmpegDisabled means ffmpegBin was cleared (tests, or an explicit opt-out).
	errFFmpegDisabled = errors.New("ffmpeg remux disabled")
	// errRemuxUnreadable means the remuxed file failed the post-remux duration read.
	errRemuxUnreadable = errors.New("remuxed file has unreadable duration")
)

const (
	// clipPadPre extends the range backward from the episode's PRESENT edge so
	// the clip opens with lead-in context (a 2s camera IDR interval means the cut
	// can land up to ~3s early anyway; the pad dominates that).
	clipPadPre = 10 * time.Second
	// clipPadPost extends the range forward from the alert instant.
	clipPadPost = 5 * time.Second
	// clipShortFraction: a delivered clip shorter than this fraction of the
	// requested duration is flagged clip.gap=true (source flap / truncation).
	clipShortFraction = 0.75
	// clipPinTimeout bounds the mediamtx playback fetch. The POC measured 23ms
	// for a 30s clip; a multi-second timeout is generous headroom, and bounding
	// it keeps a wedged fetch from leaking a goroutine.
	clipPinTimeout = 30 * time.Second
	// clipSettle is the margin waited past the range end (clip.t2) before
	// fetching, so the recorder has flushed the post-roll seconds the range asks
	// for. clip.t2 is alertTime + clipPadPost, i.e. up to clipPadPost in the
	// future when the alert fires; without this wait the pinned file would be
	// truncated at "now" and always flagged short. The dashboard, which streams
	// the range live on demand, is unaffected — this only shapes the pin.
	clipSettle = 3 * time.Second
	// clipMaxBytes caps the pinned-file download (defence against a runaway
	// stream). ~390 MB/h → a padded alert clip is well under 100 MB; 512 MB is
	// generous headroom for a long partial episode.
	clipMaxBytes = 512 << 20
	// clipRemuxTimeout bounds the faststart remux (a video stream copy plus an
	// 8 kHz audio transcode, well under a second for a tens-of-seconds clip). Given its own budget rather than sharing the fetch
	// deadline so a slow download can't starve the remux into a fallback.
	clipRemuxTimeout = 20 * time.Second
	// clipProbeTimeout bounds the ffprobe fallback used for fragmented MP4s.
	// MediaMTX deliberately writes mvhd.duration=0 and stores the real duration
	// in movie fragments, so the small in-process mvhd reader cannot validate
	// its otherwise-playable /get responses on its own.
	clipProbeTimeout = 5 * time.Second
	// clipMaxInFlight bounds asynchronous pin work. Pin is called from the alert
	// path and acquires a slot without waiting; overflow is shed and counted
	// rather than spawning an unbounded goroutine backlog during recorder stalls.
	clipMaxInFlight = 4
)

// clip metadata keys (flat, because dwellfsm.Event.Metadata is map[string]string).
const (
	clipMetaT1         = "clip.t1"
	clipMetaT2         = "clip.t2"
	clipMetaPinned     = "clip.pinned"
	clipMetaPinnedPath = "clip.pinned_path"
	clipMetaGap        = "clip.gap"
	clipMetaPartial    = "clip.partial"
	clipMetaRemuxed    = "clip.remuxed"
)

// clipConfig holds the clip-layer runtime configuration. Loaded once at startup.
type clipConfig struct {
	// PlaybackBaseURL is the mediamtx playback API base (default the Nano-local
	// http://127.0.0.1:9996).
	PlaybackBaseURL string
	// Path is the mediamtx recording path name (default "driveway").
	Path string
	// EventsDir is where pinned files land (default /data/events).
	EventsDir string
	// Enabled turns pinning on. Range stamping always runs; pinning is gated so a
	// device without mediamtx (or with a bad EventsDir) still emits ranges.
	Enabled bool
}

func loadClipConfig() clipConfig {
	return clipConfig{
		PlaybackBaseURL: strings.TrimRight(envOr("CLIP_PLAYBACK_URL", "http://127.0.0.1:9996"), "/"),
		Path:            envOr("CLIP_PATH", "driveway"),
		EventsDir:       envOr("CLIP_EVENTS_DIR", "/data/events"),
		// Opt-in: pinning needs a MediaMTX-style recorder with a playback API,
		// which the public compose stack does not ship.
		Enabled: os.Getenv("CLIP_PIN_ENABLED") == "1",
	}
}

// withClipRange returns a copy of md with the padded clip range stamped
// (clip.t1, clip.t2 as RFC3339). t1 is the episode PRESENT edge, t2 is the alert
// instant; padding is applied here. A nil md yields a fresh map. Pure: no I/O,
// safe on the alert hot path.
func withClipRange(md map[string]string, episodeStart, alertAt time.Time) map[string]string {
	out := make(map[string]string, len(md)+2)
	for k, v := range md {
		out[k] = v
	}
	t1 := episodeStart.Add(-clipPadPre)
	t2 := alertAt.Add(clipPadPost)
	// Guard against a caller passing a zero or inverted episode start: never emit
	// a range whose end precedes its start.
	if !t1.Before(t2) {
		t1 = t2.Add(-(clipPadPre + clipPadPost))
	}
	out[clipMetaT1] = t1.UTC().Format(time.RFC3339)
	out[clipMetaT2] = t2.UTC().Format(time.RFC3339)
	// Motorcycle box union over the same window, for the description crop. The
	// tracker only has frames up to now, so a future t2 simply ends at the alert.
	if stamp := clipBikeBoxes.Union(t1, t2); stamp != "" {
		out[clipMetaBikeBox] = stamp
	}
	if stamp := clipBikeBoxes.CropZone(); stamp != "" {
		out[clipMetaCropZone] = stamp
	}
	return out
}

// clipPinner materializes alert-event clip ranges to disk via mediamtx's
// playback API. Construct with newClipPinner; call Pin (non-blocking) from an
// alert dispatch. All methods are safe for concurrent use.
type clipPinner struct {
	cfg     clipConfig
	log     *slog.Logger
	client  *http.Client
	store   historyStore // nil disables the follow-up history amendment
	metrics *notifierMetrics
	slots   chan struct{}

	// settle is the margin waited past clip.t2 before fetching (default
	// clipSettle); tests set it to 0 to avoid a real-time wait.
	settle time.Duration

	// done is closed by Stop() so in-flight pin workers waiting for their range
	// to be recorded abort promptly on shutdown instead of parking. wg tracks
	// spawned workers so Stop() can wait for them to drain.
	//
	// mu serializes Pin's wg.Add against Stop's wg.Wait (a WaitGroup forbids a
	// positive Add racing a Wait) and gates Pin off once stopped, so a Pin that
	// arrives after shutdown is a clean no-op rather than a spawned worker that
	// outlives the drain.
	mu      sync.Mutex
	stopped bool
	done    chan struct{}
	wg      sync.WaitGroup

	// ctx is the pinner-lifetime parent context; cancelCtx cancels it. Stop()
	// cancels it (alongside closing done) so an in-flight playback fetch under
	// clipPinTimeout is aborted promptly rather than blocking Stop() for up to
	// the full timeout. Every request context is derived from ctx.
	ctx       context.Context
	cancelCtx context.CancelFunc
}

// newClipPinner constructs a pinner. client defaults to a plain http.Client when
// nil (tests inject an httptest-backed one via the base URL). store may be nil.
func newClipPinner(cfg clipConfig, log *slog.Logger, store historyStore, client *http.Client, metrics *notifierMetrics) *clipPinner {
	if client == nil {
		client = &http.Client{}
	}
	ctx, cancel := context.WithCancel(context.Background())
	return &clipPinner{
		cfg:       cfg,
		log:       log,
		client:    client,
		store:     store,
		metrics:   metrics,
		slots:     make(chan struct{}, clipMaxInFlight),
		settle:    clipSettle,
		done:      make(chan struct{}),
		ctx:       ctx,
		cancelCtx: cancel,
	}
}

// Stop signals in-flight pin workers to abort their settle-wait and waits for
// them to drain. Idempotent; safe to call on a nil pinner (no-op).
func (p *clipPinner) Stop() {
	if p == nil {
		return
	}
	p.mu.Lock()
	if !p.stopped {
		p.stopped = true
		close(p.done)
		// Cancel the pinner context so an in-flight playback fetch (client.Do
		// under clipPinTimeout) aborts now instead of blocking Stop() for up to
		// the full timeout.
		p.cancelCtx()
	}
	p.mu.Unlock()
	// Wait outside the lock so a worker's own path never contends with Stop; the
	// stopped flag already prevents any new Pin from calling wg.Add concurrently.
	p.wg.Wait()
}

// Pin materializes the clip range [start, start+duration] for ev to
// /data/events/<event_id>.mp4, off the caller's goroutine. It returns
// immediately; the fetch, duration validation, and history amendment all run in
// a spawned goroutine so a slow or wedged mediamtx never blocks the alert push.
//
// start is the padded range start (clip.t1); duration is clip.t2 − clip.t1.
// partial marks an episode that was still open at alert time (t1→now pinned).
func (p *clipPinner) Pin(ev dwellfsm.Event, start time.Time, duration time.Duration, partial bool) {
	if p == nil || !p.cfg.Enabled {
		return
	}
	if p.metrics != nil {
		p.metrics.clipPinAttempts.Add(1)
	}
	if duration <= 0 {
		if p.metrics != nil {
			p.metrics.clipPinFailure.Add(1)
		}
		p.log.Warn("clip_pin_skipped", "reason", "non_positive_duration", "event_id", ev.EventID)
		return
	}
	// Register the worker under the lock so wg.Add cannot race Stop's wg.Wait, and
	// drop the pin entirely once stopped (no worker outlives the drain).
	p.mu.Lock()
	if p.stopped {
		p.mu.Unlock()
		if p.metrics != nil {
			p.metrics.clipPinFailure.Add(1)
		}
		p.log.Warn("clip_pin_skipped", "reason", "stopped", "event_id", ev.EventID)
		return
	}
	select {
	case p.slots <- struct{}{}:
	default:
		p.mu.Unlock()
		if p.metrics != nil {
			p.metrics.clipPinFailure.Add(1)
		}
		p.log.Warn("clip_pin_skipped", "reason", "capacity", "event_id", ev.EventID, "max_in_flight", clipMaxInFlight)
		return
	}
	p.wg.Add(1)
	if p.metrics != nil {
		p.metrics.clipPinInFlight.Add(1)
	}
	p.mu.Unlock()
	go func() {
		defer func() {
			<-p.slots
			if p.metrics != nil {
				p.metrics.clipPinInFlight.Add(-1)
			}
			p.wg.Done()
		}()
		if p.pin(ev, start, duration, partial) {
			if p.metrics != nil {
				p.metrics.clipPinSuccess.Add(1)
			}
		} else if p.metrics != nil {
			p.metrics.clipPinFailure.Add(1)
		}
	}()
}

// pin is the async worker: wait for the range to be recorded → fetch → validate
// → amend history. Runs on its own goroutine (spawned by Pin). Every failure
// logs and returns; none is fatal.
func (p *clipPinner) pin(ev dwellfsm.Event, start time.Time, duration time.Duration, partial bool) bool {
	// Wait until the range end (start+duration = clip.t2) has actually been
	// recorded before fetching, else the post-roll (clip.t2 is up to clipPadPost
	// in the future at alert time) is silently truncated and every clip is flagged
	// short. Bounded by clipSettle margin past t2. A closed episode whose t2 is
	// already in the past waits only the settle margin.
	t2 := start.Add(duration)
	if wait := time.Until(t2) + p.settle; p.settle > 0 && wait > 0 {
		// Cap the wait so a far-future t2 (clock skew) can't park the goroutine
		// indefinitely; the padded ranges are seconds, not minutes.
		if maxWait := duration + p.settle; wait > maxWait {
			wait = maxWait
		}
		timer := time.NewTimer(wait)
		select {
		case <-p.done:
			timer.Stop()
			return false
		case <-timer.C:
		}
	}

	// Derive from p.ctx (cancelled by Stop) so a wedged fetch is aborted promptly
	// on shutdown instead of blocking Stop() for up to the full clipPinTimeout.
	// p.ctx cancellation propagates to this derived context, so no separate
	// done→cancel bridge goroutine is needed.
	ctx, cancel := context.WithTimeout(p.ctx, clipPinTimeout)
	defer cancel()

	if err := os.MkdirAll(p.cfg.EventsDir, 0o755); err != nil {
		p.log.Warn("clip_pin_failed", "reason", "mkdir", "err", err.Error(), "dir", p.cfg.EventsDir)
		return false
	}
	dest := filepath.Join(p.cfg.EventsDir, safeEventFilename(ev.EventID))

	getURL := p.getURL(start, duration)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, getURL, nil)
	if err != nil {
		p.log.Warn("clip_pin_failed", "reason", "build_request", "err", err.Error())
		return false
	}
	resp, err := p.client.Do(req)
	if err != nil {
		p.log.Warn("clip_pin_failed", "reason", "fetch", "err", err.Error(), "url", getURL)
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		// A 404 inside a source-flap gap is expected and non-fatal.
		p.log.Warn("clip_pin_failed", "reason", "status", "status", resp.StatusCode, "url", getURL)
		return false
	}

	// Download to a temp file, VALIDATE, then rename only on success — a
	// truncated or oversized body must never surface as a "pinned" .mp4.
	tmp, err := os.CreateTemp(p.cfg.EventsDir, "clip-*.mp4.tmp")
	if err != nil {
		p.log.Warn("clip_pin_failed", "reason", "temp", "err", err.Error())
		return false
	}
	tmpName := tmp.Name()
	// Read one byte past the cap so an oversized body is detected (io.Copy would
	// otherwise silently stop at the limit and look like a clean short read).
	n, err := io.Copy(tmp, io.LimitReader(resp.Body, clipMaxBytes+1))
	closeErr := tmp.Close()
	if err != nil || closeErr != nil {
		os.Remove(tmpName)
		p.log.Warn("clip_pin_failed", "reason", "write", "err", errStr(err), "close_err", errStr(closeErr))
		return false
	}
	if n > clipMaxBytes {
		os.Remove(tmpName)
		p.log.Warn("clip_pin_failed", "reason", "oversize", "bytes", n, "cap", clipMaxBytes)
		return false
	}

	// Validate delivered vs requested duration (the Frigate lesson) on the TEMP
	// file, before committing it. A zero/unreadable duration means the body is
	// not a usable MP4 — discard rather than pin a corrupt artifact.
	probeCtx, probeCancel := context.WithTimeout(p.ctx, clipProbeTimeout)
	delivered := deliveredMP4Duration(probeCtx, tmpName)
	probeCancel()
	if delivered <= 0 {
		os.Remove(tmpName)
		p.log.Warn("clip_pin_failed", "reason", "unreadable_duration", "bytes", n)
		return false
	}
	gap := delivered < time.Duration(float64(duration)*clipShortFraction)

	// Remux the validated temp file into the final .mp4 with +faststart so the
	// moov (with its up-front duration) precedes mdat. mediamtx's /get delivers
	// fragmented MP4 with no leading movie duration, which makes the browser's
	// video.duration grow as fragments arrive; a faststart remux gives the pinned
	// file a correct duration immediately and enables instant seek. This is a
	// stream copy (-c copy), no re-encode — milliseconds. Validation already ran
	// on the pre-remux temp file above, so the gap verdict is unaffected.
	//
	// On any failure (ffmpeg absent, remux error) we fall back to committing the
	// un-remuxed temp file (which plays today) and log once — the fix degrades
	// gracefully rather than dropping the clip.
	//
	// The remux gets its OWN bounded context, not the fetch ctx (already partly
	// spent by the download): a slow-but-successful fetch must not leave ffmpeg a
	// near-zero deadline and force a needless fallback. It still derives from
	// p.ctx so Stop() aborts it.
	// faststartRemuxed records whether the committed file is the faststart remux
	// (correct up-front duration) or the un-remuxed fMP4 fallback. It is written to
	// the amendment as clip.remuxed so the dashboard knows whether the file's own
	// video.duration can be trusted (remuxed) or must be labelled from the range
	// metadata (fallback fMP4 whose native duration still grows).
	faststartRemuxed := false
	remuxCtx, remuxCancel := context.WithTimeout(p.ctx, clipRemuxTimeout)
	remuxed, remuxErr := p.faststartRemux(remuxCtx, tmpName)
	remuxCancel()
	if remuxErr != nil {
		p.log.Warn("clip_remux_skipped", "reason", "remux_failed", "err", remuxErr.Error(), "event_id", ev.EventID)
		if renameErr := os.Rename(tmpName, dest); renameErr != nil {
			os.Remove(tmpName)
			p.log.Warn("clip_pin_failed", "reason", "rename", "err", renameErr.Error())
			return false
		}
	} else {
		// Rename the remuxed file into place FIRST, and only remove the validated
		// source once the commit has succeeded — so a failed rename never destroys
		// both candidates (leaving no pinned file at all).
		if renameErr := os.Rename(remuxed, dest); renameErr != nil {
			os.Remove(remuxed)
			p.log.Warn("clip_remux_skipped", "reason", "rename_remuxed", "err", renameErr.Error(), "event_id", ev.EventID)
			// Fall back to committing the un-remuxed validated source.
			if fbErr := os.Rename(tmpName, dest); fbErr != nil {
				os.Remove(tmpName)
				p.log.Warn("clip_pin_failed", "reason", "rename", "err", fbErr.Error())
				return false
			}
		} else {
			os.Remove(tmpName)
			faststartRemuxed = true
		}
	}
	p.log.Info(
		"clip_pinned",
		"event_id", ev.EventID,
		"path", dest,
		"bytes", n,
		"requested", duration.String(),
		"delivered", delivered.String(),
		"gap", gap,
		"partial", partial,
		"remuxed", faststartRemuxed,
	)

	p.amendHistory(ev, dest, gap, partial, faststartRemuxed)
	return true
}

// ffmpegBin is the ffmpeg executable used for the faststart remux. A package
// var (not a const) so tests can point it at a stub or an empty string.
var ffmpegBin = "ffmpeg"

// faststartRemux stream-copies src into a sibling temp .mp4 with
// -movflags +faststart (moov relocated ahead of mdat, giving the file an
// up-front duration). It returns the path of the remuxed temp file on success;
// the caller renames it into place and removes src. On any error (ffmpeg not on
// PATH, non-zero exit) it returns the error and leaves src untouched so the
// caller can commit the original. No re-encode — this is a container rewrite.
// faststartRemuxArgs is the ffmpeg argv for a pinned clip. The video is a
// stream copy. The camera's audio arrives from MediaMTX as ISO integer PCM
// ('ipcm', 8 kHz mono), which Apple's AVFoundation cannot open in an MP4, so
// the iPhone app downloaded clips it could not play; it is transcoded to AAC
// (32 kb/s, a fraction of a second for a 75 s clip). Clips without audio stay
// video-only ("0:a?"). -movflags +faststart relocates moov. argv slice, never
// a shell string.
func faststartRemuxArgs(src, out string) []string {
	return []string{
		"-y",
		"-loglevel", "error",
		"-i", src,
		"-map", "0:v:0",
		"-map", "0:a?",
		"-c:v", "copy",
		"-c:a", "aac",
		"-b:a", "32k",
		"-movflags", "+faststart",
		"-f", "mp4",
		out,
	}
}

func (p *clipPinner) faststartRemux(ctx context.Context, src string) (string, error) {
	if ffmpegBin == "" {
		return "", errFFmpegDisabled
	}
	bin, err := exec.LookPath(ffmpegBin)
	if err != nil {
		return "", fmt.Errorf("ffmpeg not found: %w", err)
	}
	out, err := os.CreateTemp(p.cfg.EventsDir, "clip-fs-*.mp4.tmp")
	if err != nil {
		return "", fmt.Errorf("create remux temp: %w", err)
	}
	outName := out.Name()
	// ffmpeg writes the file itself; close our handle so it can (and remove the
	// zero-byte placeholder on any failure path below).
	_ = out.Close()

	cmd := exec.CommandContext(ctx, bin, faststartRemuxArgs(src, outName)...)
	var stderr strings.Builder
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		os.Remove(outName)
		return "", fmt.Errorf("ffmpeg remux: %w (%s)", err, strings.TrimSpace(stderr.String()))
	}
	// Sanity: the remuxed file must still parse to a positive duration. A remux
	// that silently produced an unreadable file must not replace the good temp.
	if mp4Duration(outName) <= 0 {
		os.Remove(outName)
		return "", errRemuxUnreadable
	}
	return outName, nil
}

// getURL builds the mediamtx playback GET for [start, start+duration].
func (p *clipPinner) getURL(start time.Time, duration time.Duration) string {
	q := url.Values{}
	q.Set("path", p.cfg.Path)
	q.Set("start", start.UTC().Format(time.RFC3339))
	// mediamtx accepts a Go-style duration string (e.g. "45s").
	q.Set("duration", strconv.Itoa(int(duration.Round(time.Second)/time.Second))+"s")
	return p.cfg.PlaybackBaseURL + "/get?" + q.Encode()
}

// amendHistory appends a follow-up history record carrying the pinned-file
// metadata, keyed on the same event_id as the alert. No-op when history is off.
func (p *clipPinner) amendHistory(ev dwellfsm.Event, dest string, gap, partial, remuxed bool) {
	if p.store == nil {
		return
	}
	md := map[string]string{
		clipMetaPinned:     "true",
		clipMetaPinnedPath: dest,
	}
	// clip.remuxed=true means the pinned file is the faststart remux with a
	// correct up-front duration; the dashboard trusts its native video.duration.
	// Absent (fallback fMP4) it labels from the range metadata instead.
	if remuxed {
		md[clipMetaRemuxed] = "true"
	}
	// Carry the clip range forward so this amendment is itself playable: a
	// history consumer that selects the newest record by event_id (rather than
	// merging) must still find clip.t1/t2 here, not just on the original alert.
	if v := ev.Metadata[clipMetaT1]; v != "" {
		md[clipMetaT1] = v
	}
	if v := ev.Metadata[clipMetaT2]; v != "" {
		md[clipMetaT2] = v
	}
	// Carry the original's alert marker for the same reason as the clip range:
	// a newest-record consumer must still see it — and the no-shed
	// admission classifies THIS record, so without the marker a person/
	// interaction pin amendment would take the routine shed path under
	// pressure (review follow-up on #179).
	if v := ev.Metadata["alert"]; v != "" {
		md["alert"] = v
	}
	if gap {
		md[clipMetaGap] = "true"
	}
	if partial {
		md[clipMetaPartial] = "true"
	}
	amend := dwellfsm.Event{
		At:       time.Now(),
		StreamID: ev.StreamID,
		Kind:     ev.Kind,
		Metadata: md,
		EventID:  ev.EventID,
		EMAValue: ev.EMAValue,
		RawValue: ev.RawValue,
	}
	p.store.Append(amend)
}

// servePinnedClip serves a pinned clip file for GET
// /api/events/pinned/{event_id}. The {event_id} path value is mapped to the
// on-disk filename via the SAME safeEventFilename sanitization the pinner used,
// so a caller passes the raw event_id and never a filesystem path — there is no
// traversal surface (safeEventFilename collapses '/', '#', and the OS separator
// to '_', and the result is joined under eventsDir and re-checked to be inside
// it). Returns 405 for non-GET, 400 for an empty id, 404 for a missing file.
func servePinnedClip(eventsDir string, log *slog.Logger) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		id := r.PathValue("event_id")
		if id == "" {
			http.Error(w, "missing event_id", http.StatusBadRequest)
			return
		}
		name := safeEventFilename(id)
		full := filepath.Join(eventsDir, name)
		// Defence in depth: even though safeEventFilename strips separators, verify
		// the resolved path is still a direct child of eventsDir before opening it.
		if filepath.Dir(full) != filepath.Clean(eventsDir) {
			http.Error(w, "invalid event_id", http.StatusBadRequest)
			return
		}
		// Open atomically with O_NOFOLLOW so a symlink leaf planted inside eventsDir
		// cannot be followed out — and check the OPENED descriptor's mode (not a
		// separate Lstat, which would be TOCTOU-racy). O_NONBLOCK ensures a FIFO
		// leaf returns immediately rather than blocking the request goroutine until
		// a writer appears; the IsRegular() check then rejects it (along with
		// devices and directories). O_NOFOLLOW rejects a symlink leaf with ELOOP. A
		// regular-file open ignores O_NONBLOCK, so ServeContent reads/seeks normally.
		f, err := os.OpenFile(full, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
		if err != nil {
			http.NotFound(w, r)
			return
		}
		defer f.Close()
		info, err := f.Stat()
		if err != nil || !info.Mode().IsRegular() {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "video/mp4")
		// http.ServeContent honours Range requests (seek) and sets Content-Length
		// from the faststart file's real size.
		http.ServeContent(w, r, name, info.ModTime(), f)
		if log != nil {
			log.Debug("pinned_clip_served", "event_id", id, "path", full, "bytes", info.Size())
		}
	}
}

// safeEventFilename derives a filesystem-safe <event_id>.mp4 name. Event IDs
// contain '/' and '#' (StreamID.Key() + suffix), neither of which is safe in a
// flat filename; both are replaced with '_'.
//
// The mapping is intentionally the SAME on the write side (the pinner naming the
// file) and the read side (servePinnedClip resolving it), so a served file is
// always the one that was pinned for that event_id. It is lossy — distinct IDs
// like "a/b#c" and "a_b/c" collapse to the same name — but real dwellfsm IDs are
// machine-generated StreamID.Key()+suffix tokens that never collide, and both
// paths sharing the mapping means a collision could only ever overwrite/serve
// within the same logical event, never escape the events dir. A reversible
// encoding is a possible follow-up but would orphan already-pinned files.
func safeEventFilename(eventID string) string {
	r := strings.NewReplacer("/", "_", "#", "_", string(os.PathSeparator), "_")
	name := r.Replace(eventID)
	if name == "" {
		name = "event"
	}
	return name + ".mp4"
}

// mp4Duration returns the duration declared in an MP4 file's mvhd box, or 0 if
// it cannot be determined. MediaMTX's fragmented MP4 sets mvhd.duration=0 and
// carries timing in moof/trun fragments, so callers validating playback output
// must use deliveredMP4Duration, which falls back to ffprobe.
func mp4Duration(path string) time.Duration {
	f, err := os.Open(path)
	if err != nil {
		return 0
	}
	defer f.Close()
	// Read a bounded prefix: the moov/mvhd of an fMP4 init segment sits within
	// the first few KiB. Reading more risks a large ftyp+moof stream for nothing.
	const scanLimit = 1 << 20 // 1 MiB
	buf := make([]byte, scanLimit)
	n, _ := io.ReadFull(f, buf)
	if n < 8 {
		// io.ReadFull returns what it read on a short file via n.
		if n <= 0 {
			return 0
		}
	}
	return parseMvhdDuration(buf[:n])
}

// ffprobeBin is the runtime probe installed alongside ffmpeg in the notifier
// image. A package variable keeps tests hermetic with a tiny stub.
var ffprobeBin = "ffprobe"

// deliveredMP4Duration uses the dependency-free mvhd fast path for ordinary
// MP4s, then delegates fragmented timing to ffprobe. The fallback is required
// for MediaMTX /get responses, whose mvhd duration is validly zero even though
// ffprobe and browsers can determine the duration from movie fragments.
func deliveredMP4Duration(ctx context.Context, path string) time.Duration {
	if d := mp4Duration(path); d > 0 {
		return d
	}
	if ffprobeBin == "" {
		return 0
	}
	bin, err := exec.LookPath(ffprobeBin)
	if err != nil {
		return 0
	}
	cmd := exec.CommandContext(
		ctx,
		bin,
		"-v", "error",
		"-show_entries", "format=duration",
		"-of", "default=noprint_wrappers=1:nokey=1",
		path,
	)
	out, err := cmd.Output()
	if err != nil {
		return 0
	}
	seconds, err := strconv.ParseFloat(strings.TrimSpace(string(out)), 64)
	if err != nil || math.IsNaN(seconds) || math.IsInf(seconds, 0) || seconds <= 0 {
		return 0
	}
	ns := seconds * float64(time.Second)
	if ns > float64(math.MaxInt64) {
		return 0
	}
	return time.Duration(ns)
}

// parseMvhdDuration walks the ISO-BMFF box tree to find moov/mvhd and returns
// the movie duration (duration / timescale). It is box-aware — it validates each
// box's declared size and only descends into the moov container — so it cannot
// be fooled by the byte sequence "mvhd" appearing inside media payload (the
// pitfall of a naive substring scan). Returns 0 on any malformation. Split out
// from mp4Duration so it is unit-testable (and fuzzable) without a file.
func parseMvhdDuration(b []byte) time.Duration {
	// The mvhd lives inside the top-level moov container.
	moov := findBoxPayload(b, "moov")
	if moov == nil {
		return 0
	}
	mvhd := findBoxPayload(moov, "mvhd")
	if mvhd == nil {
		return 0
	}
	return decodeMvhd(mvhd)
}

// findBoxPayload scans a sequence of ISO-BMFF boxes at the top level of b and
// returns the payload (contents after the 8- or 16-byte header) of the first box
// whose 4-char type equals want. It honours 32-bit and 64-bit (size==1) box
// sizes and the size==0 "to EOF" sentinel, and rejects sizes that overrun the
// buffer. Returns nil if not found or malformed.
func findBoxPayload(b []byte, want string) []byte {
	pos := 0
	for pos+8 <= len(b) {
		size := uint64(binary.BigEndian.Uint32(b[pos : pos+4]))
		typ := string(b[pos+4 : pos+8])
		header := 8
		switch size {
		case 1:
			// 64-bit largesize follows the type.
			if pos+16 > len(b) {
				return nil
			}
			size = binary.BigEndian.Uint64(b[pos+8 : pos+16])
			header = 16
		case 0:
			// Box extends to the end of the buffer.
			size = uint64(len(b) - pos)
		}
		if size < uint64(header) || pos+int(size) > len(b) || size > uint64(len(b)) {
			return nil // declared size overruns the buffer — malformed
		}
		if typ == want {
			return b[pos+header : pos+int(size)]
		}
		pos += int(size)
	}
	return nil
}

// decodeMvhd reads the timescale + duration from an mvhd box payload (the bytes
// after the 8-byte box header). Supports version-0 (32-bit) and version-1
// (64-bit) layouts. Returns 0 on malformation or a zero timescale.
func decodeMvhd(p []byte) time.Duration {
	if len(p) < 4 {
		return 0
	}
	version := p[0]
	// After version(1) + flags(3):
	//   v0: creation(4) modification(4) timescale(4) duration(4)
	//   v1: creation(8) modification(8) timescale(4) duration(8)
	var timescale uint32
	var duration uint64
	switch version {
	case 0:
		if len(p) < 4+16 {
			return 0
		}
		timescale = binary.BigEndian.Uint32(p[12:16])
		duration = uint64(binary.BigEndian.Uint32(p[16:20]))
	case 1:
		if len(p) < 4+28 {
			return 0
		}
		timescale = binary.BigEndian.Uint32(p[20:24])
		duration = binary.BigEndian.Uint64(p[24:32])
	default:
		return 0
	}
	if timescale == 0 {
		return 0
	}
	// duration/timescale seconds → nanoseconds. Clamp against overflow: a
	// malformed/adversarial 64-bit duration can exceed time.Duration's int64-ns
	// range and wrap negative. A clip that "measures" longer than any plausible
	// recording is treated as unknown (0) — it must never poison the gap check.
	secs := float64(duration) / float64(timescale)
	ns := secs * float64(time.Second)
	if ns < 0 || ns > float64(math.MaxInt64) {
		return 0
	}
	return time.Duration(ns)
}

// clipDuration returns the padded clip span for a stamped range (clip.t2 −
// clip.t1). Used by the pinner call sites to derive the mediamtx duration from
// the same range the dashboard will play. Returns 0 if the metadata is missing
// or malformed.
func clipDuration(md map[string]string) time.Duration {
	t1, ok1 := parseClipTime(md[clipMetaT1])
	t2, ok2 := parseClipTime(md[clipMetaT2])
	if !ok1 || !ok2 || !t2.After(t1) {
		return 0
	}
	return t2.Sub(t1)
}

// parseClipTime parses an RFC3339 clip timestamp.
func parseClipTime(s string) (time.Time, bool) {
	if s == "" {
		return time.Time{}, false
	}
	t, err := time.Parse(time.RFC3339, s)
	if err != nil {
		return time.Time{}, false
	}
	return t, true
}

// clipStart returns the parsed clip.t1 range start from stamped metadata.
func clipStart(md map[string]string) (time.Time, bool) {
	return parseClipTime(md[clipMetaT1])
}

// NOTE: the BIKE_GONE clip-stamp + pin logic that used to live here as a
// separate history-tee sink (bikeGoneClipSink) now lives in bikeGonePersist
// (main.go), folded into makeBikeSink so the ride-out snooze suppression is
// decided exactly once per GONE and the push, hub, and durable records can never
// disagree. See makeBikeSink / bikeGonePersist.
