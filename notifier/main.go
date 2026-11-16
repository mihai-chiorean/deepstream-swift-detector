// notifier: residential-surveillance sidecar — consumes detector SSE
// (http://127.0.0.1:9090/api/detections/stream), or the MQTT detections
// topic when DETECTIONS_TRANSPORT=mqtt (see mqtt.go), and POSTs
// ntfy.sh notifications when:
//
//   - BIKE_GONE: the motorcycle has been absent from motorcycle_zone for 60 s
//     (EMA-smoothed IoZ presence detector via dwellfsm.Machine).
//   - PERSON_AT_BIKE: a person centroid has been in motorcycle_buffer_zone
//     for 15 s continuously and is STILL there, AND the bike machine is
//     currently PRESENT. This is a theft signal, so it fires WHILE the person
//     is on scene (a dwell timer armed on the person machine's PRESENT edge and
//     cancelled on ABSENT) — not on the departure edge. See personalert.go.
//   - INTERACTION_OBSERVED: sustained person-bike proximity followed by an
//     observable cover-state transition, strong local change with motion, or
//     motion and bike departure. Posture and track loss are supporting-only.
//
// Runs as a container on the Jetson alongside the detector.
//
// Class IDs (11-class schema — NOT COCO):
//
//	covered_motorcycle   = 0   (labels.txt line 1)
//	uncovered_motorcycle = 1   (labels.txt line 2)
//	person               = 3   (labels.txt line 4)
//
// SSE schema (per detector HTTPServer.swift and DetectionBroadcaster.swift):
//
//	data: {"frameNum":N,"ptsNs":...,"rtpTimestamp90k":...,"timestampMs":...,
//	       "detections":[{"classId":2,"confidence":0.87,
//	                      "x":100,"y":200,"w":150,"h":80,"trackId":3}]}
//
// Detections are top-left + width/height in source image pixel space
// (1920x1080) — NOT [x1,y1,x2,y2]. We convert internally.
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	ntfysink "github.com/mihai-chiorean/dwellfsm/sinks/ntfy"
	"github.com/mihai-chiorean/edgelink/eventfeed"
	interactionevidence "github.com/mihai-chiorean/swift-edge-vision/notifier/interaction"
	observationclassifier "github.com/mihai-chiorean/swift-edge-vision/notifier/observation"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/presence"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/restartcheckpoint"
)

// Class IDs — hardcoded per 11-class labels.txt ordering.
// covered_motorcycle=0, uncovered_motorcycle=1, person=3. NOT COCO.
// Both motorcycle variants feed the bike FSM; see isBikeClass().
const (
	classCoveredMotorcycle   = 0
	classUncoveredMotorcycle = 1
	classPerson              = 3

	// These values mirror nvinfer_config.txt for observability only. They never
	// admit or reject a detection in the notifier; a contract test keeps them
	// synchronized with the detector configuration. The detector remains the
	// sole class-specific confidence authority.
	detectorCoveredMotorcycleConfidenceMin   = 0.10
	detectorUncoveredMotorcycleConfidenceMin = 0.45
	detectorPersonConfidenceMin              = 0.25
)

// isBikeClass returns true for either motorcycle variant.
func isBikeClass(classID int) bool {
	return classID == classCoveredMotorcycle || classID == classUncoveredMotorcycle
}

// Tunables for the presence-detection state machines.
const (
	ioZEMAAlpha           = presence.EMAAlpha
	ioZEnterThreshold     = presence.BikeEnterThreshold // hysteretic rising edge for bike presence
	ioZExitThreshold      = presence.BikeExitThreshold  // hysteretic falling edge for bike absence
	bikeAbsenceWindow     = presence.BikeAbsenceWindow
	personDwellWindow     = presence.PersonDwellWindow
	rateLimitPerEventKind = presence.RateLimit
	zonesReloadInterval   = 30 * time.Second

	// Person-dwell smoothing (MIT person-dwell robustness).
	//
	// The person path mirrors the bike path: a binary centroid-in-buffer-zone
	// indicator (1.0 == a person is present in motorcycle_buffer_zone, 0.0 ==
	// empty) is fed to a dwellfsm.Machine that EMA-smooths it and applies
	// hysteresis, exactly as bikeM does with its IoZ indicator. The machine is
	// used only as a stable presence oracle: its flicker-tolerant PRESENT/ABSENT
	// edges drive the PERSON_AT_BIKE dwell timer in the notifier (personalert.go).
	// PERSON_AT_BIKE fires WHILE the person is present — personDwellWindow after
	// the PRESENT edge, if they are still there and the bike is present (rate-
	// limited) — NOT on EventGone, which lags ~personDwellWindow behind the
	// person's departure and would alert after they had already left.
	//
	// Why this fixes the flicker bug: the old config used EMAAlpha 1.0 (no
	// smoothing), so a single missed frame — routine for a crouching person at
	// ~0.79 per-frame recall — dropped the raw indicator to 0.0, tripped the
	// exit threshold, and thrashed PRESENT↔ABSENT, resetting the dwell window
	// every few frames. Time-aware EMA smoothing (EMATimeConstant, framerate-
	// independent) holds the smoothed presence high across brief 1-3s gaps so
	// the machine stays PRESENT and the window is not reset.
	//
	// Tuning (see TestPersonDwell*): at ~70% detection density the smoothed
	// presence settles near 0.70 — well clear of both thresholds. Time constant
	// tau = 5s; a 3s all-miss gap decays 0.70 by exp(-3/5) ≈ 0.55 (0.70 → ~0.38),
	// still above personExitThreshold 0.20, so no spurious ABSENT resets the
	// dwell. Enter 0.35 keeps a single stray frame from latching presence.
	personEMATimeConstant = presence.PersonEMATimeConstant
	personEnterThreshold  = presence.PersonEnterThreshold // hysteretic rising edge for person presence
	personExitThreshold   = presence.PersonExitThreshold  // hysteretic falling edge for person absence
	// The detector owns class-specific confidence admission. In particular,
	// covered_motorcycle is deliberately admitted down to 0.10 so its weak
	// evidence can reach the EMA. The notifier must not silently impose a
	// second, higher global threshold. A zero default trusts every non-negative
	// detection emitted by the detector while still excluding DeepStream's
	// tracker-only sentinel confidence (-0.1). NOTIFIER_CONFIDENCE_MIN remains
	// available as an explicit additional operator floor.
	defaultConfidenceMin = 0.0
)

// --- env config ---

type config struct {
	NtfyTopic   string
	NtfyBaseURL string
	ZonesPath   string
	SSEURL      string
	// DetectionsTransport selects the detections ingest (dark by
	// default): "sse" keeps the existing detector SSE consumer;
	// "mqtt" subscribes to the broker's detections + detector-health topics
	// instead. Unknown DETECTIONS_TRANSPORT values normalize to "sse" — the
	// proven default — so a typo can never dark the alert path.
	DetectionsTransport string
	// MQTTBrokerHost/MQTTBrokerPort locate the mosquitto broker (same env
	// names as the detector's dual-publish side). Loopback defaults: broker
	// and notifier share the Nano under host networking.
	MQTTBrokerHost string
	MQTTBrokerPort string
	// MQTTTopicPrefix is the we/<camera> topic prefix.
	MQTTTopicPrefix string
	// MQTTClientID is this consumer's broker session identity
	// (MQTT_CLIENT_ID). Client IDs are session keys: the broker takes over —
	// disconnects — an existing session when a new client connects with the
	// same ID, so a shadow/canary notifier must run with its own
	// MQTT_CLIENT_ID or it would evict the production consumer's session.
	// Same contract as the detector publisher's MQTT_CLIENT_ID.
	MQTTClientID string
	EventsListen string
	HistoryPath  string
	// HistoryBackend selects the durable event-history engine (dark by
	// default): "jsonl" keeps the existing append-only JSONL store;
	// "sqlite" enables the WAL-mode SQLite store with the alert-class no-shed
	// admission policy. Unknown EVENTS_HISTORY_BACKEND values normalize to
	// "jsonl" — the proven default — so a typo can never switch storage engines.
	HistoryBackend string
	// HistoryDBPath is the SQLite database path (EVENTS_HISTORY_DB) used when
	// HistoryBackend is "sqlite". HistoryPath (EVENTS_HISTORY_PATH) stays
	// honored as the Stage 1 one-shot import source and the -export-jsonl
	// target.
	HistoryDBPath string
	// HistoryV2Enabled exposes the additive, SQLite-only immutable source-sync
	// API. It stays dark unless HISTORY_V2_ENABLED=1; enabling it while the
	// JSONL backend is selected serves a typed 503 rather than a false empty
	// history.
	HistoryV2Enabled bool
	// HistoryV2Token is a dedicated builder-BFF bearer credential. It is never
	// logged and an absent/weak value makes the enabled route return typed 503.
	HistoryV2Token string
	// ConfidenceMin is an optional additional global floor applied after the
	// detector's class-specific thresholds. Its production default is zero so
	// the detector remains the confidence-admission authority.
	ConfidenceMin           float64
	Debug                   bool
	StateCheckpointPath     string
	StateCheckpointInterval time.Duration
	StateCheckpointMaxAge   time.Duration
	StateCheckpointDisabled bool

	// FeedDownAfter is the no-frames grace period before the notifier declares
	// the camera feed down, freezes the dwell machines, and pauses alerts (see
	// feedloss.go). Guards against the dead-feed → false BIKE_GONE storm. Whole
	// seconds via FEED_DOWN_AFTER; default feedDownDefault (30s).
	FeedDownAfter time.Duration
	// FeedRestorePush, when set (FEED_RESTORE_PUSH=1), sends a camera_restored
	// ntfy push on feed recovery. Default off: the restore event always reaches
	// the hub + history, but a phone buzz on every recovery of a flapping camera
	// is noise.
	FeedRestorePush bool

	// SnoozeToken gates POST /api/snooze[/clear]. Baked into the ntfy Action
	// button URL. Empty ⇒ the mutating routes FAIL CLOSED (503) unless
	// SnoozeAllowOpen is set — an unset token must never silently leave a
	// proxy-exposed alert-suppression endpoint wide open.
	SnoozeToken string
	// SnoozeAllowOpen (SNOOZE_ALLOW_OPEN=1) is a dev-only opt-in to run the
	// mutating snooze routes open despite an empty SnoozeToken. Loud at startup.
	SnoozeAllowOpen bool
	// SnoozeActionBaseURL is the reachable-from-the-phone base the alert push's
	// "It's me — riding out" button POSTs to. It points at the PROXY's
	// unauthenticated, capability-gated action route (/api/snooze/action) — the
	// phone carries no Firebase token — NOT the notifier's own :9093. Empty ⇒ no
	// Action button is attached.
	SnoozeActionBaseURL string
	// SnoozeActionSecret is the HMAC secret used to mint short-lived, signed action
	// TICKETS baked into the button URL as ?ticket= (see snooze_ticket.go). Because
	// the button URL travels through a public ntfy topic, a reusable capability
	// would be world-readable and replayable; a per-push signed ticket expires in
	// minutes instead. The proxy's SNOOZE_ACTION_SECRET must match. Empty ⇒ the
	// button carries no ticket (the proxy action route will reject it).
	SnoozeActionSecret string
	// DashboardBaseURL is the phone-reachable dashboard root that every
	// alert-class push points its ntfy Click header at, with ?event=<event_id>
	// appended so tapping the notification body deep-links straight to that
	// event in the history view (clip auto-plays if pinned). Empty ⇒ no
	// Click header is attached (pushes still deliver, just no deep link).
	DashboardBaseURL string
	// MotorcycleObservationMode selects the single qualified bike path:
	// off preserves legacy Update exactly; shadow compares the validity-aware
	// candidate without authoritative sinks; active switches authority to that
	// same candidate. Promotion to active is an operational gate.
	MotorcycleObservationMode string
}

func envOr(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}

func envFloatOr(k string, d float64) float64 {
	v := os.Getenv(k)
	if v == "" {
		return d
	}
	var f float64
	if _, err := fmt.Sscanf(v, "%f", &f); err != nil || f < 0 || f > 1 {
		return d
	}
	return f
}

// envSecondsOr parses an env var as a whole-second duration. A missing/invalid/
// non-positive value falls back to the default.
func envSecondsOr(k string, d time.Duration) time.Duration {
	v := os.Getenv(k)
	if v == "" {
		return d
	}
	var s int
	if _, err := fmt.Sscanf(v, "%d", &s); err != nil || s <= 0 {
		return d
	}
	return time.Duration(s) * time.Second
}

func envDurationOr(k string, d time.Duration) time.Duration {
	v := os.Getenv(k)
	if v == "" {
		return d
	}
	parsed, err := time.ParseDuration(v)
	if err != nil || parsed <= 0 {
		return d
	}
	return parsed
}

func loadConfig() config {
	return config{
		// No baked default: on public ntfy.sh the topic name IS the
		// credential, so it comes only from the runtime environment, never
		// from git or the image.
		NtfyTopic:               os.Getenv("NTFY_TOPIC"),
		NtfyBaseURL:             envOr("NTFY_BASE_URL", "https://ntfy.sh"),
		ZonesPath:               envOr("ZONES_PATH", "/data/scene/zones.json"),
		SSEURL:                  envOr("SSE_URL", "http://127.0.0.1:9090/api/detections/stream"),
		DetectionsTransport:     resolveDetectionsTransport(os.Getenv("DETECTIONS_TRANSPORT")),
		MQTTBrokerHost:          envOr("MQTT_BROKER_HOST", "127.0.0.1"),
		MQTTBrokerPort:          envOr("MQTT_BROKER_PORT", "1883"),
		MQTTTopicPrefix:         envOr("MQTT_TOPIC_PREFIX", "sev/camera"),
		MQTTClientID:            envOr("MQTT_CLIENT_ID", "sev-notifier"),
		EventsListen:            envOr("EVENTS_LISTEN", eventfeed.DefaultListen),
		HistoryPath:             envOr("EVENTS_HISTORY_PATH", "/data/notifier/events.jsonl"),
		HistoryBackend:          resolveHistoryBackend(os.Getenv("EVENTS_HISTORY_BACKEND")),
		HistoryDBPath:           envOr("EVENTS_HISTORY_DB", "/data/notifier/events.db"),
		HistoryV2Enabled:        os.Getenv("HISTORY_V2_ENABLED") == "1",
		HistoryV2Token:          os.Getenv("HISTORY_V2_TOKEN"),
		ConfidenceMin:           envFloatOr("NOTIFIER_CONFIDENCE_MIN", defaultConfidenceMin),
		Debug:                   os.Getenv("NOTIFIER_DEBUG") == "1",
		StateCheckpointPath:     envOr("STATE_CHECKPOINT_PATH", defaultStateCheckpointPath),
		StateCheckpointInterval: envDurationOr("STATE_CHECKPOINT_INTERVAL", defaultStateCheckpointInterval),
		StateCheckpointMaxAge:   envDurationOr("STATE_CHECKPOINT_MAX_AGE", defaultStateCheckpointMaxAge),
		StateCheckpointDisabled: os.Getenv("STATE_CHECKPOINT_DISABLED") == "1",
		FeedDownAfter:           envSecondsOr("FEED_DOWN_AFTER", feedDownDefault),
		FeedRestorePush:         os.Getenv("FEED_RESTORE_PUSH") == "1",
		SnoozeToken:             os.Getenv("SNOOZE_TOKEN"),
		SnoozeAllowOpen:         os.Getenv("SNOOZE_ALLOW_OPEN") == "1",
		// No default: the snooze action button targets an optional, separately
		// deployed dashboard/proxy. Empty ⇒ no Action button is attached.
		SnoozeActionBaseURL: os.Getenv("SNOOZE_ACTION_BASE_URL"),
		SnoozeActionSecret:  os.Getenv("SNOOZE_ACTION_SECRET"),
		// No default: an optional, separately deployed dashboard. Empty ⇒ no
		// Click deep link is attached to pushes.
		DashboardBaseURL:          os.Getenv("DASHBOARD_BASE_URL"),
		MotorcycleObservationMode: envOr("MOTORCYCLE_OBSERVATION_MODE", motorcycleObservationModeOff),
	}
}

// clickURL builds the ntfy Click-header target for an alert push: the dashboard
// root with the event id in a ?event= query param so tapping the notification
// body deep-links to that exact event in the history view. Returns "" when the
// base or eventID is empty (the caller then omits the Click header entirely).
// The base may or may not carry a trailing slash or an existing query; both are
// handled so the resulting URL is always well-formed.
func clickURL(base, eventID string) string {
	if base == "" || eventID == "" {
		return ""
	}
	sep := "?"
	if strings.Contains(base, "?") {
		sep = "&"
	}
	return base + sep + "event=" + url.QueryEscape(eventID)
}

// --- zones ---

// zonesFile mirrors the complete on-disk zone map. The notifier only consumes
// two polygons at runtime, but it validates the full shared contract before
// selecting them so a malformed non-consumed zone cannot be acknowledged.
type zonesFile struct {
	Schema    string                 `json:"schema"`
	Revision  int                    `json:"revision"`
	CameraID  string                 `json:"camera_id"`
	FrameSize []int                  `json:"frame_size"`
	Zones     map[string]polygonWrap `json:"zones"`
}

var supportedNotifierZones = map[string]struct{}{
	"motorcycle_zone": {}, "motorcycle_buffer_zone": {}, "sidewalk_zone": {},
	"street_ignore_zone": {}, "driveway_zone": {}, "garage_threshold_zone": {},
	"bin_storage_zone": {}, "curb_bin_zone": {}, "package_drop_zone": {},
}

type polygonWrap struct {
	Polygon [][2]float64 `json:"polygon"`
}

// UnmarshalJSON rejects JSON null and non-number coordinate values explicitly.
// encoding/json otherwise decodes null into float64's zero value, which could
// silently turn malformed operator input into plausible geometry.
func (p *polygonWrap) UnmarshalJSON(data []byte) error {
	var raw struct {
		Polygon []json.RawMessage `json:"polygon"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	points := make([][2]float64, 0, len(raw.Polygon))
	for i, rawPoint := range raw.Polygon {
		var coordinates []json.RawMessage
		if err := json.Unmarshal(rawPoint, &coordinates); err != nil || len(coordinates) != 2 {
			return fmt.Errorf("vertex %d must be [x,y]", i)
		}
		var point [2]float64
		for axis, rawCoordinate := range coordinates {
			trimmed := bytes.TrimSpace(rawCoordinate)
			if bytes.Equal(trimmed, []byte("null")) {
				return fmt.Errorf("vertex %d coordinate %d must be a finite number", i, axis)
			}
			if err := json.Unmarshal(trimmed, &point[axis]); err != nil || !isFinite(point[axis]) {
				return fmt.Errorf("vertex %d coordinate %d must be a finite number", i, axis)
			}
		}
		points = append(points, point)
	}
	p.Polygon = points
	return nil
}

// loadedZones is the runtime, immutable snapshot the SSE loop reads. Exact file
// bytes identify the shared ZoneSpec contract; geomHash remains useful for
// diagnostics of the two polygons consumed here.
type loadedZones struct {
	bikePoly    [][2]float64
	bufferPoly  [][2]float64
	mtime       time.Time
	geomHash    string // hex SHA-256 over (bikePoly, bufferPoly) only
	schema      string
	revision    int
	cameraID    string
	contentHash string // exact-byte SHA-256 shared with detector
}

// zoneGeomHash returns a stable hex SHA-256 over exactly the two polygons the
// notifier consumes. Deterministic: the same geometry always hashes the same,
// independent of surrounding-file whitespace, key order, or unrelated zones.
func zoneGeomHash(bikePoly, bufferPoly [][2]float64) string {
	h := sha256.New()
	// A tiny self-describing framing keeps the two polygons unambiguous so a
	// point moving from the end of one polygon to the start of the other can
	// never collide to the same digest.
	writePoly := func(tag string, poly [][2]float64) {
		fmt.Fprintf(h, "%s:%d;", tag, len(poly))
		for _, p := range poly {
			// %x of the IEEE-754 bits is exact and locale-independent (unlike %g).
			fmt.Fprintf(h, "%x,%x;", math.Float64bits(p[0]), math.Float64bits(p[1]))
		}
	}
	writePoly("bike", bikePoly)
	writePoly("buffer", bufferPoly)
	return hex.EncodeToString(h.Sum(nil))
}

func readZones(path string) (*loadedZones, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("stat zones: %w", err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read zones: %w", err)
	}
	var f zonesFile
	if err := json.Unmarshal(b, &f); err != nil {
		return nil, fmt.Errorf("parse zones: %w", err)
	}
	if f.Schema != zoneSpecSchema {
		return nil, fmt.Errorf("unsupported zone schema %q", f.Schema)
	}
	if f.Revision <= 0 {
		return nil, fmt.Errorf("zone revision must be positive")
	}
	if f.CameraID == "" {
		return nil, fmt.Errorf("zone camera_id is required")
	}
	if len(f.FrameSize) != 2 || f.FrameSize[0] <= 0 || f.FrameSize[1] <= 0 {
		return nil, fmt.Errorf("frame_size must be positive [width,height]")
	}
	for name, wrapped := range f.Zones {
		if _, supported := supportedNotifierZones[name]; !supported {
			return nil, fmt.Errorf("unknown zone %q", name)
		}
		if err := validateZonePolygon(name, wrapped.Polygon, f.FrameSize[0], f.FrameSize[1]); err != nil {
			return nil, err
		}
	}
	bike, bikeOK := f.Zones["motorcycle_zone"]
	buffer, bufferOK := f.Zones["motorcycle_buffer_zone"]
	if !bikeOK || !bufferOK {
		return nil, fmt.Errorf("motorcycle_zone and motorcycle_buffer_zone are required")
	}
	bikePoly := bike.Polygon
	bufferPoly := buffer.Polygon
	return &loadedZones{
		bikePoly:    bikePoly,
		bufferPoly:  bufferPoly,
		mtime:       fi.ModTime(),
		geomHash:    zoneGeomHash(bikePoly, bufferPoly),
		schema:      f.Schema,
		revision:    f.Revision,
		cameraID:    f.CameraID,
		contentHash: fmt.Sprintf("%x", sha256.Sum256(b)),
	}, nil
}

const minimumZoneArea = 1.0

func isFinite(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}

func validateZonePolygon(name string, polygon [][2]float64, frameWidth, frameHeight int) error {
	if len(polygon) < 3 {
		return fmt.Errorf("%s polygon needs at least 3 vertices", name)
	}
	distinct := make(map[[2]float64]struct{}, len(polygon))
	for i, point := range polygon {
		if !isFinite(point[0]) || !isFinite(point[1]) {
			return fmt.Errorf("%s vertex %d must contain finite coordinates", name, i)
		}
		if point[0] < 0 || point[0] > float64(frameWidth) || point[1] < 0 || point[1] > float64(frameHeight) {
			return fmt.Errorf("%s vertex %d is outside frame_size", name, i)
		}
		distinct[point] = struct{}{}
	}
	if len(distinct) < 3 || len(distinct) != len(polygon) {
		return fmt.Errorf("%s polygon vertices must be distinct", name)
	}
	if area := polygonAreaShoelace(polygon); !isFinite(area) || area < minimumZoneArea {
		return fmt.Errorf("%s polygon area must be at least %.0f square pixel", name, minimumZoneArea)
	}
	if polygonSelfIntersects(polygon) {
		return fmt.Errorf("%s polygon must not self-intersect", name)
	}
	return nil
}

func polygonSelfIntersects(polygon [][2]float64) bool {
	for i := range polygon {
		iNext := (i + 1) % len(polygon)
		for j := i + 1; j < len(polygon); j++ {
			jNext := (j + 1) % len(polygon)
			if i == j || iNext == j || jNext == i {
				continue
			}
			if lineSegmentsIntersect(polygon[i], polygon[iNext], polygon[j], polygon[jNext]) {
				return true
			}
		}
	}
	return false
}

func lineSegmentsIntersect(a, b, c, d [2]float64) bool {
	orientation := func(p, q, r [2]float64) float64 {
		return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
	}
	onSegment := func(p, q, r [2]float64) bool {
		return q[0] >= math.Min(p[0], r[0]) && q[0] <= math.Max(p[0], r[0]) &&
			q[1] >= math.Min(p[1], r[1]) && q[1] <= math.Max(p[1], r[1])
	}
	const epsilon = 1e-9
	o1, o2 := orientation(a, b, c), orientation(a, b, d)
	o3, o4 := orientation(c, d, a), orientation(c, d, b)
	if ((o1 > epsilon && o2 < -epsilon) || (o1 < -epsilon && o2 > epsilon)) &&
		((o3 > epsilon && o4 < -epsilon) || (o3 < -epsilon && o4 > epsilon)) {
		return true
	}
	return (math.Abs(o1) <= epsilon && onSegment(a, c, b)) ||
		(math.Abs(o2) <= epsilon && onSegment(a, d, b)) ||
		(math.Abs(o3) <= epsilon && onSegment(c, a, d)) ||
		(math.Abs(o4) <= epsilon && onSegment(c, b, d))
}

// --- geometry primitives (stdlib only) ---

// polygonAreaShoelace returns the absolute polygon area via the shoelace
// formula. Polygon orientation is ignored.
func polygonAreaShoelace(poly [][2]float64) float64 {
	n := len(poly)
	if n < 3 {
		return 0
	}
	var s float64
	for i := 0; i < n; i++ {
		j := (i + 1) % n
		s += poly[i][0]*poly[j][1] - poly[j][0]*poly[i][1]
	}
	if s < 0 {
		s = -s
	}
	return s * 0.5
}

// clipPolygonByAxisEdge clips a polygon by one axis-aligned half-plane.
// axis==0: x; axis==1: y. keepGreater==true keeps points where coord >= limit.
// Standard Sutherland-Hodgman.
func clipPolygonByAxisEdge(poly [][2]float64, axis int, limit float64, keepGreater bool) [][2]float64 {
	if len(poly) == 0 {
		return nil
	}
	inside := func(p [2]float64) bool {
		if keepGreater {
			return p[axis] >= limit
		}
		return p[axis] <= limit
	}
	intersect := func(a, b [2]float64) [2]float64 {
		// Parametric: a + t*(b-a); solve axis coord == limit.
		da := b[axis] - a[axis]
		if da == 0 {
			return a
		}
		t := (limit - a[axis]) / da
		return [2]float64{
			a[0] + t*(b[0]-a[0]),
			a[1] + t*(b[1]-a[1]),
		}
	}
	out := make([][2]float64, 0, len(poly))
	prev := poly[len(poly)-1]
	prevIn := inside(prev)
	for _, cur := range poly {
		curIn := inside(cur)
		switch {
		case prevIn && curIn:
			out = append(out, cur)
		case prevIn && !curIn:
			out = append(out, intersect(prev, cur))
		case !prevIn && curIn:
			out = append(out, intersect(prev, cur))
			out = append(out, cur)
		}
		prev = cur
		prevIn = curIn
	}
	return out
}

// IoZ returns intersection-over-zone: area(bbox ∩ polygon) / area(polygon).
// bbox is [x1,y1,x2,y2]. Polygon is clipped by the bbox AABB.
// Returns 0 if the polygon area is zero.
func IoZ(bbox [4]float64, poly [][2]float64) float64 {
	pa := polygonAreaShoelace(poly)
	if pa == 0 {
		return 0
	}
	x1, y1, x2, y2 := bbox[0], bbox[1], bbox[2], bbox[3]
	if x2 < x1 {
		x1, x2 = x2, x1
	}
	if y2 < y1 {
		y1, y2 = y2, y1
	}
	clipped := clipPolygonByAxisEdge(poly, 0, x1, true)    // x >= x1
	clipped = clipPolygonByAxisEdge(clipped, 0, x2, false) // x <= x2
	clipped = clipPolygonByAxisEdge(clipped, 1, y1, true)  // y >= y1
	clipped = clipPolygonByAxisEdge(clipped, 1, y2, false) // y <= y2
	ia := polygonAreaShoelace(clipped)
	return ia / pa
}

// centroidIn returns true if the bbox centroid is strictly inside the polygon.
// Ray-cast from (cx,cy) along +x; count edge crossings.
func centroidIn(bbox [4]float64, poly [][2]float64) bool {
	if len(poly) < 3 {
		return false
	}
	cx := (bbox[0] + bbox[2]) * 0.5
	cy := (bbox[1] + bbox[3]) * 0.5
	inside := false
	n := len(poly)
	for i, j := 0, n-1; i < n; j, i = i, i+1 {
		xi, yi := poly[i][0], poly[i][1]
		xj, yj := poly[j][0], poly[j][1]
		if (yi > cy) != (yj > cy) {
			xCross := (xj-xi)*(cy-yi)/(yj-yi) + xi
			if cx < xCross {
				inside = !inside
			}
		}
	}
	return inside
}

// --- SSE frame schema (detector-emitted) ---

type detection struct {
	ClassID    int     `json:"classId"`
	Confidence float64 `json:"confidence"`
	X          float64 `json:"x"`
	Y          float64 `json:"y"`
	W          float64 `json:"w"`
	H          float64 `json:"h"`
	TrackID    int     `json:"trackId"`
}

func (d detection) bbox() [4]float64 {
	return [4]float64{d.X, d.Y, d.X + d.W, d.Y + d.H}
}

func (d detection) validGeometry() bool {
	return isFinite(d.X) && isFinite(d.Y) && isFinite(d.W) && isFinite(d.H) && d.W > 0 && d.H > 0
}

func (d detection) registered(t sceneRegistrationTransform) (detection, bool) {
	registered, ok := t.RegisterBBox(observationclassifier.BBox{X: d.X, Y: d.Y, W: d.W, H: d.H})
	if !ok {
		return detection{}, false
	}
	d.X, d.Y, d.W, d.H = registered.X, registered.Y, registered.W, registered.H
	return d, true
}

type frame struct {
	FrameNum    int64       `json:"frameNum"`
	PtsNs       int64       `json:"ptsNs"`
	TimestampMs int64       `json:"timestampMs"`
	Detections  []detection `json:"detections"`
	// GlobalChange is the detector's lightning-guard flag: true when this frame
	// underwent a whole-frame content change (a lightning flash, an auto-exposure
	// swing) that spawns phantom detections, drops real tracks, and warps aspect
	// ratios for a beat. Absent (the field's zero value, false) on detectors that
	// don't emit it yet — the guard is coded defensively so an old detector schema
	// is simply never frozen. See onFrame's interaction-evidence freeze gate.
	GlobalChange  bool               `json:"global_change"`
	SceneValidity *sceneValidityWire `json:"scene_validity"`
	// TrackerEvidence is the additive tracker-evidence observer block. It remains raw
	// detector vocabulary at this ingestion layer and is translated exactly
	// once by motorcycleObservationRuntime.
	TrackerEvidence *trackerEvidenceWire `json:"trackerEvidence"`
}

// --- frame clock ---

// maxFrameClockSkew bounds how far a detector-reported timestamp may sit from
// the notifier's own clock before it is considered implausible. Detector and
// notifier share the device's CLOCK_REALTIME, so genuine skew is transport
// delay only; anything beyond this is a broken clock, and arrival time is the
// safer input.
const maxFrameClockSkew = 5 * time.Minute

// frameClock derives the timestamp the presence machines run on.
//
// The machines' EMA, dwell, and rate-limit math must run on the frame's own
// clock (the detector stamps timestampMs at emit), not on delivery time: the
// detector deliberately drops frames for slow consumers (bufferingNewest) and
// a TCP stall followed by a burst delivery collapses many frames onto
// near-identical arrival times, corrupting the 60s BIKE_GONE dwell and the
// person dwell this product exists for.
//
// dwellfsm requires monotonically non-decreasing timestamps (equal accepted,
// backwards dropped): a backwards detector timestamp is clamped to the last
// accepted one so the sample still contributes instead of being silently
// dropped mid-episode.
//
// It also watches frameNum continuity. The detector reports a frame-level
// frame number even on zero-detection frames; a gap means frames the notifier
// never received, and a regression means the detector rebuilt its pipeline.
// Both are recorded as metrics only — feed-loss policy stays with
// feedWatcher. Frames reporting frameNum <= 0 (older detector schema, where
// zero-detection frames carried 0) are excluded from continuity tracking.
//
// Owned by runSSE's ingest goroutine or runMQTT's single delivery worker; it
// survives reconnects so timestamps stay monotonic across them.
type frameClock struct {
	metrics              *notifierMetrics
	lastTs               time.Time
	tsSeeded             bool
	lastFrameNum         int64
	numSeeded            bool
	mqttTimestampTrusted bool
}

// observe returns the timestamp to feed the machines for this frame and
// records frame-number continuity.
func (c *frameClock) observe(fr frame, arrival time.Time) time.Time {
	ts := arrival
	if fr.TimestampMs <= 0 {
		c.bump(func(m *notifierMetrics) { m.frameTimestampFallback.Add(1) })
	} else {
		reported := time.UnixMilli(fr.TimestampMs)
		if d := reported.Sub(arrival); d > maxFrameClockSkew || d < -maxFrameClockSkew {
			c.bump(func(m *notifierMetrics) { m.frameTimestampFallback.Add(1) })
		} else {
			ts = reported
		}
	}
	if c.tsSeeded && ts.Before(c.lastTs) {
		ts = c.lastTs
		c.bump(func(m *notifierMetrics) { m.frameTimestampClamped.Add(1) })
	}
	c.lastTs = ts
	c.tsSeeded = true

	if fr.FrameNum > 0 {
		if c.numSeeded {
			switch d := fr.FrameNum - c.lastFrameNum; {
			case d > 1:
				c.bump(func(m *notifierMetrics) {
					m.frameGaps.Add(1)
					m.framesMissed.Add(uint64(d - 1))
				})
			case d < 0:
				c.bump(func(m *notifierMetrics) { m.detectorRestarts.Add(1) })
			}
		}
		c.lastFrameNum = fr.FrameNum
		c.numSeeded = true
	}
	return ts
}

func (c *frameClock) bump(record func(*notifierMetrics)) {
	if c.metrics != nil {
		record(c.metrics)
	}
}

// --- sink wiring ---

// makeBikeSink returns the bike machine's sole MachineSink: it drives the ride-out
// snooze off the bike edges, posts the BIKE_GONE ntfy push, and fans the event
// out to the live hub AND the durable/clip history — all from ONE snooze
// decision per event, so the push, the hub record, and the durable record can
// never disagree about whether a GONE was suppressed. Only EventGone posts a
// push; EventPresent and EventAbsent are logged only.
//
// Ride-out snooze (snooze.go): snooze.onBikeEvent runs on EVERY edge for
// auto-rearm (it records a GONE under an active snooze and clears the snooze on
// the following PRESENT — bike home). On EventGone while snoozed the push is
// SUPPRESSED and the SAME event value (tagged suppressed=snooze) is what reaches
// both the hub and the clip/history sink — a single Snoozed() read, no TOCTOU.
//
// store/pinner may be nil (history / clip layer disabled): the GONE clip-stamp
// step is skipped and the raw event is persisted as-is (or not at all).
//
// The HTTP POST runs in a goroutine to satisfy MachineSink's non-blocking contract.
func makeBikeSink(log *slog.Logger, cfg config, hub *eventfeed.Hub, store historyStore, pinner *clipPinner, snooze *snoozeState, observationDiagnostics *observationDiagnostics) dwellfsm.MachineSink {
	client := ntfysink.NewClient(nil, strings.TrimRight(cfg.NtfyBaseURL, "/"), cfg.NtfyTopic, 5*time.Second)

	return dwellfsm.MachineSinkFunc(func(e dwellfsm.Event) {
		// Attach only the last bounded classifier conclusion. Raw tracker fields
		// never enter history-v2 or dwellfsm semantics.
		e = enrichObservationMetadata(e, observationDiagnostics)
		// Auto-rearm bookkeeping first, on every edge (GONE marks departure,
		// PRESENT after a departure clears the snooze). Runs on the SSE-ingest
		// goroutine; snooze owns its own lock. For a GONE the returned flag IS the
		// suppression decision — recording departure and deciding suppression in one
		// locked op so they can never disagree (no separate Snoozed() TOCTOU).
		var suppressed bool
		if snooze != nil {
			suppressed = snooze.onBikeEvent(e)
		}

		switch e.Kind {
		case dwellfsm.EventPresent:
			log.Info("bike_present", "ioz_ema", e.EMAValue)
			hub.Publish(e)
			bikePersistNonGone(store, e)
			return
		case dwellfsm.EventAbsent:
			log.Info("bike_absent", "ioz_ema", e.EMAValue)
			hub.Publish(e)
			bikePersistNonGone(store, e)
			return
		case dwellfsm.EventGone:
			// fall through to the GONE handling below.
		default:
			hub.Publish(e)
			bikePersistNonGone(store, e)
			return
		}

		// suppressed is the single snooze decision for this GONE (from onBikeEvent),
		// shared by push + hub + history.
		ev := e
		if suppressed {
			// The machine emits nil Metadata; allocate a fresh tagged map so the
			// SAME enriched event flows to the hub and the durable/clip record.
			ev.Metadata = mergeMeta(e.Metadata, suppressedMetaKey, suppressedMetaVal)
		}

		lastSeen := e.At.Local().Format("15:04")
		body := fmt.Sprintf("Bike gone — last seen at %s (motorcycle_zone empty for 60s)", lastSeen)
		log.Info("bike_gone_sending", "last_seen", lastSeen, "suppressed", suppressed)

		if !suppressed {
			// Spawn goroutine: MachineSink.OnEvent must not block.
			go func() {
				if _, err := client.Publish(context.Background(), ntfysink.Message{
					Title:    "Edge vision — bike gone",
					Body:     body,
					Priority: "default",
					Tags:     "motorcycle",
					// Tap the notification body → deep-link to this exact event in
					// the dashboard history view (same EventID the durable record
					// carries; see bikeGonePersist). Coexists with any Actions.
					Click: clickURL(cfg.DashboardBaseURL, e.EventID),
				}); err != nil {
					log.Warn("bike_gone ntfy failed", "err", err.Error())
					return
				}
				log.Info("bike_gone_sent", "last_seen", lastSeen)
			}()
		}

		// Live SSE feed (tagged when suppressed).
		hub.Publish(ev)
		// Durable/clip record: same enriched event, same suppression decision.
		bikeGonePersist(log, store, pinner, ev)
	})
}

// bikePersistNonGone appends a non-GONE bike event to history as-is (no clip
// metadata). No-op when the store is disabled.
func bikePersistNonGone(store historyStore, e dwellfsm.Event) {
	if store != nil {
		store.Append(e)
	}
}

// bikeGonePersist stamps the clip range on a BIKE_GONE event, appends it to the
// durable history, and pins the range (best-effort). ev already carries any
// suppressed tag from makeBikeSink, so the durable record's suppression matches
// the push and hub exactly. No-op when the store is disabled.
func bikeGonePersist(log *slog.Logger, store historyStore, pinner *clipPinner, ev dwellfsm.Event) {
	if store == nil {
		return
	}
	// The last-present edge is ~bikeAbsenceWindow before GONE fired.
	episodeStart := ev.At.Add(-bikeAbsenceWindow)
	enriched := ev
	enriched.Metadata = withClipRange(ev.Metadata, episodeStart, ev.At)
	store.Append(enriched)
	if start, ok := clipStart(enriched.Metadata); ok {
		pinner.Pin(enriched, start, clipDuration(enriched.Metadata), false)
	}
	log.Info("bike_gone_clip_stamped", "event_id", enriched.EventID, "t1", enriched.Metadata[clipMetaT1], "t2", enriched.Metadata[clipMetaT2])
}

// makePersonSink returns a MachineSink for the person-buffer-zone stream.
//
// It does two things per person-machine transition:
//
//  1. Tees the RAW present/absent/gone stream to the fan-out hub so the local
//     SSE feed / dashboard sees the person machine's own timeline unchanged.
//  2. Drives the PERSON_AT_BIKE dwell alerter off the PRESENT/ABSENT edges.
//
// The alert itself no longer fires on EventGone (which is ~personDwellWindow
// AFTER the person LEAVES — backwards for a theft signal). Instead the alerter
// arms a dwell timer on PRESENT and fires WHILE the person is still present once
// they have dwelled personDwellWindow, gated on the bike being present and
// rate-limited. See personalert.go. The alerter owns the ntfy + hub + history
// emission of the synthetic PERSON_AT_BIKE event.
func makePersonSink(log *slog.Logger, alerter *personAtBikeAlerter, hub *eventfeed.Hub) dwellfsm.MachineSink {
	drive := dwellfsm.MachineSinkFunc(func(e dwellfsm.Event) {
		switch e.Kind {
		case dwellfsm.EventPresent:
			log.Info("person_in_buffer_enter", "ema", e.EMAValue)
		case dwellfsm.EventAbsent:
			log.Info("person_in_buffer_exit", "ema", e.EMAValue)
		}
		// Arm/disarm the PERSON_AT_BIKE dwell timer. EventGone is a no-op.
		alerter.onEvent(e)
	})

	// Tee the raw person stream to the fan-out hub for the local SSE feed. The
	// hub receives the UNGATED person stream (present/absent/gone); the synthetic
	// PERSON_AT_BIKE alert is published separately by the alerter when the dwell
	// completes. Stream identity is stamped by the Machine (WithStreamID).
	return teeSink(drive, hubSink(hub))
}

// --- machines construction ---

// personMachineConfig returns the dwellfsm.Config for the person-dwell machine.
// It is a named constructor (not an inline literal) so tests can build the exact
// production config and validate the flicker-tolerant dwell behavior against it.
//
// The machine mirrors the bike machine: a binary centroid-in-buffer-zone
// indicator (1.0 == person present) is EMA-smoothed and run through hysteresis.
// It serves as the presence oracle for the PERSON_AT_BIKE alert: the notifier's
// personAtBikeAlerter arms a dwell timer on the machine's PRESENT edge and fires
// WHILE the person is present (see onFrame, makePersonSink, personalert.go). The
// machine's own EventGone still flows to the raw hub/history feed but no longer
// drives the alert.
func personMachineConfig() dwellfsm.Config {
	return presence.PersonConfig()
}

// buildMachines constructs the bike and person dwellfsm.Machines.
// Person machine receives a pointer to the bike machine for the cross-machine
// gate in makePersonSink. The bike machine must be constructed first.
//
// hub is the fan-out broadcaster for the local SSE event feed; each machine's
// sink tees every event to it alongside the ntfy path.
//
// store, when non-nil, is teed onto both machines' sinks so every emitted event
// is also appended to the durable JSONL history (served by GET
// /api/events/history). It carries the full present/absent/gone stream,
// identical to the live SSE feed.
//
// checkpointTrigger, when non-nil, is teed in front of both machines' sinks
// and handed to the alerters so every semantic transition marks the restart
// checkpoint dirty. Sinks fire with scene.spatialMu held
// across the whole frame, so the tee performs only constant-time atomic stores
// — the capture itself happens later, at the frame boundary, after unlock.
func buildMachines(log *slog.Logger, cfg config, hub *eventfeed.Hub, store historyStore, pinner *clipPinner, snooze *snoozeState, checkpointTrigger *checkpointWriteTrigger, observationDiagnostics *observationDiagnostics, metrics *notifierMetrics) (bikeM, personM *dwellfsm.Machine, alerter *personAtBikeAlerter, interactionAlert *interactionAlerter, observationRuntime *motorcycleObservationRuntime, err error) {
	// withHistory tees the durable history sink onto a machine's primary sink.
	withHistory := func(primary dwellfsm.MachineSink) dwellfsm.MachineSink {
		if store == nil {
			return primary
		}
		return teeSink(primary, historySink(store))
	}
	// markDirty tees the checkpoint dirty flag in front of a machine's sink
	// chain: a machine transition IS a checkpoint write trigger.
	markDirty := func(primary dwellfsm.MachineSink) dwellfsm.MachineSink {
		if checkpointTrigger == nil {
			return primary
		}
		return dwellfsm.MachineSinkFunc(func(e dwellfsm.Event) {
			checkpointTrigger.MarkDirty()
			primary.OnEvent(e)
		})
	}

	bikeCfg := presence.BikeConfig()
	bikeSink := markDirty(makeBikeSink(log, cfg, hub, store, pinner, snooze, observationDiagnostics))
	// Bike machine constructed first; the person alerter references it for the
	// bike-present gate. WithStreamID makes the library stamp StreamID + a
	// deterministic EventID on every emitted event (no hand-rolled identity in
	// the hub sink). makeBikeSink owns the FULL bike fan-out (ntfy + hub +
	// clip/history) from one snooze decision, so no separate history tee here.
	switch cfg.MotorcycleObservationMode {
	case "", motorcycleObservationModeOff:
		bikeM, err = dwellfsm.New(bikeCfg, bikeSink, time.Now, dwellfsm.WithStreamID(bikeStreamID))
		if metrics != nil {
			metrics.setObservationMode(motorcycleObservationModeOff)
		}
	case motorcycleObservationModeShadow, motorcycleObservationModeActive:
		observationRuntime, bikeM, err = newMotorcycleObservationRuntime(
			log, cfg.MotorcycleObservationMode, observationDiagnostics, metrics, bikeSink, time.Now,
		)
	default:
		err = &invalidObservationModeError{mode: cfg.MotorcycleObservationMode}
	}
	if err != nil {
		return nil, nil, nil, nil, nil, fmt.Errorf("build bike machine: %w", err)
	}

	// The alerter turns the person machine's PRESENT/ABSENT edges into a
	// dwell-confirmed PERSON_AT_BIKE alert that fires WHILE the person is
	// present. It owns the alert's ntfy + hub + history emission; the person
	// machine's own sink only carries the raw present/absent/gone stream.
	alerter = newPersonAtBikeAlerter(log, cfg, bikeM, hub, store, pinner, snooze, nil, time.Now)
	alerter.checkpointTrigger = checkpointTrigger
	alerter.observationDiagnostics = observationDiagnostics

	// Interaction evidence is independent of the existing bike and person dwell
	// machines. It consumes the same registered boxes but requires a multi-signal
	// observable outcome before emitting a high-priority alert.
	interactionAlert = newInteractionAlerter(log, cfg, alerter, hub, store, pinner, snooze, nil, nil)
	interactionAlert.checkpointTrigger = checkpointTrigger
	interactionAlert.observationDiagnostics = observationDiagnostics

	personM, err = dwellfsm.New(personMachineConfig(), markDirty(withHistory(makePersonSink(log, alerter, hub))), time.Now, dwellfsm.WithStreamID(personStreamID))
	if err != nil {
		return nil, nil, nil, nil, nil, fmt.Errorf("build person machine: %w", err)
	}
	return bikeM, personM, alerter, interactionAlert, observationRuntime, nil
}

// --- SSE consumer ---

// spatialPipeline bundles the fixed collaborators the SSE ingest loop threads
// through every frame. One value constructed at startup replaces the previous
// eleven-parameter signatures on runSSE/consumeSSEOnce/processSpatialFrame/
// onFrame; the per-frame inputs (frame, timestamps) stay explicit arguments.
// Nil members mean "disabled" exactly as the nil parameters used to.
type spatialPipeline struct {
	log                *slog.Logger
	cfg                config
	zones              *atomic.Pointer[loadedZones]
	bikeM              *dwellfsm.Machine
	personM            *dwellfsm.Machine
	interactionAlert   *interactionAlerter
	feed               *feedWatcher
	scene              *sceneGate
	asymmetricShadow   *asymmetricEMAShadow
	observationRuntime *motorcycleObservationRuntime
	metrics            *notifierMetrics
	// checkpoints receives the frame-boundary callback that turns a dirty
	// transition flag into a memory-only capture. Nil ⇒ disabled.
	checkpoints *stateCheckpointManager
}

// runSSE connects to cfg.SSEURL and feeds parsed frames to the FSM machines
// until ctx is cancelled. Reconnects with exponential backoff on any error.
func (p *spatialPipeline) runSSE(ctx context.Context) {
	log, feed := p.log, p.feed
	const (
		sseInitialBackoff = 1 * time.Second
		sseMaxBackoff     = 30 * time.Second
	)
	// One clock across reconnects: machine timestamps stay monotonic even when
	// the stream drops and resumes.
	clock := &frameClock{metrics: p.metrics}
	backoff := sseInitialBackoff
	for {
		if ctx.Err() != nil {
			return
		}
		err := p.consumeSSEOnce(ctx, clock)
		if ctx.Err() != nil {
			return
		}
		// The SSE connection ended (not a shutdown): unambiguous feed-loss. Declare
		// the feed down immediately so the machines freeze during the reconnect
		// backoff rather than waiting out feedDownAfter. The next delivered frame
		// after reconnect clears it (onFrameArrival → restore + rebaseline).
		if feed != nil {
			feed.connectionDropped(time.Now())
		}
		log.Info("sse_reconnecting", "backoff", backoff.String(), "err", errStr(err))
		select {
		case <-ctx.Done():
			return
		case <-time.After(backoff):
		}
		backoff *= 2
		if backoff > sseMaxBackoff {
			backoff = sseMaxBackoff
		}
	}
}

func errStr(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// consumeSSEOnce performs one HTTP GET against the SSE endpoint and reads
// `data:` lines until the connection drops or ctx is cancelled.
func (p *spatialPipeline) consumeSSEOnce(ctx context.Context, clock *frameClock) error {
	log, cfg, feed := p.log, p.cfg, p.feed
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, cfg.SSEURL, nil)
	if err != nil {
		return fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("Cache-Control", "no-cache")

	// No client-wide timeout: the SSE stream is long-lived. Request-scoped
	// cancellation via ctx is sufficient.
	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("dial: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("sse status %d", resp.StatusCode)
	}

	log.Info("sse_connected", "url", cfg.SSEURL)
	// A live connection is liveness: seed the last-frame clock so a slow-but-live
	// stream (connected, first frame pending) is not declared down. Does not clear
	// an active feed-down — only a real frame does (onFrameArrival).
	if feed != nil {
		feed.onConnected(time.Now())
	}

	// Use a generous Scanner buffer — a frame with 50 detections is well
	// under 16 KiB but we leave headroom for future schema expansion.
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 64*1024), 1024*1024)

	for scanner.Scan() {
		line := scanner.Text()
		// SSE event boundary is the empty line; we are stateless across
		// events because each event carries a single `data: ...` line in
		// this protocol (HTTPServer.swift uses "data: <json>\n\n").
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" {
			continue
		}
		p.ingestFramePayload(clock, []byte(payload), transportSSE)
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("scan: %w", err)
	}
	return errors.New("sse stream ended")
}

// ingestFramePayload parses one transport-delivered detections payload and
// runs the shared frame path: frameClock.observe → processSpatialFrame. Both
// the SSE consumer (consumeSSEOnce) and the MQTT consumer (mqtt.go) feed
// frames EXCLUSIVELY through here, so the machines see identical observations
// for identical payload bytes regardless of transport — the property
// dual-transport migration is certified against. transport tags
// the parse-failure log line only.
func (p *spatialPipeline) ingestFramePayload(clock *frameClock, payload []byte, transport string) {
	var fr frame
	if err := json.Unmarshal(payload, &fr); err != nil {
		p.log.Warn(transport+" parse failed", "err", err.Error())
		return
	}
	// Two clocks, deliberately: arrival drives feed liveness (did a frame
	// reach us?), while the frame's own emit timestamp drives every dwell
	// and EMA computation (when did the camera see it?).
	arrival := time.Now()
	if transport == transportMQTT && fr.TimestampMs > 0 {
		age := arrival.Sub(time.UnixMilli(fr.TimestampMs))
		plausible := age >= -maxFrameClockSkew && age <= maxFrameClockSkew
		// Once this process has observed the detector's shared clock behaving
		// plausibly, an arbitrarily old later timestamp is known backlog. Before
		// that evidence exists, a wildly broken/legacy clock remains the
		// frameClock's concern and takes its established arrival-time fallback
		// instead of black-holing MQTT forever.
		if plausible {
			clock.mqttTimestampTrusted = true
		}
		if age > mqttMaxFrameAge && (plausible || clock.mqttTimestampTrusted) {
			if p.metrics != nil {
				p.metrics.mqttStaleDropped.Add(1)
			}
			return
		}
	}
	frameAt := clock.observe(fr, arrival)
	p.processSpatialFrame(fr, arrival, frameAt)
	// Frame boundary: processSpatialFrame has returned, so its deferred
	// spatialMu unlock has run. Only now may a transition-marked frame be
	// captured — a capture inside the frame (or inside a sink) would deadlock
	// on spatialMu — and the capture stays memory-only: the durable write +
	// fsync happens on the checkpoint writer goroutine, never here.
	p.checkpoints.onFrameBoundary()
}

// processSpatialFrame is the single ownership boundary for zone-dependent FSM
// access. When scene gating is enabled, its lock also covers zone publication
// and reload resets, so dwellfsm's externally synchronized machines are never
// reset concurrently with Update or State.
//
// arrival is the notifier's wall clock when the frame was delivered and feeds
// only the feed-liveness watcher; frameAt is the frame's own emit timestamp
// (frameClock.observe) and feeds every dwell, EMA, and evidence computation.
func (p *spatialPipeline) processSpatialFrame(fr frame, arrival, frameAt time.Time) {
	zones, feed, scene, interactionAlert := p.zones, p.feed, p.scene, p.interactionAlert
	if scene != nil {
		scene.spatialMu.Lock()
		defer scene.spatialMu.Unlock()
	}
	z := zones.Load()
	if z == nil {
		return
	}
	// Mark liveness FIRST. If the feed was down, this triggers restore +
	// rebaseline (Reset both machines, unfreeze) so this very frame seeds the
	// fresh machines instead of hitting the frozen gate in onFrame.
	if feed != nil {
		if feed.onFrameArrival(arrival) && interactionAlert != nil {
			// The presence machines were rebaselined after a feed outage. Discard
			// the interaction engine's equally stale, process-local baseline and
			// open episode before this restored frame seeds fresh observations.
			if scene != nil {
				scene.discardRestoredCheckpointOnFeedGap()
			}
			interactionAlert.resetSpatialState()
		}
	}
	stateUpdated := p.onFrame(z, fr, frameAt)
	if scene != nil {
		scene.admitRestoredCheckpointAfterFrame(stateUpdated, frameAt)
	}
}

// onFrame feeds one SSE detection frame into the bike and person FSMs.
//
// Bike path: computes best IoZ of any motorcycle against motorcycle_zone. Off
// feeds it directly to the authoritative machine; shadow/active feed the raw
// legacy lane plus the classifier-backed candidate and select one authority.
// Each machine handles EMA, hysteresis, dwell, and rate-limiting internally.
//
// Person path: computes binary centroid-in-bufferzone indicator (0.0 or 1.0),
// feeds it to personM.Update. The machine handles dwell + rate-limit. The
// personM sink gates PERSON_AT_BIKE on bike presence (see makePersonSink).
//
// Interaction path: the same registered bike and in-buffer person
// boxes feed a deterministic evidence engine. Posture remains supporting-only;
// it cannot trigger an alert without an observable bike or cover outcome.
func (p *spatialPipeline) onFrame(z *loadedZones, fr frame, frameAt time.Time) bool {
	log, cfg := p.log, p.cfg
	bikeM, personM := p.bikeM, p.personM
	interactionAlert, feed, scene, asymmetricShadow := p.interactionAlert, p.feed, p.scene, p.asymmetricShadow
	// Feed-loss guard (feedloss.go). While the camera feed is declared down, the
	// machines are FROZEN — no Update, no transition — so a dead feed cannot decay
	// bike presence into a false BIKE_GONE. The freeze is dropped by feedWatcher
	// on the next frame after it Resets (rebaselines) the machines, so this gate
	// is the last frozen state seen before rebaseline. Checked BEFORE the
	// lightning guard: a dead feed is the broader outage. Absent a feedWatcher
	// (tests, disabled) this is a no-op.
	//
	// The isFrozen() read is lock-free and NOT atomic with the machine update below.
	// Feed restore runs on this SSE path, while zone reload reset is serialized by
	// sceneGate.spatialMu around this entire call. The only other cross-goroutine
	// writer of frozen is the monitor's enterDown (checkTimeout), and enterDown
	// never touches the Machines off their owner path: it raises the gate and
	// resets only internally synchronized notifier alert/interaction state. A
	// just-delivered frame may already be in flight as the gate rises; the inner
	// paused checks prevent it from re-arming state after that reset.
	if feed != nil && feed.isFrozen() {
		if cfg.Debug {
			log.Debug("feed_down_skip_frame", "frame_num", fr.FrameNum)
		}
		return false
	}
	for _, observed := range fr.Detections {
		if !observed.validGeometry() {
			log.Warn("invalid_detection_geometry_spatial_alerts_paused", "frame_num", fr.FrameNum)
			if scene != nil {
				scene.rejectSpatialFrame(z, fr.SceneValidity, frameAt, "invalid_detection_geometry")
			}
			return false
		}
	}

	// All zone-dependent state fails closed unless the detector says
	// this frame is registered against the exact same ZoneSpec bytes. A valid
	// small translation is applied below by mapping boxes back into reference
	// coordinates; suspect/invalid/missing/mismatched metadata freezes and
	// rebaselines every spatial timer and dwell machine.
	registration := sceneRegistrationTransform{Scale: 1}
	if scene != nil {
		var allowed bool
		allowed, registration = scene.allowFrame(z, fr.SceneValidity, frameAt)
		if !allowed {
			if cfg.Debug {
				log.Debug("scene_validity_skip_frame", "frame_num", fr.FrameNum)
			}
			return false
		}
	}
	registeredDetections := make([]detection, 0, len(fr.Detections))
	for _, observed := range fr.Detections {
		registered, ok := observed.registered(registration)
		if !ok {
			log.Warn("invalid_registered_geometry_spatial_alerts_paused", "frame_num", fr.FrameNum)
			if scene != nil {
				scene.rejectSpatialFrame(z, fr.SceneValidity, frameAt, "invalid_registered_geometry")
			}
			return false
		}
		registeredDetections = append(registeredDetections, registered)
	}

	// Lightning guard. A frame flagged global_change (a lightning flash
	// or exposure swing) — plus a short cooldown after it — carries garbage
	// geometry: phantom boxes, dropped tracks, warped aspect ratios. FREEZE rather
	// than react: hold every alert input for the disturbance so a flash cannot
	// reset a dwell, spawn a phantom person, or drop a track into a track-drop
	// fire. This holds state (the machines keep their pre-flash presence via their
	// own EMA/dwell memory since we simply don't call Update); it never resets it.
	//
	// The interaction engine uses the same max-wins freeze. Absent global_change
	// (old detector schema) the field is false and nothing freezes.
	if interactionAlert != nil {
		if fr.GlobalChange {
			interactionAlert.freeze(frameAt)
		}
		if interactionAlert.frozen(frameAt) {
			if cfg.Debug {
				log.Debug("lightning_freeze_skip_frame", "frame_num", fr.FrameNum, "global_change", fr.GlobalChange)
			}
			// Skip machine and interaction evidence updates during bad geometry.
			return false
		}
	}

	// Compute best IoZ of any motorcycle (covered or uncovered) against the bike
	// zone. The detector already applied its class-specific confidence threshold;
	// cfg.ConfidenceMin is only an explicit, optional extra operator floor.
	var bestIoZ float64
	var observedBike *interactionevidence.Object
	var bestRawBike detection // raw-pixel twin of the best registered bike box
	for i, d := range registeredDetections {
		if !isBikeClass(d.ClassID) {
			continue
		}
		if d.Confidence < cfg.ConfidenceMin {
			continue
		}
		v := IoZ(d.bbox(), z.bikePoly)
		if v > bestIoZ {
			bestIoZ = v
			bestRawBike = fr.Detections[i]
			className := "covered_motorcycle"
			if d.ClassID == classUncoveredMotorcycle {
				className = "uncovered_motorcycle"
			}
			observedBike = &interactionevidence.Object{Class: className, Confidence: d.Confidence, Box: interactionevidence.Rect{X: d.X, Y: d.Y, W: d.W, H: d.H}}
		}
	}

	// The qualified describe crop: bike zone plus buffer zone.
	if cz, ok := unionBounds(z.bikePoly, z.bufferPoly); ok {
		clipBikeBoxes.SetCropZone(cz)
	}
	// Feed the description crop history: the best in-zone motorcycle, in raw
	// camera pixels (what the recorded video contains), once it overlaps the zone
	// as much as the presence machine's own enter threshold.
	if observedBike != nil && bestIoZ >= presence.BikeEnterThreshold {
		zb, hasZone := zoneBounds(z.bikePoly)
		clipBikeBoxes.Record(frameAt, bestRawBike.bbox(), zb, hasZone)
	}

	if cfg.Debug {
		log.Debug(
			"sse_event",
			"frame_num", fr.FrameNum,
			"detections", len(fr.Detections),
			"best_ioz", bestIoZ,
			"bike_state", bikeM.State().String(),
		)
	}

	// Off is the exact legacy call. Shadow and active execute the same two lanes;
	// the runtime changes only which lane owns the sink and downstream state.
	if p.observationRuntime == nil {
		bikeM.Update(bestIoZ, frameAt)
	} else {
		p.observationRuntime.Observe(fr, z.bikePoly, registration, bestIoZ, frameAt)
	}
	// The separate AsymmetricEMA experiment always compares against the raw
	// legacy lane, even after UNKNOWN promotion, so occlusion semantics cannot
	// contaminate the smoother experiment's baseline.
	if asymmetricShadow != nil {
		comparisonMachine := bikeM
		if p.observationRuntime != nil {
			comparisonMachine = p.observationRuntime.legacy
		}
		asymmetricShadow.Observe(bestIoZ, frameAt, comparisonMachine)
	}

	// Snapshot the authoritative bike machine's presence NOW, on this ingest
	// goroutine, right after its update and BEFORE personM.Update. bikeM.State()
	// is a plain field read that must not be touched off-goroutine; the alerters'
	// timer callbacks read these lock-free snapshots instead. It must precede
	// personM.Update because that call can synchronously emit an ABSENT edge whose
	// track-drop gate reads the snapshot — reading it after would gate on the
	// previous frame's bike state.
	bikePresent := bikeM.State() == dwellfsm.StatePresent
	if interactionAlert != nil {
		interactionAlert.observeBikePresence(bikePresent, frameAt)
	}

	// Person: binary centroid-in-buffer-zone indicator (1.0 present, 0.0 empty),
	// fed to personM which EMA-smooths it and applies hysteresis exactly like
	// the bike path. The time-aware EMA (personEMATimeConstant) holds the
	// smoothed presence high across a crouching person's per-frame flicker and
	// 1-3s detection gaps, so the machine stays PRESENT and the dwell window is
	// not reset. The same optional extra operator floor applies here.
	var personIndicator float64
	var observedPerson *interactionevidence.Object
	var observedPersonConfidence float64
	// lowestHW is the deepest-bent aspect ratio among in-buffer persons this
	// frame (0 == no person in buffer). w>0 is guaranteed by the detector schema
	// but guarded anyway so a zero-width box can never divide.
	var lowestHW float64
	for _, d := range registeredDetections {
		if d.ClassID != classPerson {
			continue
		}
		if d.Confidence < cfg.ConfidenceMin {
			continue
		}
		if !centroidIn(d.bbox(), z.bufferPoly) {
			continue
		}
		personIndicator = 1.0
		if d.Confidence > observedPersonConfidence {
			observedPersonConfidence = d.Confidence
			observedPerson = &interactionevidence.Object{Class: "person", Confidence: d.Confidence, Box: interactionevidence.Rect{X: d.X, Y: d.Y, W: d.W, H: d.H}}
		}
		if d.W > 0 {
			hw := d.H / d.W
			if lowestHW == 0 || hw < lowestHW {
				lowestHW = hw
			}
		}
	}
	// Feed person indicator. Dwell and rate-limiting handled inside personM.
	// PERSON_AT_BIKE gate (bike must be present) is enforced in makePersonSink.
	personM.Update(personIndicator, frameAt)

	if interactionAlert != nil {
		interactionAlert.onFrame(interactionevidence.Observation{At: frameAt, Bike: observedBike, Person: observedPerson, PostureHW: lowestHW})
	}
	return true
}

// --- zones reload ticker ---

// reloadOutcome reports what one reload attempt did, so the caller (and tests)
// can distinguish the content-aware paths without reparsing logs.
type reloadOutcome int

const (
	reloadNoContentChange reloadOutcome = iota // read + hashed; exact bytes identical → NO swap
	reloadApplied                              // newer revision accepted; new spec live
	reloadError                                // read/parse/revision failed; previous spec kept
)

// reloadZonesOnce performs one content-aware reload attempt against cfg.ZonesPath
// and returns the outcome. It is the pure, testable body of the reload ticker.
//
// The EXACT CONTENT HASH is the authority — computed from freshly-read bytes on
// every tick. mtime is deliberately not consulted as a gate: it can be coarse
// (1s/2s filesystems) or preserved across a copy/restore (cp -p, backup restore),
// either of which could hide a real geometry change behind an unchanged mtime.
// The zone file is small and the cadence is zonesReloadInterval
// (30s), so re-reading + hashing every tick is negligible and removes mtime as a
// correctness dependency entirely.
//
//   - exact content hash unchanged → return WITHOUT storing anything: the live pointer
//     is left exactly as-is (no swap, no allocation), so the SSE loop keeps
//     reading the same snapshot. This is the fix for hand-edit / editor-rewrite
//     churn — a no-op re-save can no longer perturb the live geometry.
//   - changed bytes with a newer revision → swap in the complete ZoneSpec.
//   - changed bytes without a newer revision → reject and retain the live spec.
func reloadZonesOnce(log *slog.Logger, cfg config, zones *atomic.Pointer[loadedZones]) reloadOutcome {
	z, err := readZones(cfg.ZonesPath)
	if err != nil {
		log.Warn("zones reload failed", "err", err.Error())
		return reloadError
	}
	cur := zones.Load()
	if cur != nil && z.contentHash == cur.contentHash {
		if cfg.Debug {
			log.Debug("zones_no_content_change", "content_sha256", z.contentHash[:12])
		}
		// No swap: the current pointer is authoritative and unchanged. Returning
		// here leaves zones.Load() identical for the SSE reader.
		return reloadNoContentChange
	}
	if cur != nil && z.revision <= cur.revision {
		log.Warn("zones reload rejected", "reason", "non_monotonic_revision", "current_revision", cur.revision, "proposed_revision", z.revision)
		return reloadError
	}
	zones.Store(z)
	log.Info(
		"zones_reloaded",
		"mtime", z.mtime.Format(time.RFC3339),
		"geom_hash", z.geomHash[:12],
		"revision", z.revision,
		"content_sha256", z.contentHash,
	)
	return reloadApplied
}

// reloadZonesForScene makes publishing a new ZoneSpec and resetting all state
// derived from the previous spec one atomic operation relative to frame
// processing. A nil scene preserves the standalone loader behavior used by
// tests and configurations without scene gating.
func reloadZonesForScene(log *slog.Logger, cfg config, zones *atomic.Pointer[loadedZones], scene *sceneGate, now time.Time) reloadOutcome {
	if scene == nil {
		return reloadZonesOnce(log, cfg, zones)
	}
	scene.spatialMu.Lock()
	defer scene.spatialMu.Unlock()
	outcome := reloadZonesOnce(log, cfg, zones)
	if outcome == reloadApplied {
		scene.configurationReloadedLocked(zones.Load(), now)
	}
	return outcome
}

func runZonesReloader(ctx context.Context, log *slog.Logger, cfg config, zones *atomic.Pointer[loadedZones], scene *sceneGate) {
	ticker := time.NewTicker(zonesReloadInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			reloadZonesForScene(log, cfg, zones, scene, time.Now())
		}
	}
}

// --- main ---

func main() {
	// -export-jsonl (rollback escape hatch): one-shot re-emission of
	// the SQLite journal as JSONL, then exit. Registered before any long-lived
	// setup so the escape hatch works even when the live pipeline cannot start.
	exportJSONL := flag.Bool("export-jsonl", false,
		"one-shot: re-emit the SQLite history journal (EVENTS_HISTORY_DB) as JSONL to EVENTS_HISTORY_PATH, then exit")
	importLostAlerts := flag.Bool("import-lost-alerts", false,
		"one-shot: re-apply the emergency shutdown spill (EVENTS_HISTORY_DB + .lost-alerts.jsonl) into the history database, rename it .recovered, then exit (run with the notifier stopped)")
	flag.Parse()

	cfg := loadConfig()

	logLevel := slog.LevelInfo
	if cfg.Debug {
		logLevel = slog.LevelDebug
	}
	logWriter := newNonBlockingLogWriter(os.Stderr, defaultLogQueueSize)
	defer logWriter.Close(time.Second)
	log := slog.New(slog.NewJSONHandler(logWriter, &slog.HandlerOptions{Level: logLevel}))

	if *importLostAlerts {
		if err := importLostAlertSpill(cfg.HistoryDBPath, log); err != nil {
			log.Error("import_lost_alerts_failed", "err", err.Error(), "db", cfg.HistoryDBPath)
			logWriter.Close(time.Second)
			os.Exit(1)
		}
		return
	}
	if *exportJSONL {
		if err := exportHistoryJSONL(cfg.HistoryDBPath, cfg.HistoryPath, log); err != nil {
			log.Error("export_jsonl_failed", "err", err.Error(), "db", cfg.HistoryDBPath, "out", cfg.HistoryPath)
			logWriter.Close(time.Second)
			os.Exit(1)
		}
		return
	}

	log.Info(
		"notifier starting",
		"ntfy_topic", cfg.NtfyTopic,
		"ntfy_base_url", cfg.NtfyBaseURL,
		"zones_path", cfg.ZonesPath,
		"sse_url", cfg.SSEURL,
		"detections_transport", cfg.DetectionsTransport,
		"events_listen", cfg.EventsListen,
		"history_path", cfg.HistoryPath,
		"history_backend", cfg.HistoryBackend,
		"history_db", cfg.HistoryDBPath,
		"history_v2_enabled", cfg.HistoryV2Enabled,
		"state_checkpoint_path", cfg.StateCheckpointPath,
		"state_checkpoint_interval", cfg.StateCheckpointInterval,
		"state_checkpoint_max_age", cfg.StateCheckpointMaxAge,
		"state_checkpoint_disabled", cfg.StateCheckpointDisabled,
		"confidence_min", cfg.ConfidenceMin,
		"dashboard_base_url", cfg.DashboardBaseURL,
		"motorcycle_observation_mode", cfg.MotorcycleObservationMode,
		"debug", cfg.Debug,
	)

	// Initial zones load is required — if zones file is missing the dwell
	// math is meaningless. Log + exit 1 and let the container
	// restart policy back off.
	z, err := readZones(cfg.ZonesPath)
	if err != nil {
		log.Error("initial zones load failed", "err", err.Error(), "path", cfg.ZonesPath)
		logWriter.Close(time.Second)
		os.Exit(1)
	}
	log.Info("zones_loaded", "mtime", z.mtime.Format(time.RFC3339))

	var zones atomic.Pointer[loadedZones]
	zones.Store(z)

	// hub is the in-process fan-out broadcaster for the local SSE event feed.
	// Constructed before the machines so their sinks can tee events into it.
	hub := eventfeed.NewHub()
	metrics := &notifierMetrics{}
	metrics.setConfidenceMin(cfg.ConfidenceMin)
	observationDiagnostics := &observationDiagnostics{}
	shadowCfg, shadowCfgErr := loadAsymmetricEMAShadowConfig()
	var asymmetricShadow *asymmetricEMAShadow
	if shadowCfgErr != nil {
		log.Warn("asymmetric_ema_shadow_disabled", "reason", shadowCfgErr.Error())
	} else if shadowCfg.Enabled {
		asymmetricShadow, err = newAsymmetricEMAShadow(log, shadowCfg)
		if err != nil {
			log.Warn("asymmetric_ema_shadow_disabled", "reason", err.Error())
			asymmetricShadow = nil
		} else {
			log.Info("asymmetric_ema_shadow_enabled", "stream", shadowCfg.Stream,
				"attack_alpha", shadowCfg.AttackAlpha, "release_alpha", shadowCfg.ReleaseAlpha,
				"config_sha256", asymmetricShadow.configSHA)
		}
	} else {
		log.Info("asymmetric_ema_shadow_disabled", "reason", "not_enabled")
	}

	// Durable event history is best-effort: if the selected store cannot be
	// opened (e.g. /data not mounted, or a failed Stage 1 import), history is
	// disabled but the live feed and the core detector→dwellfsm→ntfy loop
	// continue unaffected. The backend switch: "jsonl"
	// (default) keeps today's store; "sqlite" opens events.db and, at first
	// boot, one-shot imports the frozen JSONL log (Stage 1). store is the
	// backend seam (historyStore): a nil interface means disabled everywhere
	// downstream, so a concrete pointer is only assigned on success.
	var store historyStore
	switch cfg.HistoryBackend {
	case historyBackendSQLite:
		s, err := newSQLiteEventStore(cfg.HistoryDBPath, cfg.HistoryPath, log)
		if err != nil {
			log.Warn("event history disabled", "err", err.Error(), "path", cfg.HistoryDBPath, "backend", cfg.HistoryBackend)
		} else {
			s.setMetrics(metrics)
			store = s
			log.Info("event history enabled", "path", cfg.HistoryDBPath, "backend", cfg.HistoryBackend)
		}
	default:
		s, err := newEventStore(cfg.HistoryPath, log)
		if err != nil {
			log.Warn("event history disabled", "err", err.Error(), "path", cfg.HistoryPath)
		} else {
			s.setMetrics(metrics)
			store = s
			log.Info("event history enabled", "path", cfg.HistoryPath)
		}
	}

	// Clip layer: stamps a clip range on every alert-class event and
	// pins alert clips to /data/events via mediamtx's playback API. Range stamping
	// always runs; pinning is best-effort and never blocks an alert push. The
	// pinner shares the durable store so it can append the pinned-file amendment.
	clipCfg := loadClipConfig()
	log.Info(
		"clip layer",
		"playback_url", clipCfg.PlaybackBaseURL,
		"path", clipCfg.Path,
		"events_dir", clipCfg.EventsDir,
		"pin_enabled", clipCfg.Enabled,
	)
	clipBikeBoxes = newBikeBoxTracker()
	pinner := newClipPinner(clipCfg, log, store, nil, metrics)

	// Ride-out snooze: the owner-armed suppression of the departure-burst alerts,
	// with auto-rearm on the bike's return. Constructed before the machines so the
	// bike sink + both alerters can consult it, and exposed on the :9093 listener
	// via POST/GET /api/snooze* (see runEventServer).
	snooze := newSnoozeState(log, time.Now)
	switch {
	case cfg.SnoozeToken != "":
		log.Info("snooze_token_set", "action_base_url", cfg.SnoozeActionBaseURL, "action_button", cfg.SnoozeActionSecret != "")
	case cfg.SnoozeAllowOpen:
		log.Warn("snooze_open_mode — SNOOZE_TOKEN unset and SNOOZE_ALLOW_OPEN=1: arm/clear are UNGUARDED (dev only)")
	default:
		log.Warn("snooze_disabled — SNOOZE_TOKEN unset: POST /api/snooze[/clear] fail closed (503). Set SNOOZE_TOKEN to enable.")
	}
	if cfg.NtfyTopic == "" {
		log.Error("ntfy_disabled — NTFY_TOPIC unset: alert pushes will NOT be delivered. Set it in the environment.")
	}

	// The checkpoint dirty flag exists before the machines so their sinks can
	// tee onto it; the manager that consumes it is constructed after them.
	checkpointTrigger := newCheckpointWriteTrigger(cfg.StateCheckpointDisabled, metrics)
	bikeM, personM, alerter, interactionAlert, observationRuntime, err := buildMachines(log, cfg, hub, store, pinner, snooze, checkpointTrigger, observationDiagnostics, metrics)
	if err != nil {
		log.Error("machine init failed", "err", err.Error())
		logWriter.Close(time.Second)
		os.Exit(1)
	}
	if observationRuntime == nil {
		log.Info("motorcycle_observation_runtime_disabled", "mode", motorcycleObservationModeOff)
	} else {
		log.Info("motorcycle_observation_runtime_enabled", "mode", observationRuntime.mode,
			"policy", motorcycleObservationPolicy, "classifier_config_sha256", observationRuntime.configSHA)
	}

	// Feed-loss gate (feedloss.go): freezes the bike + person machines and pauses
	// alerts when the detector SSE stops delivering frames, so a dead feed can no
	// longer decay bike presence into a false BIKE_GONE. Emits camera_down /
	// camera_restored on its own stream + a rate-limited push. Wired into runSSE
	// (frame flow + connection drops) and its own monitor goroutine (timeout).
	feed := newFeedWatcher(log, cfg, bikeM, personM, hub, store, newFeedNtfyEmitter(cfg), time.Now)
	scene := newSceneGate(log, z, bikeM, personM, alerter, interactionAlert, hub, store, newSceneNtfyEmitter(cfg))
	// A feed-down edge invalidates notifier-owned wall-clock and interaction
	// state immediately. The Machines themselves stay on processSpatialFrame's
	// owner path and are rebaselined by feed restore. The paused predicate closes
	// the in-flight-frame race: a person PRESENT edge cannot re-arm after reset.
	alerter.spatialAlertsPaused = feed.isFrozen
	interactionAlert.spatialAlertsPaused = feed.isFrozen
	feed.spatialReset = func() {
		alerter.resetSpatialState()
		interactionAlert.resetSpatialState()
	}
	feed.asymmetricShadow = asymmetricShadow
	scene.asymmetricShadow = asymmetricShadow
	feed.observationRuntime = observationRuntime
	scene.observationRuntime = observationRuntime
	stateCheckpoints := newStateCheckpointManager(log, cfg, &zones, bikeM, personM, alerter, interactionAlert, observationRuntime, scene, feed, metrics, checkpointTrigger, time.Now)
	if stateCheckpoints == nil {
		log.Warn("state_checkpoint_disabled — restart recovery will rebaseline")
	} else {
		restoreAt := time.Now()
		if err := stateCheckpoints.restore(restoreAt); err != nil {
			level := slog.LevelWarn
			if errors.Is(err, restartcheckpoint.ErrMissing) {
				level = slog.LevelInfo
			}
			log.Log(context.Background(), level, "state_checkpoint_not_restored", "reason", err.Error(), "path", cfg.StateCheckpointPath)
		} else {
			asymmetricShadow.RequireWashout("production_checkpoint_restore", restoreAt)
			log.Info("state_checkpoint_loaded_pending_admission", "path", cfg.StateCheckpointPath)
		}
	}
	zonesAPI := &zoneAPI{log: log, cfg: cfg, zones: &zones, scene: scene}
	log.Info("feed_loss_gate", "feed_down_after", cfg.FeedDownAfter.String(), "restore_push", cfg.FeedRestorePush)
	// Safety-net stops (idempotent): the primary cancellation happens explicitly
	// on the ctx.Done() edge below, before the drain, so no dwell/track-drop timer
	// stays live during shutdown. These defers cover any early return path.
	defer alerter.stop()
	defer interactionAlert.stop()
	defer pinner.Stop()
	defer snooze.stop()

	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	// The history store runs on its OWN lifecycle (store.Stop), not the process
	// ctx, so it keeps accepting amendments until we explicitly stop it AFTER the
	// pin workers drain (below). It is therefore not part of the ctx-driven worker
	// pool.
	if store != nil {
		go store.run()
	}

	workerCount := 4
	if stateCheckpoints != nil {
		workerCount++
	}
	done := make(chan struct{}, workerCount)
	eventServerDone := make(chan struct{})
	go func() {
		pipeline := &spatialPipeline{
			log: log, cfg: cfg, zones: &zones,
			bikeM: bikeM, personM: personM,
			interactionAlert: interactionAlert, feed: feed, scene: scene,
			asymmetricShadow: asymmetricShadow, metrics: metrics,
			observationRuntime: observationRuntime,
			checkpoints:        stateCheckpoints,
		}
		// Transport selection (dark by default): both
		// branches feed the identical frame path (ingestFramePayload →
		// frameClock → processSpatialFrame); only the framing/dial layer
		// differs. SSE remains the fallback for at least one release after
		// the MQTT cutover.
		switch cfg.DetectionsTransport {
		case transportMQTT:
			pipeline.runMQTT(ctx, newPahoMQTTClient)
		default:
			pipeline.runSSE(ctx)
		}
		done <- struct{}{}
	}()
	if stateCheckpoints != nil {
		go func() {
			stateCheckpoints.run(ctx)
			done <- struct{}{}
		}()
	}
	go func() {
		feed.run(ctx)
		done <- struct{}{}
	}()
	go func() {
		runZonesReloader(ctx, log, cfg, &zones, scene)
		done <- struct{}{}
	}()
	go func() {
		// Event feed (live SSE + durable history + snooze API) is best-effort: a
		// listen failure logs but never takes down the core loop.
		runEventServer(ctx, log, cfg.EventsListen, hub, store, metrics, newSnoozeHandlers(log, snooze, cfg.SnoozeToken, cfg.SnoozeAllowOpen), feed, zonesAPI, asymmetricShadow, observationRuntime, clipCfg.EventsDir, cfg.HistoryV2Enabled, cfg.HistoryV2Token)
		close(eventServerDone)
		done <- struct{}{}
	}()

	<-ctx.Done()
	log.Info("shutdown signal received — draining")
	// Freeze alert mutations immediately but retain their temporal state. The
	// final checkpoint is written only after ctx-driven frame/reload workers have
	// quiesced, closing the gap between capture and timer/frame mutation.
	alerter.pauseForShutdown()
	interactionAlert.pauseForShutdown()
	// Stop accepting HTTP work and let active PATCH handlers finish their
	// bounded persistence acknowledgement before the store's final drain.
	<-eventServerDone
	// Stop the pinner FIRST: this aborts any in-flight fetch and waits for every
	// pin worker to finish, INCLUDING its final store.Append amendment. Only then
	// do we stop the store, so its final synchronous drain captures that last
	// amendment instead of racing the worker (FINDING #4).
	pinner.Stop()
	// Wait briefly for every ctx-driven producer to quiesce before closing
	// history admission. If one misses the deadline, Stop's admission barrier
	// still rejects any late append rather than accepting data behind the drain.
	timeout := time.NewTimer(3 * time.Second)
	defer timeout.Stop()
	pending := workerCount
	timedOut := false
	for pending > 0 {
		select {
		case <-done:
			pending--
		case <-timeout.C:
			log.Warn("shutdown timeout — exiting")
			timedOut = true
			pending = 0
		}
	}
	if !timedOut && stateCheckpoints != nil {
		if err := stateCheckpoints.saveNow(time.Now()); err != nil {
			if errors.Is(err, errCheckpointNotReady) {
				log.Info("final_state_checkpoint_skipped", "reason", err.Error())
			} else {
				log.Warn("final_state_checkpoint_save_failed", "err", err.Error())
			}
		}
	}
	alerter.stop()
	interactionAlert.stop()
	// Now that append-producing workers have drained (or hit the bounded shutdown
	// deadline), atomically reject new work and flush every admitted record.
	if store != nil {
		store.Stop()
	}
	if timedOut {
		return
	}
	log.Info("clean shutdown")
}
