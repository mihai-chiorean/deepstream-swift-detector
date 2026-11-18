// notifier consumes detector frames over SSE (or MQTT with
// DETECTIONS_TRANSPORT=mqtt) and posts ntfy notifications when:
//
//   - BIKE_GONE: the motorcycle has been absent from motorcycle_zone for 60 s
//     (EMA-smoothed IoZ presence via dwellfsm.Machine).
//   - PERSON_AT_BIKE: a person centroid has been in motorcycle_buffer_zone for
//     15 s, is still there, and the bike is PRESENT. It fires while the person
//     is on scene (personalert.go).
//   - INTERACTION_OBSERVED: sustained person-bike proximity followed by an
//     observable cover-state change, strong local change with motion, or
//     motion and bike departure. Posture and track loss are supporting-only.
//
// Class IDs follow labels.txt (not COCO): covered_motorcycle=0,
// uncovered_motorcycle=1, person=3.
//
// Frame schema (detector DetectionBroadcaster.swift):
//
//	data: {"frameNum":N,"ptsNs":...,"rtpTimestamp90k":...,"timestampMs":...,
//	       "detections":[{"classId":2,"confidence":0.87,
//	                      "x":100,"y":200,"w":150,"h":80,"trackId":3}]}
//
// Boxes are top-left + width/height in source pixels, not [x1,y1,x2,y2].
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
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	interactionevidence "github.com/mihai-chiorean/deepstream-swift-detector/notifier/interaction"
	observationclassifier "github.com/mihai-chiorean/deepstream-swift-detector/notifier/observation"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/presence"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/restartcheckpoint"
)

// Class IDs from labels.txt. Both motorcycle variants feed the bike FSM.
const (
	classCoveredMotorcycle   = 0
	classUncoveredMotorcycle = 1
	classPerson              = 3

	// Mirrors of nvinfer_config.txt thresholds, for observability only; a
	// contract test keeps them in sync. They never gate a detection here.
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

	// Person dwell mirrors the bike path: a binary centroid-in-buffer-zone
	// indicator feeds a dwellfsm.Machine whose PRESENT/ABSENT edges drive the
	// PERSON_AT_BIKE dwell timer (personalert.go). The alert fires while the
	// person is still present, not on EventGone, which lags the departure.
	// Time-aware EMA preserves presence through brief detection gaps; see
	// TestPersonDwell* for the threshold margins.
	personEMATimeConstant = presence.PersonEMATimeConstant
	personEnterThreshold  = presence.PersonEnterThreshold // hysteretic rising edge for person presence
	personExitThreshold   = presence.PersonExitThreshold  // hysteretic falling edge for person absence
	// The detector owns class-specific confidence admission (covered_motorcycle
	// is admitted down to 0.10). Zero trusts every non-negative detection while
	// excluding DeepStream's tracker-only sentinel (-0.1).
	// NOTIFIER_CONFIDENCE_MIN adds an optional operator floor.
	defaultConfidenceMin = 0.0
)

// --- env config ---

type config struct {
	NtfyTopic   string
	NtfyBaseURL string
	ZonesPath   string
	SSEURL      string
	// DetectionsTransport is "sse" (default) or "mqtt". Unknown values
	// normalize to "sse" so a typo cannot disable the alert path.
	DetectionsTransport string
	// MQTTBrokerHost/MQTTBrokerPort locate the broker (same env names as the
	// detector publisher).
	MQTTBrokerHost string
	MQTTBrokerPort string
	// MQTTTopicPrefix is the per-camera topic prefix.
	MQTTTopicPrefix string
	// MQTTClientID is the broker session identity. The broker disconnects an
	// existing session when another client connects with the same ID, so a
	// second notifier instance needs its own MQTT_CLIENT_ID.
	MQTTClientID string
	EventsListen string
	HistoryPath  string
	// HistoryBackend is "jsonl" (default, append-only file) or "sqlite"
	// (WAL-mode store that never sheds alert-class events). Unknown values
	// normalize to "jsonl".
	HistoryBackend string
	// HistoryDBPath is the SQLite path used when HistoryBackend is "sqlite".
	// HistoryPath is then the one-shot import source and the -export-jsonl
	// target.
	HistoryDBPath string
	// HistoryV2Enabled exposes the SQLite-only source-sync API. With the JSONL
	// backend the route serves a typed 503 rather than an empty history.
	HistoryV2Enabled bool
	// HistoryV2Token is the bearer credential for the v2 API. It is never
	// logged; an absent or weak value makes the route return a typed 503.
	HistoryV2Token string
	// ConfidenceMin is an optional global floor applied after the detector's
	// class-specific thresholds. Default zero.
	ConfidenceMin           float64
	Debug                   bool
	StateCheckpointPath     string
	StateCheckpointInterval time.Duration
	StateCheckpointMaxAge   time.Duration
	StateCheckpointDisabled bool

	// FeedDownAfter is the no-frames grace period before the feed is declared
	// down, the dwell machines freeze and alerts pause (feedloss.go), so a dead
	// feed cannot produce BIKE_GONE. Whole seconds via FEED_DOWN_AFTER.
	FeedDownAfter time.Duration
	// FeedRestorePush (FEED_RESTORE_PUSH=1) also pushes camera_restored to
	// ntfy. The restore event always reaches the hub and history.
	FeedRestorePush bool

	// SnoozeToken gates POST /api/snooze[/clear]. Empty ⇒ the mutating routes
	// fail closed (503) unless SnoozeAllowOpen is set.
	SnoozeToken string
	// SnoozeAllowOpen (SNOOZE_ALLOW_OPEN=1) is a dev-only opt-in to run the
	// mutating snooze routes open despite an empty SnoozeToken. Loud at startup.
	SnoozeAllowOpen bool
	// SnoozeActionBaseURL is the phone-reachable base the push's snooze button
	// POSTs to: a proxy's ticket-gated /api/snooze/action route, not the
	// notifier itself. Empty ⇒ no Action button.
	SnoozeActionBaseURL string
	// SnoozeActionSecret signs the short-lived ?ticket= on the button URL
	// (snooze_ticket.go). The URL crosses a public ntfy topic, so it must not
	// carry a reusable capability. The proxy's SNOOZE_ACTION_SECRET must match.
	SnoozeActionSecret string
	// DashboardBaseURL is the dashboard root used for the ntfy Click deep link
	// (?event=<event_id>). Empty ⇒ no Click header.
	DashboardBaseURL string
	// MotorcycleObservationMode: "off" uses the plain IoZ update; "shadow" runs
	// the validity-aware candidate without authoritative sinks; "active" makes
	// that candidate authoritative.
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

// clickURL returns base with ?event=<eventID> (or &event= when base already
// has a query), or "" when either input is empty.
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

// zoneGeomHash returns a hex SHA-256 over the two consumed polygons,
// independent of file formatting and unrelated zones.
func zoneGeomHash(bikePoly, bufferPoly [][2]float64) string {
	h := sha256.New()
	// Length-prefixed framing keeps the two polygons unambiguous.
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
	// GlobalChange is the detector's whole-frame change flag (lightning, an
	// exposure swing). Absent means false. See onFrame's interaction freeze gate.
	GlobalChange  bool               `json:"global_change"`
	SceneValidity *sceneValidityWire `json:"scene_validity"`
	// TrackerEvidence stays in raw detector vocabulary here; only
	// motorcycleObservationRuntime translates it.
	TrackerEvidence *trackerEvidenceWire `json:"trackerEvidence"`
}

// --- frame clock ---

// maxFrameClockSkew bounds how far a detector timestamp may sit from the
// notifier clock before arrival time is used instead. Both read the same
// device clock, so larger skew means a broken timestamp.
const maxFrameClockSkew = 5 * time.Minute

// frameClock derives the timestamp the presence machines run on: the
// detector's emit time, not delivery time, because a stalled connection
// delivers bursts with near-identical arrival times that would corrupt dwell
// math. dwellfsm drops backwards timestamps, so a backwards one is clamped to
// the last accepted value.
//
// It also records frameNum gaps (missed frames) and regressions (pipeline
// rebuilds) as metrics only; frameNum <= 0 is not tracked.
//
// Owned by a single ingest goroutine; it survives reconnects so timestamps
// stay monotonic across them.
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

// makeBikeSink returns the bike machine's sole MachineSink. It updates the
// ride-out snooze on every edge, posts the BIKE_GONE push, and publishes to the
// hub and history. One snooze decision per event is shared by the push, the hub
// and the durable record, so they cannot disagree about suppression.
//
// store and pinner may be nil (history or clip layer disabled). The ntfy POST
// runs in a goroutine because MachineSink.OnEvent must not block.
func makeBikeSink(log *slog.Logger, cfg config, hub *eventfeed.Hub, store historyStore, pinner *clipPinner, snooze *snoozeState, observationDiagnostics *observationDiagnostics) dwellfsm.MachineSink {
	client := ntfysink.NewClient(nil, strings.TrimRight(cfg.NtfyBaseURL, "/"), cfg.NtfyTopic, 5*time.Second)

	return dwellfsm.MachineSinkFunc(func(e dwellfsm.Event) {
		// Attach only the last bounded classifier conclusion. Raw tracker fields
		// never enter history-v2 or dwellfsm semantics.
		e = enrichObservationMetadata(e, observationDiagnostics)
		// For a GONE the returned flag is the suppression decision, taken in the
		// same locked operation that records the departure.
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
					Click:    clickURL(cfg.DashboardBaseURL, e.EventID),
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

// makePersonSink returns a MachineSink for the person-buffer-zone stream. It
// tees the raw present/absent/gone stream to the hub and drives the
// PERSON_AT_BIKE dwell alerter (personalert.go), which owns the alert's ntfy,
// hub and history emission.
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

	return teeSink(drive, hubSink(hub))
}

// --- machines construction ---

// personMachineConfig returns the person-dwell machine config, so tests can
// exercise the exact production settings.
func personMachineConfig() dwellfsm.Config {
	return presence.PersonConfig()
}

// buildMachines constructs the bike and person machines and their alerters.
// The bike machine is built first because the person alerter gates on it.
//
// store, when non-nil, receives every emitted event. checkpointTrigger, when
// non-nil, is marked dirty on every transition; sinks run with
// scene.spatialMu held, so marking is a constant-time atomic store and the
// capture happens after unlock at the frame boundary.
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
	// makeBikeSink owns the full bike fan-out, so no history tee here.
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

	alerter = newPersonAtBikeAlerter(log, cfg, bikeM, hub, store, pinner, snooze, nil, time.Now)
	alerter.checkpointTrigger = checkpointTrigger
	alerter.observationDiagnostics = observationDiagnostics

	// Interaction evidence is independent of the dwell machines and needs a
	// multi-signal outcome before alerting.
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

// spatialPipeline bundles the fixed collaborators the ingest loop passes to
// every frame. Nil members mean "disabled".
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
		// A dropped connection is feed loss: freeze the machines for the backoff
		// instead of waiting out feedDownAfter. The next frame restores them.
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
	// Seed the last-frame clock so a connected stream awaiting its first frame
	// is not declared down. Only a real frame clears an active feed-down.
	if feed != nil {
		feed.onConnected(time.Now())
	}

	// 1 MiB line limit; frames are far smaller.
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 64*1024), 1024*1024)

	for scanner.Scan() {
		line := scanner.Text()
		// Each event is a single `data: <json>` line.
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

// ingestFramePayload parses one detections payload and runs the shared frame
// path. Both SSE and MQTT go through here, so identical payload bytes produce
// identical machine input regardless of transport.
func (p *spatialPipeline) ingestFramePayload(clock *frameClock, payload []byte, transport string) {
	var fr frame
	if err := json.Unmarshal(payload, &fr); err != nil {
		p.log.Warn(transport+" parse failed", "err", err.Error())
		return
	}
	// Arrival time drives feed liveness; the frame's emit time drives dwell
	// and EMA math.
	arrival := time.Now()
	if transport == transportMQTT && fr.TimestampMs > 0 {
		age := arrival.Sub(time.UnixMilli(fr.TimestampMs))
		plausible := age >= -maxFrameClockSkew && age <= maxFrameClockSkew
		// Once the detector clock has looked plausible, an old timestamp is
		// backlog and is dropped. Before that, a broken clock falls back to
		// arrival time in frameClock rather than dropping every frame.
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
	// spatialMu is released here, so a dirty checkpoint may be captured; a
	// capture inside the frame would deadlock on spatialMu. The capture is
	// memory-only; the writer goroutine does the fsync.
	p.checkpoints.onFrameBoundary()
}

// processSpatialFrame is the ownership boundary for zone-dependent FSM access.
// With scene gating, spatialMu also covers zone publication and reload resets,
// so the externally synchronized machines are never reset during Update.
// arrival feeds only feed liveness; frameAt feeds everything else.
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
	// Mark liveness first: if the feed was down, this resets and unfreezes the
	// machines so this frame seeds them.
	if feed != nil {
		if feed.onFrameArrival(arrival) && interactionAlert != nil {
			// The interaction baseline is as stale as the machines; drop it too.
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
// Bike path: best IoZ of any motorcycle against motorcycle_zone. In "off" mode
// it goes straight to the machine; shadow/active also run the classifier-backed
// candidate and select one authority.
//
// Person path: a binary centroid-in-buffer-zone indicator for personM. The
// PERSON_AT_BIKE alerter gates on bike presence (personalert.go).
//
// Interaction path: the same registered boxes feed the evidence engine.
// Posture is supporting-only.
func (p *spatialPipeline) onFrame(z *loadedZones, fr frame, frameAt time.Time) bool {
	log, cfg := p.log, p.cfg
	bikeM, personM := p.bikeM, p.personM
	interactionAlert, feed, scene, asymmetricShadow := p.interactionAlert, p.feed, p.scene, p.asymmetricShadow
	// Feed-loss guard (feedloss.go): while the feed is down the machines get no
	// Update, so a dead feed cannot decay into a false BIKE_GONE.
	//
	// isFrozen() is lock-free and not atomic with the update below. The only
	// other writer is the monitor's enterDown, which never touches the machines;
	// a frame already in flight as the gate rises is stopped by the alerters'
	// own paused checks.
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

	// Zone-dependent state fails closed unless the frame is registered against
	// the same ZoneSpec bytes. A valid registration maps boxes back into
	// reference coordinates; anything else freezes and rebaselines.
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

	// Lightning guard: a global_change frame, plus a short cooldown, has
	// unreliable geometry. Skip Update so the machines hold their state rather
	// than react to it.
	if interactionAlert != nil {
		if fr.GlobalChange {
			interactionAlert.freeze(frameAt)
		}
		if interactionAlert.frozen(frameAt) {
			if cfg.Debug {
				log.Debug("lightning_freeze_skip_frame", "frame_num", fr.FrameNum, "global_change", fr.GlobalChange)
			}
			return false
		}
	}

	// Best IoZ of any motorcycle (covered or uncovered) against the bike zone.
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
	// Record the best in-zone motorcycle in raw camera pixels (what the
	// recording contains) for the description crop.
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

	// Shadow and active run the same two lanes; only the authoritative lane
	// differs.
	if p.observationRuntime == nil {
		bikeM.Update(bestIoZ, frameAt)
	} else {
		p.observationRuntime.Observe(fr, z.bikePoly, registration, bestIoZ, frameAt)
	}
	// The AsymmetricEMA experiment always compares against the plain IoZ lane.
	if asymmetricShadow != nil {
		comparisonMachine := bikeM
		if p.observationRuntime != nil {
			comparisonMachine = p.observationRuntime.legacy
		}
		asymmetricShadow.Observe(bestIoZ, frameAt, comparisonMachine)
	}

	// Snapshot bike presence on this goroutine (bikeM.State() is not safe off
	// it) and before personM.Update, which can synchronously emit an ABSENT edge
	// whose gate reads this snapshot.
	bikePresent := bikeM.State() == dwellfsm.StatePresent
	if interactionAlert != nil {
		interactionAlert.observeBikePresence(bikePresent, frameAt)
	}

	// Person: binary centroid-in-buffer-zone indicator.
	var personIndicator float64
	var observedPerson *interactionevidence.Object
	var observedPersonConfidence float64
	// lowestHW is the lowest h/w among in-buffer persons (0 == none).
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

// reloadZonesOnce is one reload attempt against cfg.ZonesPath. The content
// hash of freshly read bytes decides, not mtime, which can be coarse or
// preserved by a copy.
//
//   - unchanged bytes → no swap; the live pointer is left as-is.
//   - changed bytes with a newer revision → swap in the new ZoneSpec.
//   - changed bytes without a newer revision → reject, keep the live spec.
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

// reloadZonesForScene publishes a new ZoneSpec and resets state derived from
// the old one atomically with respect to frame processing.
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
	// One-shot maintenance flags run before any long-lived setup.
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

	// Zones are required; exit and let the restart policy back off.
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

	// History is best-effort: if the store cannot be opened, history is
	// disabled and the alert loop continues. "sqlite" imports the JSONL log
	// once on first boot. A nil store means disabled everywhere downstream, so
	// it is assigned only on success.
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

	// Clip layer: stamps a clip range on every alert-class event and pins the
	// clip via mediamtx's playback API. Pinning is best-effort and never blocks
	// an alert push.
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

	// Ride-out snooze: owner-armed suppression of departure alerts, cleared when
	// the bike returns. Built before the machines so their sinks can consult it.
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

	// Feed-loss gate (feedloss.go): freezes the machines and pauses alerts
	// when frames stop arriving, and emits camera_down / camera_restored.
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
	// Idempotent; the primary stop happens on ctx.Done() below. These cover
	// early returns.
	defer alerter.stop()
	defer interactionAlert.stop()
	defer pinner.Stop()
	defer snooze.stop()

	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	// The history store is stopped explicitly after the pin workers drain, not
	// by ctx, so it can accept their final amendments.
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
		// Both transports feed the same frame path (ingestFramePayload).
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
	// Stop the pinner before the store so the store's final drain includes
	// each pin worker's last amendment.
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
