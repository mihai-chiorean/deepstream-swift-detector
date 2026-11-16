// bikebox.go — per-event motorcycle boxes for the description sidecar's crop.
//
// The description worker used to crop from a static zone polygon, which goes
// stale when the camera moves. The notifier already sees every detector frame,
// so it keeps a short, bounded history of the motorcycle box that is in the
// bike zone and stamps the union over each alert's clip window onto the event:
//
//	clip.bike_box = {"schema":"swift-edge-vision.bike-box-union/v1",
//	                 "box":[x1,y1,x2,y2], "frames":N, "first":..., "last":...,
//	                 "frame":[1920,1080], "zone":[x1,y1,x2,y2]}
//
// box is in RAW camera pixels (the detector's own frame, before scene
// registration), because the worker crops the recorded video. zone is the
// axis-aligned bound of the bike zone polygon in ZoneSpec reference pixels; the
// worker only uses it as a coarse containment check. The stamp is best effort
// and omitted when no qualifying box was seen in the window, in which case the
// worker logs a reason and falls back.
//
// It also stamps clip.crop_zone, the crop region the optional describe request
// is made on: the axis-aligned bound of
// motorcycle_zone united with motorcycle_buffer_zone, in ZoneSpec reference
// pixels. Spatial alerts only fire while the scene is registered with a small
// translation, so reference pixels are raw pixels to within that translation.
//
//	clip.crop_zone = {"schema":"swift-edge-vision.crop-zone/v1",
//	                  "box":[x1,y1,x2,y2], "frame":[1920,1080]}
//
// Storage is hard-bounded: one union box per whole second, at most
// bikeBoxMaxBuckets seconds. Nothing here is persisted in checkpoints.
package main

import (
	"encoding/json"
	"math"
	"sync"
	"time"
)

const (
	bikeBoxSchema  = "swift-edge-vision.bike-box-union/v1"
	cropZoneSchema = "swift-edge-vision.crop-zone/v1"
	// clipMetaBikeBox is the flat metadata key (dwellfsm metadata is map[string]string).
	clipMetaBikeBox  = "clip.bike_box"
	clipMetaCropZone = "clip.crop_zone"
	// bikeBoxMaxBuckets bounds history to 5 minutes. BIKE_GONE needs the
	// ~70 s before the alert; the other alerts need less.
	bikeBoxMaxBuckets = 300
	// Detector frame size in source pixels (see the SSE schema note in main.go).
	bikeBoxFrameW = 1920
	bikeBoxFrameH = 1080
)

type bikeBoxBucket struct {
	sec            int64
	x1, y1, x2, y2 float64
	frames         int
	first, last    time.Time
}

// bikeBoxTracker keeps per-second union boxes. Safe for concurrent use.
type bikeBoxTracker struct {
	mu      sync.Mutex
	buckets []bikeBoxBucket // ascending by sec
	zone    [4]float64
	hasZone bool

	cropZone    [4]float64
	hasCropZone bool
}

func newBikeBoxTracker() *bikeBoxTracker { return &bikeBoxTracker{} }

// clipBikeBoxes is the process-wide tracker consulted by withClipRange. It is
// nil until main wires it, so unit tests of withClipRange are unaffected.
var clipBikeBoxes *bikeBoxTracker

// zoneBounds returns the axis-aligned bounds of a polygon.
func zoneBounds(poly [][2]float64) ([4]float64, bool) {
	if len(poly) == 0 {
		return [4]float64{}, false
	}
	b := [4]float64{math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)}
	for _, p := range poly {
		if !isFinite(p[0]) || !isFinite(p[1]) {
			return [4]float64{}, false
		}
		b[0], b[1] = math.Min(b[0], p[0]), math.Min(b[1], p[1])
		b[2], b[3] = math.Max(b[2], p[0]), math.Max(b[3], p[1])
	}
	return b, true
}

// unionBounds returns the axis-aligned bounds of all the given polygons.
func unionBounds(polys ...[][2]float64) ([4]float64, bool) {
	var out [4]float64
	ok := false
	for _, poly := range polys {
		b, has := zoneBounds(poly)
		if !has {
			continue
		}
		if !ok {
			out, ok = b, true
			continue
		}
		out[0], out[1] = math.Min(out[0], b[0]), math.Min(out[1], b[1])
		out[2], out[3] = math.Max(out[2], b[2]), math.Max(out[3], b[3])
	}
	return out, ok
}

// SetCropZone records the current crop-zone bound (reference pixels).
func (t *bikeBoxTracker) SetCropZone(zone [4]float64) {
	if t == nil || zone[2] <= zone[0] || zone[3] <= zone[1] {
		return
	}
	t.mu.Lock()
	t.cropZone, t.hasCropZone = zone, true
	t.mu.Unlock()
}

type cropZoneStamp struct {
	Schema string     `json:"schema"`
	Box    [4]float64 `json:"box"`
	Frame  [2]int     `json:"frame"`
}

// CropZone returns the clip.crop_zone stamp, or "" before any zone is known.
func (t *bikeBoxTracker) CropZone() string {
	if t == nil {
		return ""
	}
	t.mu.Lock()
	z, ok := t.cropZone, t.hasCropZone
	t.mu.Unlock()
	if !ok {
		return ""
	}
	for i := range z {
		z[i] = round1(z[i])
	}
	raw, err := json.Marshal(cropZoneStamp{Schema: cropZoneSchema, Box: z, Frame: [2]int{bikeBoxFrameW, bikeBoxFrameH}})
	if err != nil {
		return ""
	}
	return string(raw)
}

// Record adds one frame's motorcycle box (raw pixels, [x1,y1,x2,y2]). Invalid
// boxes are ignored. zone is the bike-zone bound in reference pixels.
func (t *bikeBoxTracker) Record(at time.Time, box [4]float64, zone [4]float64, hasZone bool) {
	if t == nil || at.IsZero() {
		return
	}
	for _, v := range box {
		if !isFinite(v) {
			return
		}
	}
	if box[2] <= box[0] || box[3] <= box[1] {
		return
	}
	sec := at.Unix()
	t.mu.Lock()
	defer t.mu.Unlock()
	if hasZone {
		t.zone, t.hasZone = zone, true
	}
	n := len(t.buckets)
	if n > 0 && t.buckets[n-1].sec == sec {
		b := &t.buckets[n-1]
		b.x1, b.y1 = math.Min(b.x1, box[0]), math.Min(b.y1, box[1])
		b.x2, b.y2 = math.Max(b.x2, box[2]), math.Max(b.y2, box[3])
		b.frames++
		b.last = at
		return
	}
	if n > 0 && sec < t.buckets[n-1].sec {
		return // out-of-order frame: keep the history monotonic
	}
	t.buckets = append(t.buckets, bikeBoxBucket{
		sec: sec, x1: box[0], y1: box[1], x2: box[2], y2: box[3],
		frames: 1, first: at, last: at,
	})
	if len(t.buckets) > bikeBoxMaxBuckets {
		t.buckets = append(t.buckets[:0], t.buckets[len(t.buckets)-bikeBoxMaxBuckets:]...)
	}
}

type bikeBoxUnion struct {
	Schema string      `json:"schema"`
	Box    [4]float64  `json:"box"`
	Frames int         `json:"frames"`
	First  string      `json:"first"`
	Last   string      `json:"last"`
	Frame  [2]int      `json:"frame"`
	Zone   *[4]float64 `json:"zone,omitempty"`
}

func round1(v float64) float64 { return math.Round(v*10) / 10 }

// Union returns the JSON stamp for the closed interval [t1, t2], or "" when no
// qualifying box was recorded in it.
func (t *bikeBoxTracker) Union(t1, t2 time.Time) string {
	if t == nil {
		return ""
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	var u bikeBoxUnion
	var first, last time.Time
	for _, b := range t.buckets {
		if b.last.Before(t1) || b.first.After(t2) {
			continue
		}
		if u.Frames == 0 {
			u.Box = [4]float64{b.x1, b.y1, b.x2, b.y2}
			first = b.first
		} else {
			u.Box[0], u.Box[1] = math.Min(u.Box[0], b.x1), math.Min(u.Box[1], b.y1)
			u.Box[2], u.Box[3] = math.Max(u.Box[2], b.x2), math.Max(u.Box[3], b.y2)
		}
		u.Frames += b.frames
		last = b.last
	}
	if u.Frames == 0 {
		return ""
	}
	for i := range u.Box {
		u.Box[i] = round1(u.Box[i])
	}
	u.Schema = bikeBoxSchema
	u.First = first.UTC().Format(time.RFC3339Nano)
	u.Last = last.UTC().Format(time.RFC3339Nano)
	u.Frame = [2]int{bikeBoxFrameW, bikeBoxFrameH}
	if t.hasZone {
		z := t.zone
		for i := range z {
			z[i] = round1(z[i])
		}
		u.Zone = &z
	}
	raw, err := json.Marshal(u)
	if err != nil {
		return ""
	}
	return string(raw)
}
