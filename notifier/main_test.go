package main

import (
	"math"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
)

// --- person-dwell robustness (flicker tolerance) ---

// personDwellCounts drives a fresh person machine (production config) through a
// synthetic per-frame presence timeline at a fixed frame interval, using
// deterministic timestamps so no real time passes. It returns how many
// EventAbsent (person-left edges) and EventGone (PERSON_AT_BIKE triggers) the
// machine emitted.
//
// present[i] is whether a person centroid was in the buffer zone on frame i;
// the harness feeds the same binary indicator (present -> 1.0, empty -> 0.0)
// the production onFrame does, so it exercises the real machine config
// end-to-end. The EventAbsent count is the flicker signal: a machine that
// thrashes on gaps emits many spurious ABSENT edges during genuine presence.
func personDwellCounts(t *testing.T, frameInterval time.Duration, present []bool) (absent, gone int) {
	t.Helper()
	sink := dwellfsm.MachineSinkFunc(func(e dwellfsm.Event) {
		switch e.Kind {
		case dwellfsm.EventAbsent:
			absent++
		case dwellfsm.EventGone:
			gone++
		}
	})
	m, err := dwellfsm.New(personMachineConfig(), sink, time.Now)
	if err != nil {
		t.Fatalf("build person machine: %v", err)
	}
	base := time.Unix(0, 0).UTC()
	for i, p := range present {
		ind := 0.0
		if p {
			ind = 1.0
		}
		m.Update(ind, base.Add(time.Duration(i)*frameInterval))
	}
	return absent, gone
}

// constPresence builds a presence timeline of n frames all set to v.
func constPresence(n int, v bool) []bool {
	out := make([]bool, n)
	for i := range out {
		out[i] = v
	}
	return out
}

func TestPersonDwell_PresenceThenDepartureFires(t *testing.T) {
	// A person is present for 10s (crossing into StatePresent), then leaves and
	// the zone stays clear. PERSON_AT_BIKE (EventGone) must fire once the 15s
	// post-departure dwell elapses.
	const fps = 20
	frames := constPresence(10*fps, true)
	frames = append(frames, constPresence(25*fps, false)...) // depart + >15s clear
	absent, gone := personDwellCounts(t, time.Second/fps, frames)
	if absent != 1 {
		t.Fatalf("clean presence then departure: got %d ABSENT edges, want exactly 1", absent)
	}
	if gone < 1 {
		t.Fatalf("clean presence then departure: GONE fired %d times, want >= 1", gone)
	}
}

func TestPersonDwell_FlickeringPresenceDoesNotThrash(t *testing.T) {
	// The core regression: a crouching person at ~70% per-frame recall with
	// hard 2s occlusion gaps must NOT thrash the machine. With the old
	// EMAAlpha=1.0 config every missed frame produced an ABSENT edge and reset
	// the dwell window; with time-aware EMA smoothing the machine stays PRESENT
	// throughout, so there are zero ABSENT edges while the person is there —
	// and then exactly one clean ABSENT + a GONE once they finally leave.
	const fps = 20
	frameInterval := time.Second / fps

	presentSpan := 25 * fps
	frames := make([]bool, presentSpan)
	for i := range frames {
		frames[i] = (i % 10) < 7 // deterministic 70% duty
	}
	for _, g := range []int{6, 14} { // hard 2s occlusion gaps
		for k := 0; k < 2*fps; k++ {
			if idx := g*fps + k; idx < presentSpan {
				frames[idx] = false
			}
		}
	}
	// Then the person leaves and the zone stays clear well past the dwell.
	frames = append(frames, constPresence(25*fps, false)...)

	absent, gone := personDwellCounts(t, frameInterval, frames)
	if absent != 1 {
		t.Fatalf("70%% density with 2s gaps: got %d ABSENT edges, want exactly 1 (no thrash)", absent)
	}
	if gone < 1 {
		t.Fatalf("70%% density with 2s gaps: GONE fired %d times, want >= 1", gone)
	}
}

func TestPersonDwell_BriefGapDoesNotEmitAbsent(t *testing.T) {
	// Isolate the gap-tolerance property: solid presence, a single hard 3s gap,
	// solid presence again. The machine must ride through the gap with zero
	// ABSENT edges (the smoothed presence never crosses the exit threshold).
	const fps = 20
	frames := constPresence(8*fps, true)
	frames = append(frames, constPresence(3*fps, false)...) // 3s occlusion
	frames = append(frames, constPresence(8*fps, true)...)
	absent, gone := personDwellCounts(t, time.Second/fps, frames)
	if absent != 0 {
		t.Fatalf("single 3s gap mid-presence: got %d ABSENT edges, want 0", absent)
	}
	if gone != 0 {
		t.Fatalf("single 3s gap mid-presence: GONE fired %d times, want 0 (never left)", gone)
	}
}

func TestPersonDwell_NoPresenceNeverFires(t *testing.T) {
	// An empty zone for 30s must never fire anything.
	const fps = 20
	absent, gone := personDwellCounts(t, time.Second/fps, constPresence(30*fps, false))
	if absent != 0 || gone != 0 {
		t.Fatalf("empty zone: got %d ABSENT / %d GONE, want 0 / 0", absent, gone)
	}
}

func TestPersonMachineConfigValid(t *testing.T) {
	if err := personMachineConfig().Validate(); err != nil {
		t.Fatalf("personMachineConfig invalid: %v", err)
	}
}

func TestNotifierConfidenceFloorDefersToDetectorByDefault(t *testing.T) {
	cases := []struct {
		name       string
		classID    int
		confidence float64
		floor      float64
		wantBike   bool
		wantPerson bool
		wantRaw    float64
	}{
		{name: "tracker-only sentinel is excluded", classID: classCoveredMotorcycle, confidence: -0.10, floor: defaultConfidenceMin},
		{name: "below covered-bike detector threshold is not re-filtered", classID: classCoveredMotorcycle, confidence: 0.09, floor: defaultConfidenceMin, wantBike: true, wantRaw: 1},
		{name: "covered-bike detector threshold", classID: classCoveredMotorcycle, confidence: 0.10, floor: defaultConfidenceMin, wantBike: true, wantRaw: 1},
		{name: "weak covered-bike evidence", classID: classCoveredMotorcycle, confidence: 0.15, floor: defaultConfidenceMin, wantBike: true, wantRaw: 1},
		{name: "weak evidence below old notifier floor", classID: classCoveredMotorcycle, confidence: 0.29, floor: defaultConfidenceMin, wantBike: true, wantRaw: 1},
		{name: "old notifier floor", classID: classCoveredMotorcycle, confidence: 0.30, floor: defaultConfidenceMin, wantBike: true, wantRaw: 1},
		{name: "uncovered bike at detector threshold", classID: classUncoveredMotorcycle, confidence: 0.45, floor: defaultConfidenceMin, wantBike: true, wantRaw: 1},
		{name: "person at detector threshold", classID: classPerson, confidence: 0.25, floor: defaultConfidenceMin, wantPerson: true},
		{name: "explicit extra floor rejects below boundary", classID: classCoveredMotorcycle, confidence: 0.09, floor: 0.10},
		{name: "explicit extra floor includes boundary", classID: classCoveredMotorcycle, confidence: 0.10, floor: 0.10, wantBike: true, wantRaw: 1},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			noop := dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {})
			bikeM, err := dwellfsm.New(dwellfsm.Config{
				EMAAlpha: 1, EnterThreshold: 0.5, ExitThreshold: 0.25,
				DwellBeforeGone: time.Hour, RateLimit: time.Hour,
			}, noop, time.Now)
			if err != nil {
				t.Fatalf("build bike machine: %v", err)
			}
			personM, err := dwellfsm.New(personMachineConfig(), noop, time.Now)
			if err != nil {
				t.Fatalf("build person machine: %v", err)
			}
			shadow, err := newAsymmetricEMAShadow(discardLog(), asymmetricEMAShadowConfig{
				Enabled: true, Stream: "bike", AttackAlpha: 1, ReleaseAlpha: 1,
			})
			if err != nil {
				t.Fatalf("build asymmetric shadow: %v", err)
			}

			zone := [][2]float64{{0, 0}, {100, 0}, {100, 100}, {0, 100}}
			pipeline := &spatialPipeline{
				log: discardLog(), cfg: config{ConfidenceMin: tc.floor},
				bikeM: bikeM, personM: personM, asymmetricShadow: shadow,
			}
			pipeline.onFrame(&loadedZones{bikePoly: zone, bufferPoly: zone}, frame{
				Detections: []detection{{
					ClassID: tc.classID, Confidence: tc.confidence,
					X: 0, Y: 0, W: 100, H: 100,
				}},
			}, time.Unix(1, 0))

			gotBike := bikeM.State() == dwellfsm.StatePresent
			if gotBike != tc.wantBike {
				t.Fatalf("confidence %.2f with floor %.2f: present=%v, want %v", tc.confidence, tc.floor, gotBike, tc.wantBike)
			}
			gotPerson := personM.State() == dwellfsm.StatePresent
			if gotPerson != tc.wantPerson {
				t.Fatalf("confidence %.2f with floor %.2f: person present=%v, want %v", tc.confidence, tc.floor, gotPerson, tc.wantPerson)
			}
			snapshot := shadow.snapshot()
			if snapshot.Raw != tc.wantRaw {
				t.Fatalf("confidence %.2f with floor %.2f: shadow raw=%v, want %v", tc.confidence, tc.floor, snapshot.Raw, tc.wantRaw)
			}
			if snapshot.Production.EMA != bikeM.EMAValue() {
				t.Fatalf("shadow production EMA=%v, machine EMA=%v", snapshot.Production.EMA, bikeM.EMAValue())
			}
		})
	}
}

// Unit square polygon, area = 1.0 (in pixel-units it would be 1 px², but the
// math is identical).
var unitSquare = [][2]float64{
	{0, 0},
	{10, 0},
	{10, 10},
	{0, 10},
}

func approxEq(a, b, eps float64) bool {
	return math.Abs(a-b) <= eps
}

func TestPolygonAreaShoelace(t *testing.T) {
	got := polygonAreaShoelace(unitSquare)
	if !approxEq(got, 100, 1e-9) {
		t.Fatalf("unit 10x10 square area = %v, want 100", got)
	}
	tri := [][2]float64{{0, 0}, {4, 0}, {0, 3}}
	if got := polygonAreaShoelace(tri); !approxEq(got, 6, 1e-9) {
		t.Fatalf("3-4-5 triangle area = %v, want 6", got)
	}
	if got := polygonAreaShoelace(nil); got != 0 {
		t.Fatalf("nil polygon area = %v, want 0", got)
	}
}

func TestIoZ_BBoxFullyInsidePolygon(t *testing.T) {
	// Polygon = 10x10 square; bbox = 2x2 inside.
	bbox := [4]float64{2, 2, 4, 4} // area = 4
	got := IoZ(bbox, unitSquare)
	// intersection area = 4, polygon area = 100, IoZ = 0.04
	if !approxEq(got, 0.04, 1e-9) {
		t.Fatalf("IoZ inner bbox = %v, want 0.04", got)
	}
}

func TestIoZ_BBoxCoversPolygon(t *testing.T) {
	// bbox covers entire polygon → intersection == polygon → IoZ == 1.0.
	bbox := [4]float64{-5, -5, 50, 50}
	got := IoZ(bbox, unitSquare)
	if !approxEq(got, 1.0, 1e-9) {
		t.Fatalf("IoZ covering bbox = %v, want 1.0", got)
	}
}

func TestIoZ_BBoxOutsidePolygon(t *testing.T) {
	bbox := [4]float64{100, 100, 200, 200}
	got := IoZ(bbox, unitSquare)
	if got != 0 {
		t.Fatalf("IoZ disjoint bbox = %v, want 0", got)
	}
}

func TestIoZ_BBoxPartialOverlap(t *testing.T) {
	// bbox overlaps lower-left 5x5 quadrant of the 10x10 polygon.
	// intersection area = 25, polygon area = 100 → IoZ = 0.25.
	bbox := [4]float64{-5, -5, 5, 5}
	got := IoZ(bbox, unitSquare)
	if !approxEq(got, 0.25, 1e-9) {
		t.Fatalf("IoZ partial bbox = %v, want 0.25", got)
	}
}

func TestIoZ_ZeroAreaPolygon(t *testing.T) {
	// Degenerate polygon (collinear) → area 0 → IoZ must be 0, not NaN/Inf.
	degenerate := [][2]float64{{0, 0}, {5, 5}, {10, 10}}
	bbox := [4]float64{-1, -1, 11, 11}
	got := IoZ(bbox, degenerate)
	if got != 0 {
		t.Fatalf("IoZ on degenerate polygon = %v, want 0", got)
	}
}

func TestCentroidIn_InsideAndOutside(t *testing.T) {
	// Bbox centered at (5,5) — inside the 10x10 polygon.
	inside := [4]float64{4, 4, 6, 6}
	if !centroidIn(inside, unitSquare) {
		t.Fatalf("centroidIn for (5,5) in 10x10 square = false, want true")
	}
	// Bbox centered at (50,50) — outside.
	outside := [4]float64{49, 49, 51, 51}
	if centroidIn(outside, unitSquare) {
		t.Fatalf("centroidIn for (50,50) in 10x10 square = true, want false")
	}
}

func TestCentroidIn_ConcavePolygon(t *testing.T) {
	// L-shaped polygon: ensure ray-casting handles concavity.
	//
	//  (0,10)-----(5,10)
	//    |          |
	//    |  (5,5)---(10,5)
	//    |    |      |
	//  (0,0)-(5,0)-(10,0)
	//
	// Wait — for a valid L we need a single closed loop:
	//   (0,0) -> (10,0) -> (10,5) -> (5,5) -> (5,10) -> (0,10) -> close.
	lshape := [][2]float64{
		{0, 0}, {10, 0}, {10, 5}, {5, 5}, {5, 10}, {0, 10},
	}
	// Centroid (2.5, 2.5) — clearly in the L.
	inBbox := [4]float64{2, 2, 3, 3}
	if !centroidIn(inBbox, lshape) {
		t.Fatalf("centroidIn for (2.5,2.5) in L-shape = false, want true")
	}
	// Centroid (7.5, 7.5) — in the notch (outside).
	outBbox := [4]float64{7, 7, 8, 8}
	if centroidIn(outBbox, lshape) {
		t.Fatalf("centroidIn for (7.5,7.5) in L-shape notch = true, want false")
	}
}

func TestDetectionBBoxConversion(t *testing.T) {
	d := detection{X: 100, Y: 200, W: 50, H: 40}
	got := d.bbox()
	want := [4]float64{100, 200, 150, 240}
	if got != want {
		t.Fatalf("bbox() = %v, want %v", got, want)
	}
}
