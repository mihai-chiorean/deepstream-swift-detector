package main

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
)

func decodeUnion(t *testing.T, raw string) bikeBoxUnion {
	t.Helper()
	var u bikeBoxUnion
	if err := json.Unmarshal([]byte(raw), &u); err != nil {
		t.Fatalf("stamp is not JSON: %v (%q)", err, raw)
	}
	return u
}

func TestBikeBoxTrackerUnionOverWindow(t *testing.T) {
	tr := newBikeBoxTracker()
	t0 := time.Date(2026, 11, 3, 12, 0, 0, 0, time.UTC)
	zone := [4]float64{100, 200, 500, 600}
	tr.Record(t0, [4]float64{300, 300, 400, 400}, zone, true)
	tr.Record(t0.Add(500*time.Millisecond), [4]float64{290, 310, 420, 390}, zone, true)
	tr.Record(t0.Add(10*time.Second), [4]float64{310, 280, 410, 420}, zone, true)
	// outside the window below
	tr.Record(t0.Add(60*time.Second), [4]float64{0, 0, 50, 50}, zone, true)

	u := decodeUnion(t, tr.Union(t0, t0.Add(20*time.Second)))
	if u.Schema != bikeBoxSchema || u.Frames != 3 {
		t.Fatalf("schema/frames = %q/%d", u.Schema, u.Frames)
	}
	if u.Box != [4]float64{290, 280, 420, 420} {
		t.Fatalf("union box = %v", u.Box)
	}
	if u.Frame != [2]int{1920, 1080} || u.Zone == nil || *u.Zone != zone {
		t.Fatalf("frame/zone = %v/%v", u.Frame, u.Zone)
	}
	if got := tr.Union(t0.Add(30*time.Second), t0.Add(40*time.Second)); got != "" {
		t.Fatalf("empty window must yield no stamp, got %q", got)
	}
}

func TestBikeBoxTrackerRejectsBadBoxesAndBoundsHistory(t *testing.T) {
	tr := newBikeBoxTracker()
	t0 := time.Date(2026, 11, 3, 12, 0, 0, 0, time.UTC)
	zone := [4]float64{}
	tr.Record(t0, [4]float64{10, 10, 10, 20}, zone, false) // zero width
	tr.Record(t0, [4]float64{10, 10, 20, 5}, zone, false)  // inverted
	if tr.Union(t0.Add(-time.Hour), t0.Add(time.Hour)) != "" {
		t.Fatal("invalid boxes must not be recorded")
	}
	for i := 0; i < bikeBoxMaxBuckets+50; i++ {
		tr.Record(t0.Add(time.Duration(i)*time.Second), [4]float64{1, 1, 2, 2}, zone, false)
	}
	if len(tr.buckets) != bikeBoxMaxBuckets {
		t.Fatalf("history not bounded: %d", len(tr.buckets))
	}
	// No zone known: field omitted.
	u := decodeUnion(t, tr.Union(t0, t0.Add(time.Hour)))
	if u.Zone != nil {
		t.Fatalf("zone must be omitted when unknown: %v", u.Zone)
	}
}

func TestWithClipRangeStampsBikeBoxOnlyWhenAvailable(t *testing.T) {
	prev := clipBikeBoxes
	defer func() { clipBikeBoxes = prev }()

	alert := time.Date(2026, 11, 3, 12, 1, 0, 0, time.UTC)
	clipBikeBoxes = nil
	if _, ok := withClipRange(nil, alert.Add(-20*time.Second), alert)[clipMetaBikeBox]; ok {
		t.Fatal("no tracker must mean no stamp")
	}
	clipBikeBoxes = newBikeBoxTracker()
	if _, ok := withClipRange(nil, alert.Add(-20*time.Second), alert)[clipMetaBikeBox]; ok {
		t.Fatal("no boxes in window must mean no stamp")
	}
	clipBikeBoxes.Record(alert.Add(-15*time.Second), [4]float64{500, 400, 700, 520}, [4]float64{450, 350, 750, 560}, true)
	md := withClipRange(map[string]string{"alert": "interaction_observed"}, alert.Add(-20*time.Second), alert)
	u := decodeUnion(t, md[clipMetaBikeBox])
	if u.Box != [4]float64{500, 400, 700, 520} || md["alert"] != "interaction_observed" {
		t.Fatalf("stamp = %+v md=%v", u, md)
	}
}

func TestZoneBounds(t *testing.T) {
	b, ok := zoneBounds([][2]float64{{100, 200}, {300, 180}, {280, 400}})
	if !ok || b != [4]float64{100, 180, 300, 400} {
		t.Fatalf("bounds = %v ok=%v", b, ok)
	}
	if _, ok := zoneBounds(nil); ok {
		t.Fatal("empty polygon has no bounds")
	}
}

func TestOnFrameRecordsRawInZoneBikeBoxOnly(t *testing.T) {
	prev := clipBikeBoxes
	defer func() { clipBikeBoxes = prev }()
	clipBikeBoxes = newBikeBoxTracker()

	poly := [][2]float64{{500, 400}, {800, 400}, {800, 600}, {500, 600}}
	z := &loadedZones{bikePoly: poly, bufferPoly: poly, geomHash: zoneGeomHash(poly, poly)}
	noop := dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {})
	bikeM, err := dwellfsm.New(dwellfsm.Config{
		EMAAlpha: 1, EnterThreshold: 0.5, ExitThreshold: 0.25,
		DwellBeforeGone: time.Second, RateLimit: time.Second,
	}, noop, time.Now)
	if err != nil {
		t.Fatal(err)
	}
	personM, err := dwellfsm.New(personMachineConfig(), noop, time.Now)
	if err != nil {
		t.Fatal(err)
	}
	p := &spatialPipeline{log: discardLog(), cfg: config{ConfidenceMin: 0.3}, bikeM: bikeM, personM: personM}
	at := time.Unix(1000, 0)
	p.onFrame(z, frame{Detections: []detection{
		{ClassID: classCoveredMotorcycle, Confidence: 0.9, X: 520, Y: 410, W: 260, H: 180},
		{ClassID: classCoveredMotorcycle, Confidence: 0.9, X: 1500, Y: 100, W: 200, H: 150}, // street, outside the zone
	}}, at)

	u := decodeUnion(t, clipBikeBoxes.Union(at.Add(-time.Second), at.Add(time.Second)))
	if u.Box != [4]float64{520, 410, 780, 590} || u.Frames != 1 {
		t.Fatalf("recorded %+v", u)
	}
	if u.Zone == nil || *u.Zone != [4]float64{500, 400, 800, 600} {
		t.Fatalf("zone bound = %v", u.Zone)
	}

	// A bike entirely outside the zone records nothing.
	clipBikeBoxes = newBikeBoxTracker()
	p.onFrame(z, frame{Detections: []detection{
		{ClassID: classCoveredMotorcycle, Confidence: 0.9, X: 1500, Y: 100, W: 200, H: 150},
	}}, at.Add(time.Second))
	if got := clipBikeBoxes.Union(at, at.Add(time.Hour)); got != "" {
		t.Fatalf("out-of-zone bike recorded: %s", got)
	}
}

func TestCropZoneStampsBikeAndBufferBound(t *testing.T) {
	prev := clipBikeBoxes
	defer func() { clipBikeBoxes = prev }()
	clipBikeBoxes = newBikeBoxTracker()

	alert := time.Date(2026, 11, 3, 12, 1, 0, 0, time.UTC)
	if _, ok := withClipRange(nil, alert.Add(-20*time.Second), alert)[clipMetaCropZone]; ok {
		t.Fatal("no zone known must mean no crop_zone stamp")
	}

	bike := [][2]float64{{758, 544}, {844, 500}, {905, 720}, {798, 712}}
	buffer := [][2]float64{{720, 548}, {913, 541}, {951, 711}, {740, 716}}
	z := &loadedZones{bikePoly: bike, bufferPoly: buffer, geomHash: zoneGeomHash(bike, buffer)}
	noop := dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {})
	bikeM, err := dwellfsm.New(dwellfsm.Config{
		EMAAlpha: 1, EnterThreshold: 0.5, ExitThreshold: 0.25,
		DwellBeforeGone: time.Second, RateLimit: time.Second,
	}, noop, time.Now)
	if err != nil {
		t.Fatal(err)
	}
	personM, err := dwellfsm.New(personMachineConfig(), noop, time.Now)
	if err != nil {
		t.Fatal(err)
	}
	p := &spatialPipeline{log: discardLog(), cfg: config{ConfidenceMin: 0.3}, bikeM: bikeM, personM: personM}
	// No motorcycle in the frame: the crop zone is still known, the bike box is not.
	p.onFrame(z, frame{}, alert.Add(-10*time.Second))

	md := withClipRange(nil, alert.Add(-20*time.Second), alert)
	if _, ok := md[clipMetaBikeBox]; ok {
		t.Fatal("no bike seen must mean no bike_box stamp")
	}
	var got cropZoneStamp
	if err := json.Unmarshal([]byte(md[clipMetaCropZone]), &got); err != nil {
		t.Fatalf("crop_zone %q: %v", md[clipMetaCropZone], err)
	}
	want := cropZoneStamp{Schema: cropZoneSchema, Box: [4]float64{720, 500, 951, 720}, Frame: [2]int{1920, 1080}}
	if got != want {
		t.Fatalf("crop_zone = %+v, want %+v", got, want)
	}
}

func TestUnionBoundsSkipsEmptyPolygons(t *testing.T) {
	b, ok := unionBounds(nil, [][2]float64{{10, 20}, {30, 5}}, [][2]float64{{0, 40}, {15, 25}})
	if !ok || b != [4]float64{0, 5, 30, 40} {
		t.Fatalf("bounds = %v ok=%v", b, ok)
	}
	if _, ok := unionBounds(nil, nil); ok {
		t.Fatal("no polygons have no bounds")
	}
}
