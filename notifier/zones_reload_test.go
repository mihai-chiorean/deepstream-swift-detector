package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// minimalZonesJSON writes a zones.json with the two consumed polygons
// plus optional filler, so tests can perturb geometry vs. non-geometry bytes
// independently. bikeShiftX shifts every motorcycle_zone x-coordinate; filler is
// an arbitrary extra top-level key (comment/whitespace proxy) that must NOT
// affect the geometry hash.
func minimalZonesJSON(t *testing.T, path string, bikeShiftX float64, filler string, revision int) {
	t.Helper()
	bike := [][2]float64{{1100 + bikeShiftX, 560}, {1200 + bikeShiftX, 515}, {1290 + bikeShiftX, 740}, {1180 + bikeShiftX, 734}}
	buffer := [][2]float64{{1071, 573}, {1269, 562}, {1314, 736}, {1098, 747}}
	doc := map[string]any{
		"schema":     zoneSpecSchema,
		"revision":   revision,
		"version":    1,
		"camera_id":  "test-camera",
		"frame_size": []int{1920, 1080},
		"zones": map[string]any{
			"motorcycle_zone":        map[string]any{"polygon": bike},
			"motorcycle_buffer_zone": map[string]any{"polygon": buffer},
		},
	}
	if filler != "" {
		doc["_filler"] = filler
	}
	b, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		t.Fatalf("marshal zones: %v", err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatalf("write zones: %v", err)
	}
}

func TestReadZonesRejectsMalformedAndDegeneratePolygons(t *testing.T) {
	tests := []struct {
		name    string
		polygon string
	}{
		{name: "string coordinate", polygon: `[["100",100],[200,100],[200,200]]`},
		{name: "null coordinate", polygon: `[[null,100],[200,100],[200,200]]`},
		{name: "repeated vertex", polygon: `[[100,100],[200,100],[100,100],[100,200]]`},
		{name: "zero area", polygon: `[[100,100],[150,150],[200,200]]`},
		{name: "self intersection", polygon: `[[100,100],[200,200],[100,200],[200,100]]`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "zones.json")
			body := `{"schema":"swift-edge-vision.zone-spec/v1","revision":1,"camera_id":"test","frame_size":[1920,1080],"zones":{"motorcycle_zone":{"polygon":` + tc.polygon + `},"motorcycle_buffer_zone":{"polygon":[[0,0],[20,0],[20,20]]}}}`
			if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := readZones(path); err == nil {
				t.Fatal("malformed polygon was accepted")
			}
		})
	}
}

func TestReadZonesRejectsMalformedNonConsumedZone(t *testing.T) {
	path := filepath.Join(t.TempDir(), "zones.json")
	body := `{"schema":"swift-edge-vision.zone-spec/v1","revision":1,"camera_id":"test","frame_size":[1920,1080],"zones":{"motorcycle_zone":{"polygon":[[0,0],[20,0],[20,20]]},"motorcycle_buffer_zone":{"polygon":[[0,0],[30,0],[30,30]]},"driveway_zone":{"polygon":[[100,100],[150,150],[200,200]]}}}`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := readZones(path); err == nil {
		t.Fatal("malformed non-consumed zone was accepted")
	}
}

func TestReadZonesRejectsUnknownZone(t *testing.T) {
	path := filepath.Join(t.TempDir(), "zones.json")
	body := `{"schema":"swift-edge-vision.zone-spec/v1","revision":1,"camera_id":"test","frame_size":[1920,1080],"zones":{"motorcycle_zone":{"polygon":[[0,0],[20,0],[20,20]]},"motorcycle_buffer_zone":{"polygon":[[0,0],[30,0],[30,30]]},"backyard_zone":{"polygon":[[100,100],[200,100],[200,200]]}}}`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := readZones(path); err == nil || !strings.Contains(err.Error(), "unknown zone") {
		t.Fatalf("unknown zone error = %v", err)
	}
}

func TestZoneGeomHash_StableAndGeometrySensitive(t *testing.T) {
	bikeA := [][2]float64{{1, 2}, {3, 4}, {5, 6}}
	bufferA := [][2]float64{{7, 8}, {9, 10}, {11, 12}}

	h1 := zoneGeomHash(bikeA, bufferA)
	h2 := zoneGeomHash(bikeA, bufferA)
	if h1 != h2 {
		t.Fatalf("hash not deterministic: %s != %s", h1, h2)
	}
	if len(h1) != 64 {
		t.Fatalf("want 64 hex chars, got %d", len(h1))
	}

	// A single moved point must change the digest.
	bikeMoved := [][2]float64{{1, 2}, {3, 4}, {5, 6.0001}}
	if zoneGeomHash(bikeMoved, bufferA) == h1 {
		t.Fatal("moving a bike vertex did not change the hash")
	}

	// Swapping a point between the two polygons must not collide (framing check).
	crossA := zoneGeomHash([][2]float64{{1, 2}, {3, 4}}, [][2]float64{{5, 6}})
	crossB := zoneGeomHash([][2]float64{{1, 2}}, [][2]float64{{3, 4}, {5, 6}})
	if crossA == crossB {
		t.Fatal("polygon framing collision: distinct splits hashed equal")
	}
}

func TestReadZones_PopulatesGeomHash(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "zones.json")
	minimalZonesJSON(t, p, 0, "", 1)

	z, err := readZones(p)
	if err != nil {
		t.Fatalf("readZones: %v", err)
	}
	if z.geomHash == "" {
		t.Fatal("geomHash not populated")
	}
	if z.geomHash != zoneGeomHash(z.bikePoly, z.bufferPoly) {
		t.Fatal("geomHash does not match recomputed hash of loaded polygons")
	}
}

func TestReadZones_NonGeometryEditKeepsHash(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "zones.json")

	minimalZonesJSON(t, p, 0, "", 1)
	first, err := readZones(p)
	if err != nil {
		t.Fatalf("readZones #1: %v", err)
	}

	// Rewrite with identical geometry but different filler bytes (comment proxy).
	minimalZonesJSON(t, p, 0, "an-unrelated-annotation-that-should-not-matter", 2)
	second, err := readZones(p)
	if err != nil {
		t.Fatalf("readZones #2: %v", err)
	}

	if first.geomHash != second.geomHash {
		t.Fatalf("non-geometry edit changed geomHash: %s -> %s", first.geomHash, second.geomHash)
	}
	if first.contentHash == second.contentHash {
		t.Fatal("exact-byte content hash ignored a non-geometry edit")
	}
}

func TestReadZones_GeometryEditChangesHash(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "zones.json")

	minimalZonesJSON(t, p, 0, "", 1)
	before, err := readZones(p)
	if err != nil {
		t.Fatalf("readZones before: %v", err)
	}

	minimalZonesJSON(t, p, 22.6, "", 2) // shift the bike zone like the real edit
	after, err := readZones(p)
	if err != nil {
		t.Fatalf("readZones after: %v", err)
	}

	if before.geomHash == after.geomHash {
		t.Fatal("geometry shift did not change geomHash")
	}
}

// TestReloadZonesOnce_Outcomes drives the content-aware reload body through its
// paths deterministically: a no-op re-save (geometry byte-identical) and a real
// geometry change. Regression guard for the hand-edit flood: a no-op re-save must
// leave the live pointer EXACTLY as-is (no swap, no allocation), while a genuine
// geometry edit swaps in the new polygons. mtime is NOT a gate — a change with a
// preserved mtime must still be detected.
func TestReloadZonesOnce_Outcomes(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "zones.json")
	minimalZonesJSON(t, p, 0, "", 1)

	initial, err := readZones(p)
	if err != nil {
		t.Fatalf("initial readZones: %v", err)
	}
	var zones atomic.Pointer[loadedZones]
	zones.Store(initial)
	cfg := config{ZonesPath: p, Debug: true}

	// 1) Exact same bytes are a no-op and retain pointer identity.
	minimalZonesJSON(t, p, 0, "", 1)
	if got := reloadZonesOnce(testLogger(), cfg, &zones); got != reloadNoContentChange {
		t.Fatalf("no-op re-save: want reloadNoContentChange, got %v", got)
	}
	if zones.Load() != initial {
		t.Fatal("no-geometry-change must leave the EXACT same pointer (no swap, no alloc)")
	}

	// 2) Changed bytes without a revision bump are rejected and retain state.
	minimalZonesJSON(t, p, 0, "resaved-with-different-bytes", 1)
	if got := reloadZonesOnce(testLogger(), cfg, &zones); got != reloadError {
		t.Fatalf("same-revision byte change: want reloadError, got %v", got)
	}
	if zones.Load() != initial {
		t.Fatal("rejected revision must leave the exact live pointer")
	}

	// 3) Geometry change WITH A PRESERVED (older) mtime and newer revision — proves the hash, not
	//    mtime, is authoritative. Shift the bike zone, then backdate the file to
	//    before the initial snapshot's mtime.
	minimalZonesJSON(t, p, 22.6, "", 2)
	past := initial.mtime.Add(-10 * time.Second)
	if err := os.Chtimes(p, past, past); err != nil {
		t.Fatalf("chtimes: %v", err)
	}
	if got := reloadZonesOnce(testLogger(), cfg, &zones); got != reloadApplied {
		t.Fatalf("geometry change (older mtime): want reloadApplied, got %v", got)
	}
	applied := zones.Load()
	if applied == initial {
		t.Fatal("geometry change must swap in a new pointer")
	}
	if applied.geomHash == initial.geomHash {
		t.Fatal("geometry change should have swapped in a new hash")
	}
	if applied.bikePoly[0][0] == initial.bikePoly[0][0] {
		t.Fatal("geometry change should have swapped in shifted polygons")
	}

	// 4) Re-running against the now-current bytes is a no-op again (no swap).
	if got := reloadZonesOnce(testLogger(), cfg, &zones); got != reloadNoContentChange {
		t.Fatalf("stable content: want reloadNoContentChange, got %v", got)
	}
	if zones.Load() != applied {
		t.Fatal("stable geometry must not swap the pointer")
	}
}

// TestReloadZonesOnce_StatError keeps the previous zones on a missing file.
func TestReloadZonesOnce_StatError(t *testing.T) {
	var zones atomic.Pointer[loadedZones]
	prev := &loadedZones{geomHash: "sentinel"}
	zones.Store(prev)
	cfg := config{ZonesPath: filepath.Join(t.TempDir(), "does-not-exist.json")}
	if got := reloadZonesOnce(testLogger(), cfg, &zones); got != reloadError {
		t.Fatalf("missing file: want reloadError, got %v", got)
	}
	if zones.Load() != prev {
		t.Fatal("stat error must keep the previous zones")
	}
}
